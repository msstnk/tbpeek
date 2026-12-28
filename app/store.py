"""Read-only, two-tier cached TensorBoard log store.

Startup optimization:
- Scans `logdir` for event files (excluding hidden dirs & outside symlinks).
- Checks `(size, mtime_ns)` against the lightweight SQLite metadata index
  (`meta_index.sqlite`). Unchanged files require ZERO event-file reads and
  ZERO series decompression at startup.
- New or changed files are indexed in parallel via `ProcessPoolExecutor`.
- Full series points for a run are loaded lazily on demand when `/api/series`
  requests that run, then kept incrementally updated in memory.
"""

from __future__ import annotations

import hashlib
import os
import threading
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

from app.cache import (
    CachedFileMeta,
    MetaIndexCache,
    default_cache_dir_for_logdir,
    index_event_file_worker,
    load_cached_file_state,
    save_cached_file_state,
)
from app.lttb import Point, lttb_downsample
from app.tfevents import ScalarRecord, read_event_file_incremental

EVENT_FILE_PREFIX = "events.out.tfevents."


@dataclass(slots=True)
class _EventFileState:
    filename: str
    path: Path
    size: int = 0
    mtime_ns: int = 0
    offset: int = 0
    next_seq_index: int = 0
    # Metadata always available immediately on startup
    max_wall_time: float = 0.0
    max_step: int | None = None
    tags: set[str] = field(default_factory=set)
    # Full per-step series data (loaded lazily when series_loaded is True)
    series_loaded: bool = False
    tag_steps: dict[str, dict[int, tuple[float, int, float]]] = field(
        default_factory=dict
    )


@dataclass(slots=True)
class _RunState:
    run_name: str
    dir_path: Path
    files: dict[str, _EventFileState] = field(default_factory=dict)
    # Metadata summary (always populated on startup)
    tags: set[str] = field(default_factory=set)
    last_wall_time: float = 0.0
    max_mtime_ns: int = 0
    max_step: int | None = None
    # Lazy series state (populated on demand when /api/series requests this run)
    series_loaded: bool = False
    series_cache: dict[str, list[Point]] = field(default_factory=dict)
    dirty_tags: set[str] = field(default_factory=set)


def _is_within_root(candidate: Path, resolved_root: Path) -> bool:
    """Return True iff `candidate`'s resolved real path is inside `resolved_root`."""
    try:
        real_candidate = candidate.resolve(strict=True)
    except OSError:
        return False
    try:
        real_candidate.relative_to(resolved_root)
        return True
    except ValueError:
        return False


def tag_sort_key(tag: str) -> tuple[int, str, str]:
    """Group tags by prefix (`val/` -> `train/` -> other prefixes -> unprefixed), alphabetical within."""
    if "/" in tag:
        prefix, _rest = tag.split("/", 1)
        if prefix == "val":
            return (0, prefix, tag)
        if prefix == "train":
            return (1, prefix, tag)
        return (2, prefix, tag)
    return (3, "", tag)


def _compute_stitched_points(
    ordered_items: list[tuple[int, float, str, int, float]],
) -> list[Point]:
    """Build (step, value, wall_time, rel_time) with stitched continuous relative time."""
    n = len(ordered_items)
    if n == 0:
        return []
    if n == 1:
        step, wt, _fname, _seq, val = ordered_items[0]
        return [(step, val, wt, 0.0)]

    within_sum = 0.0
    within_cnt = 0
    all_pos_sum = 0.0
    all_pos_cnt = 0

    for i in range(1, n):
        prev_wt = ordered_items[i - 1][1]
        curr_wt = ordered_items[i][1]
        dt = curr_wt - prev_wt
        if dt > 0.0:
            all_pos_sum += dt
            all_pos_cnt += 1
            if ordered_items[i][2] == ordered_items[i - 1][2]:
                within_sum += dt
                within_cnt += 1

    if within_cnt > 0:
        avg_dt = within_sum / within_cnt
    elif all_pos_cnt > 0:
        avg_dt = all_pos_sum / all_pos_cnt
    else:
        avg_dt = 1.0

    points: list[Point] = []
    rel = 0.0
    step0, wt0, fname0, _seq0, val0 = ordered_items[0]
    points.append((step0, val0, wt0, 0.0))

    prev_wt = wt0
    prev_fname = fname0
    for i in range(1, n):
        step, wt, fname, _seq, val = ordered_items[i]
        if fname == prev_fname:
            dt = wt - prev_wt
            rel += dt if dt > 0.0 else 0.0
        else:
            rel += avg_dt
        points.append((step, val, wt, rel))
        prev_wt = wt
        prev_fname = fname

    return points


class LogStore:
    """Thread-safe read-only TensorBoard scalar store with instant cached startup & lazy series loading."""

    def __init__(
        self,
        logdir: str | Path,
        min_rescan_interval: float = 1.0,
        cache_dir: str | Path | None = "auto",
        workers: int = 0,
    ) -> None:
        raw_root = Path(logdir)
        if not raw_root.exists() or not raw_root.is_dir():
            raise ValueError(f"logdir does not exist or is not a directory: {logdir}")
        self.root: Path = raw_root.resolve(strict=True)
        self._min_rescan_interval = min_rescan_interval
        if cache_dir == "auto":
            self.cache_dir: Path | None = default_cache_dir_for_logdir(self.root)
        elif cache_dir is None:
            self.cache_dir = None
        else:
            self.cache_dir = Path(cache_dir).resolve()
        self._meta_index = MetaIndexCache(self.cache_dir)
        self._workers = workers if workers > 0 else min(os.cpu_count() or 1, 8)
        self._lock = threading.RLock()
        self._runs: dict[str, _RunState] = {}
        self._last_scan_time: float = 0.0
        self._initial_load()

    @property
    def last_scan_time(self) -> float:
        return self._last_scan_time

    def _initial_load(self) -> None:
        """Ultra-fast startup: satisfy unchanged files from SQLite (size, mtime_ns) index."""
        with self._lock:
            discovered_runs = self._scan_run_directories()
            cached_meta = self._meta_index.load_all()
            cache_dir_str = str(self.cache_dir) if self.cache_dir is not None else None

            tasks_to_index: list[tuple[str, str, str, int, int, str | None]] = []

            for run_name, (run_dir, event_files) in discovered_runs.items():
                run_state = _RunState(run_name=run_name, dir_path=run_dir)
                self._runs[run_name] = run_state

                for fname, fpath in sorted(event_files.items()):
                    try:
                        st = fpath.stat()
                    except OSError:
                        continue
                    size = st.st_size
                    mtime_ns = st.st_mtime_ns
                    if mtime_ns > run_state.max_mtime_ns:
                        run_state.max_mtime_ns = mtime_ns

                    hit = cached_meta.get((run_name, fname))
                    if hit is not None and hit.size == size and hit.mtime_ns == mtime_ns:
                        # Instant cache hit: no file I/O or decompression!
                        run_state.files[fname] = _EventFileState(
                            filename=fname,
                            path=fpath,
                            size=size,
                            mtime_ns=mtime_ns,
                            max_wall_time=hit.max_wall_time,
                            max_step=hit.max_step,
                            tags=set(hit.tags),
                            series_loaded=False,
                        )
                    else:
                        tasks_to_index.append(
                            (run_name, fname, str(fpath), size, mtime_ns, cache_dir_str)
                        )

            if tasks_to_index:
                use_mp = self._workers > 1 and len(tasks_to_index) >= 2
                if use_mp:
                    max_w = min(self._workers, len(tasks_to_index))
                    try:
                        with ProcessPoolExecutor(max_workers=max_w) as pool:
                            indexed = list(pool.map(index_event_file_worker, tasks_to_index))
                    except Exception:
                        indexed = [index_event_file_worker(t) for t in tasks_to_index]
                else:
                    indexed = [index_event_file_worker(t) for t in tasks_to_index]

                new_meta_rows: list[CachedFileMeta] = []
                for run_name, fname, size, mtime_ns, max_wt, max_step, tags_list in indexed:
                    run_state = self._runs[run_name]
                    fpath = discovered_runs[run_name][1][fname]
                    run_state.files[fname] = _EventFileState(
                        filename=fname,
                        path=fpath,
                        size=size,
                        mtime_ns=mtime_ns,
                        max_wall_time=max_wt,
                        max_step=max_step,
                        tags=set(tags_list),
                        series_loaded=False,
                    )
                    new_meta_rows.append(
                        CachedFileMeta(
                            run_name=run_name,
                            filename=fname,
                            size=size,
                            mtime_ns=mtime_ns,
                            max_wall_time=max_wt,
                            max_step=max_step,
                            tags=tags_list,
                        )
                    )
                self._meta_index.upsert_many(new_meta_rows)

            for run_state in self._runs.values():
                self._recompute_run_metadata(run_state)

            self._last_scan_time = time.time()

    @staticmethod
    def _recompute_run_metadata(run_state: _RunState) -> None:
        tags: set[str] = set()
        last_wt = 0.0
        max_step: int | None = None
        for fstate in run_state.files.values():
            tags.update(fstate.tags)
            if fstate.max_wall_time > last_wt:
                last_wt = fstate.max_wall_time
            if fstate.max_step is not None and (
                max_step is None or fstate.max_step > max_step
            ):
                max_step = fstate.max_step
        run_state.tags = tags
        run_state.last_wall_time = last_wt
        run_state.max_step = max_step

    def _ensure_run_series_loaded(self, run_state: _RunState) -> None:
        """Lazily load full series data for a single run when first requested."""
        if run_state.series_loaded:
            return
        for fname, fstate in run_state.files.items():
            if fstate.series_loaded:
                continue
            cached = load_cached_file_state(self.cache_dir, run_state.run_name, fname)
            loaded_from_cache = False
            if cached is not None:
                c_offset = int(cached["offset"])
                if (
                    int(cached["size"]) == fstate.size
                    and int(cached["mtime_ns"]) == fstate.mtime_ns
                    and c_offset == fstate.size
                ):
                    fstate.offset = c_offset
                    fstate.next_seq_index = int(cached["next_seq_index"])
                    fstate.max_wall_time = float(cached["max_wall_time"])
                    fstate.tag_steps = cached["tag_steps"]
                    fstate.tags = set(fstate.tag_steps.keys())
                    fstate.series_loaded = True
                    loaded_from_cache = True
                elif fstate.size >= c_offset:
                    fstate.offset = c_offset
                    fstate.next_seq_index = int(cached["next_seq_index"])
                    fstate.max_wall_time = float(cached["max_wall_time"])
                    fstate.tag_steps = cached["tag_steps"]

            if not loaded_from_cache:
                records, new_offset, next_seq = read_event_file_incremental(
                    fstate.path,
                    offset=fstate.offset,
                    start_seq_index=fstate.next_seq_index,
                    verify_crc=True,
                )
                fstate.offset = new_offset
                fstate.next_seq_index = next_seq
                if records:
                    self._apply_records_to_file_state(
                        fstate, records, run_state.dirty_tags
                    )
                fstate.tags = set(fstate.tag_steps.keys())
                fstate.series_loaded = True
                save_cached_file_state(
                    cache_dir=self.cache_dir,
                    run_name=run_state.run_name,
                    filename=fname,
                    size=fstate.size,
                    mtime_ns=fstate.mtime_ns,
                    offset=fstate.offset,
                    next_seq_index=fstate.next_seq_index,
                    max_wall_time=fstate.max_wall_time,
                    tag_steps=fstate.tag_steps,
                )

            run_state.dirty_tags.update(fstate.tag_steps.keys())

        run_state.series_loaded = True
        if run_state.dirty_tags:
            self._rebuild_dirty_tags(run_state)

    def refresh(self, force_full_scan: bool = False) -> None:
        """Refresh runs and incrementally reload only changed event files."""
        with self._lock:
            now = time.time()
            if (
                not force_full_scan
                and self._last_scan_time > 0
                and (now - self._last_scan_time) < self._min_rescan_interval
            ):
                return

            discovered_runs = self._scan_run_directories()

            removed = set(self._runs.keys()) - set(discovered_runs.keys())
            for r in removed:
                del self._runs[r]

            updated_meta: list[CachedFileMeta] = []
            for run_name, (run_dir, event_files) in discovered_runs.items():
                run_state = self._runs.get(run_name)
                if run_state is None:
                    run_state = _RunState(run_name=run_name, dir_path=run_dir)
                    self._runs[run_name] = run_state
                self._sync_run_files(run_state, event_files, updated_meta)

            if updated_meta:
                self._meta_index.upsert_many(updated_meta)

            self._last_scan_time = time.time()

    def _scan_run_directories(self) -> dict[str, tuple[Path, dict[str, Path]]]:
        """Recursively scan logdir for directories containing event files."""
        found: dict[str, tuple[Path, dict[str, Path]]] = {}
        visited_real_dirs: set[Path] = set()

        def _walk(current_dir: Path, rel_parts: tuple[str, ...]) -> None:
            if not _is_within_root(current_dir, self.root):
                return
            try:
                real_dir = current_dir.resolve(strict=True)
            except OSError:
                return
            if real_dir in visited_real_dirs:
                return
            visited_real_dirs.add(real_dir)

            event_files: dict[str, Path] = {}
            subdirs: list[tuple[str, Path]] = []

            try:
                with os.scandir(current_dir) as it:
                    for entry in it:
                        name = entry.name
                        if entry.is_dir(follow_symlinks=True):
                            if name.startswith("."):
                                continue
                            sub_path = current_dir / name
                            if _is_within_root(sub_path, self.root):
                                subdirs.append((name, sub_path))
                        elif name.startswith(EVENT_FILE_PREFIX) and entry.is_file(
                            follow_symlinks=True
                        ):
                            file_path = current_dir / name
                            if _is_within_root(file_path, self.root):
                                event_files[name] = file_path
            except OSError:
                return

            if event_files:
                run_name = "/".join(rel_parts) if rel_parts else "."
                found[run_name] = (current_dir, event_files)

            for sub_name, sub_path in sorted(subdirs, key=lambda x: x[0]):
                _walk(sub_path, (*rel_parts, sub_name))

        _walk(self.root, ())
        return found

    def _sync_run_files(
        self,
        run_state: _RunState,
        event_files: dict[str, Path],
        updated_meta: list[CachedFileMeta],
    ) -> None:
        """Incrementally update only changed/new event files in a run."""
        deleted_files = set(run_state.files.keys()) - set(event_files.keys())
        for fname in deleted_files:
            old_fstate = run_state.files.pop(fname)
            run_state.dirty_tags.update(old_fstate.tags)

        max_mtime_ns = 0
        changed_any = bool(deleted_files)

        for fname, fpath in sorted(event_files.items()):
            try:
                st = fpath.stat()
            except OSError:
                continue

            size = st.st_size
            mtime_ns = st.st_mtime_ns
            if mtime_ns > max_mtime_ns:
                max_mtime_ns = mtime_ns

            fstate = run_state.files.get(fname)
            if fstate is not None and fstate.size == size and fstate.mtime_ns == mtime_ns:
                # Unchanged file: skip completely
                continue

            changed_any = True
            if fstate is None:
                fstate = _EventFileState(filename=fname, path=fpath)
                run_state.files[fname] = fstate

            if not run_state.series_loaded:
                # Run series not loaded in RAM yet: index via worker to keep RAM lean
                _rn, _fn, _sz, _mt, max_wt, max_step, tags_list = index_event_file_worker(
                    (
                        run_state.run_name,
                        fname,
                        str(fpath),
                        size,
                        mtime_ns,
                        str(self.cache_dir) if self.cache_dir is not None else None,
                    )
                )
                fstate.size = size
                fstate.mtime_ns = mtime_ns
                fstate.max_wall_time = max_wt
                fstate.max_step = max_step
                fstate.tags = set(tags_list)
                fstate.series_loaded = False
                updated_meta.append(
                    CachedFileMeta(
                        run_name=run_state.run_name,
                        filename=fname,
                        size=size,
                        mtime_ns=mtime_ns,
                        max_wall_time=max_wt,
                        max_step=max_step,
                        tags=tags_list,
                    )
                )
                continue

            # Run is active in RAM: incrementally tail this file
            if size < fstate.offset:
                run_state.dirty_tags.update(fstate.tag_steps.keys())
                fstate.tag_steps.clear()
                fstate.offset = 0
                fstate.next_seq_index = 0
                fstate.max_wall_time = 0.0

            records, new_offset, next_seq = read_event_file_incremental(
                fpath,
                offset=fstate.offset,
                start_seq_index=fstate.next_seq_index,
                verify_crc=True,
            )

            fstate.size = size
            fstate.mtime_ns = mtime_ns
            fstate.offset = new_offset
            fstate.next_seq_index = next_seq
            fstate.series_loaded = True

            if records:
                self._apply_records_to_file_state(fstate, records, run_state.dirty_tags)
                fstate.tags = set(fstate.tag_steps.keys())
                fstate.max_step = max(
                    (max(steps.keys()) for steps in fstate.tag_steps.values() if steps),
                    default=fstate.max_step,
                )
                save_cached_file_state(
                    cache_dir=self.cache_dir,
                    run_name=run_state.run_name,
                    filename=fname,
                    size=size,
                    mtime_ns=mtime_ns,
                    offset=new_offset,
                    next_seq_index=next_seq,
                    max_wall_time=fstate.max_wall_time,
                    tag_steps=fstate.tag_steps,
                )
                updated_meta.append(
                    CachedFileMeta(
                        run_name=run_state.run_name,
                        filename=fname,
                        size=size,
                        mtime_ns=mtime_ns,
                        max_wall_time=fstate.max_wall_time,
                        max_step=fstate.max_step,
                        tags=sorted(fstate.tags),
                    )
                )

        run_state.max_mtime_ns = max_mtime_ns

        if run_state.series_loaded and (run_state.dirty_tags or deleted_files):
            self._rebuild_dirty_tags(run_state)
        elif changed_any:
            self._recompute_run_metadata(run_state)

    @staticmethod
    def _apply_records_to_file_state(
        fstate: _EventFileState,
        records: list[ScalarRecord],
        dirty_tags: set[str],
    ) -> None:
        tag_steps = fstate.tag_steps
        max_wt = fstate.max_wall_time
        for rec in records:
            if rec.wall_time > max_wt:
                max_wt = rec.wall_time
            steps = tag_steps.get(rec.tag)
            if steps is None:
                steps = {}
                tag_steps[rec.tag] = steps
            prev = steps.get(rec.step)
            if prev is None or (rec.wall_time, rec.seq_index) >= (prev[0], prev[1]):
                steps[rec.step] = (rec.wall_time, rec.seq_index, rec.value)
            dirty_tags.add(rec.tag)
        fstate.max_wall_time = max_wt

    @staticmethod
    def _rebuild_dirty_tags(run_state: _RunState) -> None:
        """Resolve duplicate steps across all event files in a run and compute stitched rel_time."""
        for tag in run_state.dirty_tags:
            per_file: list[tuple[str, dict[int, tuple[float, int, float]]]] = [
                (fname, fstate.tag_steps[tag])
                for fname, fstate in run_state.files.items()
                if fstate.tag_steps.get(tag)
            ]
            if len(per_file) > 1:
                # Restart detection: keep only the newest file's points
                # when the newest file (by max wall_time) rewinds almost
                # all the way back to the first step recorded for this
                # tag, i.e. the run was restarted under the same name.
                # A resume from a checkpoint also rewinds, but only by
                # the gap since the last checkpoint, which is small
                # relative to the recorded span; that case must fall
                # through to the wall_time merge below so the earlier
                # files' points are kept.
                newest = max(
                    per_file,
                    key=lambda it: (
                        max(wt for wt, _, _ in it[1].values()),
                        it[0],
                    ),
                )
                n_min = min(newest[1].keys())
                n_max = max(newest[1].keys())
                older = [
                    steps for fname, steps in per_file if fname != newest[0]
                ]
                if older:
                    older_min = min(min(steps.keys()) for steps in older)
                    older_max = max(max(steps.keys()) for steps in older)
                    span = older_max - older_min
                    rewind = older_max - n_min
                    # The newest file must also still be behind the older
                    # files' end: once it passes that point it has
                    # re-logged every step in between, so merging is safe
                    # and steps only an older file holds stay valid.
                    if n_max <= older_max and rewind > 0 and (
                        span == 0 or rewind >= 0.9 * span
                    ):
                        per_file = [newest]
            merged: dict[int, tuple[float, str, int, float]] = {}
            for fname, f_steps in per_file:
                for step, (wt, seq_idx, val) in f_steps.items():
                    prev = merged.get(step)
                    if prev is None or (wt, fname, seq_idx) > (
                        prev[0],
                        prev[1],
                        prev[2],
                    ):
                        merged[step] = (wt, fname, seq_idx, val)

            if merged:
                ordered = [
                    (step, data[0], data[1], data[2], data[3])
                    for step, data in sorted(merged.items(), key=lambda kv: kv[0])
                ]
                run_state.series_cache[tag] = _compute_stitched_points(ordered)
            else:
                run_state.series_cache.pop(tag, None)

        run_state.dirty_tags.clear()

        # Recompute run summary metadata from series_cache
        last_wt = 0.0
        max_step: int | None = None
        for fstate in run_state.files.values():
            if fstate.max_wall_time > last_wt:
                last_wt = fstate.max_wall_time
        for pts in run_state.series_cache.values():
            if pts:
                s = pts[-1][0]
                if max_step is None or s > max_step:
                    max_step = s
        run_state.tags = set(run_state.series_cache.keys())
        run_state.last_wall_time = last_wt
        run_state.max_step = max_step

    def get_runs(self) -> list[dict]:
        """Return all runs sorted newest first (last_wall_time desc, tie-break mtime desc)."""
        with self._lock:
            self.refresh()
            sorted_runs = sorted(
                self._runs.values(),
                key=lambda r: (r.last_wall_time, r.max_mtime_ns, r.run_name),
                reverse=True,
            )
            return [
                {
                    "run": r.run_name,
                    "last_wall_time": r.last_wall_time,
                    "max_step": r.max_step,
                    "tags": sorted(r.tags, key=tag_sort_key),
                    "files_id": hashlib.md5(
                        "\n".join(sorted(r.files)).encode()
                    ).hexdigest()[:12],
                }
                for r in sorted_runs
            ]

    def get_tags(self) -> list[dict]:
        """Return union of all tags across runs, grouped by prefix and sorted."""
        with self._lock:
            self.refresh()
            tag_to_runs: dict[str, list[str]] = {}
            sorted_runs = sorted(
                self._runs.values(),
                key=lambda r: (r.last_wall_time, r.max_mtime_ns, r.run_name),
                reverse=True,
            )
            for r in sorted_runs:
                for tag in r.tags:
                    tag_to_runs.setdefault(tag, []).append(r.run_name)

            return [
                {"tag": tag, "runs": tag_to_runs[tag]}
                for tag in sorted(tag_to_runs.keys(), key=tag_sort_key)
            ]

    def get_series_batch(
        self,
        requests: list[tuple[str, str, int | None]],
        max_points: int = 1500,
    ) -> list[dict]:
        """Return deduplicated and LTTB-downsampled series for requested (run, tag) pairs."""
        with self._lock:
            self.refresh()
            results: list[dict] = []
            for run_name, tag, after_step in requests:
                run_state = self._runs.get(run_name)
                if run_state is None:
                    results.append(
                        {
                            "run": run_name,
                            "tag": tag,
                            "points": [],
                            "total_points": 0,
                            "downsampled": False,
                        }
                    )
                    continue

                # Lazy-load full series for this run only when requested
                self._ensure_run_series_loaded(run_state)

                full_pts = run_state.series_cache.get(tag, [])
                if after_step is not None and full_pts:
                    lo, hi = 0, len(full_pts)
                    while lo < hi:
                        mid = (lo + hi) // 2
                        if full_pts[mid][0] <= after_step:
                            lo = mid + 1
                        else:
                            hi = mid
                    pts = full_pts[lo:]
                else:
                    pts = full_pts

                total = len(pts)
                if total > max_points:
                    sampled = lttb_downsample(pts, max_points)
                    downsampled = True
                else:
                    sampled = list(pts)
                    downsampled = False

                results.append(
                    {
                        "run": run_name,
                        "tag": tag,
                        "points": sampled,
                        "total_points": total,
                        "downsampled": downsampled,
                    }
                )
            return results

    def get_raw_points(self, run_name: str, tag: str) -> list:
        """Full raw (step, value, wall_time, rel_time) points, no LTTB."""
        with self._lock:
            self.refresh()
            run_state = self._runs.get(run_name)
            if run_state is None:
                return []
            self._ensure_run_series_loaded(run_state)
            return list(run_state.series_cache.get(tag, []))

    def get_health(self) -> dict:
        with self._lock:
            self.refresh()
            return {
                "status": "ok",
                "run_count": len(self._runs),
                "last_scan_time": self._last_scan_time,
            }
