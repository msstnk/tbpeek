"""Read-only, two-tier cached TensorBoard log store.

Startup optimization:
- Scans each `logdir` for event files (excluding hidden dirs & outside symlinks).
- Checks `(size, mtime_ns)` against the lightweight SQLite metadata index
  (`meta_index.sqlite`). Unchanged files require ZERO event-file reads and
  ZERO series decompression at startup.
- New or changed files are indexed in parallel via `ProcessPoolExecutor`.
- Full series points for a run are loaded lazily on demand when `/api/series`
  requests that run, then kept incrementally updated in memory.
"""

from __future__ import annotations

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
    step_bounds,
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
    min_step: int | None = None
    first_wall_time: float = 0.0
    tags: set[str] = field(default_factory=set)
    # Full per-step series data (loaded lazily when series_loaded is True)
    series_loaded: bool = False
    tag_steps: dict[str, dict[int, tuple[float, int, float]]] = field(
        default_factory=dict
    )

    def apply_meta(self, meta: CachedFileMeta) -> None:
        self.size = meta.size
        self.mtime_ns = meta.mtime_ns
        self.max_wall_time = meta.max_wall_time
        self.max_step = meta.max_step
        self.min_step = meta.min_step
        self.first_wall_time = meta.first_wall_time
        self.tags = set(meta.tags)

    def summarize(self) -> None:
        """Refresh the metadata from the loaded series."""
        self.tags = set(self.tag_steps)
        self.min_step, self.max_step, self.first_wall_time = step_bounds(self.tag_steps)

    def meta(self, run_name: str) -> CachedFileMeta:
        return CachedFileMeta(
            run_name=run_name,
            filename=self.filename,
            size=self.size,
            mtime_ns=self.mtime_ns,
            max_wall_time=self.max_wall_time,
            max_step=self.max_step,
            tags=sorted(self.tags),
            min_step=self.min_step,
            first_wall_time=self.first_wall_time,
        )


@dataclass(slots=True)
class _Branch:
    """One incarnation of a run: the event files since one step rewind."""

    id: int
    parent: _Branch | None
    files: list[_EventFileState]

    @property
    def max_step(self) -> int:
        return max(f.max_step for f in self.files)


def _build_branches(run_state: _RunState) -> list[_Branch]:
    """A file starting at or below the head's max step opens a new branch."""
    branches: list[_Branch] = []
    head_max = 0
    for f in sorted(
        (f for f in run_state.files.values() if f.min_step is not None),
        key=lambda f: (f.first_wall_time, f.filename),
    ):
        if not branches or f.min_step <= head_max:
            parent = branches[-1] if branches else None
            branches.append(_Branch(len(branches) + 1, parent, [f]))
            head_max = f.max_step
        else:
            branches[-1].files.append(f)
            head_max = max(head_max, f.max_step)
    return branches


def _compose_points(leaf: _Branch, tag: str) -> list[Point]:
    """Series of one branch: the ancestors up to each rewind point, then its own files."""
    path: list[tuple[_Branch, int | None]] = []
    node: _Branch | None = leaf
    cut: int | None = None  # steps at or above this were rewound later on the path
    while node is not None:
        path.append((node, cut))
        first = node.files[0]
        steps = first.tag_steps.get(tag)
        start = min(steps) if steps else first.min_step
        cut = start if cut is None else min(cut, start)
        node = node.parent

    merged: dict[int, tuple[float, str, int, float]] = {}
    for branch, limit in reversed(path):
        for f in branch.files:
            for step, (wt, seq_idx, val) in f.tag_steps.get(tag, {}).items():
                if limit is None or step < limit:
                    merged[step] = (wt, f.filename, seq_idx, val)
    return _compute_stitched_points(
        [(step, *data) for step, data in sorted(merged.items())]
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
    # Lazy series state (populated on demand when /api/series requests this run)
    series_loaded: bool = False
    series_cache: dict[tuple[int, str], list[Point]] = field(default_factory=dict)
    dirty_tags: set[str] = field(default_factory=set)
    branch_shape: tuple = ()  # branch structure the series_cache was built from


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
        logdir: str | Path | list[str],
        min_rescan_interval: float = 1.0,
        cache_dir: str | Path | None = "auto",
        workers: int = 0,
    ) -> None:
        self.roots: dict[str, Path] = {}  # run name prefix -> resolved logdir
        logdirs = logdir if isinstance(logdir, list) else [logdir]
        resolved: list[Path] = []
        for d in logdirs:
            if not Path(d).is_dir():
                raise ValueError(f"logdir does not exist or is not a directory: {d}")
            root = Path(d).resolve(strict=True)
            if root not in resolved:
                resolved.append(root)
        for root in resolved:
            # A single logdir keeps plain run names; several are told apart by folder name
            prefix = root.name if len(resolved) > 1 else ""
            n = 2
            while prefix in self.roots:
                prefix = f"{root.name}({n})"
                n += 1
            self.roots[prefix] = root
        self._min_rescan_interval = min_rescan_interval
        if cache_dir == "auto":
            self.cache_dir: Path | None = default_cache_dir_for_logdir("\0".join(map(str, resolved)))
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
                        fstate = _EventFileState(filename=fname, path=fpath)
                        fstate.apply_meta(hit)
                        run_state.files[fname] = fstate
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

                for meta in indexed:
                    fpath = discovered_runs[meta.run_name][1][meta.filename]
                    fstate = _EventFileState(filename=meta.filename, path=fpath)
                    fstate.apply_meta(meta)
                    self._runs[meta.run_name].files[meta.filename] = fstate
                self._meta_index.upsert_many(indexed)

            for run_state in self._runs.values():
                self._recompute_run_metadata(run_state)

            self._last_scan_time = time.time()

    @staticmethod
    def _recompute_run_metadata(run_state: _RunState) -> None:
        tags: set[str] = set()
        last_wt = 0.0
        for fstate in run_state.files.values():
            tags.update(fstate.tags)
            if fstate.max_wall_time > last_wt:
                last_wt = fstate.max_wall_time
        run_state.tags = tags
        run_state.last_wall_time = last_wt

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
                    fstate.summarize()
                    fstate.series_loaded = True
                    loaded_from_cache = True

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
                fstate.summarize()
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
        self._recompute_run_metadata(run_state)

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

        def _walk(current_dir: Path, root: Path, rel_parts: tuple[str, ...]) -> None:
            if not _is_within_root(current_dir, root):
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
                            if _is_within_root(sub_path, root):
                                subdirs.append((name, sub_path))
                        elif name.startswith(EVENT_FILE_PREFIX) and entry.is_file(
                            follow_symlinks=True
                        ):
                            file_path = current_dir / name
                            if _is_within_root(file_path, root):
                                event_files[name] = file_path
            except OSError:
                return

            if event_files:
                run_name = "/".join(rel_parts) if rel_parts else "."
                found[run_name] = (current_dir, event_files)

            for sub_name, sub_path in sorted(subdirs, key=lambda x: x[0]):
                _walk(sub_path, root, (*rel_parts, sub_name))

        for prefix, root in self.roots.items():
            _walk(root, root, (prefix,) if prefix else ())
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
            known = fstate is not None
            if fstate is None:
                fstate = _EventFileState(filename=fname, path=fpath)
                run_state.files[fname] = fstate

            if not run_state.series_loaded:
                # Run series not loaded in RAM yet: index via worker to keep RAM lean
                meta = index_event_file_worker(
                    (
                        run_state.run_name,
                        fname,
                        str(fpath),
                        size,
                        mtime_ns,
                        str(self.cache_dir) if self.cache_dir is not None else None,
                    ),
                    resume=known,
                )
                fstate.apply_meta(meta)
                fstate.series_loaded = False
                updated_meta.append(meta)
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
            fstate.summarize()

            if records:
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
                updated_meta.append(fstate.meta(run_state.run_name))

        run_state.max_mtime_ns = max_mtime_ns

        if changed_any:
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

    def _series(
        self, run_state: _RunState, branch_id: int | None, tag: str
    ) -> list[Point]:
        """Composed series of one branch (default: newest), cached until its tag changes."""
        self._ensure_run_series_loaded(run_state)
        branches = _build_branches(run_state)
        shape = tuple(
            (b.parent and b.parent.id, b.files[0].min_step, *(f.filename for f in b.files))
            for b in branches
        )
        if shape != run_state.branch_shape:
            run_state.series_cache.clear()
            run_state.branch_shape = shape
        elif run_state.dirty_tags:
            for key in [k for k in run_state.series_cache if k[1] in run_state.dirty_tags]:
                del run_state.series_cache[key]
        run_state.dirty_tags.clear()

        if not branches:
            return []
        if branch_id is None or not 1 <= branch_id <= len(branches):
            branch_id = len(branches)
        key = (branch_id, tag)
        if key not in run_state.series_cache:
            run_state.series_cache[key] = _compose_points(branches[branch_id - 1], tag)
        return run_state.series_cache[key]

    def get_runs(self) -> list[dict]:
        """Return all runs sorted newest first (last_wall_time desc, tie-break mtime desc)."""
        with self._lock:
            self.refresh()
            sorted_runs = sorted(
                self._runs.values(),
                key=lambda r: (r.last_wall_time, r.max_mtime_ns, r.run_name),
                reverse=True,
            )
            results: list[dict] = []
            for r in sorted_runs:
                branches = _build_branches(r)
                default = len(branches) or 1
                results.append(
                    {
                        "run": r.run_name,
                        "last_wall_time": r.last_wall_time,
                        "max_step": branches[-1].max_step if branches else None,
                        "tags": sorted(r.tags, key=tag_sort_key),
                        "branches": [
                            {
                                "id": b.id,
                                "start_wall_time": b.files[0].first_wall_time,
                                "max_step": b.max_step,
                                "is_default": b.id == default,
                            }
                            for b in branches
                        ],
                        "default_branch": default,
                    }
                )
            return results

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
        requests: list[tuple],
        max_points: int = 1500,
    ) -> list[dict]:
        """Return deduplicated and LTTB-downsampled series for requested (run, tag, after_step, branch)."""
        with self._lock:
            self.refresh()
            results: list[dict] = []
            for run_name, tag, after_step, branch in requests:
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

                # Lazy-loads the run's series only when requested
                full_pts = self._series(run_state, branch, tag)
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

    def get_raw_points(self, run_name: str, tag: str, branch: int | None = None) -> list:
        """Full raw (step, value, wall_time, rel_time) points, no LTTB."""
        with self._lock:
            self.refresh()
            run_state = self._runs.get(run_name)
            if run_state is None:
                return []
            return list(self._series(run_state, branch, tag))

    def get_health(self) -> dict:
        with self._lock:
            self.refresh()
            return {
                "status": "ok",
                "run_count": len(self._runs),
                "last_scan_time": self._last_scan_time,
            }
