"""Two-tier persistent disk cache and multiprocessing worker for instant startup.

Tier 1 — Lightweight SQLite metadata index (`meta_index.sqlite` in cache_dir):
    Stores `(run_name, filename, size, mtime_ns, max_wall_time, max_step, tags_json,
    min_step, first_wall_time)`.
    On warm startup, unchanged files (matching `size` and `mtime_ns`) are resolved
    in a single SQL query with ZERO event-file reads and ZERO series decompression.

Tier 2 — Per-event-file compressed series cache (`<hash>.bin` in cache_dir):
    Loaded lazily on demand only when a run's series data is actually requested
    by `/api/series`.

All cache files live outside `logdir` so `logdir` remains strictly read-only.
"""

from __future__ import annotations

import hashlib
import json
import os
import pickle
import sqlite3
import tempfile
import zlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from app.tfevents import read_event_file_incremental

CACHE_FORMAT_VERSION = 3


@dataclass(slots=True)
class CachedFileMeta:
    run_name: str
    filename: str
    size: int
    mtime_ns: int
    max_wall_time: float
    max_step: int | None
    tags: list[str]
    min_step: int | None = None
    first_wall_time: float = 0.0


def default_cache_dir_for_logdir(resolved_root: Path) -> Path:
    """Return a deterministic cache directory outside logdir."""
    xdg = os.environ.get("XDG_CACHE_HOME")
    base = Path(xdg) if xdg else Path.home() / ".cache"
    digest = hashlib.sha256(str(resolved_root).encode("utf-8")).hexdigest()[:16]
    return base / "tb_mobile_viewer" / digest


def _cache_file_path(cache_dir: Path, run_name: str, filename: str) -> Path:
    key = hashlib.sha256(f"{run_name}\0{filename}".encode("utf-8")).hexdigest()[:24]
    return cache_dir / f"{key}.bin"


class MetaIndexCache:
    """Fast SQLite index mapping (run, filename) -> (size, mtime_ns, metadata)."""

    def __init__(self, cache_dir: Path | None) -> None:
        self.cache_dir = cache_dir
        self._db_path = (cache_dir / "meta_index.sqlite") if cache_dir is not None else None
        if self._db_path is not None:
            self._init_db()

    def _connect(self) -> sqlite3.Connection:
        assert self._db_path is not None
        self._db_path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(str(self._db_path), timeout=10.0)
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA synchronous=NORMAL;")
        return conn

    def _init_db(self) -> None:
        try:
            with self._connect() as conn:
                conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS file_meta_v4 (
                        run_name TEXT NOT NULL,
                        filename TEXT NOT NULL,
                        size INTEGER NOT NULL,
                        mtime_ns INTEGER NOT NULL,
                        max_wall_time REAL NOT NULL,
                        max_step INTEGER,
                        tags_json TEXT NOT NULL,
                        format_version INTEGER NOT NULL,
                        min_step INTEGER,
                        first_wall_time REAL NOT NULL,
                        PRIMARY KEY (run_name, filename)
                    )
                    """
                )
        except sqlite3.Error:
            pass

    def load_all(self) -> dict[tuple[str, str], CachedFileMeta]:
        if self._db_path is None or not self._db_path.is_file():
            return {}
        out: dict[tuple[str, str], CachedFileMeta] = {}
        try:
            with self._connect() as conn:
                rows = conn.execute(
                    """
                    SELECT run_name, filename, size, mtime_ns, max_wall_time, max_step, tags_json,
                           min_step, first_wall_time
                    FROM file_meta_v4
                    WHERE format_version = ?
                    """,
                    (CACHE_FORMAT_VERSION,),
                ).fetchall()
            for run_name, filename, size, mtime_ns, max_wt, max_step, tags_json, min_step, first_wt in rows:
                try:
                    tags = json.loads(tags_json)
                    if not isinstance(tags, list):
                        continue
                except Exception:
                    continue
                out[(run_name, filename)] = CachedFileMeta(
                    run_name=run_name,
                    filename=filename,
                    size=int(size),
                    mtime_ns=int(mtime_ns),
                    max_wall_time=float(max_wt),
                    max_step=int(max_step) if max_step is not None else None,
                    tags=tags,
                    min_step=int(min_step) if min_step is not None else None,
                    first_wall_time=float(first_wt),
                )
        except sqlite3.Error:
            return {}
        return out

    def upsert_many(self, items: list[CachedFileMeta]) -> None:
        if self._db_path is None or not items:
            return
        try:
            with self._connect() as conn:
                conn.executemany(
                    """
                    INSERT OR REPLACE INTO file_meta_v4
                        (run_name, filename, size, mtime_ns, max_wall_time, max_step, tags_json, format_version,
                         min_step, first_wall_time)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    [
                        (
                            m.run_name,
                            m.filename,
                            m.size,
                            m.mtime_ns,
                            m.max_wall_time,
                            m.max_step,
                            json.dumps(m.tags),
                            CACHE_FORMAT_VERSION,
                            m.min_step,
                            m.first_wall_time,
                        )
                        for m in items
                    ],
                )
        except sqlite3.Error:
            pass


def load_cached_file_state(
    cache_dir: Path | None,
    run_name: str,
    filename: str,
) -> dict[str, Any] | None:
    """Load cached per-event-file parsed series state from disk if valid."""
    if cache_dir is None:
        return None
    path = _cache_file_path(cache_dir, run_name, filename)
    if not path.is_file():
        return None
    try:
        raw = zlib.decompress(path.read_bytes())
        data = pickle.loads(raw)
        if not isinstance(data, dict) or data.get("v") != CACHE_FORMAT_VERSION:
            return None
        if data.get("run") != run_name or data.get("filename") != filename:
            return None
        return data
    except Exception:
        return None


def save_cached_file_state(
    cache_dir: Path | None,
    run_name: str,
    filename: str,
    size: int,
    mtime_ns: int,
    offset: int,
    next_seq_index: int,
    max_wall_time: float,
    tag_steps: dict[str, dict[int, tuple[float, int, float]]],
) -> None:
    """Atomically write compressed per-event-file state to disk cache."""
    if cache_dir is None:
        return
    try:
        cache_dir.mkdir(parents=True, exist_ok=True)
        target = _cache_file_path(cache_dir, run_name, filename)
        payload = zlib.compress(
            pickle.dumps(
                {
                    "v": CACHE_FORMAT_VERSION,
                    "run": run_name,
                    "filename": filename,
                    "size": size,
                    "mtime_ns": mtime_ns,
                    "offset": offset,
                    "next_seq_index": next_seq_index,
                    "max_wall_time": max_wall_time,
                    "tag_steps": tag_steps,
                },
                protocol=pickle.HIGHEST_PROTOCOL,
            ),
            level=1,
        )
        fd, tmp_name = tempfile.mkstemp(dir=str(cache_dir), suffix=".tmp")
        try:
            os.write(fd, payload)
            os.close(fd)
            os.replace(tmp_name, target)
        except Exception:
            try:
                os.close(fd)
            except OSError:
                pass
            try:
                os.unlink(tmp_name)
            except OSError:
                pass
    except OSError:
        pass


def index_event_file_worker(
    args: tuple[str, str, str, int, int, str | None],
) -> CachedFileMeta:
    """Top-level picklable worker for ProcessPoolExecutor startup indexing.

    Parses the event file (resuming from disk cache offset if appended),
    writes the full parsed state to the per-file disk cache, and returns
    ONLY lightweight metadata (`CachedFileMeta`)
    so startup stays fast and memory-light even across 100+ large runs.
    """
    run_name, filename, fpath_str, size, mtime_ns, cache_dir_str = args
    fpath = Path(fpath_str)
    cache_dir = Path(cache_dir_str) if cache_dir_str else None

    cached = load_cached_file_state(cache_dir, run_name, filename)
    offset = 0
    next_seq = 0
    max_wt = 0.0
    tag_steps: dict[str, dict[int, tuple[float, int, float]]] = {}

    if cached is not None:
        c_size = int(cached["size"])
        c_mtime = int(cached["mtime_ns"])
        c_offset = int(cached["offset"])
        if c_size == size and c_mtime == mtime_ns and c_offset == size:
            tag_steps = cached["tag_steps"]
            max_wt = float(cached["max_wall_time"])
            return _file_meta(run_name, filename, size, mtime_ns, max_wt, tag_steps)
        if size >= c_offset:
            offset = c_offset
            next_seq = int(cached["next_seq_index"])
            max_wt = float(cached["max_wall_time"])
            tag_steps = cached["tag_steps"]

    records, new_offset, new_seq = read_event_file_incremental(
        fpath,
        offset=offset,
        start_seq_index=next_seq,
        verify_crc=True,
    )

    if records:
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

    save_cached_file_state(
        cache_dir=cache_dir,
        run_name=run_name,
        filename=filename,
        size=size,
        mtime_ns=mtime_ns,
        offset=new_offset,
        next_seq_index=new_seq,
        max_wall_time=max_wt,
        tag_steps=tag_steps,
    )

    return _file_meta(run_name, filename, size, mtime_ns, max_wt, tag_steps)


def step_bounds(
    tag_steps: dict[str, dict[int, tuple[float, int, float]]],
) -> tuple[int | None, int | None, float]:
    """(min_step, max_step, first_wall_time) across all tags of one event file."""
    filled = [steps for steps in tag_steps.values() if steps]
    if not filled:
        return None, None, 0.0
    return (
        min(min(steps) for steps in filled),
        max(max(steps) for steps in filled),
        min(min(p[0] for p in steps.values()) for steps in filled),
    )


def _file_meta(
    run_name: str,
    filename: str,
    size: int,
    mtime_ns: int,
    max_wall_time: float,
    tag_steps: dict[str, dict[int, tuple[float, int, float]]],
) -> CachedFileMeta:
    min_step, max_step, first_wall_time = step_bounds(tag_steps)
    return CachedFileMeta(
        run_name=run_name,
        filename=filename,
        size=size,
        mtime_ns=mtime_ns,
        max_wall_time=max_wall_time,
        max_step=max_step,
        tags=sorted(tag_steps),
        min_step=min_step,
        first_wall_time=first_wall_time,
    )
