"""tfevents parsing, kept free of torch / numba so spawn workers start fast."""

from __future__ import annotations

import logging

import numpy as np
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

logger = logging.getLogger(__name__)

# Series containing a value beyond this magnitude are skipped at load time:
# their squares overflow float32 statistics such as np.std.
MAX_ABS_VALUE = 1e15


def _segments_from_events(
    wall: np.ndarray, step: np.ndarray, value: np.ndarray, min_length: int
) -> tuple[list[tuple[int, np.ndarray]], int]:
    """Cuts one (run, tag) event stream into series.

    Events are in wall_time order; a step that decreases relative to
    the previous event (rewind) closes the current series. Within a
    series events are sorted by step and deduplicated by step keeping
    the latest wall_time. Returns ([(segment_index, float32 values)],
    skipped_extreme). Segment indices count every segment of the
    stream, dropped ones included, so identities are stable.
    """
    order = np.argsort(wall, kind="stable")
    wall, step, value = wall[order], step[order], value[order]
    cuts = np.nonzero(np.diff(step) < 0)[0] + 1
    out: list[tuple[int, np.ndarray]] = []
    skipped_extreme = 0
    bounds = np.concatenate([[0], cuts, [len(step)]])
    for seg in range(len(bounds) - 1):
        a, b = bounds[seg], bounds[seg + 1]
        if b - a < min_length:
            continue
        v = value[a:b]
        if not np.all(np.isfinite(v)) or np.max(np.abs(v)) > MAX_ABS_VALUE:
            skipped_extreme += 1
            continue
        o = np.lexsort((wall[a:b], step[a:b]))  # by step, then wall_time
        s = step[a:b][o]
        keep = np.append(s[1:] != s[:-1], True)  # last of each step = latest
        values = v[o][keep].astype(np.float32)
        if len(values) < min_length or np.std(values) < 1e-8:
            continue
        out.append((seg, values))
    return out, skipped_extreme


def _load_run_dir(
    args: tuple[str, list[str], int, list[str] | None, dict[str, int]],
) -> tuple[str, list[tuple[str, int, np.ndarray]], list[str], int]:
    """Worker: parses all event files of one run directory and merges
    them per tag into series (see _segments_from_events).

    Returns (dir, [(tag, segment, values)], errors, skipped_extreme).
    """
    dir_str, files, min_length, tag_keywords, size_guidance = args
    cols: dict[str, list[np.ndarray]] = {}
    errors: list[str] = []
    for f in files:
        try:
            ea = EventAccumulator(f, size_guidance=size_guidance)
            ea.Reload()
        except Exception as e:
            errors.append(f"Failed to load {f}: {e}")
            continue
        for tag in ea.Tags().get("scalars", []):
            if tag_keywords and not any(k in tag for k in tag_keywords):
                continue
            try:
                events = ea.Scalars(tag)
            except Exception as e:
                logger.warning("Failed to read tag '%s' in %s: %s", tag, f, e)
                continue
            if events:
                cols.setdefault(tag, []).append(
                    np.array(
                        [(e.wall_time, e.step, e.value) for e in events],
                        dtype=np.float64,
                    )
                )
    series: list[tuple[str, int, np.ndarray]] = []
    skipped = 0
    for tag in sorted(cols):
        a = np.concatenate(cols[tag])
        segs, n_skip = _segments_from_events(
            a[:, 0], a[:, 1].astype(np.int64), a[:, 2], min_length
        )
        skipped += n_skip
        series.extend((tag, seg, v) for seg, v in segs)
    return dir_str, series, errors, skipped
