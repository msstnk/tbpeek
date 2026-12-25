from __future__ import annotations

import faulthandler
import logging
import sys
import traceback

# Enable faulthandler before importing C/C++ extensions to dump tracebacks on native crashes
faulthandler.enable(file=sys.stderr)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    stream=sys.stderr,
    force=True,
)
logger = logging.getLogger(__name__)

import os

# Triton 3.9 warns when TRITON_DEFAULT_FP_FUSION is unset; pin the
# current behavior (fusion enabled) so the warning does not fire.
# Must be set before torch/triton is imported.
os.environ.setdefault("TRITON_DEFAULT_FP_FUSION", "1")

import argparse
import json
import random
import math

from pathlib import Path

import numpy as np
import torch
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
from torch.utils.data import DataLoader, Dataset
from torch.utils.data.dataloader import default_collate

from model import (
    TrendHead,
    TrendPredictor,
    export_head_onnx,
    export_onnx,
    laplace_nll_loss,
)

# Series containing a value beyond this magnitude are skipped at load time:
# their squares overflow float32 statistics such as np.std.
MAX_ABS_VALUE = 1e15

# Length of the raw-tail conditioning vector fed to TrendHead: the
# last HEAD_TAIL_LEN normalized prefix values, minus the tail
# reference the targets are centered by. Must match
# TrendHead.TAIL_LEN.
HEAD_TAIL_LEN = 64


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


from concurrent.futures import ProcessPoolExecutor, as_completed
import multiprocessing as mp
import os


def collate_skip_none(batch: list[tuple | None]):
    """Filters out None items before default_collate and logs if any are missing."""
    none_count = sum(1 for item in batch if item is None)
    if none_count:
        logger.warning("Dropped %d None items in batch of %d.", none_count, len(batch))
    valid_batch = [item for item in batch if item is not None]
    if not valid_batch:
        raise RuntimeError(f"All {len(batch)} items in the current batch were None.")
    return default_collate(valid_batch)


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


_CACHE_NAME = "tfevents_series"


def _tfevents_fingerprint(
    logs_dir: str | Path,
    min_length: int,
    tag_keywords: list[str] | None,
    max_scalars_per_tag: int,
    event_files: list[Path] | None = None,
) -> dict:
    """Scan parameters plus [path, size_bytes, mtime_ns] per source file.

    Round-trips through JSON so it compares equal to a stored fingerprint.
    """
    if event_files is None:
        event_files = sorted(Path(logs_dir).rglob("events.out.tfevents.*"))
    sources = []
    for ef in event_files:
        st = os.stat(ef)
        sources.append([str(ef), st.st_size, st.st_mtime_ns])
    return json.loads(
        json.dumps(
            {
                "params": {
                    "logs_dir": str(logs_dir),
                    "min_length": min_length,
                    "tag_keywords": tag_keywords,
                    "max_scalars_per_tag": max_scalars_per_tag,
                    "merge": "dir-rewind-v1",
                },
                "sources": sources,
            }
        )
    )


def _fingerprint_diff(old: dict | None, new: dict) -> str | None:
    """Returns a human-readable reason the fingerprints differ, or None."""
    if old is None:
        return "cache has no fingerprint"
    if old["params"] != new["params"]:
        return f"scan parameters changed: {old['params']} -> {new['params']}"
    o = {r[0]: r for r in old["sources"]}
    n = {r[0]: r for r in new["sources"]}
    added, removed = sorted(n.keys() - o.keys()), sorted(o.keys() - n.keys())
    changed = sorted(k for k in n.keys() & o.keys() if n[k] != o[k])
    if added or removed or changed:
        return (
            f"source files differ: {len(added)} added, {len(removed)} removed, "
            f"{len(changed)} changed (size/mtime)"
        )
    return None


# Series identity: (run directory, tag, segment index).
SeriesId = tuple[str, str, int]


def _save_series_cache(
    series: list[np.ndarray], ids: list[SeriesId], cache_dir: Path, fingerprint: dict
) -> None:
    """Writes all series concatenated as float32 (<name>.f32) plus a JSON
    index (<name>.json: fingerprint and [dir, tag, segment, offset,
    length] per series). The JSON is written last; its presence marks a
    complete cache."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    data_p = cache_dir / f"{_CACHE_NAME}.f32"
    index_p = cache_dir / f"{_CACHE_NAME}.json"
    index_p.unlink(missing_ok=True)
    rows, offset = [], 0
    with data_p.open("wb") as f:
        for s, (d, tag, seg) in zip(series, ids, strict=True):
            f.write(np.ascontiguousarray(s, dtype=np.float32).tobytes())
            rows.append([d, tag, seg, offset, len(s)])
            offset += len(s)
    index_p.write_text(json.dumps({"fingerprint": fingerprint, "series": rows}))
    logger.info("Saved tfevents cache to: %s (%d series)", data_p, len(rows))


def _load_series_cache(
    cache_dir: Path, fingerprint: dict
) -> tuple[list[np.ndarray], list[SeriesId]] | None:
    """Memory-maps the cache written by _save_series_cache; series are
    read-only views into the map (never write into them). Returns None
    (after logging why) if the fingerprint does not match."""
    data_p = cache_dir / f"{_CACHE_NAME}.f32"
    index = json.loads((cache_dir / f"{_CACHE_NAME}.json").read_text())
    diff = _fingerprint_diff(index.get("fingerprint"), fingerprint)
    if diff is not None:
        logger.info("Cache %s rejected: %s. Rescanning.", data_p, diff)
        return None
    mm = np.memmap(data_p, dtype=np.float32, mode="r")
    series = [mm[o : o + n] for _, _, _, o, n in index["series"]]
    ids = [(d, t, s) for d, t, s, _, _ in index["series"]]
    return series, ids


def load_tfevents_series(
    logs_dir: str | Path,
    min_length: int = 32,
    tag_keywords: list[str] | None = None,
    cache_dir: str | Path | None = None,
    max_scalars_per_tag: int = 0,
    num_workers: int | None = None,
) -> tuple[list[np.ndarray], list[SeriesId]]:
    """
    Recursively scans events.out.tfevents.* under logs_dir with multiple
    processes. Files are grouped by parent directory (one directory =
    one run) and merged per tag into series (see _segments_from_events).
    Returns (series, ids) with ids[i] = (directory, tag, segment).
    """
    fingerprint = None
    if cache_dir is not None:
        cdir = Path(cache_dir)
        if (cdir / f"{_CACHE_NAME}.json").exists() and Path(logs_dir).exists():
            logger.info("Loading cached tfevents data from: %s", cdir)
            try:
                fingerprint = _tfevents_fingerprint(
                    logs_dir, min_length, tag_keywords, max_scalars_per_tag
                )
                loaded = _load_series_cache(cdir, fingerprint)
                if loaded is not None:
                    logger.info("Loaded %d scalar series (cache, mmap).", len(loaded[0]))
                    return loaded
            except Exception as e:
                logger.warning(
                    "Failed to read cache %s (%s). Rebuilding from raw files.", cdir, e
                )

    logs_path = Path(logs_dir)
    if not logs_path.exists():
        raise FileNotFoundError(f"Logs directory does not exist: {logs_path.resolve()}")

    event_files = sorted(logs_path.rglob("events.out.tfevents.*"))
    if not event_files:
        raise FileNotFoundError(
            f"No events.out.tfevents.* files found under: {logs_path.resolve()}"
        )

    if cache_dir is not None and fingerprint is None:
        fingerprint = _tfevents_fingerprint(
            logs_dir, min_length, tag_keywords, max_scalars_per_tag, event_files
        )

    by_dir: dict[str, list[str]] = {}
    for ef in event_files:
        by_dir.setdefault(str(ef.parent), []).append(str(ef))

    cpu_count = os.cpu_count() or 4
    workers = max(1, min(num_workers or min(cpu_count, 8), len(by_dir)))

    size_guidance = {
        "scalars": max_scalars_per_tag,
        "images": 1,
        "audio": 1,
        "histograms": 1,
        "compressedHistograms": 1,
        "tensors": 1,
    }

    logger.info(
        "Found %d tfevents files in %d run directories under %s. "
        "Loading with %d worker processes...",
        len(event_files),
        len(by_dir),
        logs_path,
        workers,
    )

    tasks = [
        (d, files, min_length, tag_keywords, size_guidance)
        for d, files in sorted(by_dir.items())
    ]

    results: dict[str, list[tuple[str, int, np.ndarray]]] = {}
    total_skipped_extreme = 0
    failed_files = 0
    completed = 0

    mp_ctx = mp.get_context("spawn")
    with ProcessPoolExecutor(max_workers=workers, mp_context=mp_ctx) as executor:
        futures = [executor.submit(_load_run_dir, t) for t in tasks]
        for future in as_completed(futures):
            completed += 1
            d, dir_series, errors, n_skipped_extreme = future.result()
            total_skipped_extreme += n_skipped_extreme
            failed_files += len(errors)
            for err in errors:
                logger.warning("%s", err)
            results[d] = dir_series
            if completed == 1 or completed % 50 == 0 or completed == len(tasks):
                logger.info("[%d/%d] Parsed run directories", completed, len(tasks))

    # Deterministic order regardless of completion order.
    series: list[np.ndarray] = []
    ids: list[SeriesId] = []
    for d in sorted(results):
        for tag, seg, v in results[d]:
            series.append(v)
            ids.append((d, tag, seg))

    logger.info(
        "Finished loading: %d valid scalar series from %d run directories "
        "(failed files: %d).",
        len(series),
        len(by_dir),
        failed_files,
    )
    logger.info(
        "Skipped %d series with non-finite or extreme values (|value| > %g).",
        total_skipped_extreme,
        MAX_ABS_VALUE,
    )
    if not series:
        raise ValueError(
            f"No valid scalar series (>= {min_length} steps) found under: {logs_path.resolve()}"
        )

    if cache_dir is not None:
        _save_series_cache(series, ids, Path(cache_dir), fingerprint)
        # Serve the freshly written map so memory behaves the same as a cache hit.
        loaded = _load_series_cache(Path(cache_dir), fingerprint)
        if loaded is not None:
            return loaded
    return series, ids


def split_series(
    series: list[np.ndarray], val_ratio: float, seed: int
) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """Randomly assigns whole series (the run x tag units) to train/val.

    Seeded by `seed`; the same tag in a different run is an independent
    unit and may land on either side.
    """
    if len(series) < 2:
        raise ValueError("Need at least 2 valid series to split into train/val.")
    idx = list(range(len(series)))
    random.Random(seed).shuffle(idx)
    val_count = min(max(1, int(round(len(idx) * val_ratio))), len(idx) - 1)
    val = [series[i] for i in sorted(idx[:val_count])]
    train = [series[i] for i in sorted(idx[val_count:])]
    logger.info("Split by series: Train=%d, Val=%d", len(train), len(val))
    return train, val


def instance_norm_scale(values: np.ndarray) -> float:
    """Scale of the instance-normalization frame.

    The frame centers a prefix by its mean and scales by the
    p90 - p10 interpercentile range of the prefix values: unlike
    the std, the range is not inflated by the spikes and heavy
    tails common in scalar training curves, and for plateau/step
    series it measures the level spread the forecaster actually
    has to cover. Fallbacks, in order: the population std when
    the range is 0 (a majority-plateau prefix, whose p90 and p10
    sit on the same level), then 1.0 for a constant prefix.
    """
    p90, p10 = np.percentile(values, [90.0, 10.0])
    scale = float(p90 - p10)
    if scale == 0.0:
        scale = float(np.std(values))
    if scale == 0.0:
        scale = 1.0
    return scale


# ---------------------------------------------------------------------------
# Numba acceleration for the per-sample construction hot path.
#
# The dense dataset rebuilds causal patch frames and per-position
# targets from raw series points on every draw; both are scalar
# loops over up to 12,800 points and dominate worker CPU. The njit
# kernels below reproduce the numpy reference implementations
# (kept alongside, and selected when numba is unavailable or
# TREND_PRED_NUMBA=0) value-for-value: the sorted prefix buffer holds exactly
# the order statistics np.partition would place, the running prefix
# sums follow np.cumsum's sequential order, and future cumsums are
# sequential scans just like np.cumsum. The one deviation is the
# population-std fallback (zero p90-p10 range), where np.std's
# pairwise summation is approximated by a sequential two-pass sum;
# measured differences are at the 1e-13 relative level (see
# .local/verify_numba_cache.py).
# ---------------------------------------------------------------------------
from collections import OrderedDict

try:
    from numba import njit as _njit

    _NUMBA_AVAILABLE = True
except Exception:
    _NUMBA_AVAILABLE = False

USE_NUMBA = _NUMBA_AVAILABLE and os.environ.get("TREND_PRED_NUMBA", "1") != "0"

if _NUMBA_AVAILABLE:

    @_njit(cache=True)
    def _causal_patch_frames_kernel(v, patch_size, means, scales):
        n = v.shape[0]
        n_patches = means.shape[0]
        # Prefix values kept sorted: each boundary sorts only the new
        # patch and merges it in from the back (in place).
        buf = np.empty(n, dtype=np.float64)
        total = 0.0
        prev_e = 0
        for j in range(n_patches):
            e = patch_size * (j + 1)
            if e > n:
                e = n
            for t in range(prev_e, e):
                total += v[t]
            new = np.sort(v[prev_e:e])
            a = prev_e - 1
            b = e - prev_e - 1
            o = e - 1
            while b >= 0:
                if a >= 0 and buf[a] > new[b]:
                    buf[o] = buf[a]
                    a -= 1
                else:
                    buf[o] = new[b]
                    b -= 1
                o -= 1
            prev_e = e
            means[j] = total / e
            r10 = 0.10 * (e - 1)
            r90 = 0.90 * (e - 1)
            k10 = int(r10)
            k10h = k10 + 1
            if k10h > e - 1:
                k10h = e - 1
            k90 = int(r90)
            k90h = k90 + 1
            if k90h > e - 1:
                k90h = e - 1
            f10 = r10 - k10
            f90 = r90 - k90
            p10 = buf[k10] * (1.0 - f10) + buf[k10h] * f10
            p90 = buf[k90] * (1.0 - f90) + buf[k90h] * f90
            scale = p90 - p10
            if scale == 0.0:
                m = total / e
                ss = 0.0
                for t in range(e):
                    d = v[t] - m
                    ss += d * d
                scale = math.sqrt(ss / e)
            if scale == 0.0:
                scale = 1.0
            scales[j] = scale

    @_njit(cache=True)
    def _apply_patch_frames_kernel(v, means, scales, patch_size, out):
        n = v.shape[0]
        for j in range(means.shape[0]):
            s = j * patch_size
            e = s + patch_size
            if e > n:
                e = n
            m = means[j]
            sc = scales[j]
            for t in range(s, e):
                x = (v[t] - m) / sc
                if x > 10.0:
                    x = 10.0
                elif x < -10.0:
                    x = -10.0
                out[t] = x

    @_njit(cache=True)
    def _round_half_even(x):
        """np.round / Python round semantics (half to even) for
        x >= 0, as an integer-valued float."""
        fl = math.floor(x)
        frac = x - fl
        if frac > 0.5:
            return fl + 1.0
        if frac < 0.5:
            return fl
        half = fl * 0.5
        if half == math.floor(half):
            return fl
        return fl + 1.0

    @_njit(cache=True)
    def _seg_means_into(fc, fut_len, h, chunks, bnd, out):
        """Segment means of the future from its cumsum fc, with
        boundaries floor(h * k / chunks) clipped to fut_len --
        the numpy seg_means in _dense_position_targets."""
        for k in range(chunks + 1):
            b = (h * k) // chunks
            if b > fut_len:
                b = fut_len
            bnd[k] = b
        for k in range(chunks):
            cnt = bnd[k + 1] - bnd[k]
            if cnt < 1:
                cnt = 1
            out[k] = (fc[bnd[k + 1]] - fc[bnd[k]]) / cnt

    @_njit(cache=True)
    def _dense_targets_kernel(
        span,
        means,
        scales,
        w,
        ratio,
        patch_size,
        num_chunks,
        min_points_per_chunk,
        min_in_len,
        tail_len,
        valid,
        horizon,
        in_len,
        deltas,
        lev16,
        lev64,
        level_valid,
        tail,
        env_lo,
        env_hi,
        env_valid,
    ):
        span_len = span.shape[0]
        n_positions = valid.shape[0]
        fc = np.empty(span_len + 1, dtype=np.float64)
        fv = np.empty(span_len, dtype=np.float64)
        bnd = np.empty(65, dtype=np.int64)
        seg = np.empty(64, dtype=np.float64)
        any_valid = False
        for i in range(n_positions):
            L = patch_size * (i + 1)
            in_len[i] = L
            h = int(_round_half_even(ratio * L))
            horizon[i] = h
            ok = (L >= min_in_len) and (L + h <= span_len) and (h >= num_chunks)
            valid[i] = ok
            if ok:
                any_valid = True
        if not any_valid:
            last_fit = -1
            for i in range(n_positions):
                L = in_len[i]
                if L >= min_in_len and L + num_chunks <= span_len:
                    last_fit = i
            if last_fit >= 0:
                i = last_fit
                hv = int(_round_half_even(ratio * in_len[i]))
                if hv < num_chunks:
                    hv = num_chunks
                maxh = span_len - in_len[i]
                if hv > maxh:
                    hv = maxh
                horizon[i] = hv
                valid[i] = True
        for i in range(n_positions):
            L = in_len[i]
            h = horizon[i]
            mean_i = means[i]
            scale_i = scales[i]
            tail_k = h // (num_chunks * 2)
            if tail_k < 1:
                tail_k = 1
            if tail_k > L:
                tail_k = L
            acc = 0.0
            for t in range(L - tail_k, L):
                x = (span[t] - mean_i) / scale_i
                if x > 10.0:
                    x = 10.0
                elif x < -10.0:
                    x = -10.0
                acc += x
            tail_ref = acc / tail_k
            fut_len = span_len - L
            if fut_len > h:
                fut_len = h
            if fut_len < 0:
                fut_len = 0
            fc[0] = 0.0
            for t in range(fut_len):
                x = (span[L + t] - mean_i) / scale_i
                if x > 10.0:
                    x = 10.0
                elif x < -10.0:
                    x = -10.0
                fv[t] = x
                fc[t + 1] = fc[t] + x
            _seg_means_into(fc, fut_len, h, num_chunks, bnd, seg)
            # Envelope: exact min / max of the framed future points per
            # chunk, tail_ref-relative, NOT clipped (spans +/-20).
            for k in range(num_chunks):
                if bnd[k + 1] > bnd[k]:
                    lo = fv[bnd[k]]
                    hi = lo
                    for t in range(bnd[k] + 1, bnd[k + 1]):
                        if fv[t] < lo:
                            lo = fv[t]
                        if fv[t] > hi:
                            hi = fv[t]
                    env_lo[i, k] = lo - tail_ref
                    env_hi[i, k] = hi - tail_ref
                    env_valid[i, k] = valid[i]
            prev = tail_ref
            for k in range(num_chunks):
                deltas[i, k] = seg[k] - prev
                prev = seg[k]
            _seg_means_into(fc, fut_len, h, 16, bnd, seg)
            for k in range(16):
                lev16[i, k] = seg[k] - tail_ref
            level_valid[i, 0] = h >= 16 * min_points_per_chunk
            _seg_means_into(fc, fut_len, h, 64, bnd, seg)
            for k in range(64):
                lev64[i, k] = seg[k] - tail_ref
            level_valid[i, 1] = h >= 64 * min_points_per_chunk
            # Origin-frame tail: the last tail_len prefix points in
            # frame i (a patch is shorter than tail_len, so w would
            # mix frames); positions before the span start repeat
            # the first point, as render_check pads.
            for t in range(tail_len):
                idx = L - tail_len + t
                if idx < 0:
                    idx = 0
                x = (span[idx] - mean_i) / scale_i
                if x > 10.0:
                    x = 10.0
                elif x < -10.0:
                    x = -10.0
                tail[i, t] = x - tail_ref


def _causal_patch_frames_numpy(
    values: np.ndarray, patch_size: int
) -> tuple[np.ndarray, np.ndarray]:
    v = np.asarray(values, dtype=np.float64)
    n = len(v)
    n_patches = math.ceil(n / patch_size)
    csum = np.concatenate([[0.0], np.cumsum(v)])
    means = np.empty(n_patches, dtype=np.float64)
    scales = np.empty(n_patches, dtype=np.float64)
    buf = np.empty(0, dtype=np.float64)  # sorted prefix values
    prev_e = 0
    for j in range(n_patches):
        e = min(patch_size * (j + 1), n)
        means[j] = csum[e] / e
        new = np.sort(v[prev_e:e])
        buf = np.insert(buf, np.searchsorted(buf, new), new)
        prev_e = e
        r10 = 0.10 * (e - 1)
        r90 = 0.90 * (e - 1)

        def _interp(r: float) -> float:
            lo = int(r)
            hi = min(lo + 1, e - 1)
            f = r - lo
            return float(buf[lo] * (1.0 - f) + buf[hi] * f)

        scale = _interp(r90) - _interp(r10)
        if scale == 0.0:
            scale = float(np.std(v[:e]))
        if scale == 0.0:
            scale = 1.0
        scales[j] = scale
    return means, scales


def _causal_patch_frames_numba(
    values: np.ndarray, patch_size: int
) -> tuple[np.ndarray, np.ndarray]:
    v = np.asarray(values, dtype=np.float64)
    n = len(v)
    n_patches = math.ceil(n / patch_size)
    means = np.empty(n_patches, dtype=np.float64)
    scales = np.empty(n_patches, dtype=np.float64)
    if n_patches:
        _causal_patch_frames_kernel(v, patch_size, means, scales)
    return means, scales


def causal_patch_frames(
    values: np.ndarray, patch_size: int
) -> tuple[np.ndarray, np.ndarray]:
    """Per-patch causal instance-normalization frames.

    Returns (means, scales), float64 arrays of length
    ceil(len(values) / patch_size): entry j is the frame (mean,
    instance_norm_scale) of values[:patch_size * (j + 1)] (clipped
    at the array end) -- the statistics a forecaster standing at
    the end of patch j computes from exactly the points it has
    seen. The percentiles are order statistics of an incrementally
    sorted prefix buffer (each boundary inserts only the new patch)
    with np.percentile's linear interpolation; the std fallback (zero
    p90-p10 range) is np.std on the slice, exactly as
    instance_norm_scale computes it.

    Dispatches to the numba kernel when available (see USE_NUMBA);
    the numpy implementation above is the reference.
    """
    if USE_NUMBA:
        return _causal_patch_frames_numba(values, patch_size)
    return _causal_patch_frames_numpy(values, patch_size)


def _apply_patch_frames_numpy(
    values: np.ndarray,
    means: np.ndarray,
    scales: np.ndarray,
    patch_size: int,
) -> np.ndarray:
    v = np.asarray(values, dtype=np.float64)
    out = np.empty(len(v), dtype=np.float64)
    for j in range(len(means)):
        s = j * patch_size
        e = min(s + patch_size, len(v))
        out[s:e] = (v[s:e] - means[j]) / scales[j]
    return np.clip(out, -10.0, 10.0)


def _apply_patch_frames(
    values: np.ndarray,
    means: np.ndarray,
    scales: np.ndarray,
    patch_size: int,
) -> np.ndarray:
    """Normalize each patch of values by its own frame and clip
    to [-10, 10]. Point t of patch j is (values[t] - means[j]) /
    scales[j]."""
    if USE_NUMBA:
        v = np.asarray(values, dtype=np.float64)
        out = np.empty(len(v), dtype=np.float64)
        _apply_patch_frames_kernel(
            v,
            np.asarray(means, dtype=np.float64),
            np.asarray(scales, dtype=np.float64),
            patch_size,
            out,
        )
        return out
    return _apply_patch_frames_numpy(values, means, scales, patch_size)


def causal_patch_normalize(values: np.ndarray, patch_size: int) -> np.ndarray:
    """Normalize each patch by its own causal frame (see
    causal_patch_frames). Because frame j uses only the points
    up to the end of patch j, changing later points cannot change
    earlier patches' normalized values."""
    means, scales = causal_patch_frames(values, patch_size)
    return _apply_patch_frames(values, means, scales, patch_size)


# Dense (all-position) training supervises only deployment-shaped
# positions: the deployed forecaster is always asked for a horizon
# of 25% of the input points, and only positions whose prefix is at
# least one patch (32 points) long are valid.
DENSE_HORIZON_RATIO = 0.25
DENSE_MIN_IN_LEN = 32


def _dense_position_targets_numpy(
    span: np.ndarray,
    means: np.ndarray,
    scales: np.ndarray,
    w: np.ndarray,
    n_positions: int,
    ratio: float,
    patch_size: int,
    num_chunks: int,
    min_points_per_chunk: int,
) -> dict[str, np.ndarray]:
    """Per-position targets for dense (all-position) training.

    span is the RAW span (float64, after the sign flip): the
    encoder prefix (n_positions * patch_size points) followed by
    the future region. means / scales are the per-patch causal
    frames over the span prefix (causal_patch_frames): frame i is
    the (mean, scale) of span[:patch_size * (i + 1)]. Position i
    ends at point patch_size * (i + 1); its horizon is
    round(ratio * in_len_i), and ALL of its targets are expressed
    in frame i (the origin frame of that prefix): the future
    is normalized by frame i, the
    tail reference is the mean of the last tail_k prefix points
    in frame i, and the head tail vector is the last patch of the
    per-patch-framed prefix w (patch i is normalized by frame i,
    so the slice is in the origin frame by construction) minus
    the tail reference. The constructions are: per-chunk mean
    deltas relative to the tail reference, 16/64 chunk mean level
    targets, per-level validity. Chunk and level boundaries use
    floor(k * horizon / chunks), which equals the
    np.linspace(0, horizon, chunks + 1) truncation exactly for
    these magnitudes (the step is a dyadic rational). Segment
    means come from a float64 cumsum of the position's framed
    future, with ends clipped into the available range (positions
    whose horizon overruns the span are invalid and masked out
    of every loss; their placeholder targets are still computed).

    Position validity: deployment shape -- in_len >=
    DENSE_MIN_IN_LEN, the span must contain in_len + horizon
    points, and horizon >= num_chunks (the floor for out_len).
    If no position qualifies, the horizon of
    the deepest position that fits a num_chunks horizon is clipped
    so at least one position is valid (guaranteed by the dataset's
    minimum series length).
    """
    span_len = len(span)
    in_len = patch_size * (np.arange(n_positions, dtype=np.int64) + 1)
    horizon = np.round(ratio * in_len).astype(np.int64)
    valid = (
        (in_len >= DENSE_MIN_IN_LEN)
        & (in_len + horizon <= span_len)
        & (horizon >= num_chunks)
    )
    if not bool(valid.any()):
        fits = np.nonzero(
            (in_len >= DENSE_MIN_IN_LEN) & (in_len + num_chunks <= span_len)
        )[0]
        i = int(fits[-1])
        horizon[i] = int(
            np.clip(round(ratio * in_len[i]), num_chunks, span_len - in_len[i])
        )
        valid[i] = True

    deltas = np.zeros((n_positions, num_chunks), dtype=np.float64)
    levels: dict[int, np.ndarray] = {
        chunks: np.zeros((n_positions, chunks), dtype=np.float64)
        for chunks in (16, 64)
    }
    level_valid = np.zeros((n_positions, 2), dtype=np.bool_)
    tail = np.zeros((n_positions, HEAD_TAIL_LEN), dtype=np.float64)
    env_lo = np.zeros((n_positions, num_chunks), dtype=np.float64)
    env_hi = np.zeros((n_positions, num_chunks), dtype=np.float64)
    env_valid = np.zeros((n_positions, num_chunks), dtype=np.bool_)

    for i in range(n_positions):
        L = int(in_len[i])
        h = int(horizon[i])
        mean_i = float(means[i])
        scale_i = float(scales[i])

        tail_k = max(1, min(L, h // (num_chunks * 2)))
        tail_ref = float(
            np.mean(np.clip((span[L - tail_k : L] - mean_i) / scale_i, -10.0, 10.0))
        )

        fut = np.clip((span[L : L + h] - mean_i) / scale_i, -10.0, 10.0)
        fc = np.concatenate([[0.0], np.cumsum(fut)])

        def seg_means(chunks: int) -> np.ndarray:
            ks = np.arange(chunks + 1, dtype=np.int64)
            b = np.clip((h * ks) // chunks, 0, len(fut))
            cnt = np.maximum(b[1:] - b[:-1], 1)
            return (fc[b[1:]] - fc[b[:-1]]) / cnt

        chunk_means = seg_means(num_chunks)
        eb = np.clip((h * np.arange(num_chunks + 1)) // num_chunks, 0, len(fut))
        for k in range(num_chunks):
            if eb[k + 1] > eb[k]:
                env_lo[i, k] = fut[eb[k] : eb[k + 1]].min() - tail_ref
                env_hi[i, k] = fut[eb[k] : eb[k + 1]].max() - tail_ref
                env_valid[i, k] = valid[i]
        prev = tail_ref
        for k in range(num_chunks):
            deltas[i, k] = chunk_means[k] - prev
            prev = chunk_means[k]

        for li, chunks in enumerate((16, 64)):
            levels[chunks][i] = seg_means(chunks) - tail_ref
            level_valid[i, li] = h >= chunks * min_points_per_chunk

        # Head tail vector: the last HEAD_TAIL_LEN prefix points in
        # frame i, minus the tail reference; positions before the
        # span start repeat the first point (render_check's padding).
        tidx = np.maximum(np.arange(L - HEAD_TAIL_LEN, L), 0)
        tail[i] = (
            np.clip((span[tidx] - mean_i) / scale_i, -10.0, 10.0) - tail_ref
        )

    return {
        "valid": valid,
        "deltas": np.clip(deltas, -10.0, 10.0).astype(np.float32),
        "y16": np.clip(levels[16], -10.0, 10.0).astype(np.float32),
        "y64": np.clip(levels[64], -10.0, 10.0).astype(np.float32),
        "level_valid": level_valid,
        "tail": np.clip(tail, -10.0, 10.0).astype(np.float32),
        # env targets are tail_ref-relative and unclipped (+/-20)
        "env_lo": env_lo.astype(np.float32),
        "env_hi": env_hi.astype(np.float32),
        "env_valid": env_valid,
        "in_steps": in_len.astype(np.float32),
        "horizon": horizon.astype(np.float32),
    }


def _dense_position_targets_numba(
    span: np.ndarray,
    means: np.ndarray,
    scales: np.ndarray,
    w: np.ndarray,
    n_positions: int,
    ratio: float,
    patch_size: int,
    num_chunks: int,
    min_points_per_chunk: int,
) -> dict[str, np.ndarray]:
    valid = np.zeros(n_positions, dtype=np.bool_)
    horizon = np.zeros(n_positions, dtype=np.int64)
    in_len = np.zeros(n_positions, dtype=np.int64)
    deltas = np.zeros((n_positions, num_chunks), dtype=np.float64)
    lev16 = np.zeros((n_positions, 16), dtype=np.float64)
    lev64 = np.zeros((n_positions, 64), dtype=np.float64)
    level_valid = np.zeros((n_positions, 2), dtype=np.bool_)
    tail = np.zeros((n_positions, HEAD_TAIL_LEN), dtype=np.float64)
    env_lo = np.zeros((n_positions, num_chunks), dtype=np.float64)
    env_hi = np.zeros((n_positions, num_chunks), dtype=np.float64)
    env_valid = np.zeros((n_positions, num_chunks), dtype=np.bool_)
    _dense_targets_kernel(
        np.asarray(span, dtype=np.float64),
        np.asarray(means, dtype=np.float64),
        np.asarray(scales, dtype=np.float64),
        np.asarray(w, dtype=np.float64),
        float(ratio),
        int(patch_size),
        int(num_chunks),
        int(min_points_per_chunk),
        DENSE_MIN_IN_LEN,
        HEAD_TAIL_LEN,
        valid,
        horizon,
        in_len,
        deltas,
        lev16,
        lev64,
        level_valid,
        tail,
        env_lo,
        env_hi,
        env_valid,
    )
    return {
        "valid": valid,
        "deltas": np.clip(deltas, -10.0, 10.0).astype(np.float32),
        "y16": np.clip(lev16, -10.0, 10.0).astype(np.float32),
        "y64": np.clip(lev64, -10.0, 10.0).astype(np.float32),
        "level_valid": level_valid,
        "tail": np.clip(tail, -10.0, 10.0).astype(np.float32),
        # env targets are tail_ref-relative and unclipped (+/-20)
        "env_lo": env_lo.astype(np.float32),
        "env_hi": env_hi.astype(np.float32),
        "env_valid": env_valid,
        "in_steps": in_len.astype(np.float32),
        "horizon": horizon.astype(np.float32),
    }


def _dense_position_targets(
    span: np.ndarray,
    means: np.ndarray,
    scales: np.ndarray,
    w: np.ndarray,
    n_positions: int,
    ratio: float,
    patch_size: int,
    num_chunks: int,
    min_points_per_chunk: int,
) -> dict[str, np.ndarray]:
    """Per-position targets for dense (all-position) training.

    Dispatches to the numba kernel when available (see
    USE_NUMBA); _dense_position_targets_numpy is the reference
    implementation (its docstring specifies the construction).
    """
    if USE_NUMBA:
        return _dense_position_targets_numba(
            span,
            means,
            scales,
            w,
            n_positions,
            ratio,
            patch_size,
            num_chunks,
            min_points_per_chunk,
        )
    return _dense_position_targets_numpy(
        span,
        means,
        scales,
        w,
        n_positions,
        ratio,
        patch_size,
        num_chunks,
        min_points_per_chunk,
    )


class TFEventsDenseDataset(Dataset):
    """Dense (all-position) training samples: one series span,
    supervised at every patch boundary.

    A series is drawn with sqrt(length) weighting; the horizon
    ratio is fixed at 0.25 (the deployed shape) for every
    sequence, and a span of up to
    max_in_steps prefix points plus the future the deepest
    position needs is cut at a random start. The encoder input is
    the per-patch causal frame of the span prefix (patch j
    normalized by the mean and p90-p10 range of the points up to
    its own end), and each
    position's targets are built by _dense_position_targets in
    that position's own frame (the origin frame of that prefix).

    Only the sign-flip augmentation is applied (to the whole span,
    so inputs and targets stay consistent).

    Only deployment-shaped positions are supervised: a position
    is valid only when its prefix is at least DENSE_MIN_IN_LEN
    points (1 patch) long and its 25% horizon fits in the
    span. Series shorter than DENSE_MIN_IN_LEN plus that
    position's horizon (32 + 8 = 40 points) cannot contain
    even the shallowest valid position and are excluded, so every
    sample has at least one supervised position. Dense positions
    are patch boundaries by construction.

    With deterministic=True (validation), __getitem__ uses no
    entropy: the series is idx mod the number of valid series and
    the span start / sign flip come from a generator seeded by
    (seed, idx), so the evaluated span set is identical on every
    pass.

    Returns the raw draw (fixed shapes; build_dense_batch turns a
    collated batch of these into the model inputs / targets on the
    device): span [max_span] float32 (flipped, zero padded),
    span_len, n_positions, means [P] and scales [P] float64 (the
    per-patch causal frames, padded with 0 / 1).
    """

    def __init__(
        self,
        series_list: list[np.ndarray],
        patch_size: int = 32,
        max_patches: int = 256,
        num_chunks: int = 4,
        min_horizon_ratio: float = 0.05,
        max_horizon_ratio: float = 0.50,
        samples_per_epoch: int = 100000,
        seed: int = 42,
        min_points_per_chunk: int = 2,
        cache_size: int = 2048,
        deterministic: bool = False,
    ) -> None:
        self.patch_size = patch_size
        self.max_patches = max_patches
        self.max_in_steps = max_patches * patch_size
        self.max_span = self.max_in_steps + int(
            round(DENSE_HORIZON_RATIO * self.max_in_steps)
        )
        self.num_chunks = num_chunks
        self.min_horizon_ratio = min_horizon_ratio
        self.max_horizon_ratio = max_horizon_ratio
        self.samples_per_epoch = samples_per_epoch
        self.seed = seed
        self.min_points_per_chunk = min_points_per_chunk
        self.deterministic = deterministic

        # Shortest series with one valid position: the 1-patch prefix
        # plus its horizon (a 32-point series has no room for a future).
        min_len = DENSE_MIN_IN_LEN + int(
            round(DENSE_HORIZON_RATIO * DENSE_MIN_IN_LEN)
        )
        self.valid_series = [s for s in series_list if len(s) >= min_len]
        if not self.valid_series:
            raise ValueError(
                f"No series meets the dense minimum length of {min_len} steps."
            )
        lengths = np.array([len(s) for s in self.valid_series], dtype=np.float64)
        weights = np.sqrt(lengths)
        self.sample_probs = weights / weights.sum()

        # Per-worker LRU cache of constructed samples, keyed by
        # (series_idx, start, sign_flip): a draw is fully
        # determined by that triple, and for series no longer
        # than the span cap (the majority) start is always 0, so
        # each such series has exactly two possible samples and
        # repeats across epochs are common. cache_size is per
        # dataset instance -- with num_workers > 0 each worker
        # process holds its own cache. 0 disables the cache.
        self.cache_size = cache_size
        self._sample_cache: OrderedDict[tuple[int, int, bool], tuple] = (
            OrderedDict()
        )
        self.cache_hits = 0
        self.cache_misses = 0

    def __len__(self) -> int:
        return self.samples_per_epoch

    def _cache_lookup(self, key: tuple[int, int, bool]) -> tuple | None:
        if self.cache_size <= 0:
            return None
        value = self._sample_cache.pop(key, None)
        if value is None:
            self.cache_misses += 1
            return None
        self._sample_cache[key] = value
        self.cache_hits += 1
        return value

    def _cache_store(self, key: tuple[int, int, bool], value: tuple) -> None:
        if self.cache_size <= 0:
            return
        self._sample_cache[key] = value
        while len(self._sample_cache) > self.cache_size:
            self._sample_cache.popitem(last=False)

    def __getitem__(self, idx: int) -> tuple:
        if self.deterministic:
            # Validation: a fixed span set, identical on every
            # pass. The series cycles sequentially over the valid
            # series; the span start and the sign flip come from a
            # generator seeded by (seed, idx).
            rng = np.random.default_rng(self.seed + 7919 * idx)
            series_idx = idx % len(self.valid_series)
        else:
            rng = np.random.default_rng()
            series_idx = int(
                rng.choice(len(self.valid_series), p=self.sample_probs)
            )
        series = self.valid_series[series_idx]
        total_len = len(series)

        ratio = DENSE_HORIZON_RATIO
        max_span = self.max_in_steps + int(round(ratio * self.max_in_steps))
        span_len = min(total_len, max_span)
        start = (
            int(rng.integers(0, total_len - span_len + 1))
            if total_len > span_len
            else 0
        )
        flip = bool(rng.random() < 0.5)

        # A cache hit re-wraps the SAME numpy arrays in fresh
        # torch tensors (torch.from_numpy is a view). That is
        # safe: the only consumer of a sample is
        # collate_skip_none -> default_collate, which copies every
        # array into the batch tensor via torch.stack, and nothing
        # in the training path mutates a per-sample tensor in
        # place (.local/verify_numba_cache.py checks both that no
        # in-place ops touch the batch path and that mutating a
        # collated batch leaves the cached arrays untouched).
        key = (series_idx, start, flip)
        sample = self._cache_lookup(key)
        if sample is None:
            sample = self._construct_sample(series, start, span_len, flip, ratio)
            self._cache_store(key, sample)
        return self._wrap_sample(sample)

    def _construct_sample(
        self,
        series: np.ndarray,
        start: int,
        span_len: int,
        flip: bool,
        ratio: float,
    ) -> tuple:
        """The raw draw: the (sign-flipped) span plus its per-patch
        causal frames. Inputs and targets are assembled on the GPU
        by build_dense_batch. The span is a fresh float32 array
        (never a view of the series memmap); negation is exact, so
        the float64 values the GPU sees equal the old float64 span."""
        span = series[start : start + span_len]
        span = -span if flip else span.copy()

        n_positions = min(span_len, self.max_in_steps) // self.patch_size
        prefix_len = n_positions * self.patch_size
        means, scales = causal_patch_frames(
            span[:prefix_len].astype(np.float64), self.patch_size
        )

        span_pad = np.zeros(self.max_span, dtype=np.float32)
        span_pad[:span_len] = span
        means_pad = np.zeros(self.max_patches, dtype=np.float64)
        scales_pad = np.ones(self.max_patches, dtype=np.float64)
        means_pad[:n_positions] = means
        scales_pad[:n_positions] = scales
        return span_pad, span_len, n_positions, means_pad, scales_pad

    @staticmethod
    def _wrap_sample(sample: tuple) -> tuple:
        span, span_len, n_positions, means, scales = sample
        return (
            torch.from_numpy(span),
            torch.tensor(span_len, dtype=torch.int64),
            torch.tensor(n_positions, dtype=torch.int64),
            torch.from_numpy(means),
            torch.from_numpy(scales),
        )


def _smooth_width(v: torch.Tensor, width: int) -> torch.Tensor:
    """Moving average along the last dim with edge replication."""
    if width == 1:
        return v
    pad = width // 2
    padded = torch.nn.functional.pad(v, (pad, pad), mode="replicate")
    return torch.nn.functional.avg_pool1d(
        padded.unsqueeze(1), kernel_size=width, stride=1
    ).squeeze(1)


def _smooth3(v: torch.Tensor) -> torch.Tensor:
    """3-tap moving average along the last dim with edge replication."""
    return _smooth_width(v, 3)


def _roughness(v: torch.Tensor) -> torch.Tensor:
    """Per-sample mean absolute first difference along the last dim."""
    return (v[..., 1:] - v[..., :-1]).abs().mean(dim=-1)


def _wmean(v, w):
    """Weighted mean of v (broadcast against w) with no host sync;
    exactly 0 when every weight is 0."""
    return (v * w).sum() / w.sum().clamp(min=1.0)


def _shape_terms(pred, target, w):
    """Shape terms at the 64-point level.

    L_s1 is the per-position diff-MAE: the mean L1 between the
    predicted curve's first differences and the target's, per
    sample, averaged over the samples valid at this level (weight
    w, float 0/1). It prices every step position individually -- a
    step predicted at the wrong position costs twice, once where it
    is missing and once where it lands. L_s3 is the L1 between the
    per-sample roughness (mean |first difference|) of the
    predicted curve and the target's after width-3 smoothing,
    averaged the same way. Width 9 is diagnostic only (returned,
    not a loss): at that scale a statistic is phase-insensitive,
    so the low-frequency shape is supervised position-exactly by
    the trend loss instead.
    Returns (loss_s1, loss_s3, rough) as tensors (0 when no sample
    is valid), rough = ((pred, tgt), ...) for widths 1, 3, 9.
    """
    d_pred = pred[..., 1:] - pred[..., :-1]
    d_tgt = target[..., 1:] - target[..., :-1]
    loss_s1 = _wmean((d_pred - d_tgt).abs().mean(dim=-1), w)
    rough = []
    loss_s3 = None
    for width in (1, 3, 9):
        a_pred = _roughness(_smooth_width(pred, width))
        a_tgt = _roughness(_smooth_width(target, width))
        rough.append(
            (_wmean(a_pred.detach(), w), _wmean(a_tgt.detach(), w))
        )
        if width == 3:
            loss_s3 = _wmean((a_pred - a_tgt).abs(), w)
    return loss_s1, loss_s3, tuple(rough)


def _masked_l1(pred, target, w):
    """Per-sample mean L1 averaged over valid samples (weight w)."""
    return _wmean((pred - target).abs().mean(dim=-1), w)


def _clip10(a):
    return torch.clamp(a, -10.0, 10.0)


def _select_positions(span_len, n_pos, patch_size, max_patches, num_chunks):
    """CPU (numpy) row selection for the dense loss: the flat
    (sample * max_patches + position) indices of the supervised
    positions, in row-major order -- the same set build_dense_batch
    marks valid (position rule + the clipped-horizon fallback at
    the deepest position that fits num_chunks), computed on the
    host so the GPU never needs nonzero()."""
    p = np.arange(max_patches)
    L = patch_size * (p + 1)
    h = np.round(DENSE_HORIZON_RATIO * L).astype(np.int64)
    sel = []
    for b, (sl, n) in enumerate(zip(span_len.tolist(), n_pos.tolist())):
        m = p < n
        valid = (L >= DENSE_MIN_IN_LEN) & (L + h <= sl) & (h >= num_chunks) & m
        if not valid.any():
            fits = (L >= DENSE_MIN_IN_LEN) & (L + num_chunks <= sl) & m
            valid = np.zeros_like(valid)
            if fits.any():
                valid[np.nonzero(fits)[0][-1]] = True
        sel.append(b * max_patches + np.nonzero(valid)[0])
    return np.concatenate(sel).astype(np.int64)


def build_dense_batch(raw, device, patch_size, max_patches, num_chunks,
                      min_points_per_chunk, pos_chunk=50):
    """Builds the encoder inputs and per-position targets from a
    collated batch of raw draws, on `device`, in float64 -- the
    batched equivalent of _dense_position_targets /
    TFEventsDenseDataset's old CPU construction (same formulas;
    differences are summation-order rounding).

    raw = (span [B, S] f32, span_len [B], n_positions [B],
    means [B, P], scales [B, P]). Positions are processed in chunks
    of pos_chunk to bound the [B, chunk, horizon] working tensors.
    Returns (inputs, targets) as combined_loss_dense expects.
    """
    sel_np = _select_positions(raw[1].numpy(), raw[2].numpy(), patch_size,
                               max_patches, num_chunks)
    sel = torch.from_numpy(sel_np).to(device, non_blocking=True)
    span, span_len, n_pos, means, scales = [
        t.to(device, non_blocking=True) for t in raw
    ]
    span = span.double()
    bsz = span.shape[0]
    P, ps = max_patches, patch_size
    s_total = span.shape[1]
    ratio = DENSE_HORIZON_RATIO
    i64 = torch.int64

    # Encoder input: patch j of the prefix normalized by frame j.
    t_idx = torch.arange(P * ps, device=device)
    in_prefix = t_idx[None, :] < (n_pos * ps)[:, None]
    j_idx = t_idx // ps
    w = _clip10((span[:, : P * ps] - means[:, j_idx]) / scales[:, j_idx])
    w = torch.where(in_prefix, w, torch.zeros((), dtype=w.dtype, device=device))
    prev = torch.cat([w[:, :1], w[:, :-1]], dim=1)
    diff = torch.where(in_prefix, _clip10(w - prev), torch.zeros_like(w))
    x = torch.stack([w, diff], dim=-1)
    x = x.reshape(bsz, P, ps, 2).float()
    pos = torch.arange(P, device=device)
    mask = pos[None, :] < n_pos[:, None]
    last_idx = n_pos - 1

    # Position validity and horizon (deployment shape).
    L = ps * (pos + 1)  # [P]
    h = torch.round(ratio * L.double()).to(i64)[None, :].expand(bsz, P).clone()
    Lb = L[None, :]
    sl = span_len[:, None]
    valid = (Lb >= DENSE_MIN_IN_LEN) & (Lb + h <= sl) & (h >= num_chunks) & mask
    # No valid position: the deepest position that fits a
    # num_chunks horizon gets its horizon clipped to the span.
    need = ~valid.any(dim=1)
    fits = (Lb >= DENSE_MIN_IN_LEN) & (Lb + num_chunks <= sl) & mask
    last_fit = P - 1 - fits.flip(1).to(i64).argmax(dim=1)
    fix = need & fits.any(dim=1)
    hv = torch.clamp(
        torch.round(ratio * L[last_fit].double()).to(i64),
        min=num_chunks,
    )
    hv = torch.minimum(hv, span_len - L[last_fit])
    onehot = (pos[None, :] == last_fit[:, None]) & fix[:, None]
    h = torch.where(onehot, hv[:, None], h)
    valid = valid | onehot

    deltas = torch.zeros(bsz, P, num_chunks, dtype=torch.float64, device=device)
    y16 = torch.zeros(bsz, P, 16, dtype=torch.float64, device=device)
    y64 = torch.zeros(bsz, P, 64, dtype=torch.float64, device=device)
    tail = torch.zeros(bsz, P, HEAD_TAIL_LEN, dtype=torch.float64, device=device)
    env_lo = torch.zeros(bsz, P, num_chunks, dtype=torch.float64, device=device)
    env_hi = torch.zeros_like(env_lo)
    env_ne = torch.zeros(bsz, P, num_chunks, dtype=torch.bool, device=device)
    h_max = int(round(ratio * P * ps))
    k_max = max(1, h_max // (num_chunks * 2))
    t_f = torch.arange(h_max, device=device)
    t_k = torch.arange(k_max, device=device)
    t_tail = torch.arange(HEAD_TAIL_LEN, device=device)

    def seg_means(fc, hh, fut_len, chunks):
        k = torch.arange(chunks + 1, device=device)
        b = torch.minimum((hh[..., None] * k) // chunks, fut_len[..., None])
        cnt = torch.clamp(b[..., 1:] - b[..., :-1], min=1)
        g = fc.gather(2, b)
        return (g[..., 1:] - g[..., :-1]) / cnt

    for a in range(0, P, pos_chunk):
        sl_ = slice(a, min(a + pos_chunk, P))
        Lc = L[sl_][None, :].expand(bsz, -1)  # [B, Pc]
        hc = h[:, sl_]
        mc, sc = means[:, sl_, None], scales[:, sl_, None]

        def framed(idx):  # idx [B, Pc, K] (clamped into the span)
            v = span.unsqueeze(1).expand(-1, idx.shape[1], -1).gather(
                2, idx.clamp(0, s_total - 1)
            )
            return _clip10((v - mc) / sc)

        # tail reference: mean of the last tail_k framed prefix points
        tail_k = torch.clamp(torch.minimum(Lc, hc // (num_chunks * 2)), min=1)
        idx = Lc[..., None] - 1 - t_k
        tv = framed(idx) * (t_k < tail_k[..., None])
        tail_ref = tv.sum(-1) / tail_k  # [B, Pc]

        # future in the position's own frame -> cumsum -> segment means
        fut_len = torch.clamp(torch.minimum(span_len[:, None] - Lc, hc), min=0)
        fv = framed(Lc[..., None] + t_f) * (t_f < fut_len[..., None])
        fc = torch.cat(
            [torch.zeros_like(fv[..., :1]), fv.cumsum(-1)], dim=-1
        )
        seg4 = seg_means(fc, hc, fut_len, num_chunks)
        prev4 = torch.cat([tail_ref[..., None], seg4[..., :-1]], dim=-1)
        deltas[:, sl_] = seg4 - prev4
        # envelope: masked min / max of the framed future per chunk
        kc = torch.arange(num_chunks + 1, device=device)
        eb = torch.minimum((hc[..., None] * kc) // num_chunks, fut_len[..., None])
        for c in range(num_chunks):
            m = (t_f >= eb[..., c, None]) & (t_f < eb[..., c + 1, None])
            ne = m.any(-1)
            lo = torch.where(m, fv, torch.full_like(fv, float("inf"))).amin(-1)
            hi = torch.where(m, fv, torch.full_like(fv, float("-inf"))).amax(-1)
            env_lo[:, sl_, c] = torch.where(ne, lo - tail_ref, torch.zeros_like(lo))
            env_hi[:, sl_, c] = torch.where(ne, hi - tail_ref, torch.zeros_like(hi))
            env_ne[:, sl_, c] = ne
        y16[:, sl_] = seg_means(fc, hc, fut_len, 16) - tail_ref[..., None]
        y64[:, sl_] = seg_means(fc, hc, fut_len, 64) - tail_ref[..., None]

        # head tail: last HEAD_TAIL_LEN points in this frame, minus
        # tail_ref; positions before the span start repeat point 0.
        tidx = (Lc[..., None] - HEAD_TAIL_LEN + t_tail).clamp(min=0)
        tail[:, sl_] = framed(tidx) - tail_ref[..., None]

    mk = mask[..., None]
    level_valid = torch.stack(
        [h >= 16 * min_points_per_chunk, h >= 64 * min_points_per_chunk], dim=-1
    ) & mk
    zf = lambda a: torch.where(mk, _clip10(a), torch.zeros_like(a)).float()
    in_steps = (L[None, :].expand(bsz, -1).float() * mask)
    horizon = (h.float() * mask)
    inputs = (x, mask, last_idx)
    # env targets span +/-20 (clipped points minus tail_ref): never clipped
    env_valid = env_ne & valid[..., None]
    targets = (valid, zf(deltas), zf(y16), zf(y64), level_valid, zf(tail),
               in_steps, horizon, env_lo.float(), env_hi.float(), env_valid,
               sel)
    return inputs, targets


def _unpack_dense_batch(batch, device, cfg):
    """Moves a collated raw batch to the device and builds the dense
    inputs / targets there (see build_dense_batch)."""
    return build_dense_batch(batch, device, **cfg)


@torch.no_grad()
def _env_inclusion(raw, device, env_pred, targets, patch_size, max_patches,
                   num_chunks, pos_chunk=50):
    """Eval diagnostics for the envelope (no grad): over the valid
    positions, (points inside their chunk's [env_lo, env_hi], real
    future points, summed width in raw units, env_valid chunk count).
    The framed future is rebuilt per position chunk as in
    build_dense_batch (frame units; chunk by (h * k) // num_chunks)."""
    span, span_len, _n_pos, means, scales = [t.to(device) for t in raw]
    span = span.double()
    env_lo, env_hi = env_pred
    pos_valid, in_steps, horizon, env_valid = (
        targets[0], targets[6], targets[7], targets[10],
    )
    bsz, P = pos_valid.shape
    ps = patch_size
    h_max = int(round(DENSE_HORIZON_RATIO * P * ps))
    k_max = max(1, h_max // (num_chunks * 2))
    t_f = torch.arange(h_max, device=device)
    t_k = torch.arange(k_max, device=device)
    s_total = span.shape[1]
    hit = n = 0
    width = 0.0
    n_w = 0
    for a in range(0, P, pos_chunk):
        sl_ = slice(a, min(a + pos_chunk, P))
        Lc = in_steps[:, sl_].long()
        hc = horizon[:, sl_].long()
        mc, sc = means[:, sl_, None], scales[:, sl_, None]

        def framed(idx):
            v = span.unsqueeze(1).expand(-1, idx.shape[1], -1).gather(
                2, idx.clamp(0, s_total - 1))
            return _clip10((v - mc) / sc)

        tail_k = torch.clamp(torch.minimum(Lc, hc // (num_chunks * 2)), min=1)
        tail_ref = (framed(Lc[..., None] - 1 - t_k) * (t_k < tail_k[..., None])).sum(-1) / tail_k
        fut_len = torch.clamp(torch.minimum(span_len[:, None] - Lc, hc), min=0)
        fv = framed(Lc[..., None] + t_f)
        kc = torch.arange(num_chunks + 1, device=device)
        eb = torch.minimum((hc[..., None] * kc) // num_chunks, fut_len[..., None])
        c = (t_f[None, None, :, None] >= eb[:, :, None, 1:]).sum(-1).clamp(max=num_chunks - 1)
        lo = (env_lo[:, sl_].double() + tail_ref[..., None]).gather(2, c)
        hi = (env_hi[:, sl_].double() + tail_ref[..., None]).gather(2, c)
        real = (t_f < fut_len[..., None]) & pos_valid[:, sl_, None]
        hit += int((real & (fv >= lo) & (fv <= hi)).sum())
        n += int(real.sum())
        ev = env_valid[:, sl_]
        w = (env_hi[:, sl_] - env_lo[:, sl_]).double() * sc
        width += float(w[ev].sum())
        n_w += int(ev.sum())
    return hit, n, width, n_w


def combined_loss_dense(
    encoder,
    head,
    inputs,
    targets,
    phi_pinv,
    level16_weight: float = 0.5,
    trend_weight: float = 0.5,
    shape_s1_weight: float = 0.5,
    shape_s3_weight: float = 1.0,
    sigma16_weight: float = 1.0,
    env_weight: float = 1.0,
    env_tau_lo: float = 0.05,
    env_tau_hi: float = 0.95,
    want_env: bool = False,
):
    """Dense (all-position) combined loss.

    The encoder trunk runs once per span; the prediction head is
    applied at every patch position with that position's own
    [log in_len, log horizon] conditioning, and the TrendHead runs
    batched over positions with each position's tail vector. The
    FULL combined loss (encoder delta L1 + head L_main, L_16,
    L_trend, shape s1/s3 at their usual weights) is applied at
    every valid position and reduced as a masked mean over valid
    positions; invalid positions contribute exactly nothing (every
    term is either multiplied by the validity mask or row-selected
    by it). Two encoder terms join: L_sigma16 (Laplace NLL of
    y16 around its parent chunk level cumsum(mu), scale sigma[16],
    at sigma16_weight) and L_env (pinball loss of the per-chunk
    min / max envelope, quantiles env_tau_lo / env_tau_hi, at
    env_weight). Returns (total, delta_l1, mae16, mae64, diag, aux, has),
    all values detached 0-d tensors (no host sync): aux =
    (loss_sigma16, loss_env, env_pred) with env_pred = (env_lo,
    env_hi) [B, P, chunks] only with want_env; has = float [3] flags
    (level16 / level64 / envelope term had a valid row).
    """
    x, mask, _last_idx = inputs
    (pos_valid, deltas, y16, y64, level_valid, tail, in_steps, horizon,
     env_lo_t, env_hi_t, env_valid, sel) = targets
    bsz, n_pos = pos_valid.shape

    h = encoder.encode_all(x, mask)
    cond = torch.stack(
        [
            torch.log(torch.clamp(in_steps, min=1.0)),
            torch.log(torch.clamp(horizon, min=1.0)),
        ],
        dim=-1,
    )  # [B, P, 2]
    latent = h + encoder.cond_proj(cond)
    mu, sigma, env_lo, env_hi = encoder.head(latent)  # mu [B, P, nc], sigma [B, P, 16]

    nll_pos = (deltas - mu).abs().mean(dim=-1)  # [B, P]
    loss0 = _wmean(nll_pos, pos_valid.to(nll_pos.dtype))

    # The head runs only on the supervised rows `sel` (built on the
    # host, so nothing here syncs). Every term below is a weighted
    # mean; a term with no valid row is exactly 0.
    rows = sel.numel()
    flat = lambda t: t.reshape(bsz * n_pos, -1)[sel]
    values, trend, _residual = head(flat(latent), flat(mu), flat(tail))
    y16f = flat(y16)
    y64f = flat(y64)
    valid16 = flat(level_valid[..., 0:1]).squeeze(-1).float()
    valid64 = flat(level_valid[..., 1:2]).squeeze(-1).float()

    total = loss0

    loss_main = _masked_l1(values, y64f, valid64)
    total = total + loss_main

    pooled16 = values.view(rows, 16, 4).mean(dim=-1)
    loss16 = _masked_l1(pooled16, y16f, valid16)
    total = total + level16_weight * loss16

    # sigma16: each sub-chunk's level around its parent chunk's level
    mu_sel = flat(mu)
    center16 = torch.cumsum(mu_sel, dim=-1).repeat_interleave(
        y16f.shape[-1] // mu_sel.shape[-1], dim=-1
    )
    s16 = torch.clamp(flat(sigma), min=0.05)
    nll16 = torch.log(2.0 * s16) + (y16f - center16).abs() / s16
    loss_sigma16 = _wmean(nll16.mean(dim=-1), valid16)
    total = total + sigma16_weight * loss_sigma16

    # envelope: pinball on the per-chunk min / max (tail_ref-relative)
    ev = flat(env_valid).float()
    u_lo = flat(env_lo_t) - flat(env_lo)
    u_hi = flat(env_hi_t) - flat(env_hi)
    pin = lambda u, tau: u * (tau - (u < 0).to(u.dtype))
    loss_env = _wmean((pin(u_lo, env_tau_lo) + pin(u_hi, env_tau_hi)) / 2.0, ev)
    total = total + env_weight * loss_env

    trend_target = (y64f @ phi_pinv.T) @ head.phi.T
    loss_trend = _masked_l1(trend, trend_target, valid64)
    total = total + trend_weight * loss_trend

    loss_s1, loss_s3, rough = _shape_terms(values, y64f, valid64)
    total = total + shape_s1_weight * loss_s1 + shape_s3_weight * loss_s3

    # has: which terms had any valid row (evaluate averages only over
    # the batches where a term exists, as the old None-returns did)
    has = torch.stack([valid16.sum() > 0, valid64.sum() > 0, ev.sum() > 0]).float()
    d = lambda t: t.detach()
    aux = (
        d(loss_sigma16),
        d(loss_env),
        (env_lo.detach(), env_hi.detach()) if want_env else None,
    )
    diag = (d(loss_s1), d(loss_s3), d(loss_trend), rough)
    return (total, d(loss0), d(loss16), d(loss_main), diag, aux, has)


@torch.no_grad()
def evaluate(
    encoder,
    head,
    loader,
    device,
    phi_pinv,
    batch_cfg,
    level16_weight: float = 0.5,
    trend_weight: float = 0.5,
    shape_s1_weight: float = 0.5,
    shape_s3_weight: float = 1.0,
    sigma16_weight: float = 1.0,
    env_weight: float = 1.0,
    env_tau_lo: float = 0.05,
    env_tau_hi: float = 0.95,
):
    """Returns (combined val loss, delta L1, mae16, mae64, diag, env).

    The loader yields dense spans (a fixed set, see
    TFEventsDenseDataset's deterministic mode); every batch is
    scored with combined_loss_dense over all valid positions.
    mae16 / mae64 are the head MAEs at the 16 and 64 levels
    (floats or None). env is (mean L_sigma16, mean L_env, point
    inclusion rate, mean envelope width in raw units) or None
    (inclusion / width from _env_inclusion). diag is (loss_s1, loss_s3, loss_trend,
    rough) averaged over the batches that had valid 64-level
    samples, with rough the per-width (pred, tgt) pairs for
    widths 1, 3, 9, or None.
    """
    encoder.eval()
    head.eval()
    z = lambda: torch.zeros((), dtype=torch.float64, device=device)
    total_sum = nll_sum = mae16_sum = mae64_sum = s16_sum = env_sum = z()
    diag_sum = [z(), z(), z()]
    rough_sum = [[z(), z()] for _ in range(3)]
    has_sum = torch.zeros(3, dtype=torch.float64, device=device)
    pt_hit = pt_n = w_n = 0
    w_sum = 0.0
    for batch in loader:
        inputs, targets = _unpack_dense_batch(batch, device, batch_cfg)
        total, nll0, mae16, mae64, diag, aux, has = combined_loss_dense(
            encoder,
            head,
            inputs,
            targets,
            phi_pinv,
            level16_weight=level16_weight,
            trend_weight=trend_weight,
            shape_s1_weight=shape_s1_weight,
            shape_s3_weight=shape_s3_weight,
            sigma16_weight=sigma16_weight,
            env_weight=env_weight,
            env_tau_lo=env_tau_lo,
            env_tau_hi=env_tau_hi,
            want_env=True,
        )
        # Sums of terms are masked by `has` so an absent term (value 0)
        # does not enter the mean; has_sum counts the batches with it.
        total_sum = total_sum + total.double()
        nll_sum = nll_sum + nll0.double()
        mae16_sum = mae16_sum + mae16.double()
        mae64_sum = mae64_sum + mae64.double()
        s16_sum = s16_sum + aux[0].double()
        env_sum = env_sum + aux[1].double()
        has_sum += has.double()
        diag_sum[0] = diag_sum[0] + diag[0].double()
        diag_sum[1] = diag_sum[1] + diag[1].double()
        diag_sum[2] = diag_sum[2] + diag[2].double()
        for i, (rp, rt) in enumerate(diag[3]):
            rough_sum[i][0] = rough_sum[i][0] + rp.double()
            rough_sum[i][1] = rough_sum[i][1] + rt.double()
        hit, n, wsum, nw = _env_inclusion(
            batch, device, aux[2], targets, batch_cfg["patch_size"],
            batch_cfg["max_patches"], batch_cfg["num_chunks"],
        )
        pt_hit += hit
        pt_n += n
        w_sum += wsum
        w_n += nw
    # one host transfer
    vals = torch.stack(
        [total_sum, nll_sum, mae16_sum, mae64_sum, s16_sum, env_sum,
         *diag_sum, *[t for r in rough_sum for t in r], *has_sum]
    ).tolist()
    (tot, nll, m16, m64, s16, env, d0, d1, d2, *rest) = vals
    rough = rest[:6]
    n16, n64, nev = rest[6:9]
    nb = len(loader)
    diag_avg = (
        (
            d0 / n64,
            d1 / n64,
            d2 / n64,
            tuple((rough[2 * i] / n64, rough[2 * i + 1] / n64) for i in range(3)),
        )
        if n64
        else None
    )
    return (
        tot / nb,
        nll / nb,
        (m16 / n16 if n16 else None),
        (m64 / n64 if n64 else None),
        diag_avg,
        (
            s16 / max(n16, 1),
            env / max(nev, 1),
            pt_hit / pt_n,
            w_sum / max(w_n, 1),
        )
        if pt_n
        else None,
    )


def train(args: argparse.Namespace) -> None:
    set_seed(args.seed)
    torch.set_float32_matmul_precision("high")
    torch.backends.cudnn.allow_tf32 = True
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info(
        "Using device: %s (torch=%s, numpy=%s)",
        device,
        torch.__version__,
        np.__version__,
    )

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    tag_keywords = (
        [t.strip() for t in args.tags.split(",") if t.strip()] if args.tags else None
    )
    min_length = args.patch_size  # one patch is the shortest usable prefix
    cache_dir = None if args.no_cache else Path(__file__).parent / "data" / ".cache"

    series, _ids = load_tfevents_series(
        logs_dir=args.logs_dir,
        min_length=min_length,
        tag_keywords=tag_keywords,
        cache_dir=cache_dir,
        max_scalars_per_tag=args.max_scalars_per_tag,
        num_workers=(args.load_workers if args.load_workers > 0 else None),
    )
    train_series, val_series = split_series(
        series, val_ratio=args.val_ratio, seed=args.seed
    )

    logger.info(
        "Training mode: dense (all-position supervision); the "
        "encoder input is the per-patch causal frame of the raw "
        "normalized span; validation is the dense loss over all "
        "valid positions of a fixed span set"
    )
    train_dataset = TFEventsDenseDataset(
        series_list=train_series,
        patch_size=args.patch_size,
        max_patches=args.max_patches,
        num_chunks=args.num_chunks,
        min_horizon_ratio=args.min_horizon_ratio,
        max_horizon_ratio=args.max_horizon_ratio,
        samples_per_epoch=args.samples_per_epoch,
        seed=args.seed,
        min_points_per_chunk=args.min_points_per_chunk,
        cache_size=args.dense_cache_size,
    )
    val_dataset = TFEventsDenseDataset(
        series_list=val_series,
        patch_size=args.patch_size,
        max_patches=args.max_patches,
        num_chunks=args.num_chunks,
        min_horizon_ratio=args.min_horizon_ratio,
        max_horizon_ratio=args.max_horizon_ratio,
        samples_per_epoch=args.val_samples,
        seed=args.seed + 10000,
        min_points_per_chunk=args.min_points_per_chunk,
        cache_size=0,
        deterministic=True,
    )

    batch_cfg = dict(
        patch_size=args.patch_size,
        max_patches=args.max_patches,
        num_chunks=args.num_chunks,
        min_points_per_chunk=args.min_points_per_chunk,
    )
    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=(device.type == "cuda"),
        collate_fn=collate_skip_none,
        persistent_workers=args.num_workers > 0,
        prefetch_factor=4 if args.num_workers > 0 else None,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=(device.type == "cuda"),
        collate_fn=collate_skip_none,
        persistent_workers=args.num_workers > 0,
        prefetch_factor=4 if args.num_workers > 0 else None,
    )
    model = TrendPredictor(
        patch_size=args.patch_size,
        in_channels=2,
        max_patches=args.max_patches,
        d_model=128,
        n_heads=8,
        n_layers=5,
        ffn_mult=2,
        conv_kernel_size=5,
        num_chunks=args.num_chunks,
        dropout=0.1,
    ).to(device)
    head = TrendHead(latent_dim=128, hidden_dim=args.head_hidden).to(device)
    # Compiled views for training/eval only. The raw modules stay the
    # source for the optimizer, checkpoints and ONNX export. The loss
    # calls encode_all (not forward) on the encoder, so that method is
    # what gets compiled; export uses forward, which is unaffected.
    head_run = head
    if not args.no_compile:
        model.encode_all = torch.compile(model.encode_all, dynamic=True)
        head_run = torch.compile(head, dynamic=True)
    # Least-squares projection of a 64-point target onto the head's
    # cosine basis, precomputed once for the trend loss.
    phi_pinv = torch.linalg.pinv(head.phi.detach().float()).to(device)

    total_params = sum(p.numel() for p in model.parameters()) + sum(
        p.numel() for p in head.parameters()
    )
    logger.info(
        "Models initialized. Total parameters (encoder + head): %s",
        f"{total_params:,}",
    )

    optimizer = torch.optim.AdamW(
        list(model.parameters()) + list(head.parameters()),
        lr=args.lr,
        weight_decay=1e-2,
        fused=device.type == "cuda",
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    pt_path = out_dir / "trend_predictor.pt"
    onnx_path = out_dir / "trend_predictor.onnx"
    head_pt_path = out_dir / "trend_head.pt"
    head_onnx_path = out_dir / "trend_head.onnx"

    best_val_loss = float("inf")
    patience_counter = 0

    for epoch in range(1, args.epochs + 1):
        model.train()
        head.train()
        running_loss = torch.zeros((), device=device)
        for step, batch in enumerate(train_loader, start=1):
            optimizer.zero_grad(set_to_none=True)
            d_inputs, d_targets = _unpack_dense_batch(batch, device, batch_cfg)
            loss, *_ = combined_loss_dense(
                model,
                head_run,
                d_inputs,
                d_targets,
                phi_pinv,
                level16_weight=args.level16_weight,
                trend_weight=args.trend_weight,
                shape_s1_weight=args.shape_s1_weight,
                shape_s3_weight=args.shape_s3_weight,
                sigma16_weight=args.w_sigma16,
                env_weight=args.w_env,
                env_tau_lo=args.env_tau_lo,
                env_tau_hi=args.env_tau_hi,
            )

            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                list(model.parameters()) + list(head.parameters()), max_norm=1.0
            )
            optimizer.step()

            running_loss += loss.detach()
            if step % 100 == 0 or step == len(train_loader):
                # the only host sync of the loop: a non-finite loss
                # makes the running sum non-finite, so it is caught
                # here (at most 100 steps late)
                running = running_loss.item()
                if not math.isfinite(running):
                    raise RuntimeError(
                        f"Non-finite loss detected by epoch {epoch}, step {step}"
                    )
                logger.info(
                    "Epoch %03d step %d/%d | Train loss (running): %.4f",
                    epoch,
                    step,
                    len(train_loader),
                    running / step,
                )

        scheduler.step()
        train_loss = running / len(train_loader)
        val_loss, val_nll, val_mae16, val_mae64, val_diag, val_env = evaluate(
            model,
            head_run,
            val_loader,
            device,
            phi_pinv,
            batch_cfg,
            level16_weight=args.level16_weight,
            trend_weight=args.trend_weight,
            shape_s1_weight=args.shape_s1_weight,
            shape_s3_weight=args.shape_s3_weight,
            sigma16_weight=args.w_sigma16,
            env_weight=args.w_env,
            env_tau_lo=args.env_tau_lo,
            env_tau_hi=args.env_tau_hi,
        )

        marker = ""
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            patience_counter = 0
            torch.save(model.state_dict(), pt_path)
            torch.save(head.state_dict(), head_pt_path)
            marker = " *best*"
        else:
            patience_counter += 1

        def _fmt(v: float | None) -> str:
            return f"{v:.4f}" if v is not None else "n/a"

        mae_str = f"Val head MAE 16: {_fmt(val_mae16)} 64: {_fmt(val_mae64)}"
        mae_str += (
            f" | Val sigma16 NLL: {_fmt(val_env[0] if val_env else None)} "
            f"env pinball: {_fmt(val_env[1] if val_env else None)} "
            f"| Val env inclusion: {_fmt(val_env[2] if val_env else None)} "
            f"width: {_fmt(val_env[3] if val_env else None)}"
        )
        if val_diag is not None:
            rough_parts = []
            for name, (rp, rt) in zip(("s1", "s3", "s9"), val_diag[3]):
                ratio = rp / rt if rt > 0 else 0.0
                rough_parts.append(f"{name} pred: {rp:.4f} tgt: {rt:.4f} ({ratio:.2f})")
            shape_str = (
                "| Val rough "
                + " ".join(rough_parts)
                + f" | shape s1: {val_diag[0]:.4f} s3: {val_diag[1]:.4f} "
                f"trend: {val_diag[2]:.4f}"
            )
        else:
            shape_str = (
                "| Val rough s1 pred: n/a tgt: n/a s3 pred: n/a tgt: n/a "
                "s9 pred: n/a tgt: n/a | shape s1: n/a s3: n/a trend: n/a"
            )
        logger.info(
            "Epoch %03d/%03d | Train loss: %.4f | Val loss: %.4f "
            "| Val delta L1: %.4f | %s %s | LR: %.6f%s",
            epoch,
            args.epochs,
            train_loss,
            val_loss,
            val_nll,
            mae_str,
            shape_str,
            scheduler.get_last_lr()[0],
            marker,
        )

        if args.patience > 0 and patience_counter >= args.patience:
            logger.info(
                "Early stopping triggered at epoch %d (no improvement for %d epochs).",
                epoch,
                args.patience,
            )
            break

    # Reload best checkpoints and export both ONNX models on CPU
    logger.info(
        "Loading best checkpoints (Val loss: %.4f) from: %s, %s",
        best_val_loss,
        pt_path,
        head_pt_path,
    )
    model.__dict__.pop("encode_all", None)  # drop the compiled override
    model.load_state_dict(torch.load(pt_path, map_location="cpu", weights_only=True))
    head.load_state_dict(
        torch.load(head_pt_path, map_location="cpu", weights_only=True)
    )
    model_cpu = model.to("cpu")
    head_cpu = head.to("cpu")
    export_onnx(model_cpu, onnx_path, fixed_seq_len=True)
    logger.info("Exported encoder ONNX model to: %s", onnx_path)
    export_head_onnx(head_cpu, head_onnx_path)
    logger.info("Exported head ONNX model to: %s", head_onnx_path)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--logs-dir",
        type=str,
        required=True,
        help="Root directory containing tfevents files",
    )
    parser.add_argument("--output-dir", type=str, default="./outputs")
    parser.add_argument(
        "--tags",
        type=str,
        default="",
        help="Comma-separated substring filter for tags (empty=all)",
    )
    parser.add_argument("--patch-size", type=int, default=32)
    parser.add_argument("--head-hidden", type=int, default=128)
    parser.add_argument(
        "--min-points-per-chunk",
        type=int,
        default=2,
        help="A level is supervised only when the horizon gives each of "
        "its chunks at least this many points",
    )
    parser.add_argument(
        "--level16-weight",
        type=float,
        default=0.5,
        help="Weight of the head's pooled-16-means L1 term. 0 disables it",
    )
    parser.add_argument(
        "--trend-weight",
        type=float,
        default=0.5,
        help="Weight of the trend term (L1 between the head's trend and "
        "the target's least-squares projection onto the cosine basis). "
        "0 disables it",
    )
    parser.add_argument(
        "--shape-s1-weight",
        type=float,
        default=0.5,
        help="Weight of the width-1 diff-MAE term (per-position L1 "
        "between the predicted and target first differences at 64 "
        "points). 0 disables it",
    )
    parser.add_argument(
        "--shape-s3-weight",
        type=float,
        default=1.0,
        help="Weight of the width-3 roughness matching term (same "
        "statistic after a 3-tap moving-average smoothing). 0 disables it",
    )
    parser.add_argument(
        "--w-sigma16",
        type=float,
        default=1.0,
        help="Weight of the sigma16 Laplace NLL (16 sub-chunk levels "
        "around their parent chunk level). 0 disables it",
    )
    parser.add_argument(
        "--w-env",
        type=float,
        default=1.0,
        help="Weight of the envelope pinball loss (per-chunk min / max "
        "of the future points). 0 disables it",
    )
    parser.add_argument(
        "--env-tau-lo",
        type=float,
        default=0.05,
        help="Quantile of the envelope lower edge; lower = wider band",
    )
    parser.add_argument(
        "--env-tau-hi",
        type=float,
        default=0.95,
        help="Quantile of the envelope upper edge; higher = wider band",
    )
    parser.add_argument("--max-patches", type=int, default=256)
    parser.add_argument(
        "--num-chunks",
        type=int,
        default=4,
        help="Number of chunks to split the horizon into",
    )
    parser.add_argument("--max-horizon-ratio", type=float, default=0.50)
    parser.add_argument("--min-horizon-ratio", type=float, default=0.05)
    parser.add_argument("--samples-per-epoch", type=int, default=100000)
    parser.add_argument("--val-samples", type=int, default=5000)
    parser.add_argument("--val-ratio", type=float, default=0.2)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument(
        "--patience", type=int, default=0, help="Early stopping patience (0 to disable)"
    )
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--no-compile",
        action="store_true",
        help="skip torch.compile (debugging)",
    )
    parser.add_argument(
        "--load-workers",
        type=int,
        default=0,
        help="Number of worker processes for loading tfevents (0=auto)",
    )
    parser.add_argument(
        "--max-scalars-per-tag",
        type=int,
        default=0,
        help="0 loads all steps; set >0 to cap memory",
    )
    parser.add_argument(
        "--no-cache",
        action="store_true",
        help="Disable reading/writing the series cache in data/.cache/",
    )
    parser.add_argument(
        "--dense-cache-size",
        type=int,
        default=2048,
        help="Per-worker LRU capacity, in samples, of the dense "
        "dataset's constructed-sample cache (each DataLoader "
        "worker holds its own cache); 0 disables it",
    )
    return parser.parse_args()


if __name__ == "__main__":
    try:
        train(parse_args())
    except KeyboardInterrupt:
        logger.error("Interrupted by user (KeyboardInterrupt).")
        sys.exit(130)
    except Exception:
        logger.error("Unhandled exception during training:")
        traceback.print_exc(file=sys.stderr)
        sys.exit(1)
