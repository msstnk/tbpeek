#!/usr/bin/env python
"""Render-check for trend-pred forecasts (quantile encoder ONNX).

Runs an exported encoder ONNX over scalar series read directly from
tfevents files (no training cache involved) and writes one PNG per
series -- history, true future, the centre (Q50 of each of the 4 chunks,
a solid line per chunk) and the centre +/- Sigma band, with
Sigma = (Q84 - Q16) / 2 -- plus a stdout summary line per series (tag,
length, band coverage of the true future). Intended for eyeballing a new
export against known series before deploying it, and for comparing
model variants on the same samples.

The inference protocol replicates the training pipeline in train.py and
the deployed tbpeek frontend:

- the evaluation window is the last min(n, 10240) points of the
  series, mirroring the tbpeek construction; within the window the
  split is 80/20, so the input (prefix) is at most 8192 points and
  the horizon is 25% of the input points (at most 2048).
- instance norm: the encoder value channel carries the per-patch
  causal frame of the prefix (patch j normalized by the mean and
  the p90 - p10 scale -- fallbacks: pop std, then 1.0 -- of the
  points up to its own end). The tail reference and the restore use
  the origin frame: the full-prefix mean and the p90 - p10 scale of the
  last min(n, 512) points (train.origin_scale), norm = clip((v - mean) / scale,
  -10, 10).
- encoder input x: [1, 256, 32, 2] patch-major; channels per point are
  [value, clip(diff of value, -10, 10) with diff[0] = 0];
  zero padding. mask [1, 256] bool for patches < ceil(n / 32);
  last_idx = num_patches - 1; in_steps = float32(n);
  horizon_steps = float32(horizon); log_scale_ratio = log(scale / full-prefix scale).
- the encoder output q [1, 4, 9] holds the quantiles (model.TAUS) of each
  chunk's future mean level relative to tailRef. Restore: tailK =
  max(1, min(n, max(1, horizon // 8))); tailRef = mean of the last tailK
  normalized prefix values; value = mean + scale * (tailRef + q).

Series loading mirrors train.py's loader: events sorted by
(step, wall_time), steps deduplicated keeping the latest, and a series
is skipped whole if it contains a non-finite value or a value beyond
train.MAX_ABS_VALUE, or if its population std is below 1e-8. Series
shorter than 20 points are skipped as too short to split.

Usage:
    python -m trend_pred.render_check --encoder trend_predictor.onnx \
        [--data-dir samples] [--out-dir renders] [--tags SUBSTR ...]
"""

import argparse
import math
import re
import sys
from pathlib import Path

import numpy as np

PATCH = 32
MAX_PATCHES = 256
CHUNKS = 4
MAX_WINDOW = 10240  # evaluation window (last points); 80% = the 8192 input cap
MIN_LENGTH = 20

ROOT = Path(__file__).resolve().parents[2]  # trend-pred/
from trend_pred.model import TAUS
from trend_pred.tfevents_io import MAX_ABS_VALUE
from trend_pred.train import (
    causal_patch_frames,
    _apply_patch_frames,
    origin_scale,
    load_tfevents_series,
)


def load_series(data_dir: Path) -> tuple[list[tuple[Path, str, np.ndarray]], int]:
    """Read every scalar series under data_dir the way train.py does
    (files merged per run directory, step rewinds split into segments).

    Returns ((run dir, tag[#segment], values float64) list, skipped count).
    """
    series, ids = load_tfevents_series(
        data_dir, min_length=MIN_LENGTH, max_scalars_per_tag=0, num_workers=1
    )
    out: list[tuple[Path, str, np.ndarray]] = []
    skipped = 0
    for v, (d, tag, seg) in zip(series, ids):
        if np.abs(v).max() > MAX_ABS_VALUE or np.std(v) < 1e-8:
            skipped += 1
            continue
        out.append((Path(d), tag if seg == 0 else f"{tag}#{seg}", v.astype(np.float64)))
    return out, skipped


def build_input(prefix: np.ndarray, horizon: int):
    """Encoder feeds for one prefix. Returns (feeds, norm, mean,
    scale) where norm / mean / scale are the ORIGIN frame
    (full-prefix mean, scale of the last min(L, 512) points) used for
    the tail reference and the restore; the value channel itself is
    built from the per-patch causal frame."""
    n = len(prefix)
    mean = float(np.mean(prefix))
    scale, scale_global = origin_scale(prefix)
    norm = np.clip((prefix.astype(np.float64) - mean) / scale, -10.0, 10.0)
    means, patch_scales = causal_patch_frames(prefix, PATCH)
    base = _apply_patch_frames(prefix, means, patch_scales, PATCH)
    x = np.zeros((MAX_PATCHES * PATCH, 2), dtype=np.float32)
    # raw point difference over the current patch's scale (matches
    # train.build_packed_batch)
    diffs = np.zeros(n, dtype=np.float64)
    diffs[1:] = np.diff(prefix.astype(np.float64)) / np.repeat(patch_scales, PATCH)[1:n]
    x[:n, 0] = base.astype(np.float32)
    x[:n, 1] = np.clip(diffs, -10.0, 10.0).astype(np.float32)
    x = np.reshape(x, (1, MAX_PATCHES, PATCH, 2))
    num_patches = math.ceil(n / PATCH)
    mask = np.zeros((1, MAX_PATCHES), dtype=np.bool_)
    mask[0, :num_patches] = True
    feeds = {
        "x": x,
        "mask": mask,
        "last_idx": np.array([num_patches - 1], dtype=np.int64),
        "in_steps": np.array([n], dtype=np.float32),
        "horizon_steps": np.array([horizon], dtype=np.float32),
        "log_scale_ratio": np.array([math.log(scale / scale_global)], dtype=np.float32),
    }
    return feeds, norm, mean, scale


def run_forecast(enc, series: np.ndarray):
    """Split the series 80/20, run the encoder on the prefix and restore centre / sigma per chunk."""
    total = len(series)
    window = series[-MAX_WINDOW:] if total > MAX_WINDOW else series
    wsplit = max(1, int(len(window) * 0.8))
    prefix = window[:wsplit]
    future = window[wsplit:]
    horizon = len(future)
    split = total - horizon
    # Training only sees whole-patch inputs: drop the oldest points so
    # the last patch is full (the plotted prefix stays untrimmed).
    model_prefix = prefix[len(prefix) % PATCH :] if len(prefix) >= PATCH else prefix
    n = len(model_prefix)
    feeds, norm, mean, scale = build_input(model_prefix, horizon)
    q = np.asarray(enc.run(["q"], feeds)[0], dtype=np.float64).reshape(CHUNKS, len(TAUS))

    tail_k = max(1, min(n, max(1, horizon // (CHUNKS * 2))))
    tail_ref = float(np.mean(norm[-tail_k:]))
    q = mean + scale * (tail_ref + q)  # [4, K] restored
    centre = q[:, TAUS.index(0.50)]
    sigma = (q[:, TAUS.index(0.84)] - q[:, TAUS.index(0.16)]) / 2

    return {
        "total": total,
        "horizon": horizon,
        "split": split,
        "prefix": prefix,
        "future": future,
        "centre": centre,
        "sigma": sigma,
    }


def render_series(enc, tag: str, series: np.ndarray, path: Path, plt):
    """Forecast one series, save its PNG at path; returns (length, mean Sigma, coverage)."""
    r = run_forecast(enc, series)
    split, horizon = r["split"], r["horizon"]
    prefix, future = r["prefix"], r["future"]
    length = r["total"]
    centre, sigma = r["centre"], r["sigma"]

    fig, ax = plt.subplots(figsize=(12, 5), dpi=100)
    hx = np.arange(split - len(prefix), split)
    ax.plot(hx, prefix, color="#888", lw=0.7, label="history")
    fx = np.arange(split, split + horizon)
    ax.plot(fx, future, color="#1a7f37", lw=0.9, label="true future")
    for c in range(CHUNKS):
        x0 = split + c * horizon / CHUNKS
        x1 = split + (c + 1) * horizon / CHUNKS
        ax.fill_between(
            [x0, x1], [centre[c] - sigma[c]] * 2, [centre[c] + sigma[c]] * 2,
            color="#d29922", alpha=0.18, lw=0,
        )
        ax.plot([x0, x1], [centre[c]] * 2, color="#d29922", lw=1.6)
    ax.plot([], [], color="#d29922", lw=1.6, label="Q50 (4 chunks)")
    ax.fill_between([], [], [], color="#d29922", alpha=0.18, lw=0, label="+/-Sigma")
    ax.axvline(split, color="#444", lw=0.6, ls="--")
    ax.set_title(f"{tag}  len={length} split={split} horizon={horizon}")
    ax.legend(loc="best", fontsize=8)
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)

    # fraction of the true future inside centre +/- Sigma of its chunk
    edges = (horizon * np.arange(CHUNKS + 1)) // CHUNKS
    chunk_of = np.searchsorted(edges[1:], np.arange(horizon), side="right")
    inside = np.abs(future - centre[chunk_of]) <= sigma[chunk_of]
    return length, float(np.mean(sigma)), float(np.mean(inside))


def safe_name(tag: str) -> str:
    """Filesystem-safe file stem for a tag."""
    name = tag.replace("/", "__")
    return re.sub(r"[^A-Za-z0-9_.\-]", "_", name)


def resolve_dir(arg: str | None, default: Path, *, project_relative: bool) -> Path:
    """Resolve a CLI directory against the cwd (or this project's dir if project_relative)."""
    if arg is None:
        return default
    p = Path(arg)
    if p.is_absolute():
        return p
    cwd_p = Path.cwd() / p
    if project_relative and not cwd_p.exists() and (ROOT / p).exists():
        return ROOT / p
    return cwd_p


def main() -> None:
    """CLI entry point."""
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--encoder", required=True, help="encoder ONNX path (output q)")
    ap.add_argument(
        "--data-dir",
        default=None,
        help="dir tree of tfevents files (default: samples/ next to this script)",
    )
    ap.add_argument(
        "--out-dir",
        default=None,
        help="PNG output dir (default: renders/ in the current dir)",
    )
    ap.add_argument(
        "--tags",
        nargs="+",
        default=None,
        metavar="SUBSTR",
        help="only render tags containing any of these substrings",
    )
    args = ap.parse_args()

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import onnxruntime as ort

    enc = ort.InferenceSession(args.encoder, providers=["CPUExecutionProvider"])
    print(f"encoder inputs: {[i.name for i in enc.get_inputs()]}")

    data_dir = resolve_dir(args.data_dir, ROOT / "samples", project_relative=True)
    out_dir = resolve_dir(args.out_dir, Path.cwd() / "renders", project_relative=False)
    out_dir.mkdir(parents=True, exist_ok=True)

    series_list, skipped = load_series(data_dir)
    if args.tags:
        series_list = [
            s for s in series_list if any(t in s[1] for t in args.tags)
        ]
    print(
        f"data-dir {data_dir}: {len(series_list)} series to render, "
        f"{skipped} skipped by loader filters"
    )

    used_names: dict[str, int] = {}
    for ef, tag, series in series_list:
        base_name = safe_name(tag)
        seen = used_names.get(base_name, 0) + 1
        used_names[base_name] = seen
        fname = base_name if seen == 1 else f"{base_name}_{seen}"
        path = out_dir / f"{fname}.png"
        length, mean_sigma, coverage = render_series(enc, tag, series, path, plt)
        print(f"{tag} (from {ef.name}) -> {path}")
        print(
            f"    n={length}  mean Sigma={mean_sigma:.6g}  "
            f"+/-Sigma point coverage of true future: {coverage:.3f}"
        )


if __name__ == "__main__":
    main()
