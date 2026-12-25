#!/usr/bin/env python
"""Render-check for trend-pred forecasts (encoder + TrendHead ONNX).

Runs an exported encoder/head ONNX pair over scalar series read directly
from tfevents files (no training cache involved) and writes one PNG per
series -- history, true future, the encoder's 4 chunk levels with the
+/-2 sigma band, and the head's 64-point curve -- plus a stdout summary
line per series (tag, length, true vs predicted mean |diff| of the
future). When the encoder ONNX has "env_lo" / "env_hi" outputs, the
per-chunk envelope (the range the future points can lie in) is drawn
as a filled band, the 16-value sigma as dashed +/-2 sigma lines around
each sub-chunk's parent chunk level, and the per-point inclusion rate
of the true future plus the mean envelope width are printed. Older
exports still render: a "rho" output gives the head curve +/- 2 rho
band (with its 64-segment coverage), else only the +/-2 sigma band.
Intended for eyeballing a new export against known series
before deploying it, and for comparing model variants on the same
samples.

The inference protocol replicates the training pipeline in train.py and
the deployed tbpeek frontend:

- the evaluation window is the last min(n, 10240) points of the
  series, mirroring the tbpeek construction; within the window the
  split is 80/20, so the input (prefix) is at most 8192 points and
  the horizon is 25% of the input points (at most 2048).
- instance norm: the encoder value channel carries the per-patch
  causal frame of the prefix (patch j normalized by the mean and
  the p90 - p10 scale -- fallbacks: pop std, then 1.0 -- of the
  points up to its own end). The tail reference, the head tail and
  the restore below use the origin frame: the full-prefix mean /
  scale (the last patch's frame), norm = clip((v - mean) / scale,
  -10, 10).
- encoder input x: [1, 256, 32, 2] patch-major; channels per point are
  [value, clip(diff of value, -10, 10) with diff[0] = 0];
  zero padding. mask [1, 256] bool for patches < ceil(n / 32);
  last_idx = num_patches - 1; in_steps = float32(n);
  horizon_steps = float32(horizon).
- the encoder declares exactly the inputs x / mask / last_idx /
  in_steps / horizon_steps; the value channel carries the
  per-patch-framed prefix itself.
- restore: tailK = max(1, min(n, max(1, horizon // 8))); tailRef = mean
  of the last tailK normalized prefix values; chunk level[c] =
  mean + scale * (tailRef + cumsum(mu)[c]); band = level +/-
  2*sigma*scale.
- head values are chunk-mean levels relative to tailRef (the same frame
  as cumsum(mu)), so the absolute head value is
  mean + scale * (tailRef + values[j]).
- head generations that declare a tail input additionally get the
  last 64 normalized prefix values minus tailRef, clipped to
  [-10, 10] (left-padded with the earliest value when the prefix is
  shorter than 64), matching train.py's tail conditioning.

Series loading mirrors train.py's loader: events sorted by
(step, wall_time), steps deduplicated keeping the latest, and a series
is skipped whole if it contains a non-finite value or a value beyond
train.MAX_ABS_VALUE, or if its population std is below 1e-8. Series
shorter than 20 points are skipped as too short to split.

Usage:
    python render_check.py --encoder trend_predictor.onnx \
        --head trend_head.onnx [--data-dir samples] \
        [--out-dir renders] [--tags lora_rank Loss]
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
BAND_K = 2.0
MIN_LENGTH = 20

ROOT = Path(__file__).resolve().parent  # trend-pred/
sys.path.insert(0, str(ROOT))
from train import (
    MAX_ABS_VALUE,
    causal_patch_frames,
    causal_patch_normalize,
    instance_norm_scale,
)

SIZE_GUIDANCE = {
    "scalars": 0,  # 0 = keep every scalar event (no reservoir sampling)
    "images": 1,
    "audio": 1,
    "histograms": 1,
    "compressedHistograms": 1,
    "tensors": 1,
}


def load_series(data_dir: Path) -> tuple[list[tuple[Path, str, np.ndarray]], int]:
    """Read every scalar series under data_dir.

    Returns ((file, tag, values float64) list, skipped count). The
    per-series processing mirrors train.py's _load_single_tfevents_file.
    """
    from tensorboard.backend.event_processing.event_accumulator import (
        EventAccumulator,
    )

    files = sorted(
        p for p in data_dir.rglob("*") if p.is_file() and "tfevents" in p.name
    )
    out: list[tuple[Path, str, np.ndarray]] = []
    skipped = 0
    for ef in files:
        try:
            ea = EventAccumulator(str(ef), size_guidance=SIZE_GUIDANCE)
            ea.Reload()
        except Exception as e:
            print(f"warning: failed to load {ef}: {e}", file=sys.stderr)
            continue
        for tag in ea.Tags().get("scalars", []):
            try:
                events = ea.Scalars(tag)
            except Exception:
                skipped += 1
                continue
            # Skip series containing non-finite or extreme values.
            if any(
                not math.isfinite(e.value) or abs(e.value) > MAX_ABS_VALUE
                for e in events
            ):
                skipped += 1
                continue
            events.sort(key=lambda x: (x.step, x.wall_time))
            dedup: dict[int, float] = {}
            for e in events:
                if math.isfinite(e.value):
                    dedup[e.step] = e.value
            if len(dedup) < MIN_LENGTH:
                skipped += 1
                continue
            values = np.array(list(dedup.values()), dtype=np.float32)
            if np.std(values) < 1e-8:
                skipped += 1
                continue
            out.append((ef, tag, values.astype(np.float64)))
    return out, skipped


def build_input(prefix: np.ndarray, horizon: int):
    """Encoder feeds for one prefix. Returns (feeds, norm, mean,
    scale) where norm / mean / scale are the ORIGIN frame
    (full-prefix statistics = the last patch's frame) used for
    the tail reference, the head tail and the restore; the value
    channel itself is built from the per-patch causal frame."""
    n = len(prefix)
    mean = float(np.mean(prefix))
    scale = instance_norm_scale(prefix)
    norm = np.clip((prefix.astype(np.float64) - mean) / scale, -10.0, 10.0)
    base = causal_patch_normalize(prefix, PATCH)
    x = np.zeros((MAX_PATCHES * PATCH, 2), dtype=np.float32)
    # raw point difference over the current patch's scale (matches
    # train.build_packed_batch)
    _, patch_scales = causal_patch_frames(prefix, PATCH)
    diffs = np.zeros(n, dtype=np.float64)
    diffs[1:] = np.diff(prefix.astype(np.float64)) / np.repeat(patch_scales, PATCH)[1:n]
    x[:n, 0] = base.astype(np.float32)
    x[:n, 1] = np.clip(diffs, -10.0, 10.0).astype(np.float32)
    x = x.reshape(1, MAX_PATCHES, PATCH, 2)
    num_patches = math.ceil(n / PATCH)
    mask = np.zeros((1, MAX_PATCHES), dtype=np.bool_)
    mask[0, :num_patches] = True
    feeds = {
        "x": x,
        "mask": mask,
        "last_idx": np.array([num_patches - 1], dtype=np.int64),
        "in_steps": np.array([n], dtype=np.float32),
        "horizon_steps": np.array([horizon], dtype=np.float32),
    }
    return feeds, norm, mean, scale


def run_forecast(enc, head, series: np.ndarray, head_has_tail: bool):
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
    res = enc.run(None, feeds)
    vals = {o.name: v for o, v in zip(enc.get_outputs(), res)}
    mu = np.asarray(vals["mu"], dtype=np.float64).reshape(-1)
    sigma = np.asarray(vals["sigma"], dtype=np.float64).reshape(-1)
    latent = np.asarray(vals["latent"], dtype=np.float32)

    tail_k = max(1, min(n, max(1, horizon // (CHUNKS * 2))))
    tail_ref = float(np.mean(norm[-tail_k:]))
    levels_norm = tail_ref + np.cumsum(mu)
    levels = mean + scale * levels_norm
    sig16 = None
    lows = highs = None
    if sigma.size == 16:
        # sub-chunk j is centered on its parent chunk's level
        centers = np.repeat(levels, 16 // CHUNKS)
        sig16 = (centers - BAND_K * sigma * scale, centers + BAND_K * sigma * scale)
    else:
        lows = levels - BAND_K * sigma * scale
        highs = levels + BAND_K * sigma * scale

    head_feeds = {
        "latent": latent,
        "mu": np.asarray(vals["mu"], dtype=np.float32),
    }
    if head_has_tail:
        tail = np.clip(norm[-64:] - tail_ref, -10.0, 10.0)
        if tail.size < 64:
            tail = np.concatenate(
                [np.full(64 - tail.size, tail[0]), tail]
            )
        head_feeds["tail"] = tail.reshape(1, 64).astype(np.float32)
    hres = head.run(None, head_feeds)
    hvals = {o.name: v for o, v in zip(head.get_outputs(), hres)}
    hv = np.asarray(hvals["values"], dtype=np.float64).reshape(-1)
    head_vals = mean + scale * (tail_ref + hv)
    if horizon < 128:
        # the 64-point level is never supervised below h = 128 (see
        # build_packed_batch level_valid): fall back to the chunk levels
        head_vals = np.repeat(levels, 64 // CHUNKS)

    rho_band = None
    if "rho" in vals:
        # rho is per chunk in the normalized frame; 16 head points per chunk
        rho = np.asarray(vals["rho"], dtype=np.float64).reshape(-1)
        rho_pt = np.repeat(rho, 64 // CHUNKS) * scale
        lo, hi = head_vals - BAND_K * rho_pt, head_vals + BAND_K * rho_pt
        # true future as 64 segment means (the training target's form)
        edges = np.linspace(0, horizon, 65).astype(int)
        seg = np.array(
            [future[edges[i] : max(edges[i + 1], edges[i] + 1)].mean() for i in range(64)]
        )
        rho_band = (lo, hi, float(np.mean((seg >= lo) & (seg <= hi))))

    env = None
    if "env_lo" in vals and "env_hi" in vals:
        e_lo = mean + scale * (tail_ref + np.asarray(vals["env_lo"], dtype=np.float64).reshape(-1))
        e_hi = mean + scale * (tail_ref + np.asarray(vals["env_hi"], dtype=np.float64).reshape(-1))
        # chunk of future point t: boundaries (horizon * k) // CHUNKS
        edges = (horizon * np.arange(CHUNKS + 1)) // CHUNKS
        chunk_of = np.searchsorted(edges[1:], np.arange(horizon), side="right")
        inside = (future >= e_lo[chunk_of]) & (future <= e_hi[chunk_of])
        env = (e_lo, e_hi, float(np.mean(inside)), float(np.mean(e_hi - e_lo)))

    return {
        "env": env,
        "sig16": sig16,
        "rho_band": rho_band,
        "total": total,
        "horizon": horizon,
        "split": split,
        "prefix": prefix,
        "future": future,
        "levels": levels,
        "lows": lows,
        "highs": highs,
        "head": head_vals,
    }


def safe_name(tag: str) -> str:
    name = tag.replace("/", "__")
    return re.sub(r"[^A-Za-z0-9_.\-]", "_", name)


def resolve_dir(arg: str | None, default: Path, *, project_relative: bool) -> Path:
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
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--encoder", required=True, help="encoder ONNX path")
    ap.add_argument("--head", required=True, help="head ONNX path")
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
    head = ort.InferenceSession(args.head, providers=["CPUExecutionProvider"])
    head_has_tail = any(i.name == "tail" for i in head.get_inputs())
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
        r = run_forecast(enc, head, series, head_has_tail)
        split, horizon = r["split"], r["horizon"]
        prefix, future = r["prefix"], r["future"]
        length = r["total"]

        fig, ax = plt.subplots(figsize=(12, 5), dpi=100)
        hx = np.arange(split - len(prefix), split)
        ax.plot(hx, prefix, color="#888", lw=0.7, label="history")
        fx = np.arange(split, split + horizon)
        ax.plot(fx, future, color="#1a7f37", lw=0.9, label="true future")
        rb = r["rho_band"]
        env, sig16 = r["env"], r["sig16"]
        for c in range(CHUNKS):
            x0 = split + c * horizon / CHUNKS
            x1 = split + (c + 1) * horizon / CHUNKS
            if env is not None:
                ax.fill_between(
                    [x0, x1], [env[0][c]] * 2, [env[1][c]] * 2,
                    color="#d29922", alpha=0.18, lw=0,
                )
            elif rb is None and sig16 is None:
                ax.fill_between(
                    [x0, x1], [r["lows"][c]] * 2, [r["highs"][c]] * 2,
                    color="#d29922", alpha=0.18, lw=0,
                )
            ax.plot([x0, x1], [r["levels"][c]] * 2, color="#d29922", lw=1.6)
            if rb is not None and env is None:
                ax.plot(
                    [x0, x1], [r["lows"][c]] * 2,
                    color="#57606a", lw=1.0, ls="--",
                )
                ax.plot(
                    [x0, x1], [r["highs"][c]] * 2,
                    color="#57606a", lw=1.0, ls="--",
                )
        if sig16 is not None:
            # sub-chunk j spans horizon share [(h j)//16, (h (j+1))//16)
            for j in range(16):
                x0 = split + (horizon * j) // 16
                x1 = split + (horizon * (j + 1)) // 16
                for edge in sig16:
                    ax.plot([x0, x1], [edge[j]] * 2, color="#57606a", lw=1.0, ls="--")
        ax.plot(
            [], [], color="#d29922", lw=1.6,
            label="encoder 4 chunks"
            + (" (+/-2 sigma)" if rb is None and env is None and sig16 is None else ""),
        )
        if env is not None:
            ax.fill_between([], [], [], color="#d29922", alpha=0.18, lw=0, label="envelope")
        if sig16 is not None or (rb is not None and env is None):
            ax.plot(
                [], [], color="#57606a", lw=1.0, ls="--",
                label="encoder +/-2 sigma",
            )
        hxx = split + (np.arange(64) + 0.5) * horizon / 64
        if rb is not None:
            ax.fill_between(
                hxx, rb[0], rb[1], color="#d29922", alpha=0.18, lw=0,
                label="head +/-2 rho",
            )
        ax.plot(hxx, r["head"], color="#bc4c00", lw=1.1, label="head 64")
        ax.axvline(split, color="#444", lw=0.6, ls="--")
        ax.set_title(f"{tag}  len={length} split={split} horizon={horizon}")
        ax.legend(loc="best", fontsize=8)
        ax.grid(alpha=0.25)
        fig.tight_layout()
        base_name = safe_name(tag)
        seen = used_names.get(base_name, 0) + 1
        used_names[base_name] = seen
        fname = base_name if seen == 1 else f"{base_name}_{seen}"
        path = out_dir / f"{fname}.png"
        fig.savefig(path)
        plt.close(fig)

        true_md = float(np.mean(np.abs(np.diff(future)))) if horizon > 1 else 0.0
        pred_md = float(np.mean(np.abs(np.diff(r["head"]))))
        print(f"{tag} (from {ef.name}) -> {path}")
        print(
            f"    n={length}  true future mean|diff|={true_md:.6g}  "
            f"head curve mean|diff|={pred_md:.6g}"
        )
        if env is not None:
            print(
                f"    envelope point inclusion of true future: {env[2]:.3f}  "
                f"mean width: {env[3]:.6g}"
            )
        if rb is not None:
            print(f"    +/-2 rho band coverage of true future (64 segments): {rb[2]:.3f}")


if __name__ == "__main__":
    main()
