#!/usr/bin/env python3
"""Convert the open learning-curve datasets under data/curve_datasets/ to
tfevents directories that train.py's loader can read directly.

Layout produced (SummaryWriter dirs, chunked at 4,000 series):
  data/curve_datasets/pd1/tfevents/<dataset>_<model>_s<shard>_p<k>/
  data/curve_datasets/lcbench/tfevents/<dataset>_p<k>/
  data/curve_datasets/nasbench201/tfevents/w<worker>_p<k>/
  data/curve_datasets/taskset/tfevents/<family>_p<k>/
Hudson needs no conversion: its events files already live under
data/curve_datasets/hudson/.

Series selection (kept deliberately small; see curve_datasets.md):
  pd1         metrics train/ce_loss, valid/ce_loss, train/error_rate,
              valid/error_rate; steps from the global_step column;
              non-finite points dropped, series kept at >= 20 points.
  lcbench     metrics Train/val_accuracy and Train/loss (50 epochs).
  nasbench201 seed 888 only, 'full' (200-epoch) regime; metrics
              ending in _acc1es or _losses (train/valid/test).
  taskset     CFBO taskset_chosen.json curves (validation loss).

Usage: .venv/bin/python convert_curve_datasets.py [source ...]
With no arguments, pd1 and lcbench are processed. Each source
prints progress every chunk and a final series/length summary.
A stats-only pass over an existing tfevents dir can be run with:
  .venv/bin/python convert_curve_datasets.py --stats data/curve_datasets/pd1/tfevents
"""

from __future__ import annotations

import gzip
import hashlib
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
from torch.utils.tensorboard import SummaryWriter

ROOT = Path(__file__).resolve().parent / "data" / "curve_datasets"
MIN_LEN = 20
CHUNK_SERIES = 4000


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


class ChunkedWriter:
    """Writes series into <base>_p0, _p1, ... dirs of <= CHUNK_SERIES
    series each, so no single events file gets huge."""

    def __init__(self, base: Path):
        self.base = base
        self.part = -1
        self.count = 0
        self.writer: SummaryWriter | None = None
        self.total = 0

    def _next(self) -> None:
        if self.writer is not None:
            self.writer.close()
        self.part += 1
        self.count = 0
        path = self.base.parent / f"{self.base.name}_p{self.part}"
        path.mkdir(parents=True, exist_ok=True)
        self.writer = SummaryWriter(str(path))

    def add(self, tag: str, steps: list[int], values: list[float]) -> None:
        if self.writer is None or self.count >= CHUNK_SERIES:
            self._next()
        assert self.writer is not None
        for s, v in zip(steps, values):
            self.writer.add_scalar(tag, v, s)
        self.count += 1
        self.total += 1

    def close(self) -> None:
        if self.writer is not None:
            self.writer.close()
            self.writer = None


def clean_series(steps, values):
    """Drop non-finite points; return (steps, values) or None."""
    out_s, out_v = [], []
    for s, v in zip(steps, values):
        if v is not None and math.isfinite(v):
            out_s.append(int(s))
            out_v.append(float(v))
    if len(out_v) < MIN_LEN:
        return None
    return out_s, out_v


# ------------------------------------------------------------ pd1

PD1_METRICS = ["train/ce_loss", "valid/ce_loss", "train/error_rate", "valid/error_rate"]
PD1_SHARD_BYTES = 48_000_000  # target uncompressed bytes per shard


def _pd1_shard(task: tuple) -> dict:
    """Worker: process rows [start, start+count) of one jsonl.gz file.
    Output dirs are per (group, shard) so workers never share a file."""
    fp_str, file_idx, start, count, shard_id, out_str = task
    out_base = Path(out_str)
    writers: dict[str, ChunkedWriter] = {}
    stats = {"series": 0, "points": 0}
    with gzip.open(fp_str, "rt") as f:
        for row_idx, line in enumerate(f):
            if row_idx < start:
                continue
            if row_idx >= start + count:
                break
            row = json.loads(line)
            group = f"{row.get('dataset', 'unknown')}_{row.get('model', 'unknown')}"
            steps = row.get("global_step") or []
            w = writers.setdefault(
                group, ChunkedWriter(out_base / f"{group}_s{shard_id}")
            )
            for metric in PD1_METRICS:
                values = row.get(metric)
                if not values or len(values) != len(steps):
                    continue
                cleaned = clean_series(steps, values)
                if cleaned is None:
                    continue
                s, v = cleaned
                w.add(f"f{file_idx}r{row_idx:06d}/{metric}", s, v)
                stats["series"] += 1
                stats["points"] += len(v)
    for w in writers.values():
        w.close()
    return stats


def convert_pd1(workers: int) -> dict:
    from concurrent.futures import ProcessPoolExecutor, as_completed

    src = ROOT / "pd1" / "pd1"
    out_base = ROOT / "pd1" / "tfevents"
    files = sorted(src.glob("pd1_*_results.jsonl.gz"))
    tasks = []
    shard_id = 0
    for file_idx, fp in enumerate(files):
        # One decompress-only pass recording per-row byte sizes; rows
        # differ by >50x in cost, so shards are packed by bytes, not
        # by row count, to balance worker load.
        sizes = []
        with gzip.open(fp, "rb") as f:
            for line in f:
                sizes.append(len(line))
        log(f"pd1: {fp.name} has {len(sizes)} rows, {sum(sizes) / 1e6:.0f} MB")
        start = 0
        acc = 0
        for i, sz in enumerate(sizes):
            acc += sz
            if acc >= PD1_SHARD_BYTES and i + 1 < len(sizes):
                tasks.append(
                    (str(fp), file_idx, start, i + 1 - start, shard_id, str(out_base))
                )
                shard_id += 1
                start = i + 1
                acc = 0
        if start < len(sizes):
            tasks.append(
                (str(fp), file_idx, start, len(sizes) - start, shard_id, str(out_base))
            )
            shard_id += 1
    log(f"pd1: {len(tasks)} shards, {workers} workers")
    stats = {"series": 0, "points": 0}
    done = 0
    with ProcessPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(_pd1_shard, t) for t in tasks]
        for fut in as_completed(futs):
            r = fut.result()
            stats["series"] += r["series"]
            stats["points"] += r["points"]
            done += 1
            if done % 10 == 0 or done == len(tasks):
                log(f"pd1: {done}/{len(tasks)} shards, series {stats['series']}")
    log(f"pd1 complete: {stats}")
    return stats


# ------------------------------------------------------------ lcbench

LC_METRICS = {"Train/val_accuracy": "val_accuracy", "Train/loss": "train_loss"}


def _lcbench_dataset(task: tuple) -> dict:
    """Worker: convert one dataset's configs (dict passed in)."""
    dataset, configs, out_str = task
    writer = ChunkedWriter(Path(out_str) / dataset)
    stats = {"series": 0, "points": 0}
    for cfg_id, cfg in configs.items():
        logmap = cfg.get("log", {})
        for src_metric, short in LC_METRICS.items():
            values = logmap.get(src_metric)
            if not values:
                continue
            cleaned = clean_series(range(len(values)), values)
            if cleaned is None:
                continue
            s, v = cleaned
            writer.add(f"cfg{cfg_id}/{short}", s, v)
            stats["series"] += 1
            stats["points"] += len(v)
    writer.close()
    return stats


def convert_lcbench(workers: int) -> dict:
    from concurrent.futures import ProcessPoolExecutor, as_completed

    src = ROOT / "lcbench" / "data_2k_lw.json"
    out_base = ROOT / "lcbench" / "tfevents"
    stats = {"series": 0, "points": 0}
    # The file contains bare Infinity literals (diverged configs),
    # which strict streaming parsers reject; Python's json module
    # accepts them, and clean_series drops the non-finite points.
    # The parsed structure is several GB, within this machine's RAM.
    log("lcbench: loading JSON (974 MB, takes a while)")
    with open(src) as f:
        data = json.load(f)
    log(f"lcbench: {len(data)} datasets loaded")
    with ProcessPoolExecutor(max_workers=workers) as ex:
        futs = {}
        for dataset, configs in data.items():
            fut = ex.submit(_lcbench_dataset, (dataset, configs, str(out_base)))
            futs[fut] = dataset
        for fut in as_completed(futs):
            r = fut.result()
            stats["series"] += r["series"]
            stats["points"] += r["points"]
            log(f"lcbench {futs[fut]} done, series so far {stats['series']}")
    log(f"lcbench complete: {stats}")
    return stats


# ------------------------------------------------------------ nasbench201


NB201_METRIC_SUFFIXES = ("_acc1es", "_losses")
NB201_SEEDS = (888,)


# sha256 of the audited NAS-Bench-201 .pth (2,284,164,798 bytes)
NB201_SHA256 = "b6ff2736ca5c1c5b0c5304e7bfa1c0ee004c261d5d3a5a5a34b33298efa42886"


def convert_nasbench201() -> dict:
    """Extract NAS-Bench-201 learning curves from the .pth.

    The file is a legacy torch.save pickle. An opcode-level scan
    (scan_pth.py) showed its main stream references exactly three
    globals -- numpy.core.multiarray.scalar, numpy.dtype and
    _codecs.encode -- so, after checking the file's sha256 against the
    audited one (NB201_SHA256; any other file is refused), it is
    loaded with an Unpickler whose find_class allowlists exactly
    those three and refuses everything else. Only the 'full' (200-epoch) regime is used.
    """
    import pickle

    allowed = {
        ("numpy.core.multiarray", "scalar"),
        ("numpy", "dtype"),
        ("_codecs", "encode"),
    }

    class RestrictedUnpickler(pickle.Unpickler):
        def find_class(self, module: str, name: str):
            if (module, name) in allowed:
                return super().find_class(module, name)
            raise pickle.UnpicklingError(f"global not allowlisted: {module}.{name}")

        def persistent_load(self, pid):
            raise pickle.UnpicklingError(f"persistent load not allowed: {pid!r}")

    src = ROOT / "nasbench201" / "raw" / "NAS-Bench-201-v1_0-e61699.pth"
    # The allowlist above was derived from this exact file (scan_pth.py);
    # any other bytes were never audited, so refuse them.
    h = hashlib.sha256()
    with open(src, "rb") as f:
        while chunk := f.read(1 << 24):
            h.update(chunk)
    if h.hexdigest() != NB201_SHA256:
        raise RuntimeError(f"{src}: sha256 {h.hexdigest()} != audited {NB201_SHA256}")
    out_base = ROOT / "nasbench201" / "tfevents"
    with open(src, "rb") as f:
        f.seek(15 + 6 + 116)  # legacy header streams (magic/protocol/sys_info)
        obj = RestrictedUnpickler(f).load()
    log("nasbench201: restricted load complete")

    # Collect the series first (numpy arrays), then write them
    # from a process pool: SummaryWriter costs ~6k points/s per
    # process, and this source has tens of millions of points.
    series_list: list[tuple[str, np.ndarray, np.ndarray]] = []
    for arch_idx, per_regime in obj["arch2infos"].items():
        results = per_regime["full"]["all_results"]
        for (dataset, seed), entry in results.items():
            if seed not in NB201_SEEDS:
                continue
            for metric, per_epoch in entry.items():
                if not metric.endswith(NB201_METRIC_SUFFIXES):
                    continue
                if not isinstance(per_epoch, dict) or not per_epoch:
                    continue
                # Epoch keys are ints in most entries, but some are
                # strings like 'ori-test@199'; take the numeric part.
                pairs = []
                for k, v in per_epoch.items():
                    if isinstance(k, int):
                        pairs.append((k, v))
                    elif isinstance(k, str) and "@" in k:
                        try:
                            pairs.append((int(k.rsplit("@", 1)[1]), v))
                        except ValueError:
                            pass
                if not pairs:
                    continue
                pairs.sort()
                cleaned = clean_series([p[0] for p in pairs], [p[1] for p in pairs])
                if cleaned is None:
                    continue
                steps, values = cleaned
                series_list.append(
                    (
                        f"{dataset}/a{arch_idx}/s{seed}/{metric}",
                        np.asarray(steps),
                        np.asarray(values, dtype=np.float64),
                    )
                )
    del obj
    total_points = int(sum(len(v) for _, _, v in series_list))
    log(f"nasbench201: collected {len(series_list)} series, {total_points} points")

    from concurrent.futures import ProcessPoolExecutor, as_completed

    workers = 12
    shards: list[list] = [[] for _ in range(workers)]
    for i, s in enumerate(series_list):
        shards[i % workers].append(s)
    stats = {"series": 0, "points": 0}
    with ProcessPoolExecutor(max_workers=workers) as ex:
        futs = [
            ex.submit(_nb201_write_shard, (wid, shard, str(out_base / f"w{wid:02d}")))
            for wid, shard in enumerate(shards)
            if shard
        ]
        for fut in as_completed(futs):
            r = fut.result()
            stats["series"] += r["series"]
            stats["points"] += r["points"]
            log(f"nasbench201 write shard done, series so far {stats['series']}")
    log(f"nasbench201 complete: {stats}")
    return stats


def _nb201_write_shard(task: tuple[int, list, str]) -> dict:
    wid, series_list, out_dir = task
    writer = ChunkedWriter(Path(out_dir))
    stats = {"series": 0, "points": 0}
    for tag, steps, values in series_list:
        writer.add(tag, steps, values)
        stats["series"] += 1
        stats["points"] += len(values)
    writer.close()
    return stats


# ------------------------------------------------------------ taskset


def convert_taskset() -> dict:
    src = ROOT / "taskset" / "raw" / "cfbo" / "data" / "taskset_chosen.json"
    out_base = ROOT / "taskset" / "tfevents"
    stats = {"series": 0, "points": 0}
    data = json.load(open(src))
    for family, configs in data.items():
        writer = ChunkedWriter(out_base / family)
        for cfg_id, cfg in configs.items():
            for metric, values in cfg.get("log", {}).items():
                cleaned = clean_series(range(len(values)), values)
                if cleaned is None:
                    continue
                s, v = cleaned
                short = metric.replace("/", "_")
                writer.add(f"cfg{cfg_id}/{short}", s, v)
                stats["series"] += 1
                stats["points"] += len(v)
        writer.close()
        log(f"taskset {family} done, series so far {stats['series']}")
    log(f"taskset complete: {stats}")
    return stats


# ------------------------------------------------------------ stats


def stats_for(logdir: Path) -> dict:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from train import load_tfevents_series

    try:
        series, ids = load_tfevents_series(logdir, min_length=0)
    except ValueError:  # loader raises when nothing is found
        return {"files": 0, "series": 0}
    grouped = {i[0] for i in ids}  # run dirs
    lens = [len(s) for s in series]
    a = np.array(lens)
    return {
        "files": len(grouped),
        "series": int(a.size),
        "points": int(a.sum()),
        "len_min": int(a.min()),
        "len_p50": float(np.median(a)),
        "len_p95": float(np.percentile(a, 95)),
        "len_max": int(a.max()),
        "ge_600": int((a >= 600).sum()),
        "ge_1280": int((a >= 1280).sum()),
        "ge_6000": int((a >= 6000).sum()),
    }


def main() -> None:
    args = sys.argv[1:]
    if args and args[0] == "--stats":
        print(json.dumps(stats_for(Path(args[1])), indent=2))
        return
    workers = 12
    if "--workers" in args:
        i = args.index("--workers")
        workers = int(args[i + 1])
        args = args[:i] + args[i + 2 :]
    conv = {
        "pd1": lambda: convert_pd1(workers),
        "lcbench": lambda: convert_lcbench(workers),
        "nasbench201": convert_nasbench201,
        "taskset": convert_taskset,
    }
    wanted = args or ["pd1", "lcbench"]
    for name in wanted:
        log(f"=== convert {name} (workers={workers}) ===")
        try:
            conv[name]()
        except Exception as e:
            log(f"ERROR converting {name}: {type(e).__name__}: {e}")
    log("CONVERT DONE")


if __name__ == "__main__":
    main()
