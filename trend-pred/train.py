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

import argparse
import pickle
import random
import math

from pathlib import Path

import numpy as np
import torch
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
from torch.utils.data import DataLoader, Dataset
from torch.utils.data.dataloader import default_collate

from model import (
    RefinerModel,
    TrendPredictor,
    export_onnx,
    export_refiner_onnx,
    laplace_nll_loss,
)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


from concurrent.futures import ProcessPoolExecutor, as_completed
import multiprocessing as mp
import os


from torch.utils.data.dataloader import default_collate


def collate_skip_none(batch: list[tuple | None]):
    """Filters out None items before default_collate and logs if any are missing."""
    none_count = sum(1 for item in batch if item is None)
    if none_count:
        logger.warning("Dropped %d None items in batch of %d.", none_count, len(batch))
    valid_batch = [item for item in batch if item is not None]
    if not valid_batch:
        raise RuntimeError(f"All {len(batch)} items in the current batch were None.")
    return default_collate(valid_batch)


def _load_single_tfevents_file(
    args: tuple[str, int, list[str] | None, dict[str, int]],
) -> tuple[Path, list[np.ndarray], str | None]:
    """Worker function to parse a single tfevents file in a separate process."""
    file_str, min_length, tag_keywords, size_guidance = args
    ef = Path(file_str)

    try:
        ea = EventAccumulator(str(ef), size_guidance=size_guidance)
        ea.Reload()
    except Exception as e:
        return ef, [], f"Failed to load {ef}: {e}"

    file_series: list[np.ndarray] = []
    tags = ea.Tags().get("scalars", [])
    for tag in tags:
        if tag_keywords and not any(k in tag for k in tag_keywords):
            continue

        try:
            events = ea.Scalars(tag)
        except Exception as e:
            logger.warning("Failed to read tag '%s' in %s: %s", tag, ef, e)
            continue

        if len(events) < min_length:
            continue

        # Sort by step and wall_time, deduplicate steps (keep latest), drop non-finite values
        events.sort(key=lambda x: (x.step, x.wall_time))
        dedup: dict[int, float] = {}
        for e in events:
            if math.isfinite(e.value):
                dedup[e.step] = e.value

        if len(dedup) < min_length:
            continue

        values = np.array(list(dedup.values()), dtype=np.float32)
        if np.std(values) < 1e-8:
            continue

        file_series.append(values)
    return ef, file_series, None


def load_tfevents_grouped(
    logs_dir: str | Path,
    min_length: int = 320,
    tag_keywords: list[str] | None = None,
    cache_path: str | Path | None = None,
    max_scalars_per_tag: int = 0,
    num_workers: int | None = None,
) -> dict[Path, list[np.ndarray]]:
    """
    Recursively loads events.out.tfevents.* files under logs_dir using multiple
    processes and returns a mapping from event file path to scalar series.
    """
    if cache_path is not None:
        cp = Path(cache_path)
        if cp.exists():
            logger.info("Loading cached tfevents data from: %s", cp)
            try:
                with cp.open("rb") as f:
                    grouped: dict[Path, list[np.ndarray]] = pickle.load(f)
                total_series = sum(len(v) for v in grouped.values())
                logger.info(
                    "Loaded %d scalar series from %d files (cache).",
                    total_series,
                    len(grouped),
                )
                return grouped
            except Exception as e:
                logger.warning(
                    "Failed to read cache %s (%s). Rebuilding from raw files.", cp, e
                )

    logs_path = Path(logs_dir)
    if not logs_path.exists():
        raise FileNotFoundError(f"Logs directory does not exist: {logs_path.resolve()}")

    event_files = sorted(logs_path.rglob("events.out.tfevents.*"))
    if not event_files:
        raise FileNotFoundError(
            f"No events.out.tfevents.* files found under: {logs_path.resolve()}"
        )

    cpu_count = os.cpu_count() or 4
    workers = max(1, min(num_workers or min(cpu_count, 8), len(event_files)))

    size_guidance = {
        "scalars": max_scalars_per_tag,
        "images": 1,
        "audio": 1,
        "histograms": 1,
        "compressedHistograms": 1,
        "tensors": 1,
    }

    logger.info(
        "Found %d tfevents files under %s. Loading with %d worker processes...",
        len(event_files),
        logs_path,
        workers,
    )

    tasks = [(str(ef), min_length, tag_keywords, size_guidance) for ef in event_files]

    grouped: dict[Path, list[np.ndarray]] = {}
    total_series = 0
    failed_files = 0
    completed = 0

    mp_ctx = mp.get_context("spawn")
    with ProcessPoolExecutor(max_workers=workers, mp_context=mp_ctx) as executor:
        futures = [executor.submit(_load_single_tfevents_file, t) for t in tasks]
        for future in as_completed(futures):
            completed += 1
            ef, file_series, err = future.result()
            if err is not None:
                failed_files += 1
                logger.warning("%s", err)
            elif file_series:
                grouped[ef] = file_series
                total_series += len(file_series)

            if completed == 1 or completed % 50 == 0 or completed == len(event_files):
                logger.info(
                    "[%d/%d] Parsed tfevents files", completed, len(event_files)
                )

    logger.info(
        "Finished loading: %d valid scalar series from %d/%d files (failed: %d).",
        total_series,
        len(grouped),
        len(event_files),
        failed_files,
    )
    if not grouped:
        raise ValueError(
            f"No valid scalar series (>= {min_length} steps) found under: {logs_path.resolve()}"
        )

    if cache_path is not None:
        cp = Path(cache_path)
        cp.parent.mkdir(parents=True, exist_ok=True)
        with cp.open("wb") as f:
            pickle.dump(grouped, f)
        logger.info("Saved tfevents cache to: %s", cp)

    return grouped


def split_train_val(
    grouped: dict[Path, list[np.ndarray]],
    val_ratio: float,
    seed: int,
) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """
    Splits data into Train and Val sets by event file to prevent overlap
    between splits. Falls back to series-level splitting if only one file exists.
    """
    rng = random.Random(seed)
    files = list(grouped.keys())
    rng.shuffle(files)

    if len(files) >= 2:
        val_file_count = max(1, int(round(len(files) * val_ratio)))
        val_file_count = min(val_file_count, len(files) - 1)
        val_files = set(files[:val_file_count])

        train_series: list[np.ndarray] = []
        val_series: list[np.ndarray] = []
        for f, s_list in grouped.items():
            if f in val_files:
                val_series.extend(s_list)
            else:
                train_series.extend(s_list)

        logger.info(
            "Split by file: Train=%d files (%d series), Val=%d files (%d series)",
            len(files) - val_file_count,
            len(train_series),
            val_file_count,
            len(val_series),
        )
        return train_series, val_series

    # Fallback when only a single event file is available
    all_series = grouped[files[0]].copy()
    if len(all_series) < 2:
        raise ValueError(
            "Need at least 2 valid series across all files to split into train/val."
        )
    rng.shuffle(all_series)
    val_count = max(1, int(round(len(all_series) * val_ratio)))
    val_count = min(val_count, len(all_series) - 1)

    val_series = all_series[:val_count]
    train_series = all_series[val_count:]
    logger.warning(
        "Only 1 valid event file found; split by series instead: Train=%d series, Val=%d series",
        len(train_series),
        len(val_series),
    )
    return train_series, val_series


class TFEventsTrendDataset(Dataset):
    """
    Samples variable-length windows and variable prediction horizons from scalar series.
    Supports partial-patch right padding with an explicit validity channel and
    synthetic anomaly augmentation during training.
    """

    def __init__(
        self,
        series_list: list[np.ndarray],
        patch_size: int = 64,
        min_in_steps: int = 16,
        max_patches: int = 160,
        num_chunks: int = 4,
        min_horizon_ratio: float = 0.05,
        max_horizon_ratio: float = 0.50,
        samples_per_epoch: int = 20000,
        deterministic: bool = False,
        augment: bool = False,
        seed: int = 42,
        refine_steps: int = 4,
        refine_factor: int = 2,
        min_points_per_chunk: int = 2,
    ) -> None:
        self.patch_size = patch_size
        self.min_in_steps = min_in_steps
        self.max_patches = max_patches
        self.max_in_steps = max_patches * patch_size
        self.num_chunks = num_chunks
        self.refine_steps = refine_steps
        self.refine_factor = refine_factor
        self.min_points_per_chunk = min_points_per_chunk
        # Chunk counts the refiner is supervised on, multiplied by
        # refine_factor per step: 4 -> 8 -> 16 -> 32 -> 64 for the
        # defaults (factor 2); 4 -> 16 -> 64 with factor 4.
        self.refine_chunks = [
            num_chunks * (refine_factor**step)
            for step in range(1, refine_steps + 1)
        ]
        self.min_horizon_ratio = min_horizon_ratio
        self.max_horizon_ratio = max_horizon_ratio
        self.samples_per_epoch = samples_per_epoch
        self.deterministic = deterministic
        self.augment = augment
        self.seed = seed

        min_req = min_in_steps + num_chunks
        self.valid_series = [s for s in series_list if len(s) >= min_req]
        if not self.valid_series:
            raise ValueError(
                f"No series meets minimum required length of {min_req} steps."
            )

        # Weight sampling probability by sqrt(length) to balance short and long series
        lengths = np.array([len(s) for s in self.valid_series], dtype=np.float64)
        weights = np.sqrt(lengths)
        self.sample_probs = weights / weights.sum()

    def __len__(self) -> int:
        return self.samples_per_epoch

    @staticmethod
    def _sample_log_uniform_int(rng: np.random.Generator, low: int, high: int) -> int:
        if low >= high:
            return low
        val = np.exp(rng.uniform(np.log(low), np.log(high + 1e-6)))
        return int(np.clip(round(val), low, high))

    def __getitem__(self, idx: int) -> tuple:
        rng = (
            np.random.default_rng(self.seed + idx)
            if self.deterministic
            else np.random.default_rng()
        )

        series_idx = int(rng.choice(len(self.valid_series), p=self.sample_probs))
        series = self.valid_series[series_idx]
        total_len = len(series)

        # 1. Sample variable input length (log-uniform to cover partial patches and long sequences)
        max_in = min(self.max_in_steps, total_len - self.num_chunks)
        in_len = self._sample_log_uniform_int(rng, self.min_in_steps, max_in)

        # 2. Sample variable horizon length independent of fixed 20%
        avail_out = total_len - in_len
        high_out = min(
            avail_out, max(self.num_chunks, int(round(in_len * self.max_horizon_ratio)))
        )
        low_out = min(
            high_out, max(self.num_chunks, int(round(in_len * self.min_horizon_ratio)))
        )
        out_len = self._sample_log_uniform_int(rng, low_out, high_out)

        # 3. Sample window start position
        max_start = total_len - (in_len + out_len)
        start = int(rng.integers(0, max_start + 1))

        in_vals = series[start : start + in_len].copy()
        out_vals = series[start + in_len : start + in_len + out_len].copy()

        # Optional augmentations for abnormal cases (training only)
        if self.augment:
            # Sign flip (50%): covers both upward (accuracy) and downward (loss) trends
            if rng.random() < 0.5:
                in_vals = -in_vals
                out_vals = -out_vals

            # Inject single-step spike into input (10%)
            if rng.random() < 0.10 and in_len >= 4:
                spike_pos = int(rng.integers(0, in_len))
                scale = max(
                    float(np.std(in_vals)), abs(float(np.mean(in_vals))) * 0.1, 1e-3
                )
                in_vals[spike_pos] += float(
                    rng.choice([-1.0, 1.0]) * rng.uniform(5.0, 15.0) * scale
                )

            # Inject flat segment at tail or random position (5%)
            if rng.random() < 0.05 and in_len >= 8:
                flat_len = int(rng.integers(2, max(3, in_len // 3)))
                flat_start = int(rng.integers(0, in_len - flat_len + 1))
                in_vals[flat_start : flat_start + flat_len] = in_vals[flat_start]

        # 4. Safe instance normalization (before spike augmentation)
        mean = float(np.mean(in_vals))
        raw_std = float(np.std(in_vals))
        std = max(raw_std, abs(mean) * 1e-3, 1e-4)

        in_norm = np.clip((in_vals - mean) / std, -10.0, 10.0)
        out_norm = np.clip((out_vals - mean) / std, -10.0, 10.0)

        # Inject spike into normalized input only so mean/std and target remain intact
        if self.augment and rng.random() < 0.10 and in_len >= 4:
            spike_pos = int(rng.integers(0, in_len))
            in_norm[spike_pos] = np.clip(
                in_norm[spike_pos]
                + float(rng.choice([-1.0, 1.0]) * rng.uniform(3.0, 8.0)),
                -10.0,
                10.0,
            )

        in_diff = np.diff(in_norm, prepend=in_norm[0])
        in_diff = np.clip(in_diff, -10.0, 10.0)

        # 5. Step-level right-padding into [max_patches, patch_size, 3]
        num_patches = math.ceil(in_len / self.patch_size)
        x = np.zeros((self.max_patches, self.patch_size, 3), dtype=np.float32)
        x_flat = x.reshape(-1, 3)
        x_flat[:in_len, 0] = in_norm
        x_flat[:in_len, 1] = in_diff
        x_flat[:in_len, 2] = 1.0  # is_valid channel

        mask = np.zeros(self.max_patches, dtype=np.bool_)
        mask[:num_patches] = True
        last_idx = num_patches - 1

        # 6. Targets. Level 0 keeps the original form: per-chunk mean
        # deltas relative to the previous chunk mean (tail mean first).
        # The refiner steps are supervised on chunk mean *levels* relative
        # to the tail mean at each doubled resolution.
        boundaries = np.linspace(0, out_len, self.num_chunks + 1, dtype=np.int64)
        target_deltas = np.zeros(self.num_chunks, dtype=np.float32)

        tail_k = max(1, min(in_len, max(1, out_len // (self.num_chunks * 2))))
        tail_ref = float(np.mean(in_norm[-tail_k:]))
        prev_val = tail_ref

        for c in range(self.num_chunks):
            c_start = int(boundaries[c])
            c_end = int(boundaries[c + 1])
            curr_val = float(np.mean(out_norm[c_start:c_end]))
            target_deltas[c] = curr_val - prev_val
            prev_val = curr_val

        target_deltas = np.clip(target_deltas, -10.0, 10.0)

        level_targets: list[torch.Tensor] = []
        level_valid = np.zeros(len(self.refine_chunks), dtype=np.bool_)
        for li, chunks in enumerate(self.refine_chunks):
            b = np.linspace(0, out_len, chunks + 1, dtype=np.int64)
            means = np.zeros(chunks, dtype=np.float32)
            for c in range(chunks):
                seg = out_norm[int(b[c]) : int(b[c + 1])]
                # Empty chunks occur when out_len < chunks; that level is
                # masked out by level_valid below, so 0.0 is a placeholder.
                means[c] = float(np.mean(seg)) if seg.size else 0.0
            level_targets.append(
                torch.from_numpy(np.clip(means - tail_ref, -10.0, 10.0))
            )
            level_valid[li] = out_len >= chunks * self.min_points_per_chunk

        return (
            torch.from_numpy(x),
            torch.from_numpy(mask),
            torch.tensor(last_idx, dtype=torch.int64),
            torch.tensor(float(in_len), dtype=torch.float32),
            torch.tensor(float(out_len), dtype=torch.float32),
            torch.from_numpy(target_deltas),
            *level_targets,
            torch.from_numpy(level_valid),
        )


def _unpack_batch(batch, device):
    """Splits a collated batch: inputs, delta target, level targets, mask."""
    x, mask, last_idx, in_steps, horizon_steps = batch[:5]
    target_deltas = batch[5]
    level_targets = list(batch[6:-1])
    level_valid = batch[-1]
    move = lambda t: t.to(device, non_blocking=True)
    return (
        (move(x), move(mask), move(last_idx), move(in_steps), move(horizon_steps)),
        move(target_deltas),
        [move(t) for t in level_targets],
        move(level_valid),
    )


def _centers(n: int, device, dtype) -> torch.Tensor:
    return (torch.arange(n, device=device, dtype=dtype) + 0.5) / n


def combined_loss(encoder, refiner, inputs, target_deltas, level_targets, level_valid):
    """Encoder Laplace NLL on the 4-chunk deltas + refiner chain L1.

    The refiner chain runs exactly as at inference time: the encoder's own
    predicted levels are doubled step by step by the same refiner, and each
    step is supervised on the true levels at that resolution for the
    samples whose horizon is long enough for that resolution.
    Returns (total, encoder_nll, per-step MAE or None).
    """
    mu, sigma, latent = encoder(*inputs)
    loss0 = laplace_nll_loss(mu, sigma, target_deltas)
    values = torch.cumsum(mu, dim=-1)
    step_losses = []
    maes: list[float | None] = []
    for i, target in enumerate(level_targets):
        n = values.shape[1]
        pos = _centers(n, values.device, values.dtype).unsqueeze(0).expand_as(values)
        values = refiner(latent, values, pos)
        valid = level_valid[:, i]
        if bool(valid.any()):
            per_sample = (values - target).abs().mean(dim=-1)
            step_loss = per_sample[valid].mean()
            step_losses.append(step_loss)
            maes.append(float(step_loss.detach()))
        else:
            maes.append(None)
    total = loss0
    if step_losses:
        total = total + torch.stack(step_losses).mean()
    return total, float(loss0.detach()), maes


@torch.no_grad()
def evaluate(encoder, refiner, loader, device):
    """Returns (combined val loss, encoder NLL, per-step MAE list)."""
    encoder.eval()
    refiner.eval()
    total_sum = 0.0
    nll_sum = 0.0
    mae_sum: list[float] = []
    mae_count: list[int] = []
    for batch in loader:
        inputs, target_deltas, level_targets, level_valid = _unpack_batch(batch, device)
        total, nll0, maes = combined_loss(
            encoder, refiner, inputs, target_deltas, level_targets, level_valid
        )
        total_sum += total.item()
        nll_sum += nll0
        if not mae_sum:
            mae_sum = [0.0] * len(maes)
            mae_count = [0] * len(maes)
        for i, v in enumerate(maes):
            if v is not None:
                mae_sum[i] += v
                mae_count[i] += 1
    mae_avg = [
        (mae_sum[i] / mae_count[i] if mae_count and mae_count[i] else None)
        for i in range(len(mae_sum))
    ]
    return total_sum / len(loader), nll_sum / len(loader), mae_avg


def train(args: argparse.Namespace) -> None:
    set_seed(args.seed)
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
    min_length = args.min_in_steps + args.num_chunks
    cache_path = None if args.no_cache else (out_dir / "tfevents_cache.pkl")

    grouped = load_tfevents_grouped(
        logs_dir=args.logs_dir,
        min_length=min_length,
        tag_keywords=tag_keywords,
        cache_path=cache_path,
        max_scalars_per_tag=args.max_scalars_per_tag,
        num_workers=(args.load_workers if args.load_workers > 0 else None),
    )
    train_series, val_series = split_train_val(
        grouped, val_ratio=args.val_ratio, seed=args.seed
    )

    refine_steps = (
        args.refine_steps
        if args.refine_steps is not None
        else (4 if args.refiner_factor == 2 else 2)
    )

    train_dataset = TFEventsTrendDataset(
        series_list=train_series,
        patch_size=args.patch_size,
        min_in_steps=args.min_in_steps,
        max_patches=args.max_patches,
        num_chunks=args.num_chunks,
        min_horizon_ratio=args.min_horizon_ratio,
        max_horizon_ratio=args.max_horizon_ratio,
        samples_per_epoch=args.samples_per_epoch,
        deterministic=False,
        augment=True,
        seed=args.seed,
        refine_steps=refine_steps,
        refine_factor=args.refiner_factor,
        min_points_per_chunk=args.min_points_per_chunk,
    )
    val_dataset = TFEventsTrendDataset(
        series_list=val_series,
        patch_size=args.patch_size,
        min_in_steps=args.min_in_steps,
        max_patches=args.max_patches,
        num_chunks=args.num_chunks,
        min_horizon_ratio=args.min_horizon_ratio,
        max_horizon_ratio=args.max_horizon_ratio,
        samples_per_epoch=args.val_samples,
        deterministic=True,
        augment=False,
        seed=args.seed + 10000,
        refine_steps=refine_steps,
        refine_factor=args.refiner_factor,
        min_points_per_chunk=args.min_points_per_chunk,
    )
    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=(device.type == "cuda"),
        collate_fn=collate_skip_none,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=(device.type == "cuda"),
        collate_fn=collate_skip_none,
    )
    model = TrendPredictor(
        patch_size=args.patch_size,
        in_channels=3,
        max_patches=args.max_patches,
        d_model=128,
        n_heads=8,
        n_layers=5,
        ffn_mult=2,
        conv_kernel_size=5,
        num_chunks=args.num_chunks,
        dropout=0.1,
    ).to(device)
    refiner = RefinerModel(
        latent_dim=128, hidden_dim=args.refiner_hidden, factor=args.refiner_factor
    ).to(device)

    total_params = sum(p.numel() for p in model.parameters()) + sum(
        p.numel() for p in refiner.parameters()
    )
    logger.info(
        "Models initialized. Total parameters (encoder + refiner): %s",
        f"{total_params:,}",
    )

    optimizer = torch.optim.AdamW(
        list(model.parameters()) + list(refiner.parameters()),
        lr=args.lr,
        weight_decay=1e-2,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    pt_path = out_dir / "trend_predictor.pt"
    onnx_path = out_dir / "trend_predictor.onnx"
    refiner_pt_path = out_dir / "trend_refiner.pt"
    refiner_onnx_path = out_dir / "trend_refiner.onnx"

    best_val_loss = float("inf")
    patience_counter = 0

    for epoch in range(1, args.epochs + 1):
        model.train()
        refiner.train()
        running_loss = 0.0
        for step, batch in enumerate(train_loader, start=1):
            inputs, target_deltas, level_targets, level_valid = _unpack_batch(
                batch, device
            )

            optimizer.zero_grad(set_to_none=True)
            loss, _, _ = combined_loss(
                model, refiner, inputs, target_deltas, level_targets, level_valid
            )

            if not torch.isfinite(loss):
                raise RuntimeError(
                    f"Non-finite loss detected at epoch {epoch}, step {step}: {loss.item()}"
                )

            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                list(model.parameters()) + list(refiner.parameters()), max_norm=1.0
            )
            optimizer.step()

            running_loss += loss.item()
            if step % 100 == 0 or step == len(train_loader):
                logger.info(
                    "Epoch %03d step %d/%d | Train loss (running): %.4f",
                    epoch,
                    step,
                    len(train_loader),
                    running_loss / step,
                )

        scheduler.step()
        train_loss = running_loss / len(train_loader)
        val_loss, val_nll, val_maes = evaluate(model, refiner, val_loader, device)

        marker = ""
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            patience_counter = 0
            torch.save(model.state_dict(), pt_path)
            torch.save(refiner.state_dict(), refiner_pt_path)
            marker = " *best*"
        else:
            patience_counter += 1

        mae_str = " ".join(
            f"{chunks}:"
            + (f"{v:.4f}" if v is not None else "n/a")
            for chunks, v in zip(
                [
                    args.num_chunks * (args.refiner_factor**s)
                    for s in range(1, refine_steps + 1)
                ],
                val_maes,
            )
        )
        logger.info(
            "Epoch %03d/%03d | Train loss: %.4f | Val loss: %.4f "
            "| Val encoder NLL: %.4f | Val refiner MAE %s | LR: %.6f%s",
            epoch,
            args.epochs,
            train_loss,
            val_loss,
            val_nll,
            mae_str,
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
        refiner_pt_path,
    )
    model.load_state_dict(torch.load(pt_path, map_location="cpu", weights_only=True))
    refiner.load_state_dict(
        torch.load(refiner_pt_path, map_location="cpu", weights_only=True)
    )
    model_cpu = model.to("cpu")
    refiner_cpu = refiner.to("cpu")
    export_onnx(model_cpu, onnx_path, fixed_seq_len=True)
    logger.info("Exported encoder ONNX model to: %s", onnx_path)
    export_refiner_onnx(refiner_cpu, refiner_onnx_path)
    logger.info("Exported refiner ONNX model to: %s", refiner_onnx_path)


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
    parser.add_argument("--patch-size", type=int, default=64)
    parser.add_argument(
        "--refine-steps",
        type=int,
        default=None,
        help="Number of refiner steps to supervise. Default depends "
        "on --refiner-factor: 2 for factor 4 (4 -> 16 -> 64 "
        "chunks), 4 for factor 2 (4 -> 8 -> 16 -> 32 -> 64 chunks)",
    )
    parser.add_argument("--refiner-hidden", type=int, default=128)
    parser.add_argument(
        "--refiner-factor",
        type=int,
        choices=[2, 4],
        default=4,
        help="Resolution multiplier per refiner step (default 4). "
        "4 = quadrupling steps (4 -> 16 -> 64); 2 = doubling "
        "steps (4 -> 8 -> 16 -> 32 -> 64)",
    )
    parser.add_argument(
        "--min-points-per-chunk",
        type=int,
        default=2,
        help="A level is supervised only when the horizon gives each of "
        "its chunks at least this many points",
    )
    parser.add_argument("--min-in-steps", type=int, default=16)
    parser.add_argument("--max-patches", type=int, default=160)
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
        help="Disable reading/writing tfevents_cache.pkl",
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
