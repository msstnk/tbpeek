# trend-pred

Training code for the models behind tbpeek's **AI Prediction** feature: a generic forecaster for TensorBoard scalar curves. Given a prefix of a scalar series, an encoder predicts the level of four consecutive chunks of the horizon with uncertainty and envelope outputs, and a small TrendHead turns those into a 64-point curve.

## Task and outputs

- Input: a variable-length prefix (at least 36 points = one 32-point patch + 4 future points; up to `--max-patches` × `--patch-size` = 8,192 points).
- Horizon: a fraction of the prefix length, split into 4 chunks.
- Encoder outputs (`trend_predictor.onnx`):
  - `mu` `[B, 4]`: chunk mean levels as deltas (the first relative to the prefix tail mean).
  - `sigma` `[B, 16]`: Laplace scales of the 16 sub-chunk levels around their parent chunk's level.
  - `env_lo` / `env_hi` `[B, 4]`: per-chunk min / max envelope of the future points.
  - `latent` `[B, d_model]`: conditioned last-patch representation, fed to the TrendHead.
- TrendHead outputs (`trend_head.onnx`; inputs `latent`, `mu`, `tail`): `values` `[B, 64]` = `trend` + `residual`.
  - `trend`: a 7-term cosine basis whose chunk means are projected onto the encoder's levels.
  - `residual`: a per-point MLP followed by a light 1D conv along the 64-point axis, then projected to zero mean inside each chunk, so chunk means stay equal to the encoder levels.
  - It is supervised only when the horizon is at least 64 points (`--min-points-per-chunk`, default 1).

## Frames and preprocessing

- Encoder input: patches of 32 points with two channels, the value and its first difference, both clipped to ±10. Each patch is normalized by its own causal frame (statistics of the prefix up to that patch's end).
- Origin frame (used for targets and for restoring predictions): mean = full-prefix mean; scale = p90 − p10 of the last `min(L, 512)` points, falling back to that window's std, then to the full-prefix scale (p90 − p10, then std, then 1.0).
- Conditioning: `log(in_steps)`, `log(horizon_steps)` and `log(scale_local / scale_global)` (the encoder ONNX inputs `in_steps`, `horizon_steps`, `log_scale_ratio`).

## Training

```bash
uv sync --no-install-project
.venv/bin/python train.py --logs-dir /path/to/tfevents-root --output-dir ./outputs
```

- Data: `--logs-dir` is scanned recursively for `events.out.tfevents.*`. Parsed series are cached under `data/.cache/<key>/` (key = sha1 of the resolved logs dir and scan parameters; flat float32 file plus a JSON index; `--no-cache` disables). The train/val split is by run (`--val-ratio`); with a single run it splits by series.
- Packed all-position training: several series share each row of `--packed-rows` rows; every full patch is a candidate supervised position, and `--packed-positions` of them are kept per step.
  - Horizon ratio r = h / L per position: 0.25 with probability 0.5, otherwise log-uniform in [0.05, 0.50]; h is clipped to the segment, and positions that fall below 4 points are dropped.
  - Position sampling is balanced over `log2(L)` bins (weight inversely proportional to the bin's candidates, capped at 4× the median).
  - Segment start is drawn from a head-anchor / tail-anchor / uniform mixture; samples are sign-flipped at random and get a linear ramp with probability `--ramp-prob`.
  - Validation is deterministic and covers every position with r = 0.25.
- Losses (weights in parentheses):
  - delta L1 on `mu`;
  - L1 of the head's 64-point values, plus pooled 16-level means (`--level16-weight`) and the cosine-trend projection (`--trend-weight`);
  - sigma: Laplace NLL of the raw future points of each sub-chunk around the detached parent chunk level (`--w-sigma16`);
  - envelope: pinball loss on per-chunk min / max with quantiles `--env-tau-lo` / `--env-tau-hi` (`--w-env`).
- Each epoch logs validation loss, MAE at 16/64 points, `s16_nll`, pinball loss, envelope inclusion rate and width, and residual diagnostics (`|res|`, `|res|/|trend-mean|`).
- The best checkpoint (by validation loss) is exported to `trend_predictor.onnx` and `trend_head.onnx` in `--output-dir`.

### Flags (defaults)

| Group | Flags |
|---|---|
| Data | `--logs-dir` (required), `--tags` (substring filter), `--val-ratio` 0.2, `--load-workers` 0 (auto), `--max-scalars-per-tag` 0 (all), `--no-cache` |
| Model | `--patch-size` 32, `--max-patches` 256, `--d-model` 128, `--head-hidden` 128, `--head-fourier-k` 1 |
| Sampling | `--packed-rows` 128, `--packed-positions` 24576, `--anchor-head-prob` 0.2, `--anchor-tail-prob` 0.2, `--ramp-prob` 0.25, `--ramp-max` 2.0 |
| Loss | `--min-points-per-chunk` 1, `--level16-weight` 0.5, `--trend-weight` 0.5, `--w-sigma16` 1.0, `--w-env` 1.0, `--env-tau-lo` 0.05, `--env-tau-hi` 0.95 |
| Run | `--output-dir` ./outputs, `--epochs` 30, `--lr` 3e-4, `--patience` 0 (off), `--num-workers` 4, `--seed` 42, `--limit-val-steps` 0, `--no-compile` |

## Render check

```bash
.venv/bin/python render_check.py --encoder outputs/trend_predictor.onnx --head outputs/trend_head.onnx --data-dir samples --out-dir renders
```

Runs the exported pair on series read straight from tfevents files and writes one PNG per series (history, true future, chunk levels with ±2σ band, envelope, 64-point curve), with inclusion statistics. Optional: `--tags`.

## Open data

Training can also draw on public learning-curve datasets; thanks to their authors:
- Hudson Esplanade TensorBoard logs (ASASLab, `ASASLab/hudson-esplanade-tensorboard`), CC BY 4.0.
- PD1 (Google Research, hyperbo/pint), CC BY 4.0.
- LCBench (Zimmer, Lindauer & Hutter), CC BY 4.0.
- NAS-Bench-201 (Dong & Yang).
- TaskSet (Google Research; released for research use, no explicit licence file in the CFBO mirror used).

Sources, download/conversion methods and measured statistics live in [open_data.md](open_data.md).

## Use in tbpeek

tbpeek serves the exported models under `app/assets/` and runs them in the browser (onnxruntime-web). This directory is an independent project (its own `pyproject.toml`); the tbpeek application does not depend on it at runtime. The frontend's frame computation must follow the origin-frame rule above (recent-window scale, `log_scale_ratio` input).
