# trend-pred

Training code for the models behind tbpeek's **AI Prediction** feature: a generic forecaster for TensorBoard scalar curves. Given a prefix of a scalar series, a single encoder predicts, for each of four consecutive chunks of the horizon, K = 9 quantiles of the chunk's mean level. The centre line and the uncertainty band are derived from those quantiles.

## Task and outputs

- Input: a variable-length prefix (at least 36 points = one 32-point patch + 4 future points; up to `--max-patches` × `--patch-size` = 8,192 points).
- Horizon: a fraction of the prefix length, split into 4 chunks.
- Output (`trend_predictor.onnx`, the only exported model): `q` `[B, 4, 9]`, the quantiles at τ = 0.02, 0.05, 0.16, 0.30, 0.50, 0.70, 0.84, 0.95, 0.98 of each chunk's future mean level, relative to the prefix tail mean (tailRef, origin frame). Non-decreasing in τ by construction: the median is a raw output (the level itself) and the other 8 raw outputs are gaps accumulated outward through softplus.
- Derived (display / diagnostics, not model outputs): centre = Q(0.50); Sigma = (Q(0.84) − Q(0.16)) / 2, a ±1σ-equivalent half-width.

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
  - Horizon ratio r = h / L per position: 0.25 with probability 0.5, otherwise log-uniform in [0.05, 0.50]; h is clipped to the segment, and positions with a horizon under 4 points are dropped.
  - Position sampling is balanced over `log2(L)` bins (weight inversely proportional to the bin's candidates, capped at 4× the median).
  - Segment start is drawn from a head-anchor / tail-anchor / uniform mixture; samples are sign-flipped at random and get a linear ramp with probability `--ramp-prob`.
  - Validation is deterministic and covers every position with r = 0.25.
- Loss: pinball loss only, averaged over all (chunk, τ), against the realized chunk mean level. The τ = 0.50 term doubles as the level L1.
- Each epoch logs train / val loss, the median L1 (mean |L_c − Q50|), mean Sigma (frame units), and the validation coverage P(L_c ≤ Q(τ)) for each of the 9 τ (target: τ itself).
- The best checkpoint (by validation loss) is exported to `trend_predictor.onnx` in `--output-dir`. ONNX inputs: `x, mask, last_idx, in_steps, horizon_steps, log_scale_ratio`; output: `q`.

### Flags (defaults)

| Group | Flags |
|---|---|
| Data | `--logs-dir` (required), `--tags` (substring filter), `--val-ratio` 0.2, `--load-workers` 0 (auto), `--max-scalars-per-tag` 0 (all), `--no-cache` |
| Model | `--patch-size` 32, `--max-patches` 256, `--d-model` 128 |
| Sampling | `--packed-rows` 128, `--packed-positions` 24576, `--anchor-head-prob` 0.2, `--anchor-tail-prob` 0.2, `--ramp-prob` 0.25, `--ramp-max` 2.0 |
| Run | `--output-dir` ./outputs, `--epochs` 30, `--lr` 3e-4, `--patience` 0 (off), `--num-workers` 4, `--seed` 42, `--limit-val-steps` 0, `--no-compile` |

## Render check

```bash
.venv/bin/python render_check.py --encoder outputs/trend_predictor.onnx --data-dir samples --out-dir renders
```

Runs the exported model on series read straight from tfevents files and writes one PNG per series (history, true future, the 4-chunk Q50 centre line, and the centre ± Sigma band), with the ±Sigma point coverage of the true future. Optional: `--tags`.

## Tests

```bash
.venv/bin/python -m unittest discover -s tests
```

Checks quantile monotonicity, the median/gap parameterization, the pinball form and the ONNX export (output `q [B, 4, 9]`, matching torch).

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
