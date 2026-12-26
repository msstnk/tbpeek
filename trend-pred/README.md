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
uv sync
.venv/bin/python -m trend_pred.train --logs-dir /path/to/tfevents-root --output-dir ./outputs
```

- Data: `--logs-dir` is scanned recursively for `events.out.tfevents.*`. Parsed series are cached under `data/.cache/<key>/` (key = sha1 of the resolved logs dir and scan parameters; flat float32 file plus a JSON index; `--no-cache` disables). The train/val split is by run (`--val-ratio`); with a single run it splits by series.
- Packed all-position training: several series share each row of `--packed-rows` rows; every full patch is a supervised position (all of them, every step; fixed shape of `--packed-rows` × `--max-patches` positions, unused slots carry weight 0).
  - Horizon ratio r = h / L per position: 0.25 with probability 0.5, otherwise log-uniform in [0.05, 0.50]; h is clipped to the segment, and positions with a horizon under 4 points are dropped.
  - Segment start is drawn from a head-anchor / tail-anchor / uniform mixture; samples are sign-flipped at random and get a linear ramp with probability `--ramp-prob`.
  - Validation is deterministic and covers every position with r = 0.25.
- Loss: pinball loss only, averaged over all (chunk, τ), against the realized chunk mean level. The τ = 0.50 term doubles as the level L1.
- Each epoch logs train / val loss, the median L1 (mean |L_c − Q50|), mean Sigma (frame units), and the validation coverage P(L_c ≤ Q(τ)) for each of the 9 τ (target: τ itself).
- The best checkpoint (by validation loss) is exported to `trend_predictor.onnx` in `--output-dir`. ONNX inputs: `x, mask, last_idx, in_steps, horizon_steps, log_scale_ratio`; output: `q`.

### Tiny model (default: `--d-model 64`)

253,156 parameters (5 blocks, 8 heads, SwiGLU FFN ×2, RMSNorm, no biases except `cond_proj` and the head output). Structure (`print(model)`, d_model = 64):

```
TrendPredictor(
  (patch_embed): Linear(64 -> 64)                  # 32 points x 2 channels
  (embed_dropout): Dropout(p=0.1)
  (blocks): 5 x TransformerBlock(
    (norm1): RMSNorm
    (attn): CausalSelfAttention(qkv: Linear(64 -> 192), out_proj: Linear(64 -> 64), dropout 0.1)
    (norm2): RMSNorm
    (ffn): SwiGLU(w_gate/w_up: Linear(64 -> 128), w_down: Linear(128 -> 64), dropout 0.1)
  )
  (cond_proj): Linear(3 -> 64, bias)               # log in_steps, log horizon, log scale ratio
  (head): PredictionHead(
    (norm): RMSNorm
    (swiglu): SwiGLU(64 -> 128 -> 64)
    (proj): Linear(64 -> 36, bias)                 # 4 chunks x 9 quantiles
  )
)
```

### `train.py` options

| Option | Default | Description |
|---|---|---|
| `--logs-dir` | (required) | root scanned recursively for `events.out.tfevents.*` |
| `--output-dir` | `./outputs` | checkpoint, ONNX and render PNGs |
| `--tags` | `""` (all) | comma-separated substring filter for tags |
| `--val-ratio` | 0.2 | validation share (split by run, by series if one run) |
| `--load-workers` | 0 (auto) | processes for parsing tfevents |
| `--max-scalars-per-tag` | 0 (all) | cap per series, for memory |
| `--no-cache` | off | disable the series cache in `data/.cache/` |
| `--patch-size` | 32 | points per patch |
| `--max-patches` | 256 | max patches per series |
| `--d-model` | 64 | model width |
| `--packed-rows` | 128 | rows per packed batch |
| `--anchor-head-prob` | 0.2 | segment-start head anchor probability |
| `--anchor-tail-prob` | 0.2 | segment-start tail anchor probability |
| `--ramp-prob` | 0.2 | per-segment linear-ramp augmentation probability |
| `--ramp-max` | 2.0 | ramp delta ~ U(±ramp-max × scale) |
| `--epochs` | 100 | epochs |
| `--lr` | 1e-4 | learning rate (cosine decay) |
| `--patience` | 5 | early-stopping patience (0 = off) |
| `--num-workers` | 4 | DataLoader workers |
| `--seed` | 42 | random seed |
| `--limit-val-steps` | 0 (all) | cap validation steps |
| `--no-compile` | off | skip `torch.compile` (debugging) |
| `--render-data-dir` | `""` (off) | tfevents dir; when set, every new best val renders the series below to `<output-dir>/epXXX_renderXX.png` via a temporary ONNX (failures only warn) |
| `--render-tags` | `lora_rank/hlora_k99/L10_up,lora_rank/vlora_k99/L1_up,lora_rank/hlora_k99/L1_down,val/mor_aux_mae,val/bpb` | exact tags rendered, in order (the index is the `renderXX` number); missing tags are skipped |

## Render check

```bash
.venv/bin/python -m trend_pred.render_check --encoder outputs/trend_predictor.onnx --data-dir samples --out-dir renders
```

Runs the exported model on series read straight from tfevents files and writes one PNG per series (history, true future, the 4-chunk Q50 centre line, and the centre ± Sigma band), with the ±Sigma point coverage of the true future.

### `render_check.py` options

| Option | Default | Description |
|---|---|---|
| `--encoder` | (required) | encoder ONNX path (output `q`) |
| `--data-dir` | `samples/` next to the script | tfevents tree |
| `--out-dir` | `renders/` in the current dir | PNG output dir |
| `--tags` | all | only tags containing any of these substrings |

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
- TaskSet (Google Research), CC BY 4.0. The official data is high quality but holds many similar settings, so we download CFBO's preprocessed, averaged subset. If you want all of it (about 95 GB), it is at `gs://gresearch/task_set_data/`.

Sources, download/conversion methods and measured statistics live in [docs/curve_datasets.md](docs/curve_datasets.md).

## Use in tbpeek

tbpeek serves the exported models under `app/assets/` and runs them in the browser (onnxruntime-web). This directory is an independent project (its own `pyproject.toml`); the tbpeek application does not depend on it at runtime. The frontend's frame computation must follow the origin-frame rule above (recent-window scale, `log_scale_ratio` input).
