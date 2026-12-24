# trend-pred

Training code for the models behind tbpeek's **AI Prediction** feature: a generic forecaster for TensorBoard scalar curves. Given a prefix of a scalar series, an encoder predicts the mean level of four consecutive chunks of the horizon, each with an uncertainty scale, plus a latent vector. A separate small refiner model then raises the prediction resolution in two quadrupling steps (4 → 16 → 64 points) so the frontend can draw a more detailed curve as its CPU budget allows.

## Task and outputs

- Input: a variable-length prefix of a scalar series (16 to 10,240 points).
- Encoder target: the following horizon (5–50% of the prefix length), split into 4 chunks. For each chunk the encoder outputs `mu` (the chunk's mean, as a delta from the previous chunk's mean; the first chunk is relative to the input's tail mean) and `sigma` (a Laplace scale for that mean), plus `latent` (the conditioned last-patch representation, 128 dims).
- Refiner: takes `latent` and the current prediction as chunk mean *levels* (cumulative sums of `mu`) and returns levels at 4× the resolution. Each parent chunk produces three signed splits `(d_mid, d_left, d_right)` — two doubling steps composed into one call — with children `(parent − d_mid − d_left, parent − d_mid + d_left, parent + d_mid − d_right, parent + d_mid + d_right)`, so the children always average to the parent value: refinement adds shape only. It predicts values only, no distribution; the band remains the encoder's 4-chunk `sigma`. A factor-2 mode (one split `d` per parent, children `(parent − d, parent + d)`, chain 4 → 8 → 16 → 32 → 64) is retained as an alternative (`--refiner-factor 2`).
- Losses: Laplace negative log-likelihood over the encoder's four chunk deltas, plus an L1 loss on the refiner's levels at each supervised resolution (16/64 with factor 4; 8/16/32/64 with factor 2). A resolution is supervised for a sample only when the horizon gives each of its chunks at least 2 points. The refiner chain is trained free-running, on the encoder's own predictions, exactly as at inference time.
- A/B (30 epochs, identical data, best checkpoint): factor 4 vs factor 2 — val encoder NLL 0.3129 vs 0.3102; refiner MAE at 16: 0.3323 vs 0.3332, at 64: 0.3173 vs 0.3189. Equal-or-better at the shared resolutions with 2 refiner calls instead of 4 and 1/3 the point processing, so factor 4 is the standard.

## Preprocessing

Each sampled series is normalized by its own input window (mean/std, with a std floor of `max(|mean| * 1e-3, 1e-4)`), clipped to ±10, and turned into patches of 64 points with three channels: the normalized value; its first difference (the first value is prepended, so the diff is defined at every position; also clipped to ±10); and an `is_valid` channel marking real points versus right padding. At most 160 patches are used; longer inputs are taken from the tail.

## Models

`model.py` — two models, exported as two ONNX files:

- **Encoder** (`TrendPredictor`, ~0.97M parameters): a 5-layer Transformer (`d_model` 128) with a depthwise-convolution front end, RMSNorm and SwiGLU blocks, built only from ONNX-friendly operations (no SDPA). It is conditioned on `log(in_steps)` and `log(horizon_steps)`, so a single model serves all prefix/horizon combinations. The exported graph (`trend_predictor.onnx`) takes `x` / `mask` / `last_idx` / `in_steps` / `horizon_steps` and returns `mu` / `sigma` `[batch, 4]` and `latent` `[batch, 128]`.
- **Refiner** (`RefinerModel`, ~0.12M parameters): a per-chunk MLP (latent + value / neighbours / position → splits) with a dynamic chunk-count axis. The exported graph (`trend_refiner.onnx`) takes `latent` `[batch, 128]`, `values_in` `[batch, N]` and `pos` `[batch, N]` (chunk center fractions) and returns `values` `[batch, 4N]` for any N, so one file serves both refinement steps.

## Training

```bash
uv sync --no-install-project
.venv/bin/python train.py --logs-dir /path/to/tfevents-root --output-dir ./outputs
```

- `--logs-dir` (required) is scanned recursively for `events.out.tfevents.*`; the parsed series are cached as a pickle under the output directory.
- Each epoch samples 100,000 (prefix, horizon) pairs — prefix length log-uniform, horizon ratio uniform in 0.05–0.50 — and 20% of the files are held out for validation. Defaults: batch size 256, 30 epochs, lr 3e-4. See `train.py --help` for all options.
- The best checkpoints (by combined validation loss) are reloaded and exported to `trend_predictor.onnx` and `trend_refiner.onnx` in the output directory.

## Open data

Training can also draw on public learning-curve datasets; thanks to their authors:
- Hudson Esplanade TensorBoard logs (ASASLab, `ASASLab/hudson-esplanade-tensorboard`), CC BY 4.0.
- PD1 (Google Research, hyperbo/pint), CC BY 4.0.
- LCBench (Zimmer, Lindauer & Hutter), CC BY 4.0.
- NAS-Bench-201 (Dong & Yang).
- TaskSet (Google Research; released for research use, no explicit licence file in the CFBO mirror used).

Sources, download/conversion methods and measured statistics live in [open_data.md](open_data.md).

## Use in tbpeek

tbpeek serves the exported models under `app/assets/` and runs them in the browser (onnxruntime-web, WebAssembly). The frontend feeds the Base run's raw points (no EMA, no downsampling; tail-capped at 10,240) with the horizon fixed at 25% of the input. When the encoder returns, it immediately restores the four chunk means by cumulative summation and denormalization and draws them as a dashed line with a ±2σ band. It then calls the refiner twice (4 → 16 → 64), measuring the CPU time of each call and redrawing the line at the finer resolution while the measured load stays within budget; the band is not refined.

This directory is an independent project (its own `pyproject.toml`); the tbpeek application does not depend on it at runtime.
