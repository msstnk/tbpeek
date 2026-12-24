# trend-pred

Training code for the model behind tbpeek's **AI Prediction** feature: a generic forecaster for TensorBoard scalar curves. Given a prefix of a scalar series, it predicts how the curve continues — the mean level of four consecutive chunks of the horizon, each with an uncertainty scale.

## Task and outputs

- Input: a variable-length prefix of a scalar series (16 to 10,240 points).
- Target: the following horizon (5–50% of the prefix length), split into 4 chunks. For each chunk the model outputs `mu` (the chunk's mean, as a delta from the previous chunk's mean; the first chunk is relative to the input's tail mean) and `sigma` (a Laplace scale for that mean).
- Loss: Laplace negative log-likelihood over the four chunks.

## Preprocessing

Each sampled series is normalized by its own input window (mean/std, with a std floor of `max(|mean| * 1e-3, 1e-4)`), clipped to ±10, and turned into patches of 64 points with three channels:

1. the normalized value,
2. its first difference (the first value is prepended, so the diff is defined at every position; also clipped to ±10),
3. an `is_valid` channel marking real points versus right padding.

At most 160 patches are used; longer inputs are taken from the tail.

## Model

`model.py` — a 5-layer Transformer (`d_model` 128, ~0.97M parameters) with a depthwise-convolution front end, RMSNorm and SwiGLU blocks, built only from ONNX-friendly operations (no SDPA). It is conditioned on `log(in_steps)` and `log(horizon_steps)`, so a single model serves all prefix/horizon combinations. The exported ONNX graph takes `x` / `mask` / `last_idx` / `in_steps` / `horizon_steps` and returns `mu` / `sigma` of shape `[batch, 4]`.

## Training

```bash
uv sync
uv run python train.py --logs-dir /path/to/tfevents-root --output-dir ./outputs
```

- `--logs-dir` (required) is scanned recursively for `events.out.tfevents.*`; the parsed series are cached as a pickle under the output directory.
- Each epoch samples 100,000 (prefix, horizon) pairs — prefix length log-uniform, horizon ratio uniform in 0.05–0.50 — and 20% of the series are held out for validation. Defaults: batch size 256, 30 epochs, lr 3e-4. See `train.py --help` for all options.
- The best checkpoint (by validation loss) is reloaded and exported to `trend_predictor.onnx` in the output directory.

## Use in tbpeek

tbpeek serves the exported model at `app/assets/trend_predictor.onnx` and runs it in the browser (onnxruntime-web, WebAssembly). The frontend feeds the Base run's raw points (no EMA, no downsampling; tail-capped at 10,240) with the horizon fixed at 25% of the input, restores the four chunk means by cumulative summation and denormalization, and draws them as a dashed line with a ±2σ band.

This directory is an independent project (its own `pyproject.toml`); the tbpeek application does not depend on it at runtime.
