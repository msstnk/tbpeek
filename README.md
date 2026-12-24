# tbpeak

A mobile-first TensorBoard scalar log viewer built with Python 3.12+ (FastAPI + uvicorn) and a single-file SPA using ECharts 5 via CDN.

## Features

- **Zero TensorFlow Dependency**: Pure-Python streaming TFRecord + Event protobuf scalar parser supporting both TF1/PyTorch (`simple_value`) and TF2 (`tensor` 0-D numeric scalars) with CRC32C validation and safe skipping of incomplete trailing records.
- **Instant Warm Startup (2-Tier SQLite Metadata Cache + Lazy Series Loading + Multiprocessing)**:
  - Stores `(run, filename, size, mtime_ns, max_wall_time, max_step, tags)` in a lightweight SQLite index (`meta_index.sqlite`) outside `logdir`. On warm restarts, unchanged files require **zero event-file reads and zero series decompression** at startup.
  - New or modified files are indexed in parallel via `ProcessPoolExecutor`.
  - Full time-series points for a run are loaded lazily on demand only when `/api/series` requests that run.
- **Prefix-Grouped Collapsible Tags**: Tags are grouped by `/` prefix (`val/`, `train/`, other prefixes, `Other`) and collapsed by default. Pinned tags appear in the `Pinned` group at the top **and also remain in their original prefix group**.
- **Base Run (Single) + Global Runs (Multi) + Per-Tag Compare**:
  - **Base Run**: Single primary run (defaults to latest run), always drawn on top (`z=20`), used for diffs, outlier protection, and the sticky **Base Range** toggle.
  - **Global Runs**: Multi-select runs displayed across all tags alongside the Base Run.
  - **Compare `A(tag)`**: Per-tag comparison runs.
- **Sticky Chart Controls**:
  - **Hide Outliers**: Clips extreme Y-axis outliers while always keeping the Base Run's latest value visible.
  - **Base Range**: Restricts X-axis and Y-autoscaling to the Base Run's range.
  - **EMA Slider**: Uses TensorBoard's exact bias-corrected EMA formula with a logarithmic slider mapping.
- **Mobile X & Y Zoom with Auto Y-Rescaling**: Per-card `Zoom` toggle (`X+`, `Y+`, `1:1`, bottom X slider, and right-side Y slider). Zooming along X automatically rescales the Y-axis to the min/max of the visible X window.
- **Continuous Stitched Relative Time**: Per-chart `Step` / `Rel. Time` toggle that interpolates gaps between split `events.out.tfevents.*` files using each tag's average within-file interval.
- **AI Prediction**: Per-tag 🤖 toggle overlays an in-browser ONNX forecast of the Base Run — the next 25% of the series as four chunk means with a ±2σ band — with a power-law fit as fallback. See [AI Prediction](#ai-prediction).

## AI Prediction

![AI Prediction](docs/ai-prediction.png)

The 🤖 toggle on a tag card predicts where the Base Run's curve goes next. Inference runs entirely in the browser (onnxruntime-web, WebAssembly) against `app/assets/trend_predictor.onnx`, a small Transformer trained on historical TensorBoard scalar curves. It reads the run's raw points (no EMA, no downsampling), forecasts the next 25% of the series as four chunk means, and draws them as a dashed line with a ±2σ band. If the model cannot be loaded, a power-law fit is drawn instead. Predictions apply to the Base Run only and are not shown in Views.

The training code for the model lives in [`trend-pred/`](trend-pred/) (`train.py`, `model.py`).

## Setup (Python 3.12+)

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
# Optional: pip install numba
```

Or with `uv`:

```bash
uv run python -m app --logdir /path/to/logdir --port 8000 --host 0.0.0.0
```

## Usage

```bash
python -m app --logdir /path/to/logdir --port 8000 --host 0.0.0.0
```

| Option | Required | Default | Description |
| :--- | :--- | :--- | :--- |
| `--logdir` | Yes | — | Root directory recursively scanned for `events.out.tfevents.*` |
| `--port` | No | `8000` | HTTP server port |
| `--host` | No | `127.0.0.1` | Bind address (use `0.0.0.0` behind a reverse proxy or on LAN) |
| `--workers` | No | `0` (auto) | Startup multiprocessing worker count (`1` disables multiprocessing) |
| `--cache-dir` | No | `~/.cache/tb_mobile_viewer/<hash>` | Custom persistent disk cache directory (outside `logdir`) |
| `--no-cache` | No | `false` | Disable persistent disk cache |

## Security & Authentication

- This application has **no built-in authentication or authorization**.
- Place it behind a reverse proxy (Nginx, Caddy, Cloudflare Tunnel, Tailscale, etc.) to enforce access control and authentication.
- The backend is **strictly read-only** and blocks all path resolution outside `logdir` (including via symlinks).

## Running Tests

```bash
python -m unittest discover -s tests -v
```
