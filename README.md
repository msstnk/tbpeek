# tbpeak

![tbpeak AI Prediction](docs/ai-prediction.png)

A mobile-first TensorBoard scalar log viewer built with Python 3.12+ (FastAPI + uvicorn) and a lightweight SPA (no build step) using ECharts 5 via CDN. No TensorFlow required.

## Features

- **Mobile-first**: designed for phone browsers first — touch tooltips, collapsible tag groups, sticky controls, and per-card Step / Rel. Time, zoom, and height controls that stay usable on a small screen.
- **AI Prediction**: per-tag 🤖 toggle forecasts the Base Run's curve with an ONNX model that runs entirely in the browser. See [AI Prediction](#ai-prediction).
- **TensorBoard logs, parsed natively in Python**: a pure-Python streaming TFRecord + Event protobuf scalar parser (no TensorFlow dependency) supporting both TF1/PyTorch (`simple_value`) and TF2 (`tensor` 0-D numeric scalars), with CRC32C validation and safe skipping of incomplete trailing records.
- **Instant warm startup**: a 2-tier SQLite metadata cache plus lazy series loading and multiprocessing indexing — on warm restarts, unchanged files need zero event-file reads at startup, and series are loaded only when requested.
- **Prefix-grouped collapsible tags**: tags are grouped by `/` prefix (`val/`, `train/`, other prefixes, `Other`) and collapsed by default. Pinned tags appear in the `Pinned` group at the top and also remain in their original prefix group.
- **Views**: user-defined overlays that plot several tags on one card, with per-tag shared/own Y axes (up to 3) and solid/dashed styles.
- **Base Run (single) + Global Runs (multi) + per-tag Compare**:
  - **Base Run**: single primary run (defaults to latest), always drawn on top, used for diffs, outlier protection, and the sticky **Base Range** toggle.
  - **Global Runs**: multi-select runs displayed across all tags alongside the Base Run.
  - **Compare `A(tag)`**: per-tag comparison runs.
- **Sticky chart controls**:
  - **Hide Outliers**: clips extreme Y-axis outliers while always keeping the Base Run's latest value visible.
  - **Base Range**: restricts the X axis and Y autoscaling to the Base Run's range.
  - **EMA slider**: TensorBoard's exact bias-corrected EMA formula with a logarithmic slider mapping.
- **Mobile X & Y zoom with auto Y-rescaling**: per-card `Zoom` toggle (`X+`, `Y+`, bottom X slider, right-side Y slider). Zooming along X automatically rescales the Y axis to the visible window.
- **Continuous stitched Relative Time**: per-chart `Step` / `Rel. Time` toggle that interpolates gaps between split `events.out.tfevents.*` files using each tag's average within-file interval.

## Requirements

- Python 3.12+
- A directory tree of TensorBoard event files (`events.out.tfevents.*`) to serve
- For AI Prediction: a modern browser with WebAssembly (the model runs client-side via onnxruntime-web from CDN)

## Usage

With `uv`:

```bash
uv run python -m app --logdir /path/to/logdir --port 8000 --host 0.0.0.0
```

Or with pip:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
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

## AI Prediction

The 🤖 toggle on a tag card predicts where the Base Run's curve goes next: the next 25% of the series as four chunk means, drawn as a dashed line with a ±2σ band, with a power-law fit as fallback when the model cannot be loaded. Inference is client-side only; the server supplies raw points through `POST /api/raw-series`. The model file is `app/assets/trend_predictor.onnx`, and its training code lives in [`trend-pred/`](trend-pred/) — see [trend-pred/README.md](trend-pred/README.md) for the model, data pipeline, and training details.

## Security & Authentication

- This application has **no built-in authentication or authorization**.
- Place it behind a reverse proxy (Nginx, Caddy, Cloudflare Tunnel, Tailscale, etc.) to enforce access control and authentication.
- The backend is **strictly read-only** and blocks all path resolution outside `logdir` (including via symlinks).

## Running Tests

```bash
python -m unittest discover -s tests -v
```

## License

Apache License 2.0 — see [LICENSE](LICENSE).

## Notes

Planned work, in no particular order:

- **Object-oriented restructuring**: the frontend is a single IIFE in `app/static/app.js`; split it into classes/modules per concern (cards, charts, state, forecast).
- **Code refactoring**: reduce duplication between the tag-card, view-card, and detail-chart render paths, which currently implement axis scaling and tooltips separately.
- **Tests**: grow the suite beyond the current backend tests — frontend logic (forecast preprocessing, axis scaling) is currently verified ad hoc and should get permanent unit tests.
