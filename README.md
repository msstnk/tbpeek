# tbpeak

tbpeek is a TensorBoard の scalar ログを外出先でも見たい僕のために作られた、スマホネイティブなライトウェイトサーバーです。

<img src="docs/ai-prediction.png" width="360" alt="tbpeak AI Prediction">

## Features

- **Mobile-first**: designed for phone browsers first — touch tooltips, collapsible tag groups, sticky controls, and per-card Step / Rel. Time, zoom, and height controls that stay usable on a small screen.
- **Intuitive UI**: built so you can just touch it and get it — no manual needed.
- **AI Prediction**: per-tag 🤖 toggle forecasts the Base Run's curve with an ONNX model that runs entirely in the browser. See [AI Prediction](#ai-prediction).
- **Python native**: a pure-Python streaming TFRecord + Event protobuf parser reads the logs — no TensorFlow required. Both TF1/PyTorch (`simple_value`) and TF2 (`tensor` 0-D numeric scalars) are supported, with CRC32C validation and safe skipping of incomplete trailing records.
- **Instant warm startup**: a 2-tier SQLite metadata cache plus lazy series loading and multiprocessing indexing — on warm restarts, unchanged files need zero event-file reads at startup, and series are loaded only when requested.
- **TensorBoard-style tag grouping**: like TensorBoard, tags are grouped by `/` prefix (`val/`, `train/`, …) and collapsed by default. Favorite tags can be pinned to a group at the top.
- **Views**: user-defined overlays that plot several tags on one card, with per-tag shared/own Y axes (up to 3) and solid/dashed styles.
- **Run Selection**: a **Base Run** (the primary run everything is anchored to), **Global Runs** (shown across all tags), and per-tag **Compare** runs you can add tag by tag.
- **Continuous Relative Time**: unlike the original TensorBoard, Rel. Time does not honor each event's wall time — the axis is stitched from the series' own pace, so a run that was stopped and resumed still reads as one continuous curve.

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
- **Tests**: grow the suite beyond the current backend tests — frontend logic (forecast preprocessing, axis scaling) is currently verified ad hoc and should get permanent unit tests, and restructure components around dependency injection so they can be tested in isolation.
