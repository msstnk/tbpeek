# tbpeek

tbpeek is a smartphone-native, lightweight server I built so I can check TensorBoard scalar logs while I'm out and about.

<p align="center">
  <img src="docs/ai-prediction.png" width="360" alt="tbpeek AI Prediction">
</p>

## Features

- **Mobile-first**: designed for phone browsers first — touch tooltips, collapsible tag groups, sticky controls, and per-card Step / Rel. Time, zoom, and height controls that stay usable on a small screen.
- **Intuitive UI**: built so you can just touch it and get it — no manual needed.
- **AI Prediction**: per-tag 🤖 toggle forecasts the Base Run's curve with an ONNX model that runs entirely in the browser. See [AI Prediction](#ai-prediction).
- **Python native**: a pure-Python streaming TFRecord + Event protobuf parser reads the logs — no TensorFlow required.
- **TensorBoard-style tag grouping**: like TensorBoard, tags are grouped by `/` prefix (`val/`, `train/`, …) and collapsed by default. Favorite tags can be pinned to a group at the top.
- **Views**: user-defined overlays that plot several tags on one card, with each tag on the Shared, Left or Right Y axis. Each run × tag line has its own color, line style and visibility, set in the view's legend; 🎲 there spreads the colors far apart again.
- **Run Selection**: a **Base Run** (the primary run everything is anchored to), **Global Runs** (shown across all tags), and per-tag **Compare** runs you can add tag by tag. Each run's visibility, color and line style (solid, dashed, dotted, halo) apply to every chart; line width can be picked there. Dragging a run name in a legend reorders runs (Base stays first), which is also their front-to-back order on the chart.
- **Mouse gestures**: drag to zoom into a box, right-click to switch Zoom on / off (in the fullscreen view: reset zoom), Shift + drag to pan. Left clicks in the plot cycle the tooltip: pinned → hidden → following.
- **Touch gestures**: pinch to zoom both axes, swipe with two fingers to zoom X or Y, and hold then drag to pan. Zooming keeps the Y axis where it was.
- **Settings**: line widths, auto reload interval and more, from the ☰ menu; saved per device.
- **Saved view state**: kept in the browser's localStorage, per device.
- **Run Branches**: restarting or resuming under the same run name rewinds steps; each such incarnation stays selectable in the run sheet (newest by default).
- **Continuous Relative Time**: unlike the original TensorBoard, Rel. Time does not honor each event's wall time — the axis is stitched from the series' own pace, so a run that was stopped and resumed still reads as one continuous curve.

## Requirements

- Python 3.12+
- A directory tree of TensorBoard event files (`events.out.tfevents.*`) to serve
- A modern browser with internet access: ECharts and onnxruntime-web are loaded from the jsDelivr CDN
- For AI Prediction: WebAssembly (the model runs client-side)

## Usage

```bash
uv run python -m app --logdir /path/to/logdir --port 8000 --host 0.0.0.0
```

Settings are also read from `~/.config/tbpeek.json` (`$XDG_CONFIG_HOME/tbpeek.json`). If the file does not exist, it is created from the options given on the command line. If it exists, command line options override it for that launch and the file is left unchanged.

```json
{
  "logdir": ["/path/to/logs", "/path/to/other-logs"],
  "bind": "127.0.0.1:8000",
  "workers": 0,
  "cache_dir": null,
  "no_cache": false
}
```

With several logdirs, run names are prefixed with the logdir's folder name.

| Option | Required | Default | Description |
| :--- | :--- | :--- | :--- |
| `--logdir` | Unless in the config | — | One or more root directories recursively scanned for `events.out.tfevents.*` |
| `--port` | No | `8000` | HTTP server port |
| `--host` | No | `127.0.0.1` | Bind address (use `0.0.0.0` behind a reverse proxy or on LAN) |
| `--workers` | No | `0` (auto) | Startup multiprocessing worker count (`1` disables multiprocessing) |
| `--cache-dir` | No | `~/.cache/tbpeek/<hash>` | Custom persistent disk cache directory (outside `logdir`) |
| `--no-cache` | No | `false` | Disable persistent disk cache |

## AI Prediction

The 🤖 toggle on a tag card predicts where the Base Run's curve goes next: the next 25% of the series as four chunk means, drawn as a dashed line with ±1σ and ±2σ bands, with a power-law fit as fallback when the model cannot be loaded. Inference is client-side only; the server supplies raw points through `POST /api/raw-series`. The model file is `app/assets/trend_predictor.onnx`, and its training code lives in [`trend-pred/`](trend-pred/) — see [trend-pred/README.md](trend-pred/README.md) for the model, data pipeline, and training details.

## Security & Authentication

- This application has **no built-in authentication or authorization**.
- Place it behind a reverse proxy (Nginx, Caddy, Cloudflare Tunnel, Tailscale, etc.) to enforce access control and authentication.
- The backend is **strictly read-only** and blocks all path resolution outside `logdir` (including via symlinks).

## Running Tests

```bash
uv run python -m unittest discover -s tests -v
```

Frontend unit tests (Node 22 or newer, no packages to install):

```bash
node --test 'tests/js/*.test.mjs'
```

The frontend is plain ES modules in `app/static/js/`, served as is with no build step.

## License

Apache License 2.0 — see [LICENSE](LICENSE).

## Notes

Planned work, in no particular order:

- **Tests**: add DOM-level tests for cards and sheets; unit tests currently cover the pure logic, the state store, gestures, and (by constructor injection) the loader and forecaster.
