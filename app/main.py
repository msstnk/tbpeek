"""FastAPI application factory and HTTP endpoints."""

from __future__ import annotations

from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import FileResponse
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles

from app.models import (
    HealthResponse,
    RawSeriesRequest,
    RawSeriesResponse,
    RunSummary,
    SeriesBatchRequest,
    SeriesItemResponse,
    TagEntry,
    TagsResponse,
)
from app.store import LogStore

STATIC_DIR = Path(__file__).parent / "static"
MODEL_PATH = Path(__file__).resolve().parent / "assets" / "trend_predictor.onnx"


class _RevalidatedStaticFiles(StaticFiles):
    """Make browsers revalidate, so an upgrade never mixes old and new modules."""

    def file_response(self, *args, **kwargs):
        response = super().file_response(*args, **kwargs)
        response.headers["Cache-Control"] = "no-cache"
        return response


def create_app(
    logdir: str | Path | list[str],
    min_rescan_interval: float = 1.0,
    cache_dir: str | Path | None = "auto",
    workers: int = 0,
) -> FastAPI:
    """Create a read-only FastAPI application bound to `logdir`."""
    store = LogStore(
        logdir=logdir,
        min_rescan_interval=min_rescan_interval,
        cache_dir=cache_dir,
        workers=workers,
    )

    app = FastAPI(
        title="TensorBoard Mobile Viewer",
        version="1.1.0",
        docs_url=None,
        redoc_url=None,
    )
    app.state.store = store
    app.mount("/js", _RevalidatedStaticFiles(directory=STATIC_DIR / "js"), name="js")

    @app.get("/", response_class=HTMLResponse)
    def serve_index() -> HTMLResponse:
        html = (STATIC_DIR / "index.html").read_text(encoding="utf-8")
        css = (STATIC_DIR / "app.css").read_text(encoding="utf-8")
        try:
            model_ts = str(int(MODEL_PATH.stat().st_mtime))
        except OSError:
            model_ts = "0"
        html = html.replace("__TREND_MODEL_TS__", model_ts).replace("/*__APP_CSS__*/", css)
        return HTMLResponse(
            content=html,
            headers={"Cache-Control": "no-cache"},
        )

    @app.get("/api/health", response_model=HealthResponse)
    def get_health() -> HealthResponse:
        return HealthResponse(**store.get_health())

    @app.get("/api/runs", response_model=list[RunSummary])
    def get_runs() -> list[RunSummary]:
        return [RunSummary(**r) for r in store.get_runs()]

    @app.get("/api/tags", response_model=TagsResponse)
    def get_tags() -> TagsResponse:
        entries = [TagEntry(**t) for t in store.get_tags()]
        return TagsResponse(tags=entries)

    @app.post("/api/series", response_model=list[SeriesItemResponse])
    def post_series(body: SeriesBatchRequest) -> list[SeriesItemResponse]:
        reqs = [(item.run, item.tag, item.after_step, item.branch) for item in body.requests]
        items = store.get_series_batch(reqs, max_points=body.max_points)
        return [SeriesItemResponse(**item) for item in items]

    @app.post("/api/raw-series", response_model=RawSeriesResponse)
    def post_raw_series(body: RawSeriesRequest) -> RawSeriesResponse:
        # Raw points for client-side forecast inference: no LTTB, and the
        # tail cap matches the model's maximum input length.
        points = store.get_raw_points(body.run, body.tag, body.branch)
        total = len(points)
        return RawSeriesResponse(
            run=body.run, tag=body.tag, points=points[-10240:], total_points=total
        )

    @app.get("/trend_predictor.onnx")
    def get_forecast_model() -> FileResponse:
        return FileResponse(
            MODEL_PATH,
            media_type="application/octet-stream",
            headers={"Cache-Control": "public, max-age=86400"},
        )

    return app
