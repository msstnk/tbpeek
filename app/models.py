"""Pydantic API models for the TensorBoard Mobile Viewer."""

from __future__ import annotations

from pydantic import BaseModel, Field


class RunSummary(BaseModel):
    run: str
    last_wall_time: float
    max_step: int | None
    tags: list[str]
    # Hash of the run's event-file names; changes exactly when a new file
    # appears (a restart/resume), never on plain appends to a live file
    files_id: str = ""


class TagEntry(BaseModel):
    tag: str
    runs: list[str]


class TagsResponse(BaseModel):
    tags: list[TagEntry]


class SeriesItemRequest(BaseModel):
    run: str
    tag: str
    after_step: int | None = Field(
        default=None,
        description="Optional step threshold; if provided, only points with step > after_step are returned.",
    )


class SeriesBatchRequest(BaseModel):
    requests: list[SeriesItemRequest] = Field(default_factory=list)
    max_points: int = Field(default=1500, ge=2, le=50000)


class SeriesItemResponse(BaseModel):
    run: str
    tag: str
    # [step, value, wall_time, rel_time]
    points: list[tuple[int, float, float, float]]
    total_points: int
    downsampled: bool


class RawSeriesRequest(BaseModel):
    run: str
    tag: str


class RawSeriesResponse(BaseModel):
    run: str
    tag: str
    # [step, value, wall_time, rel_time], raw (no LTTB), tail-capped
    points: list[tuple[int, float, float, float]]
    total_points: int


class HealthResponse(BaseModel):
    status: str
    run_count: int
    last_scan_time: float
