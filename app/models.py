"""Pydantic API models for the TensorBoard Mobile Viewer."""

from __future__ import annotations

from pydantic import BaseModel, Field


class BranchSummary(BaseModel):
    id: int
    start_wall_time: float
    max_step: int
    is_default: bool


class RunSummary(BaseModel):
    run: str
    last_wall_time: float
    max_step: int | None
    tags: list[str]
    # One per step rewind (restart/resume); ids are 1-based, newest is default
    branches: list[BranchSummary] = Field(default_factory=list)
    default_branch: int = 1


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
    branch: int | None = None  # None or unknown: the default branch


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
    branch: int | None = None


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
