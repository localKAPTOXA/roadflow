from __future__ import annotations

from dataclasses import dataclass, field
from enum import StrEnum
from math import isfinite
from typing import Any, Literal

from pydantic import Field, model_validator

from traffic_vision.config.models import Identifier, Positive, Ratio, StrictModel


class ObjectClass(StrEnum):
    CAR = "car"
    TRUCK = "truck"
    BUS = "bus"
    MOTORCYCLE = "motorcycle"
    FLAME = "flame"
    SMOKE = "smoke"
    WARNING_TRIANGLE = "warning_triangle"


class TrackState(StrEnum):
    TENTATIVE = "tentative"
    CONFIRMED = "confirmed"
    LOST = "lost"
    FINISHED = "finished"


class CongestionState(StrEnum):
    UNKNOWN = "unknown"
    FREE = "free"
    CANDIDATE = "candidate"
    CONGESTED = "congested"
    RECOVERING = "recovering"


@dataclass(frozen=True, slots=True)
class BoundingBox:
    x_min: float
    y_min: float
    x_max: float
    y_max: float

    def __post_init__(self):
        values = (self.x_min, self.y_min, self.x_max, self.y_max)
        if not all(isfinite(v) for v in values):
            raise ValueError("box coordinates must be finite")
        if self.x_min < 0 or self.y_min < 0:
            raise ValueError("box coordinates must be nonnegative")
        if self.x_max <= self.x_min or self.y_max <= self.y_min:
            raise ValueError("box must have positive width and height")


@dataclass(frozen=True, slots=True)
class VideoFrame:
    camera_id: str
    video_id: str
    index: int
    offset_seconds: float
    width: int
    height: int
    image: Any = field(repr=False, compare=False)
    timestamp_valid: bool = True
    pts: int | None = None
    time_base: str | None = None
    source_seconds: float | None = None
    scene_id: str = "scene-0000"
    discontinuity: bool = False

    def __post_init__(self):
        if self.index < 0 or self.width <= 0 or self.height <= 0:
            raise ValueError("invalid frame dimensions or index")
        if not isfinite(self.offset_seconds) or self.offset_seconds < 0:
            raise ValueError("frame offset must be finite and nonnegative")


@dataclass(frozen=True, slots=True)
class Detection:
    object_class: ObjectClass
    box: BoundingBox
    score: float
    offset_seconds: float
    detector_version: str

    def __post_init__(self):
        if not isfinite(self.score) or not 0 <= self.score <= 1:
            raise ValueError("detection score must be in [0, 1]")
        if not isfinite(self.offset_seconds) or self.offset_seconds < 0:
            raise ValueError("detection offset must be finite and nonnegative")


@dataclass(frozen=True, slots=True)
class TrackObservation:
    track_id: str
    detection: Detection
    state: TrackState
    anchor: tuple[float, float]
    observed: bool = True


class MotionEstimate(StrictModel):
    track_id: Identifier
    value: float | None = Field(default=None, ge=0)
    unit: Literal["px/s", "km/h"]
    mode: Literal["relative", "calibrated"]
    valid: bool
    reason: str | None = None
    interval_seconds: Positive | None = None

    @model_validator(mode="after")
    def consistent_estimate(self):
        expected = "px/s" if self.mode == "relative" else "km/h"
        if self.unit != expected:
            raise ValueError("speed unit does not match motion mode")
        if self.valid:
            if self.value is None or self.interval_seconds is None or self.reason is not None:
                raise ValueError("valid motion requires value, interval and no error reason")
        elif self.value is not None or not self.reason:
            raise ValueError("invalid motion requires null value and a reason")
        return self


class FlowMetrics(StrictModel):
    roi_id: Identifier
    start_seconds: float = Field(ge=0)
    end_seconds: float = Field(ge=0)
    vehicle_count: int = Field(ge=0)
    valid_speed_count: int = Field(ge=0)
    speed_unit: Literal["px/s", "km/h"]
    mean_speed: float | None = Field(default=None, ge=0)
    median_speed: float | None = Field(default=None, ge=0)
    stopped_ratio: Ratio | None = None
    occupancy_ratio: Ratio | None = None
    quality: Literal["sufficient", "insufficient", "unavailable"]

    @model_validator(mode="after")
    def consistent_window(self):
        if self.end_seconds <= self.start_seconds:
            raise ValueError("metrics window must have positive duration")
        if self.valid_speed_count > self.vehicle_count:
            raise ValueError("valid_speed_count exceeds vehicle_count")
        if self.valid_speed_count == 0 and any(
            v is not None for v in (self.mean_speed, self.median_speed, self.stopped_ratio)
        ):
            raise ValueError("speed aggregates must be null when no valid speeds exist")
        return self


class EventCandidate(StrictModel):
    """Internal signal; the versioned external webhook schema is a later block."""

    roi_id: Identifier
    kind: Literal["congestion", "incident", "source_health"]
    transition: Literal["started", "updated", "ended", "detected", "changed"]
    offset_seconds: float = Field(ge=0)
    condition_started_seconds: float | None = Field(default=None, ge=0)
    reason: str = Field(min_length=1)
    related_track_ids: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def consistent_start(self):
        if (
            self.condition_started_seconds is not None
            and self.condition_started_seconds > self.offset_seconds
        ):
            raise ValueError("condition cannot start after confirmation")
        return self
