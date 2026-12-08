from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Annotated, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, HttpUrl, model_validator

Positive = Annotated[float, Field(gt=0, allow_inf_nan=False)]
Ratio = Annotated[float, Field(ge=0, le=1, allow_inf_nan=False)]
Identifier = Annotated[str, Field(pattern=r"^[A-Za-z0-9][A-Za-z0-9_.-]*$")]
Point = tuple[
    Annotated[float, Field(ge=0, allow_inf_nan=False)],
    Annotated[float, Field(ge=0, allow_inf_nan=False)],
]


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid", validate_default=True, allow_inf_nan=False)


class SourceConfig(StrictModel):
    path: Path
    camera_id: Identifier
    video_id: Identifier
    mode: Literal["batch", "realtime"] = "batch"
    started_at: datetime | None = None

    @model_validator(mode="after")
    def aware_time(self):
        if self.started_at is not None and self.started_at.utcoffset() is None:
            raise ValueError("source.started_at must include a timezone")
        return self


class RegionConfig(StrictModel):
    roi_id: Identifier
    road_segment_id: Identifier
    direction_id: Identifier
    polygon: list[Point] = Field(min_length=3)
    exclusions: list[list[Point]] = Field(default_factory=list)
    counting_line: tuple[Point, Point] | None = None

    @model_validator(mode="after")
    def polygon_shape(self):
        for points in [self.polygon, *self.exclusions]:
            if len(set(points)) < 3:
                raise ValueError("polygon needs at least three distinct points")
            area = sum(
                a[0] * b[1] - b[0] * a[1]
                for a, b in zip(points, points[1:] + points[:1], strict=True)
            )
            if abs(area) < 1e-8:
                raise ValueError("polygon has zero area")
        if self.counting_line and self.counting_line[0] == self.counting_line[1]:
            raise ValueError("counting_line endpoints must differ")
        return self


class DetectorConfig(StrictModel):
    backend: Literal["ann", "spikeyolo"] = "ann"
    weights: Path
    version: Identifier
    image_size: int = Field(default=640, gt=0)
    confidence: Ratio = 0.25
    iou: Ratio = 0.7
    device: str = "cpu"


class TrackerConfig(StrictModel):
    backend: Literal["bytetrack"] = "bytetrack"
    confirmation_observations: int = Field(default=3, gt=0)
    lost_timeout_seconds: Positive = 2
    history_seconds: Positive = 30


class MotionConfig(StrictModel):
    mode: Literal["relative", "calibrated"] = "relative"
    calibration_path: Path | None = None
    window_seconds: Positive = 2
    stop_threshold: Positive = 2
    stop_duration_seconds: Positive = 5

    @model_validator(mode="after")
    def calibrated_requires_file(self):
        if self.mode == "calibrated" and self.calibration_path is None:
            raise ValueError("calibrated motion requires calibration_path")
        if self.mode == "relative" and self.calibration_path is not None:
            raise ValueError("relative motion must not specify calibration_path")
        return self


class CongestionConfig(StrictModel):
    window_seconds: Positive = 10
    minimum_vehicles: int = Field(default=3, gt=0)
    stopped_ratio: Ratio = 0.7
    occupancy_ratio: Ratio = 0.5
    confirmation_seconds: Positive = 60
    recovery_seconds: Positive = 30
    update_seconds: Positive = 30
    signal_profile: Literal["limited", "known_phase", "configured_cycle"] = "limited"
    signal_cycle_seconds: Positive | None = None

    @model_validator(mode="after")
    def cycle_required(self):
        if self.signal_profile == "configured_cycle" and self.signal_cycle_seconds is None:
            raise ValueError("configured_cycle requires signal_cycle_seconds")
        return self


class IncidentConfig(StrictModel):
    enabled: bool = False
    flame_confirmation_seconds: Positive = 2
    smoke_confirmation_seconds: Positive = 5
    triangle_confirmation_seconds: Positive = 3
    stopped_vehicle_seconds: Positive = 60
    duplicate_suppression_seconds: Positive = 30


class DeliveryConfig(StrictModel):
    enabled: bool = False
    url: HttpUrl = "http://127.0.0.1:8000/api/v1/traffic-events"
    token_env: str = Field(default="ROADFLOW_WEBHOOK_TOKEN", pattern=r"^[A-Z_][A-Z0-9_]*$")
    queue_path: Path = Path("outputs/queue.sqlite3")
    connect_timeout_seconds: Positive = 5
    response_timeout_seconds: Positive = 10
    max_attempts: int = Field(default=8, gt=0)
    max_queue_messages: int = Field(default=10000, gt=0)

    @model_validator(mode="after")
    def safe_url(self):
        if self.url.username or self.url.password or self.url.query or self.url.fragment:
            raise ValueError("delivery URL must not contain credentials, query or fragment")
        if self.url.scheme == "http" and self.url.host not in {"localhost", "127.0.0.1", "[::1]"}:
            raise ValueError("remote delivery requires HTTPS")
        return self


class OutputConfig(StrictModel):
    directory: Path = Path("outputs")
    visualization: bool = False
    evidence: bool = False
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR"] = "INFO"
    retention_days: int = Field(default=7, gt=0)


class AppConfig(StrictModel):
    schema_version: Literal["1.0"] = "1.0"
    source: SourceConfig
    regions: list[RegionConfig] = Field(min_length=1)
    detector: DetectorConfig
    tracker: TrackerConfig = Field(default_factory=TrackerConfig)
    motion: MotionConfig = Field(default_factory=MotionConfig)
    congestion: CongestionConfig = Field(default_factory=CongestionConfig)
    incidents: IncidentConfig = Field(default_factory=IncidentConfig)
    delivery: DeliveryConfig = Field(default_factory=DeliveryConfig)
    output: OutputConfig = Field(default_factory=OutputConfig)

    @model_validator(mode="after")
    def unique_regions(self):
        ids = [region.roi_id for region in self.regions]
        if len(set(ids)) != len(ids):
            raise ValueError("roi_id must be unique")
        return self

    def resource_errors(self) -> list[str]:
        paths = {"source.path": self.source.path, "detector.weights": self.detector.weights}
        if self.motion.calibration_path:
            paths["motion.calibration_path"] = self.motion.calibration_path
        return [
            f"{name}: file does not exist: {path}"
            for name, path in paths.items()
            if not path.is_file()
        ]


def load_config(path: Path) -> AppConfig:
    """Resolve relative resource/output paths against the YAML file's directory."""
    path = path.resolve()
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    config = AppConfig.model_validate(raw)
    for obj, field in [
        (config.source, "path"),
        (config.detector, "weights"),
        (config.motion, "calibration_path"),
        (config.delivery, "queue_path"),
        (config.output, "directory"),
    ]:
        value = getattr(obj, field)
        if value is not None:
            setattr(obj, field, (path.parent / value).resolve())
    return config
