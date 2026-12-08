from __future__ import annotations

from pathlib import Path
from typing import Literal

import yaml
from pydantic import Field, model_validator

from traffic_vision.config.models import OutputConfig, Positive, SourceConfig, StrictModel


class ReaderOptions(StrictModel):
    stream_index: int = Field(default=0, ge=0, description="Ordinal among video streams")
    start_seconds: float = Field(default=0, ge=0)
    end_seconds: Positive | None = None
    every_n: int = Field(default=1, ge=1)
    every_seconds: Positive | None = None
    max_frames: int | None = Field(default=None, gt=0)
    timestamp_policy: Literal["error", "skip"] = "error"
    decode_policy: Literal["error", "stop"] = "error"
    max_gap_seconds: Positive = 2
    gap_policy: Literal["mark", "error"] = "mark"
    scene_boundaries_seconds: list[float] = Field(default_factory=list)

    @model_validator(mode="after")
    def consistent_options(self):
        if self.end_seconds is not None and self.end_seconds <= self.start_seconds:
            raise ValueError("end_seconds must be greater than start_seconds")
        if self.every_seconds is not None and self.every_n != 1:
            raise ValueError("choose every_n OR every_seconds")
        boundaries = self.scene_boundaries_seconds
        if any(value <= 0 for value in boundaries) or boundaries != sorted(set(boundaries)):
            raise ValueError("scene boundaries must be strictly increasing and positive")
        return self


class VideoConfig(StrictModel):
    """Video-only commands never require detector weights or road geometry."""

    schema_version: Literal["1.0"] = "1.0"
    source: SourceConfig
    output: OutputConfig = Field(default_factory=OutputConfig)
    reader: ReaderOptions = Field(default_factory=ReaderOptions)


def load_video_config(path: Path) -> VideoConfig:
    path = path.resolve()
    config = VideoConfig.model_validate(yaml.safe_load(path.read_text(encoding="utf-8")))
    config.source.path = (path.parent / config.source.path).resolve()
    config.output.directory = (path.parent / config.output.directory).resolve()
    return config
