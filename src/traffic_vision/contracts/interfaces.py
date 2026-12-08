from collections.abc import Iterator, Sequence
from typing import Protocol

from traffic_vision.config.models import RegionConfig
from traffic_vision.contracts.domain import (
    Detection,
    EventCandidate,
    FlowMetrics,
    MotionEstimate,
    TrackObservation,
    VideoFrame,
)


class StatefulComponent(Protocol):
    """Reset on new recording/scene; close must safely release resources."""

    def reset(self) -> None: ...
    def close(self) -> None: ...


class VideoReader(StatefulComponent, Protocol):
    def __iter__(self) -> Iterator[VideoFrame]: ...


class Detector(StatefulComponent, Protocol):
    def detect(self, frame: VideoFrame) -> Sequence[Detection]: ...


class Tracker(StatefulComponent, Protocol):
    def update(
        self, detections: Sequence[Detection], offset_seconds: float
    ) -> Sequence[TrackObservation]: ...


class MotionEstimator(StatefulComponent, Protocol):
    def update(
        self, tracks: Sequence[TrackObservation], offset_seconds: float
    ) -> Sequence[MotionEstimate]: ...


class FlowAggregator(StatefulComponent, Protocol):
    def update(
        self,
        tracks: Sequence[TrackObservation],
        motion: Sequence[MotionEstimate],
        regions: Sequence[RegionConfig],
        offset_seconds: float,
    ) -> Sequence[FlowMetrics]: ...


class CongestionEngine(StatefulComponent, Protocol):
    def update(self, metrics: Sequence[FlowMetrics]) -> Sequence[EventCandidate]: ...


class IncidentEngine(StatefulComponent, Protocol):
    def update(
        self,
        detections: Sequence[Detection],
        tracks: Sequence[TrackObservation],
        offset_seconds: float,
    ) -> Sequence[EventCandidate]: ...
