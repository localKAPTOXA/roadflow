from __future__ import annotations

import bisect
import time
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from typing import Any

from traffic_vision.config.models import SourceConfig
from traffic_vision.config.video import ReaderOptions
from traffic_vision.contracts.domain import VideoFrame
from traffic_vision.video.errors import VideoError


@dataclass(frozen=True)
class TimestampIssue:
    index: int
    code: str
    pts: int | None
    source_seconds: float | None


class TimestampNormalizer:
    """Use exact rational comparisons; never synthesize timestamps from frame indices."""

    def __init__(self):
        self.origin: Fraction | None = None
        self.previous: Fraction | None = None

    def accept(self, pts: int | None, time_base: Fraction | None) -> tuple[float, float]:
        if pts is None or time_base is None or time_base <= 0:
            raise VideoError("missing_timestamp", "Frame has no usable presentation timestamp")
        current = pts * time_base
        if self.previous is not None and current <= self.previous:
            raise VideoError("nonmonotonic_timestamp", "Presentation timestamps must increase")
        if self.origin is None:
            self.origin = current
        self.previous = current
        return float(current - self.origin), float(current)


class ReplayClock:
    def __init__(
        self, now: Callable[[], float] = time.monotonic, sleep: Callable[[float], None] = time.sleep
    ):
        self.now, self.sleep = now, sleep
        self.anchor_wall: float | None = None
        self.anchor_video: float | None = None
        self.max_lateness_seconds = 0.0

    def reset(self) -> None:
        self.anchor_wall = self.anchor_video = None
        self.max_lateness_seconds = 0.0

    def wait(self, offset: float) -> None:
        if self.anchor_wall is None:
            self.anchor_wall, self.anchor_video = self.now(), offset
        target = self.anchor_wall + offset - self.anchor_video
        delay = target - self.now()
        # Short sleeps keep cancellation responsive, including long gaps in source time.
        while delay > 0:
            self.sleep(min(delay, 0.1))
            delay = target - self.now()
        self.max_lateness_seconds = max(self.max_lateness_seconds, -delay)


class PyAVVideoReader:
    def __init__(
        self,
        source: SourceConfig,
        options: ReaderOptions | None = None,
        *,
        on_issue: Callable[[TimestampIssue], None] | None = None,
        replay_clock: ReplayClock | None = None,
    ):
        self.source = source
        self.options = options or ReaderOptions()
        self.on_issue = on_issue
        self._clock_factory = replay_clock
        self._container: Any = None
        self._started = False
        self._closed = False
        self._generation = 0
        self.summary: dict = {}
        self.reset()

    def reset(self) -> None:
        self.close()
        self._generation += 1
        self._started, self._closed = False, False
        self.summary = {
            "decoded_frames": 0,
            "yielded_frames": 0,
            "sampling_skipped_frames": 0,
            "out_of_range_frames": 0,
            "invalid_timestamp_frames": 0,
            "timestamp_issues": 0,
            "decode_errors": 0,
            "first_decoded_offset_seconds": None,
            "last_decoded_offset_seconds": None,
            "min_frame_interval_seconds": None,
            "max_frame_interval_seconds": None,
            "scene_changes": 0,
            "first_offset_seconds": None,
            "last_offset_seconds": None,
            "timestamp_origin_seconds": None,
            "termination": "not_started",
            "elapsed_seconds": 0,
            "decoded_fps": None,
            "max_lateness_seconds": 0,
        }

    def close(self) -> None:
        self._closed = True
        if self._container is not None:
            self._container.close()
            self._container = None
        if self.summary.get("termination") == "running":
            self.summary["termination"] = "interrupted"

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()

    def __iter__(self) -> Iterator[VideoFrame]:
        if self._started:
            raise VideoError("reader_consumed", "Call reset() before reading again")
        self._started = True
        return self._iterate(self._generation)

    def _issue(self, index: int, code: str, pts: int | None, source_seconds: float | None) -> None:
        self.summary["timestamp_issues"] += 1
        if self.on_issue:
            self.on_issue(TimestampIssue(index, code, pts, source_seconds))

    def _iterate(self, generation: int) -> Iterator[VideoFrame]:
        try:
            import av
        except ImportError as exc:
            raise VideoError("missing_dependency", "Install the vision extra with uv sync") from exc
        started = time.monotonic()
        self.summary["termination"] = "running"
        options = self.options
        timestamps = TimestampNormalizer()
        clock = self._clock_factory or ReplayClock()
        clock.reset()
        previous_offset = None
        last_scene = None
        pending_gap = False
        next_sample = options.start_seconds
        try:
            path = Path(self.source.path).resolve()
            if not path.is_file():
                raise VideoError("missing_file", "Video file does not exist")
            self._container = av.open(str(path))
            streams = self._container.streams.video
            if options.stream_index >= len(streams):
                raise VideoError("missing_stream", "Selected video stream does not exist")
            stream = streams[options.stream_index]
            self.summary.update(
                stream_index=stream.index,
                declared_frames=stream.frames,
                width=stream.width,
                height=stream.height,
                codec=stream.codec_context.name,
            )
            decoder = iter(self._container.decode(stream))
            while not self._closed and generation == self._generation:
                try:
                    native = next(decoder)
                except StopIteration:
                    self.summary["termination"] = "eof"
                    if self.summary["decoded_frames"] == 0:
                        raise VideoError("no_frames", "No video frames decoded") from None
                    if stream.frames and self.summary["decoded_frames"] < stream.frames:
                        raise VideoError(
                            "incomplete_decode", "Fewer frames decoded than declared"
                        ) from None
                    break
                index = self.summary["decoded_frames"]
                self.summary["decoded_frames"] += 1
                if native.is_corrupt:
                    raise VideoError("corrupt_frame", "Decoder flagged a corrupt frame")
                if native.width != self.summary["width"] or native.height != self.summary["height"]:
                    raise VideoError(
                        "resolution_changed", "Frame dimensions differ from stream configuration"
                    )
                try:
                    offset, original = timestamps.accept(native.pts, native.time_base)
                except VideoError as exc:
                    self.summary["invalid_timestamp_frames"] += 1
                    self._issue(index, exc.code, native.pts, None)
                    if options.timestamp_policy == "error":
                        raise
                    pending_gap = True
                    continue
                self.summary["timestamp_origin_seconds"] = float(timestamps.origin)
                if (
                    previous_offset is not None
                    and offset - previous_offset > options.max_gap_seconds
                ):
                    self._issue(index, "timestamp_gap", native.pts, original)
                    pending_gap = True
                    if options.gap_policy == "error":
                        raise VideoError("timestamp_gap", "Timestamp gap exceeds configured limit")
                if self.summary["first_decoded_offset_seconds"] is None:
                    self.summary["first_decoded_offset_seconds"] = offset
                self.summary["last_decoded_offset_seconds"] = offset
                if previous_offset is not None:
                    delta = offset - previous_offset
                    minimum = self.summary["min_frame_interval_seconds"]
                    maximum = self.summary["max_frame_interval_seconds"]
                    self.summary["min_frame_interval_seconds"] = (
                        min(minimum, delta) if minimum is not None else delta
                    )
                    self.summary["max_frame_interval_seconds"] = (
                        max(maximum, delta) if maximum is not None else delta
                    )
                previous_offset = offset
                if options.end_seconds is not None and offset >= options.end_seconds:
                    self.summary["termination"] = "end_offset"
                    break
                if offset < options.start_seconds:
                    self.summary["out_of_range_frames"] += 1
                    continue
                selected = index % options.every_n == 0
                if options.every_seconds is not None:
                    selected = offset + 1e-9 >= next_sample
                if not selected:
                    self.summary["sampling_skipped_frames"] += 1
                    continue
                if options.every_seconds is not None:
                    # Preserve a grid anchored at start_seconds; no repeated catch-up frames.
                    step = options.every_seconds
                    next_sample = (
                        options.start_seconds
                        + (int((offset - options.start_seconds + 1e-9) / step) + 1) * step
                    )
                scene = bisect.bisect_right(options.scene_boundaries_seconds, offset)
                changed = last_scene is not None and scene != last_scene
                if changed:
                    self.summary["scene_changes"] += 1
                frame = VideoFrame(
                    camera_id=self.source.camera_id,
                    video_id=self.source.video_id,
                    index=index,
                    offset_seconds=offset,
                    width=native.width,
                    height=native.height,
                    image=native.to_ndarray(format="bgr24"),
                    pts=native.pts,
                    time_base=str(native.time_base),
                    source_seconds=original,
                    scene_id=f"scene-{scene:04d}",
                    discontinuity=pending_gap or changed,
                )
                pending_gap = False
                last_scene = scene
                if self.source.mode == "realtime":
                    clock.wait(offset)
                self.summary["yielded_frames"] += 1
                if self.summary["first_offset_seconds"] is None:
                    self.summary["first_offset_seconds"] = offset
                self.summary["last_offset_seconds"] = offset
                yield frame
                if generation != self._generation:
                    return
                if (
                    options.max_frames is not None
                    and self.summary["yielded_frames"] >= options.max_frames
                ):
                    self.summary["termination"] = "frame_limit"
                    break
            if generation == self._generation and self.summary["termination"] == "running":
                self.summary["termination"] = "interrupted"
        except VideoError as exc:
            self.summary.update(termination="error", error_code=exc.code)
            if exc.code in {"corrupt_frame", "incomplete_decode"}:
                self.summary["decode_errors"] += 1
                if options.decode_policy == "stop" and self.summary["yielded_frames"]:
                    self.summary["termination"] = "decode_error"
                else:
                    raise
            else:
                raise
        except (av.error.FFmpegError, ValueError) as exc:
            self.summary["decode_errors"] += 1
            self.summary.update(termination="decode_error", error_code="decode_error")
            if options.decode_policy == "error" or not self.summary["yielded_frames"]:
                raise VideoError("decode_error", "Cannot open or decode video") from exc
        finally:
            if generation == self._generation:
                elapsed = time.monotonic() - started
                self.summary["elapsed_seconds"] = elapsed
                self.summary["decoded_fps"] = (
                    self.summary["decoded_frames"] / elapsed if elapsed else None
                )
                self.summary["max_lateness_seconds"] = clock.max_lateness_seconds
                self.close()
