import csv
import json
from fractions import Fraction

import pytest

av = pytest.importorskip("av")
np = pytest.importorskip("numpy")

from traffic_vision.config.models import OutputConfig, SourceConfig  # noqa: E402
from traffic_vision.config.video import ReaderOptions, VideoConfig  # noqa: E402
from traffic_vision.video.commands import run_video  # noqa: E402
from traffic_vision.video.errors import VideoError  # noqa: E402
from traffic_vision.video.probe import executable, probe_video  # noqa: E402
from traffic_vision.video.reader import (  # noqa: E402
    PyAVVideoReader,
    ReplayClock,
    TimestampNormalizer,
)


def make_video(path, pts, *, origin=0):
    with av.open(str(path), "w") as container:
        stream = container.add_stream("libx264", rate=25)
        stream.width, stream.height = 64, 48
        stream.pix_fmt = "yuv420p"
        stream.time_base = stream.codec_context.time_base = Fraction(1, 1000)
        stream.options = {"preset": "ultrafast", "crf": "18", "bf": "2"}
        for i, stamp in enumerate(pts):
            image = np.full((48, 64, 3), (i * 37) % 255, dtype=np.uint8)
            frame = av.VideoFrame.from_ndarray(image, format="bgr24")
            frame.pts, frame.time_base = stamp + origin, Fraction(1, 1000)
            for packet in stream.encode(frame):
                container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)
    return path


@pytest.fixture
def clip(tmp_path):
    return make_video(tmp_path / "дорога с пробелами.mp4", [0, 40, 120, 160, 280, 400])


def source(path, **kwargs):
    return SourceConfig(path=path, camera_id="camera-01", video_id="video-001", **kwargs)


def test_vfr_b_frames_and_pixel_format(clip):
    reader = PyAVVideoReader(source(clip))
    frames = list(reader)
    assert [f.offset_seconds for f in frames] == pytest.approx([0, 0.04, 0.12, 0.16, 0.28, 0.4])
    assert [f.index for f in frames] == list(range(6))
    assert all(f.image.shape == (48, 64, 3) and f.image.dtype == np.uint8 for f in frames)
    assert all(f.pts is not None and f.time_base and f.timestamp_valid for f in frames)
    assert reader.summary["termination"] == "eof"
    assert reader._container is None


def test_nonzero_origin_keeps_raw_pts(tmp_path):
    path = make_video(tmp_path / "nonzero.mp4", [0, 80, 200], origin=5000)
    reader = PyAVVideoReader(source(path))
    frames = list(reader)
    assert [f.offset_seconds for f in frames] == pytest.approx([0, 0.08, 0.2])
    assert frames[0].source_seconds == pytest.approx(5)
    assert reader.summary["timestamp_origin_seconds"] == pytest.approx(5)


def test_sampling_retains_source_time_and_scene_boundary(clip):
    reader = PyAVVideoReader(source(clip), ReaderOptions(every_n=2, scene_boundaries_seconds=[0.1]))
    frames = list(reader)
    assert [f.index for f in frames] == [0, 2, 4]
    assert [f.offset_seconds for f in frames] == pytest.approx([0, 0.12, 0.28])
    assert frames[1].scene_id == "scene-0001" and frames[1].discontinuity
    assert reader.summary["sampling_skipped_frames"] == 3


def test_time_grid_sampling_and_range(clip):
    frames = list(PyAVVideoReader(source(clip), ReaderOptions(every_seconds=0.1)))
    assert [f.offset_seconds for f in frames] == pytest.approx([0, 0.12, 0.28, 0.4])
    reader = PyAVVideoReader(source(clip), ReaderOptions(start_seconds=0.1, end_seconds=0.3))
    assert [f.offset_seconds for f in reader] == pytest.approx([0.12, 0.16, 0.28])
    assert reader.summary["termination"] == "end_offset"


@pytest.mark.parametrize(
    "pts,base,code",
    [
        (None, Fraction(1, 25), "missing_timestamp"),
        (1, None, "missing_timestamp"),
        (1, Fraction(0), "missing_timestamp"),
        (0, Fraction(1, 25), "nonmonotonic_timestamp"),
        (-1, Fraction(1, 25), "nonmonotonic_timestamp"),
    ],
)
def test_bad_timestamps_are_never_invented(pts, base, code):
    normalizer = TimestampNormalizer()
    normalizer.accept(0, Fraction(1, 25))
    with pytest.raises(VideoError) as error:
        normalizer.accept(pts, base)
    assert error.value.code == code


def test_timestamp_skip_and_strict_policies(clip, monkeypatch):
    original = TimestampNormalizer.accept
    calls = 0

    def broken(self, pts, base):
        nonlocal calls
        calls += 1
        if calls == 2:
            raise VideoError("missing_timestamp", "test missing PTS")
        return original(self, pts, base)

    monkeypatch.setattr(TimestampNormalizer, "accept", broken)
    issues = []
    reader = PyAVVideoReader(
        source(clip), ReaderOptions(timestamp_policy="skip"), on_issue=issues.append
    )
    frames = list(reader)
    assert [f.index for f in frames] == [0, 2, 3, 4, 5]
    assert len(issues) == reader.summary["invalid_timestamp_frames"] == 1
    calls = 0
    with pytest.raises(VideoError, match="test missing"):
        list(PyAVVideoReader(source(clip)))


def test_gap_marking_survives_sampling(clip):
    reader = PyAVVideoReader(source(clip), ReaderOptions(every_n=2, max_gap_seconds=0.05))
    frames = list(reader)
    assert frames[1].discontinuity and frames[2].discontinuity
    assert reader.summary["timestamp_issues"] > 0
    with pytest.raises(VideoError) as error:
        list(PyAVVideoReader(source(clip), ReaderOptions(max_gap_seconds=0.05, gap_policy="error")))
    assert error.value.code == "timestamp_gap"


def test_monotonic_replay_without_real_sleep(clip):
    wall = [100.0]
    sleeps = []

    def sleep(delay):
        sleeps.append(delay)
        wall[0] += delay

    clock = ReplayClock(now=lambda: wall[0], sleep=sleep)
    frames = list(PyAVVideoReader(source(clip, mode="realtime"), replay_clock=clock))
    assert wall[0] == pytest.approx(100.4)
    assert sum(sleeps) == pytest.approx(0.4)
    assert frames[-1].offset_seconds == pytest.approx(0.4)
    wall[0] += 1
    clock.wait(0.5)
    assert clock.max_lateness_seconds == pytest.approx(0.9)


def test_close_reset_and_frame_limit(clip):
    reader = PyAVVideoReader(source(clip), ReaderOptions(max_frames=2))
    assert len(list(reader)) == 2
    assert reader.summary["termination"] == "frame_limit"
    with pytest.raises(VideoError):
        iter(reader)
    reader.reset()
    iterator = iter(reader)
    next(iterator)
    reader.close()
    reader.close()
    assert list(iterator) == []
    assert reader.summary["termination"] == "interrupted"


def test_missing_corrupt_and_wrong_stream(clip, tmp_path):
    bad = tmp_path / "bad.mp4"
    bad.write_bytes(b"not a movie")
    for path, code in [(tmp_path / "missing.mp4", "missing_file"), (bad, "decode_error")]:
        reader = PyAVVideoReader(source(path))
        with pytest.raises(VideoError) as error:
            list(reader)
        assert error.value.code == code
        assert reader._container is None
    with pytest.raises(VideoError) as error:
        list(PyAVVideoReader(source(clip), ReaderOptions(stream_index=1)))
    assert error.value.code == "missing_stream"


@pytest.mark.parametrize(
    "values",
    [
        {"every_n": 0},
        {"every_n": 2, "every_seconds": 1},
        {"start_seconds": 2, "end_seconds": 1},
        {"scene_boundaries_seconds": [1, 1]},
        {"scene_boundaries_seconds": [2, 1]},
        {"scene_boundaries_seconds": [-1]},
    ],
)
def test_invalid_reader_configuration(values):
    with pytest.raises(ValueError):
        ReaderOptions(**values)


@pytest.mark.skipif(executable("ffprobe") is None, reason="ffprobe required for CLI integration")
def test_inspection_scope_and_frame_manifest(clip, tmp_path):
    config = VideoConfig(source=source(clip), output=OutputConfig(directory=tmp_path / "outputs"))
    assert probe_video(clip)["stream"]["codec_name"] == "h264"
    code, directory = run_video(config, "inspect-video")
    assert code == 0
    assert json.loads((directory / "video_info.json").read_text())["validation"] == "first_frame"
    code, directory = run_video(config, "inspect-video", full=True)
    assert code == 0
    assert json.loads((directory / "video_info.json").read_text())["validation"] == "full_pass"
    config.reader = ReaderOptions(every_n=2)
    code, directory = run_video(config, "extract-frames")
    assert code == 0
    rows = list(csv.DictReader((directory / "frame_manifest.csv").open()))
    assert [float(row["offset_seconds"]) for row in rows] == pytest.approx([0, 0.12, 0.28])
    import cv2

    originals = list(PyAVVideoReader(source(clip), config.reader))
    for row, frame in zip(rows, originals, strict=True):
        assert row["video_sha256"] == probe_video(clip)["sha256"]
        assert np.array_equal(cv2.imread(str(directory / row["image_path"])), frame.image)
    config.reader = ReaderOptions(start_seconds=10)
    code, directory = run_video(config, "read-video")
    assert code == 2
    assert json.loads((directory / "run.json").read_text())["error_code"] == "no_selected_frames"


@pytest.mark.skipif(executable("ffprobe") is None, reason="ffprobe required for CLI integration")
def test_partial_is_not_success(clip, tmp_path):
    config = VideoConfig(
        source=source(clip),
        output=OutputConfig(directory=tmp_path / "runs"),
        reader=ReaderOptions(max_gap_seconds=0.05),
    )
    code, directory = run_video(config, "read-video")
    assert code == 3
    assert json.loads((directory / "run.json").read_text())["status"] == "partial"


def test_multiple_video_streams(tmp_path):
    path = tmp_path / "two-streams.mp4"
    with av.open(str(path), "w") as container:
        streams = [container.add_stream("libx264", rate=25) for _ in range(2)]
        for stream, width in zip(streams, [64, 32], strict=True):
            stream.width, stream.height, stream.pix_fmt = width, 48, "yuv420p"
            frame = av.VideoFrame.from_ndarray(
                np.zeros((48, width, 3), dtype=np.uint8), format="bgr24"
            )
            for packet in stream.encode(frame):
                container.mux(packet)
        for stream in streams:
            for packet in stream.encode():
                container.mux(packet)
    frames = list(PyAVVideoReader(source(path), ReaderOptions(stream_index=1)))
    assert len(frames) == 1 and frames[0].width == 32


def test_truncated_video_strict_and_partial(tmp_path):
    path = tmp_path / "faststart.mp4"
    with av.open(str(path), "w", options={"movflags": "+faststart"}) as container:
        stream = container.add_stream("libx264", rate=25)
        stream.width, stream.height, stream.pix_fmt = 64, 48, "yuv420p"
        stream.options = {"preset": "ultrafast"}
        for i in range(80):
            frame = av.VideoFrame.from_ndarray(
                np.full((48, 64, 3), i * 3, dtype=np.uint8), format="bgr24"
            )
            for packet in stream.encode(frame):
                container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)
    contents = path.read_bytes()
    path.write_bytes(contents[:-200])
    strict = PyAVVideoReader(source(path))
    with pytest.raises(VideoError):
        list(strict)
    assert strict.summary["yielded_frames"] > 0
    partial = PyAVVideoReader(source(path), ReaderOptions(decode_policy="stop"))
    frames = list(partial)
    assert 0 < len(frames) < 80
    assert partial.summary["termination"] == "decode_error"
    assert partial.summary["decode_errors"] > 0
