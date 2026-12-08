import json

import pytest
from pydantic import ValidationError

av = pytest.importorskip("av")
np = pytest.importorskip("numpy")

from traffic_vision.cli import main  # noqa: E402
from traffic_vision.config.models import OutputConfig  # noqa: E402
from traffic_vision.config.video import ReaderOptions, VideoConfig  # noqa: E402
from traffic_vision.video.commands import run_video  # noqa: E402
from traffic_vision.video.errors import VideoError  # noqa: E402
from traffic_vision.video.probe import executable  # noqa: E402
from traffic_vision.video.reader import PyAVVideoReader  # noqa: E402


def test_audio_only_is_not_a_video(tmp_path):
    from traffic_vision.config.models import SourceConfig

    path = tmp_path / "audio.mp4"
    with av.open(str(path), "w") as container:
        stream = container.add_stream("aac", rate=48000)
        frame = av.AudioFrame.from_ndarray(
            np.zeros((2, 1024), dtype=np.float32), format="fltp", layout="stereo"
        )
        frame.sample_rate = 48000
        for packet in stream.encode(frame):
            container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)
    with pytest.raises(VideoError) as error:
        list(PyAVVideoReader(SourceConfig(path=path, camera_id="c", video_id="v")))
    assert error.value.code == "missing_stream"


def test_video_only_config_forbids_detector_and_nonfinite_boundaries():
    with pytest.raises(ValidationError):
        VideoConfig.model_validate(
            {
                "source": {"path": "test.mp4", "camera_id": "c", "video_id": "v"},
                "detector": {"weights": "none.pt"},
            }
        )
    with pytest.raises(ValidationError):
        ReaderOptions(scene_boundaries_seconds=[float("inf")])


@pytest.mark.skipif(executable("ffprobe") is None, reason="ffprobe required")
def test_cli_error_and_diagnostics(tmp_path, capsys):
    assert (
        main(
            [
                "inspect-video",
                "--video",
                str(tmp_path / "missing.mp4"),
                "--output",
                str(tmp_path / "out"),
            ]
        )
        == 2
    )
    assert "missing_file" in capsys.readouterr().out
    assert main(["read-video", "--video", "test.mp4", "--every-n", "0"]) == 2


@pytest.mark.skipif(executable("ffprobe") is None, reason="ffprobe required")
def test_cancellation_keeps_partial_record(tmp_path, monkeypatch):
    from traffic_vision.config.models import SourceConfig
    from traffic_vision.video import commands

    monkeypatch.setattr(
        commands,
        "probe_video",
        lambda *a: {
            "sha256": "0" * 64,
            "validation": "metadata_only",
        },
    )

    def cancelled(self, generation):
        self.summary["termination"] = "running"
        raise KeyboardInterrupt
        yield  # pragma: no cover

    monkeypatch.setattr(PyAVVideoReader, "_iterate", cancelled)
    config = VideoConfig(
        source=SourceConfig(path="test.mp4", camera_id="c", video_id="v"),
        output=OutputConfig(directory=tmp_path / "runs"),
    )
    code, directory = run_video(config, "read-video")
    assert code == 130
    metadata = json.loads((directory / "run.json").read_text())
    assert metadata["status"] == "partial" and metadata["error_code"] == "cancelled"
