from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
from pathlib import Path

from traffic_vision.video.errors import VideoError


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def executable(name: str) -> str | None:
    candidate = os.environ.get(f"ROADFLOW_{name.upper()}") or name
    return shutil.which(candidate)


def tool_versions() -> dict:
    versions = {}
    for name in ("ffmpeg", "ffprobe"):
        tool = executable(name)
        if tool is None:
            versions[name] = {"path": None, "version": None}
            continue
        try:
            result = subprocess.run(
                [tool, "-version"], capture_output=True, text=True, timeout=15, check=True
            )
            versions[name] = {"path": tool, "version": result.stdout.splitlines()[0]}
        except (OSError, subprocess.SubprocessError, IndexError):
            versions[name] = {"path": tool, "version": None}
    return versions


def probe_video(path: Path, stream_index: int = 0) -> dict:
    path = path.resolve()
    if not path.is_file():
        raise VideoError("missing_file", "Video file does not exist")
    tool = executable("ffprobe")
    if tool is None:
        raise VideoError("missing_ffprobe", "Install ffprobe or set ROADFLOW_FFPROBE")
    try:
        result = subprocess.run(
            [tool, "-v", "error", "-show_format", "-show_streams", "-of", "json", str(path)],
            check=True,
            capture_output=True,
            text=True,
            timeout=30,
        )
        raw = json.loads(result.stdout)
    except (OSError, subprocess.SubprocessError, ValueError) as exc:
        raise VideoError("probe_error", "ffprobe could not inspect video") from exc
    streams = [s for s in raw.get("streams", []) if s.get("codec_type") == "video"]
    if stream_index >= len(streams):
        raise VideoError("missing_stream", "Selected video stream does not exist")
    allowed = (
        "index",
        "codec_name",
        "codec_long_name",
        "profile",
        "width",
        "height",
        "pix_fmt",
        "r_frame_rate",
        "avg_frame_rate",
        "time_base",
        "start_time",
        "duration",
        "nb_frames",
        "sample_aspect_ratio",
        "display_aspect_ratio",
    )
    video = streams[stream_index]
    fmt = raw.get("format", {})
    return {
        "sha256": sha256_file(path),
        "size_bytes": path.stat().st_size,
        "format": {
            key: fmt.get(key) for key in ("format_name", "duration", "start_time", "bit_rate")
        },
        "video_stream_count": len(streams),
        "selected_video_ordinal": stream_index,
        "stream": {key: video.get(key) for key in allowed},
        "rotation_metadata_present": bool(
            video.get("tags", {}).get("rotate")
            or any("rotation" in side for side in video.get("side_data_list", []))
        ),
        "tools": tool_versions(),
        "validation": "metadata_only",
    }
