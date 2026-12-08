from __future__ import annotations

import csv
import json
from dataclasses import asdict
from pathlib import Path

from traffic_vision.config.video import VideoConfig
from traffic_vision.runtime import RunRecord
from traffic_vision.video.errors import VideoError
from traffic_vision.video.probe import probe_video
from traffic_vision.video.reader import PyAVVideoReader, TimestampIssue

MANIFEST_FIELDS = [
    "video_id",
    "camera_id",
    "scene_id",
    "video_sha256",
    "frame_index",
    "pts",
    "time_base",
    "source_seconds",
    "offset_seconds",
    "width",
    "height",
    "timestamp_valid",
    "timestamp_source",
    "discontinuity",
    "image_path",
]


def write_json(path: Path, data: dict) -> None:
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def run_video(config: VideoConfig, command: str, *, full: bool = False) -> tuple[int, Path]:
    """Every operation has explicit scope; full inspection overrides sampling and limits."""
    run = RunRecord(config, command=command, repository=Path(__file__).resolve().parents[2])
    reader = None
    error_code = None
    status = "error"
    exit_code = 1
    info = None
    try:
        info = probe_video(config.source.path, config.reader.stream_index)
        write_json(run.directory / "video_info.json", info)
        options = config.reader
        if command == "inspect-video":
            if full:
                options = options.model_copy(
                    update={
                        "start_seconds": 0,
                        "end_seconds": None,
                        "every_n": 1,
                        "every_seconds": None,
                        "max_frames": None,
                    }
                )
            else:
                options = options.model_copy(
                    update={
                        "start_seconds": 0,
                        "end_seconds": None,
                        "every_n": 1,
                        "every_seconds": None,
                        "max_frames": 1,
                    }
                )
        run.metadata["scope"] = (
            "first_frame"
            if command == "inspect-video" and not full
            else "full_video"
            if command == "inspect-video" and full
            else "configured_range"
        )
        run.metadata["effective_reader"] = options.model_dump(mode="json")
        with (run.directory / "timestamp_issues.csv").open(
            "w", encoding="utf-8", newline=""
        ) as issues:
            issue_writer = csv.DictWriter(
                issues, fieldnames=["index", "code", "pts", "source_seconds"]
            )
            issue_writer.writeheader()

            def on_issue(issue: TimestampIssue):
                issue_writer.writerow(asdict(issue))
                run.logger.warning("Timestamp issue: frame=%s code=%s", issue.index, issue.code)

            reader = PyAVVideoReader(config.source, options, on_issue=on_issue)
            with (run.directory / "frame_manifest.csv").open(
                "w", encoding="utf-8", newline=""
            ) as manifest:
                writer = csv.DictWriter(manifest, fieldnames=MANIFEST_FIELDS)
                writer.writeheader()
                if command == "extract-frames":
                    (run.directory / "frames").mkdir()
                with reader:
                    for frame in reader:
                        image_path = ""
                        if command == "extract-frames":
                            import cv2

                            image_path = f"frames/{frame.video_id}_frame-{frame.index:010d}.png"
                            if not cv2.imwrite(str(run.directory / image_path), frame.image):
                                raise VideoError("image_write_error", "Cannot save extracted image")
                        writer.writerow(
                            {
                                "video_id": frame.video_id,
                                "camera_id": frame.camera_id,
                                "scene_id": frame.scene_id,
                                "video_sha256": info["sha256"],
                                "frame_index": frame.index,
                                "pts": frame.pts,
                                "time_base": frame.time_base,
                                "source_seconds": frame.source_seconds,
                                "offset_seconds": frame.offset_seconds,
                                "width": frame.width,
                                "height": frame.height,
                                "timestamp_valid": frame.timestamp_valid,
                                "timestamp_source": "pts",
                                "discontinuity": frame.discontinuity,
                                "image_path": image_path,
                            }
                        )
        if not reader.summary["yielded_frames"]:
            raise VideoError("no_selected_frames", "No frames matched the requested range")
        partial = (
            reader.summary["timestamp_issues"] > 0
            or reader.summary["decode_errors"] > 0
            or reader.summary["termination"] == "interrupted"
        )
        status, exit_code = ("partial", 3) if partial else ("success", 0)
        if info is not None:
            info["validation"] = (
                "full_pass"
                if reader.summary["termination"] == "eof" and not partial
                else "first_frame"
                if command == "inspect-video" and not full and not partial
                else "partial_pass"
                if partial
                else "configured_range"
            )
    except KeyboardInterrupt:
        status, exit_code, error_code = "partial", 130, "cancelled"
    except VideoError as exc:
        error_code, exit_code = exc.code, 2
        run.logger.error("Video operation failed: %s", error_code)
    except ImportError:
        error_code, exit_code = "missing_dependency", 2
        run.logger.error("Install the vision extra")
    except OSError:
        error_code, exit_code = "artifact_io", 1
        run.logger.error("Cannot read/write operation artifacts")
    finally:
        if reader:
            reader.close()
            write_json(run.directory / "reader_summary.json", reader.summary)
        if info is not None:
            if status != "success" and info["validation"] == "metadata_only":
                info["validation"] = "failed_or_partial"
            write_json(run.directory / "video_info.json", info)
        run.finish(status, error_code=error_code)
    return exit_code, run.directory
