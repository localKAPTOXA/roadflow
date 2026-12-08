from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import yaml
from pydantic import ValidationError

from traffic_vision.config.models import SourceConfig
from traffic_vision.config.video import ReaderOptions, VideoConfig, load_video_config

VIDEO_COMMANDS = {"inspect-video", "read-video", "extract-frames"}


def add_video_commands(commands):
    for name in sorted(VIDEO_COMMANDS):
        parser = commands.add_parser(
            name,
            help={
                "inspect-video": "Inspect metadata and decode first frame (or --full)",
                "read-video": "Read selected frames with source timestamps; no detector",
                "extract-frames": "Save PNG frames and source-time manifest",
            }[name],
        )
        inputs = parser.add_mutually_exclusive_group(required=True)
        inputs.add_argument("--video", type=Path)
        inputs.add_argument("--config", type=Path, help="Video-only YAML (source/output/reader)")
        parser.add_argument("--output", type=Path, help="Root for a unique run directory")
        parser.add_argument("--camera-id")
        parser.add_argument("--video-id")
        parser.add_argument("--mode", choices=["batch", "realtime"])
        if name == "inspect-video":
            parser.add_argument(
                "--full", action="store_true", help="Decode the entire selected stream"
            )
        else:
            samples = parser.add_mutually_exclusive_group()
            samples.add_argument("--every-n", type=int)
            samples.add_argument("--every-seconds", type=float)
            parser.add_argument("--start-seconds", type=float)
            parser.add_argument("--end-seconds", type=float)
            parser.add_argument("--max-frames", type=int)
        parser.add_argument("--stream-index", type=int, help="Ordinal among video streams")
        parser.add_argument("--timestamp-policy", choices=["error", "skip"])
        parser.add_argument("--decode-policy", choices=["error", "stop"])
        parser.add_argument("--gap-policy", choices=["error", "mark"])
        parser.add_argument("--max-gap-seconds", type=float)
        parser.add_argument(
            "--scene-boundary",
            type=float,
            action="append",
            help="Known scene boundary in source-offset seconds; repeatable",
        )


def handle_video_command(args: argparse.Namespace) -> int:
    try:
        if args.config:
            config = load_video_config(args.config)
        else:
            config = VideoConfig(
                source=SourceConfig(
                    path=args.video.resolve(),
                    camera_id=args.camera_id or "camera-01",
                    video_id=args.video_id or "video-001",
                )
            )
        source = config.source.model_dump()
        for key in ("camera_id", "video_id", "mode"):
            if getattr(args, key) is not None:
                source[key] = getattr(args, key)
        config.source = SourceConfig.model_validate(source)
        if args.output is not None:
            config.output.directory = args.output.resolve()
        reader = config.reader.model_dump()
        for key in reader:
            value = getattr(args, key, None)
            if value is not None:
                reader[key] = value
        if args.scene_boundary is not None:
            reader["scene_boundaries_seconds"] = args.scene_boundary
        if getattr(args, "every_n", None) is not None:
            reader["every_seconds"] = None
        if getattr(args, "every_seconds", None) is not None:
            reader["every_n"] = 1
        config.reader = ReaderOptions.model_validate(reader)
    except ValidationError as exc:
        for error in exc.errors(include_input=False, include_context=False, include_url=False):
            location = ".".join(str(part) for part in error["loc"]) or "config"
            print(f"Invalid video configuration: {location} [{error['type']}]", file=sys.stderr)
        return 2
    except (OSError, ValueError, yaml.YAMLError):
        print("Cannot read video configuration: check file access and YAML", file=sys.stderr)
        return 2
    from traffic_vision.video.commands import run_video

    try:
        code, directory = run_video(config, args.command, full=getattr(args, "full", False))
    except OSError:
        print("Cannot write video run artifacts", file=sys.stderr)
        return 1
    print(f"Run: {directory}")
    record = json.loads((directory / "run.json").read_text(encoding="utf-8"))
    print(
        f"Status: {record['status']}"
        + (f" ({record['error_code']})" if record.get("error_code") else "")
    )
    return code
