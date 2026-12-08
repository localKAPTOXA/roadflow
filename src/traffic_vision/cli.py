from __future__ import annotations

import argparse
import importlib.metadata
import importlib.util
import json
import platform
import shutil
import subprocess
import sys
from pathlib import Path

import yaml
from pydantic import ValidationError

from traffic_vision import __version__
from traffic_vision.config import load_config
from traffic_vision.runtime import RunRecord
from traffic_vision.video.cli import VIDEO_COMMANDS, add_video_commands, handle_video_command


def doctor(*, check_ml: bool = False, check_video: bool = False) -> dict:
    packages = {}
    for package in [
        "pydantic",
        "PyYAML",
        "numpy",
        "av",
        "opencv-python",
        "torch",
        "ultralytics",
        "httpx",
        "fastapi",
    ]:
        try:
            packages[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            packages[package] = None
    executables = {name: shutil.which(name) for name in ("ffmpeg", "ffprobe")}
    report = {
        "roadflow": __version__,
        "python": platform.python_version(),
        "platform": platform.platform(),
        "machine": platform.machine(),
        "packages": packages,
        "executables": executables,
        "devices": {"cpu": True, "cuda": None, "mps": None},
        "ml_check": "not requested; use --check-ml",
        "ml_imports": {},
        "foundation_ok": sys.version_info[:2] == (3, 11),
    }
    if check_ml:
        for module in ("numpy", "av", "cv2", "ultralytics"):
            try:
                subprocess.run(
                    [sys.executable, "-c", f"import {module}"],
                    check=True,
                    capture_output=True,
                    timeout=60,
                )
                report["ml_imports"][module] = "ok"
            except (OSError, subprocess.SubprocessError):
                report["ml_imports"][module] = "missing or import failed"
        if importlib.util.find_spec("torch") is None:
            report["ml_check"] = "torch not installed"
        else:
            try:
                result = subprocess.run(
                    [
                        sys.executable,
                        "-c",
                        "import json,torch; print(json.dumps({'cpu': True, "
                        "'cuda': torch.cuda.is_available(), "
                        "'mps': hasattr(torch.backends,'mps') and "
                        "torch.backends.mps.is_available()}))",
                    ],
                    check=True,
                    capture_output=True,
                    text=True,
                    timeout=60,
                )
                report["devices"] = json.loads(result.stdout)
                report["ml_check"] = "ok"
            except (OSError, subprocess.SubprocessError, ValueError):
                report["ml_check"] = "torch import failed"
    if check_video:
        from traffic_vision.video.doctor import video_diagnostics

        report["video"] = video_diagnostics()
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Roadflow recorded traffic analytics")
    parser.add_argument("--version", action="version", version=__version__)
    commands = parser.add_subparsers(dest="command", required=True)
    diagnostics = commands.add_parser("doctor", help="Report environment without model downloads")
    diagnostics.add_argument(
        "--check-ml", action="store_true", help="Also import optional ML stack"
    )
    validate = commands.add_parser("validate-config", help="Validate YAML; no video analysis")
    validate.add_argument("--config", required=True, type=Path)
    validate.add_argument("--check-resources", action="store_true")
    validate.add_argument("--record-run", action="store_true", help="Save validation run artifacts")
    diagnostics.add_argument(
        "--check-video", action="store_true", help="Check video tools and H.264"
    )
    add_video_commands(commands)
    args = parser.parse_args(argv)
    if args.command in VIDEO_COMMANDS:
        return handle_video_command(args)
    if args.command == "doctor":
        report = doctor(check_ml=args.check_ml, check_video=args.check_video)
        print(json.dumps(report, indent=2, ensure_ascii=False))
        if args.check_video and not report["video"]["ready"]:
            return 1
        if not report["foundation_ok"]:
            return 1
        if args.check_ml and (
            report["ml_check"] != "ok" or any(v != "ok" for v in report["ml_imports"].values())
        ):
            return 1
        return 0
    try:
        config = load_config(args.config)
    except ValidationError as exc:
        # Never echo rejected input values: a mistaken token field may contain a secret.
        for error in exc.errors(include_input=False, include_context=False, include_url=False):
            location = ".".join(str(part) for part in error["loc"]) or "config"
            print(f"Invalid configuration: {location} [{error['type']}]", file=sys.stderr)
        return 2
    except (OSError, ValueError, yaml.YAMLError):
        print("Cannot read configuration: check file access and YAML syntax", file=sys.stderr)
        return 2
    run = None
    try:
        if args.record_run:
            run = RunRecord(
                config, command="validate-config", repository=Path(__file__).resolve().parents[2]
            )
        errors = config.resource_errors() if args.check_resources else []
        if errors:
            for error in errors:
                print(error, file=sys.stderr)
            if run:
                run.finish("error", error_code="missing_resources")
            return 2
        if run:
            run.finish("success")
            print(f"Run: {run.directory}")
        print(
            "Configuration valid"
            + ("; resources exist" if args.check_resources else " (structure only)")
        )
        return 0
    except OSError:
        if run and run.metadata["status"] == "running":
            try:
                run.finish("error", error_code="artifact_io")
            except OSError:
                pass
        print("Cannot write run artifacts: check output path and permissions", file=sys.stderr)
        return 1
