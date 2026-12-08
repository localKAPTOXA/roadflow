from __future__ import annotations

import json
import logging
import platform
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path
from uuid import uuid4

import yaml

from traffic_vision import __version__
from traffic_vision.config import AppConfig
from traffic_vision.config.video import VideoConfig


def git_metadata(directory: Path) -> dict:
    def git(*args: str) -> str | None:
        try:
            return subprocess.check_output(
                ["git", "-C", str(directory), *args],
                stderr=subprocess.DEVNULL,
                text=True,
                timeout=5,
            ).strip()
        except (OSError, subprocess.SubprocessError):
            return None

    commit = git("rev-parse", "HEAD")
    status = git("status", "--porcelain")
    return {"commit": commit, "dirty": None if status is None else bool(status)}


class RunRecord:
    """Explicit lifecycle for one run; stores only allowlisted metadata."""

    def __init__(self, config: AppConfig | VideoConfig, *, command: str, repository: Path):
        # command is a fixed command label, never raw argv or environment values.
        self.run_id = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ-") + uuid4().hex[:12]
        self.directory = config.output.directory / self.run_id
        self.directory.mkdir(parents=True, exist_ok=False)
        self.metadata = {
            "run_id": self.run_id,
            "command": command,
            "status": "running",
            "started_at": datetime.now(UTC).isoformat(),
            "finished_at": None,
            "version": __version__,
            "python": sys.version.split()[0],
            "platform": platform.platform(),
            "git": git_metadata(repository),
            "camera_id": config.source.camera_id,
            "video_id": config.source.video_id,
        }
        (self.directory / "config.resolved.yaml").write_text(
            yaml.safe_dump(config.model_dump(mode="json"), allow_unicode=True, sort_keys=False),
            encoding="utf-8",
        )
        self.logger = logging.getLogger(f"traffic_vision.run.{self.run_id}")
        self.logger.setLevel(config.output.log_level)
        self.logger.propagate = False
        handler = logging.FileHandler(self.directory / "application.log", encoding="utf-8")
        formatter = logging.Formatter(
            f"%(asctime)sZ %(levelname)s run={self.run_id} "
            f"camera={config.source.camera_id} video={config.source.video_id} %(message)s"
        )
        import time

        formatter.converter = time.gmtime
        handler.setFormatter(formatter)
        self.logger.addHandler(handler)
        self._write()
        self.logger.info("Run started: %s", command)

    def _write(self):
        temporary = self.directory / "run.json.tmp"
        temporary.write_text(json.dumps(self.metadata, indent=2) + "\n", encoding="utf-8")
        temporary.replace(self.directory / "run.json")

    def finish(self, status: str, *, error_code: str | None = None):
        if status not in {"success", "partial", "error"}:
            raise ValueError("unsupported final run status")
        if self.metadata["status"] != "running":
            raise RuntimeError("run has already finished")
        self.metadata.update(
            status=status, finished_at=datetime.now(UTC).isoformat(), error_code=error_code
        )
        self.logger.info("Run finished: %s", status)
        self._write()
        for handler in list(self.logger.handlers):
            handler.close()
            self.logger.removeHandler(handler)
