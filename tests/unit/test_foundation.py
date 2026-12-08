import json
import logging
from pathlib import Path

import pytest
import yaml
from pydantic import ValidationError

from traffic_vision.cli import main
from traffic_vision.config import AppConfig, load_config
from traffic_vision.contracts.domain import BoundingBox, FlowMetrics, MotionEstimate
from traffic_vision.runtime import RunRecord


@pytest.fixture
def raw():
    return yaml.safe_load(Path("configs/cameras/example.yaml").read_text())


def test_config_paths_are_relative_to_yaml(tmp_path, raw, monkeypatch):
    path = tmp_path / "конфиг с пробелами.yaml"
    path.write_text(yaml.safe_dump(raw))
    monkeypatch.chdir(tmp_path.parent)
    config = load_config(path)
    assert config.source.path == (tmp_path / raw["source"]["path"]).resolve()
    assert len(config.resource_errors()) == 2


@pytest.mark.parametrize(
    "mutation",
    [
        lambda r: r.update(typo=True),
        lambda r: r["source"].update(mode="fast"),
        lambda r: r["source"].update(started_at="2026-12-08T10:00:00"),
        lambda r: r["regions"].append(r["regions"][0].copy()),
        lambda r: r["regions"][0].update(polygon=[[0, 0], [1, 1], [2, 2]]),
        lambda r: r["detector"].update(confidence=1.1),
        lambda r: r["motion"].update(mode="calibrated"),
        lambda r: r["delivery"].update(url="http://example.org/hook"),
        lambda r: r["delivery"].update(url="https://example.org/hook?token=secret"),
    ],
)
def test_rejects_invalid_configuration(raw, mutation):
    mutation(raw)
    with pytest.raises(ValidationError):
        AppConfig.model_validate(raw)


def test_unknown_speed_is_null_and_units_are_consistent():
    missing = MotionEstimate(
        track_id="1", unit="px/s", mode="relative", valid=False, reason="insufficient_history"
    )
    assert json.loads(missing.model_dump_json())["value"] is None
    for changes in [{"unit": "km/h"}, {"value": 0}, {"reason": None}]:
        with pytest.raises(ValidationError):
            MotionEstimate.model_validate(missing.model_dump() | changes)
    stopped = MotionEstimate(
        track_id="1", unit="km/h", mode="calibrated", valid=True, value=0, interval_seconds=2
    )
    assert stopped.value == 0


def test_empty_flow_does_not_invent_zero_speed():
    data = dict(
        roi_id="r1",
        start_seconds=0,
        end_seconds=10,
        vehicle_count=0,
        valid_speed_count=0,
        speed_unit="px/s",
        quality="insufficient",
    )
    assert FlowMetrics(**data).mean_speed is None
    with pytest.raises(ValidationError):
        FlowMetrics(**data, mean_speed=0)
    with pytest.raises(ValueError):
        BoundingBox(10, 0, 5, 1)


def test_run_lifecycle_unicode_and_no_environment_secret(tmp_path, raw, monkeypatch):
    secret = "private-test-token-123"
    monkeypatch.setenv("ROADFLOW_WEBHOOK_TOKEN", secret)
    config = AppConfig.model_validate(raw)
    config.output.directory = tmp_path / "результаты с пробелами"
    first = RunRecord(config, command="validate-config", repository=tmp_path)
    first.finish("success")
    second = RunRecord(config, command="validate-config", repository=tmp_path)
    second.finish("error", error_code="missing_resources")
    assert first.directory != second.directory
    assert json.loads((second.directory / "run.json").read_text())["status"] == "error"
    for path in config.output.directory.rglob("*"):
        if path.is_file():
            assert secret not in path.read_text()
    assert not logging.getLogger(f"traffic_vision.run.{first.run_id}").handlers
    with pytest.raises(RuntimeError):
        first.finish("success")


def test_cli_validation_and_error_redaction(tmp_path, raw, capsys):
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(raw))
    assert main(["validate-config", "--config", str(path)]) == 0
    assert main(["validate-config", "--config", str(path), "--check-resources"]) == 2
    raw["delivery"]["token"] = "do-not-print-me"
    path.write_text(yaml.safe_dump(raw))
    assert main(["validate-config", "--config", str(path)]) == 2
    assert "do-not-print-me" not in capsys.readouterr().err


def test_cli_records_missing_resources_as_error(tmp_path, raw):
    raw["output"] = {"directory": str(tmp_path / "runs")}
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(raw))
    assert (
        main(["validate-config", "--config", str(path), "--check-resources", "--record-run"]) == 2
    )
    record = next((tmp_path / "runs").glob("*/run.json"))
    assert json.loads(record.read_text())["status"] == "error"
