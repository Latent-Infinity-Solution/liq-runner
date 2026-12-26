import json
from pathlib import Path
from types import SimpleNamespace

import pytest

import liq.runner.cli as cli
from liq.runner.cli import main


def _write_spec(tmp_path: Path, payload: dict) -> Path:
    path = tmp_path / "spec.json"
    path.write_text(json.dumps(payload))
    return path


def test_cli_dry_run_and_hash(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    payload = {
        "name": "test",
        "artifact_root": "artifacts",
        "stages": [
            {"name": "ingest", "outputs": ["raw"], "enabled": True},
            {"name": "disabled", "enabled": False},
        ],
    }
    spec_path = _write_spec(tmp_path, payload)

    code = main(["--spec", str(spec_path), "--dry-run", "--print-hash"])
    assert code == 0

    output = json.loads(capsys.readouterr().out)
    assert output["name"] == "test"
    assert "config_hash" in output
    assert output["dry_run"] == [{"name": "ingest", "inputs": [], "outputs": ["raw"]}]


def test_cli_missing_spec(tmp_path: Path) -> None:
    missing = tmp_path / "missing.json"
    with pytest.raises(FileNotFoundError):
        main(["--spec", str(missing)])


def test_cli_invalid_spec(tmp_path: Path) -> None:
    payload = {"name": "", "stages": []}
    spec_path = _write_spec(tmp_path, payload)
    with pytest.raises(ValueError):
        main(["--spec", str(spec_path), "--dry-run"])


@pytest.mark.parametrize(
    ("process_state", "checks_outcome", "publication_state", "expected_exit"),
    [
        ("completed", "passed", "complete", 0),
        ("completed", "failed", "complete", 1),
        ("interrupted", "not_completed", "incomplete", 2),
    ],
)
def test_cli_fixed_check_dispatches_and_maps_result(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    process_state: str,
    checks_outcome: str,
    publication_state: str,
    expected_exit: int,
) -> None:
    runtime_root = tmp_path / "owned-runtime"
    result = SimpleNamespace(
        attempt_id="attempt-1",
        receipt_path=runtime_root / "receipt.json",
        receipt_sha256="a" * 64,
        manifest_sha256="b" * 64,
        process_state=process_state,
        checks_outcome=checks_outcome,
        publication_state=publication_state,
    )
    calls: list[Path] = []

    def run_check(root: Path) -> SimpleNamespace:
        calls.append(root)
        return result

    monkeypatch.setattr(cli, "run_fx_fix_liq_data_fixed_checks", run_check, raising=False)

    exit_code = main(["--fx-fix-liq-data-fixed-checks", "--runtime-root", str(runtime_root)])

    assert exit_code == expected_exit
    assert calls == [runtime_root]
    output = json.loads(capsys.readouterr().out)
    assert output == {
        "attempt_id": "attempt-1",
        "checks_outcome": checks_outcome,
        "manifest_sha256": "b" * 64,
        "process_state": process_state,
        "publication_state": publication_state,
        "receipt_path": str(runtime_root / "receipt.json"),
        "receipt_sha256": "a" * 64,
    }


def test_cli_fixed_check_reports_helper_error(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    def unavailable(_: Path) -> None:
        raise cli.EngineeringCheckError("owned runtime unavailable")

    monkeypatch.setattr(cli, "run_fx_fix_liq_data_fixed_checks", unavailable, raising=False)

    exit_code = main(["--fx-fix-liq-data-fixed-checks", "--runtime-root", str(tmp_path)])

    assert exit_code == 2
    assert "owned runtime unavailable" in capsys.readouterr().err


@pytest.mark.parametrize(
    "arguments",
    [
        ["--fx-fix-liq-data-fixed-checks"],
        ["--fx-fix-liq-data-fixed-checks", "--runtime-root", "/tmp/runtime", "--dry-run"],
        ["--fx-fix-liq-data-fixed-checks", "--runtime-root", "/tmp/runtime", "--spec", "spec.json"],
        ["--runtime-root", "/tmp/runtime"],
    ],
)
def test_cli_fixed_check_rejects_invalid_mode_combinations(arguments: list[str]) -> None:
    with pytest.raises(SystemExit) as error:
        main(arguments)

    assert error.value.code == 2
