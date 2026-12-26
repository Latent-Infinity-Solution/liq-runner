from __future__ import annotations

import hashlib
import json
import os
import signal
import subprocess
from pathlib import Path
from typing import TypeAlias

import pytest

from liq.runner.engineering_checks import (
    EngineeringCheckError,
    run_fx_fix_liq_data_fixed_checks,
)

RunKwarg: TypeAlias = str | Path | bool | dict[str, str]


class _ChildProcess:
    def __init__(
        self,
        args: list[str],
        returncode: int,
        *,
        stdout: str,
        stderr: str,
        timeouts_before_exit: int = 0,
        always_timeout: bool = False,
    ) -> None:
        self.args = args
        self.pid = 1234
        self.returncode = returncode
        self.stdout = stdout
        self.stderr = stderr
        self.timeouts_before_exit = timeouts_before_exit
        self.always_timeout = always_timeout
        self.communicate_timeouts: list[float | None] = []

    def communicate(self, timeout: float | None = None) -> tuple[str, str]:
        self.communicate_timeouts.append(timeout)
        if self.always_timeout or self.timeouts_before_exit:
            self.timeouts_before_exit -= 1
            raise subprocess.TimeoutExpired(self.args, timeout if timeout is not None else 0.0)
        return self.stdout, self.stderr


def _write_attempt(
    runtime_root: Path,
    *,
    attempt_id: str = "attempt-1",
    process_state: str = "completed",
    checks_outcome: str = "passed",
    publication_state: str = "complete",
) -> tuple[str, str, Path]:
    experiments_root = runtime_root / "workspace" / "source" / "liq-experiments"
    attempt_root = (
        experiments_root / "artifacts" / "fx_fix_engineering" / "diagnostic-runs" / attempt_id
    )
    attempt_root.mkdir(parents=True)
    receipt = {
        "attempt_id": attempt_id,
        "process_state": process_state,
        "checks_outcome": checks_outcome,
        "publication_state": publication_state,
    }
    receipt_bytes = json.dumps(receipt, sort_keys=True).encode()
    receipt_hash = hashlib.sha256(receipt_bytes).hexdigest()
    (attempt_root / "receipt.json").write_bytes(receipt_bytes)
    manifest_bytes = json.dumps(
        {"artifacts": {"receipt.json": receipt_hash}}, sort_keys=True
    ).encode()
    manifest_hash = hashlib.sha256(manifest_bytes).hexdigest()
    (attempt_root / "artifact-manifest.json").write_bytes(manifest_bytes)
    receipt_path = f"diagnostic-runs/{attempt_id}/receipt.json"
    handoff = {
        "attempt_id": attempt_id,
        "receipt_path": receipt_path,
        "receipt_sha256": receipt_hash,
        "manifest_sha256": manifest_hash,
        "process_state": process_state,
        "checks_outcome": checks_outcome,
        "publication_state": publication_state,
    }
    return "LIQ_FX_FIX_HANDOFF=" + json.dumps(handoff), manifest_hash, attempt_root


def _runtime_root(tmp_path: Path) -> Path:
    runtime_root = tmp_path / "owned-runtime"
    executable = runtime_root / "cpython" / "bin" / "python3.12"
    executable.parent.mkdir(parents=True)
    executable.write_bytes(b"mock-owned-python")
    executable.chmod(0o755)
    (runtime_root / "workspace" / "source" / "liq-experiments").mkdir(parents=True)
    (runtime_root / "workspace" / "source" / "liq-data").mkdir(parents=True)
    (runtime_root / "temp").mkdir()
    return runtime_root


def test_fixed_operation_returns_verified_completed_check_failure(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    runtime_root = _runtime_root(tmp_path)
    handoff_line, _manifest_hash, attempt_root = _write_attempt(
        runtime_root, checks_outcome="failed"
    )
    commands: list[list[str]] = []
    child = _ChildProcess([], 1, stdout=handoff_line, stderr="")

    def run(command: list[str], **kwargs: RunKwarg) -> _ChildProcess:
        commands.append(command)
        assert kwargs["cwd"] == runtime_root / "workspace" / "source" / "liq-experiments"
        assert kwargs["start_new_session"] is True
        child.args = command
        return child

    monkeypatch.setattr("liq.runner.engineering_checks.subprocess.Popen", run)

    result = run_fx_fix_liq_data_fixed_checks(runtime_root)

    assert result.attempt_id == "attempt-1"
    assert result.checks_outcome == "failed"
    assert result.process_state == "completed"
    assert result.publication_state == "complete"
    assert result.receipt_path == attempt_root / "receipt.json"
    assert commands[0][-3:] == ["-m", "liq.experiments.fx_fix", "--fixed-liq-data-checks"]
    first_timeout = child.communicate_timeouts[0]
    assert first_timeout is not None
    assert 0 < first_timeout <= 600


@pytest.mark.parametrize(
    "receipt_path",
    ["../outside/receipt.json", "/tmp/receipt.json", "diagnostic-runs/attempt-1/../receipt.json"],
)
def test_rejects_receipt_paths_outside_exact_attempt_layout(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    receipt_path: str,
) -> None:
    runtime_root = _runtime_root(tmp_path)
    handoff_line, _manifest_hash, _attempt_root = _write_attempt(runtime_root)
    payload = json.loads(handoff_line.removeprefix("LIQ_FX_FIX_HANDOFF="))
    payload["receipt_path"] = receipt_path
    output = "LIQ_FX_FIX_HANDOFF=" + json.dumps(payload)
    monkeypatch.setattr(
        "liq.runner.engineering_checks.subprocess.Popen",
        lambda command, **_kwargs: _ChildProcess(command, 0, stdout=output, stderr=""),
    )

    with pytest.raises(EngineeringCheckError):
        run_fx_fix_liq_data_fixed_checks(runtime_root)


def test_rejects_symlinked_attempt_directory(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    runtime_root = _runtime_root(tmp_path)
    handoff_line, _manifest_hash, attempt_root = _write_attempt(runtime_root)
    outside = tmp_path / "outside"
    outside.mkdir()
    attempt_root.rename(outside / "attempt-1")
    attempt_path = (
        runtime_root
        / "workspace/source/liq-experiments/artifacts/fx_fix_engineering/diagnostic-runs/attempt-1"
    )
    attempt_path.symlink_to(outside / "attempt-1", target_is_directory=True)
    monkeypatch.setattr(
        "liq.runner.engineering_checks.subprocess.Popen",
        lambda command, **_kwargs: _ChildProcess(command, 0, stdout=handoff_line, stderr=""),
    )

    with pytest.raises(EngineeringCheckError):
        run_fx_fix_liq_data_fixed_checks(runtime_root)


@pytest.mark.parametrize("artifact", ["receipt.json", "artifact-manifest.json"])
def test_rejects_changed_published_artifacts(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    artifact: str,
) -> None:
    runtime_root = _runtime_root(tmp_path)
    handoff_line, _manifest_hash, attempt_root = _write_attempt(runtime_root)
    (attempt_root / artifact).write_text("{}", encoding="utf-8")
    monkeypatch.setattr(
        "liq.runner.engineering_checks.subprocess.Popen",
        lambda command, **_kwargs: _ChildProcess(command, 0, stdout=handoff_line, stderr=""),
    )

    with pytest.raises(EngineeringCheckError):
        run_fx_fix_liq_data_fixed_checks(runtime_root)


def test_rejects_child_without_machine_readable_handoff(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    runtime_root = _runtime_root(tmp_path)
    monkeypatch.setattr(
        "liq.runner.engineering_checks.subprocess.Popen",
        lambda command, **_kwargs: _ChildProcess(command, 2, stdout="", stderr="refused"),
    )

    with pytest.raises(EngineeringCheckError):
        run_fx_fix_liq_data_fixed_checks(runtime_root)


def test_restricts_child_environment_and_uses_only_fixed_operation(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    runtime_root = _runtime_root(tmp_path)
    handoff_line, _manifest_hash, _attempt_root = _write_attempt(runtime_root)
    monkeypatch.setenv("SECRET_TOKEN", "must-not-propagate")
    observed: list[tuple[list[str], dict[str, str]]] = []

    def run(command: list[str], **kwargs: RunKwarg) -> _ChildProcess:
        environment = kwargs["env"]
        assert isinstance(environment, dict)
        observed.append((command, environment))
        return _ChildProcess(command, 0, stdout=handoff_line, stderr="")

    monkeypatch.setattr("liq.runner.engineering_checks.subprocess.Popen", run)

    run_fx_fix_liq_data_fixed_checks(runtime_root)

    command, environment = observed[0]
    assert command[-3:] == ["-m", "liq.experiments.fx_fix", "--fixed-liq-data-checks"]
    assert os.fspath(runtime_root / "cpython/bin/python3.12") == command[0]
    assert "--coverage-fail-under=90" not in command
    assert "SECRET_TOKEN" not in environment
    assert environment["PYTHONHOME"] == str(runtime_root / "cpython")
    assert environment["PYTHONNOUSERSITE"] == "1"
    assert environment["PATH"] == "/usr/bin:/bin"


@pytest.mark.parametrize("artifact", ["receipt.json", "artifact-manifest.json"])
def test_rejects_symlinked_published_files(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    artifact: str,
) -> None:
    runtime_root = _runtime_root(tmp_path)
    handoff_line, _manifest_hash, attempt_root = _write_attempt(runtime_root)
    outside = tmp_path / f"outside-{artifact}"
    outside.write_bytes((attempt_root / artifact).read_bytes())
    (attempt_root / artifact).unlink()
    (attempt_root / artifact).symlink_to(outside)
    monkeypatch.setattr(
        "liq.runner.engineering_checks.subprocess.Popen",
        lambda command, **_kwargs: _ChildProcess(command, 0, stdout=handoff_line, stderr=""),
    )

    with pytest.raises(EngineeringCheckError):
        run_fx_fix_liq_data_fixed_checks(runtime_root)


def _fake_clock(monkeypatch: pytest.MonkeyPatch) -> list[float]:
    now = [0.0]

    def sleep(seconds: float) -> None:
        now[0] += seconds

    monkeypatch.setattr("liq.runner.engineering_checks.time.monotonic", lambda: now[0])
    monkeypatch.setattr("liq.runner.engineering_checks.time.sleep", sleep)
    return now


def _timeout_child(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    child: _ChildProcess,
    *,
    error_message: str = "fixed checks timed out",
) -> None:
    runtime_root = _runtime_root(tmp_path)

    def popen(command: list[str], **_kwargs: RunKwarg) -> _ChildProcess:
        child.args = command
        return child

    monkeypatch.setattr("liq.runner.engineering_checks.subprocess.Popen", popen)
    with pytest.raises(EngineeringCheckError, match=error_message):
        run_fx_fix_liq_data_fixed_checks(runtime_root)


def test_timeout_kills_remaining_group_after_child_pipes_close(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    now = _fake_clock(monkeypatch)
    child = _ChildProcess(
        [], 0, stdout="LIQ_FX_FIX_HANDOFF=ignored", stderr="", timeouts_before_exit=1
    )
    signaled: list[signal.Signals | int] = []

    def killpg(_process_id: int, sig: signal.Signals | int) -> None:
        if sig == 0:
            assert now[0] >= 0
            return
        signaled.append(sig)

    monkeypatch.setattr("liq.runner.engineering_checks.os.killpg", killpg)
    _timeout_child(monkeypatch, tmp_path, child)

    assert signaled == [signal.SIGTERM, signal.SIGKILL]
    assert now[0] >= 5
    assert child.communicate_timeouts[1] is not None


def test_timeout_skips_kill_when_group_is_absent_and_reaps_child(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    _fake_clock(monkeypatch)
    child = _ChildProcess([], 0, stdout="", stderr="", timeouts_before_exit=1)
    signaled: list[signal.Signals | int] = []

    def killpg(_process_id: int, sig: signal.Signals | int) -> None:
        if sig == 0:
            raise ProcessLookupError
        signaled.append(sig)

    monkeypatch.setattr("liq.runner.engineering_checks.os.killpg", killpg)
    _timeout_child(monkeypatch, tmp_path, child)

    assert signaled == [signal.SIGTERM]
    assert child.communicate_timeouts[-1] == 5


def test_timeout_group_probe_error_reports_unknown_cleanup(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    _fake_clock(monkeypatch)
    child = _ChildProcess([], 0, stdout="", stderr="", timeouts_before_exit=1)
    signaled: list[signal.Signals | int] = []

    def killpg(_process_id: int, sig: signal.Signals | int) -> None:
        if sig == 0:
            raise PermissionError
        signaled.append(sig)

    monkeypatch.setattr("liq.runner.engineering_checks.os.killpg", killpg)
    _timeout_child(monkeypatch, tmp_path, child, error_message="cleanup unknown")

    assert signaled == [signal.SIGTERM, signal.SIGKILL]


def test_timeout_unreaped_child_reports_incomplete_cleanup(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    _fake_clock(monkeypatch)
    child = _ChildProcess([], 0, stdout="", stderr="", always_timeout=True)

    def killpg(_process_id: int, sig: signal.Signals | int) -> None:
        if sig == 0:
            raise ProcessLookupError

    monkeypatch.setattr("liq.runner.engineering_checks.os.killpg", killpg)
    _timeout_child(monkeypatch, tmp_path, child, error_message="process cleanup incomplete")
