"""One-use process supervision without broker access or market observations."""

import json
import os
import subprocess
import sys
import traceback
from pathlib import Path
from types import TracebackType
from typing import assert_never

import pytest

from liq.runner.bounded_attempt import AttemptSpec, publish_once, run_once


def test_nested_claim_entries_are_durable_before_worker_launch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from liq.runner import bounded_attempt

    destination = tmp_path / "new-parent" / "attempt"
    synced: set[tuple[int, int]] = set()
    original_sync = os.fsync

    def track(descriptor: int) -> None:
        identity = os.fstat(descriptor)
        original_sync(descriptor)
        synced.add((identity.st_dev, identity.st_ino))

    def launch(
        command: tuple[str, ...],
        *,
        stdin: int,
        stdout: int,
        stderr: int,
        cwd: Path,
    ) -> "SupervisionProcess":
        for parent in (tmp_path, destination.parent):
            identity = parent.stat()
            assert (identity.st_dev, identity.st_ino) in synced
        process = SupervisionProcess(False, False)
        process.observations = [0]
        return process

    monkeypatch.setattr(os, "fsync", track)
    monkeypatch.setattr(bounded_attempt.subprocess, "Popen", launch)
    run_once(destination, AttemptSpec((sys.executable, "-c", "pass"), b"{}", 5.0))


def test_run_records_claim_before_child_starts(tmp_path: Path) -> None:
    destination = tmp_path / "attempt"
    code = "from pathlib import Path; assert Path('attempt.json').read_bytes() == b'{}'"
    spec = AttemptSpec((sys.executable, "-c", code), b"{}", 5.0)

    result = run_once(destination, spec)

    assert result.category == "COMPLETED"
    assert result.returncode == 0
    assert json.loads((destination / "supervisor.json").read_bytes())["returncode"] == 0


def test_claim_prevents_second_process_even_after_failure(tmp_path: Path) -> None:
    destination = tmp_path / "attempt"
    spec = AttemptSpec((sys.executable, "-c", "raise SystemExit(3)"), b"{}", 5.0)
    run_once(destination, spec)
    original = (destination / "supervisor.json").read_bytes()

    with pytest.raises(FileExistsError):
        run_once(destination, spec)

    assert (destination / "supervisor.json").read_bytes() == original


def test_timeout_kills_worker_and_retains_claim(tmp_path: Path) -> None:
    spec = AttemptSpec((sys.executable, "-c", "import signal; signal.pause()"), b"{}", 0.2)

    result = run_once(tmp_path / "attempt", spec)

    assert result.category == "TIMED_OUT"
    assert result.returncode is None
    assert (tmp_path / "attempt" / "attempt.json").read_bytes() == b"{}"


def test_spawn_failure_is_redacted_and_retained(tmp_path: Path) -> None:
    spec = AttemptSpec(("/missing/private-account-program",), b"{}", 5.0)

    result = run_once(tmp_path / "attempt", spec)

    assert result.category == "SPAWN_ERROR"
    assert b"private-account" not in (tmp_path / "attempt" / "supervisor.json").read_bytes()


def test_publish_never_replaces_existing_record(tmp_path: Path) -> None:
    target = tmp_path / "record.json"
    publish_once(target, b"original")

    with pytest.raises(FileExistsError):
        publish_once(target, b"replacement")

    assert target.read_bytes() == b"original"


@pytest.mark.parametrize("seconds", [0.0, -1.0, float("nan"), float("inf")])
def test_invalid_deadline_refuses_before_claim(tmp_path: Path, seconds: float) -> None:
    with pytest.raises(ValueError):
        AttemptSpec((sys.executable,), b"{}", seconds)

    assert list(tmp_path.iterdir()) == []


class SupervisionProcess:
    """Consume declared observations and record finite waits without a real child."""

    pid = 45123

    def __init__(self, kill_denied: bool, reap_timeout: bool) -> None:
        self.returncode: int | None = None
        self.waits: list[float] = []
        self.kills = 0
        self.kill_denied = kill_denied
        self.observations: list[int | OSError | subprocess.TimeoutExpired] = [
            subprocess.TimeoutExpired("native-command-marker", 0.1),
            subprocess.TimeoutExpired("native-reap-marker", 5) if reap_timeout else 0,
        ]

    def wait(self, timeout: float | None = None) -> int:
        assert timeout is not None, "Unbounded context-manager cleanup was attempted"
        assert timeout >= 0
        self.waits.append(timeout)
        observation = self.observations.pop(0)
        match observation:
            case int() as returncode:
                self.returncode = returncode
                return returncode
            case (OSError() | subprocess.TimeoutExpired()) as error:
                raise error
            case unreachable:
                assert_never(unreachable)

    def kill(self) -> None:
        assert self.returncode is None, "Signaling after reaping released the identity"
        self.kills += 1
        if self.kill_denied:
            raise PermissionError(1, "native-error-marker", "/private/native-path-marker")

    def poll(self) -> int | None:
        return self.returncode

    def communicate(
        self, input: bytes | None = None, timeout: float | None = None
    ) -> tuple[None, None]:
        self.wait(timeout)
        return None, None

    def __enter__(self) -> "SupervisionProcess":
        return self

    def __exit__(
        self,
        kind: type[BaseException] | None,
        value: BaseException | None,
        trace: TracebackType | None,
    ) -> None:
        if self.returncode is None:
            self.wait()


@pytest.mark.parametrize("kill_denied,reap_timeout", [(True, False), (True, True), (False, True)])
def test_timeout_cleanup_errors_are_finite_redacted_and_retain_claim(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    kill_denied: bool,
    reap_timeout: bool,
) -> None:
    # Given deterministic native failures and no actual operating-system child.
    from liq.runner import bounded_attempt

    process = SupervisionProcess(kill_denied, reap_timeout)
    launches: list[tuple[str, ...]] = []

    def acquire(command: tuple[str, ...], **kwargs: int | Path) -> SupervisionProcess:
        launches.append(command)
        return process

    monkeypatch.setattr(bounded_attempt.subprocess, "Popen", acquire)
    destination = tmp_path / "attempt"
    spec = AttemptSpec(("native-command-marker",), b"receipt-marker", 1)
    # When execution times out and its cleanup fails.
    try:
        raise OSError(5, "native-caller-marker")
    except OSError:
        with pytest.raises(RuntimeError) as caught:
            run_once(destination, spec, private=True)
    # Then only sanitized ordered facts escape, with finite ownership and no false receipt.
    error = caught.value
    assert isinstance(error, bounded_attempt.AttemptSupervisionError)
    expected = [("execution", "timeout", None)]
    if kill_denied:
        expected.append(("kill", "os_error", 1))
    if reap_timeout:
        expected.append(("reap", "timeout", None))
    assert [(e.phase, e.kind, e.errno) for e in error.events] == expected
    assert isinstance(error.events, tuple)
    assert error.pid == process.pid and error.reaped is not reap_timeout
    assert len(launches) == 1 and process.kills == 1 and len(process.waits) == 2
    assert 0 <= process.waits[1] <= spec.cleanup_timeout_seconds
    assert error.__cause__ is None and error.__context__ is None
    formatted = "".join(traceback.format_exception(error))
    safe = repr((error.args, repr(error), vars(error), getattr(error, "__notes__", None)))
    for marker in (
        "native-command-marker",
        "native-reap-marker",
        "native-error-marker",
        "native-path-marker",
        "receipt-marker",
        "native-caller-marker",
    ):
        assert marker not in formatted and marker not in safe
    assert (destination / "attempt.json").read_bytes() == b"receipt-marker"
    assert (destination / "claim.json").exists()
    assert not (destination / "supervisor.json").exists()
    with pytest.raises(FileExistsError):
        run_once(destination, spec, private=True)
    assert len(launches) == 1


@pytest.mark.parametrize("seconds", [0.0, -1.0, float("nan"), float("inf"), True, False])
def test_invalid_cleanup_budget_refuses_before_claim(tmp_path: Path, seconds: float) -> None:
    # Given an invalid cleanup budget, including bool's numeric subclass trap.
    # When constructing the specification, before acquiring any directory or process.
    with pytest.raises(ValueError):
        AttemptSpec((sys.executable,), b"{}", 1, cleanup_timeout_seconds=seconds)
    # Then no durable claim exists.
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize("returncode", [0, 7, -15])
def test_completed_process_retains_exit_code_without_cleanup(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, returncode: int
) -> None:
    # Given an acquired process that completes in its first finite observation.
    process = SupervisionProcess(False, False)
    process.observations = [returncode]
    monkeypatch.setattr(subprocess, "Popen", lambda *_args, **_kwargs: process)
    # When normal supervision completes.
    outcome = run_once(tmp_path / "attempt", AttemptSpec(("unit-worker",), b"{}", 1))
    # Then completion preserves even nonzero/signal return codes and never kills.
    assert outcome.category == "COMPLETED" and outcome.returncode == returncode
    assert process.kills == 0 and len(process.waits) == 1


@pytest.mark.parametrize("kill_elapsed", [0.75, 2.0])
def test_acquisition_and_kill_consume_the_original_deadlines(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, kill_elapsed: float
) -> None:
    # Given acquisition exhausting execution, then kill consuming the cleanup allowance.
    from liq.runner import bounded_attempt

    clock = [0.0]
    process = SupervisionProcess(False, False)

    def acquire(command: tuple[str, ...], **kwargs: int | Path) -> SupervisionProcess:
        clock[0] = 1.0
        return process

    def kill() -> None:
        process.kills += 1
        clock[0] += kill_elapsed

    monkeypatch.setattr(subprocess, "Popen", acquire)
    monkeypatch.setattr(process, "kill", kill)
    monkeypatch.setattr(bounded_attempt.time, "monotonic", lambda: clock[0])
    spec = AttemptSpec(("unit-worker",), b"{}", 1, cleanup_timeout_seconds=1)
    # When cleanup observes the same absolute deadline after its kill attempt.
    outcome = run_once(tmp_path / "attempt", spec)
    # Then acquisition cannot reset execution and an exhausted cleanup wait is nonblocking.
    assert process.waits == [0.0, max(0.0, 1 - kill_elapsed)]
    assert process.kills == 1 and outcome.category == "TIMED_OUT"
    assert outcome.returncode is None and outcome.elapsed_seconds == 1 + kill_elapsed


@pytest.mark.parametrize("reaping_error", [False, True])
def test_post_launch_os_error_is_not_spawn_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, reaping_error: bool
) -> None:
    # Given failed supervision after acquisition, followed by successful reaping.
    from liq.runner import bounded_attempt

    process = SupervisionProcess(False, False)
    process.observations = (
        [subprocess.TimeoutExpired("native-command-marker", 1), OSError(10, "native-reap-marker")]
        if reaping_error
        else [OSError(5, "native-wait-marker"), 0]
    )
    monkeypatch.setattr(subprocess, "Popen", lambda *_args, **_kwargs: process)
    # When an error follows successful acquisition.
    with pytest.raises(RuntimeError) as caught:
        run_once(tmp_path / "attempt", AttemptSpec(("unit-worker",), b"{}", 1))
    # Then the post-launch event remains primary even after cleanup succeeds.
    error = caught.value
    assert isinstance(error, bounded_attempt.AttemptSupervisionError)
    expected = (
        [("execution", "timeout", None), ("reap", "os_error", 10)]
        if reaping_error
        else [("execution", "os_error", 5)]
    )
    assert [(e.phase, e.kind, e.errno) for e in error.events] == expected
    assert error.reaped is not reaping_error
    assert error.__context__ is None and error.__cause__ is None


@pytest.mark.parametrize("cancellation", [KeyboardInterrupt, SystemExit])
def test_cancellation_does_not_publish_an_ordinary_outcome(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, cancellation: type[BaseException]
) -> None:
    # Given an explicitly cancelled wait on a process double, never a native child.
    process = SupervisionProcess(False, False)

    def cancelled(timeout: float) -> int:
        raise cancellation()

    monkeypatch.setattr(subprocess, "Popen", lambda *_args, **_kwargs: process)
    monkeypatch.setattr(process, "wait", cancelled)
    # When cancellation crosses supervision, then its original type propagates.
    with pytest.raises(cancellation):
        run_once(tmp_path / "attempt", AttemptSpec(("unit-worker",), b"{}", 1))
    assert not (tmp_path / "attempt/supervisor.json").exists()
