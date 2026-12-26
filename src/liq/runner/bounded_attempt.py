"""One-use, failure-retaining supervision for bounded verification workers."""

import json
import math
import subprocess
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Literal

from liq.runner.pinned_directory import pin_directory


@dataclass(frozen=True, slots=True)
class ClaimedAttemptOutcome:
    """Original pre-launch claim identity, separate from legacy supervisor facts."""

    outcome: "AttemptOutcome"
    device: int
    inode: int


def claim_directory(destination: Path) -> None:
    """Exclusively create a one-use directory, durably syncing every new entry."""
    with pin_directory(destination, create=True):
        pass


@dataclass(frozen=True, slots=True)
class AttemptSpec:
    """A child command, receipt, execution deadline and separate cleanup budget."""

    command: tuple[str, ...]
    receipt: bytes
    timeout_seconds: float
    cleanup_timeout_seconds: float = field(default=5.0, kw_only=True)

    def __post_init__(self) -> None:
        if not math.isfinite(self.timeout_seconds) or self.timeout_seconds <= 0:
            raise ValueError("A finite positive timeout is required")
        if not self.command:
            raise ValueError("A worker command is required")
        if (
            isinstance(self.cleanup_timeout_seconds, bool)
            or not math.isfinite(self.cleanup_timeout_seconds)
            or self.cleanup_timeout_seconds <= 0
        ):
            raise ValueError("A finite positive cleanup timeout is required")


@dataclass(frozen=True, slots=True)
class AttemptOutcome:
    """Supervisor facts only; worker output must be separately reconciled."""

    category: Literal["COMPLETED", "TIMED_OUT", "SPAWN_ERROR"]
    returncode: int | None
    elapsed_seconds: float


@dataclass(frozen=True, slots=True)
class AttemptSupervisionEvent:
    """Safe ordered facts without native exception messages or command details."""

    phase: Literal["execution", "kill", "reap"]
    kind: Literal["timeout", "os_error"]
    errno: int | None


class AttemptSupervisionError(RuntimeError):
    """Retained claim with incomplete supervision; reaped means observed, not inferred."""

    def __init__(self, pid: int, reaped: bool, events: tuple[AttemptSupervisionEvent, ...]) -> None:
        super().__init__("Worker supervision could not complete")
        self.pid = pid
        self.reaped = reaped
        self.events = events


def publish_once(path: Path, payload: bytes) -> None:
    """Atomically publish a durable complete file without replacing any target."""
    with pin_directory(path.parent) as directory:
        directory.publish(path.name, payload)


def run_once(destination: Path, spec: AttemptSpec, *, private: bool = False) -> AttemptOutcome:
    """Claim before launch, kill overdue child, and retain every claimed attempt.

    The worker must not spawn descendants. Its stdout/stderr are discarded to
    prevent accidental credential disclosure; it publishes minimized artifacts
    separately. A supervisor receipt is not a claim that the worker succeeded.
    Timeout bounds execution, followed by the declared cleanup observation budget
    and durable bookkeeping. Acquisition, filesystem durability and kernel stalls
    are not hard bounded. Refused termination can leave reaping unconfirmed;
    AttemptSupervisionError retains the claim without a supervisor record.
    Private mode uses owner-only claims and refuses permission drift; it does
    not grant data-access authority or defend against a malicious same-UID child.
    """
    return _run_once(destination, spec, private=private).outcome


def run_once_claimed(
    destination: Path, spec: AttemptSpec, *, private: bool = False
) -> ClaimedAttemptOutcome:
    """Retain the original held claim identity without changing supervisor records."""
    return _run_once(destination, spec, private=private)


def _run_once(destination: Path, spec: AttemptSpec, *, private: bool) -> ClaimedAttemptOutcome:
    started = time.monotonic()
    with pin_directory(destination, create=True, private=private) as directory:
        device, inode = directory.identity
        directory.publish("claim.json", json.dumps({"device": device, "inode": inode}).encode())
        directory.publish("attempt.json", spec.receipt)
        directory.check()
        outcome = _supervise(destination, spec, started)
        directory.publish("supervisor.json", json.dumps(asdict(outcome)).encode())
        return ClaimedAttemptOutcome(outcome, device, inode)


def _supervise(destination: Path, spec: AttemptSpec, started: float) -> AttemptOutcome:
    remaining = spec.timeout_seconds - (time.monotonic() - started)
    if remaining <= 0:
        return AttemptOutcome("TIMED_OUT", None, time.monotonic() - started)
    try:
        process = subprocess.Popen(
            spec.command,
            cwd=destination,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
    except OSError:
        return AttemptOutcome("SPAWN_ERROR", None, time.monotonic() - started)
    events: list[AttemptSupervisionEvent] = []
    try:
        remaining = max(0.0, spec.timeout_seconds - (time.monotonic() - started))
        returncode = process.wait(timeout=remaining)
    except subprocess.TimeoutExpired:
        events.append(AttemptSupervisionEvent("execution", "timeout", None))
    except OSError as error:
        events.append(AttemptSupervisionEvent("execution", "os_error", error.errno))
    else:
        return AttemptOutcome("COMPLETED", returncode, time.monotonic() - started)
    cleanup_deadline = time.monotonic() + spec.cleanup_timeout_seconds
    reaped = False
    try:
        if process.poll() is None:
            process.kill()
        else:
            reaped = True
    except OSError as error:
        events.append(AttemptSupervisionEvent("kill", "os_error", error.errno))
    try:
        process.wait(timeout=max(0.0, cleanup_deadline - time.monotonic()))
        reaped = True
    except subprocess.TimeoutExpired:
        events.append(AttemptSupervisionEvent("reap", "timeout", None))
    except OSError as error:
        events.append(AttemptSupervisionEvent("reap", "os_error", error.errno))
    if len(events) > 1 or events[0].kind == "os_error":
        try:
            raise AttemptSupervisionError(process.pid, reaped, tuple(events))
        except AttemptSupervisionError as error:
            # A caller may still be handling a native exception.
            error.__context__ = None
            raise
    return AttemptOutcome("TIMED_OUT", None, time.monotonic() - started)
