from __future__ import annotations

import hashlib
import json
import os
import re
import signal
import stat
import subprocess
import tempfile
import time
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from typing import Final, assert_never

_HANDOFF_PREFIX: Final = "LIQ_FX_FIX_HANDOFF="
_ATTEMPT_ID: Final = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]{0,127}\Z")
_DIRECTORY_FLAGS: Final = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
_FILE_FLAGS: Final = os.O_RDONLY | os.O_NOFOLLOW
_FIXED_CHECK_TIMEOUT_SECONDS: Final = 600
_TERMINATION_GRACE_SECONDS: Final = 5
_KILL_REAP_SECONDS: Final = 5


class ProcessState(StrEnum):
    COMPLETED = "completed"
    EXECUTION_ERROR = "execution_error"
    INTERRUPTED = "interrupted"


class ChecksOutcome(StrEnum):
    PASSED = "passed"
    FAILED = "failed"
    NOT_COMPLETED = "not_completed"


class PublicationState(StrEnum):
    COMPLETE = "complete"
    INCOMPLETE = "incomplete"


@dataclass(frozen=True, slots=True)
class EngineeringCheckError(RuntimeError):
    reason: str

    def __str__(self) -> str:
        return f"FX-Fix engineering check handoff refused: {self.reason}"


@dataclass(frozen=True, slots=True)
class EngineeringCheckResult:
    attempt_id: str
    receipt_path: Path
    receipt_sha256: str
    manifest_sha256: str
    process_state: ProcessState
    checks_outcome: ChecksOutcome
    publication_state: PublicationState


@dataclass(frozen=True, slots=True)
class _Handoff:
    attempt_id: str
    receipt_path: str
    receipt_sha256: str
    manifest_sha256: str
    process_state: ProcessState
    checks_outcome: ChecksOutcome
    publication_state: PublicationState


def _parse_handoff(stdout: str) -> _Handoff:
    lines = [
        line.removeprefix(_HANDOFF_PREFIX)
        for line in stdout.splitlines()
        if line.startswith(_HANDOFF_PREFIX)
    ]
    if len(lines) != 1:
        raise EngineeringCheckError("missing or duplicate machine-readable handoff")
    try:
        raw = json.loads(lines[0])
    except json.JSONDecodeError as error:
        raise EngineeringCheckError("machine-readable handoff is malformed") from error
    if not isinstance(raw, dict):
        raise EngineeringCheckError("handoff must be a JSON object")
    fields = (
        "attempt_id",
        "receipt_path",
        "receipt_sha256",
        "manifest_sha256",
        "process_state",
        "checks_outcome",
        "publication_state",
    )
    if set(raw) != set(fields) or any(not isinstance(raw.get(key), str) for key in fields):
        raise EngineeringCheckError("handoff fields are missing or have invalid types")
    attempt_id = raw["attempt_id"]
    if _ATTEMPT_ID.fullmatch(attempt_id) is None:
        raise EngineeringCheckError("invalid attempt identifier")
    try:
        process_state = ProcessState(raw["process_state"])
        checks_outcome = ChecksOutcome(raw["checks_outcome"])
        publication_state = PublicationState(raw["publication_state"])
    except ValueError as error:
        raise EngineeringCheckError("handoff contains an unknown outcome state") from error
    return _Handoff(
        attempt_id=attempt_id,
        receipt_path=raw["receipt_path"],
        receipt_sha256=raw["receipt_sha256"],
        manifest_sha256=raw["manifest_sha256"],
        process_state=process_state,
        checks_outcome=checks_outcome,
        publication_state=publication_state,
    )


def _open_directory_chain(root: Path, components: tuple[str, ...]) -> int:
    descriptor = os.open(root, _DIRECTORY_FLAGS)
    try:
        for component in components:
            next_descriptor = os.open(component, _DIRECTORY_FLAGS, dir_fd=descriptor)
            os.close(descriptor)
            descriptor = next_descriptor
    except OSError:
        os.close(descriptor)
        raise
    return descriptor


def _read_regular_file(directory_descriptor: int, name: str) -> bytes:
    descriptor = os.open(name, _FILE_FLAGS, dir_fd=directory_descriptor)
    with os.fdopen(descriptor, "rb") as artifact:
        if not stat.S_ISREG(os.fstat(artifact.fileno()).st_mode):
            raise EngineeringCheckError(f"{name} is not a regular file")
        return artifact.read()


def _verify_attempt(runtime_root: Path, handoff: _Handoff) -> EngineeringCheckResult:
    expected_path = f"diagnostic-runs/{handoff.attempt_id}/receipt.json"
    if handoff.receipt_path != expected_path:
        raise EngineeringCheckError("receipt path is outside the exact attempt layout")
    if handoff.publication_state is not PublicationState.COMPLETE:
        raise EngineeringCheckError("attempt publication is incomplete")

    directories = (
        "workspace",
        "source",
        "liq-experiments",
        "artifacts",
        "fx_fix_engineering",
        "diagnostic-runs",
        handoff.attempt_id,
    )
    try:
        attempt_descriptor = _open_directory_chain(runtime_root, directories)
        try:
            receipt_bytes = _read_regular_file(attempt_descriptor, "receipt.json")
            manifest_bytes = _read_regular_file(attempt_descriptor, "artifact-manifest.json")
        finally:
            os.close(attempt_descriptor)
    except OSError as error:
        raise EngineeringCheckError(
            "attempt path contains a missing or symlinked component"
        ) from error

    receipt_sha256 = hashlib.sha256(receipt_bytes).hexdigest()
    manifest_sha256 = hashlib.sha256(manifest_bytes).hexdigest()
    if receipt_sha256 != handoff.receipt_sha256 or manifest_sha256 != handoff.manifest_sha256:
        raise EngineeringCheckError("receipt or manifest hash does not match the handoff")

    try:
        receipt = json.loads(receipt_bytes)
    except (json.JSONDecodeError, UnicodeDecodeError) as error:
        raise EngineeringCheckError("receipt is malformed") from error
    if not isinstance(receipt, dict):
        raise EngineeringCheckError("receipt must be a JSON object")
    attempt_id = receipt.get("attempt_id")
    process_label = receipt.get("process_state")
    checks_label = receipt.get("checks_outcome")
    publication_label = receipt.get("publication_state")
    if not all(
        isinstance(value, str)
        for value in (attempt_id, process_label, checks_label, publication_label)
    ):
        raise EngineeringCheckError("receipt identity or outcome fields are invalid")
    try:
        process_state = ProcessState(process_label)
        checks_outcome = ChecksOutcome(checks_label)
        publication_state = PublicationState(publication_label)
    except ValueError as error:
        raise EngineeringCheckError("receipt contains an unknown outcome state") from error
    if attempt_id != handoff.attempt_id or (
        process_state,
        checks_outcome,
        publication_state,
    ) != (handoff.process_state, handoff.checks_outcome, handoff.publication_state):
        raise EngineeringCheckError("receipt identity or outcomes differ from the handoff")

    try:
        manifest = json.loads(manifest_bytes)
    except (json.JSONDecodeError, UnicodeDecodeError) as error:
        raise EngineeringCheckError("artifact manifest is malformed") from error
    if not isinstance(manifest, dict):
        raise EngineeringCheckError("artifact manifest must be a JSON object")
    artifacts = manifest.get("artifacts")
    if not isinstance(artifacts, dict) or artifacts.get("receipt.json") != receipt_sha256:
        raise EngineeringCheckError("artifact manifest does not bind receipt bytes")

    match process_state:
        case ProcessState.COMPLETED:
            valid_outcome = checks_outcome in (ChecksOutcome.PASSED, ChecksOutcome.FAILED)
            valid_publication = publication_state is PublicationState.COMPLETE
        case ProcessState.EXECUTION_ERROR:
            valid_outcome = checks_outcome is ChecksOutcome.NOT_COMPLETED
            valid_publication = True
        case ProcessState.INTERRUPTED:
            valid_outcome = checks_outcome is ChecksOutcome.NOT_COMPLETED
            valid_publication = publication_state is PublicationState.INCOMPLETE
        case unreachable:
            assert_never(unreachable)
    if not valid_outcome or not valid_publication:
        raise EngineeringCheckError("process, check, and publication states are inconsistent")

    return EngineeringCheckResult(
        attempt_id=handoff.attempt_id,
        receipt_path=(
            runtime_root
            / "workspace/source/liq-experiments/artifacts/fx_fix_engineering"
            / handoff.receipt_path
        ),
        receipt_sha256=receipt_sha256,
        manifest_sha256=manifest_sha256,
        process_state=process_state,
        checks_outcome=checks_outcome,
        publication_state=publication_state,
    )


def run_fx_fix_liq_data_fixed_checks(runtime_root: Path) -> EngineeringCheckResult:
    """Run the fixed experiments command and return only hash-verified evidence."""
    executable = runtime_root / "cpython/bin/python3.12"
    experiments_root = runtime_root / "workspace/source/liq-experiments"
    temporary_root = runtime_root / "temp"
    if executable.is_symlink() or not executable.is_file() or not os.access(executable, os.X_OK):
        raise EngineeringCheckError("owned Python 3.12 executable is unavailable")
    if not experiments_root.is_dir() or not temporary_root.is_dir():
        raise EngineeringCheckError("owned runtime layout is incomplete")

    with tempfile.TemporaryDirectory(prefix="fx-fix-runner-", dir=temporary_root) as home:
        child_home = Path(home) / "home"
        child_data = Path(home) / "data"
        child_home.mkdir()
        child_data.mkdir()
        environment = {
            "HOME": str(child_home),
            "PATH": "/usr/bin:/bin",
            "PYTHONHOME": str(runtime_root / "cpython"),
            "PYTHONNOUSERSITE": "1",
            "PYTHONDONTWRITEBYTECODE": "1",
            "PYTHONPATH": os.pathsep.join(
                str(runtime_root / f"workspace/source/{repo}/src")
                for repo in ("liq-experiments", "liq-data", "liq-core", "liq-store")
            )
            + os.pathsep
            + str(runtime_root / "site-packages"),
            "DATA_ROOT": str(child_data),
            "RUN_REALDATA": "0",
            "RUN_DATABENTO": "0",
            "PYTEST_DISABLE_PLUGIN_AUTOLOAD": "1",
            "PYTEST_PLUGINS": "",
            "PYTEST_ADDOPTS": "",
            "TMPDIR": home,
        }
        command = [
            str(executable),
            "-S",
            "-m",
            "liq.experiments.fx_fix",
            "--fixed-liq-data-checks",
        ]
        deadline = time.monotonic() + _FIXED_CHECK_TIMEOUT_SECONDS
        try:
            process = subprocess.Popen(
                command,
                cwd=experiments_root,
                env=environment,
                start_new_session=True,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
            )
            try:
                stdout, _stderr = process.communicate(timeout=max(0.0, deadline - time.monotonic()))
            except subprocess.TimeoutExpired as error:
                cleanup_result = _cleanup_timed_out_process(process)
                if cleanup_result is not None:
                    raise EngineeringCheckError(
                        f"fixed checks timed out; {cleanup_result}"
                    ) from error
                raise EngineeringCheckError("fixed checks timed out; attempt incomplete") from error
        except OSError as error:
            raise EngineeringCheckError(
                "could not launch or supervise owned experiments command"
            ) from error

    handoff = _parse_handoff(stdout)
    return _verify_attempt(runtime_root, handoff)


def _signal_process_group(process_id: int, sig: signal.Signals) -> bool:
    try:
        os.killpg(process_id, sig)
    except ProcessLookupError:
        return True
    except OSError:
        return False
    return True


def _process_group_exists(process_id: int) -> bool | None:
    try:
        os.killpg(process_id, 0)
    except ProcessLookupError:
        return False
    except OSError:
        return None
    return True


def _cleanup_timed_out_process(process: subprocess.Popen[str]) -> str | None:
    term_sent = _signal_process_group(process.pid, signal.SIGTERM)
    group_unknown = False
    child_reaped = False
    grace_deadline = time.monotonic() + _TERMINATION_GRACE_SECONDS

    while True:
        group_exists = _process_group_exists(process.pid)
        if group_exists is False:
            break
        if group_exists is None:
            group_unknown = True

        remaining = grace_deadline - time.monotonic()
        if remaining <= 0:
            break
        if not child_reaped:
            try:
                process.communicate(timeout=min(0.05, remaining))
            except subprocess.TimeoutExpired:
                pass
            else:
                child_reaped = True
        remaining = grace_deadline - time.monotonic()
        if remaining > 0:
            time.sleep(min(0.05, remaining))

    group_exists = _process_group_exists(process.pid)
    if group_exists is None:
        group_unknown = True
    kill_sent = (
        True if group_exists is False else _signal_process_group(process.pid, signal.SIGKILL)
    )

    if not child_reaped:
        try:
            process.communicate(timeout=_KILL_REAP_SECONDS)
        except subprocess.TimeoutExpired:
            return "process cleanup incomplete"
    if not term_sent or not kill_sent or group_unknown:
        return "process-group cleanup unknown"
    return None
