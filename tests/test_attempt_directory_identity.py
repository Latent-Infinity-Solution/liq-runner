"""Supervisor claims remain attached to their original directory identities."""

import json
import sys
from pathlib import Path

import pytest

from liq.runner import bounded_attempt
from liq.runner.bounded_attempt import AttemptSpec, run_once


class CompletedClaimProcess:
    """A finite completed acquisition retaining the actual path-replacement seam."""

    def wait(self, timeout: float) -> int:
        assert timeout >= 0
        return 0


def test_parent_claim_records_directory_identity(tmp_path: Path) -> None:
    destination = tmp_path / "attempt"
    spec = AttemptSpec((sys.executable, "-c", "pass"), b"{}", 5.0)

    run_once(destination, spec)

    identity = destination.stat()
    assert json.loads((destination / "claim.json").read_bytes()) == {
        "device": identity.st_dev,
        "inode": identity.st_ino,
    }


@pytest.mark.parametrize("replacement", ["symlink", "directory"])
def test_replaced_directory_retains_claim_without_success(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, replacement: str
) -> None:
    destination = tmp_path / "attempt"
    retained = tmp_path / "retained"

    def replace_claim(command: tuple[str, ...], **kwargs: int | Path) -> CompletedClaimProcess:
        assert (destination / "attempt.json").read_bytes() == b"{}"
        assert (destination / "claim.json").is_file()
        destination.rename(retained)
        if replacement == "symlink":
            destination.symlink_to(retained, target_is_directory=True)
        else:
            destination.mkdir()
        return CompletedClaimProcess()

    monkeypatch.setattr(bounded_attempt.subprocess, "Popen", replace_claim)
    spec = AttemptSpec((sys.executable, "-c", "pass"), b"{}", 5.0)
    with pytest.raises(PermissionError, match="Claim directory path changed"):
        run_once(destination, spec)

    assert (retained / "attempt.json").read_bytes() == b"{}"
    assert (retained / "claim.json").is_file()
    assert not (retained / "supervisor.json").exists()
    assert not (destination / "supervisor.json").exists()
