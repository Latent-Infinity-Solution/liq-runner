"""One-use publication identities survive path substitution without following it."""

import os
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import IO

import pytest

from liq.runner.pinned_directory import pin_directory


def test_pinned_publication_is_durable_exclusive_and_readable(tmp_path: Path) -> None:
    with pin_directory(tmp_path / "new" / "attempt", create=True) as directory:
        directory.publish("receipt.json", b"{}")
        assert directory.read("receipt.json") == b"{}"
        with pytest.raises(FileExistsError):
            directory.publish("receipt.json", b"changed")


@pytest.mark.parametrize("substitution", ["directory", "symlink", "ancestor"])
def test_path_substitution_refuses_publication_and_retains_original_claim(
    tmp_path: Path, substitution: str
) -> None:
    parent = tmp_path / "parent"
    target = parent / "attempt"
    with pytest.raises(PermissionError), pin_directory(target, create=True) as directory:
        directory.publish("receipt.json", b"possible exposure")
        changed = parent if substitution == "ancestor" else target
        saved = changed.with_name(changed.name + "-saved")
        changed.rename(saved)
        if substitution == "directory":
            changed.mkdir()
        else:
            changed.symlink_to(saved, target_is_directory=True)
        directory.publish("outcome.json", b"must not publish")

    retained = saved / "attempt" if substitution == "ancestor" else saved
    assert (retained / "receipt.json").read_bytes() == b"possible exposure"
    assert not (retained / "outcome.json").exists()
    assert not (target / "outcome.json").exists()


@pytest.mark.parametrize("name", ["../escape", "/escape", "", ".", "..", "a/b", "a\\b"])
def test_publication_requires_a_single_safe_name(tmp_path: Path, name: str) -> None:
    with pin_directory(tmp_path) as directory, pytest.raises(ValueError):
        directory.publish(name, b"data")


def test_read_refuses_a_symlink_record(tmp_path: Path) -> None:
    (tmp_path / "original").write_bytes(b"data")
    (tmp_path / "alias").symlink_to(tmp_path / "original")

    with pin_directory(tmp_path) as directory, pytest.raises(OSError):
        directory.read("alias")


@dataclass(frozen=True)
class _ObservedRead:
    stream: IO[bytes]
    calls: list[int]
    after: Callable[[], None]

    def fileno(self) -> int:
        return self.stream.fileno()

    def read(self, size: int = -1) -> bytes:
        self.calls.append(size)
        payload = self.stream.read(size)
        self.after()
        return payload


def _observe_reads(monkeypatch: pytest.MonkeyPatch, after: Callable[[], None]) -> list[int]:
    actual = os.fdopen
    calls: list[int] = []

    @contextmanager
    def observed(descriptor: int, mode: str) -> Iterator[_ObservedRead]:
        with actual(descriptor, mode) as stream:
            yield _ObservedRead(stream, calls, after)

    monkeypatch.setattr(os, "fdopen", observed)
    return calls


@pytest.mark.parametrize("limit", [0, -1, True, 1.5])
def test_bounded_read_refuses_invalid_limit(tmp_path: Path, limit: int | float) -> None:
    with pin_directory(tmp_path) as directory:
        pytest.raises(ValueError, directory.read, "unused", byte_limit=limit)


def test_bounded_read_refuses_oversized_stat_without_reading(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    with pin_directory(tmp_path / "private", create=True, private=True) as directory:
        directory.publish("record", b"opaque bytes")
        calls = _observe_reads(monkeypatch, lambda: pytest.fail("oversized payload was read"))
        with pytest.raises(ValueError):
            directory.read("record", byte_limit=2)
        assert calls == []


def test_bounded_read_uses_limit_plus_one_and_preserves_default_read(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    with pin_directory(tmp_path / "private", create=True, private=True) as directory:
        directory.publish("record", b"opaque")
        calls = _observe_reads(monkeypatch, lambda: None)
        assert directory.read("record", byte_limit=6) == b"opaque"
        assert calls == [7]
        assert directory.read("record") == b"opaque"
        assert calls == [7, -1]


@pytest.mark.parametrize("fault", ["growth", "substitution", "permissions"])
def test_bounded_read_reconciles_descriptor_and_path_after_reading(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fault: str
) -> None:
    with pin_directory(tmp_path / "private", create=True, private=True) as directory:
        directory.publish("record", b"opaque")
        path = directory.path / "record"

        def change() -> None:
            if fault == "growth":
                with path.open("ab") as stream:
                    stream.write(b"x")
            elif fault == "substitution":
                path.rename(path.with_name("retained"))
                path.write_bytes(b"opaque")
                path.chmod(0o600)
            else:
                path.chmod(0o644)

        _observe_reads(monkeypatch, change)
        with pytest.raises(PermissionError):
            directory.read("record", byte_limit=6)


def test_bounded_read_refuses_nonregular_private_record(tmp_path: Path) -> None:
    with pin_directory(tmp_path / "private", create=True, private=True) as directory:
        os.mkfifo(directory.path / "record", mode=0o600)
        with pytest.raises(PermissionError):
            directory.read("record", byte_limit=1)
