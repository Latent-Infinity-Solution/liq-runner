"""Fixed publication buffering with actual descriptors and neutral bytes only."""

from __future__ import annotations

import io
import os
import stat
from collections.abc import Generator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import IO, TYPE_CHECKING

import pytest

from liq.runner.pinned_directory import pin_directory

if TYPE_CHECKING:
    from _typeshed import ReadableBuffer


@pytest.mark.parametrize(
    "size",
    [
        0,
        io.DEFAULT_BUFFER_SIZE - 1,
        io.DEFAULT_BUFFER_SIZE,
        io.DEFAULT_BUFFER_SIZE + 1,
        2 * io.DEFAULT_BUFFER_SIZE + 1,
    ],
)
def test_publish_uses_explicit_intrinsic_and_read_keeps_default(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, size: int
) -> None:
    # Given original fdopen and a wrapper owning the actual stream before assertions.
    original = os.fdopen
    calls: list[tuple[str, int]] = []

    @contextmanager
    def observed(
        descriptor: int, mode: str, *, buffering: int = -1, closefd: bool = True
    ) -> Generator[IO[bytes]]:
        with original(descriptor, mode, buffering=buffering, closefd=closefd) as stream:
            calls.append((mode, buffering))
            if mode == "wb":
                assert buffering == io.DEFAULT_BUFFER_SIZE and closefd is False
            else:
                assert mode == "rb" and closefd is True
            yield stream

    monkeypatch.setattr(os, "fdopen", observed)
    payload = b"n" * size
    # When actual publication and an ordinary read complete.
    with pin_directory(tmp_path, private=True) as directory:
        assert directory.publish("neutral.bin", payload) is None
        assert directory.read("neutral.bin") == payload
    # Then publication alone specifies capacity; all bytes and pending cleanup survive.
    assert calls == [("wb", io.DEFAULT_BUFFER_SIZE), ("rb", -1)]
    assert (tmp_path / "neutral.bin").read_bytes() == payload
    assert not list(tmp_path.glob(".pending-*"))


class _PositivePrefix(io.RawIOBase):
    """Actual unbuffered writes make finite positive progress through one descriptor."""

    def __init__(self, stream: IO[bytes], writes: list[int]) -> None:
        super().__init__()
        self.stream, self.writes = stream, writes

    def writable(self) -> bool:
        return True

    def fileno(self) -> int:
        return self.stream.fileno()

    def write(self, data: ReadableBuffer, /) -> int:
        count = self.stream.write(memoryview(data)[:97])
        assert type(count) is int and 0 < count <= 97
        self.writes.append(count)
        return count


def test_real_buffered_writer_retries_actual_positive_short_writes_before_link(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given real FileIO/BufferedWriter with only the raw positive write length bounded.
    original, linked, synced = os.fdopen, os.link, os.fsync
    writes: list[int] = []
    streams: list[IO[bytes]] = []
    file_synced: list[int] = []

    @contextmanager
    def short(
        descriptor: int, mode: str, *, buffering: int = -1, closefd: bool = True
    ) -> Generator[io.BufferedWriter[_PositivePrefix]]:
        with original(descriptor, mode, buffering=0, closefd=closefd) as raw:
            assert mode == "wb" and buffering == io.DEFAULT_BUFFER_SIZE and closefd is False
            streams.append(raw)
            with io.BufferedWriter(_PositivePrefix(raw, writes), buffer_size=buffering) as stream:
                yield stream

    def sync(descriptor: int) -> None:
        synced(descriptor)
        if stat.S_ISREG(os.fstat(descriptor).st_mode):
            file_synced.append(descriptor)

    def link(
        source: str,
        target: str,
        *,
        src_dir_fd: int | None = None,
        dst_dir_fd: int | None = None,
        follow_symlinks: bool = True,
    ) -> None:
        assert file_synced and streams[0].closed
        linked(
            source,
            target,
            src_dir_fd=src_dir_fd,
            dst_dir_fd=dst_dir_fd,
            follow_symlinks=follow_symlinks,
        )

    monkeypatch.setattr(os, "fdopen", short)
    monkeypatch.setattr(os, "fsync", sync)
    monkeypatch.setattr(os, "link", link)
    payload = b"neutral" * (2 * io.DEFAULT_BUFFER_SIZE // 7 + 1)
    # When actual raw writes are short but always make positive progress.
    with pin_directory(tmp_path, private=True) as directory:
        directory.publish("neutral.bin", payload)
    # Then BufferedWriter, rather than a fake full-count writer, delivers every byte.
    assert len(writes) > 1 and sum(writes) == len(payload)
    assert (tmp_path / "neutral.bin").read_bytes() == payload
    assert not list(tmp_path.glob(".pending-*"))


class _InjectedIO(OSError):
    """A fixed owned neutral publication fault."""


@dataclass(frozen=True, slots=True)
class _ObservedWrite:
    stream: IO[bytes]
    events: list[str]
    stage: str
    error: BaseException

    def fileno(self) -> int:
        return self.stream.fileno()

    def write(self, payload: bytes) -> int:
        self.events.append("write")
        return self.stream.write(payload)

    def flush(self) -> None:
        self.events.append("flush")
        self.stream.flush()
        if self.stage == "flush":
            raise self.error


def _observe(
    monkeypatch: pytest.MonkeyPatch,
    events: list[str],
    stage: str,
    error: BaseException,
    unlink_error: BaseException | None = None,
) -> None:
    opened, synced, linked, unlinked = os.fdopen, os.fsync, os.link, os.unlink
    streams: list[IO[bytes]] = []

    @contextmanager
    def stream(
        descriptor: int, mode: str, *, buffering: int = -1, closefd: bool = True
    ) -> Generator[_ObservedWrite]:
        try:
            with opened(descriptor, mode, buffering=buffering, closefd=closefd) as actual:
                assert mode == "wb" and buffering == io.DEFAULT_BUFFER_SIZE and closefd is False
                streams.append(actual)
                yield _ObservedWrite(actual, events, stage, error)
        finally:
            assert not streams or streams[-1].closed
            events.append("closed")
            if stage == "close":
                raise error

    def sync(descriptor: int) -> None:
        label = "directory-fsync" if stat.S_ISDIR(os.fstat(descriptor).st_mode) else "file-fsync"
        synced(descriptor)
        events.append(label)
        if stage == label:
            raise error

    def link(
        source: str,
        target: str,
        *,
        src_dir_fd: int | None = None,
        dst_dir_fd: int | None = None,
        follow_symlinks: bool = True,
    ) -> None:
        assert streams[-1].closed
        events.append("link")
        if stage == "link":
            raise error
        linked(
            source,
            target,
            src_dir_fd=src_dir_fd,
            dst_dir_fd=dst_dir_fd,
            follow_symlinks=follow_symlinks,
        )

    def unlink(name: str, *, dir_fd: int | None = None) -> None:
        events.append("pending-unlink")
        if unlink_error is not None:
            raise unlink_error
        if stage == "unlink":
            raise error
        unlinked(name, dir_fd=dir_fd)

    monkeypatch.setattr(os, "fdopen", stream)
    monkeypatch.setattr(os, "fsync", sync)
    monkeypatch.setattr(os, "link", link)
    monkeypatch.setattr(os, "unlink", unlink)


def test_publication_order_closes_synced_stream_before_no_replace_link(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given actual operations with observers forwarding each operation.
    events: list[str] = []
    _observe(monkeypatch, events, "", _InjectedIO())
    # When successful private publication completes.
    with pin_directory(tmp_path, private=True) as directory:
        directory.publish("neutral.bin", b"neutral")
    # Then the acknowledged security/durability order and cleanup are exact.
    assert events == [
        "write",
        "flush",
        "file-fsync",
        "closed",
        "link",
        "directory-fsync",
        "pending-unlink",
    ]
    assert (tmp_path / "neutral.bin").read_bytes() == b"neutral"


@pytest.mark.parametrize(
    "stage", ["flush", "close", "file-fsync", "link", "directory-fsync", "unlink"]
)
def test_publication_failure_preserves_actual_old_final_and_pending_bytes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, stage: str
) -> None:
    # Given a real prior record and one original owned fault object.
    events: list[str] = []
    error = _InjectedIO()
    with pin_directory(tmp_path, private=True) as directory:
        directory.publish("old.bin", b"old-neutral")
        with monkeypatch.context() as patch:
            _observe(patch, events, stage, error)
            # When the selected boundary fails after the actual writes/flush/close steps.
            with pytest.raises(_InjectedIO) as found:
                directory.publish("new.bin", b"neutral")
            assert found.value is error
    # Then category is not mistaken for disk inventory or successful acknowledgment.
    assert (tmp_path / "old.bin").read_bytes() == b"old-neutral"
    assert (tmp_path / "new.bin").exists() == (stage in ("directory-fsync", "unlink"))
    pending = list(tmp_path.glob(".pending-*"))
    assert bool(pending) == (stage == "unlink")
    for path in pending + ([tmp_path / "new.bin"] if (tmp_path / "new.bin").exists() else []):
        assert path.read_bytes() == b"neutral" and stat.S_IMODE(path.stat().st_mode) == 0o600


def test_failed_unlink_retains_original_primary_as_context_and_real_pending_bytes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given real writes followed by an owned flush primary and failed cleanup.
    events: list[str] = []
    primary, cleanup = _InjectedIO(), _InjectedIO()
    with pin_directory(tmp_path, private=True) as directory:
        directory.publish("old.bin", b"old-neutral")
        with monkeypatch.context() as patch:
            _observe(patch, events, "flush", primary, cleanup)
            # When finally unlink raises while the original flush error propagates.
            with pytest.raises(_InjectedIO) as found:
                directory.publish("new.bin", b"neutral")
            assert found.value is cleanup and cleanup.__context__ is primary
    # Then existing exception precedence and actual retained storage remain unchanged.
    assert (tmp_path / "old.bin").read_bytes() == b"old-neutral" and not (
        tmp_path / "new.bin"
    ).exists()
    pending = list(tmp_path.glob(".pending-*"))
    assert len(pending) == 1 and pending[0].read_bytes() == b"neutral"
