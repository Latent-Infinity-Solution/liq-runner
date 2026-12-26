"""One owned pending descriptor survives constructor faults and retires before link."""

import errno
import io
import os
import stat
from dataclasses import dataclass
from pathlib import Path
from types import TracebackType
from typing import IO, NoReturn

import pytest

from liq.runner.pinned_directory import pin_directory

FDOPEN, CLOSE, FSTAT, UNLINK = os.fdopen, os.close, os.fstat, os.unlink


class _Cancelled(BaseException):
    """An original neutral cancellation object."""


@dataclass(frozen=True, slots=True)
class _ExitFailure:
    stream: IO[bytes]
    error: OSError

    def __enter__(self) -> IO[bytes]:
        return self.stream

    def __exit__(
        self,
        kind: type[BaseException] | None,
        value: BaseException | None,
        traceback: TracebackType | None,
    ) -> NoReturn:
        self.stream.close()
        raise self.error


class _Probe:
    """Mutable observations and fault state for one genuine acquired descriptor."""

    def __init__(self, directory: int) -> None:
        self.directory = directory
        self.primary: BaseException | None = None
        self.close_error: OSError | None = None
        self.unlink_error: OSError | None = None
        self.stream_error: OSError | None = None
        self.before_close = False
        self.descriptor: int | None = None
        self.state: os.stat_result | None = None
        self.stream: IO[bytes] | None = None
        self.requested_closefd: bool | None = None
        self.close_attempts = 0
        self.may_retire = False

    def fdopen(
        self, descriptor: int, mode: str, *, buffering: int = -1, closefd: bool = True
    ) -> IO[bytes] | _ExitFailure:
        assert self.descriptor is None and descriptor != self.directory
        assert mode == "wb" and buffering == io.DEFAULT_BUFFER_SIZE
        self.descriptor, self.state, self.may_retire = descriptor, FSTAT(descriptor), True
        self.requested_closefd = closefd
        assert stat.S_ISREG(self.state.st_mode) and self.state.st_uid == os.geteuid()
        if self.primary is not None:
            raise self.primary
        assert closefd is False
        actual = FDOPEN(descriptor, mode, buffering=buffering, closefd=closefd)
        assert isinstance(actual, io.BufferedWriter) and isinstance(actual.raw, io.FileIO)
        assert actual.raw.closefd is False
        self.stream = actual
        return actual if self.stream_error is None else _ExitFailure(actual, self.stream_error)

    def close(self, descriptor: int) -> None:
        assert descriptor == self.descriptor and descriptor != self.directory
        assert self.state is not None
        current = FSTAT(descriptor)
        assert (current.st_dev, current.st_ino) == (self.state.st_dev, self.state.st_ino)
        self.close_attempts += 1
        if self.before_close and self.close_error is not None:
            raise self.close_error
        assert self.stream is None or self.stream.closed
        self.may_retire = False  # Never retry an attempted native close whose outcome is unknown.
        CLOSE(descriptor)
        if self.close_error is not None:
            raise self.close_error

    def unlink(self, name: str, *, dir_fd: int | None = None) -> None:
        assert dir_fd == self.directory and name.startswith(".pending-")
        if self.unlink_error is not None:
            raise self.unlink_error
        UNLINK(name, dir_fd=dir_fd)

    def patch(self, patch: pytest.MonkeyPatch) -> None:
        patch.setattr(os, "fdopen", self.fdopen)
        patch.setattr(os, "close", self.close)
        patch.setattr(os, "unlink", self.unlink)

    def assert_retired(self) -> None:
        assert self.descriptor is not None
        with pytest.raises(OSError) as found:
            FSTAT(self.descriptor)
        assert found.value.errno == errno.EBADF

    def retire_if_owned(self) -> None:
        if not self.may_retire:
            return
        assert self.descriptor is not None and self.state is not None
        try:
            current = FSTAT(self.descriptor)
        except OSError as error:
            assert error.errno == errno.EBADF
        else:
            assert (current.st_dev, current.st_ino, current.st_uid) == (
                self.state.st_dev,
                self.state.st_ino,
                self.state.st_uid,
            )
            CLOSE(self.descriptor)
        self.may_retire = False


@pytest.mark.parametrize("private", [False, True], ids=["public", "private"])
@pytest.mark.parametrize("cancel", [False, True], ids=["memory", "cancel"])
def test_constructor_failure_retires_own_fd_before_return(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, private: bool, cancel: bool
) -> None:
    primary = _Cancelled("owned-cancel") if cancel else MemoryError("owned-constructor")
    cause, context = LookupError("owned-cause"), RuntimeError("owned-context")
    primary.__cause__, primary.__context__ = cause, context
    with pin_directory(tmp_path, private=private) as directory:
        directory.publish("prior.bin", b"prior-opaque")
        probe = _Probe(directory._descriptor)
        probe.primary = primary
        try:
            with monkeypatch.context() as patch:
                probe.patch(patch)
                with pytest.raises(type(primary)) as found:
                    directory.publish("owned.bin", b"opaque")
                assert found.value is primary and primary.args == (
                    "owned-cancel" if cancel else "owned-constructor",
                )
                assert primary.__cause__ is cause and primary.__context__ is context
                probe.assert_retired()  # Old source RED must reach EBADF, not a kwargs refusal.
                assert probe.close_attempts == 1 and probe.requested_closefd is False
            assert not (tmp_path / "owned.bin").exists() and not list(tmp_path.glob(".pending-*"))
            assert (tmp_path / "prior.bin").read_bytes() == b"prior-opaque"
        finally:
            probe.retire_if_owned()


def test_stream_exit_and_single_raw_close_precede_link(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    linked = os.link
    with pin_directory(tmp_path, private=True) as directory:
        probe = _Probe(directory._descriptor)

        def link(
            source: str,
            target: str,
            *,
            src_dir_fd: int | None = None,
            dst_dir_fd: int | None = None,
            follow_symlinks: bool = True,
        ) -> None:
            assert probe.stream is not None and probe.stream.closed
            assert probe.close_attempts == 1
            assert src_dir_fd == dst_dir_fd == directory._descriptor and not follow_symlinks
            probe.assert_retired()
            linked(
                source,
                target,
                src_dir_fd=src_dir_fd,
                dst_dir_fd=dst_dir_fd,
                follow_symlinks=follow_symlinks,
            )

        try:
            with monkeypatch.context() as patch:
                probe.patch(patch)
                patch.setattr(os, "link", link)
                assert directory.publish("owned.bin", b"opaque") is None
                assert probe.stream is not None and probe.stream.closed
                probe.stream.close()
                probe.stream.close()
                assert probe.close_attempts == 1
                probe.assert_retired()
            assert directory.read("owned.bin") == b"opaque"
            with pytest.raises(FileExistsError):
                directory.publish("owned.bin", b"replacement")
            assert (tmp_path / "owned.bin").read_bytes() == b"opaque"
            assert stat.S_IMODE((tmp_path / "owned.bin").stat().st_mode) == 0o600
            assert not list(tmp_path.glob(".pending-*"))
        finally:
            probe.retire_if_owned()


def test_stream_exit_fault_still_attempts_one_raw_close(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    error = OSError("post-real-stream-close")
    with pin_directory(tmp_path, private=True) as directory:
        directory.publish("prior.bin", b"prior-opaque")
        probe = _Probe(directory._descriptor)
        probe.stream_error = error
        try:
            with monkeypatch.context() as patch:
                probe.patch(patch)
                with pytest.raises(OSError) as found:
                    directory.publish("owned.bin", b"opaque")
                assert found.value is error
                probe.assert_retired()
                assert (
                    probe.close_attempts == 1 and probe.stream is not None and probe.stream.closed
                )
            assert sorted(path.name for path in tmp_path.iterdir()) == ["prior.bin"]
            assert (tmp_path / "prior.bin").read_bytes() == b"prior-opaque"
        finally:
            probe.retire_if_owned()


@pytest.mark.parametrize("before_close", [False, True], ids=["post-native", "before-native"])
@pytest.mark.parametrize("failed_unlink", [False, True], ids=["unlink-ok", "unlink-fault"])
def test_constructor_raw_close_and_unlink_keep_natural_error_graph(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, before_close: bool, failed_unlink: bool
) -> None:
    primary, cleanup = MemoryError("owned-constructor"), OSError("owned-close-sentinel")
    unlink = OSError("owned-unlink-sentinel") if failed_unlink else None
    cause, context = LookupError("owned-cause"), RuntimeError("owned-context")
    primary.__cause__, primary.__context__ = cause, context
    with pin_directory(tmp_path, private=True) as directory:
        directory.publish("prior.bin", b"prior-opaque")
        probe = _Probe(directory._descriptor)
        probe.primary, probe.close_error, probe.unlink_error = primary, cleanup, unlink
        probe.before_close = before_close
        try:
            with monkeypatch.context() as patch:
                probe.patch(patch)
                with pytest.raises(OSError) as found:
                    directory.publish("owned.bin", b"opaque")
                assert found.value is (unlink if failed_unlink else cleanup)
                assert cleanup.__context__ is primary
                assert not failed_unlink or unlink is not None and unlink.__context__ is cleanup
                assert primary.args == ("owned-constructor",)
                assert primary.__cause__ is cause and primary.__context__ is context
                assert primary.__suppress_context__ and cleanup.__cause__ is None
                assert probe.close_attempts == 1 and not (tmp_path / "owned.bin").exists()
                if before_close:
                    assert probe.descriptor is not None and stat.S_ISREG(
                        FSTAT(probe.descriptor).st_mode
                    )
                else:
                    probe.assert_retired()
            pending = list(tmp_path.glob(".pending-*"))
            assert len(pending) == int(failed_unlink)
            assert not pending or pending[0].read_bytes() == b""
            if pending:
                assert probe.state is not None
                info = pending[0].stat()
                assert (info.st_dev, info.st_ino, info.st_mode, info.st_uid) == (
                    probe.state.st_dev,
                    probe.state.st_ino,
                    probe.state.st_mode,
                    probe.state.st_uid,
                )
            assert (tmp_path / "prior.bin").read_bytes() == b"prior-opaque"
        finally:
            probe.retire_if_owned()
            for path in tmp_path.glob(".pending-*"):
                path.unlink()
