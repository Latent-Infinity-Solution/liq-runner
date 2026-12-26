"""Neutral acquisition and cleanup controls; held pending exact guard review."""

import errno
import os
from pathlib import Path
from typing import Literal

import pytest

from liq.runner import _checkpoint_stream as streams
from liq.runner import checkpoints as api
from liq.runner.pinned_directory import pin_directory


@pytest.mark.parametrize("mode", ["rb", "r+b"])
def test_native_stream_is_unbuffered_and_raw_descriptor_has_one_owner(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mode: Literal["rb", "r+b"]
) -> None:
    path = tmp_path / "store"
    path.mkdir(mode=0o700)
    (path / "record").touch(mode=0o600)
    native_fdopen, native_close = os.fdopen, os.close
    constructors, closed = [], []

    def observe_fdopen(descriptor, binary_mode, **kwargs):
        constructors.append((descriptor, binary_mode, kwargs))
        return native_fdopen(descriptor, binary_mode, **kwargs)

    def observe_close(descriptor):
        closed.append(descriptor)
        native_close(descriptor)

    with pin_directory(path, private=True) as pinned, monkeypatch.context() as patch:
        patch.setattr(os, "fdopen", observe_fdopen)
        patch.setattr(os, "close", observe_close)
        flags = os.O_RDONLY if mode == "rb" else os.O_RDWR
        with streams._checkpoint_stream(pinned, "record", flags, mode) as stream:
            descriptor = stream.fileno()
            assert stream.__class__.__name__ == "FileIO"
            assert not stream.closefd
            stream.close()
            assert os.fstat(descriptor).st_ino == (path / "record").stat().st_ino
        assert stream.closed
        assert closed == [descriptor]
        assert constructors == [(descriptor, mode, {"buffering": 0, "closefd": False})]
        with pytest.raises(OSError) as caught:
            os.fstat(descriptor)
        assert caught.value.errno == errno.EBADF
        reused = os.open("record", flags, dir_fd=pinned._descriptor)
        try:
            assert reused == descriptor
            stream.close()
            assert os.fstat(reused).st_ino == (path / "record").stat().st_ino
            assert closed == [descriptor]
        finally:
            native_close(reused)


@pytest.mark.parametrize("caller", ["lock", "read"])
@pytest.mark.parametrize("raw_failure", [False, True])
def test_stream_constructor_failure_closes_original_descriptor_and_preserves_primary(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caller: str, raw_failure: bool
) -> None:
    path = tmp_path / "store"
    path.mkdir(mode=0o700)
    for name in (".writer.lock", ".run.json"):
        (path / name).touch(mode=0o600)
    acquired, closed = [], []
    primary = MemoryError("neutral constructor sentinel")
    raw_error = OSError("modeled post-close sentinel")
    native_close = os.close

    def fail_fdopen(descriptor, mode, **kwargs):
        acquired.append(descriptor)
        assert mode == ("r+b" if caller == "lock" else "rb")
        assert kwargs == {"buffering": 0, "closefd": False}
        raise primary

    def observe_close(descriptor):
        closed.append(descriptor)
        native_close(descriptor)
        if raw_failure:
            raise raw_error

    with pin_directory(path, private=True) as pinned, monkeypatch.context() as patch:
        patch.setattr(os, "fdopen", fail_fdopen)
        patch.setattr(os, "close", observe_close)
        with pytest.raises(OSError if raw_failure else MemoryError) as caught:
            if caller == "read":
                api._read(pinned, ".run.json", 4096)
            else:
                with api._writer_lock(pinned, existing_only=True):
                    pytest.fail("constructor failure yielded")
        assert caught.value is (raw_error if raw_failure else primary)
        if raw_failure:
            assert raw_error.__context__ is primary
        assert primary.__context__ is None
        assert closed == acquired and len(acquired) == 1
        with pytest.raises(OSError) as descriptor_error:
            os.fstat(acquired[0])
        assert descriptor_error.value.errno == errno.EBADF


def test_open_failure_never_closes_an_unacquired_descriptor(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "store"
    path.mkdir(mode=0o700)
    closed = []
    with pin_directory(path, private=True) as pinned, monkeypatch.context() as patch:
        patch.setattr(os, "close", closed.append)
        with (
            pytest.raises(FileNotFoundError),
            streams._checkpoint_stream(pinned, "absent", os.O_RDONLY, "rb"),
        ):
            pytest.fail("missing record yielded")
        assert closed == []


@pytest.mark.parametrize("cancel", [False, True])
@pytest.mark.parametrize(
    "stream_failure,raw_failure", [(False, False), (True, False), (False, True), (True, True)]
)
def test_cleanup_preserves_full_error_graph_and_single_close_order(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    cancel: bool,
    stream_failure: bool,
    raw_failure: bool,
) -> None:
    path = tmp_path / "store"
    path.mkdir(mode=0o700)
    (path / "record").touch(mode=0o600)
    primary = KeyboardInterrupt() if cancel else LookupError("consumer sentinel")
    stream_error, raw_error = OSError("stream sentinel"), OSError("raw sentinel")
    explicit_cause = ValueError("original cause")
    primary.__cause__ = explicit_cause
    native_fdopen, native_close = os.fdopen, os.close
    events, acquired = [], []

    class FaultStream:
        def __init__(self, stream):
            self.stream = stream

        def __enter__(self):
            return self.stream

        def __exit__(self, *details):
            events.append("stream")
            self.stream.close()
            if stream_failure:
                raise stream_error

    def injected_fdopen(descriptor, mode, **kwargs):
        acquired.append(descriptor)
        return FaultStream(native_fdopen(descriptor, mode, **kwargs))

    def injected_close(descriptor):
        events.append(("raw", descriptor))
        native_close(descriptor)
        if raw_failure:
            raise raw_error

    with pin_directory(path, private=True) as pinned, monkeypatch.context() as patch:
        patch.setattr(os, "fdopen", injected_fdopen)
        patch.setattr(os, "close", injected_close)
        expected = raw_error if raw_failure else stream_error if stream_failure else primary
        with (
            pytest.raises(type(expected)) as caught,
            streams._checkpoint_stream(pinned, "record", os.O_RDONLY, "rb"),
        ):
            raise primary
        assert caught.value is expected
        if raw_failure:
            assert raw_error.__context__ is (stream_error if stream_failure else primary)
            assert raw_error.__cause__ is None and not raw_error.__suppress_context__
        if stream_failure:
            assert stream_error.__context__ is primary
            assert stream_error.__cause__ is None and not stream_error.__suppress_context__
        assert primary.__cause__ is explicit_cause and primary.__suppress_context__
        assert events == ["stream", ("raw", acquired[0])]


def test_failed_identity_check_invalidates_constructed_writer_before_stream_release(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "store"
    path.mkdir(mode=0o700)
    captured = []
    native_writer = api.CheckpointWriter

    def capture_writer(*args):
        writer = native_writer(*args)
        captured.append(writer)
        return writer

    with pin_directory(path, private=True) as pinned, api._writer_lock(pinned) as lock:
        monkeypatch.setattr(api, "CheckpointWriter", capture_writer)
        (path / ".writer.lock").unlink()
        (path / ".writer.lock").touch(mode=0o600)
        with (
            pytest.raises(api.CheckpointRefused, match="CHANGED"),
            api._writer_from_lock(pinned, lock, "opaque", 4096),
        ):
            pytest.fail("mismatched description yielded")
        assert len(captured) == 1 and not captured[0]._active
        assert not lock.closed


def test_actual_read_failure_closes_stream_before_original_raw_descriptor(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "store"
    path.mkdir(mode=0o700)
    (path / ".run.json").write_bytes(b"neutral opaque run-record bytes")
    (path / ".run.json").chmod(0o600)
    primary = OSError("technical read sentinel")
    native_fdopen, native_close = os.fdopen, os.close
    events, acquired = [], []

    class ReadFault:
        def __init__(self, stream):
            self.stream = stream

        def __enter__(self):
            return self

        def fileno(self):
            return self.stream.fileno()

        def read(self, count):
            assert count == 4097
            raise primary

        def __exit__(self, *details):
            events.append("stream")
            self.stream.close()

    def failing_read_stream(descriptor, mode, **kwargs):
        acquired.append(descriptor)
        assert mode == "rb" and kwargs == {"buffering": 0, "closefd": False}
        return ReadFault(native_fdopen(descriptor, mode, **kwargs))

    def close_original(descriptor):
        events.append(("raw", descriptor))
        native_close(descriptor)

    with pin_directory(path, private=True) as pinned, monkeypatch.context() as patch:
        patch.setattr(os, "fdopen", failing_read_stream)
        patch.setattr(os, "close", close_original)
        with pytest.raises(OSError) as caught:
            api._read(pinned, ".run.json", 4096)
        assert caught.value is primary and primary.__context__ is None
        assert len(acquired) == 1 and events == ["stream", ("raw", acquired[0])]
        with pytest.raises(OSError) as closed:
            os.fstat(acquired[0])
        assert closed.value.errno == errno.EBADF
