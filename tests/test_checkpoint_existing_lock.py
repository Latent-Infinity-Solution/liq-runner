"""Additional neutral existing-lock and retained-description contracts."""

import errno
import fcntl
import os
import sys
from pathlib import Path

import pytest

from liq.runner import checkpoints as api
from liq.runner.pinned_directory import pin_directory


@pytest.mark.parametrize("invalid", ["nonempty", "mode", "directory", "symlink"])
def test_existing_lock_refuses_invalid_named_metadata_without_repair(
    tmp_path: Path, invalid: str
) -> None:
    store = tmp_path / "store"
    store.mkdir(mode=0o700)
    lock = store / ".writer.lock"
    if invalid == "directory":
        lock.mkdir(mode=0o700)
    elif invalid == "symlink":
        target = tmp_path / "target"
        target.touch(mode=0o600)
        lock.symlink_to(target)
    else:
        lock.write_bytes(b"x" if invalid == "nonempty" else b"")
        lock.chmod(0o644 if invalid == "mode" else 0o600)
    before = lock.lstat()
    with (
        pin_directory(store, private=True) as pinned,
        pytest.raises(api.CheckpointRefused),
        api._writer_lock(pinned, existing_only=True),
    ):
        pytest.fail("invalid named lock was admitted")
    assert lock.lstat() == before
    assert not (store / ".run.json").exists()


def test_binding_opens_and_flocks_only_the_original_early_description(tmp_path: Path) -> None:
    opened, locked, observing = [], [], [True]

    def observe(event, arguments):
        if observing[0] and event == "open" and arguments[0] == ".writer.lock":
            opened.append(arguments[2])
        if observing[0] and event == "fcntl.flock":
            locked.append((arguments[0], arguments[1]))

    sys.addaudithook(observe)
    store = tmp_path / "store"
    store.mkdir(mode=0o700)
    try:
        with pin_directory(store, private=True) as pinned, api._writer_lock(pinned) as lock:
            pinned.publish(".run.json", api._frame("opaque", 0, b""))
            original_fd = lock.fileno()
            with api._writer_from_lock(pinned, lock, "opaque", 100_000) as writer:
                published = writer.publish(b"opaque")
            assert not lock.closed and not writer._active
            assert published.name == "checkpoint-1.bin"
        assert len(opened) == 1
        assert locked == [(original_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)]
    finally:
        observing[0] = False


def test_consumer_cancellation_invalidates_writer_before_original_stream_closes(
    tmp_path: Path,
) -> None:
    store = tmp_path / "store"
    store.mkdir(mode=0o700)
    cancellation = KeyboardInterrupt()
    with pin_directory(store, private=True) as pinned:
        with api._writer_lock(pinned) as lock:
            pinned.publish(".run.json", api._frame("opaque", 0, b""))
            with (
                pytest.raises(KeyboardInterrupt) as caught,
                api._writer_from_lock(pinned, lock, "opaque", 100_000) as writer,
            ):
                raise cancellation
            assert caught.value is cancellation
            assert not writer._active and not lock.closed
        assert lock.closed


def test_existing_lock_refuses_replacement_between_stat_and_open(tmp_path: Path) -> None:
    store = tmp_path / "store"
    store.mkdir(mode=0o700)
    (store / ".writer.lock").touch(mode=0o600)
    replacement = tmp_path / "replacement"
    replacement.touch(mode=0o600)
    armed = [True]

    def replace_at_open(event, arguments):
        if armed[0] and event == "open" and arguments[0] == ".writer.lock":
            armed[0] = False
            replacement.replace(store / ".writer.lock")

    sys.addaudithook(replace_at_open)
    try:
        with (
            pin_directory(store, private=True) as pinned,
            pytest.raises(api.CheckpointRefused, match="CHANGED"),
            api._writer_lock(pinned, existing_only=True),
        ):
            pytest.fail("a different description was admitted")
    finally:
        armed[0] = False


def test_failed_fdopen_must_not_leave_a_raw_lock_descriptor_owned(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Prospective distinguishing RED for the inherited gap; not yet released to run."""
    store = tmp_path / "store"
    store.mkdir(mode=0o700)
    (store / ".writer.lock").touch(mode=0o600)
    acquired = []
    primary = MemoryError()

    def fail_before_stream(descriptor, *args, **kwargs):
        acquired.append(descriptor)
        raise primary

    with pin_directory(store, private=True) as pinned:
        monkeypatch.setattr(os, "fdopen", fail_before_stream)
        try:
            with (
                pytest.raises(MemoryError) as caught,
                api._writer_lock(pinned, existing_only=True),
            ):
                pytest.fail("failed stream construction yielded")
            assert caught.value is primary
            with pytest.raises(OSError) as closed:
                os.fstat(acquired[0])
            assert closed.value.errno == errno.EBADF
        finally:
            if acquired:
                try:
                    os.fstat(acquired[0])
                except OSError as error:
                    assert error.errno == errno.EBADF
                else:
                    os.close(acquired[0])
