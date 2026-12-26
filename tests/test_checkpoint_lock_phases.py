"""Run-independent exclusion on real neutral checkpoint directories."""

import os
from pathlib import Path

import pytest

from liq.runner import checkpoints as api
from liq.runner.pinned_directory import pin_directory


def test_existing_only_lock_refuses_missing_lock_without_creating_a_record(tmp_path: Path) -> None:
    # Given an already claimed private directory without a lock or run identity.
    store = tmp_path / "store"
    store.mkdir(mode=0o700)
    # When existing-only exclusion is requested before a run ID is known.
    with (
        pin_directory(store, private=True) as pinned,
        pytest.raises(FileNotFoundError),
        api._writer_lock(pinned, existing_only=True),
    ):
        pytest.fail("missing existing lock was admitted")
    # Then no lock, run identity or other record was created.
    assert list(store.iterdir()) == []


def test_early_lock_excludes_another_owner_without_binding_a_run(tmp_path: Path) -> None:
    # Given a fresh private directory and no run/configuration object.
    store = tmp_path / "store"
    store.mkdir(mode=0o700)
    with pin_directory(store, private=True) as pinned:
        # When one run-independent description owns the lock.
        with api._writer_lock(pinned) as lock:
            assert not lock.closed
            assert {item.name for item in store.iterdir()} == {".writer.lock"}
            with (
                pytest.raises(api.CheckpointRefused, match="BUSY"),
                api._writer_lock(pinned, existing_only=True),
            ):
                pytest.fail("a second description acquired the retained exclusion")
        # Then lexical exit closes that description and releases the exclusion.
        assert lock.closed
        with api._writer_lock(pinned, existing_only=True):
            pass


def test_binding_uses_the_retained_description_and_invalidates_before_release(
    tmp_path: Path,
) -> None:
    # Given the actual early lock and the exact preexisting empty run frame.
    store = tmp_path / "store"
    store.mkdir(mode=0o700)
    with pin_directory(store, private=True) as pinned, api._writer_lock(pinned) as lock:
        descriptor = lock.fileno()
        pinned.publish(".run.json", api._frame("opaque", 0, b""))
        # When binding consumes that exact retained description.
        with api._writer_from_lock(pinned, lock, "opaque", 100_000) as writer:
            assert os.fstat(descriptor).st_ino == (store / ".writer.lock").stat().st_ino
            published = writer.publish(b"neutral opaque bytes")
        # Then writer use ends while the original lock is still held.
        assert not lock.closed
        with pytest.raises(api.CheckpointRefused, match="CLOSED"):
            writer.publish(b"late")
        assert published.name == "checkpoint-1.bin"
