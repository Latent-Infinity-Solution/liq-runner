"""Atomic checkpoint behavior using nonfinancial bytes and real filesystem boundaries."""

import json
import os
import selectors
import stat
import subprocess
import sys
import tracemalloc
from pathlib import Path

import pytest

from liq.runner import checkpoints as api


@pytest.mark.parametrize("payload", [b"", b"\0opaque\nbytes\xff"])
def test_opaque_bytes_round_trip_when_published(tmp_path: Path, payload: bytes) -> None:
    with api.checkpoint_writer(tmp_path / "store", "run", 100_000) as writer:
        path = writer.publish(payload)
    assert api.read_checkpoint(path, "run", 100_000) == payload


def test_generations_append_when_writer_reopens(tmp_path: Path) -> None:
    with api.checkpoint_writer(tmp_path / "store", "run", 100_000) as writer:
        first = writer.publish(b"first")
    original = first.read_bytes()
    with api.checkpoint_writer(tmp_path / "store", "run", 100_000) as writer:
        second = writer.publish(b"second")
    assert first != second and first.read_bytes() == original
    assert api.read_checkpoint(second, "run", 100_000) == b"second"
    with pytest.raises(api.CheckpointRefused, match="CLOSED"):
        writer.publish(b"late")


@pytest.mark.parametrize("exit_mode", ["close", "kill", "pending"])
def test_writer_exclusion_and_release_when_owner_exits(tmp_path: Path, exit_mode: str) -> None:
    code = (
        "from pathlib import Path\nfrom liq.runner.checkpoints import checkpoint_writer\n"
        "import os, sys\n"
        "def before_link(*args, **kwargs):\n"
        " print('LOCKED', flush=True)\n sys.stdin.read(1)\n"
        "with checkpoint_writer(Path(sys.argv[1]), 'run', 100000) as writer:\n"
        " if sys.argv[2] == 'pending':\n"
        "  os.link = before_link\n  writer.publish(b'unpublished')\n"
        " else:\n  before_link()\n"
    )
    with subprocess.Popen(
        [sys.executable, "-c", code, str(tmp_path / "store"), exit_mode],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        text=True,
    ) as child:
        assert child.stdout is not None and child.stdin is not None
        with selectors.DefaultSelector() as ready:
            ready.register(child.stdout, selectors.EVENT_READ)
            assert ready.select(10), "child did not acquire the lock"
        assert child.stdout.readline().strip() == "LOCKED"
        with (
            pytest.raises(api.CheckpointRefused, match="BUSY"),
            api.checkpoint_writer(tmp_path / "store", "run", 100_000),
        ):
            pytest.fail("second writer admitted")
        if exit_mode != "close":
            child.kill()
        else:
            child.stdin.write("x")
            child.stdin.flush()
        child.wait(timeout=10)
    if exit_mode == "pending":
        pending = list((tmp_path / "store").glob(".pending-*"))
        assert len(pending) == 1 and not list((tmp_path / "store").glob("checkpoint-*"))
        with pytest.raises(api.CheckpointRefused, match="FORMAT"):
            api.read_checkpoint(pending[0], "run", 100_000)
    with api.checkpoint_writer(tmp_path / "store", "run", 100_000) as writer:
        path = writer.publish(b"after owner")
    assert api.read_checkpoint(path, "run", 100_000) == b"after owner"


def test_foreign_run_is_refused_when_store_already_bound(tmp_path: Path) -> None:
    with api.checkpoint_writer(tmp_path / "store", "run", 100_000) as writer:
        path = writer.publish(b"original")
    before = {p.name: p.read_bytes() for p in path.parent.iterdir()}
    with (
        pytest.raises(api.CheckpointRefused, match="RUN"),
        api.checkpoint_writer(path.parent, "another", 100_000),
    ):
        pytest.fail("foreign writer admitted")
    assert {p.name: p.read_bytes() for p in path.parent.iterdir()} == before
    with pytest.raises(api.CheckpointRefused, match="RUN"):
        api.read_checkpoint(path, "another", 100_000)


@pytest.mark.parametrize(
    "key,value,reason",
    [
        ("version", 2, "VERSION"),
        ("version", True, "VERSION"),
        ("run_id", "other", "RUN"),
        ("generation", 2, "FORMAT"),
        ("generation", True, "FORMAT"),
        ("size", 20, "FORMAT"),
        ("size", True, "FORMAT"),
        ("sha256", "0" * 64, "CHECKSUM"),
        ("unexpected", 1, "FORMAT"),
    ],
)
def test_corrupt_envelope_is_refused_when_read(
    tmp_path: Path,
    key: str,
    value: str | int,
    reason: str,
) -> None:
    with api.checkpoint_writer(tmp_path / "store", "run", 100_000) as writer:
        path = writer.publish(b"opaque")
    magic, header, payload = path.read_bytes().split(b"\n", 2)
    fields = json.loads(header)
    fields[key] = value
    path.write_bytes(magic + b"\n" + json.dumps(fields).encode() + b"\n" + payload)
    with pytest.raises(api.CheckpointRefused, match=reason):
        api.read_checkpoint(path, "run", 100_000)


@pytest.mark.parametrize(
    "frame",
    [
        b"bad",
        b"LIQCHK\n{}\n",
        b"LIQCHK\n[1]\n",
        b"LIQCHK\n\xff\n",
        b"LIQCHK\n{",
        b"LIQCHK\n" + b"x" * 4097 + b"\n",
    ],
)
def test_malformed_envelope_is_refused_when_read(tmp_path: Path, frame: bytes) -> None:
    with api.checkpoint_writer(tmp_path / "store", "run", 100_000) as writer:
        path = writer.publish(b"opaque")
    path.write_bytes(frame)
    with pytest.raises(api.CheckpointRefused, match="FORMAT"):
        api.read_checkpoint(path, "run", 100_000)


def test_budget_counts_all_generations_and_pending_bytes(tmp_path: Path) -> None:
    with api.checkpoint_writer(tmp_path / "store", "run", 100_000) as writer:
        first = writer.publish(b"x")
    pending = first.parent / (".pending-" + "a" * 32)
    pending.write_bytes(b"uncommitted")
    pending.chmod(0o600)
    used = sum(p.stat().st_size for p in first.parent.iterdir())
    envelope = first.stat().st_size
    with api.checkpoint_writer(first.parent, "run", used + envelope) as writer:
        writer.publish(b"x")
        with pytest.raises(api.CheckpointRefused, match="BUDGET"):
            writer.publish(b"x")
    assert pending.read_bytes() == b"uncommitted"
    with pytest.raises(api.CheckpointRefused, match="FORMAT"):
        api.read_checkpoint(pending, "run", 100_000)
    with pytest.raises(api.CheckpointRefused, match="BUDGET"):
        api.read_checkpoint(first, "run", envelope - 1)


@pytest.mark.parametrize("budget", [0, -1, True, 1.5])
def test_invalid_budget_is_refused_before_directory_creation(tmp_path: Path, budget: int) -> None:
    with (
        pytest.raises(api.CheckpointRefused, match="BUDGET"),
        api.checkpoint_writer(tmp_path / "store", "run", budget),
    ):
        pytest.fail("invalid budget admitted")
    assert not (tmp_path / "store").exists()


@pytest.mark.parametrize("boundary", ["file_sync", "link", "directory_sync"])
def test_publication_failure_is_loud_and_never_partial(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    boundary: str,
) -> None:
    with api.checkpoint_writer(tmp_path / "store", "run", 100_000) as writer:
        first = writer.publish(b"original")
        original = first.read_bytes()
        fsync, link = os.fsync, os.link

        def fail_sync(descriptor: int) -> None:
            directory = stat.S_ISDIR(os.fstat(descriptor).st_mode)
            if (directory and boundary == "directory_sync") or (
                not directory and boundary == "file_sync"
            ):
                raise OSError("injected sync failure")
            fsync(descriptor)

        def fail_link(*args, **kwargs) -> None:
            raise OSError("injected link failure")

        with monkeypatch.context() as patch:
            patch.setattr(os, "link", fail_link if boundary == "link" else link)
            patch.setattr(os, "fsync", fail_sync)
            with pytest.raises(OSError):
                writer.publish(b"new")
        generations = sorted(first.parent.glob("checkpoint-*.bin"))
        assert first.read_bytes() == original
        assert len(generations) == (2 if boundary == "directory_sync" else 1)
        if boundary == "directory_sync":
            assert api.read_checkpoint(generations[-1], "run", 100_000) == b"new"


@pytest.mark.parametrize("entry", ["unknown", "symlink", "directory"])
def test_unsafe_existing_store_is_refused_without_repair(tmp_path: Path, entry: str) -> None:
    store = tmp_path / "store"
    store.mkdir(mode=0o700)
    target = store / ("unknown" if entry == "unknown" else "checkpoint-1.bin")
    if entry == "symlink":
        target.symlink_to(tmp_path / "elsewhere")
    elif entry == "directory":
        target.mkdir()
    else:
        target.write_bytes(b"preserve")
        target.chmod(0o600)
    with (
        pytest.raises((api.CheckpointRefused, PermissionError)),
        api.checkpoint_writer(store, "run", 100_000),
    ):
        pytest.fail("unsafe store admitted")
    assert list(store.iterdir()) == [target]


def test_private_modes_are_refused_instead_of_repaired(tmp_path: Path) -> None:
    store = tmp_path / "store"
    store.mkdir(mode=0o755)
    with pytest.raises(PermissionError), api.checkpoint_writer(store, "run", 100_000):
        pytest.fail("public store admitted")
    assert stat.S_IMODE(store.stat().st_mode) == 0o755


def test_changed_store_identity_refuses_the_next_publication(tmp_path: Path) -> None:
    store = tmp_path / "store"
    with pytest.raises(PermissionError), api.checkpoint_writer(store, "run", 100_000) as writer:
        store.rename(tmp_path / "saved")
        store.mkdir(mode=0o700)
        writer.publish(b"must not escape")
    assert list(store.iterdir()) == []


def test_replaced_writer_lock_refuses_the_next_publication(tmp_path: Path) -> None:
    store = tmp_path / "store"
    with api.checkpoint_writer(store, "run", 100_000) as writer:
        replacement = tmp_path / "replacement"
        replacement.write_bytes(b"")
        replacement.chmod(0o600)
        replacement.replace(store / ".writer.lock")
        with pytest.raises(api.CheckpointRefused, match="CHANGED"):
            writer.publish(b"not under the held lock")


@pytest.mark.parametrize(
    "case,reason",
    [
        ("empty_run", "RUN"),
        ("huge_run", "FORMAT"),
        ("escaped_run", "FORMAT"),
        ("tiny_budget", "BUDGET"),
        ("lock_bytes", "FORMAT"),
        ("missing_run", "RUN"),
        ("identity_payload", "FORMAT"),
        ("large_payload", "BUDGET"),
        ("empty_reader", "RUN"),
    ],
)
def test_invalid_state_is_refused(tmp_path: Path, case: str, reason: str) -> None:
    store = tmp_path / "store"
    if case in {"lock_bytes", "missing_run", "identity_payload"}:
        with api.checkpoint_writer(store, "run", 100_000) as writer:
            path = writer.publish(b"x")
        if case == "lock_bytes":
            (store / ".writer.lock").write_bytes(b"invalid")
        elif case == "missing_run":
            (store / ".run.json").unlink()
        else:
            fields = json.loads(path.read_bytes().split(b"\n", 2)[1])
            fields["generation"] = 0
            (store / ".run.json").write_bytes(b"LIQCHK\n" + json.dumps(fields).encode() + b"\nx")
    if case == "empty_reader":
        store.mkdir(mode=0o700)
    run = "" if case == "empty_run" else "x" * 5000 if case == "huge_run" else "run"
    if case == "escaped_run":
        run = "\U0010ffff" * 400
    with pytest.raises(api.CheckpointRefused, match=reason):
        if case == "empty_reader":
            api.read_checkpoint(store / "checkpoint-1.bin", run, 100_000)
        else:
            with api.checkpoint_writer(
                store, run, 1 if case == "tiny_budget" else 100_000
            ) as writer:
                writer.publish(b"x" * 100_001 if case == "large_payload" else b"x")


@pytest.mark.parametrize("payload", [bytearray(), 1, None])
def test_nonbytes_payload_is_refused(tmp_path: Path, payload: bytes) -> None:
    with (
        api.checkpoint_writer(tmp_path / "store", "run", 100_000) as writer,
        pytest.raises(api.CheckpointRefused, match="FORMAT"),
    ):
        writer.publish(payload)


def test_oversized_run_identity_is_refused_before_metadata_encoding(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def forbidden_encoding(*args, **kwargs):
        pytest.fail("oversized run identity reached metadata encoding")

    monkeypatch.setattr(json, "dumps", forbidden_encoding)
    with (
        pytest.raises(api.CheckpointRefused, match="FORMAT"),
        api.checkpoint_writer(tmp_path / "store", "x" * 4097, 100_000),
    ):
        pytest.fail("oversized run identity admitted")
    assert not (tmp_path / "store").exists()


def test_empty_crash_remnants_do_not_accumulate_in_memory(tmp_path: Path) -> None:
    store = tmp_path / "store"
    with api.checkpoint_writer(store, "run", 1000):
        pass
    for index in range(2000):
        with os.fdopen(
            os.open(store / f".pending-{index:032x}", os.O_CREAT | os.O_EXCL, 0o600), "wb"
        ):
            pass
    tracemalloc.start()
    try:
        with api.checkpoint_writer(store, "run", 1000):
            _, peak = tracemalloc.get_traced_memory()
        assert peak < 128 * 1024
    finally:
        tracemalloc.stop()


@pytest.mark.parametrize("race", ["grow", "mutate"])
def test_descriptor_read_refuses_files_changed_during_read(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, race: str
) -> None:
    with api.checkpoint_writer(tmp_path / "store", "run", 100_000) as writer:
        path = writer.publish(b"opaque")
    opened, fstat = os.open, os.fstat
    inode, calls = path.stat().st_ino, 0

    def raced_open(name, *args, **kwargs):
        if name == path.name and race == "grow":
            with path.open("ab") as stream:
                stream.write(b"x" * 100_001)
        return opened(name, *args, **kwargs)

    def raced_stat(descriptor):
        nonlocal calls
        info = fstat(descriptor)
        if info.st_ino == inode:
            calls += 1
            if race == "mutate" and calls == 2:
                with path.open("ab") as stream:
                    stream.write(b"changed")
                info = fstat(descriptor)
        return info

    monkeypatch.setattr(os, "open", raced_open)
    monkeypatch.setattr(os, "fstat", raced_stat)
    with pytest.raises(api.CheckpointRefused, match="BUDGET" if race == "grow" else "CHANGED"):
        api.read_checkpoint(path, "run", 100_000)
