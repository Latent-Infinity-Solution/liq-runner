"""Private, bounded, append-only publication of opaque checkpoint bytes."""

import fcntl
import hashlib
import json
import os
import re
import stat
from collections.abc import Generator, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import BinaryIO, Final, Literal

from liq.runner._checkpoint_stream import _checkpoint_stream
from liq.runner.pinned_directory import PinnedDirectory, pin_directory
from liq.runner.pinned_file import FileState

from ._checkpoint_frame_header import frame_header

_MAGIC: Final = b"LIQCHK\n"
_HEADER_LIMIT: Final = 4096
_RUN: Final = ".run.json"
_LOCK: Final = ".writer.lock"
_GENERATION: Final = re.compile(r"checkpoint-([1-9][0-9]*)\.bin")
_PENDING: Final = re.compile(r"\.pending-[0-9a-f]{32}")
Reason = Literal[
    "BUDGET", "RUN", "FORMAT", "VERSION", "CHECKSUM", "POLICY", "CHANGED", "BUSY", "CLOSED"
]


class CheckpointRefused(ValueError):
    """A category-only storage refusal, without opaque payload details."""

    def __init__(self, reason: Reason) -> None:
        self.reason = reason
        super().__init__(reason)


@dataclass(frozen=True, slots=True)
class _Entry:
    name: str
    size: int
    generation: int


@dataclass(frozen=True, slots=True)
class _Inventory:
    size: int
    generation: int
    bound: bool


def _limits(run_id: str, budget: int) -> None:
    if type(run_id) is not str or not run_id:
        raise CheckpointRefused("RUN")
    if len(run_id) > _HEADER_LIMIT:
        raise CheckpointRefused("FORMAT")
    if type(budget) is not int or budget <= 0:
        raise CheckpointRefused("BUDGET")


def _private_file(info: os.stat_result) -> None:
    if (
        not stat.S_ISREG(info.st_mode)
        or info.st_uid != os.geteuid()
        or stat.S_IMODE(info.st_mode) != 0o600
    ):
        raise CheckpointRefused("POLICY")


def _entries(directory: PinnedDirectory) -> Iterator[_Entry]:
    directory.check()
    with os.scandir(directory._descriptor) as entries:
        for entry in entries:
            matched = _GENERATION.fullmatch(entry.name)
            if (
                entry.name not in {_RUN, _LOCK}
                and matched is None
                and _PENDING.fullmatch(entry.name) is None
            ):
                raise CheckpointRefused("FORMAT")
            info = entry.stat(follow_symlinks=False)
            _private_file(info)
            if entry.name == _LOCK and info.st_size != 0:
                raise CheckpointRefused("FORMAT")
            yield _Entry(entry.name, info.st_size, int(matched[1]) if matched else 0)
    directory.check()


def _read(directory: PinnedDirectory, name: str, budget: int) -> bytes:
    directory.check()
    # Unbuffered: 3.14's 128 KiB default buffer would exceed small budgets; the
    # length check below refuses a short read.
    with _checkpoint_stream(
        directory, name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, "rb"
    ) as stream:
        info = os.fstat(stream.fileno())
        _private_file(info)
        before = FileState.from_stat(info)
        if before.size > budget:
            raise CheckpointRefused("BUDGET")
        payload = stream.read(budget + 1)
        after = FileState.from_stat(os.fstat(stream.fileno()))
        named = FileState.from_stat(
            os.stat(name, dir_fd=directory._descriptor, follow_symlinks=False)
        )
        if before != after or before != named or len(payload) != before.size:
            raise CheckpointRefused("CHANGED")
    directory.check()
    return payload


def _frame(run_id: str, generation: int, payload: bytes) -> bytes:
    header = frame_header(run_id, generation, len(payload), hashlib.sha256(payload).hexdigest())
    if len(header) > _HEADER_LIMIT:
        raise CheckpointRefused("FORMAT")
    return _MAGIC + header + b"\n" + payload


def _decode(frame: bytes, run_id: str, generation: int) -> bytes:
    if not frame.startswith(_MAGIC):
        raise CheckpointRefused("FORMAT")
    header, separator, payload = frame[len(_MAGIC) :].partition(b"\n")
    if not separator or len(header) > _HEADER_LIMIT:
        raise CheckpointRefused("FORMAT")
    try:
        fields = json.loads(header.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError):
        raise CheckpointRefused("FORMAT") from None
    if type(fields) is not dict or set(fields) != {
        "version",
        "run_id",
        "generation",
        "size",
        "sha256",
    }:
        raise CheckpointRefused("FORMAT")
    if type(fields["version"]) is not int or fields["version"] != 1:
        raise CheckpointRefused("VERSION")
    if fields["run_id"] != run_id:
        raise CheckpointRefused("RUN")
    if type(fields["generation"]) is not int or fields["generation"] != generation:
        raise CheckpointRefused("FORMAT")
    if type(fields["size"]) is not int or fields["size"] != len(payload):
        raise CheckpointRefused("FORMAT")
    if fields["sha256"] != hashlib.sha256(payload).hexdigest():
        raise CheckpointRefused("CHECKSUM")
    return payload


def _bound_run(directory: PinnedDirectory, run_id: str, budget: int) -> _Inventory:
    size, generation, bound, unbound = 0, 0, False, False
    for entry in _entries(directory):
        size += entry.size
        generation = max(generation, entry.generation)
        bound |= entry.name == _RUN
        unbound |= entry.name != _LOCK
    if size > budget:
        raise CheckpointRefused("BUDGET")
    if bound:
        if (
            _decode(_read(directory, _RUN, min(budget, _HEADER_LIMIT + len(_MAGIC) + 1)), run_id, 0)
            != b""
        ):
            raise CheckpointRefused("FORMAT")
    elif unbound:
        raise CheckpointRefused("RUN")
    return _Inventory(size, generation, bound)


class CheckpointWriter:
    """A scoped single writer; mutable only to invalidate it when its context closes."""

    def __init__(self, directory: PinnedDirectory, run_id: str, budget: int) -> None:
        self._directory = directory
        self._run_id = run_id
        self._budget = budget
        self._active = True
        self._lock_state = FileState.from_stat(
            os.stat(_LOCK, dir_fd=directory._descriptor, follow_symlinks=False)
        )

    def publish(self, payload: bytes) -> Path:
        """Publish the next complete generation, or raise without acknowledging it."""
        if not self._active:
            raise CheckpointRefused("CLOSED")
        if type(payload) is not bytes:
            raise CheckpointRefused("FORMAT")
        self._directory.check()
        if self._lock_state != FileState.from_stat(
            os.stat(_LOCK, dir_fd=self._directory._descriptor, follow_symlinks=False)
        ):
            raise CheckpointRefused("CHANGED")
        if len(payload) > self._budget:
            raise CheckpointRefused("BUDGET")
        entries = _bound_run(self._directory, self._run_id, self._budget)
        generation = entries.generation + 1
        frame = _frame(self._run_id, generation, payload)
        if entries.size + len(frame) > self._budget:
            raise CheckpointRefused("BUDGET")
        name = f"checkpoint-{generation}.bin"
        self._directory.publish(name, frame)
        return self._directory.path / name


@contextmanager
def _writer_lock(pinned: PinnedDirectory, *, existing_only: bool = False) -> Generator[BinaryIO]:
    """Own the one existing lock description without requiring a run identity."""
    flags = os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW | os.O_NONBLOCK
    if existing_only:
        pinned.check()
        before = os.stat(_LOCK, dir_fd=pinned._descriptor, follow_symlinks=False)
        _private_file(before)
        if before.st_size != 0:
            raise CheckpointRefused("FORMAT")
        state = FileState.from_stat(before)
        flags &= ~os.O_CREAT
    # Only fileno() is used; unbuffered avoids 3.14's 128 KiB default buffer.
    with _checkpoint_stream(pinned, _LOCK, flags, "r+b") as lock:
        _private_file(os.fstat(lock.fileno()))
        if existing_only and state != FileState.from_stat(os.fstat(lock.fileno())):
            raise CheckpointRefused("CHANGED")
        try:
            fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise CheckpointRefused("BUSY") from None
        try:
            yield lock
        finally:
            if existing_only:
                pinned.check()


@contextmanager
def _writer_from_lock(
    pinned: PinnedDirectory, lock: BinaryIO, run_id: str, byte_budget: int
) -> Generator[CheckpointWriter]:
    """Bind an already validated store to its same retained lock description."""
    writer = CheckpointWriter(pinned, run_id, byte_budget)
    try:
        if writer._lock_state != FileState.from_stat(os.fstat(lock.fileno())):
            raise CheckpointRefused("CHANGED")
        yield writer
    finally:
        writer._active = False


@contextmanager
def checkpoint_writer(
    directory: Path, run_id: str, byte_budget: int
) -> Generator[CheckpointWriter]:
    """Hold a nonblocking POSIX writer lock for one private, immutable run identity."""
    _limits(run_id, byte_budget)
    with pin_directory(directory, create=not directory.exists(), private=True) as pinned:
        _bound_run(pinned, run_id, byte_budget)
        with _writer_lock(pinned) as lock:
            entries = _bound_run(pinned, run_id, byte_budget)
            if not entries.bound:
                identity = _frame(run_id, 0, b"")
                if entries.size + len(identity) > byte_budget:
                    raise CheckpointRefused("BUDGET")
                pinned.publish(_RUN, identity)
            with _writer_from_lock(pinned, lock, run_id, byte_budget) as writer:
                yield writer


def read_checkpoint(path: Path, run_id: str, byte_budget: int) -> bytes:
    """Return bounded opaque bytes only after format, run, length and checksum validation."""
    _limits(run_id, byte_budget)
    matched = _GENERATION.fullmatch(path.name)
    if matched is None:
        raise CheckpointRefused("FORMAT")
    with pin_directory(path.parent, private=True) as pinned:
        entries = _bound_run(pinned, run_id, byte_budget)
        if not entries.bound:
            raise CheckpointRefused("RUN")
        return _decode(_read(pinned, path.name, byte_budget), run_id, int(matched[1]))
