import os
import stat
from collections.abc import Generator
from contextlib import contextmanager
from dataclasses import dataclass

from .checkpoint_frame import (
    HEADER_LIMIT,
    MAGIC,
    ExpectedFrame,
    FrameIdentity,
    _expected,
    inspect_frame,
    require,
)
from .pinned_directory import PinnedDirectory


@dataclass(frozen=True, slots=True)
class GenerationRead:
    frame: FrameIdentity
    state: tuple[int, ...]


def _state(info: os.stat_result) -> tuple[int, ...]:
    return (
        info.st_dev,
        info.st_ino,
        info.st_mode,
        info.st_uid,
        info.st_nlink,
        info.st_size,
        info.st_mtime_ns,
        info.st_ctime_ns,
    )


def acquire_live_generation(directory: PinnedDirectory, expected: ExpectedFrame) -> GenerationRead:
    with borrowed_live_generation(directory, expected) as acquired:
        return acquired


@contextmanager
def borrowed_live_generation(
    directory: PinnedDirectory, expected: ExpectedFrame
) -> Generator[GenerationRead]:
    require(type(directory) is PinnedDirectory and type(expected) is ExpectedFrame, "CUSTODY_TYPE")
    _expected(expected)
    directory.check()
    descriptor = os.open(
        expected.name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=directory._descriptor
    )
    stream = primary = None
    try:
        before = os.fstat(descriptor)
        require(
            stat.S_ISREG(before.st_mode)
            and stat.S_IMODE(before.st_mode) == 0o600
            and before.st_uid == os.geteuid()
            and before.st_nlink == 1,
            "PRIVATE_GENERATION",
        )
        require(
            before.st_size <= expected.maximum_payload_bytes + HEADER_LIMIT + len(MAGIC) + 1,
            "FRAME_BOUND",
        )
        named = os.stat(expected.name, dir_fd=directory._descriptor, follow_symlinks=False)
        require(_state(named) == _state(before), "GENERATION_CHANGED")
        stream = os.fdopen(descriptor, "rb", buffering=0, closefd=False)
        identity = inspect_frame(stream, expected)
        after = os.fstat(descriptor)
        named = os.stat(expected.name, dir_fd=directory._descriptor, follow_symlinks=False)
        directory.check()
        require(
            _state(before) == _state(after) == _state(named)
            and identity.frame_bytes == before.st_size,
            "GENERATION_CHANGED",
        )
        yield GenerationRead(identity, _state(before))
        directory.check()
        require(
            _state(before)
            == _state(os.fstat(descriptor))
            == _state(os.stat(expected.name, dir_fd=directory._descriptor, follow_symlinks=False)),
            "GENERATION_CHANGED",
        )
    except BaseException as error:
        primary = error
        raise
    finally:
        failures = []
        if stream is not None:
            try:
                stream.close()
            except BaseException as error:
                failures.append(error)
        try:
            os.close(descriptor)
        except BaseException as error:
            failures.append(error)
        if failures:
            if primary is not None:
                failures.insert(0, primary)
            if len(failures) == 1:
                raise failures[0]
            raise BaseExceptionGroup("checkpoint frame cleanup failed", failures) from None
