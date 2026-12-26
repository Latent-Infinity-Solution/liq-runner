"""Non-transferring raw descriptor ownership for private checkpoint records."""

import os
from collections.abc import Generator
from contextlib import contextmanager
from typing import BinaryIO, Literal, assert_never

from liq.runner.pinned_directory import PinnedDirectory


@contextmanager
def _checkpoint_stream(
    directory: PinnedDirectory, name: str, flags: int, mode: Literal["rb", "r+b"]
) -> Generator[BinaryIO]:
    """Close the unbuffered stream before closing its one original raw descriptor."""
    descriptor = None
    try:
        match mode:
            case "rb":
                descriptor = os.open(name, flags, dir_fd=directory._descriptor)
            case "r+b":
                descriptor = os.open(name, flags, 0o600, dir_fd=directory._descriptor)
            case unreachable:
                assert_never(unreachable)
        with os.fdopen(descriptor, mode, buffering=0, closefd=False) as stream:
            yield stream
    finally:
        if descriptor is not None:
            os.close(descriptor)
