import os
from collections.abc import Iterator
from pathlib import Path

import pytest

from liq.runner import checkpoint_frame_custody as custody
from liq.runner.checkpoint_frame import ExpectedFrame, FrameRefused
from liq.runner.checkpoints import _frame
from liq.runner.pinned_directory import PinnedDirectory, pin_directory

PAYLOAD = b"neutral payload"
EXPECTED = ExpectedFrame("run", "checkpoint-1.bin", 64)


@pytest.fixture
def pinned(tmp_path: Path) -> Iterator[tuple[PinnedDirectory, Path]]:
    root = tmp_path.resolve() / "store"
    root.mkdir()
    with pin_directory(root) as directory:
        yield directory, root


def _write(root: Path, mode: int = 0o600, data: bytes | None = None) -> Path:
    path = root / EXPECTED.name
    path.write_bytes(_frame("run", 1, PAYLOAD) if data is None else data)
    path.chmod(mode)
    return path


def _reason(directory: PinnedDirectory, expected: ExpectedFrame = EXPECTED) -> str:
    with pytest.raises(FrameRefused) as raised:
        custody.acquire_live_generation(directory, expected)
    return raised.value.reason


def test_private_generation_is_acquired(pinned: tuple[PinnedDirectory, Path]) -> None:
    directory, root = pinned
    _write(root)
    read = custody.acquire_live_generation(directory, EXPECTED)
    assert read.frame.generation == 1
    assert read.frame.payload_bytes == len(PAYLOAD)


def test_wrong_argument_types_are_refused(pinned: tuple[PinnedDirectory, Path]) -> None:
    directory, root = pinned
    _write(root)
    with pytest.raises(FrameRefused) as raised:
        custody.acquire_live_generation(root, EXPECTED)  # ty: ignore[invalid-argument-type]
    assert raised.value.reason == "CUSTODY_TYPE"
    with pytest.raises(FrameRefused):
        custody.acquire_live_generation(directory, "checkpoint-1.bin")  # ty: ignore[invalid-argument-type]


def test_group_readable_generation_is_refused(pinned: tuple[PinnedDirectory, Path]) -> None:
    directory, root = pinned
    _write(root, 0o640)
    assert _reason(directory) == "PRIVATE_GENERATION"


def test_hard_linked_generation_is_refused(pinned: tuple[PinnedDirectory, Path]) -> None:
    directory, root = pinned
    os.link(_write(root), root / "alias")
    assert _reason(directory) == "PRIVATE_GENERATION"


def test_oversize_generation_is_refused_before_reading(
    pinned: tuple[PinnedDirectory, Path],
) -> None:
    directory, root = pinned
    _write(root, data=_frame("run", 1, b"x" * 5000))
    assert _reason(directory, ExpectedFrame("run", EXPECTED.name, 1)) == "FRAME_BOUND"


def test_symlinked_generation_is_not_followed(pinned: tuple[PinnedDirectory, Path]) -> None:
    directory, root = pinned
    target = root / "elsewhere"
    target.write_bytes(_frame("run", 1, PAYLOAD))
    (root / EXPECTED.name).symlink_to(target)
    with pytest.raises(OSError):
        custody.acquire_live_generation(directory, EXPECTED)


def test_mutation_while_borrowed_is_refused_on_release(
    pinned: tuple[PinnedDirectory, Path],
) -> None:
    directory, root = pinned
    path = _write(root)
    with (
        pytest.raises(FrameRefused) as raised,
        custody.borrowed_live_generation(directory, EXPECTED),
    ):
        os.utime(path, ns=(1, 1))
    assert raised.value.reason == "GENERATION_CHANGED"


def test_replaced_generation_while_borrowed_is_refused(
    pinned: tuple[PinnedDirectory, Path],
) -> None:
    directory, root = pinned
    path = _write(root)
    with (
        pytest.raises(FrameRefused) as raised,
        custody.borrowed_live_generation(directory, EXPECTED),
    ):
        path.unlink()
        _write(root)
    assert raised.value.reason == "GENERATION_CHANGED"


def test_close_failure_alone_is_raised(
    pinned: tuple[PinnedDirectory, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    directory, root = pinned
    _write(root)
    real_close = os.close

    def failing(descriptor: int) -> None:
        real_close(descriptor)
        raise OSError("close failed")

    monkeypatch.setattr(custody.os, "close", failing)
    with pytest.raises(OSError, match="close failed"):
        custody.acquire_live_generation(directory, EXPECTED)


def test_close_failure_after_refusal_is_grouped_with_it(
    pinned: tuple[PinnedDirectory, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    directory, root = pinned
    _write(root, 0o640)
    real_close = os.close

    def failing(descriptor: int) -> None:
        real_close(descriptor)
        raise OSError("close failed")

    monkeypatch.setattr(custody.os, "close", failing)
    with pytest.raises(BaseExceptionGroup) as raised:
        custody.acquire_live_generation(directory, EXPECTED)
    kinds = {type(error) for error in raised.value.exceptions}
    assert kinds == {FrameRefused, OSError}
