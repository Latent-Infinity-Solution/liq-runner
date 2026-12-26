import pytest

from liq.runner.checkpoint_frame import (
    HEADER_LIMIT,
    MAGIC,
    ExpectedFrame,
    FrameRefused,
    FrameStream,
    inspect_frame,
)
from liq.runner.checkpoints import _frame


class _Scripted:
    def __init__(self, count: object) -> None:
        self._count = count

    def readinto(self, target: memoryview, /) -> object:
        return self._count


class _Bytes:
    def __init__(self, data: bytes) -> None:
        self._data = data
        self._at = 0

    def readinto(self, target: memoryview, /) -> int:
        chunk = self._data[self._at : self._at + len(target)]
        target[: len(chunk)] = chunk
        self._at += len(chunk)
        return len(chunk)


def _refusal(stream: object, expected: object) -> str:
    with pytest.raises(FrameRefused) as raised:
        inspect_frame(stream, expected)  # ty: ignore[invalid-argument-type]
    return raised.value.reason


GOOD = ExpectedFrame("run", "checkpoint-2.bin", 16)


def test_protocol_stub_returns_nothing() -> None:
    assert FrameStream.readinto(object(), memoryview(bytearray(1))) is None  # ty: ignore[invalid-argument-type]


@pytest.mark.parametrize(
    "expected",
    [
        ExpectedFrame("", "checkpoint-2.bin", 16),
        ExpectedFrame("run", "checkpoint-2.bin", 0),
        ExpectedFrame("run", "x" * (HEADER_LIMIT + 1), 16),
        ExpectedFrame("r" * (HEADER_LIMIT + 1), "checkpoint-2.bin", 16),
        "not-an-expected-frame",
    ],
)
def test_malformed_expectation_is_refused(expected: object) -> None:
    assert _refusal(_Bytes(b""), expected) == "EXPECTED"


@pytest.mark.parametrize("name", ["checkpoint-0.bin", "other-1.bin", "checkpoint-01.bin"])
def test_non_generation_name_is_refused(name: str) -> None:
    assert _refusal(_Bytes(b""), ExpectedFrame("run", name, 16)) == "NAME"


def test_foreign_magic_is_refused() -> None:
    assert _refusal(_Bytes(b"NOTCHK\n" + b"x" * 40), GOOD) == "MAGIC"


def test_header_without_newline_within_limit_is_refused() -> None:
    assert _refusal(_Bytes(MAGIC + b"a" * (HEADER_LIMIT + 10)), GOOD) == "HEADER_BOUND"


def test_stream_ending_inside_header_is_refused() -> None:
    assert _refusal(_Bytes(MAGIC + b'{"x"'), GOOD) == "HEADER_BOUND"


@pytest.mark.parametrize("count", [None, -1, 99, "1", 2**40])
def test_implausible_read_count_is_refused_as_truncated(count: object) -> None:
    assert _refusal(_Scripted(count), GOOD) == "TRUNCATED"


def test_payload_not_matching_header_digest_is_refused() -> None:
    raw = bytearray(_frame("run", 2, b"payload"))
    raw[-1] ^= 1
    assert _refusal(_Bytes(bytes(raw)), GOOD) == "HEADER_IDENTITY"


def test_header_for_other_generation_is_refused() -> None:
    assert _refusal(_Bytes(_frame("run", 3, b"payload")), GOOD) == "HEADER_IDENTITY"


def test_valid_frame_reports_identity() -> None:
    identity = inspect_frame(_Bytes(_frame("run", 2, b"payload")), GOOD)
    assert (identity.generation, identity.payload_bytes) == (2, 7)
