"""Bounded inspection of an opaque checkpoint frame, without domain decoding."""

import hashlib
import re
from dataclasses import dataclass
from typing import Final, Literal, Protocol

from ._checkpoint_frame_header import frame_header

MAGIC: Final = b"LIQCHK\n"
HEADER_LIMIT: Final = 4096
CHUNK: Final = 65536
Reason = Literal[
    "EXPECTED",
    "NAME",
    "MAGIC",
    "HEADER_BOUND",
    "HEADER_IDENTITY",
    "PAYLOAD_BOUND",
    "TRUNCATED",
    "PAYLOAD_IDENTITY",
    "CUSTODY_TYPE",
    "PRIVATE_GENERATION",
    "FRAME_BOUND",
    "GENERATION_CHANGED",
]


class FrameRefused(ValueError):
    def __init__(self, reason: Reason) -> None:
        self.reason = reason
        super().__init__(reason)


class FrameStream(Protocol):
    def readinto(self, target: memoryview, /) -> int | None: ...


def require(condition: bool, reason: Reason) -> None:
    if not condition:
        raise FrameRefused(reason)


@dataclass(frozen=True, slots=True)
class ExpectedFrame:
    run_id: str
    name: str
    maximum_payload_bytes: int


@dataclass(frozen=True, slots=True)
class FrameIdentity:
    run_id: str
    name: str
    generation: int
    payload_bytes: int
    frame_bytes: int
    payload_sha256: str
    frame_sha256: str


def _expected(expected: ExpectedFrame) -> int:
    require(
        type(expected) is ExpectedFrame
        and type(expected.run_id) is str
        and bool(expected.run_id)
        and len(expected.run_id) <= HEADER_LIMIT
        and type(expected.name) is str
        and len(expected.name) <= HEADER_LIMIT
        and type(expected.maximum_payload_bytes) is int
        and expected.maximum_payload_bytes > 0,
        "EXPECTED",
    )
    matched = re.fullmatch(r"checkpoint-([1-9][0-9]*)\.bin", expected.name)
    require(matched is not None, "NAME")
    assert matched is not None
    try:
        return int(matched.group(1))
    except ValueError:
        raise FrameRefused("NAME") from None


def _readinto(stream: FrameStream, target: memoryview) -> int:
    count = stream.readinto(target)
    require(type(count) is int and 0 <= count <= len(target), "TRUNCATED")
    assert isinstance(count, int)
    return count


def inspect_frame(stream: FrameStream, expected: ExpectedFrame) -> FrameIdentity:
    generation = _expected(expected)
    carrier = bytearray(HEADER_LIMIT + 1)
    with memoryview(carrier) as view:
        for byte in MAGIC:
            require(_readinto(stream, view[:1]) == 1 and carrier[0] == byte, "MAGIC")
        used = 0
        while used <= HEADER_LIMIT:
            require(_readinto(stream, view[used : used + 1]) == 1, "HEADER_BOUND")
            used += 1
            if carrier[used - 1] == 10:
                break
        require(carrier[used - 1] == 10, "HEADER_BOUND")
        header = bytes(view[:used])
    del carrier
    payload_hash, frame_hash = hashlib.sha256(), hashlib.sha256()
    frame_hash.update(MAGIC)
    frame_hash.update(header)
    carrier = bytearray(CHUNK)
    size = 0
    with memoryview(carrier) as view:
        while True:
            count = _readinto(stream, view[: min(CHUNK, expected.maximum_payload_bytes - size + 1)])
            if count == 0:
                break
            size += count
            require(size <= expected.maximum_payload_bytes, "PAYLOAD_BOUND")
            payload_hash.update(view[:count])
            frame_hash.update(view[:count])
    del carrier
    digest = payload_hash.hexdigest()
    canonical = frame_header(expected.run_id, generation, size, digest)
    with memoryview(header) as view:
        require(len(canonical) <= HEADER_LIMIT and view[:-1] == canonical, "HEADER_IDENTITY")
    frame_bytes = len(MAGIC) + len(header) + size
    return FrameIdentity(
        expected.run_id,
        expected.name,
        generation,
        size,
        frame_bytes,
        digest,
        frame_hash.hexdigest(),
    )
