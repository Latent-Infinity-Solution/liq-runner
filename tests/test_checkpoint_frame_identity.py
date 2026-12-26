import hashlib
import unittest
from io import BytesIO

from liq.runner.checkpoint_frame import ExpectedFrame, FrameRefused, inspect_frame
from liq.runner.checkpoints import _frame


class FrameIdentityTests(unittest.TestCase):
    def test_actual_writer_and_reader_share_exact_canonical_header(self):
        payload = b"neutral software metadata"
        raw = _frame("neutral", 3, payload)
        observed = inspect_frame(
            BytesIO(raw), ExpectedFrame("neutral", "checkpoint-3.bin", len(payload))
        )
        self.assertEqual(observed.payload_sha256, hashlib.sha256(payload).hexdigest())
        self.assertEqual(observed.frame_sha256, hashlib.sha256(raw).hexdigest())
        self.assertNotEqual(observed.payload_sha256, observed.frame_sha256)
        self.assertEqual(observed.frame_bytes, len(raw))

    def test_noncanonical_or_foreign_header_is_refused_without_domain_decode(self):
        raw = _frame("neutral", 3, b"neutral")
        for changed in (
            raw.replace(b'"version":1', b'"version":1,"version":1'),
            raw.replace(b'"run_id":"neutral"', b'"run_id":"foreign"'),
        ):
            with self.assertRaises(FrameRefused):
                inspect_frame(BytesIO(changed), ExpectedFrame("neutral", "checkpoint-3.bin", 7))

    def test_payload_bound_refuses_before_accepting_extra_bytes(self):
        with self.assertRaises(FrameRefused):
            inspect_frame(
                BytesIO(_frame("neutral", 3, b"neutral")),
                ExpectedFrame("neutral", "checkpoint-3.bin", 6),
            )


if __name__ == "__main__":
    unittest.main()
