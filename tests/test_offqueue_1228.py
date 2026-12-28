"""2026-12-28 ~18:15 (user: "Don't evaluate Puli 1.0, drop it from the queue"): puli30b and nanb43-q6k are off the queue."""
import unittest

from scripts import auto_rerun as ar
from scripts import queue_suites as q
from scripts.verify import logic as L


class OffQueue1228(unittest.TestCase):
    def test_rows_off(self):
        for row in ("puli30b", "nanb43-q6k"):
            self.assertTrue(row.startswith(q.OFF_QUEUE), row)
            self.assertTrue(L.off_reasons(f"x__{row}", row, set(), q.OFF_QUEUE), row)
        for row in ("puli15", "nanb43-bf16v", "nanb43-q8", "nanb43-q4km"):  # kept / handled elsewhere: not by this list
            self.assertFalse(row.startswith(q.OFF_QUEUE), row)

    def test_auto_rerun_skips_them(self):
        skip = ar.Skip.from_queue_suites()
        for key in ("nanb-tb21-pi__nanb43-q6k", "ora-puli-tb21-pi__puli30b", "ora-puli-deepswe-pi__puli30b-2"):
            self.assertTrue(skip.why({"key": key.split("__")[1], "labels": {"queue": key}}), key)
        self.assertIsNone(skip.why({"key": "puli15", "labels": {"queue": "ab-pi-frontier__puli15"}}))


if __name__ == "__main__":
    unittest.main()
