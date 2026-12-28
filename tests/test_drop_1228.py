"""2026-12-28 ~19:25 (user: "yes drop both and cancel their jobs"): two Qwen4 fine-tunes get no new work (DROP_1228_ROWS)."""
import unittest

from harbor_hf import models
from scripts import auto_rerun as ar
from scripts import queue_suites as q
from scripts.build_ab_json import HOLD_ROWS
from scripts.queue_build import plan_parts
from scripts.verify import logic as L

DROPPED = ("unbound-q4km", "unbound-q4km-xhigh", "ablit-q2", "ablit-q2-xhigh", "ablit-q4", "ablit-q4-xhigh")


class Drop1228(unittest.TestCase):
    def test_rows_off(self):
        self.assertEqual(set(q.DROP_1228_ROWS), {"unbound-q4km", "ablit-q2", "ablit-q4"})
        for row in DROPPED:
            self.assertTrue(row.startswith(q.OFF_QUEUE), row)
            self.assertTrue(L.off_reasons(f"x__{row}", row, set(), q.OFF_QUEUE), row)
        # every models.yaml row the prefixes catch is one of the six dropped rows
        caught = {k for k in models.load() if k.startswith(q.DROP_1228_ROWS)}
        self.assertEqual(caught, set(DROPPED))
        for row in ("qwen4-q4", "qwen4-q2", "qwen4ud35-q4kxl", "qwen4-piad-q8-xhigh", "quasar-q4km", "gsq-iq2s-xhigh"):
            self.assertFalse(row.startswith(q.OFF_QUEUE), row)

    def test_every_suite_spec_off(self):
        """Every planned spec of the dropped rows, in every suite (fix suites included), is built off (queue_build)."""
        n = 0
        for suite, cfg in q.SUITES.items():
            if cfg.get("fix") or cfg.get("row_tasks"):
                rows = [k for k, _, _ in cfg.get("rows", q.ROWS)]
            else:
                rows = [k for k, *_ in plan_parts(suite, cfg)]
            for key in rows:
                if key.startswith(q.DROP_1228_ROWS):
                    self.assertTrue(key.startswith(q.OFF_QUEUE), (suite, key))
                    n += 1
        self.assertGreater(n, 0)

    def test_auto_rerun_skips_them(self):
        skip = ar.Skip.from_queue_suites()
        for key in ("effort-qwen4-deepswe-pi__unbound-q4km-xhigh-4", "effort-qwen4-deepswe-pi__ablit-q2-xhigh-3",
                    "effort-qwen4-tb21-pi__ablit-q4-xhigh", "ab-pi-rep2__ablit-q2-xhigh", "tb41-pv2-rest__unbound-q4km"):
            self.assertTrue(skip.why({"key": key.split("__")[1], "labels": {"queue": key}}), key)
        self.assertIsNone(skip.why({"key": "qwen4ud35-q4kxl", "labels": {"queue": "ab-pi-ud35__qwen4ud35-q4kxl"}}))

    def test_unbound_xhigh_stays_held(self):
        self.assertIn("unbound-q4km-xhigh", HOLD_ROWS)


if __name__ == "__main__":
    unittest.main()
