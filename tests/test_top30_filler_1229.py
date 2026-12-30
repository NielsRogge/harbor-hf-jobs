"""2026-12-29 ~22:30: index v0.3 top-30 filler (scripts/queue_suites.py REPEAT_TOP30_V03)."""
import json
import unittest
from pathlib import Path

from harbor_hf import models
from scripts import queue_suites as q
from scripts.verify import logic as L
from scripts.verify import rules as R

ROOT = Path(__file__).resolve().parents[1]


class TestTop30Filler1229(unittest.TestCase):
    def test_rows_in_repeat_suites_with_first_attempt_settings(self):
        ms = {k: s for k, s, _ in models.rows(*q.REPEAT_TOP30_V03)}
        for a in (2, 3):
            for b in ("deepswe", "tb21"):
                s = q.SUITES[f"rep{a}-{b}-pi"]
                rows = {k: st for k, st, _ in s["rows"]}
                self.assertEqual(L.queue_category(f"rep{a}-{b}-pi"), "index-repeats")
                for k in q.REPEAT_TOP30_V03:
                    self.assertEqual(rows[k], ms[k], (a, b, k))
                    if k in q.KEEP_1230_ROWS:  # dropped by the keep rule 2026-12-30: its pending repeats are off
                        continue
                    if (a, b, k) == (3, "deepswe", "puli15"):  # deferred low (verify 12-30 21:08), folded into OFF_KEYS
                        self.assertTrue(all(f"rep3-deepswe-pi__puli15-{i}" in q.OFF_KEYS for i in (1, 2, 3, 4)))
                        continue
                    self.assertFalse(any(f"rep{a}-{b}-pi__{k}{p}" in q.OFF_KEYS for p in ("", "-1", "-2", "-3", "-4")))

    def test_ud35_pinned(self):
        for k in ("qwen4ud35-q4kxl", "qwen4ud35-iq3s", "qwen4ud35-iq2xs"):
            st = dict(r[:2] for r in q.SUITES["rep2-deepswe-pi"]["rows"])[k]
            self.assertIn("GGUF_REVISION=b068eeccbecff93347583944ec4d42bca763b8ce", st)

    def test_kept_local_rows_only(self):
        off_rows = set(q.TIED_1228_ROWS) | set(q.PRUNED_1228_ROWS) | set(q.SKIP_1228_ROWS) | set(q.DROP_1228_ROWS)
        for k in q.REPEAT_TOP30_V03:
            self.assertFalse(k.startswith(("api-", "unbound-", "ablit-")), k)
            if k in q.KEEP_1230_ROWS:  # kept at the 12-29 fill, dropped by the keep rule 2026-12-30
                continue
            self.assertNotIn(k, off_rows)
            self.assertNotIn(L.effort_base(k), off_rows)
            if q.is_8bit(k, models.load()[k].get("env", {})):
                self.assertIn(k, q.EIGHTBIT_ROWS_1229)  # grandfathered, not a new 8-bit row

    def test_tcap_third_attempt_on_nvfp4_still_off(self):
        # keep rule 2026-12-30 ~14:52: ThinkingCap NVFP4 xhigh left v0.3 (no better than Qwen4 NVFP4): its 3rd attempt is off too
        self.assertIn("rep3-tb21-pi__tcap-nvfp4-xhigh", q.OFF_KEYS)
        self.assertEqual(len([k for k in q.OFF_KEYS if k.startswith("rep3-deepswe-pi__tcap-nvfp4-xhigh")]), 8)
        self.assertIn("rep3-tb21-pi__nvfp4", q.OFF_KEYS)

    def test_verify_exception_matches(self):
        self.assertEqual(set(R.V03_TOP30_FILL), set(q.REPEAT_TOP30_V03) | {"tcap-nvfp4-xhigh"})
        for k in R.V03_TOP30_FILL:
            self.assertTrue(L.top30_exception("rep3-deepswe-pi", k, []))
            self.assertTrue(L.top30_exception("rep2-tb21-pi", k, []))
        self.assertIsNone(L.top30_exception("rep2-deepswe-pi", "nvfp4", []))

    def test_gemma4_q4kxl_deferred_on_deepswe(self):
        d = json.loads((ROOT / "harbor_hf/benchmarks/deferred_low.json").read_text())
        self.assertEqual(d["deepswe"]["gemma4-q4kxl"], [1.3, 75])


if __name__ == "__main__":
    unittest.main()
