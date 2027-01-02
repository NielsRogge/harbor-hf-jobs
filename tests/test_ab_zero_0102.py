"""Coordinator 2027-01-02 (on the user's "Do what you think is best"): Ling-3.0-tiny Q6_K's AutomationBench set to 0 and
stopped, as its DeepSWE (PR #481). Its AB attempts 2-3 are off, its index AB score is 0.0 with a zero-width run-to-run interval,
and its AB attempts stay out of the pooled run-to-run sd."""
import re
import unittest
from unittest import mock

from scripts import build_index_json as bi
from scripts import queue_suites as q
from scripts.build_leaderboard import runs
from scripts.verify import rules

ROW = "ling3t-q6k"


def row(key, ab=10.0):
    return {"key": key, "deepswe": 0.0, "deepswe_ci_low": 0.0, "deepswe_ci_high": 3.3, "deepswe_attempts": 1,
            "deepswe_attempt_scores": [0.0, None, None], "tb21": 20.0, "tb21_ci_low": 12.0, "tb21_ci_high": 28.0,
            "tb21_attempts": 1, "tb21_attempt_scores": [20.0, None, None], "ab": ab, "ab_task_ci_low": 7.0,
            "ab_task_ci_high": 14.0, "ab_attempts": 1, "ab_attempt_scores": [ab, None, None], "index": 10.0}


class AbZero0102(unittest.TestCase):
    def test_table(self):
        self.assertEqual(set(runs.AB_ZERO_0102), {ROW})
        self.assertIn("set to 0", runs.AB_ZERO_0102[ROW])
        self.assertIn(ROW, runs.DEEPSWE_ZERO_0101)   # the same row's DeepSWE decision stays

    def test_repeats_off_the_rest_on(self):
        off = set(q.OFF_KEYS)
        for a in (2, 3):
            key = f"ab-pi-rep{a}cov3__{ROW}"
            self.assertIn(key, off)
            self.assertTrue(any(re.match(r, key) for r in rules.OFF_KEYS_EXTRA))
        # attempt 1 (complete) and its TB 2.1 / TB 4.1 specs stay; no other row's AB repeats go off
        for key in (f"ab-pi-spr__{ROW}", f"rep2cov3-tb21-pi__{ROW}", f"rep3cov3-tb21-pi__{ROW}", f"cov3-tb41-pi__{ROW}",
                    f"rep2cov3-tb41-pi__{ROW}", f"rep3cov3-tb41-pi__{ROW}", "ab-pi-rep2cov3__minicpm5-q4km"):
            self.assertNotIn(key, off)
        self.assertTrue(any(k == f"ab-pi-rep2cov3__{ROW}" for k, _, _ in q.SUITES["ab-pi-rep2cov3"]["rows"])
                        or any(r[0] == ROW for r in q.SUITES["ab-pi-rep2cov3"]["rows"]))

    def test_index_takes_zero(self):
        r = {"key": ROW}
        bi.ab_zero(r)
        self.assertEqual(r["ab"], 0.0)
        self.assertIn("set to 0", r["ab_zero"])
        self.assertTrue(bi.zero_set({"key": ROW}, "ab"))
        self.assertFalse(bi.zero_set({"key": "other"}, "ab"))
        self.assertTrue(bi.zero_set({"key": ROW}, "deepswe"))   # DEEPSWE_ZERO_0101

    def test_zero_width_ab_interval(self):
        other = [{"key": f"x{i}", "deepswe": 50.0, "deepswe_ci_low": 40.0, "deepswe_ci_high": 60.0, "deepswe_attempts": 2,
                  "deepswe_attempt_scores": [48.0 + i, 52.0, None], "tb21": 50.0, "tb21_ci_low": 40.0, "tb21_ci_high": 60.0,
                  "tb21_attempts": 2, "tb21_attempt_scores": [49.0, 51.0 + i, None], "ab": 30.0, "ab_attempts": 2,
                  "ab_attempt_scores": [29.0, 31.0 + i, None], "index": None} for i in range(3)]
        z, n = row(ROW, 0.0), row("plain-row", 0.0)
        with mock.patch.dict(bi.DEEPSWE_UNGRADED_AS_FAILED, {}, clear=True):   # AB alone
            bi.run_intervals([z, n], other, {"x": [29.0, 32.0]})
        self.assertEqual((z["ab_ci_low"], z["ab_ci_high"]), (0.0, 0.0))
        self.assertGreater(n["ab_ci_high"], 0.0)
        self.assertLess(z["index_ci_high"] - z["index_ci_low"], n["index_ci_high"] - n["index_ci_low"])


if __name__ == "__main__":
    unittest.main()
