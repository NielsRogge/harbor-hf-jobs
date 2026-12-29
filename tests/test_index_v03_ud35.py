"""Index v0.3: the Unsloth v3.5 Qwen4 rows' AutomationBench attempt 1 (ab-pi-ud35) is read (2026-12-29 12:38 check)."""

import unittest


class V03Ud35Test(unittest.TestCase):
    def test_ab_pi_ud35_is_an_attempt1_suite(self):
        from scripts import build_index_json as b
        from scripts import queue_suites as q
        self.assertIn("ab-pi-ud35", b.AB_ATTEMPT1)
        self.assertLess(b.AB_ATTEMPT1.index("ab-pi-ud35"), b.AB_ATTEMPT1.index("ab-pi-probe"))
        for k in q.UD35_ROWS:  # attempt 1 run folder ab-pi-ud35-<row>, as the queue names the jobs
            self.assertEqual(q.SUITES["ab-pi-ud35"]["rows"][q.UD35_ROWS.index(k)][0], k)


if __name__ == "__main__":
    unittest.main()
