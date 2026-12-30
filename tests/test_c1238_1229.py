"""2026-12-29 12:38 check: primeintellect's last held key released ($250 plan); qwen4ud35-iq3s DeepSWE fix suite;
qwen4ud35-iq2xs joins the TB 2.1 board."""

import unittest


class C1238Test(unittest.TestCase):
    def test_primeintellect_release(self):
        from scripts import queue_suites as q
        self.assertEqual(q.AB_API_DONE[-1], "ab-pi-rep2__api-inkling-xhigh")
        self.assertEqual(q.AB_API_RELEASED, ("ab-pi-rep3__api-inkling-xhigh",))
        self.assertEqual(q.AB_API_HELD, ())
        for k in q.AB_API_DONE + q.AB_API_RELEASED:
            self.assertNotIn(k, q.OFF_KEYS)
        for prov, ks in q.AB_API_ORDER.items():
            self.assertLessEqual(len([k for k in ks if k in q.AB_API_RELEASED]), 1, prov)

    def test_ud35_deepswe_fix(self):
        import re
        from scripts import queue_suites as q
        from scripts.verify import rules as R
        c = q.SUITES["ud35-deepswe-pi-fix"]
        self.assertTrue(c["fix"] and c["priority"])
        self.assertEqual(c["fix_prefix"], "ud35-deepswe-pi")
        self.assertEqual([r[0] for r in c["rows"]], ["qwen4ud35-iq3s"])
        self.assertEqual(c["rows"][0][1], [r for r in q.SUITES["ud35-deepswe-pi"]["rows"] if r[0] == "qwen4ud35-iq3s"][0][1])
        self.assertEqual(c["env"].count("HF_JOBS_TASK_FLAVORS="), 1)
        self.assertTrue(re.search(R.QUEUE_ORDER[0][1], "ud35-deepswe-pi-fix"))
        self.assertNotIn("ud35-deepswe-pi-fix__qwen4ud35-iq3s", q.OFF_KEYS)

    def test_ud35_iq2xs_on_board(self):
        from scripts.build_leaderboard import runs
        self.assertIn("qwen4ud35-iq2xs", runs.SUITE_ROWS["ud35-tb21-pi"])  # 15:38: + iq3s, q4kxl

    def test_dsfgsq_iq1m_max_on_board(self):
        from scripts.build_leaderboard import runs
        self.assertEqual(runs.SUITE_ROWS["effort-dsf-tb21-pi"],
                         {"api-dsf-max", "dsfgsq-iq1m-max", "dsf-q2kxl-max", "dsf-iq1s-max"})  # 12-30 09:38: + dsf-iq1s-max


if __name__ == "__main__":
    unittest.main()
