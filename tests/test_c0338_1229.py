"""2026-12-29 03:38 check: next held key per provider released ($250 plan), Hy4.1-flash Uncensored on the TB 2.1 board,
nvfp4-xhigh's sampling recorded."""

import unittest


class C0338Test(unittest.TestCase):
    def test_inferact_release(self):
        from scripts import queue_suites as q
        key = "rq-rep3dsf-deepswe-pi-fix2__api-dsf-max-2"
        self.assertEqual(q.RQ_REP_DSF_RELEASED[3], key)  # 06:38 (12-29) releases the next one after it
        self.assertNotIn(key, q.OFF_KEYS)
        self.assertLessEqual(set(q.RQ_REP_DSF_HELD), {"rq-rep3dsf-tb21-pi-fix__api-dsf-max"})
        self.assertTrue(all(k in q.OFF_KEYS for k in q.RQ_REP_DSF_HELD))
        cfg = q.SUITES["rq-rep3dsf-deepswe-pi-fix2"]
        self.assertEqual(q.parse_settings(dict((k, s) for k, s, _ in cfg["rows"])["api-dsf-max"])["PROVIDER"], "inferact-vllm")

    def test_primeintellect_release(self):
        from scripts import queue_suites as q
        self.assertEqual(q.AB_API_DONE[4], "ab-pi-rep3__api-dsf-max")
        self.assertIn("ab-pi-rep2__api-qwen4-xhigh2", q.AB_API_RELEASED + q.AB_API_DONE)  # 06:38 (12-29): done
        for k in q.AB_API_DONE + q.AB_API_RELEASED:
            self.assertNotIn(k, q.OFF_KEYS)
        self.assertLessEqual(set(q.AB_API_HELD), {"ab-pi-rep3__api-qwen4-xhigh2", "ab-pi-rep2__api-inkling-xhigh",
                                                  "ab-pi-rep3__api-inkling-xhigh"})
        self.assertTrue(all(k in q.OFF_KEYS for k in q.AB_API_HELD))
        # one released (not done) key per provider
        for prov, ks in q.AB_API_ORDER.items():
            self.assertLessEqual(len([k for k in ks if k in q.AB_API_RELEASED]), 1, prov)

    def test_hy41acu_on_tb21_board(self):
        from scripts.build_leaderboard import runs
        self.assertIn("hy41acu-adq5q4", runs.SUITE_ROWS["rq-tb21-pi"])

    def test_nvfp4_xhigh_sampling(self):
        from scripts.verify import rules
        self.assertEqual(rules.SAMPLING_CHECKED["nvfp4-xhigh"][0], "generation_config")


if __name__ == "__main__":
    unittest.main()
