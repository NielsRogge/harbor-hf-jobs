"""2026-12-29 00:38 check: inferact-vllm's next held api-dsf-max fix (attempt 2 TB 2.1) released."""

import unittest


class C0038Test(unittest.TestCase):
    def test_dsf_tb21_fix_released(self):
        from scripts import queue_suites as q
        key = "rq-rep2dsf-tb21-pi-fix__api-dsf-max"
        self.assertEqual(q.RQ_REP_DSF_RELEASED[2], key)  # 03:38 (12-29) releases the next one after it
        self.assertNotIn(key, q.OFF_KEYS)
        self.assertLessEqual(set(q.RQ_REP_DSF_HELD), {"rq-rep3dsf-deepswe-pi-fix2__api-dsf-max-2", "rq-rep3dsf-tb21-pi-fix__api-dsf-max"})
        self.assertTrue(all(k in q.OFF_KEYS for k in q.RQ_REP_DSF_HELD))
        cfg = q.SUITES["rq-rep2dsf-tb21-pi-fix"]
        self.assertEqual(q.parse_settings(dict((k, s) for k, s, _ in cfg["rows"])["api-dsf-max"])["PROVIDER"], "inferact-vllm")


if __name__ == "__main__":
    unittest.main()
