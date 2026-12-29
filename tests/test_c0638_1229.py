"""2026-12-29 06:38 check: next held key per provider released ($250 plan)."""

import unittest


class C0638Test(unittest.TestCase):
    def test_inferact_release(self):
        from scripts import queue_suites as q
        key = "rq-rep3dsf-tb21-pi-fix__api-dsf-max"
        self.assertEqual(q.RQ_REP_DSF_RELEASED[-1], key)
        self.assertNotIn(key, q.OFF_KEYS)
        self.assertEqual(q.RQ_REP_DSF_HELD, ())
        cfg = q.SUITES["rq-rep3dsf-tb21-pi-fix"]
        self.assertEqual(q.parse_settings(dict((k, s) for k, s, _ in cfg["rows"])["api-dsf-max"])["PROVIDER"], "inferact-vllm")

    def test_primeintellect_release(self):
        from scripts import queue_suites as q
        self.assertIn("ab-pi-rep2__api-qwen4-xhigh2", q.AB_API_DONE)
        self.assertIn("ab-pi-rep3__api-qwen4-xhigh2", q.AB_API_RELEASED + q.AB_API_DONE)  # 09:38 (12-29): done
        for k in q.AB_API_DONE + q.AB_API_RELEASED:
            self.assertNotIn(k, q.OFF_KEYS)
        self.assertLessEqual(set(q.AB_API_HELD), {"ab-pi-rep2__api-inkling-xhigh", "ab-pi-rep3__api-inkling-xhigh"})
        self.assertTrue(all(k in q.OFF_KEYS for k in q.AB_API_HELD))
        for prov, ks in q.AB_API_ORDER.items():
            self.assertLessEqual(len([k for k in ks if k in q.AB_API_RELEASED]), 1, prov)


if __name__ == "__main__":
    unittest.main()
