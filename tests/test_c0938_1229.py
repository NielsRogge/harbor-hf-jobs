"""2026-12-29 09:38 check: primeintellect's next held key released ($250 plan); stop list rev 142dd43e folded into OFF_KEYS."""

import unittest


class C0938Test(unittest.TestCase):
    def test_primeintellect_release(self):
        from scripts import queue_suites as q
        # c1238: ab-pi-rep2__api-inkling-xhigh is done and ab-pi-rep3__api-inkling-xhigh released (test_c1238_1229)
        self.assertIn("ab-pi-rep3__api-qwen4-xhigh2", q.AB_API_DONE)
        self.assertIn("ab-pi-rep2__api-inkling-xhigh", q.AB_API_DONE)
        for k in q.AB_API_DONE + q.AB_API_RELEASED:
            self.assertNotIn(k, q.OFF_KEYS)
        for prov, ks in q.AB_API_ORDER.items():
            self.assertLessEqual(len([k for k in ks if k in q.AB_API_RELEASED]), 1, prov)

    def test_stop_list_folded(self):
        from scripts import queue_suites as q
        for k in ("ab-pi-rep2__tcap-nvfp4-xhigh", "ab-pi-rep3__tcap-nvfp4-xhigh"):
            self.assertIn(k, q.STOP_1229)
            self.assertIn(k, q.OFF_KEYS)
        self.assertIn("tcap-nvfp4-xhigh", q.PRUNED_1228_ROWS)


if __name__ == "__main__":
    unittest.main()
