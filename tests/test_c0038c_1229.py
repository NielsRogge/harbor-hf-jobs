"""2026-12-29 00:38 check: primeintellect's next API AutomationBench attempt (api-dsf-max attempt 3) released."""

import unittest


class C0038cTest(unittest.TestCase):
    def test_dsf_ab_rep3_released(self):
        from scripts import queue_suites as q
        self.assertEqual(q.AB_API_DONE[-1], "ab-pi-rep2__api-dsf-max")
        self.assertEqual(q.AB_API_RELEASED, ("ab-pi-rep3__api-dsf-max",))
        for k in q.AB_API_DONE + q.AB_API_RELEASED:
            self.assertNotIn(k, q.OFF_KEYS)
        self.assertEqual(set(q.AB_API_HELD), {"ab-pi-rep2__api-qwen4-xhigh2", "ab-pi-rep3__api-qwen4-xhigh2",
                                              "ab-pi-rep2__api-inkling-xhigh", "ab-pi-rep3__api-inkling-xhigh"})
        self.assertTrue(all(k in q.OFF_KEYS for k in q.AB_API_HELD))


if __name__ == "__main__":
    unittest.main()
