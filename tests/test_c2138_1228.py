"""2026-12-28 21:38 check: modal's next API AutomationBench attempt, api-dsf-max's attempt-2 DeepSWE fix-3, swift-fp8-xhigh ranked."""

import unittest


class C2138Test(unittest.TestCase):
    def test_modal_next_key_released(self):
        from scripts import queue_suites as q
        # ~23:15: modal's two attempts and primeintellect's first ended COMPLETED; primeintellect's next key released
        self.assertEqual(q.AB_API_DONE, ("ab-pi-rep2__api-glm54", "ab-pi-api__api-dsf-max", "ab-pi-rep3__api-glm54"))
        self.assertEqual(q.AB_API_RELEASED, ("ab-pi-rep2__api-dsf-max",))
        for k in q.AB_API_DONE + q.AB_API_RELEASED:
            self.assertNotIn(k, q.OFF_KEYS)
        self.assertIn("ab-pi-rep3__api-dsf-max", q.AB_API_HELD)
        self.assertEqual(len(q.AB_API_HELD), 5)

    def test_dsf_fix3_on_inferact_vllm(self):
        from scripts import queue_suites as q
        cfg = q.SUITES["rq-rep2dsf-deepswe-pi-fix3"]
        self.assertTrue(cfg["fix"] and cfg["priority"] and not cfg["row_tasks"])
        self.assertEqual((cfg["fix_prefix"], cfg["fix_part"]), ("rep2-deepswe-pi", 3))
        self.assertEqual(q.parse_settings(dict((k, s) for k, s, _ in cfg["rows"])["api-dsf-max"])["PROVIDER"], "inferact-vllm")
        key = "rq-rep2dsf-deepswe-pi-fix3__api-dsf-max-3"
        self.assertIn(key, q.RQ_REP_DSF_RELEASED)
        self.assertNotIn(key, q.OFF_KEYS)
        self.assertLessEqual(len(q.RQ_REP_DSF_HELD), 3)  # later checks release one at a time
        self.assertTrue(all(k in q.OFF_KEYS for k in q.RQ_REP_DSF_HELD))

    def test_swift_fp8_xhigh_ranked(self):
        from scripts.build_leaderboard.runs import SUITE_ROWS
        self.assertIn("swift-fp8-xhigh", SUITE_ROWS["effort-qwen4-tb21-pi"])

    def test_tcap_fp8_xhigh_sampling_checked(self):
        from scripts.verify import rules as R
        self.assertEqual(R.SAMPLING_CHECKED["tcap-fp8-xhigh"][0], "generation_config")


if __name__ == "__main__":
    unittest.main()
