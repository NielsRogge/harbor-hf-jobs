"""2026-12-28 18:38 check: swift-fp8-xhigh's DeepSWE fix suite and the release of the next held api-dsf-max repeat fix."""

import unittest


class C1838Test(unittest.TestCase):
    def test_swift_fp8_xhigh_fix_on_the_rows_serving(self):
        from scripts.queue_suites import SUITES, parse_settings
        cfg = SUITES["effort-qwen4-deepswe-pi-fix2"]
        self.assertTrue(cfg["fix"] and cfg["priority"] and not cfg["row_tasks"])
        self.assertEqual(cfg["fix_prefix"], "effort-qwen4-deepswe-pi")
        (key, spec, _), = cfg["rows"]
        self.assertEqual(key, "swift-fp8-xhigh")
        base = dict((k, s) for k, s, _ in SUITES["effort-qwen4-deepswe-pi"]["rows"])[key]
        self.assertEqual(parse_settings(spec), parse_settings(base))
        env = parse_settings(cfg["env"])
        self.assertIn("pebble-durability-wait-apis=cpu-xl", env["HF_JOBS_TASK_FLAVORS"])
        # the api-qwen4-xhigh2 fix suite is unchanged
        self.assertEqual([k for k, _, _ in SUITES["effort-qwen4-deepswe-pi-fix"]["rows"]], ["api-qwen4-xhigh2"])

    def test_one_dsf_fix_released_three_held(self):
        from scripts import queue_suites as q
        self.assertEqual(q.RQ_REP_DSF_RELEASED[0], "rq-rep2dsf-deepswe-pi-fix2__api-dsf-max-2")  # 21:38 adds its -fix3
        self.assertLessEqual(len(q.RQ_REP_DSF_HELD), 3)  # 00:38 (12-29) releases the next one
        self.assertNotIn("rq-rep2dsf-deepswe-pi-fix2__api-dsf-max-2", q.OFF_KEYS)
        self.assertTrue(all(k in q.OFF_KEYS for k in q.RQ_REP_DSF_HELD))

    def test_verify_excepts_the_fix(self):
        from scripts.verify import rules as R
        self.assertEqual(R.TOP30_EXCEPTIONS["effort-qwen4-deepswe-pi-fix2"], "*")


if __name__ == "__main__":
    unittest.main()
