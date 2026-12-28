"""nemo-q8-gt-max's DeepSWE fix suite (2026-12-28): one H200 job of the 5 unscored tasks, read after the row's parts."""

import unittest


class EffortNemoDeepsweFixTest(unittest.TestCase):
    def test_one_priority_fix_job_on_the_rows_serving(self):
        from scripts.queue_suites import SUITES, parse_settings
        cfg = SUITES["effort-nemo-deepswe-pi-fix"]
        self.assertTrue(cfg["fix"] and cfg["priority"] and not cfg["row_tasks"])
        self.assertEqual(cfg["fix_prefix"], "effort-nemo-deepswe-pi")
        (key, spec, _), = cfg["rows"]
        self.assertEqual(key, "nemo-q8-gt-max")
        base = dict((k, s) for k, s, _ in SUITES["effort-nemo-deepswe-pi"]["rows"])[key]
        self.assertEqual(parse_settings(spec), parse_settings(base))
        env = parse_settings(cfg["env"])
        self.assertEqual((env["BENCHMARK"], env["AGENT"], env["TRACES_REPO"]), ("deep-swe", "pi", "OpenEvals/deep-swe-harbor-traces"))
        self.assertIn("pwntools-tube-multiplexing=cpu-xl", env["HF_JOBS_TASK_FLAVORS"])

    def test_board_reads_the_fix_after_the_parts_and_verify_excepts_it(self):
        from scripts.build_leaderboard import runs
        from scripts.verify import rules as R
        self.assertIn("effort-nemo-deepswe-pi-{k}-fix[n]", runs.DEEPSWE_ATTEMPT1)
        i = runs.DEEPSWE_ATTEMPT1.index
        self.assertLess(i("effort-nemo-deepswe-pi-{k}[n]"), i("effort-nemo-deepswe-pi-{k}-fix[n]"))
        self.assertEqual(R.TOP30_EXCEPTIONS["effort-nemo-deepswe-pi-fix"], "*")


if __name__ == "__main__":
    unittest.main()
