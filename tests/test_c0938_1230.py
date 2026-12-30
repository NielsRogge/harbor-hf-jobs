"""2026-12-30 09:38 check: dsf-iq1s-max's TB 2.1 fix (19 tasks lost to Pi preinstall failures) and its board rows."""
import unittest


class C0938Test(unittest.TestCase):
    def test_effort_dsf_tb21_fix_rows(self):
        from scripts.queue_suites import SUITES
        rows = {k: s for k, s, _ in SUITES["effort-dsf-tb21-pi-fix"]["rows"]}
        base = {k: s for k, s, _ in SUITES["effort-dsf-tb21-pi"]["rows"]}
        self.assertEqual(sorted(rows), ["api-dsf-max", "dsf-iq1s-max"])
        self.assertEqual(rows["dsf-iq1s-max"], base["dsf-iq1s-max"])  # the row's own spec
        self.assertTrue(SUITES["effort-dsf-tb21-pi-fix"]["priority"])

    def test_fix_run_read_last(self):
        from scripts.build_leaderboard import runs
        r = runs.first_attempt_runs("tb21", "dsf-iq1s-max", "effort-dsf-tb21-pi-dsf-iq1s-max")
        self.assertIn("effort-dsf-tb21-pi-dsf-iq1s-max-fix", r)
        self.assertLess(r.index("effort-dsf-tb21-pi-dsf-iq1s-max"), r.index("effort-dsf-tb21-pi-dsf-iq1s-max-fix"))


if __name__ == "__main__":
    unittest.main()
