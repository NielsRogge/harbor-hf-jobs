"""2026-12-29 00:38 check: fix suite for nemo-q4-gt-max's 2nd TB 2.1 attempt (22 trials lost to a Pi npm install 404)."""

import unittest


class C0038bTest(unittest.TestCase):
    def test_rep2top_tb21_fix(self):
        from scripts import queue_suites as q
        from scripts.queue_build import plan_parts
        cfg = q.SUITES["rep2top-tb21-pi-fix"]
        base = q.SUITES["rep2top-tb21-pi"]
        self.assertTrue(cfg["fix"] and cfg["priority"])
        self.assertEqual([r[0] for r in cfg["rows"]], ["nemo-q4-gt-max"])
        self.assertEqual(cfg["rows"][0], [r for r in base["rows"] if r[0] == "nemo-q4-gt-max"][0])
        self.assertEqual(cfg["env"], base["env"])
        parts = list(plan_parts("rep2top-tb21-pi-fix", cfg, fix={"nemo-q4-gt-max": ["a", "b"]}))
        self.assertEqual([(p[2], p[3], p[4]) for p in parts], [("nemo-q4-gt-max", "rep2-tb21-pi-nemo-q4-gt-max-fix", ["a", "b"])])

    def test_board_reads_the_fix(self):
        import inspect
        from scripts.build_leaderboard import runs
        self.assertIn('rep{attempt}-tb21-pi-{{k}}-fix[n]', inspect.getsource(runs.tb21_runs))


if __name__ == "__main__":
    unittest.main()
