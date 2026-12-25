"""Plan queue entries without launching a worker or reading a token."""

import unittest

from scripts.queue_build import plan_parts


class QueuePartsTest(unittest.TestCase):
    cfg = {"rows": [("m", "K=V", 2), ("other", "", 1)], "max_part": 3}

    def test_subset_and_row_filter(self):
        plan = list(plan_parts("suite", self.cfg, only=["m"], tasks=list("abcde")))
        self.assertEqual(plan, [
            ("m", "K=V", "m-1", "suite-m-1", ["a", "c", "e"]),
            ("m", "K=V", "m-2", "suite-m-2", ["b", "d"]),
        ])

    def test_per_row_limits_and_missing_rows(self):
        for fine, count in [([], 3), (["m"], 4)]:
            plan = list(plan_parts("s", self.cfg, row_tasks={"m": list(range(7))}, fine=fine, fine_part=2))
            self.assertEqual([p[-1] for p in plan], [list(range(i, 7, count)) for i in range(count)])

    def test_fix_uses_original_prefix_and_its_own_part_count(self):
        cfg = dict(self.cfg, fix_prefix="original")
        plan = list(plan_parts("rerun", cfg, fix={"m": ["a"], "other": list("abcd")}))
        self.assertEqual([p[2:] for p in plan], [
            ("m", "original-m-fix", ["a"]),
            ("other-1", "original-other-fix-1", ["a", "c"]),
            ("other-2", "original-other-fix-2", ["b", "d"]),
        ])

    def test_fix_part_numbers_a_later_fix_run_after_the_first(self):
        cfg = dict(self.cfg, fix_prefix="original", fix_part=5, max_part=4)
        plan = list(plan_parts("rerun2", cfg, fix={"m": list("abcd")}))
        self.assertEqual([p[2:] for p in plan], [("m-5", "original-m-fix-5", ["a", "b", "c", "d"])])

    def test_profile_defaults_leave_tasks_unset(self):
        self.assertEqual(list(plan_parts("s", self.cfg, only=["other"])), [("other", "", "other", "s-other", None)])


class TB41GapSuitesTest(unittest.TestCase):
    def test_gap_suites_are_single_jobs_and_read_by_the_tb41_board(self):
        from scripts.build_leaderboard.runs import BOARDS
        from scripts.queue_suites import SUITES
        gap, nanb = SUITES["gap-tb41-pi"], SUITES["gapnanb-tb41-pi"]
        self.assertEqual(len(gap["rows"]), 17)
        self.assertTrue(all(p == 1 for _, _, p in gap["rows"] + nanb["rows"]))
        self.assertFalse(any(k.startswith(("flint-", "lfm3-")) for k, _, _ in gap["rows"] + nanb["rows"]))
        self.assertTrue(nanb["defer"] and not nanb["priority"] and not gap["priority"])
        self.assertEqual(gap["subset"], "terminal-bench-4.1-50.txt")
        self.assertTrue({"gap-tb41-pi", "gapnanb-tb41-pi"} <= set(BOARDS["tb41"]["suites"]))
