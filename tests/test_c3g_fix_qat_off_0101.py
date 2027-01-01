"""2027-01-01 ~14:00: glm53f-q2kxl's DeepSWE attempt-1 fix (c3g-deepswe-pi-fix, 4 tasks on cpu-xl) and Gemma 4 26B QAT's DeepSWE
attempts 2-3 off (user: "stop the Gemma QAT DeepSWE run")."""
import unittest

from harbor_hf.run_index import RunIndex
from scripts import queue_suites as q
from scripts.build_leaderboard import runs
from scripts.queue_build import plan_parts
from scripts.verify import logic as L, rules as R


def env(s):
    return dict(x.split("=", 1) for x in s.split())


class C3gFixQatOffTest(unittest.TestCase):
    def test_c3g_fix(self):
        s, row = "c3g-deepswe-pi-fix", "glm53f-q2kxl"
        c, b = q.SUITES[s], q.SUITES["c3g-deepswe-pi"]
        self.assertTrue(c["fix"] and c["priority"] and not c["row_tasks"])
        self.assertEqual(c["fix_prefix"], "c3g-deepswe-pi")
        self.assertEqual(c["rows"], [r for r in b["rows"] if r[0] == row])
        e, eb = env(c["env"]), env(b["env"])
        self.assertEqual({k: v for k, v in e.items() if k != "HF_JOBS_TASK_FLAVORS"},
                         {k: v for k, v in eb.items() if k != "HF_JOBS_TASK_FLAVORS"})
        fl = dict(t.split("=") for t in e["HF_JOBS_TASK_FLAVORS"].split(","))
        tasks = list(q.DS_FIX_0101B_TASKS[s])
        self.assertEqual(len(tasks), 4)
        self.assertTrue(all(fl.get(t) == "cpu-xl" for t in tasks))
        self.assertEqual(L.queue_category(s), "fix")
        self.assertEqual(R.TOP30_EXCEPTIONS[s], (row,))
        # DS_FIX_0101's specs keep their cpu-xl list
        self.assertEqual(env(q.SUITES["spr-deepswe-pi-fix"]["env"])["HF_JOBS_TASK_FLAVORS"],
                         ",".join(f"{t}=cpu-xl" for t in q.DS_FIX_0101_CPUXL))
        plan = list(plan_parts(s, c, only=None, tasks=None, row_tasks=None, fix={row: tasks}, fine=[], fine_part=15))
        name = f"c3g-deepswe-pi-{row}-fix"
        self.assertEqual([(k, j, t) for _, _, k, j, t in plan], [(row, name, tasks)])
        idx = RunIndex({f"c3g-deepswe-pi-{row}-{i}" for i in (1, 2, 3, 4)} | {name})
        self.assertEqual(runs.deepswe_runs(row, 1, idx)[-1], name)
        for a in (2, 3):
            self.assertNotIn(name, runs.deepswe_runs(row, a, idx))

    def test_qat_deepswe_repeats_off(self):
        for a in (2, 3):
            for i in (1, 2, 3, 4):
                self.assertIn(f"rep{a}cov3-deepswe-pi__gemma426qat-q4kxl-{i}", q.OFF_KEYS)
        self.assertNotIn("rep2cov3-deepswe-pi__gemma426-q4kxl-1", q.OFF_KEYS)  # the non-QAT row stays deferred only


if __name__ == "__main__":
    unittest.main()
