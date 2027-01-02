"""2027-01-02: cascade3-lfq4kxl's DeepSWE attempt-3 fix (rep3c3-deepswe-pi-fix, 4 tasks lost to sandbox OOMKills, on cpu-xl)."""
import unittest

from harbor_hf.run_index import RunIndex
from scripts import queue_suites as q
from scripts.build_leaderboard import runs
from scripts.queue_build import plan_parts
from scripts.verify import logic as L, rules as R


def env(s):
    return dict(x.split("=", 1) for x in s.split())


class C3DeepsweA3FixTest(unittest.TestCase):
    def test_fix(self):
        s, row = "rep3c3-deepswe-pi-fix", "cascade3-lfq4kxl"
        c, b = q.SUITES[s], q.SUITES["rep3cov3-deepswe-pi"]
        self.assertTrue(c["fix"] and c["priority"] and not c["row_tasks"])
        self.assertNotIn("job_prefix", c)
        self.assertEqual(c["fix_prefix"], "rep3-deepswe-pi")
        self.assertEqual(c["rows"], [r for r in b["rows"] if r[0] == row])
        self.assertIn(row, q.PRIO_0101_ROWS)
        e, eb = env(c["env"]), env(b["env"])
        self.assertEqual({k: v for k, v in e.items() if k != "HF_JOBS_TASK_FLAVORS"},
                         {k: v for k, v in eb.items() if k != "HF_JOBS_TASK_FLAVORS"})
        fl = dict(t.split("=") for t in e["HF_JOBS_TASK_FLAVORS"].split(","))
        tasks = list(q.DS_FIX_0102_TASKS[s])
        self.assertEqual(tasks, ["expr-try-catch-errors", "kombu-single-active-consumer-priority",
                                 "kombu-virtual-queue-dead-lettering", "pebble-durability-wait-apis"])
        self.assertTrue(all(fl.get(t) == "cpu-xl" for t in tasks))
        self.assertEqual(L.queue_category(s), "fix")
        self.assertEqual(R.TOP30_EXCEPTIONS[s], (row,))
        plan = list(plan_parts(s, c, only=None, tasks=None, row_tasks=None, fix={row: tasks}, fine=[], fine_part=15))
        name = f"rep3-deepswe-pi-{row}-fix"
        self.assertEqual([(k, j, t) for _, _, k, j, t in plan], [(row, name, tasks)])
        idx = RunIndex({f"rep3-deepswe-pi-{row}-{i}" for i in (1, 2, 3, 4)} | {name})
        self.assertEqual(runs.deepswe_runs(row, 3, idx)[-1], name)
        for a in (1, 2):
            self.assertNotIn(name, runs.deepswe_runs(row, a, idx))


if __name__ == "__main__":
    unittest.main()
