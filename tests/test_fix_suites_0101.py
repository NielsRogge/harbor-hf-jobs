"""2027-01-01 06:38 check: fixes of four short attempts (ornith15-q4km DeepSWE attempt 1, nemoflash-mxfp4 and nanb43-bf16v DeepSWE
attempt 3, muse15ac-gsqiq2xxss TB 2.1 attempt 3), in the fix tier, read by the boards as part of the attempt they complete."""
import unittest

from harbor_hf.run_index import RunIndex
from scripts import queue_suites as q
from scripts.build_leaderboard import runs
from scripts.queue_build import plan_parts
from scripts.verify import logic as L, rules as R

DS = {"spr-deepswe-pi-fix": ("spr-deepswe-pi", "ornith15-q4km", 1, "spr-deepswe-pi", 5),
      "rep3nfg-deepswe-pi-fix": ("rep3cov3-deepswe-pi", "nemoflash-mxfp4", 3, "rep3-deepswe-pi", 4),
      "rep3nanb-deepswe-pi-fix": ("rep3-deepswe-pi", "nanb43-bf16v", 3, "rep3-deepswe-pi", 4)}


def env(s):
    return dict(x.split("=", 1) for x in s.split())


class FixSuites0101Test(unittest.TestCase):
    def test_deepswe_suites(self):
        self.assertEqual(q.DS_FIX_0101, {s: (b, r) for s, (b, r, *_) in DS.items()})
        for s, (base, row, a, prefix, n) in DS.items():
            c, b = q.SUITES[s], q.SUITES[base]
            self.assertTrue(c["fix"] and c["priority"] and not c["row_tasks"], s)
            self.assertEqual(c["fix_prefix"], prefix)
            self.assertNotIn("job_prefix", c)
            self.assertEqual(c["rows"], [r for r in b["rows"] if r[0] == row])  # the attempt's serving
            self.assertEqual(len(c["rows"]), 1)
            e, eb = env(c["env"]), env(b["env"])
            self.assertEqual({k: v for k, v in e.items() if k != "HF_JOBS_TASK_FLAVORS"},
                             {k: v for k, v in eb.items() if k != "HF_JOBS_TASK_FLAVORS"})
            fl = dict(t.split("=") for t in e["HF_JOBS_TASK_FLAVORS"].split(","))
            self.assertEqual(len(q.DS_FIX_0101_TASKS[s]), n)
            self.assertTrue(all(fl.get(t) == "cpu-xl" for t in q.DS_FIX_0101_TASKS[s]), s)
            self.assertEqual(L.queue_category(s), "fix")
            self.assertEqual(R.TOP30_EXCEPTIONS[s], (row,))

    def test_deepswe_job_names_count_toward_their_attempt(self):
        for s, (base, row, a, prefix, _) in DS.items():
            tasks = list(q.DS_FIX_0101_TASKS[s])
            plan = list(plan_parts(s, q.SUITES[s], only=None, tasks=None, row_tasks=None, fix={row: tasks}, fine=[],
                                   fine_part=15))
            name = f"{prefix}-{row}-fix"
            self.assertEqual([(k, j, t) for _, _, k, j, t in plan], [(row, name, tasks)], s)
            idx = RunIndex({f"{prefix}-{row}-{i}" for i in (1, 2, 3, 4)} | {name})
            self.assertEqual(runs.deepswe_runs(row, a, idx)[-1], name)
            for b in {1, 2, 3} - {a}:
                self.assertNotIn(name, runs.deepswe_runs(row, b, idx))

    def test_tb21_suite(self):
        s, row = "rep3gsq-tb21-pi-fix", "muse15ac-gsqiq2xxss"
        self.assertEqual(q.TB21_FIX_0101, {s: ("rep3-tb21-pi", 3, (row,))})
        c, b = q.SUITES[s], q.SUITES["rep3-tb21-pi"]
        self.assertTrue(c["fix"] and c["priority"])
        self.assertEqual(c["fix_prefix"], "rep3-tb21-pi")
        self.assertEqual(c["rows"], [r for r in b["rows"] if r[0] == row])
        fl = dict(t.split("=") for t in env(c["env"])["HF_JOBS_TASK_FLAVORS"].split(","))
        self.assertEqual(fl, {"gpt2-codegolf": "cpu-xl", "regex-chess": "cpu-xl"})
        self.assertEqual(L.queue_category(s), "fix")
        self.assertEqual(R.TOP30_EXCEPTIONS[s], (row,))
        tasks = list(q.TB21_FIX_0101_TASKS)
        plan = list(plan_parts(s, c, only=None, tasks=None, row_tasks=None, fix={row: tasks}, fine=[], fine_part=15))
        self.assertEqual([(k, j, t) for _, _, k, j, t in plan], [(row, f"rep3-tb21-pi-{row}-fix", tasks)])
        idx = RunIndex({f"rep3-tb21-pi-{row}", f"rep3-tb21-pi-{row}-fix"})
        self.assertEqual(runs.tb21_runs(row, f"rep1-unused-{row}", 3, idx)[-1], f"rep3-tb21-pi-{row}-fix")

    def test_puli_tb41_attempt3_folded(self):
        self.assertIn("rep3cov3-tb41-pi__puli15", q.OFF_KEYS)


if __name__ == "__main__":
    unittest.main()
