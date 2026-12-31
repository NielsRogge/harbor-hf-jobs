"""2026-12-31 (00:38 check): DeepSWE fixes of three kept rows' short attempts, in the fix tier, read by the boards as part of
the attempt they complete."""
import unittest

from harbor_hf.run_index import RunIndex
from scripts import queue_suites as q
from scripts.build_leaderboard import runs
from scripts.queue_build import plan_parts
from scripts.verify import logic as L, rules as R

WANT = {"ora2-deepswe-pi-fix": ("ora2-deepswe-pi", "muse15ora-2p5v2", 1),
        "rep3kept-deepswe-pi-fix": ("rep3-deepswe-pi", "flint-q4", 3),
        "rep2kept-deepswe-pi-fix": ("rep2-deepswe-pi", "nanb43-bf16v", 2)}


def env(s):
    return dict(x.split("=", 1) for x in s.split())


class DeepSWEFix1231Test(unittest.TestCase):
    def test_suites(self):
        self.assertEqual(set(q.DS_FIX_1231), set(WANT))
        for s, (base, row, _) in WANT.items():
            c, b = q.SUITES[s], q.SUITES[base]
            self.assertTrue(c["fix"] and c["priority"] and not c["row_tasks"], s)
            self.assertEqual(c["fix_prefix"], base)
            self.assertEqual(c["rows"], [r for r in b["rows"] if r[0] == row])  # same serving as the attempt it completes
            e, eb = env(c["env"]), env(b["env"])
            self.assertEqual({k: v for k, v in e.items() if k != "HF_JOBS_TASK_FLAVORS"},
                             {k: v for k, v in eb.items() if k != "HF_JOBS_TASK_FLAVORS"})
            self.assertIn("kombu-virtual-queue-dead-lettering=cpu-xl", e["HF_JOBS_TASK_FLAVORS"])
            self.assertEqual(L.queue_category(s), "fix")
            self.assertEqual(R.TOP30_EXCEPTIONS[s], (row,))

    def test_job_names_count_toward_the_attempt(self):
        for s, (base, row, attempt) in WANT.items():
            plan = list(plan_parts(s, q.SUITES[s], only=None, tasks=None, row_tasks=None,
                                   fix={row: ["a", "b", "c", "d", "e", "f", "g", "h"]}, fine=[], fine_part=15))
            self.assertEqual([(k, j, t) for _, _, k, j, t in plan],
                             [(row, f"{base}-{row}-fix", ["a", "b", "c", "d", "e", "f", "g", "h"])], s)
            name = f"{base}-{row}-fix"
            idx = RunIndex({f"{base}-{row}-1", f"{base}-{row}-2", name})
            got = runs.deepswe_runs(row, attempt, idx)
            self.assertEqual(got[-1], name, (s, got))
            for other in {1, 2, 3} - {attempt}:
                self.assertNotIn(name, runs.deepswe_runs(row, other, idx), (s, other))


if __name__ == "__main__":
    unittest.main()
