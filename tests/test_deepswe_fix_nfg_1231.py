"""2026-12-31 ~20:00: nemoflash-mxfp4's DeepSWE attempt-1 fix (109 of 113 graded), in the fix tier, read by the boards as part
of attempt 1."""
import unittest

from harbor_hf.run_index import RunIndex
from scripts import queue_suites as q
from scripts.build_leaderboard import runs
from scripts.queue_build import plan_parts
from scripts.verify import logic as L, rules as R

S, BASE, ROW = "nfg-deepswe-pi-fix", "nfg-deepswe-pi", "nemoflash-mxfp4"


def env(s):
    return dict(x.split("=", 1) for x in s.split())


class DeepSWEFixNfgTest(unittest.TestCase):
    def test_suite(self):
        self.assertEqual(q.DS_FIX_1231B, {S: (BASE, ROW)})
        c, b = q.SUITES[S], q.SUITES[BASE]
        self.assertTrue(c["fix"] and c["priority"] and not c["row_tasks"])
        self.assertEqual(c["fix_prefix"], BASE)
        self.assertEqual(c["rows"], [r for r in b["rows"] if r[0] == ROW])  # attempt 1's serving
        self.assertIn("li8head", env(c["rows"][0][1])["LLAMA_BUILD_FILE"])
        e, eb = env(c["env"]), env(b["env"])
        self.assertEqual({k: v for k, v in e.items() if k != "HF_JOBS_TASK_FLAVORS"},
                         {k: v for k, v in eb.items() if k != "HF_JOBS_TASK_FLAVORS"})
        fl = e["HF_JOBS_TASK_FLAVORS"]
        for t in ("kombu-single-active-consumer-priority", "langchain-request-coalescing", "pebble-durability-wait-apis"):
            self.assertIn(f"{t}=cpu-xl", fl)
        self.assertEqual(len(q.DS_FIX_NFG_TASKS), 4)
        self.assertEqual(L.queue_category(S), "fix")
        self.assertEqual(R.TOP30_EXCEPTIONS[S], (ROW,))

    def test_job_name_counts_toward_attempt_1(self):
        tasks = list(q.DS_FIX_NFG_TASKS)
        plan = list(plan_parts(S, q.SUITES[S], only=None, tasks=None, row_tasks=None, fix={ROW: tasks}, fine=[], fine_part=15))
        name = f"{BASE}-{ROW}-fix"
        self.assertEqual([(k, j, t) for _, _, k, j, t in plan], [(ROW, name, tasks)])
        idx = RunIndex({f"{BASE}-{ROW}-{i}" for i in (1, 2, 3, 4)} | {name})
        self.assertEqual(runs.deepswe_runs(ROW, 1, idx)[-1], name)
        for a in (2, 3):
            self.assertNotIn(name, runs.deepswe_runs(ROW, a, idx))


if __name__ == "__main__":
    unittest.main()
