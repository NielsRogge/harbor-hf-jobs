"""2026-12-31 ~22:30: DeepSWE fixes of three kept rows' short repeat attempts (inkling-q4-xhigh attempts 2 and 3, qwen4ud35-iq3s
attempt 3), in the fix tier, read by the boards as part of the attempt they complete."""
import unittest

from harbor_hf.run_index import RunIndex
from scripts import queue_suites as q
from scripts.build_leaderboard import runs
from scripts.queue_build import plan_parts
from scripts.verify import logic as L, rules as R

CASES = {"rep2prov-deepswe-pi-fix": ("rep2prov-deepswe-pi", "inkling-q4-xhigh", 2, 4),
         "rep3prov-deepswe-pi-fix": ("rep3prov-deepswe-pi", "inkling-q4-xhigh", 3, 5),
         "rep3ud35-deepswe-pi-fix": ("rep3-deepswe-pi", "qwen4ud35-iq3s", 3, 3)}


def env(s):
    return dict(x.split("=", 1) for x in s.split())


class DeepSWEFixRepeatsTest(unittest.TestCase):
    def test_suites(self):
        self.assertEqual(q.DS_FIX_1231C, {s: (b, r) for s, (b, r, _, _) in CASES.items()})
        for s, (base, row, a, n) in CASES.items():
            c, b = q.SUITES[s], q.SUITES[base]
            self.assertTrue(c["fix"] and c["priority"] and not c["row_tasks"], s)
            self.assertEqual(c["fix_prefix"], f"rep{a}-deepswe-pi")
            self.assertNotIn("job_prefix", c)
            self.assertEqual(c["rows"], [r for r in b["rows"] if r[0] == row])  # the attempt's serving
            self.assertEqual(len(c["rows"]), 1)
            e, eb = env(c["env"]), env(b["env"])
            self.assertEqual({k: v for k, v in e.items() if k != "HF_JOBS_TASK_FLAVORS"},
                             {k: v for k, v in eb.items() if k != "HF_JOBS_TASK_FLAVORS"})
            fl = dict(t.split("=") for t in e["HF_JOBS_TASK_FLAVORS"].split(","))
            self.assertEqual(len(q.DS_FIX_1231C_TASKS[s]), n)
            for t in q.DS_FIX_1231C_TASKS[s]:
                if t.startswith(("kombu-", "pebble-", "gql-", "python-statemachine-")):
                    self.assertEqual(fl.get(t), "cpu-xl", (s, t))
            self.assertEqual(L.queue_category(s), "fix")
            self.assertEqual(R.TOP30_EXCEPTIONS[s], (row,))
        self.assertIn("GGUF_REVISION=b068eeccbecff93347583944ec4d42bca763b8ce", q.SUITES["rep3ud35-deepswe-pi-fix"]["rows"][0][1])
        self.assertIn("JOB_FLAVOR=rtx-pro-6000", q.SUITES["rep3ud35-deepswe-pi-fix"]["rows"][0][1])
        self.assertIn("JOB_FLAVOR=h200", q.SUITES["rep2prov-deepswe-pi-fix"]["rows"][0][1])

    def test_job_names_count_toward_their_attempt(self):
        for s, (base, row, a, _) in CASES.items():
            tasks = list(q.DS_FIX_1231C_TASKS[s])
            plan = list(plan_parts(s, q.SUITES[s], only=None, tasks=None, row_tasks=None, fix={row: tasks}, fine=[],
                                   fine_part=15))
            name = f"rep{a}-deepswe-pi-{row}-fix"
            self.assertEqual([(k, j, t) for _, _, k, j, t in plan], [(row, name, tasks)], s)
            idx = RunIndex({f"rep{a}-deepswe-pi-{row}-{i}" for i in (1, 2, 3, 4)} | {name})
            self.assertEqual(runs.deepswe_runs(row, a, idx)[-1], name)
            for b in {1, 2, 3} - {a}:
                self.assertNotIn(name, runs.deepswe_runs(row, b, idx))

    def test_stop_key_folded(self):
        self.assertIn("rep2cov3-tb41-pi__puli15", q.OFF_KEYS)
        self.assertIn("rep3cov3-tb41-pi__puli15", q.OFF_KEYS)  # folded 2027-01-01 (ofx)

    def test_gemma_qat_deepswe_off(self):
        for i in (1, 2, 3, 4):
            self.assertIn(f"ngq-deepswe-pi__gemma426qat-q4kxl-{i}", q.OFF_KEYS)
        for k in ("ngq-tb21-pi__gemma426qat-q4kxl", "ab-pi-ngq__gemma426qat-q4kxl", "cov3-tb41-pi__gemma426qat-q4kxl"):
            self.assertNotIn(k, q.OFF_KEYS)


if __name__ == "__main__":
    unittest.main()
