"""2026-12-31 (03:38 check): TB 2.1 fixes of three kept rows' short later attempts, read by the boards as part of the attempt
they complete and no other; and Gemma 4 26B-A4B's DeepSWE attempts 2-3 deferred by queue key (user: Gemma 4 is bad at DeepSWE)."""
import unittest

from harbor_hf.run_index import RunIndex
from scripts import queue_suites as q
from scripts.build_leaderboard import runs
from scripts.queue_build import plan_parts
from scripts.verify import logic as L, rules as R

# fix suite -> {row: (attempt, job of the attempt it completes)}
WANT = {"rep2kept-tb21-pi-fix": {"flint-q4": 2, "qwen4ud35-iq3s": 2},
        "rep3kept-tb21-pi-fix": {"lfm3-qadq40": 3}}
BASE = {"rep2kept-tb21-pi-fix": "rep2-tb21-pi", "rep3kept-tb21-pi-fix": "rep3fill-tb21-pi"}


class TB21Fix1231Test(unittest.TestCase):
    def test_suites(self):
        self.assertEqual(set(q.TB21_FIX_1231), set(WANT))
        for s, rows in WANT.items():
            c, b = q.SUITES[s], q.SUITES[BASE[s]]
            self.assertTrue(c["fix"] and c["priority"], s)
            self.assertEqual(c["fix_prefix"], f"rep{next(iter(rows.values()))}-tb21-pi")
            self.assertEqual(c["rows"], [r for r in b["rows"] if r[0] in rows])  # same serving as the attempt it completes
            self.assertEqual(sorted(r[0] for r in c["rows"]), sorted(rows))
            self.assertEqual(c["env"], b["env"])
            self.assertEqual(L.queue_category(s), "fix")
            self.assertEqual(sorted(R.TOP30_EXCEPTIONS[s]), sorted(rows))

    def test_job_names_count_toward_the_attempt_only(self):
        for s, rows in WANT.items():
            fix = {row: ["a", "b", "c"] for row in rows}
            plan = list(plan_parts(s, q.SUITES[s], only=None, tasks=None, row_tasks=None, fix=fix, fine=[], fine_part=15))
            self.assertEqual(sorted((k, j, t) for _, _, k, j, t in plan),
                             sorted((row, f"rep{a}-tb21-pi-{row}-fix", ["a", "b", "c"]) for row, a in rows.items()), s)
            for row, attempt in rows.items():
                name = f"rep{attempt}-tb21-pi-{row}-fix"
                idx = RunIndex({f"tb21-pi-{row}", f"rep2-tb21-pi-{row}", f"rep3-tb21-pi-{row}", name})
                got = runs.tb21_runs(row, f"tb21-pi-{row}", attempt, idx)
                self.assertEqual(got[-2:], [f"rep{attempt}-tb21-pi-{row}", name], (s, row, got))
                for other in {1, 2, 3} - {attempt}:
                    self.assertNotIn(name, runs.tb21_runs(row, f"tb21-pi-{row}", other, idx), (s, row, other))


class Gemma426DeepSWEDeferTest(unittest.TestCase):
    def test_defer_keys(self):
        # gemma426qat-q4kxl (2026-12-31 ~13:15, tests/test_ngq_1231.py): its DeepSWE attempts 2-3 are deferred the same way
        # (2027-01-01 ~14:00: the QAT row's keys are off instead, tests/test_c3g_fix_qat_off_0101.py)
        want = {f"rep{a}cov3-deepswe-pi__{k}-{i}" for k in ("gemma426-q4kxl",) for a in (2, 3) for i in (1, 2, 3, 4)}
        self.assertEqual(set(q.DEFER_KEYS), want)
        self.assertTrue(all("Gemma 4" in v for v in q.DEFER_KEYS.values()))
        # the keys are the cov3a DeepSWE suites' gemma426 parts; attempt 1 and the other benchmarks are not deferred
        for a in (2, 3):
            self.assertIn("gemma426-q4kxl", [r[0] for r in q.SUITES[f"rep{a}cov3-deepswe-pi"]["rows"]])
        self.assertFalse(any(k.startswith(("nfg-", "rep2cov3-tb21", "rep3cov3-tb21", "ab-", "cov3-tb41", "rep2cov3-tb41",
                                           "rep3cov3-tb41", "ngq-")) for k in q.DEFER_KEYS))
        self.assertFalse(set(q.DEFER_KEYS) & set(q.OFF_KEYS))


if __name__ == "__main__":
    unittest.main()
