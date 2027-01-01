"""TB 4.1 output-cap reruns (user 2027-01-01 ~16:15 UTC: "I would only do capped-run reruns on Terminal-Bench 4.1 (skip
GLM-5.4), no need to do it for DeepSWE and Terminal-Bench 2.1"): the capped trials of four rows' 32k attempts rerun once at
128k (capfix-tb41-a<n>-<row>-fix), and the TB 4.1 board reads each rerun in place of its capped trial."""
import json
import tempfile
import unittest
from pathlib import Path

from scripts import build_tb_json as B
from scripts import queue_suites as q
from scripts.build_leaderboard.io import Results
from scripts.queue_build import ROOT, fit_pi_max_tokens, plan_parts
from scripts.verify import logic as L, rules as R

IDS = [t for t in (ROOT / "harbor_hf/benchmarks/subsets/terminal-bench-4.1-50.txt").read_text().split() if t]


class SuitesTest(unittest.TestCase):
    def test_task_lists(self):
        n = {row: sum(len(a.get(row, ())) for a in q.CAPFIX_TB41_TASKS.values())
             for row in ("api-dsf-max", "qwen4ud35-iq2xs", "dsf-iq1s", "dsfgsq-iq1m")}
        self.assertEqual(n, {"api-dsf-max": 21, "qwen4ud35-iq2xs": 21, "dsf-iq1s": 6, "dsfgsq-iq1m": 14})
        rows = {row for a in q.CAPFIX_TB41_TASKS.values() for row in a}
        self.assertNotIn("api-glm54", rows)  # the user skipped GLM-5.4
        for a, by_row in q.CAPFIX_TB41_TASKS.items():
            for row, tasks in by_row.items():
                self.assertEqual(len(set(tasks)), len(tasks), (a, row))
                self.assertTrue(set(tasks) <= set(IDS), (a, row))

    def test_suites_keep_each_attempts_serving_and_raise_only_the_cap(self):
        for a, by_row in q.CAPFIX_TB41_TASKS.items():
            for suite, rows in ((f"capfix-tb41-a{a}", [k for k in by_row if not k.startswith("api-")]),
                                (f"capfix-tb41-api-a{a}", [k for k in by_row if k.startswith("api-")])):
                c = q.SUITES[suite]
                self.assertTrue(c["fix"])
                self.assertFalse(c["priority"])
                self.assertEqual(c["fix_prefix"], f"capfix-tb41-a{a}")
                self.assertNotIn("job_prefix", c)
                self.assertEqual([r[0] for r in c["rows"]], rows)
                for row in rows:
                    src = q.SUITES[q._CAPFIX_SRC[a][row]]
                    self.assertIn(next(r for r in src["rows"] if r[0] == row), c["rows"])
                    self.assertEqual(q.parse_settings(c["env"]), q.parse_settings(src["env"]))
                    env = fit_pi_max_tokens(dict(q.parse_settings(c["env"]),
                                                 **q.parse_settings(next(r for r in c["rows"] if r[0] == row)[1])))
                    self.assertEqual(env["PI_MAX_TOKENS"], "131072", (suite, row))
                self.assertEqual(L.queue_category(suite), "tb41")  # the TB 4.1 stage, as the tb41-res fix suites
                self.assertEqual(set(R.TOP30_EXCEPTIONS[suite]), set(rows))

    def test_job_names(self):
        for a, by_row in q.CAPFIX_TB41_TASKS.items():
            for suite in (f"capfix-tb41-a{a}", f"capfix-tb41-api-a{a}"):
                fix = {k: list(v) for k, v in by_row.items()}
                plan = list(plan_parts(suite, q.SUITES[suite], fix=fix))
                for row in {p[0] for p in plan}:
                    jobs = [p for p in plan if p[0] == row]
                    self.assertEqual(sorted(t for p in jobs for t in p[4]), sorted(by_row[row]))
                    self.assertTrue(all(len(p[4]) <= 12 for p in jobs))
                    names = [p[3] for p in jobs]
                    base = f"capfix-tb41-a{a}-{row}-fix"
                    self.assertEqual(names, [base] if len(jobs) == 1 else [f"{base}-{i}" for i in range(1, len(jobs) + 1)])


def _res(tasks):
    return {"tasks": tasks}


def _graded(x):
    return {"rewards": [x], "errors": []}


UNGRADED = {"rewards": [], "errors": [{"error": "SandboxError"}]}


class BoardTest(unittest.TestCase):
    """api-dsf-max's three attempts: attempt 1 has cad-model and music-harmony capped (0), attempt 2 cad-model."""

    def build(self, files):
        with tempfile.TemporaryDirectory() as tmp:
            for name, d in files.items():
                Path(tmp, f"{name}.json").write_text(json.dumps(d))
            data, _ = B.build("tb41", set(), Results("x", local=Path(tmp)))
        return next(r for r in data["rows"] if r.get("tb41_runs") and "apitop-tb41-pi-api-dsf-max" in r["tb41_runs"]), data

    def base(self):
        a = {t: _graded(1.0 if i < 25 else 0.0) for i, t in enumerate(IDS)}
        return {"apitop-tb41-pi-api-dsf-max": _res(dict(a, **{"cad-model": _graded(0.0), "music-harmony": _graded(0.0)})),
                "rep2-tb41-pi-api-dsf-max": _res(dict(a, **{"cad-model": _graded(0.0)})),
                "rep3-tb41-pi-api-dsf-max": _res(a)}

    def test_reruns_replace_the_capped_trial_in_its_attempt(self):
        files = self.base()
        before, _ = self.build(files)
        self.assertNotIn("tb41_capfix", before)
        files["capfix-tb41-a1-api-dsf-max-fix"] = _res({"cad-model": _graded(1.0), "music-harmony": UNGRADED})
        files["capfix-tb41-a2-api-dsf-max-fix"] = _res({"cad-model": _graded(1.0)})
        after, data = self.build(files)
        self.assertEqual(after["tb41_attempts"], 3)  # no attempt added
        self.assertEqual(after["tb41_capfix"]["count"], 2)  # cad-model in attempts 1 and 2; music-harmony ungraded
        self.assertEqual(after["tb41_capfix"]["date"], "2027-01-01")
        s1, s2, s3 = before["tb41_attempt_scores"]
        self.assertEqual(after["tb41_attempt_scores"], [round(s1 + 2.0, 1), round(s2 + 2.0, 1), s3])
        self.assertEqual(after["tb41_run_max_tokens"]["capfix-tb41-a1-api-dsf-max-fix"], 32768)  # no field in the stub
        build = next(m["value"] for m in data["meta"] if m["label"] == "build")
        self.assertIn("rerun at 128k and replace the originals (user 2027-01-01) for " + after["model"], build)

    def test_rerun_of_a_missing_attempt_adds_none(self):
        files = self.base()
        del files["rep3-tb41-pi-api-dsf-max"]
        files["capfix-tb41-a3-api-dsf-max-fix"] = _res({"cad-model": _graded(1.0)})
        row, _ = self.build(files)
        self.assertEqual(row["tb41_attempts"], 2)
        self.assertNotIn("tb41_capfix", row)
        self.assertNotIn("capfix-tb41-a3-api-dsf-max-fix", row["tb41_runs"])


if __name__ == "__main__":
    unittest.main()
