"""scripts/build_ab_json.py: the AutomationBench (preview) board, Pi runs only, scored at 300/300."""
import gzip
import json
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import build_ab_json as ab  # noqa: E402


def write_run(base: Path, run: str, domains, passed_per_domain=25, harness="pi", names=None, summary=True, extra=None):
    d = base / run / "attempt-1"
    d.mkdir(parents=True, exist_ok=True)
    n = 0
    for dom in domains:
        tasks = names[dom] if names else [f"{dom}.task{i:02d}" for i in range(50)]
        slim = [{"name": t, "score": 1.0 if i < passed_per_domain else 0.5, "passed": i < passed_per_domain, "steps": 10 + (i == 0) * 40,
                 "input_tokens": 1000, "cached_input_tokens": 600, "output_tokens": 100, "model_time_s": 50.0,
                 "stop_reasons": ["tool_calls", "stop"]} for i, t in enumerate(tasks)]
        (d / f"{dom}.json").write_text(json.dumps(slim))
        with gzip.open(d / f"{dom}-full.json.gz", "wt") as f:
            json.dump({"tasks": [{"name": t, "wall_s": 120.0, "messages": ["secret prompt"]} for t in tasks]}, f)
        n += len(tasks)
    if summary:
        (d / "summary.json").write_text(json.dumps({"harness": harness, "subset": ab.SUBSET, "revision": ab.REVISION,
                                                    "tasks": n, "tasks_expected": (extra or {}).get("tasks_expected", 300)}))


def spec(*keys):
    from scripts.build_leaderboard.runs import suite_entries
    es = {e["key"]: e for e in suite_entries(ab.SUITE)}
    return [(k, es[k], ab.RUNS.get(k, [f"{ab.SUITE}-{k}"])) for k in keys]


def job(name, flavor, secs, stage="COMPLETED"):
    return types.SimpleNamespace(environment={"JOB_NAME": name}, flavor=flavor, durations=types.SimpleNamespace(running_secs=secs),
                                 status=types.SimpleNamespace(stage=stage))


class BuildAbTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.base = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def build(self, keys, jobs=None):
        with mock.patch.object(ab, "rows_spec", return_value=spec(*keys)):
            return ab.build(self.base, ab.job_index(jobs) if jobs is not None else None, "rev")

    def test_done_row_scores_wilson_cost_and_no_task_contents(self):
        write_run(self.base, "ab-pi-top30-muse15-q8", ab.DOMAINS)
        data = self.build(["muse15-q8"], [job("ab-pi-top30-muse15-q8", "h200", 3600), job("ab-pi-top30-muse15-q8", "h200x2", 1800),
                                          job("other", "h200", 99999)])
        r = data["rows"][0]
        self.assertEqual((r["ab_status"], r["ab_score"], r["ab_passed"], r["ab_scored"]), ("done", 50.0, 150, 300))
        self.assertEqual([r["ab_ci_low"], r["ab_ci_high"]], ab.ab_merge.wilson(0.5, 300))
        self.assertEqual(r["ab_partial"], 75.0)
        self.assertEqual(r["ab_domains"], {d: 50.0 for d in ab.DOMAINS})
        self.assertEqual((r["ab_step_cap"], r["ab_minutes"], r["ab_input_tokens_per_task"]), (6, 2.0, 1000))
        # 1 h on 1 H200 + 0.5 h on 2 H200 = 2 GPU-h at $5/h, over 300 tasks
        self.assertEqual((r["ab_gpu_hours"], r["cost_per_task"]), (2.0, round(10 / 300, 4)))
        text = json.dumps(data)
        self.assertNotIn("task0", text)
        self.assertNotIn("secret", text)

    def test_unfinished_rows_have_no_score(self):
        write_run(self.base, "ab-pi-top30-muse15-q8", ab.DOMAINS[:4])
        write_run(self.base, "ab-pi-top30-muse15-q4", ab.DOMAINS[:5])
        data = self.build(["muse15-q8", "muse15-q4", "q38fn-q2"], [job("ab-pi-top30-muse15-q8", "h200", None, "RUNNING")])
        by = {r["ab_runs"][0] if r["ab_runs"] else "none": r for r in data["rows"]}
        self.assertEqual((by["ab-pi-top30-muse15-q8"]["ab_status"], by["ab-pi-top30-muse15-q8"]["ab_scored"]), ("running", 200))
        self.assertEqual(by["ab-pi-top30-muse15-q4"]["ab_status"], "incomplete")
        self.assertEqual(by["none"]["ab_status"], "queued")
        self.assertTrue(all(r["ab_score"] is None for r in data["rows"]))

    def test_api_row_waits_for_fix_and_merged_summary(self):
        names = {d: [f"{d}.task{i:02d}" for i in range(50)] for d in ab.DOMAINS}
        write_run(self.base, "ab-pi-top30-api-dsf", ab.DOMAINS, passed_per_domain=20, names=names)
        r = self.build(["api-dsf"])["rows"][0]
        self.assertEqual(r["ab_status"], "incomplete")  # no fix run yet
        write_run(self.base, "ab-pi-top30-api-dsf-fix", ["hr"], passed_per_domain=50, names={"hr": names["hr"][40:]},
                  extra={"tasks_expected": 10})
        self.assertIsNone(self.build(["api-dsf"])["rows"][0]["ab_score"])  # no merged-summary.json yet
        (self.base / "ab-pi-top30-api-dsf-fix/attempt-1/merged-summary.json").write_text(json.dumps({"tasks": 300, "pass_rate": 43.3}))
        r = self.build(["api-dsf"])["rows"][0]
        self.assertEqual((r["ab_status"], r["ab_passed"], r["ab_domains"]["hr"]), ("done", 130, 60.0))
        self.assertEqual(r["cost_basis"], "API tokens at router list prices")
        # 400 uncached + 600 cached input, 100 output tokens per task at inferact-vllm's (0.90, 0.085, 3.65) $/M (the queue entry's
        # PROVIDER: the summary here records none)
        self.assertEqual(r["ab_provider"], "inferact-vllm")
        self.assertAlmostEqual(r["cost_per_task"], round((400 * 0.90 + 600 * 0.085 + 100 * 3.65) / 1e6, 4))
        (self.base / "ab-pi-top30-api-dsf-fix/attempt-1/merged-summary.json").write_text(json.dumps({"tasks": 300, "pass_rate": 61.0}))
        with self.assertRaises(SystemExit):
            self.build(["api-dsf"])

    def test_auto_bench_run_is_refused(self):
        write_run(self.base, "ab-pi-top30-muse15-q8", ab.DOMAINS, harness="auto-bench")
        with self.assertRaises(SystemExit):
            self.build(["muse15-q8"])

    def test_expected_rows(self):
        rows = {k: runs for k, _, runs in ab.rows_spec()}
        self.assertEqual(rows["muse15meta-nvfp4"], ["ab-pi-top30-r2-muse15meta-nvfp4"])
        self.assertEqual(rows["qwen4-q8"], ["ab-pi-probe-qwen4-q8"])
        self.assertEqual(rows["api-dsf"], ["ab-pi-top30-api-dsf", "ab-pi-top30-api-dsf-fix"])
        self.assertTrue(all(not r.startswith(("ab-top30", "ab-probe")) for runs in rows.values() for r in runs))
        self.assertEqual(len({k for k, _, _ in ab.rows_spec(extra=False)}), 31)
        extra = [(k, e, runs) for k, e, runs in ab.rows_spec() if e.get("extra")]
        # build_ab_json.ATTEMPT_RUNS moves a row's attempt 1 (2026-12-30 ~21:40: the Ora 2.5bpw v2 row reads ab-pi-rep2-muse15ora-2p5)
        self.assertTrue(extra and all(runs[0] in (f"{s}-{k}" for s in ab.EXTRA_SUITES) or runs[:1] == ab.attempt_runs(k, 1)
                                      for k, _, runs in extra))
        self.assertEqual(len(rows), 31 + len(extra))

    def test_extra_rows_only_when_done(self):
        write_run(self.base, "ab-pi-rest-qwen4-q4", ab.DOMAINS)
        write_run(self.base, "ab-pi-rest-qwen4-q2", ab.DOMAINS[:3])
        spec = [x for x in ab.rows_spec() if x[0] in ("qwen4-q4", "qwen4-q2")]
        self.assertEqual(len(spec), 2)
        with mock.patch.object(ab, "rows_spec", return_value=spec):
            rows = ab.build(self.base, None)["rows"]
        self.assertEqual([r["ab_status"] for r in rows], ["done"])


if __name__ == "__main__":
    unittest.main()
