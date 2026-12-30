"""What counts as a model failure and what stays ungraded, on made-up runs (no network)."""
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
import build_tb_json  # noqa: E402
import grade_results_json  # noqa: E402

from harbor_hf import benchmark, grading, live, scoring  # noqa: E402

IDS = [f"task-{c}" for c in "abcde"]


def entry(*rewards, errors=()):
    return {"rewards": list(rewards), "errors": [{"error": e} for e in errors]}


class RunsCase(unittest.TestCase):
    """Serves self.runs = {run: {task: entry}} in place of the traces dataset."""

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.runs = {}

        def download(repo, name, **_):
            path = Path(tmp.name) / name.replace("/", "_")
            path.write_text(json.dumps({"tasks": self.runs[name[len("results/"):-len(".json")]]}))
            return str(path)
        p = patch.object(scoring, "hf_hub_download", download)
        p.start()
        self.addCleanup(p.stop)
        scoring.load_tasks.cache_clear()
        self.addCleanup(scoring.load_tasks.cache_clear)


class GradingTest(RunsCase):
    def grade(self, *attempts):
        return scoring.grade_row("repo", list(attempts), IDS)

    def test_partial_repeat_reports_progress_without_changing_coverage(self):
        attempts = [
            [{"task-a": entry(1), "task-b": entry(errors=["RuntimeError"])}],
            [{"task-b": entry(errors=["AgentTimeoutError"]), "task-c": entry(errors=["RuntimeError"])}],
            [{"task-a": entry(0), "task-d": entry(1)}],
        ]
        row = grading.grade_runs(attempts, IDS, min_repeat=2)
        self.assertEqual(row.attempts, [{"task-a": 1}, {"task-b": 0}, {"task-a": 0, "task-d": 1}])
        self.assertEqual(row.per_task, {"task-a": [1, 0], "task-d": [1]})
        self.assertEqual(row.infra, {"task-b": ["RuntimeError"]})
        self.assertEqual(row.agent_timeouts, 0)

    def test_short_ids_and_truncated_names(self):
        ids = ["app", "apple", "pear"]
        self.runs["r"] = {"app": entry(1), "pe": entry(0), "ap": entry(0), "unknown": entry(1)}
        row = scoring.grade_row("repo", [["r"]], ids)
        self.assertEqual(row.per_task, {"app": [1], "pear": [0]})
        with self.assertRaisesRegex(SystemExit, "cannot map result key 'ap'"):
            scoring.combine("repo", ["r"], ids, [], [], [])
        self.runs["fix"] = {"app": entry(0), "pe": entry(1)}
        chosen = scoring.combine("repo", ["fix"], ids, ["fix:pe"], [], [])
        self.assertEqual(chosen["pear"], ("fix", [1]))

    def test_infrastructure_failure_leaves_the_denominator(self):
        self.runs["r"] = {"task-a": entry(1.0), "task-b": entry(0.0), "task-c": entry(1.0),
                          "task-d": entry(errors=["RuntimeError"])}   # task-e never ran
        g = self.grade(["r"])
        self.assertAlmostEqual(g.score, 200 / 3)
        self.assertAlmostEqual(g.zero_filled_score, 40)
        self.assertEqual(g.fields(), {"graded_tasks": 3, "unscored_tasks": 2, "infra_errors": 1, "agent_timeouts": 0})

    def test_model_failures_without_a_reward_count_zero(self):
        for exc in ("AgentTimeoutError", "ContextWindowExceededError", "OutputLengthExceededError"):
            with self.subTest(exc):
                scoring.load_tasks.cache_clear()
                self.runs["r"] = {"task-a": entry(1.0), "task-b": entry(errors=[exc])}
                g = self.grade(["r"])
                self.assertEqual((g.score, g.graded, g.agent_timeouts), (50, 2, 1))

    def test_other_timeouts_are_infrastructure(self):
        for exc in ("VerifierTimeoutError", "AgentSetupTimeoutError", "EnvironmentStartTimeoutError"):
            self.assertEqual(grading.rewards(entry(errors=[exc])), [])

    def test_rerun_replaces_a_crash_but_a_crashed_rerun_replaces_nothing(self):
        self.runs["first"] = {"task-a": entry(errors=["RuntimeError"]), "task-b": entry(1.0)}
        self.runs["fix"] = {"task-a": entry(1.0), "task-b": entry(errors=["RuntimeError"])}
        g = self.grade(["first", "fix"])
        self.assertEqual((g.score, g.graded, g.infra), (100, 2, {}))

    def test_attempts_average_over_those_that_graded(self):
        self.runs["a1"] = {"task-a": entry(1.0), "task-b": entry(1.0)}
        self.runs["a2"] = {"task-a": entry(0.0), "task-b": entry(errors=["RuntimeError"])}
        g = self.grade(["a1"], ["a2"])
        self.assertEqual(g.per_task, {"task-a": [1.0, 0.0], "task-b": [1.0]})
        self.assertEqual(g.score, 75)

    def test_listed_server_crashes_are_ungraded_in_every_reader(self):
        run, tasks = next(iter(grading.server_error_trials().items()))
        task = sorted(tasks)[0]
        self.runs[run] = self.runs[f"{run}-seg1"] = {task: entry(0.0), "other": entry(1.0)}
        for name in (run, f"{run}-seg1"):
            self.assertEqual(scoring.load("repo", name), {task: [], "other": [1.0]})

    def test_t_quantile(self):
        for df, t in ((47, 2.0117), (49, 2.0096), (87, 1.9876), (112, 1.9814)):
            self.assertAlmostEqual(grading.t975(df), t, places=3)

    def test_live_summary_keeps_the_exception_of_a_graded_trial(self):
        with tempfile.TemporaryDirectory() as tmp:
            for name, res in {
                "t1__x": {"exception_info": {"exception_type": "AgentTimeoutError"},
                          "verifier_result": {"rewards": {"reward": 1.0}}},
                "t2__x": {"exception_info": {"exception_type": "RuntimeError", "exception_message": "dead"}},
            }.items():
                (Path(tmp) / name).mkdir()
                (Path(tmp) / name / "result.json").write_text(json.dumps({"finished_at": "now", **res}))
            tasks = live.summarize(Path(tmp))["tasks"]
        self.assertEqual(grading.rewards(tasks["t1"]), [1.0])
        self.assertEqual(tasks["t1"]["graded_errors"][0]["error"], "AgentTimeoutError")
        self.assertEqual((grading.rewards(tasks["t2"]), grading.infra_errors(tasks["t2"])), ([], ["RuntimeError"]))


class BoardTest(unittest.TestCase):
    def setUp(self):
        self.runs = {}

    def results(self):
        directory = Path(self.enterContext(tempfile.TemporaryDirectory()))
        for name, tasks in self.runs.items():
            (directory / f"{name}.json").write_text(json.dumps({"tasks": tasks}))
        return build_tb_json.Results("test", local=directory)

    def test_tb41_row(self):
        ids = [l for l in (build_tb_json.ROOT / "harbor_hf/benchmarks/subsets/terminal-bench-4.1-50.txt").read_text().split()]
        entry1 = {"key": "qwen4-q8", "flavor": "h200", "env": {"GGUF_QUANT": "Q8_0"}}
        self.runs["tb41-pv-qwen4-q8"] = ({t: entry(1.0) for t in ids[:12]} | {t: entry(0.0) for t in ids[12:47]}
                                         | {ids[47]: entry(errors=["AgentTimeoutError"]),
                                            ids[48]: entry(errors=["RuntimeError"]),
                                            ids[49]: entry(errors=["VerifierTimeoutError"])})
        with patch.object(build_tb_json, "queue_rows", return_value=[("qwen4-q8", "tb41-pv-qwen4-q8", entry1),
                                                                     ("qwen4-q4", "tb41-pv-qwen4-q4", entry1)]), \
             patch.object(benchmark, "load"):
            data, changes = build_tb_json.build("tb41", set(), self.results())
        row, queued = data["rows"]
        self.assertEqual((row["tb41_score"], row["tb41_status"], row["tb41_scored"]), (25.0, "done", 48))
        self.assertEqual({k: row[f"tb41_{k}"] for k in ("graded_tasks", "unscored_tasks", "infra_errors", "agent_timeouts")},
                         {"graded_tasks": 48, "unscored_tasks": 2, "infra_errors": 2, "agent_timeouts": 1})
        self.assertEqual((queued["tb41_graded_tasks"], queued["tb41_unscored_tasks"]), (0, 50))
        self.assertEqual([c[1:3] for c in changes], [(24.0, 25.0)])

    def test_second_attempt_does_not_change_first_attempt_eligibility(self):
        ids = (build_tb_json.ROOT / "harbor_hf/benchmarks/subsets/terminal-bench-4.1-50.txt").read_text().split()
        model = {"key": "qwen4-q8", "flavor": "h200", "env": {"GGUF_QUANT": "Q8_0"}}
        self.runs["tb41-pv-qwen4-q8"] = {t: entry(0.0) for t in ids[:47]}
        self.runs["tb41-pv2-qwen4-q8"] = {t: entry(1.0) for t in ids}
        with patch.object(build_tb_json, "queue_rows", return_value=[("qwen4-q8", "tb41-pv-qwen4-q8", model)]), \
             patch.object(benchmark, "load"):
            data, _ = build_tb_json.build("tb41", set(), self.results())
        row, = data["rows"]
        self.assertEqual((row["tb41_r1_mean"], row["tb41_scored_r1"], row["tb41_scored"]), (0.0, 47, 50))
        self.assertEqual(row["tb41_status"], "incomplete")
        self.assertIsNone(row["tb41_score"])

    def test_third_tb41_attempt_is_read_after_the_second(self):
        ids = (build_tb_json.ROOT / "harbor_hf/benchmarks/subsets/terminal-bench-4.1-50.txt").read_text().split()
        model = {"key": "qwen4-q8", "flavor": "h200", "env": {"GGUF_QUANT": "Q8_0"}}
        self.runs["tb41-pv-qwen4-q8"] = {t: entry(0.0) for t in ids}
        self.runs["tb41-pv2-qwen4-q8"] = {t: entry(1.0) for t in ids[:10]} | {t: entry(0.0) for t in ids[10:]}
        self.runs["rep3-tb41-pi-qwen4-q8"] = {t: entry(1.0) for t in ids[:5]} | {t: entry(0.0) for t in ids[5:43]}
        self.runs["rep3-tb41-pi-qwen4-q8-fix"] = {t: entry(1.0) for t in ids[45:]}
        with patch.object(build_tb_json, "queue_rows", return_value=[("qwen4-q8", "tb41-pv-qwen4-q8", model)]), \
             patch.object(benchmark, "load"):
            data, _ = build_tb_json.build("tb41", {"rep3-tb41-pi-qwen4-q8-fix"}, self.results())
        row, = data["rows"]
        # attempt 3 has 48 scored with its fix: 5 tasks (0, 1, 1), 5 tasks (0, 1, 0), 5 tasks (0, 0, 1 from the fix), the rest 0
        self.assertEqual(row["tb41_score"], round(100 * (5 * 2 / 3 + 5 / 3 + 5 / 3) / 50, 1))
        self.assertEqual((row["tb41_attempts"], row["tb41_scored_r2"], row["tb41_scored_r3"]), (3, 50, 48))
        self.assertTrue(row["tb41_r2_running"])
        self.assertEqual(row["tb41_runs"], ["tb41-pv-qwen4-q8", "tb41-pv2-qwen4-q8", "rep3-tb41-pi-qwen4-q8",
                                            "rep3-tb41-pi-qwen4-q8-fix"])

    def test_short_tb41_repeat_does_not_count(self):
        # A later attempt counts under the first attempt's threshold (48 of 50 scored): a 43-task attempt 3 is left out.
        ids = (build_tb_json.ROOT / "harbor_hf/benchmarks/subsets/terminal-bench-4.1-50.txt").read_text().split()
        model = {"key": "qwen4-q8", "flavor": "h200", "env": {"GGUF_QUANT": "Q8_0"}}
        self.runs["tb41-pv-qwen4-q8"] = {t: entry(0.0) for t in ids}
        self.runs["tb41-pv2-qwen4-q8"] = {t: entry(0.0) for t in ids[:48]}
        self.runs["rep3-tb41-pi-qwen4-q8"] = {t: entry(1.0) for t in ids[:43]}
        with patch.object(build_tb_json, "queue_rows", return_value=[("qwen4-q8", "tb41-pv-qwen4-q8", model)]), \
             patch.object(benchmark, "load"):
            data, _ = build_tb_json.build("tb41", set(), self.results())
        row, = data["rows"]
        self.assertEqual((row["tb41_score"], row["tb41_attempts"], row["tb41_scored_r2"], row["tb41_scored_r3"]), (0.0, 2, 48, 0))

    def test_rep2_tb41_is_attempt_two_without_a_pv2_run(self):
        ids = (build_tb_json.ROOT / "harbor_hf/benchmarks/subsets/terminal-bench-4.1-50.txt").read_text().split()
        model = {"key": "qwen4-q8", "flavor": "h200", "env": {"GGUF_QUANT": "Q8_0"}}
        self.runs["tb41-pv-qwen4-q8"] = {t: entry(0.0) for t in ids}
        self.runs["rep2-tb41-pi-qwen4-q8"] = {t: entry(1.0) for t in ids}
        with patch.object(build_tb_json, "queue_rows", return_value=[("qwen4-q8", "tb41-pv-qwen4-q8", model)]), \
             patch.object(benchmark, "load"):
            data, _ = build_tb_json.build("tb41", set(), self.results())
        row, = data["rows"]
        self.assertEqual((row["tb41_score"], row["tb41_attempts"], row["tb41_scored_r3"]), (50.0, 2, 0))

    def test_deepswe_rows(self):
        self.runs["r"] = {"task-a": entry(1.0), "task-b": entry(0.0), "task-c": entry(errors=["RuntimeError"])}
        data = {"rows": [{"model": "M", "passed": 1, "total": 5, "pass_rate": 20.0, "org": "x"},
                         {"model": "N", "passed": 2, "total": 5, "pass_rate": 40.0},
                         {"model": "O", "passed": 3, "total": 5, "pass_rate": 60.0, "ci_low": 1.0}]}
        changes, mismatched = grade_results_json.regrade(data, {"M": ["r"], "O": ["r"]}, IDS, results=self.results())
        self.assertEqual(data["rows"][0], {"model": "M", "passed": 1, "total": 5, "pass_rate": 50.0, "org": "x",
                                           "ci_low": 9.5, "ci_high": 90.5,
                                           "graded_tasks": 2, "unscored_tasks": 3, "infra_errors": 1, "agent_timeouts": 0})
        self.assertEqual(data["rows"][1]["graded_tasks"], None)
        self.assertEqual(data["rows"][1]["pass_rate"], 40.0)
        self.assertEqual(changes, [("M", 20.0, 50.0, 2)])
        # other runs than the published score's: the row keeps its numbers until someone names its runs
        self.assertEqual((mismatched, data["rows"][2]), ([("O", 3, 1)], {"model": "O", "passed": 3, "total": 5, "pass_rate": 60.0,
                                                                        "ci_low": 1.0, "graded_tasks": None}))
        grade_results_json.regrade(data, {"O": ["r"]}, IDS, {"O"}, results=self.results())
        self.assertEqual((data["rows"][2]["passed"], data["rows"][2]["graded_tasks"]), (1, 2))

    def test_deepswe_row_ungraded_as_failed(self):
        # runs.DEEPSWE_UNGRADED_AS_FAILED rows (user decisions): pass rate and Wilson interval over all tasks
        self.runs["r"] = {"task-a": entry(0.0), "task-b": entry(0.0), "task-c": entry(errors=["RuntimeError"])}
        data = {"rows": [{"model": "M", "passed": 0, "total": 5, "pass_rate": 0.0}]}
        grade_results_json.regrade(data, {"M": ["r"]}, IDS, results=self.results(), as_failed={"M"})
        lo, hi = grading.wilson(0.0, 5)
        self.assertEqual(data["rows"][0], {"model": "M", "passed": 0, "total": 5, "pass_rate": 0.0,
                                           "ci_low": round(100 * lo, 1), "ci_high": round(100 * hi, 1),
                                           "graded_tasks": 2, "unscored_tasks": 3, "infra_errors": 1, "agent_timeouts": 0,
                                           "counted_failed": 3})

    def test_ungraded_as_failed(self):
        row = grading.Row(["a", "b", "c"], {"a": [1.0]})
        full = grading.ungraded_as_failed(row)
        self.assertEqual((full.per_task, round(full.score, 6), full.counted_failed), ({"a": [1.0], "b": [0.0], "c": [0.0]}, 33.333333, 2))
        self.assertEqual(full.fields(), {"graded_tasks": 1, "unscored_tasks": 2, "infra_errors": 0, "agent_timeouts": 0,
                                         "counted_failed": 2})
        self.assertNotIn("counted_failed", row.fields())

    def test_neutrino2_board_row_is_failed_over_113(self):
        names = grade_results_json.ungraded_as_failed([{"model": "Neutrino-2 1.45 bpw (fermion, high, Pi)", "harness": "Pi"},
                                                       {"model": "LFM3-1.7B Q4_K_M (llama.cpp, Pi)", "harness": "Pi"}])
        self.assertEqual(names, {"Neutrino-2 1.45 bpw (fermion, high, Pi)"})

    def test_wilson(self):   # PLAN.md: 83 of 113 published as 73.5 (64.6 to 80.7)
        self.assertEqual([round(100 * x, 1) for x in grading.wilson(83 / 113, 113)], [64.6, 80.7])


if __name__ == "__main__":
    unittest.main()
