"""AutomationBench on our own serving (evals/api/local.py, suite ab-probe): wiring and tool-call health counts."""
import importlib.util
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("ab_local", ROOT / "evals" / "api" / "local.py")
local = importlib.util.module_from_spec(spec)
spec.loader.exec_module(local)


class HealthTest(unittest.TestCase):
    def test_counts(self):
        tasks = [
            {"num_tool_calls": 5, "steps": 6, "stop_reasons": ["tool_calls", "stop"],
             "messages": [{"role": "assistant", "content": "", "tool_calls": [{"id": "1"}]},
                          {"role": "assistant", "content": "done"}]},
            {"num_tool_calls": 0, "steps": 50, "stop_reasons": ["length"], "errors": ["boom"], "empty_responses": [1, 2],
             "messages": [{"role": "assistant", "content": '<tool_call>{"name": "x"}</tool_call>'},
                          {"role": "user", "content": "<tool_call>"}]},
        ]
        h = local.health(tasks)
        self.assertEqual((h["tasks"], h["tasks_with_errors"], h["empty_replies"], h["tasks_with_empty_replies"]), (2, 1, 2, 1))
        self.assertEqual((h["tasks_without_tool_calls"], h["step_cap"]), (1, 1))
        self.assertEqual((h["raw_tool_markup_messages"], h["tasks_with_raw_tool_markup"]), (1, 1))
        self.assertEqual(h["last_stop"], {"stop": 1, "length": 1})

    def test_server_log_parse_errors(self):
        import tempfile

        with tempfile.NamedTemporaryFile("w", suffix=".log", delete=False) as f:
            f.write("ok\nmessage does not match the expected peg-native format\nError in extracting tool call from response\n")
        self.assertEqual(local.count_parse_errors(f.name), 2)
        self.assertIsNone(local.count_parse_errors("/nonexistent.log"))


class WiringTest(unittest.TestCase):
    def test_run_benchmark_dispatches_and_archive_ships_it(self):
        self.assertIn("evals/api/local.py", (ROOT / "scripts" / "run_benchmark.sh").read_text())
        self.assertIn("evals/api/local.py", (ROOT / "scripts" / "job_archive.txt").read_text().split())
        self.assertIn('"${SERVE_TOOLS:-}" == 1', (ROOT / "scripts" / "serve_vllm.sh").read_text())

    def test_probe_suite(self):
        from scripts.queue_suites import SUITES, parse_settings

        cfg = SUITES["ab-probe"]
        env = parse_settings(cfg["env"])
        self.assertEqual(env["BENCHMARK"], "automationbench")
        self.assertTrue(env["TRACES_REPO"].startswith("OpenEvals/"))
        self.assertTrue(cfg["priority"] and cfg["diagnostic"])
        rows = {k: (parse_settings(s), p) for k, s, p in cfg["rows"]}
        self.assertEqual(set(rows), {"nanb43-bf16v", "qwen4-q8", "dsf-q2kxl"})
        self.assertEqual({k: (e["JOB_FLAVOR"], p) for k, (e, p) in rows.items()},
                         {"nanb43-bf16v": ("rtx-pro-6000", 1), "qwen4-q8": ("rtx-pro-6000", 1), "dsf-q2kxl": ("h200x2", 1)})


if __name__ == "__main__":
    unittest.main()
