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

    def test_top30_suite(self):
        from harbor_hf import models
        from scripts.queue_suites import SUITES, parse_settings

        cfg = SUITES["ab-top30"]
        env = parse_settings(cfg["env"])
        self.assertEqual((env["BENCHMARK"], env["TRACES_REPO"]), ("automationbench", "OpenEvals/automationbench-local-results"))
        self.assertFalse(cfg["priority"] or cfg["diagnostic"] or cfg.get("defer"))
        keys = [k for k, _, _ in cfg["rows"]]
        self.assertEqual(len(keys), 29)
        self.assertNotIn("dsf-q2kxl", keys)  # its ab-probe run counts
        first = {k: parse_settings(s) for k, s, _ in models.rows(*keys)}
        flavors = []
        for k, s, p in cfg["rows"]:
            e = parse_settings(s)
            self.assertEqual(p, 1)
            # Same serving as the row's first Pi attempt; only the slots of API / 2-GPU DeepSeek rows change.
            self.assertEqual({x: v for x, v in e.items() if x != "N_CONCURRENT"},
                             {x: v for x, v in first[k].items() if x != "N_CONCURRENT"}, k)
            six = k.startswith("api-") or e.get("JOB_FLAVOR", "").endswith("x2")
            self.assertEqual(e["N_CONCURRENT"], "6" if six else first[k]["N_CONCURRENT"], k)
            self.assertEqual(e.get("REASONING_EFFORT"), "high" if k == "nemo-mxfp4" else None, k)
            flavors.append(e.get("JOB_FLAVOR", "cpu-basic"))
        order = ["cpu-basic", "rtx-pro-6000", "rtx-pro-6000x2", "h200", "h200x2"]
        self.assertEqual(flavors, sorted(flavors, key=order.index))
        self.assertEqual(flavors.count("h200x2"), 4)
        self.assertEqual(flavors.count("cpu-basic"), 2)


class ApiRowTest(unittest.TestCase):
    def test_router_when_nothing_is_served(self):
        import os
        import tempfile
        import types
        from unittest import mock

        seen = {}

        def run_ab(args, meta):
            seen.update(model=args.model_id, conc=args.concurrency, meta=meta)
            Path("api-results", args.run, "attempt-1").mkdir(parents=True)
            return 0

        fake = types.SimpleNamespace(ROUTER="https://router.huggingface.co/v1", AUTOBENCH_REV="x", run_automationbench=run_ab)
        env = {"MODEL_ID": "zai-org/GLM-5.4", "PROVIDER": "modal", "TRACES_REPO": "OpenEvals/automationbench-local-results",
               "JOB_NAME": "ab-top30-api-glm54", "N_CONCURRENT": "6", "HF_BILL_TO": "huggingface",
               "AB_WORKDIR": tempfile.mkdtemp(), "AB_HEALTH_INTERVAL": "3600"}
        cwd = os.getcwd()
        try:
            with mock.patch.dict(os.environ, env), mock.patch.dict(os.environ, {"MODEL_BASE_URL": ""}), \
                    mock.patch("harbor_hf.run.router_preflight") as pre, \
                    mock.patch("harbor_hf.reasoning_history.preflight") as rh, \
                    mock.patch.object(local, "load_api_run", return_value=fake), mock.patch("huggingface_hub.HfApi"):
                self.assertEqual(local.main(), 0)
                self.assertEqual(os.environ.get("HF_BILL_TO"), "huggingface")  # billed like the Pi run
        finally:
            os.chdir(cwd)
        pre.assert_called_once_with("zai-org/GLM-5.4:modal", None)
        self.assertEqual(rh.call_args.args[:2], (None, None))
        self.assertEqual(fake.ROUTER, "https://router.huggingface.co/v1")
        self.assertEqual((seen["model"], seen["conc"], seen["meta"]["provider"]), ("zai-org/GLM-5.4:modal", 6, "modal"))


if __name__ == "__main__":
    unittest.main()
