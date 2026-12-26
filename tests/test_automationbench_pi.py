"""AutomationBench with Pi (evals/api/ab_pi.py, local.py AGENT=pi): Pi's event stream read into auto-bench's export fields,
the tool-output cap, the auto-bench -> ab_pi.py command swap, the probe suite and its job settings."""
import importlib.util
import json
import types
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, ROOT / path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


ab_pi = _load("ab_pi", "evals/api/ab_pi.py")
local = _load("ab_local_pi", "evals/api/local.py")


def ev(kind, **kw):
    return json.dumps({"type": kind, **kw})


def assistant(content, stop, usage=None, **kw):
    return ev("message_end", message={"role": "assistant", "content": content, "stopReason": stop,
                                      "usage": usage or {"input": 100, "output": 10, "cacheRead": 50, "cacheWrite": 0}, **kw})


CALL = {"type": "toolCall", "id": "c1", "name": "api_fetch", "arguments": {"method": "GET", "url": "https://x/y"}}


class TranscriptTest(unittest.TestCase):
    def test_turns_tokens_and_messages(self):
        tr = ab_pi.Transcript()
        for line in [ev("session", id="s"), ev("message_update", assistantMessageEvent={}),
                     ev("message_end", message={"role": "user", "content": [{"type": "text", "text": "do it"}]}),
                     ev("message_start", message={"role": "assistant"}),
                     assistant([{"type": "thinking", "thinking": "hmm"}, CALL], "toolUse"),
                     ev("message_end", message={"role": "toolResult", "toolCallId": "c1", "content": [{"type": "text", "text": "{}"}]}),
                     ev("compaction_end", reason="threshold", result={"summary": "s", "tokensBefore": 9000,
                                                                     "usage": {"input": 7, "output": 3}}),
                     assistant([{"type": "text", "text": "Done."}], "stop"), "not json"]:
            tr.feed(line)
        self.assertEqual((tr.steps, tr.tool_calls, tr.compactions, tr.stop_reasons), (2, 1, 1, ["tool_calls", "stop"]))
        self.assertEqual(tr.tokens, {"input_tokens": 300, "cached_input_tokens": 100, "output_tokens": 20,
                                     "compaction_tokens": 10})
        roles = [m["role"] for m in tr.messages]
        self.assertEqual(roles, ["user", "assistant", "tool", "system", "assistant"])
        call = json.loads(tr.messages[1]["tool_calls"][0])  # auto-bench's export: tool calls as JSON strings
        self.assertEqual((call["name"], json.loads(call["arguments"])["method"]), ("api_fetch", "GET"))
        self.assertEqual(tr.messages[1]["reasoning_content"], "hmm")
        self.assertIsNone(tr.ended())

    def test_nudge_and_error_endings(self):
        tr = ab_pi.Transcript()
        tr.feed(assistant([{"type": "thinking", "thinking": "..."}], "stop"))
        self.assertEqual((tr.ended(), len(tr.empty), tr.steps), ("empty", 1, 1))
        tr.feed(assistant([], "error", errorMessage="500 the reply does not match the expected peg-native format"))
        self.assertEqual((tr.ended(), tr.steps, tr.stop_reasons[-1]), ("unparsed", 1, "error"))
        self.assertIsNone(tr.server_error())  # the model's unparsable reply, not a server failure: no rerun
        tr.feed(assistant([], "error", errorMessage="Connection error."))
        self.assertEqual((tr.ended(), tr.server_error()), (None, "Connection error."))
        tr.feed(assistant([], "aborted"))  # the step budget's abort: no response, no stop reason
        self.assertEqual((tr.ended(), tr.aborted, len(tr.stop_reasons)), (None, 1, 3))

    def test_truncate(self):
        self.assertEqual(ab_pi.truncate("abc", 5), ("abc", False))
        self.assertEqual(ab_pi.truncate("abcdef", 0), ("abcdef", False))
        text, cut = ab_pi.truncate("x" * 120, 50)
        self.assertTrue(cut and text.startswith("x" * 50) and "120 characters" in text and "x" * 51 not in text)


class CommandSwapTest(unittest.TestCase):
    def test_auto_bench_becomes_ab_pi(self):
        calls = []
        api = types.SimpleNamespace(subprocess=types.SimpleNamespace(run=lambda cmd, *a, **k: calls.append(cmd)))
        done = types.SimpleNamespace(stdout="1.10.0\n")
        with mock.patch.object(local.subprocess, "run", return_value=done) as run, \
                mock.patch.dict(local.os.environ, {"PI_VERSION": "1.10.0", "PI_CONTEXT_WINDOW": "131072"}):
            meta = local.use_pi(api, 65536)
            self.assertEqual(run.call_count, 1)  # the version check; Pi 1.10.0 is there, so no install
            self.assertEqual(local.os.environ["PI_MAX_TOKENS"], "65536")
        self.assertEqual((meta["harness"], meta["pi_version"], meta["pi_context_window"]), ("pi", "1.10.0", "131072"))
        api.subprocess.run(["uv", "run", "--frozen", "auto-bench", "--model", "m", "--toolset", "api"], cwd="x")
        api.subprocess.run(["uv", "run", "--frozen", "python", "-c", "print()"])
        self.assertEqual(calls[0][:4], ["uv", "run", "--frozen", "python"])
        self.assertTrue(calls[0][4].endswith("evals/api/ab_pi.py") and calls[0][5:] == ["--model", "m", "--toolset", "api"])
        self.assertEqual(calls[1], ["uv", "run", "--frozen", "python", "-c", "print()"])

    def test_health_counts_pi_fields(self):
        h = local.health([{"harness": "pi", "steps": 50, "compactions": 2, "truncated_tool_outputs": 1, "pi_retries": 0,
                           "nudges": {"empty": 1, "unparsed": 2}, "stop_reasons": ["tool_calls"], "num_tool_calls": 3},
                          {"harness": "pi", "steps": 3, "compactions": 0, "nudges": {"empty": 0, "unparsed": 0},
                           "stop_reasons": ["stop"], "num_tool_calls": 1}])
        self.assertEqual((h["compactions"], h["tasks_compacted"], h["truncated_tool_outputs"], h["empty_nudges"],
                          h["unparsed_nudges"], h["step_cap"]), (2, 1, 1, 1, 2, 1))


class WiringTest(unittest.TestCase):
    def test_extension_matches_bridge(self):
        ts = (ROOT / "evals/api/ab_pi_tools.ts").read_text()
        for var in ("AB_PI_TOOLS", "AB_PI_SYSTEM", "AB_PI_BRIDGE", "AB_PI_TASK", "AB_PI_MAX_STEPS", "AB_PI_STEPS_DONE"):
            self.assertIn(var, ts)
            self.assertIn(var, (ROOT / "evals/api/ab_pi.py").read_text())
        self.assertIn("--no-builtin-tools", ab_pi.PI_FLAGS)
        archive = (ROOT / "scripts/job_archive.txt").read_text().split()
        self.assertTrue({"evals/api/ab_pi.py", "evals/api/ab_pi_tools.ts", "evals/api/local.py"} <= set(archive))

    def test_probe_suite(self):
        from scripts.queue_suites import SUITES, parse_settings

        cfg = SUITES["ab-pi-probe"]
        env = parse_settings(cfg["env"])
        self.assertEqual((env["BENCHMARK"], env["AGENT"], env["TRACES_REPO"]),
                         ("automationbench", "pi", "OpenEvals/automationbench-local-results"))
        self.assertTrue(cfg["priority"] and cfg["diagnostic"])
        self.assertEqual([(k, parse_settings(s)["JOB_FLAVOR"], p) for k, s, p in cfg["rows"]], [("qwen4-q8", "rtx-pro-6000", 1)])

    def test_top30_suite(self):
        from scripts.queue_suites import AB_TOP30, SUITES, parse_settings

        cfg, ref = SUITES["ab-pi-top30"], SUITES["ab-top30"]
        self.assertEqual(parse_settings(cfg["env"])["AGENT"], "pi")
        self.assertFalse(cfg["priority"] or cfg["diagnostic"])
        rows = {k: s for k, s, _ in cfg["rows"]}
        self.assertEqual(set(rows), {"dsf-q2kxl", *AB_TOP30})
        self.assertTrue(all(rows[k] == s for k, s, _ in ref["rows"]))
        self.assertEqual(parse_settings(rows["dsf-q2kxl"])["N_CONCURRENT"], "6")

    def test_no_port_exposed_for_automationbench(self):
        sh = (ROOT / "scripts/launch_job.sh").read_text()
        self.assertIn('"$BENCHMARK" != automationbench ]]; then\n  EXPOSE_ARGS=(--expose 8080)', sh)


if __name__ == "__main__":
    unittest.main()
