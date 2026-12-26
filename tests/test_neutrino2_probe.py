"""Neutrino-2 probe suite and the chat mode of scripts/bench_openai.py (used by scripts/serve_fermion.sh)."""

import http.server
import json
import threading
import unittest

from scripts import bench_openai


class _Chat(http.server.BaseHTTPRequestHandler):
    seen: list = []

    def log_message(self, *a):
        pass

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        type(self).seen.append((self.path, body))
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.end_headers()
        chunks = [b": keep-alive\n\n"]
        chunks += [b"data: " + json.dumps({"choices": [{"delta": {k: "x"}}]}).encode() + b"\n\n"
                   for k in ("reasoning_content", "content", "content")]
        chunks.append(b"data: " + json.dumps({"choices": [], "usage": {"completion_tokens": 9}}).encode() + b"\n\n")
        chunks.append(b"data: [DONE]\n\n")
        for c in chunks:
            self.wfile.write(c)
            self.wfile.flush()


class BenchChatTest(unittest.TestCase):
    def test_chat_counts_usage_tokens_and_skips_keepalives(self):
        srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _Chat)
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        try:
            out = [None]
            bench_openai.one(f"http://127.0.0.1:{srv.server_port}", "hello", 64, out, 0, chat=True, effort="none",
                             model="m")
        finally:
            srv.shutdown()
        path, body = _Chat.seen[-1]
        self.assertEqual(path, "/v1/chat/completions")
        self.assertEqual((body["model"], body["reasoning_effort"], body["max_tokens"]), ("m", "none", 64))
        self.assertTrue(body["stream"] and body["stream_options"]["include_usage"])
        self.assertEqual((out[0]["chunks"], out[0]["tokens"]), (3, 9))


class Neutrino2ProbeSuiteTest(unittest.TestCase):
    def test_probe_is_one_diagnostic_rtx_job_on_the_sabi_probe_tasks(self):
        from scripts.queue_suites import SABI_PROBE_TASKS, SUITES, parse_settings
        cfg = SUITES["n2-probe"]
        self.assertTrue(cfg["priority"] and cfg["diagnostic"])
        self.assertEqual([r[0] for r in cfg["rows"]], ["neutrino2"])
        env = parse_settings(cfg["rows"][0][1])
        self.assertEqual(env["TASKS"].split(","), list(SABI_PROBE_TASKS))
        self.assertEqual((env["JOB_FLAVOR"], env["N_CONCURRENT"], env["FERMION_MODEL"]), ("rtx-pro-6000", "4", "neutrino-2"))
        self.assertIn("--concurrency 1,4", env["FERMION_PREBENCH_ARGS"])
        self.assertIn("JOB_TIMEOUT=10h", cfg["env"])
        # the row stays out of every eval suite until the probe is clean
        others = [s for s, c in SUITES.items() if s != "n2-probe" and any(r[0] == "neutrino2" for r in c.get("rows", []))]
        self.assertEqual(others, [])

    def test_serve_script_defaults(self):
        src = open("scripts/serve_fermion.sh").read()
        self.assertIn('fermion-research==${FERMION_VERSION:-0.3.37}', src)
        self.assertIn('FERMION_TOOL_ARGS_REPAIR="${FERMION_TOOL_ARGS_REPAIR:-0}"', src)
        self.assertIn('FERMION_TOOL_LOOP_CUT="${FERMION_TOOL_LOOP_CUT:-0}"', src)
        self.assertIn('--kv "${FERMION_KV:-fp16}"', src)
        self.assertIn("--stuck-detector off", src)
        launch = open("scripts/launch_job.sh").read()
        for v in ("FERMION_PREBENCH_ARGS", "FERMION_KV", "FERMION_PARALLEL", "FERMION_TOOL_ARGS_REPAIR"):
            self.assertIn(f" {v} ", launch)


if __name__ == "__main__":
    unittest.main()
