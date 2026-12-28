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
        # the probe came back clean (2026-12-26): the row's only eval suites are its first attempts
        others = [s for s, c in SUITES.items() if s != "n2-probe" and any(r[0] == "neutrino2" for r in c.get("rows", []))]
        self.assertEqual(sorted(others), ["n2-deepswe-pi", "n2-tb21-pi"])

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


class Neutrino2FullRunTest(unittest.TestCase):
    """2026-12-26: full first attempts on DeepSWE (4 parts) and TB 2.1 with the probe's settings."""

    def test_suites_use_the_probe_settings(self):
        from scripts.queue_suites import SUITES, parse_settings
        probe = parse_settings(SUITES["n2-probe"]["rows"][0][1])
        for suite, bench in (("n2-tb21-pi", "terminal-bench-2-1"), ("n2-deepswe-pi", "deep-swe")):
            cfg = SUITES[suite]
            self.assertFalse(cfg.get("priority") or cfg.get("diagnostic") or cfg.get("defer"))
            self.assertIn(f"BENCHMARK={bench} AGENT=pi", cfg["env"])
            self.assertEqual([r[0] for r in cfg["rows"]], ["neutrino2"])
            env = parse_settings(cfg["rows"][0][1])
            self.assertEqual(env, {k: v for k, v in probe.items() if k not in ("TASKS", "FERMION_PREBENCH_ARGS")})
            self.assertEqual((env["JOB_FLAVOR"], env["N_CONCURRENT"], env["REASONING_EFFORT"], env["PI_CONTEXT_WINDOW"]),
                             ("rtx-pro-6000", "4", "high", "131072"))
        self.assertTrue(SUITES["n2-deepswe-pi"]["row_tasks"])
        self.assertEqual(SUITES["n2-deepswe-pi"]["max_part"], 29)   # 113 tasks -> 4 jobs
        self.assertNotIn("n2-tb41-pi", SUITES)   # TB 4.1 only if TB 2.1 >= 20%

    def test_boards_read_the_runs(self):
        from scripts.build_leaderboard import runs
        self.assertIn("n2-tb21-pi", runs.BOARDS["tb21"]["suites"])
        self.assertEqual(runs.SUITE_ROWS["n2-tb21-pi"], {"neutrino2"})   # on the TB 2.1 board since the 2026-12-27 18:38 publish
        self.assertIn("n2-deepswe-pi-{k}[n]", runs.DEEPSWE_ATTEMPT1)

    def test_board_row_and_memory(self):
        from scripts.build_leaderboard.models import describe
        r = describe("neutrino2")
        self.assertEqual((r["model"], r["engine"], r["org"], r["base_model"], r["precision"], r["repo"]),
                         ("Neutrino-2 1.45 bpw (fermion, high)", "fermion", "FermionResearch", "Inkling 2 Mini", "1-bit",
                          "FermionResearch/Neutrino-2"))
        self.assertEqual(r["serving"], "fermion serve on RTX PRO 6000, 4 at a time")
        m = r["fermion_mem"]
        self.assertEqual((m["vram_gb"], m["unified_gb"], m["kv"]["at"], m["max_ctx"]), (19.1, 19.1, 131072, 131072))
        t = lambda x: round(x * 10)
        self.assertEqual(t(m["weights_gb"]) + t(m["kv"]["lin"] + m["kv"]["fix"]) + t(m["work_gb"]), 191)
        self.assertEqual((t(m["weights_gb"]), t(m["kv"]["lin"]), t(m["work_gb"])), (48, 45, 98))


if __name__ == "__main__":
    unittest.main()
