"""The MLX path (docs/MLX.md): rows, serving config, traces-repo check, probe JSON, serve_mlx.sh parsing, and the
orchestrator-side relay link end to end on loopback. No MLX, no Mac, no network: python3 -m pytest tests/test_mlx.py"""
import asyncio
import http.server
import json
import os
import socket
import subprocess
import sys
import threading
import time
import unittest
import unittest.mock
import urllib.error
import urllib.request
from pathlib import Path

from harbor_hf import mlx, models

REPO = Path(__file__).resolve().parent.parent
SERVE = REPO / "scripts" / "mlx" / "serve_mlx.sh"


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


class Rows(unittest.TestCase):
    def test_mlx_rows_pinned_and_off_board(self):
        rows = mlx.rows()
        self.assertEqual(set(rows), {"mlx-muse15-4bit", "mlx-qwen4-4bit", "mlx-qwen4-oq4h"})
        for key, r in rows.items():
            env = r["env"]
            self.assertRegex(env["MLX_REVISION"], r"^[0-9a-f]{40}$", key)
            self.assertEqual(r["board"], {}, f"{key} must stay off every board")
            self.assertEqual(models.repo(env), env["MLX_MODEL"])
            self.assertEqual(env["REASONING_EFFORT"], "xhigh")
            self.assertNotIn("JOB_FLAVOR", env)

    def test_not_in_any_suite_or_board_list(self):
        from scripts import queue_suites
        from scripts.build_leaderboard import runs

        keys = set(mlx.rows())
        for name, suite in queue_suites.SUITES.items():
            self.assertFalse(keys & {r[0] for r in suite.get("rows", [])}, name)
        for name, rows in runs.SUITE_ROWS.items():
            self.assertFalse(keys & set(rows), name)

    def test_unknown_engine_refused(self):
        with self.assertRaises(ValueError):
            models.parse("- engine: gpu\n  rows:\n    x: {env: {GGUF_REPO: a/b}}\n")

    def test_sampling_matches_gguf_twins(self):
        # The twins' sampling: serve_llama.sh defaults (Qwen4) and muse15's LLAMA_SAMPLING + llama-server defaults.
        self.assertEqual(mlx.rows()["mlx-qwen4-4bit"]["env"]["MLX_SAMPLING"], "--temp 1.0 --top-p 0.95 --top-k 20 --min-p 0")
        self.assertIn("--temp 1.0 --top-p 0.95", models.load()["muse15-q4"]["env"]["LLAMA_SAMPLING"])
        self.assertEqual(models.load()["qwen4ud35-q4kxl"]["env"]["REASONING_EFFORT"], "xhigh")


class Config(unittest.TestCase):
    def test_server_args(self):
        cfg = mlx.serve_config("mlx-qwen4-4bit")
        args = cfg.server_args()
        self.assertEqual(args[:8], ["--temp", "1.0", "--top-p", "0.95", "--top-k", "20", "--min-p", "0"])
        self.assertIn("--decode-concurrency", args)
        self.assertEqual(args[args.index("--decode-concurrency") + 1], "4")
        tmpl = json.loads(args[args.index("--chat-template-args") + 1])
        self.assertEqual(tmpl["reasoning_effort"], "xhigh")
        self.assertIs(tmpl["preserve_thinking"], True)
        self.assertIn("ml-explore/mlx-lm@e3ddb0ae", cfg.mlx_lm_spec)
        self.assertEqual(mlx.serve_config("mlx-muse15-4bit").mlx_lm_spec, mlx.MLX_LM_SPEC)

    def test_remote_env_has_no_secrets(self):
        env = mlx.serve_config("mlx-muse15-4bit").remote_env()
        self.assertEqual(set(env), {"MLX_ROW", "MLX_MODEL", "MLX_REVISION", "MLX_LM_SPEC", "MLX_VERSION", "MLX_PORT",
                                    "MLX_SERVER_ARGS"})
        self.assertFalse(any("hf_" in v for v in env.values()))

    def test_omlx_row(self):
        cfg = mlx.serve_config("mlx-qwen4-oq4h")
        env = cfg.remote_env()
        self.assertEqual(env["MLX_ENGINE"], "omlx")
        self.assertRegex(env["OMLX_WHEEL"], r"^https://github.com/jundot/omlx/releases/download/v[\d.]+/.*cp312.*\.whl$")
        self.assertRegex(env["OMLX_WHEEL_SHA256"], r"^[0-9a-f]{64}$")
        s = json.loads(env["OMLX_MODEL_SETTINGS"])
        # The same settings as the mlx_lm.server row, in oMLX's names.
        self.assertEqual((s["temperature"], s["top_p"], s["top_k"], s["min_p"]), (1.0, 0.95, 20, 0.0))
        self.assertEqual(cfg.sampling, mlx.serve_config("mlx-qwen4-4bit").sampling)
        self.assertEqual(s["chat_template_kwargs"], mlx.serve_config("mlx-qwen4-4bit").chat_template_args())
        self.assertEqual((s["model_alias"], s["max_context_window"]), (cfg.model, 262144))
        self.assertTrue(s["mtp_enabled"])
        self.assertNotIn("--temp", cfg.server_args())
        with self.assertRaises(SystemExit):
            mlx.serve_config("mlx-qwen4-oq4h", {"MLX_ENGINE": "other"})

    def test_crashed_server_is_not_the_models_answer(self):
        from harbor_hf.pi_config import SERVER_ERROR
        self.assertTrue(SERVER_ERROR.search('404 "generation thread died"'))

    def test_overrides_and_refusals(self):
        cfg = mlx.serve_config("mlx-muse15-4bit", {"MLX_PORT": "19000", "MLX_DECODE_CONCURRENCY": "1"})
        self.assertEqual((cfg.port, cfg.decode_concurrency), (19000, 1))
        with self.assertRaises(SystemExit):
            mlx.serve_config("muse15-q4")  # a GGUF row
        with self.assertRaises(SystemExit):
            mlx.serve_config("mlx-muse15-4bit", {"MLX_REVISION": "main"})

    def test_run_env(self):
        env = mlx.run_env("mlx-qwen4-4bit", "tb21", 18080, {})
        self.assertEqual((env["HF_BILL_TO"], env["HF_JOBS_NAMESPACE"]), ("huggingface", "huggingface"))
        self.assertEqual(env["TRACES_REPO"], "OpenEvals/terminal-bench-harbor-traces")
        self.assertEqual(env["HF_JOBS_RELAY_SIDE"], "orchestrator")
        self.assertEqual(env["MODEL_RELAY_UPSTREAM"], "http://127.0.0.1:18080")
        self.assertEqual(env["MODEL_ID"], "mlx-community/Qwen4-35B-A3B-4bit-text")
        self.assertEqual((env["AGENT"], env["N_CONCURRENT"], env["BENCHMARK"]), ("pi", "4", "terminal-bench-2-1"))
        self.assertEqual(mlx.run_env("mlx-qwen4-4bit", "tb21", 1, {"TRACES_REPO": "OpenEvals/x"})["TRACES_REPO"],
                         "OpenEvals/x")
        with self.assertRaises(SystemExit):
            mlx.run_env("mlx-qwen4-4bit", "ple", 1, {})

    def test_remote_command_quotes(self):
        from harbor_hf import mlx_run

        cmd = mlx_run.remote_command("start", {"MLX_SERVER_ARGS": "--chat-template-args '{\"a\":1}'"})
        self.assertTrue(cmd.startswith("MLX_SERVER_ARGS='"))
        self.assertTrue(cmd.endswith('bash "$HOME"/mlx-evals/serve_mlx.sh start'))

    def test_remote_command_forwards_script_options(self):
        from harbor_hf import mlx_run

        with unittest.mock.patch.dict(os.environ, {"MLX_ALLOW_OTHERS": "1", "MLX_MAX_HOURS": "7", "MLX_FORCE": ""}):
            cmd = mlx_run.remote_command("start", {"MLX_ROW": "r"})
        self.assertIn("MLX_ALLOW_OTHERS=1 ", cmd)
        self.assertIn("MLX_MAX_HOURS=7 ", cmd)
        self.assertNotIn("MLX_FORCE", cmd)


class TracesRepo(unittest.TestCase):
    def test_check(self):
        from huggingface_hub.errors import RepositoryNotFoundError

        for bad in ("huggingface/terminal-bench-harbor-traces", "OpenEvals", "OpenEvals/a/b", "", "someone/x"):
            with self.subTest(bad), self.assertRaises(SystemExit):
                mlx.check_traces_repo(bad)
        api = unittest.mock.Mock()
        api.repo_info.return_value = unittest.mock.Mock(private=True)
        self.assertEqual(mlx.check_traces_repo("OpenEvals/x", api), "private")
        api.repo_info.return_value = unittest.mock.Mock(private=False)
        with self.assertRaises(SystemExit):
            mlx.check_traces_repo("OpenEvals/x", api)
        api.repo_info.side_effect = RepositoryNotFoundError("nope", response=unittest.mock.Mock())
        self.assertIn("created private", mlx.check_traces_repo("OpenEvals/x", api))


class TokenPermissions(unittest.TestCase):
    @staticmethod
    def who(role, *scoped):
        return {"auth": {"accessToken": {"role": role, "fineGrained": {
            "scoped": [{"entity": {"name": n}, "permissions": p} for n, p in scoped]}}}}

    def test_fine_grained(self):
        self.assertEqual(mlx.missing_permissions(self.who("fineGrained", ("huggingface", ["repo.write"]))),
                         ["job.write on huggingface", "repo.write on OpenEvals"])
        self.assertEqual(mlx.missing_permissions(self.who(
            "fineGrained", ("huggingface", ["job.write"]), ("OpenEvals", ["repo.write"]))), [])

    def test_classic_token_is_not_judged(self):
        self.assertEqual(mlx.missing_permissions(self.who("write")), [])


class Probe(unittest.TestCase):
    def test_record_and_summary(self):
        r = mlx.bench_record(16000, 257, 0.0, 8.0, 18.0)
        self.assertEqual((r["prefill_tok_s"], r["decode_tok_s"], r["ttft_s"]), (2000.0, 25.6, 8.0))
        self.assertIsNone(mlx.bench_record(None, 0, 0.0, None, 5.0)["decode_tok_s"])
        s = mlx.bench_summary(16000, 2, [r, mlx.bench_record(16000, 257, 0.0, 10.0, 26.0), {"error": "x"}], 26.0)
        self.assertEqual(s["decode_tok_s_per_request"], 20.8)
        self.assertEqual(s["errors"], 1)
        self.assertEqual(s["decode_tok_s_aggregate"], round(514 / 26, 1))

    def test_report_json(self):
        bench = [mlx.bench_summary(c, n, [mlx.bench_record(c, 257, 0, 1, 1 + 256 / tps)] * n, 10.0)
                 for c, n, tps in ((16000, 1, 40), (16000, 4, 22), (64000, 1, 30), (64000, 4, 18))]
        results = {"job": "j", "n_finished": 8, "n_scored": 8, "n_errored": 0, "mean_reward": 0.5,
                   "tasks": {"fix-git": {"mean": 1.0, "rewards": [1.0], "errors": []},
                             "regex-log": {"mean": 0.0, "rewards": [0.0], "errors": []}}}
        rep = mlx.probe_report("mlx-qwen4-4bit", bench, mlx.tb_summary(results), {"chip": "M3 Ultra"}, {"model": "m"})
        json.dumps(rep)  # serializable
        self.assertEqual(rep["checks"]["decode_tok_s_per_request_at_4_min"], 18.0)
        self.assertFalse(rep["checks"]["speed_ok"])
        self.assertTrue(rep["checks"]["tb_all_scored"])
        self.assertEqual(rep["tb21_8"]["solved"], ["fix-git"])
        text = mlx.human_summary(rep)
        self.assertIn("BELOW", text)
        self.assertIn("8/8 scored", text)
        self.assertEqual(len(mlx.PROBE_TASKS), 8)
        self.assertEqual(mlx.extrapolate_hours(2.0, 8, 89), 22.2)

    def test_probe_tasks_match_gpu_probes(self):
        from scripts import queue_suites
        self.assertEqual(mlx.PROBE_TASKS, queue_suites.SABI_PROBE_TASKS)


class ServeScript(unittest.TestCase):
    VM_STAT = ("Mach Virtual Memory Statistics: (page size of 16384 bytes)\nPages free:            1000000.\n"
               "Pages active:           5.\nPages inactive:         500000.\nPages speculative:      100000.\n"
               "Pages purgeable:        10000.\nPages wired down:       7.\n")

    def run_sh(self, *args, stdin="", env=None):
        return subprocess.run(["bash", str(SERVE), *args], input=stdin, capture_output=True, text=True,
                              env={**os.environ, **(env or {})}, timeout=60)

    def test_available_memory(self):
        r = self.run_sh("available-gb", stdin=self.VM_STAT)
        self.assertEqual(r.stdout.strip(), str(round(1610000 * 16384 / 1e9, 1)))

    def test_usage_and_platform(self):
        self.assertEqual(self.run_sh().returncode, 2)
        if sys.platform != "darwin":
            r = self.run_sh("start", env={"MLX_MODEL": "a/b", "MLX_REVISION": "0" * 40, "MLX_HOME": "/nonexistent"})
            self.assertNotEqual(r.returncode, 0)
            self.assertIn("Apple Silicon", r.stderr)

    def test_status_when_nothing_runs(self):
        import tempfile
        with tempfile.TemporaryDirectory() as d:
            r = self.run_sh("status", env={"MLX_HOME": d})
            self.assertEqual(r.returncode, 0)
            self.assertIn("NOT RUNNING", r.stdout)

    def test_no_hostnames_or_users(self):
        text = SERVE.read_text() + (REPO / "harbor_hf" / "mlx_run.py").read_text()
        self.assertNotRegex(text, r"\b\d{1,3}\.\d{1,3}\.\d{1,3}\.\d{1,3}\b(?<!127\.0\.0\.1)(?<!0\.0\.0\.0)")
        self.assertNotRegex(text, r"\.ts\.net")


# ------------------------------------------------------------------------------------------ relay link end to end

class Upstream(http.server.BaseHTTPRequestHandler):
    """A fake mlx_lm.server: records the request, streams two SSE chunks."""
    seen: list = []

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        Upstream.seen.append({"path": self.path, "body": body, "auth": self.headers.get("Authorization")})
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.end_headers()
        for piece in ("hel", "lo"):
            self.wfile.write(f"data: {json.dumps({'choices': [{'delta': {'content': piece}}]})}\n\n".encode())
            self.wfile.flush()
        self.wfile.write(b"data: [DONE]\n\n")

    def log_message(self, *a):
        pass


class RelayLink(unittest.TestCase):
    def setUp(self):
        self.procs = []
        up_port = free_port()
        self.httpd = http.server.ThreadingHTTPServer(("127.0.0.1", up_port), Upstream)
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()
        self.relay_port, self.pi_port, self.link_port = free_port(), free_port(), free_port()
        tok = Path(self.tmp()) / "tok"
        tok.write_text("none")
        self.procs.append(subprocess.Popen(
            [sys.executable, str(REPO / "harbor_hf" / "relay.py"), str(self.relay_port), f"http://127.0.0.1:{up_port}",
             "org/served-model", "", str(tok)], env={**os.environ, "HF_RELAY_MLX": "1"}))
        key = Path(self.tmp()) / "key"
        key.write_text("s3cret")
        self.procs.append(subprocess.Popen(
            [sys.executable, str(REPO / "harbor_hf" / "ws_link_server.py"), str(self.pi_port), str(self.link_port),
             str(key)], stdout=subprocess.PIPE, text=True))
        self.assertIn("LISTENING", self.procs[-1].stdout.readline())
        for p in (self.relay_port,):
            for _ in range(100):
                try:
                    socket.create_connection(("127.0.0.1", p), 1).close()
                    break
                except OSError:
                    time.sleep(0.05)
        self.assertFalse(key.exists(), "the key file is deleted once read")

    def tmp(self):
        import tempfile
        if not hasattr(self, "_tmp"):
            self._tmp = tempfile.TemporaryDirectory()
        return self._tmp.name

    def tearDown(self):
        for p in self.procs:
            p.kill()
            p.wait()
        self.httpd.shutdown()
        self._tmp.cleanup()

    def test_agent_request_reaches_upstream_through_link(self):
        from harbor_hf import ws_link

        Upstream.seen.clear()
        result = {}

        def agent():
            body = {"model": "whatever", "stream": True, "reasoning_effort": "xhigh",
                    "messages": [{"role": "user", "content": "hi"},
                                 {"role": "assistant", "content": "", "reasoning": "thought A"},
                                 {"role": "user", "content": "go on"}]}
            req = urllib.request.Request(f"http://127.0.0.1:{self.pi_port}/v1/chat/completions",
                                         data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
            with urllib.request.urlopen(req, timeout=30) as r:
                result["body"] = r.read().decode()

        async def main():
            ready = asyncio.get_running_loop().create_future()
            task = asyncio.create_task(ws_link.link_once(f"ws://127.0.0.1:{self.link_port}/link", {}, "s3cret",
                                                         self.relay_port, ready))
            await asyncio.wait_for(ready, 10)
            t = threading.Thread(target=agent)
            t.start()
            await asyncio.to_thread(t.join, 30)
            task.cancel()

        asyncio.run(main())
        self.assertIn("hel", result["body"])
        self.assertIn("lo", result["body"])
        seen = Upstream.seen[0]
        self.assertEqual(seen["path"], "/v1/chat/completions")
        self.assertEqual(seen["body"]["model"], "org/served-model")  # pinned by the relay
        self.assertEqual(seen["body"]["chat_template_kwargs"], {"reasoning_effort": "xhigh"})
        self.assertNotIn("reasoning_effort", seen["body"])
        self.assertEqual(seen["body"]["messages"][1]["reasoning_content"], "thought A")
        self.assertEqual(seen["auth"], "Bearer none")  # no HF token to a local upstream

    def test_in_sandbox_script_loads_on_old_python(self):
        # It runs on the task image's Python: qemu-startup's rejects an evaluated `bytes | None` hint.
        import ast

        tree = ast.parse((REPO / "harbor_hf" / "ws_link_server.py").read_text(), feature_version=(3, 8))
        self.assertTrue(any(isinstance(n, ast.ImportFrom) and n.module == "__future__"
                            and any(x.name == "annotations" for x in n.names) for n in tree.body))

    def test_wrong_key_refused(self):
        import websockets
        from harbor_hf import ws_link

        with self.assertRaises(websockets.exceptions.InvalidStatus):
            asyncio.run(ws_link.link_once(f"ws://127.0.0.1:{self.link_port}/link", {}, "wrong", self.relay_port))


class RunGuard(unittest.TestCase):
    def test_local_upstream_needs_orchestrator_relay(self):
        from harbor_hf import benchmark, run

        prof = benchmark.load("terminal-bench-2-1")
        a = run.parse_args(["--benchmark", "terminal-bench-2-1", "--agent", "pi", "--model-id", "m",
                            "--model-base-url", "http://127.0.0.1:18080/v1"])
        env = {"MODEL_RELAY_UPSTREAM": "http://127.0.0.1:18080", "HF_TOKEN": "x"}
        with unittest.mock.patch.dict(os.environ, env, clear=False):
            os.environ.pop("HF_JOBS_RELAY_SIDE", None)
            with self.assertRaises(SystemExit):
                run.agent_config(prof, a, "m")
            os.environ["HF_JOBS_RELAY_SIDE"] = "orchestrator"
            try:
                cfg = run.agent_config(prof, a, "m")
            finally:
                os.environ.pop("HF_JOBS_RELAY_SIDE", None)
            self.assertEqual(os.environ["HF_JOBS_MODEL_RELAY"], "http://127.0.0.1:18080|m|")
            self.assertEqual(cfg["kwargs"]["base_url"], run.RELAY_BASE_URL)


if __name__ == "__main__":
    unittest.main()


class AutomationBench(unittest.TestCase):
    ROW = "mlx-qwen4-oq4h"

    def test_run_env(self):
        env = mlx.run_env(self.ROW, "ab", 18080, {})
        self.assertEqual((env["BENCHMARK"], env["AGENT"], env["REASONING_EFFORT"]), ("automationbench", "pi", "xhigh"))
        self.assertEqual(env["TRACES_REPO"], "OpenEvals/automationbench-local-results")
        self.assertEqual(env["MLX_REVISION"], mlx.rows()[self.ROW]["env"]["MLX_REVISION"])

    def test_same_terms_as_the_gpu_runs(self):
        from scripts.queue_suites import SUITES, parse_settings

        gpu = parse_settings(SUITES["ab-pi-ud35"]["env"])
        ours = mlx.run_env(self.ROW, "ab", 1, {})
        for k in ("BENCHMARK", "TRACES_REPO", "AGENT"):
            self.assertEqual(ours[k], gpu[k], k)
        for k in ("AB_MAX_TOKENS", "PI_MAX_TOKENS", "TASKS", "LIMIT"):  # local.py's defaults on both
            self.assertNotIn(k, ours)
            self.assertNotIn(k, gpu)

    def test_refusals(self):
        import tempfile

        from harbor_hf import mlx_run

        with tempfile.TemporaryDirectory() as d, unittest.mock.patch.dict(os.environ, {"MLX_STATE_DIR": d}):
            run = ["run", "--row", self.ROW]
            for extra, msg in ((["--suite", "ab", "--tasks", "hr.x"], "not --tasks"),
                               (["--suite", "ab", "--resume"], "nothing to resume"),
                               (["--suite", "tb21", "--limit", "2"], "--limit is for")):
                with self.assertRaisesRegex(SystemExit, msg):
                    mlx_run.main(run + extra)
            mlx_run.save_record(self.ROW, "ab", {"jobs": ["x"], "tasks": None})
            with self.assertRaisesRegex(SystemExit, "started before"):
                mlx_run.main(run + ["--suite", "ab"])
            with self.assertRaisesRegex(SystemExit, "nothing to resume"):  # a short test has its own record
                mlx_run.main(run + ["--suite", "ab", "--limit", "2", "--resume"])

    def test_relay_keeps_the_token_here(self):
        import tempfile

        from harbor_hf import mlx_run

        Upstream.seen.clear()
        httpd = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Upstream)
        threading.Thread(target=httpd.serve_forever, daemon=True).start()
        self.addCleanup(httpd.server_close)
        self.addCleanup(httpd.shutdown)
        with tempfile.TemporaryDirectory() as d:
            with mlx_run.Relay(f"http://127.0.0.1:{httpd.server_port}", "org/m", Path(d) / "stats.json") as relay:
                body = {"model": "x", "reasoning_effort": "xhigh", "messages": [{"role": "user", "content": "hi"}]}
                req = urllib.request.Request(f"http://127.0.0.1:{relay.port}/v1/chat/completions", json.dumps(body).encode(),
                                             {"Content-Type": "application/json", "Authorization": "Bearer hf_secret"})
                urllib.request.urlopen(req, timeout=10).read()
            self.assertIsNotNone(relay.proc.returncode)
        self.assertEqual(Upstream.seen[0]["auth"], "Bearer none")
        self.assertEqual(Upstream.seen[0]["body"]["chat_template_kwargs"], {"reasoning_effort": "xhigh"})

    def test_stop_without_sigint(self):
        from harbor_hf import mlx_run

        code = ("import signal,time; signal.signal(signal.SIGINT, lambda *a: print('sigint', flush=True)); "
                "print('up', flush=True); time.sleep(60)")
        proc = subprocess.Popen([sys.executable, "-c", code], stdout=subprocess.PIPE, text=True, start_new_session=True)
        self.addCleanup(proc.stdout.close)
        proc.stdout.readline()
        mlx_run.stop_group(proc, grace=0)
        self.assertEqual((proc.returncode, proc.stdout.read()), (-15, ""))


class StopRun(unittest.TestCase):
    def test_stop_ends_grandchildren(self):
        """Like uvx -> harbor: the child dies at once, its own child ignores SIGINT."""
        from harbor_hf import mlx_run

        grand = "import signal,time; signal.signal(signal.SIGINT, signal.SIG_IGN); print('up', flush=True); time.sleep(60)"
        child = f"import subprocess,sys; subprocess.run([sys.executable, '-c', {grand!r}])"
        proc = subprocess.Popen([sys.executable, "-c", child], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                                start_new_session=True)
        self.addCleanup(proc.stdout.close)
        self.assertEqual(proc.stdout.readline().strip(), b"up")
        mlx_run.stop_group(proc, grace=1, term_grace=5)
        self.assertFalse(mlx_run.group_alive(proc.pid))
        self.assertIsNotNone(proc.returncode)

    def test_stop_after_a_normal_exit(self):
        from harbor_hf import mlx_run

        proc = subprocess.Popen([sys.executable, "-c", ""], start_new_session=True)
        proc.wait()
        mlx_run.stop_group(proc)
        self.assertEqual(proc.returncode, 0)


class SandboxPorts(unittest.TestCase):
    """The link, the relay and the web filter share a sandbox's loopback."""

    def test_ports_differ(self):
        from harbor_hf import hf_jobs, hf_network

        ports = [hf_jobs._RELAY_PORT, hf_jobs._LINK_PORT, hf_network.FILTER_PORT, hf_network.PROXY_PORT]
        self.assertEqual(len(set(ports)), len(ports))

    def check_filter(self, status_of):
        import logging
        import types

        from harbor_hf import hf_jobs

        env = object.__new__(hf_jobs.HFJobsEnvironment)
        env._deny_rules, env._deny_hosts = {"github.com": ["tbench"]}, {".tbench.ai"}
        env._allowed_ports, env.logger = [], logging.getLogger("test")
        env._state = types.SimpleNamespace(env={})

        async def raw_exec(cmd, **kw):
            urls = [w.strip("'") for w in cmd.split() if w.strip("'").startswith("https://")]
            return types.SimpleNamespace(return_code=0, stdout=str({u: status_of(u) for u in urls}), stderr="")

        env._raw_exec = raw_exec
        asyncio.run(env._check_filter())

    def test_filter_that_refuses_everything_fails_the_trial(self):
        denied = ("https://github.com/tbench", "https://tbench.ai/")
        with self.assertRaisesRegex(RuntimeError, "refuses every allowed URL"):
            self.check_filter(lambda u: "filtered")
        self.check_filter(lambda u: "filtered" if u in denied else 200)
        self.check_filter(lambda u: "filtered" if u in denied else "URLError: timed out")  # a flaky web is only logged


class HFJobsOrchestratorRelay(unittest.TestCase):
    """harbor_hf/hf_jobs.py HF_JOBS_RELAY_SIDE=orchestrator with a fake sandbox that runs its commands on this machine."""

    def test_start_and_stop(self):
        import tempfile
        import types

        from harbor_hf import hf_jobs

        tmp = tempfile.TemporaryDirectory()
        link_port, pi_port = free_port(), free_port()
        procs = []

        class FakeFiles:
            def write(self, path, data):
                Path(path).write_text(data)

        class FakeSandbox:
            files = FakeFiles()
            proxy_headers = {}

            def run(self, cmd, shell=True, cwd="/", background=True):
                procs.append(subprocess.Popen(["bash", "-c", cmd.replace("exec $PY", f"exec {sys.executable}")]))

            def proxy_url_for(self, port, path, scheme="wss://"):
                return f"ws://127.0.0.1:{port}{path}"

        async def raw_exec(cmd, **kw):
            r = await asyncio.to_thread(subprocess.run, ["bash", "-c", cmd.replace("$PY", sys.executable)],
                                        capture_output=True, text=True)
            return types.SimpleNamespace(return_code=r.returncode, stdout=r.stdout, stderr=r.stderr)

        env = object.__new__(hf_jobs.HFJobsEnvironment)
        env._relay = ["http://127.0.0.1:9", "org/m", ""]
        env._sandbox = FakeSandbox()
        env._raw_exec = raw_exec
        env._allowed_ports = []
        env._needs_confinement = False
        env._relay_proc = env._link_task = None
        env._link_stopping = False
        import logging
        env.logger = logging.getLogger("test")
        patches = {"_LINK_PATH": f"{tmp.name}/link.py", "_LINK_KEY_PATH": f"{tmp.name}/key",
                   "_LINK_PORT": link_port, "_RELAY_PORT": pi_port}
        with unittest.mock.patch.multiple(hf_jobs, **patches), \
                unittest.mock.patch.dict(os.environ, {"HF_JOBS_RELAY_SIDE": "orchestrator"}):
            async def go():
                await env._start_model_relay()
                self.assertEqual(env._allowed_ports, [pi_port])
                self.assertTrue(env._needs_confinement)
                self.assertIsNone(env._relay_proc.poll())
                # the agent's loopback port answers (through the link, the relay gives 502 for the dead upstream)
                req = urllib.request.Request(f"http://127.0.0.1:{pi_port}/v1/chat/completions", data=b'{"model":"x"}',
                                             headers={"Content-Type": "application/json"})
                with self.assertRaises(urllib.error.HTTPError) as e:
                    await asyncio.to_thread(urllib.request.urlopen, req, timeout=20)
                self.assertEqual(e.exception.code, 502)
                relay = env._relay_proc
                await env._stop_orchestrator_relay()
                self.assertIsNotNone(relay.poll())
            try:
                asyncio.run(go())
            finally:
                for p in procs:
                    p.kill()
                    p.wait()
                tmp.cleanup()
