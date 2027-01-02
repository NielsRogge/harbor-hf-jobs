"""Frontier API rows (harbor_hf/frontier.py, docs/FRONTIER_API.md): the relay's Anthropic / OpenAI modes (auth, request
shaping, the thinking-binding fix for Pi's keep-tail compaction), its spend cap, Pi's provider config, the rows, suites and
hidden-by-default board entries, and the key's path through launch_job.sh. No network and no paid call: the relay runs against
a fake upstream on loopback."""
import contextlib
import http.server
import importlib.util
import json
import os
import shutil
import socket
import subprocess
import sys
import tempfile
import threading
import time
import unittest
import urllib.error
import urllib.request
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from harbor_hf import frontier, pi_config  # noqa: E402
from harbor_hf import relay  # noqa: E402  (importable: main() runs only as a script)


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, ROOT / path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


# A Messages request as Pi 1.10 (anthropic-messages, compat.forceAdaptiveThinking) sends it right after a keep-tail
# compaction: the summary as the first user message, then the kept turns verbatim, with their signed thinking blocks
# (transformMessages keeps same-model thinking), cache_control on the system prompt, the last tool and the last user block.
PI_AFTER_COMPACTION = {
    "model": "claude-opus-5-6", "max_tokens": 128000, "stream": True,
    "system": [{"type": "text", "text": "You are an expert coding assistant...", "cache_control": {"type": "ephemeral"}}],
    "tools": [{"name": "read", "description": "Read a file", "input_schema": {"type": "object"}, "eager_input_streaming": True},
              {"name": "bash", "description": "Run a command", "input_schema": {"type": "object"},
               "eager_input_streaming": True, "cache_control": {"type": "ephemeral"}}],
    "messages": [
        {"role": "user", "content": [{"type": "text", "text": "The conversation history before this point was compacted "
                                      "into the following summary:\n<summary>\n## Goal\nFix the failing build...\n</summary>"}]},
        {"role": "assistant", "content": [
            {"type": "thinking", "thinking": "The build fails in step 3...", "signature": "EqQBCkYIBxgCKkD..."},
            {"type": "tool_use", "id": "toolu_01", "name": "bash", "input": {"command": "make 2>&1 | tail"}}]},
        {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "toolu_01", "content": "ok",
                                      "cache_control": {"type": "ephemeral"}}]},
    ],
    "thinking": {"type": "adaptive", "display": "summarized"},
    "output_config": {"effort": "max"},
}


class RelayShapingTest(unittest.TestCase):
    def test_anthropic_headers(self):
        h = relay.frontier_headers("anthropic-messages", "sk-test", {"anthropic-beta": "fine-grained-tool-streaming-2025-05-14"})
        self.assertEqual(h["x-api-key"], "sk-test")
        self.assertEqual(h["anthropic-version"], "2023-06-01")
        self.assertNotIn("Authorization", h)
        self.assertEqual(h["anthropic-beta"].split(","),
                         ["fine-grained-tool-streaming-2025-05-14", relay.THINKING_BINDING_BETA])
        again = relay.frontier_headers("anthropic-messages", "k", {"anthropic-beta": relay.THINKING_BINDING_BETA})
        self.assertEqual(again["anthropic-beta"], relay.THINKING_BINDING_BETA)
        self.assertEqual(relay.frontier_headers("openai-responses", "k", {}), {"Authorization": "Bearer k"})

    def test_anthropic_compaction_shape(self):
        """After Pi's keep-tail compaction the kept turns' thinking blocks no longer match their prefix: the request must
        opt into drop_block (with the beta header) and leave the history itself exactly as Pi sent it."""
        req = json.loads(json.dumps(PI_AFTER_COMPACTION))
        out, notes = relay.anthropic_request(req, "claude-opus-5-6", "max")
        self.assertEqual(out["thinking"], {"type": "adaptive", "display": "summarized",
                                           "block_binding": {"prefix_mismatch_behavior": "drop_block"}})
        self.assertEqual(out["messages"], PI_AFTER_COMPACTION["messages"])  # history untouched, signatures included
        self.assertEqual(out["system"], PI_AFTER_COMPACTION["system"])
        self.assertEqual(out["tools"], PI_AFTER_COMPACTION["tools"])
        self.assertEqual(out["output_config"], {"effort": "max"})
        self.assertEqual(notes, [])
        self.assertEqual(req, PI_AFTER_COMPACTION)  # the input is not modified in place

    def test_anthropic_never_disabled_or_budget(self):
        for th in ({"type": "disabled"}, {"type": "enabled", "budget_tokens": 4096}):
            out, notes = relay.anthropic_request({"model": "x", "thinking": th, "temperature": 1.0,
                                                  "output_config": {"effort": "low"}}, "claude-opus-5-6", "max")
            self.assertEqual(out["model"], "claude-opus-5-6")
            self.assertEqual(out["thinking"]["type"], "adaptive")
            self.assertNotIn("budget_tokens", out["thinking"])
            self.assertNotIn("temperature", out)
            self.assertEqual(out["output_config"]["effort"], "max")
            self.assertIn("effort low -> max", notes)
        out, _ = relay.anthropic_request({"messages": []}, "claude-opus-5-6", "max")  # no thinking field at all
        self.assertEqual(out["thinking"]["type"], "adaptive")

    def test_openai_responses_passthrough(self):
        req = {"model": "x", "input": [{"type": "reasoning", "encrypted_content": "gAAA", "summary": []},
                                       {"type": "function_call_output", "call_id": "c1", "output": "ok"}],
               "tools": [{"type": "function", "name": "bash", "parameters": {}}], "reasoning": {"effort": "high", "summary": "auto"},
               "store": False, "include": ["reasoning.encrypted_content"], "prompt_cache_key": "sess"}
        out, notes = relay.openai_request(req, "gpt-6.3-astra", "max")
        self.assertEqual(out["model"], "gpt-6.3-astra")
        self.assertEqual(out["reasoning"], {"effort": "max", "summary": "auto"})
        self.assertIs(out["store"], False)
        self.assertEqual(out["include"], ["reasoning.encrypted_content"])
        self.assertEqual(out["input"], req["input"])  # no Chat conversion
        self.assertEqual(notes, ["effort high -> max"])
        out, notes = relay.openai_request({"input": "hi"}, "gpt-6.3-astra", "max")
        self.assertIs(out["store"], False)
        self.assertIn("reasoning.encrypted_content", out["include"])

    def test_check_frontier(self):
        ok = ("anthropic-messages", "api.anthropic.com", "claude-opus-5-6", 10.0, "/tmp/x")
        self.assertIsNone(relay.check_frontier(*ok))
        self.assertIsNone(relay.check_frontier("openai-responses", "api.openai.com", "gpt-6.3-astra", 1, "/tmp/x"))
        self.assertIsNone(relay.check_frontier("anthropic-messages", "http://127.0.0.1:9", "claude-opus-5-6", 1, "/tmp/x"))
        self.assertIn("only", relay.check_frontier("anthropic-messages", "evil.example.com", "claude-opus-5-6", 1, "/tmp/x"))
        self.assertIn("only", relay.check_frontier("anthropic-messages", "api.openai.com", "claude-opus-5-6", 1, "/tmp/x"))
        self.assertIn("prices", relay.check_frontier("anthropic-messages", "api.anthropic.com", "claude-x", 1, "/tmp/x"))
        self.assertIn("MAX_USD", relay.check_frontier("anthropic-messages", "api.anthropic.com", "claude-opus-5-6", 0, "/x"))
        self.assertIn("MAX_USD", relay.check_frontier("anthropic-messages", "api.anthropic.com", "claude-opus-5-6", 5, ""))
        self.assertIn("unknown", relay.check_frontier("bedrock", "x", "claude-opus-5-6", 5, "/x"))

    def test_relay_reads_no_base_url_from_env(self):
        src = (ROOT / "harbor_hf/relay.py").read_text() + (ROOT / "harbor_hf/frontier.py").read_text()
        for var in ("ANTHROPIC_BASE_URL", "OPENAI_BASE_URL"):
            self.assertNotIn(f'environ.get("{var}"', src)
            self.assertNotIn(f'environ["{var}"]', src)


class PricingTest(unittest.TestCase):
    def test_usage_and_cost(self):
        u = relay.norm_usage("anthropic-messages", {"input_tokens": 1000, "cache_read_input_tokens": 100_000,
                                                    "cache_creation_input_tokens": 20_000,
                                                    "cache_creation": {"ephemeral_1h_input_tokens": 5_000},
                                                    "output_tokens": 2_000})
        self.assertEqual(u, {"input": 1000, "cache_read": 100_000, "cache_write_5m": 15_000, "cache_write_1h": 5_000,
                             "output": 2_000})
        want = (1000 * 4 + 100_000 * 0.2 + 15_000 * 5 + 5_000 * 8 + 2_000 * 20) / 1e6
        self.assertAlmostEqual(relay.call_cost("claude-opus-5-6", u), want)
        o = relay.norm_usage("openai-responses", {"input_tokens": 50_000, "output_tokens": 1_000,
                                                  "input_tokens_details": {"cached_tokens": 30_000, "cache_write_tokens": 10_000}})
        self.assertEqual(o, {"input": 10_000, "cache_read": 30_000, "cache_write": 10_000, "output": 1_000})
        self.assertAlmostEqual(relay.call_cost("gpt-6.3-astra", o), (10_000 * 8 + 30_000 * 0.4 + 10_000 * 10 + 1_000 * 40) / 1e6)

    def test_gpt_long_context_tier(self):
        base = {"input": 272_000, "cache_read": 0, "cache_write": 0, "output": 1_000}
        self.assertAlmostEqual(relay.call_cost("gpt-6.3-astra", base), (272_000 * 8 + 1_000 * 40) / 1e6)
        longer = dict(base, input=272_001)
        self.assertAlmostEqual(relay.call_cost("gpt-6.3-astra", longer), (272_001 * 16 + 1_000 * 60) / 1e6)

    def test_worst_case_bounds_the_cost(self):
        body = json.dumps(PI_AFTER_COMPACTION).encode()
        for model in relay.PRICES:
            worst = relay.worst_case_cost(model, len(body), 128000)
            tokens_in = len(body) // 3  # at most one token per 3 bytes
            for key in ("input", "cache_write", "cache_write_5m", "cache_write_1h"):
                u = {key: tokens_in, "output": 128000}
                self.assertLessEqual(relay.call_cost(model, u), worst + 1e-9, (model, key))


class LedgerTest(unittest.TestCase):
    def test_reserve_settle_refuse(self):
        with tempfile.TemporaryDirectory() as d:
            led = relay.Ledger(f"{d}/spend.json", 1.0)
            ok, st = led.reserve("a", 0.6)
            self.assertTrue(ok)
            ok, st = led.reserve("b", 0.6)  # 0.6 in flight + 0.6 > 1.0
            self.assertFalse(ok)
            self.assertAlmostEqual(st["inflight"], 0.6)
            self.assertEqual(led.settle("a", "claude-opus-5-6", 0.25, {"input": 10}), 0.25)
            ok, _ = led.reserve("b", 0.6)
            self.assertTrue(ok)
            led.release("b")
            d_ = json.loads(Path(f"{d}/spend.json").read_text())
            self.assertEqual((d_["calls"], d_["refused"], d_["reserved"]), (1, 1, {}))
            self.assertEqual(d_["by_model"]["claude-opus-5-6"]["input"], 10)
            log = [json.loads(line) for line in Path(f"{d}/spend.json.log").read_text().splitlines()]
            self.assertEqual(log[0]["total_usd"], 0.25)

    def test_dead_relays_reservations_dropped(self):
        with tempfile.TemporaryDirectory() as d:
            p = subprocess.Popen([sys.executable, "-c", "pass"])
            p.wait()
            Path(f"{d}/spend.json").write_text(json.dumps({"spent_usd": 0.0, "reserved": {"x": [p.pid, 5.0]}}))
            ok, _ = relay.Ledger(f"{d}/spend.json", 1.0).reserve("y", 0.5)
            self.assertTrue(ok)

    def test_refusal_is_an_infra_stop(self):
        st = {"spent": 499.5, "inflight": 0.0, "call": 7.9, "cap": 500.0}
        for api in relay.FRONTIER_HOSTS:
            status, body = relay.refusal(api, st)
            self.assertEqual(status, 402)
            msg = json.dumps(json.loads(body))
            self.assertIn(relay.SPEND_MARK, msg)
            self.assertIn("out of budget", msg)  # in Pi's non-retryable list
            self.assertTrue(pi_config.SPEND_CAP.search(msg))


class FakeUpstream:
    """An http upstream on loopback that records requests and answers with a canned body."""

    def __init__(self, answer: bytes, content_type: str):
        self.seen = []
        outer = self

        class H(http.server.BaseHTTPRequestHandler):
            def do_POST(self):  # noqa: N802
                body = self.rfile.read(int(self.headers["Content-Length"]))
                outer.seen.append({"path": self.path, "headers": dict(self.headers), "body": json.loads(body)})
                self.send_response(200)
                self.send_header("Content-Type", content_type)
                self.send_header("Content-Length", str(len(answer)))
                self.end_headers()
                self.wfile.write(answer)

            def log_message(self, *a):
                pass

        self.server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), H)
        self.url = f"http://127.0.0.1:{self.server.server_address[1]}"
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def close(self):
        self.server.shutdown()


def settled(path, key="calls", n=1, timeout=10.0) -> dict:
    """The JSON file at `path` once its `key` reaches n: the relay settles a call just after the answer's last byte."""
    end = time.time() + timeout
    while True:
        try:
            d = json.loads(Path(path).read_text())
            if d.get(key, 0) >= n:
                return d
        except (OSError, ValueError):
            pass
        if time.time() > end:
            raise AssertionError(f"{path}: {key} < {n}")
        time.sleep(0.05)


def sse(*events) -> bytes:
    return b"".join(f"event: {e['type']}\ndata: {json.dumps(e)}\n\n".encode() for e in events)


ANTHROPIC_STREAM = sse(
    {"type": "message_start", "message": {"id": "m", "usage": {"input_tokens": 1000, "cache_read_input_tokens": 50_000,
                                                               "cache_creation_input_tokens": 2_000, "output_tokens": 1},
                                          "input_transformations": [{"type": "thinking_dropped",
                                                                     "reason": "prefix_binding_mismatch"}]}},
    {"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}},
    {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": "done"}},
    {"type": "message_delta", "delta": {"stop_reason": "end_turn"}, "usage": {"output_tokens": 3_000}},
    {"type": "message_stop"})


class RelayProcessTest(unittest.TestCase):
    """relay.py as the orchestrator runs it, in a frontier mode, against a fake upstream."""

    @contextlib.contextmanager
    def tmp(self):
        """A directory removed after the relay is stopped (cleanups run last-in first-out)."""
        d = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, d, True)
        yield d

    def start(self, api, upstream, model, cap, d):
        port = free_port()
        tok = Path(d) / "tok"
        tok.write_text("sk-eval-test")
        env = {**os.environ, "HF_RELAY_API": api, "HF_RELAY_EFFORT": "max", "HF_RELAY_MAX_USD": str(cap),
               "HF_RELAY_SPEND_FILE": f"{d}/spend.json", "HF_RELAY_STATS": f"{d}/stats.json"}
        p = subprocess.Popen([sys.executable, str(ROOT / "harbor_hf/relay.py"), str(port), upstream, model, "huggingface",
                              str(tok)], env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        self.addCleanup(lambda: (p.kill(), p.wait()))
        for _ in range(100):
            try:
                socket.create_connection(("127.0.0.1", port), timeout=1).close()
                break
            except OSError:
                time.sleep(0.05)
        self.assertFalse(tok.exists())  # the relay deleted the token file
        return f"http://127.0.0.1:{port}"

    def post(self, url, path, body, headers=None):
        req = urllib.request.Request(url + path, data=json.dumps(body).encode(), method="POST",
                                     headers={"Content-Type": "application/json", **(headers or {})})
        try:
            with urllib.request.urlopen(req, timeout=30) as r:
                return r.status, dict(r.headers), r.read()
        except urllib.error.HTTPError as e:
            return e.code, dict(e.headers), e.read()

    def test_anthropic_end_to_end(self):
        up = FakeUpstream(ANTHROPIC_STREAM, "text/event-stream")
        self.addCleanup(up.close)
        with self.tmp() as d:
            url = self.start("anthropic-messages", up.url, "claude-opus-5-6", 50, d)
            status, _, body = self.post(url, "/v1/messages", PI_AFTER_COMPACTION,
                                        {"x-api-key": "hf-jobs-relay", "anthropic-beta": "some-beta-2026-01-01"})
            self.assertEqual(status, 200)
            self.assertEqual(body, ANTHROPIC_STREAM)  # streamed back unchanged
            seen = up.seen[0]
            h = {k.lower(): v for k, v in seen["headers"].items()}
            self.assertEqual(seen["path"], "/v1/messages")
            self.assertEqual(h["x-api-key"], "sk-eval-test")  # the real key, not the client's dummy
            self.assertEqual(h["anthropic-version"], "2023-06-01")
            self.assertEqual(h["anthropic-beta"], f"some-beta-2026-01-01,{relay.THINKING_BINDING_BETA}")
            self.assertNotIn("authorization", h)
            self.assertNotIn("x-hf-bill-to", h)
            self.assertEqual(seen["body"]["thinking"]["block_binding"], {"prefix_mismatch_behavior": "drop_block"})
            self.assertEqual(seen["body"]["messages"], PI_AFTER_COMPACTION["messages"])
            spend = settled(f"{d}/spend.json")
            want = (1000 * 4 + 50_000 * 0.2 + 2_000 * 5 + 3_000 * 20) / 1e6
            self.assertAlmostEqual(spend["spent_usd"], want)
            self.assertEqual(spend["reserved"], {})
            stats = settled(f"{d}/stats.json", "requests")
            self.assertEqual(stats["thinking_dropped"], 1)
            # anything but POST /v1/messages is refused: nothing else reaches the provider on this key
            status, _, _ = self.post(url, "/v1/messages?beta=true", PI_AFTER_COMPACTION)  # the SDK's beta path
            self.assertEqual(status, 200)
            self.assertEqual(up.seen[1]["path"], "/v1/messages")
            self.assertEqual(self.post(url, "/v1/chat/completions", {"model": "x"})[0], 403)
            self.assertEqual(self.post(url, "/v1/messages/count_tokens", {"model": "x"})[0], 403)
            self.assertEqual(len(up.seen), 2)

    def test_spend_cap_refuses(self):
        up = FakeUpstream(ANTHROPIC_STREAM, "text/event-stream")
        self.addCleanup(up.close)
        with self.tmp() as d:
            url = self.start("anthropic-messages", up.url, "claude-opus-5-6", 1.0, d)  # one call's worst case is ~$2.6
            status, headers, body = self.post(url, "/v1/messages", PI_AFTER_COMPACTION)
            self.assertEqual(status, 402)
            self.assertEqual({k.lower(): v for k, v in headers.items()}["x-should-retry"], "false")
            err = json.loads(body)["error"]
            self.assertEqual(err["type"], "billing_error")
            self.assertIn(relay.SPEND_MARK, err["message"])
            self.assertEqual(up.seen, [])  # never sent
            self.assertEqual(settled(f"{d}/spend.json", "refused")["refused"], 1)

    def test_openai_end_to_end(self):
        answer = json.dumps({"id": "r", "object": "response", "status": "completed", "output": [],
                             "usage": {"input_tokens": 300_000, "output_tokens": 500,
                                       "input_tokens_details": {"cached_tokens": 200_000}}}).encode()
        up = FakeUpstream(answer, "application/json")
        self.addCleanup(up.close)
        with self.tmp() as d:
            url = self.start("openai-responses", up.url, "gpt-6.3-astra", 50, d)
            status, _, body = self.post(url, "/v1/responses", {"model": "x", "input": "hi", "stream": False,
                                                               "max_output_tokens": 1000})
            self.assertEqual((status, body), (200, answer))
            seen = up.seen[0]
            h = {k.lower(): v for k, v in seen["headers"].items()}
            self.assertEqual(seen["path"], "/v1/responses")
            self.assertEqual(h["authorization"], "Bearer sk-eval-test")
            self.assertNotIn("x-hf-bill-to", h)
            self.assertEqual(seen["body"]["reasoning"]["effort"], "max")
            self.assertIs(seen["body"]["store"], False)
            self.assertEqual(seen["body"]["input"], "hi")  # no Chat Completions conversion
            # 300k input: the long-context tier ($16 / $0.80 cached / $60)
            want = (100_000 * 16 + 200_000 * 0.8 + 500 * 60) / 1e6
            self.assertAlmostEqual(settled(f"{d}/spend.json")["spent_usd"], want)

    def test_refuses_to_start_without_cap_or_elsewhere(self):
        for upstream, cap in (("api.anthropic.com", 0), ("evil.example.com", 10)):
            with self.tmp() as d:
                tok = Path(d) / "tok"
                tok.write_text("k")
                env = {**os.environ, "HF_RELAY_API": "anthropic-messages", "HF_RELAY_MAX_USD": str(cap),
                       "HF_RELAY_SPEND_FILE": f"{d}/s.json"}
                r = subprocess.run([sys.executable, str(ROOT / "harbor_hf/relay.py"), str(free_port()), upstream,
                                    "claude-opus-5-6", "", str(tok)], env=env, capture_output=True, text=True, timeout=30)
                self.assertNotEqual(r.returncode, 0)
                self.assertIn("relay:", r.stderr)


class PiConfigTest(unittest.TestCase):
    def test_anthropic_messages(self):
        models, settings, thinking = pi_config.frontier_config("anthropic-messages", "claude-opus-5-6",
                                                               "http://127.0.0.1:18444/v1", "max", 262144, 128000)
        prov = models["providers"][pi_config.PROVIDER]
        self.assertEqual(prov["api"], "anthropic-messages")
        self.assertEqual(prov["baseUrl"], "http://127.0.0.1:18444")  # the SDK adds /v1/messages itself
        self.assertEqual(prov["apiKey"], pi_config.FRONTIER_DUMMY_KEY)
        self.assertFalse(prov["apiKey"].startswith("sk-ant-oat"))  # not read as an OAuth token
        self.assertEqual(prov["compat"], {"forceAdaptiveThinking": True, "supportsMessageThreads": False,
                                          "supportsMidConvoEffort": False})
        m = prov["models"][0]
        self.assertEqual(m["thinkingLevelMap"], {"max": "max", "off": None})  # off hidden: never thinking disabled
        self.assertEqual((m["contextWindow"], m["maxTokens"], m["reasoning"]), (262144, 128000, True))
        self.assertEqual(thinking, "max")
        self.assertTrue(settings["compaction"]["enabled"])

    def test_openai_responses(self):
        models, _, thinking = pi_config.frontier_config("openai-responses", "gpt-6.3-astra", "http://r/v1", "max", 262144,
                                                        128000)
        prov = models["providers"][pi_config.PROVIDER]
        self.assertEqual(prov["api"], "openai-responses")
        self.assertEqual(prov["baseUrl"], "http://r/v1")  # the SDK adds /responses
        self.assertEqual(prov["compat"], {"supportsMidConvoEffort": False})
        self.assertEqual(prov["models"][0]["thinkingLevelMap"], {"max": "max", "off": None})
        self.assertEqual(thinking, "max")

    def test_needs_effort_and_known_api(self):
        for effort in ("", "default", "off"):
            with self.assertRaises(ValueError):
                pi_config.frontier_config("anthropic-messages", "m", "u", effort, 1, 1)
        with self.assertRaises(ValueError):
            pi_config.frontier_config("openai-completions", "m", "u", "max", 1, 1)

    def test_pi_agent_uses_frontier_config(self):
        src = (ROOT / "harbor_hf/pi_agent.py").read_text()
        self.assertIn("frontier_config(self._api", src)
        self.assertIn("SpendCapReached", src)
        # the spend check runs before SERVER_ERROR: "$500.00" in the refusal must not read as a 500
        self.assertLess(src.index("if SPEND_CAP.search(msg)"), src.index("if SERVER_ERROR.search(msg)"))


class AbPiTest(unittest.TestCase):
    def test_spend_cap_is_not_rerun(self):
        ab_pi = _load("ab_pi_frontier", "evals/api/ab_pi.py")
        tr = ab_pi.Transcript()
        _, body = relay.refusal("anthropic-messages", {"spent": 500.0, "inflight": 0, "call": 2, "cap": 500.0})
        tr.last = {"stopReason": "error", "errorMessage": "402 " + body.decode()}
        self.assertIsNone(tr.server_error())
        self.assertIn(relay.SPEND_MARK, tr.spend_cap())
        tr.last = {"stopReason": "error", "errorMessage": "503 Service Unavailable"}
        self.assertIsNone(tr.spend_cap())
        self.assertTrue(tr.server_error())


class KeysTest(unittest.TestCase):
    def test_eval_key_first_then_fallback(self):
        self.assertEqual(frontier.api_key("anthropic", {"EVAL_ANTHROPIC_API_KEY": "a", "ANTHROPIC_API_KEY": "b"}),
                         ("a", "EVAL_ANTHROPIC_API_KEY"))
        self.assertEqual(frontier.api_key("anthropic", {"ANTHROPIC_API_KEY": "b"}), ("b", "ANTHROPIC_API_KEY"))
        self.assertEqual(frontier.api_key("openai", {"OPENAI_API_KEY": "hf-jobs-relay", "EVAL_OPENAI_API_KEY": "c"}),
                         ("c", "EVAL_OPENAI_API_KEY"))
        with self.assertRaises(RuntimeError):
            frontier.api_key("openai", {"OPENAI_API_KEY": "hf-jobs-relay"})  # run.py's dummy is never a key
        with self.assertRaises(RuntimeError):
            frontier.api_key("anthropic", {})

    def test_relay_token_for_frontier_hosts(self):
        from harbor_hf.model_auth import relay_token
        with mock.patch.dict(os.environ, {"EVAL_ANTHROPIC_API_KEY": "ant", "MODEL_RELAY_TOKEN": "other"}):
            self.assertEqual(relay_token("api.anthropic.com"), "ant")
        with mock.patch.dict(os.environ, {"EVAL_OPENAI_API_KEY": "oai"}):
            self.assertEqual(relay_token("api.openai.com"), "oai")

    def test_relay_env(self):
        e = frontier.relay_env("anthropic", "max", "25", "/x/spend.json")
        self.assertEqual(e, {"HF_RELAY_API": "anthropic-messages", "HF_RELAY_EFFORT": "max", "HF_RELAY_MAX_USD": "25.0",
                             "HF_RELAY_SPEND_FILE": "/x/spend.json"})
        with self.assertRaises(ValueError):
            frontier.relay_env("anthropic", "max", None, "/x")
        with self.assertRaises(ValueError):
            frontier.relay_env("openai", "", "5", "/x")
        self.assertEqual(frontier.provider_of_host("api.openai.com"), "openai")
        self.assertIsNone(frontier.provider_of_host("router.huggingface.co"))

    def test_run_agent_config(self):
        from harbor_hf import benchmark, run
        prof = benchmark.load("terminal-bench")
        a = run.parse_args(["--benchmark", "terminal-bench", "--agent", "pi", "--model-id", "claude-opus-5-6",
                            "--provider", "anthropic"])
        env = {"HF_TOKEN": "x", "REASONING_EFFORT": "max", "HF_BILL_TO": "huggingface"}
        with mock.patch.dict(os.environ, env, clear=False):
            os.environ.pop("PI_MAX_TOKENS", None)
            cfg = run.agent_config(prof, a, "claude-opus-5-6")
            self.assertEqual(os.environ["HF_JOBS_MODEL_RELAY"], "api.anthropic.com|claude-opus-5-6|")  # no bill-to
        self.assertEqual(cfg["kwargs"]["api"], "anthropic-messages")
        self.assertEqual(cfg["kwargs"]["effort"], "max")
        self.assertEqual(cfg["kwargs"]["max_tokens"], frontier.MAX_OUTPUT["anthropic"])  # rows never set PI_MAX_TOKENS
        a = run.parse_args(["--benchmark", "terminal-bench", "--agent", "terminus-2", "--model-id", "m",
                            "--provider", "openai"])
        with mock.patch.dict(os.environ, env, clear=False), self.assertRaises(SystemExit):
            run.agent_config(prof, a, "m")

    def test_orchestrator_side_forced(self):
        src = (ROOT / "harbor_hf/hf_jobs.py").read_text()
        self.assertIn('== "orchestrator" or frontier_host(self._relay[0])', src)


class RowsAndSuitesTest(unittest.TestCase):
    def test_rows(self):
        from harbor_hf import models
        for key, prov, model in (("api-opus56", "anthropic", "claude-opus-5-6"), ("api-gpt63astra", "openai", "gpt-6.3-astra")):
            row = models.load()[key]
            self.assertEqual((row["env"]["PROVIDER"], row["env"]["MODEL_ID"]), (prov, model))
            self.assertEqual(row["env"]["REASONING_EFFORT"], "max")
            self.assertIn(model, relay.PRICES)
            self.assertEqual(row["board"]["licence"], "proprietary (API)")
        self.assertAlmostEqual(float(models.load()["api-opus56"]["env"]["PRICE_IN"]) * 1e6, relay.PRICES["claude-opus-5-6"]["input"])
        self.assertAlmostEqual(float(models.load()["api-gpt63astra"]["env"]["PRICE_OUT"]) * 1e6, relay.PRICES["gpt-6.3-astra"]["output"])

    def test_describe(self):
        from scripts.build_leaderboard import models as bm
        r = bm.describe("api-opus56", labels=False)
        self.assertEqual((r["org"], r["engine"], r["serving"], r["licence"]),
                         ("Anthropic", "API", "Anthropic API (direct)", "proprietary (API)"))
        self.assertEqual(bm.describe("api-gpt63astra", labels=False)["org"], "OpenAI")

    def test_hidden_by_default_everywhere(self):
        from scripts.build_leaderboard import hidden
        for key in hidden.FRONTIER_API_ROWS:
            self.assertEqual(hidden.label(hidden.BOARD[hidden.ALL][key]), "frontier API reference")
            self.assertEqual(hidden.level(key, "index"), hidden.FILTER)
        data = {"rows": [{"key": "api-opus56", "model": "Claude Opus 5.6 (API, max)"}, {"key": "x", "model": "X"}]}
        with mock.patch.object(hidden, "reasons", lambda board: {k: hidden.BOARD[hidden.ALL][k]
                                                                 for k in hidden.FRONTIER_API_ROWS}), \
                mock.patch.object(hidden, "_index_names", lambda: {}):
            hidden.apply("tb21", data, lambda r: r["key"])
        self.assertEqual([r["key"] for r in data["rows"]], ["x"])
        self.assertEqual(data["hidden_rows"][0]["hidden_label"], "frontier API reference")

    def test_suites_off(self):
        from scripts import queue_suites as qs
        self.assertEqual(qs.FRONTIER_API, ("api-opus56", "api-gpt63astra"))
        for key in qs.FRONTIER_API:
            self.assertTrue(key.startswith(qs.OFF_QUEUE))
        for s in qs.FRONTIER_API_SUITES:
            cfg = qs.SUITES[s]
            self.assertFalse(cfg.get("priority"))
            self.assertEqual({k for k, _, _ in cfg["rows"]}, set(qs.FRONTIER_API))
            self.assertIn("TRACES_REPO=OpenEvals/", cfg["env"])
        smoke = qs.parse_settings(qs.SUITES["fapi-smoke-tb21-pi"]["env"])
        self.assertEqual(smoke["TASKS"].split(","), list(qs.FRONTIER_SMOKE_TASKS))
        self.assertEqual(smoke["BENCHMARK"], "terminal-bench-2-1")

    def test_launcher_plan_and_guard(self):
        fa = _load("frontier_api_launcher", "scripts/frontier_api.py")
        ds = fa.jobs("fapi-deepswe-pi", ["api-gpt63astra"])
        self.assertEqual(len(ds), 4)
        self.assertEqual(sum(j["tasks"] for j in ds), 113)
        self.assertEqual(ds[0]["job"], "fapi-deepswe-pi-api-gpt63astra-1")
        smoke = fa.jobs("fapi-smoke-tb21-pi")
        self.assertEqual([j["job"] for j in smoke], ["fapi-smoke-tb21-pi-api-opus56", "fapi-smoke-tb21-pi-api-gpt63astra"])
        with mock.patch.dict(os.environ, {}, clear=False), mock.patch.object(fa.subprocess, "run") as run:
            os.environ.pop("FRONTIER_LAUNCH_APPROVED", None)
            with self.assertRaises(SystemExit):
                fa.main(["launch", "fapi-smoke-tb21-pi", "--row", "api-opus56", "--max-usd", "5"])
            os.environ["FRONTIER_LAUNCH_APPROVED"] = "1"
            with self.assertRaises(SystemExit):  # no cap
                fa.main(["launch", "fapi-smoke-tb21-pi", "--row", "api-opus56"])
            run.assert_not_called()


FAKE_HF = r"""#!/usr/bin/env python3
import json, os, sys
a = sys.argv[1:]
if a[:2] == ["jobs", "run"]:
    i = a.index("--secrets-file")
    names = sorted(l.split("=", 1)[0] for l in open(a[i + 1]) if "=" in l)
    env = [a[j + 1].split("=", 1)[0] for j, x in enumerate(a) if x == "-e"]
    open(os.environ["FAKE_HF_OUT"], "w").write(json.dumps({"secrets": names, "env": env}))
print("huggingface/000000000000000000000000")
"""


class LaunchJobTest(unittest.TestCase):
    """The evaluation key's path through scripts/launch_job.sh (a stand-in `hf` records what the job would get)."""

    def launch(self, extra):
        with tempfile.TemporaryDirectory() as d:
            (Path(d) / "hf").write_text(FAKE_HF)
            os.chmod(Path(d) / "hf", 0o755)
            out = Path(d) / "out.json"
            head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
            env = {"PATH": f"{d}:{os.environ['PATH']}", "HOME": d, "HF_TOKEN": "hf_x", "GIT_REF": head,
                   "PYTHON": sys.executable, "FAKE_HF_OUT": str(out), "BENCHMARK": "terminal-bench-2-1", "AGENT": "pi",
                   "MODEL_ID": "claude-opus-5-6", "PROVIDER": "anthropic", "TRACES_REPO": "OpenEvals/terminal-bench-harbor-traces",
                   "JOB_NAME": "t", **extra}
            r = subprocess.run(["bash", "scripts/launch_job.sh"], cwd=ROOT, env=env, capture_output=True, text=True,
                               timeout=300)
            return r, (json.loads(out.read_text()) if out.exists() else None)

    def test_key_as_secret_with_cap(self):
        r, got = self.launch({"EVAL_ANTHROPIC_API_KEY": "sk-eval", "MAX_USD": "20"})
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertEqual(got["secrets"], ["EVAL_ANTHROPIC_API_KEY", "HF_TOKEN"])
        self.assertIn("MAX_USD", got["env"])
        self.assertNotIn("sk-eval", r.stdout + r.stderr)

    def test_fallback_key(self):
        r, got = self.launch({"ANTHROPIC_API_KEY": "sk-fallback", "MAX_USD": "20"})
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertEqual(got["secrets"], ["EVAL_ANTHROPIC_API_KEY", "HF_TOKEN"])
        self.assertIn("fallback", r.stdout)

    def test_refused_without_key_or_cap(self):
        r, got = self.launch({"MAX_USD": "20"})
        self.assertNotEqual(r.returncode, 0)
        self.assertIsNone(got)
        r, got = self.launch({"EVAL_ANTHROPIC_API_KEY": "sk-eval"})
        self.assertNotEqual(r.returncode, 0)
        self.assertIn("MAX_USD", r.stdout)

    def test_queue_build_never_carries_it(self):
        with tempfile.TemporaryDirectory() as d:
            r, got = self.launch({"EVAL_ANTHROPIC_API_KEY": "sk-eval", "GPU_QUEUE_CAPTURE": f"{d}/cap"})
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertEqual(got["secrets"], ["HF_TOKEN"])


if __name__ == "__main__":
    unittest.main()
