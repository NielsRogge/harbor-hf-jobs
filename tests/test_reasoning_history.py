"""Reasoning-history preflight and scripts/check_template.py, offline: python3 -m unittest tests.test_reasoning_history"""
import contextlib
import io
import json
import os
import struct
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from unittest import mock

from harbor_hf import models
from harbor_hf import reasoning_history as rh

ROOT = Path(__file__).resolve().parent.parent

# Minimal templates with each behaviour, reading the field the way HF templates do.
KEEP = ("{% for m in messages %}<{{ m.role }}>{% if m.reasoning_content %}<think>{{ m.reasoning_content }}</think>"
        "{% endif %}{{ m.content or '' }}{% endfor %}")
LAST_TURN = ("{% set ns = namespace(last=-1) %}{% for m in messages %}{% if m.role == 'user' %}"
             "{% set ns.last = loop.index0 %}{% endif %}{% endfor %}{% for m in messages %}<{{ m.role }}>"
             "{% if m.reasoning_content and loop.index0 > ns.last %}<think>{{ m.reasoning_content }}</think>{% endif %}"
             "{{ m.content or '' }}{% endfor %}")
STRIP = "{% for m in messages %}<{{ m.role }}>{{ m.content or '' }}{% endfor %}"
# LFM3-style: keeps only the current loop's reasoning unless preserve_thinking is set.
PRESERVE = "{% set preserve_thinking = preserve_thinking | default(false) %}" + LAST_TURN.replace(
    "loop.index0 > ns.last", "(preserve_thinking or loop.index0 > ns.last)")
# Like Qwen3.8's GGUF templates: reads reasoning_content only, so a vLLM-style `reasoning` field is lost.
GENERATION_TAG = "{% for m in messages %}{% generation %}{{ m.reasoning_content or '' }}{% endgeneration %}{% endfor %}"


class Classify(unittest.TestCase):
    def test_templates(self):
        for tmpl, want in ((KEEP, "keep"), (LAST_TURN, "last-turn"), (STRIP, "strip"), (GENERATION_TAG, "keep")):
            with self.subTest(want):
                self.assertEqual(rh.classify(rh.render_offline(tmpl))[0], want)

    def test_field_not_read(self):
        self.assertEqual(rh.classify(rh.render_offline(KEEP, "reasoning"))[0], "strip")

    def test_other(self):
        self.assertEqual(rh.classify(f"{rh.MARK_EARLY} {rh.MARK_EARLY_FINAL}")[0], "other")

    def test_nemochonk_tools_template_strips(self):
        # The template behind the NemoChonk llama.cpp rows (~15 points lost on DeepSWE): it must stay detectable.
        for name in ("nemochonk_tools.jinja", "nemochonk_tools_max.jinja"):
            tmpl = (ROOT / "harbor_hf/templates" / name).read_text()
            self.assertEqual(rh.classify(rh.render_offline(tmpl))[0], "strip", name)

    def test_canned_conversation(self):
        msgs = rh.messages("reasoning")
        self.assertEqual([m["role"] for m in msgs][-1], "tool")
        self.assertEqual(sum("reasoning" in m for m in msgs), 3)
        self.assertIsInstance(msgs[2]["tool_calls"][0]["function"]["arguments"], str)  # as Pi sends them


class FakeServer:
    """llama-server's /apply-template, vLLM's /tokenize + /detokenize, TabbyAPI's /v1/token/*, rendering with a
    jinja template; records the requests."""

    def __init__(self, template: str, defaults: dict | None = None):
        self.template, self.requests, self.defaults = template, [], defaults or {}
        outer = self

        class H(BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                outer.requests.append((self.path, body))
                msgs = body.get("messages") or body.get("text")
                kw = {**outer.defaults, **body.get("chat_template_kwargs", {})}
                if self.path == "/apply-template":
                    out = {"prompt": rh.render_jinja(outer.template, msgs, body.get("tools"), **kw)}
                elif self.path in ("/tokenize", "/v1/token/encode"):
                    out = {"tokens": [ord(c) for c in rh.render_jinja(outer.template, msgs, body.get("tools"), **kw)]}
                elif self.path == "/detokenize":
                    out = {"prompt": "".join(map(chr, body["tokens"]))}
                elif self.path == "/v1/token/decode":
                    out = {"text": "".join(map(chr, body["tokens"]))}
                else:
                    self.send_response(404)
                    self.end_headers()
                    return
                data = json.dumps(out).encode()
                self.send_response(200)
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

        self.httpd = HTTPServer(("127.0.0.1", 0), H)
        self.url = f"http://127.0.0.1:{self.httpd.server_address[1]}/v1"

    def __enter__(self):
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()
        return self

    def __exit__(self, *a):
        self.httpd.shutdown()
        self.httpd.server_close()


def run_preflight(server, url, **env):
    out = io.StringIO()
    with mock.patch.dict(os.environ, env, clear=False), contextlib.redirect_stdout(out):
        for k in ("REASONING_HISTORY", "REASONING_HISTORY_MODE", "REASONING_EFFORT"):
            if k not in env:
                os.environ.pop(k, None)
        result = rh.preflight(server, url, "m")
    return result, out.getvalue()


class Preflight(unittest.TestCase):
    def test_llama_match_and_mismatch(self):
        with FakeServer(KEEP) as s:
            self.assertEqual(run_preflight("llama.cpp", s.url, REASONING_HISTORY="keep")[0], "keep")
            self.assertEqual(s.requests[0][0], "/apply-template")
            self.assertIn("reasoning_content", json.dumps(s.requests[0][1]))
        with FakeServer(STRIP) as s, self.assertRaises(SystemExit) as cm:
            run_preflight("llama.cpp", s.url, REASONING_HISTORY="keep")
        self.assertIn("MISMATCH", str(cm.exception))

    def test_warn_mode_and_unchecked(self):
        with FakeServer(STRIP) as s:
            res, out = run_preflight("llama.cpp", s.url, REASONING_HISTORY="keep", REASONING_HISTORY_MODE="warn")
            self.assertEqual(res, "strip")
            self.assertIn("WARNING REASONING HISTORY MISMATCH", out)
            res, out = run_preflight("llama.cpp", s.url)
            self.assertEqual(res, "strip")
            self.assertIn("expected unchecked", out)

    def test_last_turn(self):
        with FakeServer(LAST_TURN) as s:
            self.assertEqual(run_preflight("llama.cpp", s.url, REASONING_HISTORY="last-turn")[0], "last-turn")
            with self.assertRaises(SystemExit):
                run_preflight("llama.cpp", s.url, REASONING_HISTORY="keep")

    def test_preserve_kwarg_must_be_on(self):
        # The template could keep earlier reasoning, but the server does not pass preserve_thinking: fail even when
        # the row's expectation is unchecked or matches the template's default.
        with FakeServer(PRESERVE) as s:
            for env in ({}, {"REASONING_HISTORY": "last-turn"}):
                with self.subTest(env), self.assertRaises(SystemExit) as cm:
                    run_preflight("llama.cpp", s.url, **env)
                self.assertIn("does not set it", str(cm.exception))
            self.assertEqual(s.requests[-1][1]["chat_template_kwargs"], rh.PRESERVE_KWARGS)
        with FakeServer(PRESERVE, defaults={"preserve_thinking": True}) as s:  # llama-server's --reasoning-preserve
            self.assertEqual(run_preflight("llama.cpp", s.url, REASONING_HISTORY="keep")[0], "keep")
            self.assertEqual(len(s.requests), 1)  # kept already: no second render
        with FakeServer(STRIP) as s:  # nothing to turn on: the plain mismatch only
            with self.assertRaises(SystemExit) as cm:
                run_preflight("llama.cpp", s.url, REASONING_HISTORY="keep")
            self.assertNotIn("does not set it", str(cm.exception))

    def test_preserve_kwargs_in(self):
        self.assertEqual(rh.preserve_kwargs_in(PRESERVE), ["preserve_thinking"])
        self.assertEqual(rh.preserve_kwargs_in(KEEP), [])

    def test_vllm_sends_reasoning_field(self):
        # vLLM streams `reasoning`, so Pi sends it back as `reasoning`: a template reading only
        # reasoning_content drops it there.
        with FakeServer(KEEP) as s:
            res, out = run_preflight("vllm", s.url, REASONING_EFFORT="high")
            self.assertEqual(res, "strip")
            path, body = s.requests[0]
            self.assertEqual((path, body["chat_template_kwargs"]), ("/tokenize", {"reasoning_effort": "high"}))
            self.assertEqual(s.requests[1][0], "/detokenize")
            self.assertIn("sent as reasoning;", out)

    def test_tabby(self):
        with FakeServer(KEEP) as s:
            self.assertEqual(run_preflight("tabbyapi", s.url, REASONING_HISTORY="keep")[0], "keep")
            self.assertEqual([p for p, _ in s.requests], ["/v1/token/encode", "/v1/token/decode"])

    def test_skipped(self):
        self.assertIsNone(run_preflight("primeintellect", None, REASONING_HISTORY="keep")[0])
        res, out = run_preflight("fermion", "http://127.0.0.1:9/v1", REASONING_HISTORY="keep")
        self.assertIsNone(res)
        self.assertIn("not checked", out)

    def test_unreachable(self):
        res, out = run_preflight("llama.cpp", "http://127.0.0.1:9/v1")  # unchecked: only logged
        self.assertIsNone(res)
        self.assertIn("could not render", out)
        with self.assertRaises(SystemExit):
            run_preflight("llama.cpp", "http://127.0.0.1:9/v1", REASONING_HISTORY="keep")

    def test_bad_value(self):
        with self.assertRaises(SystemExit):
            run_preflight("llama.cpp", "http://x/v1", REASONING_HISTORY="sometimes")


class Rows(unittest.TestCase):
    def test_expected_from_official(self):
        m = models.load()
        self.assertEqual(m["nemo-q8"]["env"]["REASONING_HISTORY"], "keep")
        self.assertEqual(m["nemo-mxfp4"]["env"]["REASONING_HISTORY"], "keep")
        self.assertEqual(m["lfm3-q80"]["env"]["REASONING_HISTORY"], "keep")  # preserve_thinking on (policy)
        self.assertNotIn("REASONING_HISTORY", m["api-qwen4"]["env"])  # API rows: the provider's template
        for key, r in m.items():
            self.assertIn(r["env"].get("REASONING_HISTORY", "keep"), rh.VALUES, key)


class CheckTemplate(unittest.TestCase):
    def test_read_gguf_template(self):
        from scripts.check_template import read_gguf_template

        def s(x):
            b = x.encode()
            return struct.pack("<Q", len(b)) + b

        kv = [(s("general.architecture") + struct.pack("<I", 8) + s("llama")),
              (s("tokenizer.ggml.tokens") + struct.pack("<IIQ", 9, 8, 2) + s("a") + s("bb")),
              (s("tokenizer.ggml.scores") + struct.pack("<IIQ", 9, 6, 2) + struct.pack("<ff", 0, 1)),
              (s("x.flag") + struct.pack("<I?", 7, True)),
              (s("tokenizer.chat_template") + struct.pack("<I", 8) + s(KEEP))]
        blob = b"GGUF" + struct.pack("<IQQ", 3, 0, len(kv)) + b"".join(kv)
        self.assertEqual(read_gguf_template(io.BytesIO(blob)), KEEP)
        self.assertIsNone(read_gguf_template(io.BytesIO(b"GGUF" + struct.pack("<IQQ", 3, 0, 1) + kv[0])))

    def test_cli_preserve_variant(self):
        from scripts import check_template

        with tempfile.NamedTemporaryFile("w", suffix=".jinja") as f:
            f.write(PRESERVE)
            f.flush()
            with contextlib.redirect_stdout(io.StringIO()) as out:
                rc = check_template.main(["--template-file", f.name, "--expect", "keep"])
        self.assertEqual(rc, 0, out.getvalue())  # served with the preserve kwargs, as llama-server does by default
        self.assertIn("reads preserve_thinking", out.getvalue())

    def test_cli_template_file(self):
        from scripts import check_template

        with contextlib.redirect_stdout(io.StringIO()) as out:
            rc = check_template.main(["--template-file", "harbor_hf/templates/nemochonk_tools.jinja", "--expect", "keep"])
        self.assertEqual(rc, 1)
        self.assertIn("MISMATCH", out.getvalue())


if __name__ == "__main__":
    unittest.main()
