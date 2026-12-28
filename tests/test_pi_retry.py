"""Pi's retry budget (harbor_hf/pi_config.py RETRY_*): a llama-server restart (503 "Loading model" for longer than
Pi's default 14 s of retries) must not end the session."""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from unittest import mock

from harbor_hf.pi_config import RETRY_MAX, config, retry_settings


class RetrySettingsTest(unittest.TestCase):
    def test_default_waits_minutes(self):
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("PI_RETRY_MAX", None)
            os.environ.pop("PI_RETRY_BASE_MS", None)
            r = config("m", "http://x/v1")[1]["retry"]
        self.assertEqual(r["maxRetries"], RETRY_MAX)
        self.assertTrue(r["enabled"])
        total = sum(min(r["baseDelayMs"] * 2 ** i, r["maxAgentDelayMs"]) for i in range(r["maxRetries"]))
        self.assertGreater(total / 1000, 300)  # longer than a restart of the largest GGUF rows

    def test_env_override_and_off(self):
        with mock.patch.dict(os.environ, {"PI_RETRY_MAX": "3", "PI_RETRY_BASE_MS": "2000"}):
            self.assertEqual(retry_settings()["maxRetries"], 3)
        self.assertFalse(retry_settings(0)["enabled"])


class _Restarting(BaseHTTPRequestHandler):
    """503 "Loading model" (llama-server while it loads) for the first FAILS requests, then a plain answer."""
    FAILS = 4
    requests = 0

    def log_message(self, *a):
        pass

    def do_POST(self):
        self.rfile.read(int(self.headers["Content-Length"]))
        type(self).requests += 1
        if type(self).requests <= self.FAILS:
            body = json.dumps({"error": {"message": "Loading model", "type": "unavailable_error", "code": 503}})
            self.send_response(503)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body.encode())
            return
        chunks = [{"id": "c", "object": "chat.completion.chunk", "created": 0, "model": "m",
                   "choices": [{"index": 0, "delta": {"role": "assistant", "content": "done"}, "finish_reason": None}]},
                  {"id": "c", "object": "chat.completion.chunk", "created": 0, "model": "m",
                   "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
                   "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2}}]
        data = "".join(f"data: {json.dumps(c)}\n\n" for c in chunks) + "data: [DONE]\n\n"
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data.encode())


class PiRetryEndToEndTest(unittest.TestCase):
    def test_session_survives_a_server_restart(self):
        pi = os.environ.get("PI_TEST_BIN") or shutil.which("pi")
        if not pi:
            self.skipTest("pi not installed (set PI_TEST_BIN)")
        _Restarting.requests = 0
        srv = ThreadingHTTPServer(("127.0.0.1", 0), _Restarting)
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        with tempfile.TemporaryDirectory() as d, mock.patch.dict(os.environ, {"PI_RETRY_BASE_MS": "100"}):
            os.environ.pop("PI_RETRY_MAX", None)
            agent = Path(d, "agent")
            agent.mkdir()
            models, settings, _ = config("m", f"http://127.0.0.1:{srv.server_port}/v1")
            (agent / "models.json").write_text(json.dumps(models))
            (agent / "settings.json").write_text(json.dumps(settings))
            env = {**os.environ, "PI_CODING_AGENT_DIR": str(agent), "PI_OFFLINE": "1", "PI_SKIP_VERSION_CHECK": "1",
                   "PI_TELEMETRY": "0", "OPENAI_API_KEY": "x"}
            res = subprocess.run([pi, "--print", "--mode", "json", "--session-dir", str(agent / "s"), "--provider",
                                  "hfrelay", "--model", "m", "go"], cwd=d, env=env, capture_output=True, text=True,
                                 timeout=60, stdin=subprocess.DEVNULL)
        srv.shutdown()
        self.assertEqual(_Restarting.requests, _Restarting.FAILS + 1, res.stdout[-2000:] + res.stderr[-2000:])
        ends = [json.loads(line) for line in res.stdout.splitlines() if line.startswith('{"type":"auto_retry_end"')]
        self.assertTrue(ends and ends[-1]["success"], res.stdout[-2000:])


if __name__ == "__main__":
    unittest.main()
