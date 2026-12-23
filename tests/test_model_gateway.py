"""scripts/model_gateway.py against a stub model server, and which token the relay sends where."""
import http.client
import http.server
import importlib.util
import json
import os
import threading
import time
import unittest
from pathlib import Path
from unittest.mock import patch

from harbor_hf.model_auth import relay_token

spec = importlib.util.spec_from_file_location(
    "model_gateway", Path(__file__).resolve().parents[1] / "scripts" / "model_gateway.py")
gateway = importlib.util.module_from_spec(spec)
spec.loader.exec_module(gateway)
CHAT = "/v1/chat/completions"


class Stub(http.server.BaseHTTPRequestHandler):
    calls: list = []

    def log_message(self, *a):
        pass

    def do_GET(self):
        self.reply(200, "application/json", [b'{"data": []}'])

    def do_POST(self):
        req = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        Stub.calls.append((req, self.headers.get("Authorization")))
        time.sleep(req.get("delay", 0))
        if req.get("fail"):
            return self.reply(500, "application/json", [b"boom"])
        if req.get("drop"):
            return self.connection.close()
        parts = [b'data: {"a"', b': 1}\n\n', b"data: [DONE]\n\n"]
        self.reply(200, "text/event-stream", parts, req.get("gap", 0))

    def reply(self, status, ctype, parts, gap=0):
        self.send_response(status)
        self.send_header("Content-Type", ctype)
        self.end_headers()
        for p in parts:
            self.wfile.write(p)
            self.wfile.flush()
            time.sleep(gap)


class GatewayTest(unittest.TestCase):
    def setUp(self):
        Stub.calls = []
        self.up = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Stub)
        self.gw = gateway.make_server(0, self.up.server_address[1], "key", heartbeat=0.1)
        for s in (self.up, self.gw):
            threading.Thread(target=s.serve_forever, daemon=True).start()
            self.addCleanup(s.server_close)
            self.addCleanup(s.shutdown)

    def call(self, method, path, body=None, auth="Bearer key"):
        c = http.client.HTTPConnection("127.0.0.1", self.gw.server_address[1], timeout=10)
        self.addCleanup(c.close)
        c.request(method, path, body=json.dumps(body) if body is not None else None,
                  headers={"Authorization": auth} if auth else {})
        r = c.getresponse()
        return r.status, r.read()

    def test_key_and_paths(self):
        for auth in (None, "Bearer nope", "key"):
            self.assertEqual(self.call("GET", "/v1/models", auth=auth)[0], 401)
        self.assertEqual(self.call("GET", "/v1/models"), (200, b'{"data": []}'))
        for method, path in (("GET", "/admin"), ("GET", "/api/status"), ("GET", "/v1/../admin"),
                             ("POST", "/v1/models"), ("GET", CHAT)):
            self.assertEqual(self.call(method, path, body={} if method == "POST" else None)[0], 403, path)
        self.assertEqual(Stub.calls, [])

    def test_stream_unchanged_and_key_not_forwarded(self):
        status, body = self.call("POST", CHAT, {"stream": True})
        self.assertEqual((status, body), (200, b'data: {"a": 1}\n\ndata: [DONE]\n\n'))
        self.assertIsNone(Stub.calls[0][1])

    def test_heartbeat_never_splits_an_event(self):
        status, body = self.call("POST", CHAT, {"stream": True, "delay": 0.35, "gap": 0.35})
        self.assertEqual(status, 200)
        self.assertTrue(body.startswith(b": waiting\n\n"))
        self.assertEqual(body.replace(b": waiting\n\n", b""), b'data: {"a": 1}\n\ndata: [DONE]\n\n')
        self.assertIn(b'data: {"a": 1}\n\n: waiting\n\n', body)

    def test_errors(self):
        self.assertEqual(self.call("POST", CHAT, {"stream": True, "fail": True}), (500, b"boom"))
        self.assertEqual(self.call("POST", CHAT, {"stream": False, "drop": True})[0], 502)
        for kind, text in (("fail", b"500 boom"), ("drop", b"502 Bad Gateway")):
            status, body = self.call("POST", CHAT, {"stream": True, "delay": 0.35, kind: True})
            self.assertEqual(status, 200)
            self.assertIn(b'data: {"error": {"message": "' + text, body)


class RelayTokenTest(unittest.TestCase):
    def test_hf_token_only_to_hf_hosts(self):
        with patch("huggingface_hub.get_token", return_value="hf"), patch.dict(os.environ, {"MODEL_RELAY_TOKEN": "own"}):
            for host in ("router.huggingface.co", "6b25--8080.hf.jobs"):
                self.assertEqual(relay_token(host), "hf")
            for host in ("mac.example.com", "x.hf.jobs.example.com", "example.com/.hf.jobs", "a.b.hf.jobs",
                         "http://127.0.0.1:80", "router.huggingface.co.example.com", "x.hf.jobs\n"):
                self.assertEqual(relay_token(host), "own", host)
        with patch.dict(os.environ, {"MODEL_RELAY_TOKEN": ""}), self.assertRaises(RuntimeError):
            relay_token("mac.example.com")


if __name__ == "__main__":
    unittest.main()
