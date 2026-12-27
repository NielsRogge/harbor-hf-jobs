"""Pi's per-call bash limit (PI_BASH_TIMEOUT_S, default 1800 s; user, 2026-12-27).

The end-to-end test runs a real Pi (PI_TEST_BIN, or `pi` on PATH; skipped without one) against a fake Chat Completions
server whose model asks for one bash call that sleeps past the limit, and checks that the command (and a background child
in its process group) was killed and that the model got Pi's timeout message with the output so far."""
from __future__ import annotations

import asyncio
import json
import os
import shutil
import subprocess
import tempfile
import threading
import time
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from harbor_hf.pi_config import BASH_TIMEOUT_S, bash_timeout_extension, config


class ExtensionSourceTest(unittest.TestCase):
    def test_default_is_30_minutes(self):
        self.assertEqual(BASH_TIMEOUT_S, 1800)
        self.assertIn("const limit = 1800;", bash_timeout_extension(BASH_TIMEOUT_S))

    def test_off_and_override(self):
        self.assertIsNone(bash_timeout_extension(0))
        self.assertIsNone(bash_timeout_extension("0"))
        self.assertIsNone(bash_timeout_extension(None))
        self.assertIn("const limit = 90;", bash_timeout_extension("90"))

    def test_handler_sets_missing_and_lowers_longer_timeouts_only(self):
        node = shutil.which("node")
        if not node:
            self.skipTest("node not installed")
        with tempfile.TemporaryDirectory() as d:
            ext = Path(d, "ext.mjs")
            ext.write_text(bash_timeout_extension(1800))
            js = ("import f from %s;let h;f({on:(e,fn)=>{h=fn}});const out=[];"
                  "for (const [n,i] of [['bash',{command:'x'}],['bash',{command:'x',timeout:600}],"
                  "['bash',{command:'x',timeout:7200}],['read',{path:'x'}]]){h({toolName:n,input:i});out.push(i.timeout??null)}"
                  "console.log(JSON.stringify(out))") % json.dumps(str(ext))
            res = subprocess.run([node, "--input-type=module", "-e", js], capture_output=True, text=True, check=True)
            self.assertEqual(json.loads(res.stdout), [1800, 600, 1800, None])


class AgentSetupTest(unittest.TestCase):
    def _setup_cmd(self, **kw):
        from harbor_hf.pi_agent import PreinstalledPi

        class Env:
            pass

        agent = PreinstalledPi.__new__(PreinstalledPi)
        cmds = []

        async def exec_as_agent(environment, command, env=None, **_):
            cmds.append(command)
            raise StopAsyncIteration  # stop after the setup command

        try:
            PreinstalledPi.__init__(agent, logs_dir=Path(tempfile.mkdtemp()), model_name="hfrelay/m", **kw)
        except TypeError:
            self.skipTest("harbor Pi signature differs")
        agent.exec_as_agent = exec_as_agent
        with self.assertRaises(StopAsyncIteration):
            asyncio.run(PreinstalledPi.run(agent, "do it", Env(), None))
        return cmds[0]

    def test_setup_writes_extension_by_default(self):
        cmd = self._setup_cmd()
        self.assertIn("/tmp/.pi-agent/extensions/bash-timeout.js", cmd)
        self.assertIn("const limit = 1800;", cmd)

    def test_env_override_and_off(self):
        self.assertIn("const limit = 120;", self._setup_cmd(bash_timeout_s=120))
        self.assertNotIn("bash-timeout.js", self._setup_cmd(bash_timeout_s=0))

    def test_run_py_reads_pi_bash_timeout_s(self):
        src = Path(__file__).resolve().parents[1].joinpath("harbor_hf/run.py").read_text()
        self.assertIn('"bash_timeout_s": int(float(_env("PI_BASH_TIMEOUT_S", d.get("bash_timeout_s", 1800))))', src)


class _FakeModel(BaseHTTPRequestHandler):
    """Turn 1: a bash call that prints, then sleeps 20 s (with a background child). Turn 2: a closing message."""
    requests: list = []
    CMD = "echo started-$$; (sleep 8; echo leaked > LEAK) & sleep 20; echo never"

    def log_message(self, *a):
        pass

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        type(self).requests.append(body)
        if len(type(self).requests) == 1:
            delta = {"role": "assistant", "tool_calls": [{"index": 0, "id": "call_1", "type": "function", "function": {
                "name": "bash", "arguments": json.dumps({"command": self.CMD.replace("LEAK", self.server.leak)})}}]}
            finish = "tool_calls"
        else:
            delta, finish = {"role": "assistant", "content": "done"}, "stop"
        chunks = [{"id": "c", "object": "chat.completion.chunk", "created": 0, "model": "m",
                   "choices": [{"index": 0, "delta": delta, "finish_reason": None}]},
                  {"id": "c", "object": "chat.completion.chunk", "created": 0, "model": "m",
                   "choices": [{"index": 0, "delta": {}, "finish_reason": finish}],
                   "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2}}]
        data = "".join(f"data: {json.dumps(c)}\n\n" for c in chunks) + "data: [DONE]\n\n"
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data.encode())


class PiEndToEndTest(unittest.TestCase):
    def test_hung_command_is_killed_and_agent_sees_timeout(self):
        pi = os.environ.get("PI_TEST_BIN") or shutil.which("pi")
        if not pi:
            self.skipTest("pi not installed (set PI_TEST_BIN)")
        _FakeModel.requests = []
        srv = ThreadingHTTPServer(("127.0.0.1", 0), _FakeModel)
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        with tempfile.TemporaryDirectory() as d:
            srv.leak = os.path.join(d, "leak")
            agent = Path(d, "agent")
            (agent / "extensions").mkdir(parents=True)
            models, settings, _ = config("m", f"http://127.0.0.1:{srv.server_port}/v1")
            (agent / "models.json").write_text(json.dumps(models))
            (agent / "settings.json").write_text(json.dumps(settings))
            (agent / "extensions" / "bash-timeout.js").write_text(bash_timeout_extension(2))
            env = {**os.environ, "PI_CODING_AGENT_DIR": str(agent), "PI_OFFLINE": "1", "PI_SKIP_VERSION_CHECK": "1",
                   "PI_TELEMETRY": "0", "OPENAI_API_KEY": "x"}
            t0 = time.time()
            res = subprocess.run([pi, "--print", "--mode", "json", "--session-dir", str(agent / "s"), "--provider",
                                  "hfrelay", "--model", "m", "go"], cwd=d, env=env, capture_output=True, text=True,
                                 timeout=50, stdin=subprocess.DEVNULL)
            took = time.time() - t0
            srv.shutdown()
            self.assertLess(took, 15, res.stdout[-2000:] + res.stderr[-2000:])
            self.assertEqual(len(_FakeModel.requests), 2, res.stderr[-2000:])
            tool = [m for m in _FakeModel.requests[1]["messages"] if m.get("role") == "tool"]
            text = json.dumps(tool)
            self.assertIn("Command timed out after 2 seconds", text)
            self.assertIn("started-", text)  # the output so far
            self.assertNotIn("never", text)
            time.sleep(max(0, 10 - took))  # the background child of the killed group must not write
            self.assertFalse(os.path.exists(srv.leak))


if __name__ == "__main__":
    unittest.main()
