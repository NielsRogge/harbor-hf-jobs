"""Unit tests for Cuckoo Engine (.sph) serving integration (scripts/serve_cuckoo.sh)."""

from __future__ import annotations

import http.server
import json
import subprocess
import threading
import unittest
from pathlib import Path

from harbor_hf import models, reasoning_effort, reasoning_history
from scripts.build_leaderboard import models as board_models
from scripts.verify import checks, live

ROOT = Path(__file__).resolve().parent.parent


class _ApplyTemplateServer(http.server.BaseHTTPRequestHandler):
    seen: list = []

    def log_message(self, *a):
        pass

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        type(self).seen.append((self.path, body))
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        if self.path == "/apply-template":
            eff = body.get("reasoning_effort") or ""
            eff_line = f"Reasoning effort is set to {eff}.\n" if eff else ""
            prompt = f"{eff_line}<think>\n{reasoning_history.MARK_LOOP}\n</think>\n"
            self.wfile.write(json.dumps({"prompt": prompt}).encode())
        else:
            self.wfile.write(json.dumps({"choices": [{"message": {"content": "OK"}}]}).encode())


class CuckooServeTest(unittest.TestCase):
    def test_serve_script_syntax_and_defaults(self):
        sh = ROOT / "scripts/serve_cuckoo.sh"
        r = subprocess.run(["bash", "-n", str(sh)], capture_output=True, text=True)
        self.assertEqual(r.returncode, 0, r.stderr)
        src = sh.read_text()
        self.assertIn('LOOP_GUARD="${CUCKOO_LOOP_GUARD:-off}"', src)
        self.assertIn('SSE_KEEPALIVE_S="${CUCKOO_SSE_KEEPALIVE_S:-15}"', src)
        self.assertIn('KV_CODEC="${CUCKOO_KV_CODEC:-turbo}"', src)
        self.assertIn('CTX="${CUCKOO_CTX:-262144}"', src)
        self.assertIn("cuckoo-engine[llm] @ git+https://github.com/Nondual-Observer/cuckoo-runtime.git@", src)
        self.assertIn("CUCKOO VRAM peak", src)
        self.assertIn("PROVIDER=cuckoo", src)

    def test_launch_job_wiring(self):
        launch = (ROOT / "scripts/launch_job.sh").read_text()
        self.assertIn('elif [[ -n "${CUCKOO_MODEL:-}" ]]; then', launch)
        self.assertIn("ENTRY=scripts/serve_cuckoo.sh", launch)
        for var in ("CUCKOO_MODEL", "CUCKOO_SPH_FILE", "CUCKOO_REVISION", "CUCKOO_CTX",
                    "CUCKOO_KV_CODEC", "CUCKOO_PARALLEL", "CUCKOO_LOOP_GUARD",
                    "CUCKOO_SSE_KEEPALIVE_S", "CUCKOO_PREBENCH_ARGS"):
            self.assertIn(f" {var} ", launch)

    def test_apply_template_preflights(self):
        srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _ApplyTemplateServer)
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        try:
            base = f"http://127.0.0.1:{srv.server_port}/v1"
            p_rh = reasoning_history.render_server("cuckoo", base, "m")
            self.assertEqual(reasoning_history.classify(p_rh)[0], "last-turn")
            p_re = reasoning_effort.render("cuckoo", base, "m", "xhigh")
            self.assertTrue(reasoning_effort.verdict(p_re, "xhigh")[0])
        finally:
            srv.shutdown()
            srv.server_close()

    def test_verify_and_leaderboard_helpers(self):
        self.assertEqual(models.repo({"CUCKOO_MODEL": "Nondual-Observer/Qwen3.5-9B-DOT-Cuckoo"}),
                         "Nondual-Observer/Qwen3.5-9B-DOT-Cuckoo")
        self.assertEqual(checks._engine({"CUCKOO_MODEL": "Nondual-Observer/Qwen3.5-9B-DOT-Cuckoo"}), "cuckoo")
        self.assertEqual(live.busy_from_metrics("cuckoo:requests_processing 3\n"), 3)
        self.assertEqual(board_models.serving("cuckoo", "h200", {"N_CONCURRENT": "4"}),
                         "cuckoo-engine on H200, 4 slots")


if __name__ == "__main__":
    unittest.main()
