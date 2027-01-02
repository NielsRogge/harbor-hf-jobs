"""2027-01-01 ~16:40 / ~17:05 (user): HLE-Diamond on the other ranked local rows (hle-index, diagnostic, H200 only), images
on for every row that can read them, and the serve scripts' image check at start."""
import base64
import json
import subprocess
import threading
import unittest
import zlib
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

from scripts import queue_suites as q
from scripts.verify import logic as L

ROOT = Path(__file__).resolve().parents[1]
ROWS = ("dsf-q2kxl-max", "nemoflash-mxfp4", "dsf-iq1s-max", "nemoexl3-3p12", "nemoexl3-2p12", "hy41f-int4", "muse15ora-2p5v2",
        "muse15gsq-iq3s", "dsfgsq-iq1m-max", "hy41acu-adq5q4", "q38fn-q4", "sabi15-q8", "muse15ac-gsqiq2xxss",
        "inkling-q4-xhigh", "nanb43-bf16v", "flint-q4", "gemma426-q4kxl", "lfm3-qadq40")
TEXT_ONLY = ("nanb43-bf16v", "flint-q4", "lfm3-qadq40", "hy41acu-adq5q4")  # hy41acu: text-only since 2027-01-02


def env(s):
    return dict(x.split("=", 1) for x in s.split())


class HleIndexTest(unittest.TestCase):
    def test_rows_and_terms(self):
        c, pilot = q.SUITES["hle-index"], q.SUITES["hle-pilot"]
        self.assertEqual([k for k, _, _ in c["rows"]], list(ROWS))
        self.assertEqual(c["env"], pilot["env"])
        self.assertTrue(c["diagnostic"] and not c["priority"])
        self.assertTrue(L.is_diagnostic("hle-index"))
        self.assertFalse(set(ROWS) & {k for k, _, _ in pilot["rows"]})
        e = env(c["env"])
        self.assertEqual((e["BENCHMARK"], e["LIMIT"], e["TRACES_REPO"]), ("hle", "300", "OpenEvals/hle-diamond-results"))
        self.assertNotIn("AGENT", e)  # direct setup, no Pi

    def test_row_settings(self):
        rows = {k: env(s) for k, s, _ in q.SUITES["hle-index"]["rows"]}
        base = {k: env(s) for k, s, _ in q.models.rows(*ROWS)}
        for k, e in rows.items():
            self.assertIn(e["JOB_FLAVOR"], ("h200", "h200x2"), k)
            self.assertEqual(e["JOB_FLAVOR"].endswith("x2"), base[k]["JOB_FLAVOR"].endswith("x2"), k)
            self.assertEqual(e["N_CONCURRENT"], base[k]["N_CONCURRENT"], k)
            self.assertNotIn("--language-model-only", e.get("VLLM_ARGS", ""), k)
            sees = bool(e.get("GGUF_MMPROJ") or e.get("TABBY_VISION") == "1" or k == "hy41f-int4")
            self.assertNotEqual(sees, k in TEXT_ONLY, k)
            self.assertEqual(e.get("HLE_NO_IMAGES") == "1", k in TEXT_ONLY, k)
            # everything else as the row's models.yaml entry
            for name, v in base[k].items():
                if name not in ("JOB_FLAVOR", "VLLM_ARGS"):
                    self.assertEqual(e[name], v, (k, name))
        self.assertEqual(rows["muse15ora-2p5v2"]["GGUF_MMPROJ_REPO"], "ggml-org/Muse-Glimmer-1.5-30B-GGUF")
        self.assertEqual(rows["hy41acu-adq5q4"]["HLE_RUN_TAG"], "txt")  # its own folder, apart from the projector run's answers
        self.assertEqual(rows["hy41f-int4"]["REASONING_EFFORT"], "high")

    def test_serve_scripts_pass_the_new_settings(self):
        launch = (ROOT / "scripts/launch_job.sh").read_text()
        for v in ("GGUF_MMPROJ_REPO", "GGUF_MMPROJ_REVISION", "TABBY_VISION", "HLE_NO_IMAGES"):
            self.assertIn(f" {v} ", launch)
        self.assertIn("scripts/vision_check.py", (ROOT / "scripts/job_archive.txt").read_text())
        for s in ("serve_llama.sh", "serve_vllm.sh", "serve_tabby.sh"):
            self.assertIn("scripts/vision_check.py", (ROOT / "scripts" / s).read_text(), s)


class _Server(BaseHTTPRequestHandler):
    mode = "ok"

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        image = any(p.get("type") == "image_url" for p in body["messages"][0]["content"])
        if image and self.mode == "refuse":
            self.send_response(400)
            self.end_headers()
            self.wfile.write(b'{"error": "image input is not supported"}')
            return
        if image:  # the PNG decodes
            url = body["messages"][0]["content"][1]["image_url"]["url"]
            raw = base64.b64decode(url.split(",", 1)[1])
            assert raw.startswith(b"\x89PNG") and zlib.decompress(raw[raw.index(b"IDAT") + 4:-16])
        n = 20 + (300 if image and self.mode == "ok" else 0)
        self.send_response(200)
        self.end_headers()
        self.wfile.write(json.dumps({"usage": {"prompt_tokens": n}}).encode())

    def log_message(self, *a):
        pass


class VisionCheckTest(unittest.TestCase):
    def run_check(self, mode):
        _Server.mode = mode
        srv = HTTPServer(("127.0.0.1", 0), _Server)
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        try:
            return subprocess.run(["python3", str(ROOT / "scripts/vision_check.py"), "--url",
                                   f"http://127.0.0.1:{srv.server_port}/v1", "--model", "m"], capture_output=True, text=True)
        finally:
            srv.shutdown()

    def test_modes(self):
        ok, refused, ignored = self.run_check("ok"), self.run_check("refuse"), self.run_check("ignore")
        self.assertEqual(ok.returncode, 0, ok.stdout)
        self.assertIn("VISION CHECK OK", ok.stdout)
        self.assertEqual((refused.returncode, ignored.returncode), (1, 1))
        self.assertIn("HTTP 400", refused.stdout)
        self.assertIn("ignores images", ignored.stdout)


if __name__ == "__main__":
    unittest.main()
