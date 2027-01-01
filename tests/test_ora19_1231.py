"""Ora 1.9bpw-OR EXL3 (user: queue it 2026-12-30; TabbyAPI build approved 2026-12-31 ~08:30): row muse15ora-1p9or, the
serve_tabby.sh options it needs (EXL3_WHEEL + sha256, EXL3_REVISION, EXL3_SUBDIR, TABBY_SAMPLING, TABBY_PREBENCH_ARGS) with the
default behaviour of the existing TabbyAPI rows unchanged, its suites (tier "ora2", cov3) and the boards' gating."""
import hashlib
import os
import subprocess
import tempfile
import unittest
from pathlib import Path

from harbor_hf import models
from scripts import queue_suites as q
from scripts.build_leaderboard import models as bm, runs
from scripts.verify import logic as L, rules as R

ROOT = Path(__file__).resolve().parents[1]
ROW = "muse15ora-1p9or"
REV = "8131e6afa60f6443c59df9e5362cd31376ba7498"
DEFAULT_WHEEL = ("https://github.com/turboderp-org/exllamav3/releases/download/v1.7.4/"
                 "exllamav3-1.7.4+cu128.torch2.9.0-cp312-cp312-linux_x86_64.whl")


def env(s):
    return {k: v.replace("|", " ") for k, v in (x.split("=", 1) for x in s.split())}


# Stand-ins for the tools serve_tabby.sh calls, so it runs up to TabbyAPI's start without a GPU or network. Each logs its
# arguments to $STUB_LOG. The stub server exits at once, so the script stops at "TabbyAPI exited" after writing config.yml.
STUBS = {
    "nvidia-smi": "exit 0",
    "git": 'echo "git $*" >> "$STUB_LOG"; if [ "$1" = clone ]; then mkdir -p "$4"; '
           "printf '[project]\\ndependencies = [\"fastapi\"]\\n' > \"$4/pyproject.toml\"; fi",
    "uv": 'echo "uv $*" >> "$STUB_LOG"; if [ "$1" = venv ]; then eval "v=\\${$#}"; mkdir -p "$v/bin"; '
          "printf '#!/bin/sh\\necho \"venv-python $*\" >> \"$STUB_LOG\"\\n' > \"$v/bin/python\"; chmod +x \"$v/bin/python\"; fi",
    "curl": 'echo "curl $*" >> "$STUB_LOG"; while [ $# -gt 0 ]; do if [ "$1" = -o ]; then printf wheel > "$2"; exit 0; fi; '
            'shift; done; exit 7',  # the wheel download works; health checks fail (no server)
    "hf": 'echo "hf $*" >> "$STUB_LOG"; d=; sub=; while [ $# -gt 0 ]; do case "$1" in --local-dir) d="$2"; shift;; '
          '--include) sub="${2%/\\*}"; shift;; esac; shift; done; '
          'if [ -n "$sub" ]; then mkdir -p "$d/$sub"; echo {} > "$d/$sub/config.json"; echo x > "$d/$sub/chat_template.jinja"; '
          'else mkdir -p "$d"; echo {} > "$d/config.json"; echo x > "$d/chat_template.jinja"; fi',
    "sleep": "exit 0",
}


def run_serve(**extra):
    with tempfile.TemporaryDirectory() as tmp:
        t = Path(tmp)
        (t / "bin").mkdir()
        for name, body in STUBS.items():
            (t / "bin" / name).write_text("#!/bin/sh\n" + body + "\n")
            os.chmod(t / "bin" / name, 0o755)
        e = {"PATH": f"{t / 'bin'}:{os.environ['PATH']}", "HOME": tmp, "STUB_LOG": str(t / "log"), "HF_HUB_OFFLINE": "1",
             "EXL3_MODEL": "org/Some-EXL3", "MODEL_DIR": str(t / "models"), "TABBY_DIR": str(t / "tabby"),
             "TABBY_VENV": str(t / "venv"), **extra}
        r = subprocess.run(["bash", str(ROOT / "scripts/serve_tabby.sh")], env=e, capture_output=True, text=True, timeout=120)
        cfg = (t / "tabby" / "config.yml").read_text() if (t / "tabby" / "config.yml").exists() else ""
        log = (t / "log").read_text() if (t / "log").exists() else ""
        return r, cfg, log, t


class ServeTabbyTest(unittest.TestCase):
    def test_defaults_unchanged(self):
        r, cfg, log, t = run_serve()
        self.assertIn("TabbyAPI exited", r.stdout, r.stdout + r.stderr)
        self.assertIn("checkout -q 9c601088440e225979cc217473a767878beb024b", log)
        self.assertIn(DEFAULT_WHEEL, log)  # the release URL itself, no download or hash check
        self.assertNotIn("curl -fsSL", log)
        dl = [x for x in log.splitlines() if x.startswith("hf download")]
        self.assertEqual(len(dl), 1)
        self.assertIn("--exclude assets/*", dl[0])
        self.assertNotIn("--revision", dl[0])
        self.assertNotIn("--include", dl[0])
        self.assertIn("  model_name: Some-EXL3\n", cfg)
        self.assertIn(f"  model_dir: {t / 'models'}\n", cfg)
        for line in ("temperature: {override: 1.0,", "top_p: {override: 0.95,", "top_k: {override: 20,",
                     "min_p: {override: 0.0,", "repetition_penalty: {override: 1.0,"):
            self.assertIn(line, cfg)
        self.assertIn("max_seq_len: 262144", cfg)

    def test_row_options(self):
        sha = hashlib.sha256(b"wheel").hexdigest()
        wheel = "https://example.org/v1.7.6/exllamav3-1.7.6+cu128.torch2.9.0-cp312-cp312-linux_x86_64.whl"
        r, cfg, log, t = run_serve(EXL3_REVISION=REV, EXL3_SUBDIR="exllamav3/", EXL3_WHEEL=wheel, EXL3_WHEEL_SHA256=sha,
                                   TABBY_REF="263a74089a418e02405573278d215287511dbe5d",
                                   TABBY_SAMPLING="temperature=1.0 top_p=0.95 top_k=64 min_p=0.0")
        self.assertIn("TabbyAPI exited", r.stdout, r.stdout + r.stderr)
        self.assertIn("checkout -q 263a74089a418e02405573278d215287511dbe5d", log)
        self.assertIn(f"curl -fsSL --retry 3 -o /tmp/exllamav3-1.7.6+cu128.torch2.9.0-cp312-cp312-linux_x86_64.whl {wheel}", log)
        self.assertIn(" /tmp/exllamav3-1.7.6+cu128.torch2.9.0-cp312-cp312-linux_x86_64.whl triton", log)  # the checked file
        (dl,) = [x for x in log.splitlines() if x.startswith("hf download")]
        self.assertIn(f"--revision {REV}", dl)
        self.assertIn("--include exllamav3/*", dl)
        self.assertIn("  model_name: Some-EXL3/exllamav3\n", cfg)
        self.assertIn("top_k: {override: 64,", cfg)
        self.assertIn("min_p: {override: 0.0,", cfg)
        self.assertIn("Sampling: temperature=1.0 top_p=0.95 top_k=64 min_p=0.0 repetition_penalty=1.0", r.stdout)

    def test_bad_hash_and_sampling_stop(self):
        r, cfg, _, _ = run_serve(EXL3_WHEEL="https://example.org/x.whl", EXL3_WHEEL_SHA256="0" * 64)
        self.assertNotEqual(r.returncode, 0)
        self.assertIn("sha256 mismatch", r.stdout)
        self.assertEqual(cfg, "")
        r, cfg, _, _ = run_serve(TABBY_SAMPLING="top_k=64 typical=0.9")
        self.assertIn("TABBY_SAMPLING: bad entry typical=0.9", r.stdout)
        self.assertEqual(cfg, "")
        r, _, _, _ = run_serve(EXL3_SUBDIR="../x")
        self.assertIn("no '..'", r.stdout)

    def test_launch_passes_through(self):
        text = (ROOT / "scripts/launch_job.sh").read_text()
        for v in ("EXL3_WHEEL_SHA256", "EXL3_REVISION", "EXL3_SUBDIR", "TABBY_SAMPLING", "TABBY_PREBENCH_ARGS"):
            self.assertIn(f" {v} ", text, v)


class Ora19RowTest(unittest.TestCase):
    def test_row(self):
        e = models.load()[ROW]["env"]
        self.assertEqual(e["EXL3_MODEL"], "oracomputing/Muse-Glimmer-1.5-30B-Ora-1.9bpw-OR")
        self.assertEqual((e["EXL3_REVISION"], e["EXL3_SUBDIR"]), (REV, "exllamav3"))
        self.assertIn("/v1.7.6/exllamav3-1.7.6+cu128.torch2.9.0-cp312-cp312-linux_x86_64.whl", e["EXL3_WHEEL"])
        self.assertTrue(e["EXL3_WHEEL"].startswith("https://github.com/turboderp-org/exllamav3/releases/download/"))
        self.assertEqual(len(e["EXL3_WHEEL_SHA256"]), 64)
        self.assertEqual(e["TABBY_REF"], "263a74089a418e02405573278d215287511dbe5d")
        self.assertEqual((e["JOB_FLAVOR"], e["N_CONCURRENT"], e["REASONING_EFFORT"]), ("rtx-pro-6000", "4", "xhigh"))
        self.assertTrue(L.sampling_known(e, e, ROW))
        self.assertEqual(L.engine_findings(ROW, e, e), [])
        self.assertTrue(L.engine_findings(ROW, dict(e, EXL3_WHEEL=e["EXL3_WHEEL"].replace("1.7.6", "1.7.4")), e))
        r = bm.describe(ROW, labels=False)
        self.assertEqual(r["model"], "Muse-Glimmer-1.5-30B Ora 1.9bpw-OR (EXL3) (TabbyAPI, xhigh)")
        self.assertEqual((r["org"], r["base_model"], r["engine"], r["precision"]),
                         ("oracomputing", "Muse-Glimmer-1.5-30B", "TabbyAPI", "2-bit"))

    def test_suites(self):
        self.assertEqual(q.ORA19_ROWS, (ROW,))
        for s in ("ora19-probe", *q.ORA19_SUITES):
            (k, st, _), = q.SUITES[s]["rows"]
            self.assertEqual(k, ROW)
            self.assertEqual(env(st)["EXL3_REVISION"], REV, s)
            self.assertEqual(env(q.SUITES[s]["env"])["AGENT"], "pi", s)
            self.assertTrue(env(q.SUITES[s]["env"])["TRACES_REPO"].startswith("OpenEvals/"), s)
        p = q.SUITES["ora19-probe"]
        self.assertTrue(p["priority"] and p["diagnostic"])
        self.assertEqual(env(p["rows"][0][1])["TASKS"].split(","), list(q.SABI_PROBE_TASKS))
        self.assertIn("--concurrency 1,4", env(p["rows"][0][1])["TABBY_PREBENCH_ARGS"])
        self.assertIsNone(L.queue_category("ora19-probe"))
        self.assertEqual(q.SUITES["ora19-deepswe-pi"]["rows"][0][2], 4)
        self.assertTrue(q.SUITES["ora19-deepswe-pi"]["row_tasks"])
        self.assertNotIn("PREBENCH", q.SUITES["ora19-tb21-pi"]["rows"][0][1])
        for s in q.ORA19_SUITES:
            self.assertFalse(q.SUITES[s].get("priority"), s)
            self.assertEqual(L.queue_category(s), "ora2", s)
        self.assertTrue(L.top30_exception("ab-pi-ora19", ROW, []))
        # attempts 2-3 (cov3a) and TB 4.1 attempts 1-3 (cov3b), with attempt 1's settings
        for a in (2, 3):
            for s in (f"rep{a}cov3-deepswe-pi", f"rep{a}cov3-tb21-pi", f"ab-pi-rep{a}cov3", f"rep{a}cov3-tb41-pi"):
                self.assertIn(ROW, [k for k, _, _ in q.SUITES[s]["rows"]], s)
                self.assertTrue(L.top30_exception(s, ROW, []), s)
        self.assertIn(ROW, [k for k, _, _ in q.SUITES["cov3-tb41-pi"]["rows"]])
        self.assertIn(ROW, R.COV3_TB41_EARLY)
        self.assertIn(ROW, R.GPU_HOURS_APPROVED)

    def test_boards(self):
        self.assertIn("ora19-tb21-pi", runs.BOARDS["tb21"]["suites"])
        self.assertEqual(runs.SUITE_ROWS["ora19-tb21-pi"], {ROW})  # published at the 2026-12-31 18:38 check (attempt 1 complete)
        self.assertIn("ora19-deepswe-pi-{k}[n]", runs.DEEPSWE_ATTEMPT1)
        self.assertEqual(runs.first_attempt_runs("tb21", ROW, f"ora19-tb21-pi-{ROW}")[:2],
                         [f"ora19-tb21-pi-{ROW}", f"ora19-tb21-pi-{ROW}-fix"])


if __name__ == "__main__":
    unittest.main()
