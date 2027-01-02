"""Basalt and Strata engine probes (queue suite engprobe-tb21, scripts/serve_basalt.sh, scripts/serve_strata.sh)."""

import json
import os
import subprocess
import tempfile
import unittest
from pathlib import Path

from harbor_hf import reasoning_effort, reasoning_history

ROOT = Path(__file__).resolve().parents[1]


class EngineProbeSuiteTest(unittest.TestCase):
    def test_one_diagnostic_rtx_job_per_engine_on_the_sabi_probe_tasks(self):
        from scripts.queue_suites import SABI_PROBE_TASKS, SUITES, parse_settings
        cfg = SUITES["engprobe-tb21"]
        self.assertTrue(cfg["priority"] and cfg["diagnostic"])
        self.assertIn("BENCHMARK=terminal-bench-2-1 AGENT=pi", cfg["env"])
        self.assertIn("JOB_TIMEOUT=10h", cfg["env"])
        self.assertIn("TRACES_REPO=OpenEvals/terminal-bench-harbor-traces", cfg["env"])
        self.assertEqual([r[0] for r in cfg["rows"]], ["basalt-muse15-stq3p50", "strata-qwen4-balanced"])
        for key, settings, parts in cfg["rows"]:
            env = parse_settings(settings)
            self.assertEqual(parts, 1)
            self.assertEqual(env["TASKS"].split(","), list(SABI_PROBE_TASKS))
            self.assertEqual((env["JOB_FLAVOR"], env["N_CONCURRENT"], env["REASONING_EFFORT"], env["REASONING_HISTORY"]),
                             ("rtx-pro-6000", "4", "xhigh", "keep"))
            engine = "BASALT" if key.startswith("basalt") else "STRATA"
            self.assertIn("--concurrency 1,4", env[f"{engine}_PREBENCH_ARGS"])
        # a probe only: no other suite runs these rows
        self.assertEqual(SUITES["engprobe-tb21r2"], SUITES["engprobe-tb21"])  # the rerun after the relay-host fix
        others = [s for s, c in SUITES.items() if s not in ("engprobe-tb21", "engprobe-tb21r2")
                  and any(r[0] in ("basalt-muse15-stq3p50", "strata-qwen4-balanced") for r in c.get("rows", []))]
        self.assertEqual(others, [])

    def test_no_board_reads_the_probe(self):
        from harbor_hf import models
        from scripts.build_leaderboard import runs
        for key in ("basalt-muse15-stq3p50", "strata-qwen4-balanced"):
            self.assertEqual(models.board(key), {})
        self.assertNotIn("engprobe-tb21", runs.SUITE_ROWS)
        self.assertNotIn("engprobe-tb21r2", runs.SUITE_ROWS)
        self.assertFalse(any("engprobe" in s for b in runs.BOARDS.values() for s in b.get("suites", ())))

    def test_pinned_engines_and_files(self):
        from harbor_hf import models
        b, s = models.load()["basalt-muse15-stq3p50"]["env"], models.load()["strata-qwen4-balanced"]["env"]
        self.assertEqual((b["BASALT_FILE"], b["BASALT_VERSION"], len(b["BASALT_REVISION"])),
                         ("Muse-Glimmer-1.5-30B-STQ-3.50bpw-Attn4.00.basalt", "v0.12.0", 40))
        self.assertEqual((s["STRATA_FAMILY"], s["STRATA_PACK"], s["STRATA_VERSION"]), ("qwen4-35b-a3b", "Balanced", "v0.2.49"))
        self.assertEqual(models.repo(b), "florian862-art/Muse-Glimmer-1.5-30B-STQ-Basalt")
        self.assertEqual(models.repo(s), "strata-engine/Qwen4-35B-A3B-Strata")


class LaunchTest(unittest.TestCase):
    """launch_job.sh picks each engine's serve script, image and flavor and passes its variables."""

    def capture(self, env):
        from scripts.queue_build import FAKE_HF
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp) / "hf").write_text(FAKE_HF)
            os.chmod(Path(tmp) / "hf", 0o755)
            cap = Path(tmp) / "cap.jsonl"
            full = dict(os.environ, **env, HF_TOKEN="x", HF_BILL_TO="huggingface", GIT_REF="HEAD",
                        PATH=f"{tmp}:{os.environ['PATH']}", GPU_QUEUE_CAPTURE=str(cap), AGENT="pi",
                        BENCHMARK="terminal-bench-2-1", TRACES_REPO="OpenEvals/terminal-bench-harbor-traces")
            r = subprocess.run(["bash", "scripts/launch_job.sh"], cwd=ROOT, env=full, capture_output=True, text=True)
            self.assertEqual(r.returncode, 0, r.stderr[-2000:])
            return json.loads(cap.read_text().splitlines()[0])

    def test_basalt(self):
        spec = self.capture({"BASALT_MODEL": "o/m", "BASALT_FILE": "m.basalt", "BASALT_PREBENCH_ARGS": "--concurrency|1,4"})
        self.assertEqual((spec["env"]["ENTRY"], spec["flavor"]), ("scripts/serve_basalt.sh", "rtx-pro-6000"))
        self.assertTrue(spec["image"].startswith("ghcr.io/ggml-org/llama.cpp:full-cuda"))
        self.assertEqual(spec["env"]["BASALT_PREBENCH_ARGS"], "--concurrency|1,4")
        self.assertEqual(spec["expose"], [8080])

    def test_strata(self):
        spec = self.capture({"STRATA_MODEL": "o/m", "STRATA_FAMILY": "f", "STRATA_PACK": "Balanced"})
        self.assertEqual((spec["env"]["ENTRY"], spec["env"]["STRATA_PACK"]), ("scripts/serve_strata.sh", "Balanced"))

    def test_serve_scripts_ship_and_parse(self):
        archive = (ROOT / "scripts/job_archive.txt").read_text().split()
        for f in ("scripts/serve_basalt.sh", "scripts/serve_strata.sh", "scripts/tcp_forward.py"):
            self.assertIn(f, archive)
        for f in ("scripts/serve_basalt.sh", "scripts/serve_strata.sh"):
            subprocess.run(["bash", "-n", f], cwd=ROOT, check=True)
        src = (ROOT / "scripts/serve_strata.sh").read_text()
        self.assertIn("releases/download/$VERSION", src)   # pinned release folder, not "latest"
        self.assertIn("--no-api-key", src)


class RelayHostTest(unittest.TestCase):
    """Both servers refuse an unknown Host (DNS-rebinding check); the sandboxes come in through <job>--8080.hf.jobs."""

    def test_basalt_allows_the_relay_host(self):
        src = (ROOT / "scripts/serve_basalt.sh").read_text()
        self.assertIn('RELAY_HOST="${HF_JOB_ID:+$HF_JOB_ID--$PORT.hf.jobs}"', src)
        self.assertIn('${RELAY_HOST:+--allowed-host "$RELAY_HOST"}', src)

    def test_strata_allows_the_relay_host(self):
        src = (ROOT / "scripts/serve_strata.sh").read_text()
        self.assertIn('export STRATA_ALLOWED_HOSTS="$RELAY_HOST"', src)
        out = subprocess.run(["bash", "-c", 'PORT=8080; HF_JOB_ID=j1; RELAY_HOST="${HF_JOB_ID:+$HF_JOB_ID--$PORT.hf.jobs}"; '
                              + next(l for l in src.splitlines() if l.startswith("elif [[ -n \"$RELAY_HOST\" ]]")).replace("elif", "if")
                              + '; fi; echo "$RUNCFG"'], capture_output=True, text=True, check=True).stdout
        self.assertEqual(json.loads(out), {"answer_room": False, "allowed_hosts": ["j1--8080.hf.jobs"]})


class BasaltPreflightTest(unittest.TestCase):
    """Basalt renders through llama.cpp's /apply-template, so both preflights check it as llama.cpp."""

    def test_render_goes_to_apply_template(self):
        seen = []

        def fake_post(url, body, *a, **k):
            seen.append(url)
            return {"prompt": "p"}

        for mod in (reasoning_history, reasoning_effort):
            orig = mod._post
            mod._post = fake_post
            try:
                if mod is reasoning_history:
                    mod.render_server("basalt", "http://h:1/v1", "m")
                else:
                    mod.render("basalt", "http://h:1/v1", "m", "xhigh")
            finally:
                mod._post = orig
        self.assertEqual(seen, ["http://h:1/apply-template"] * 2)
        self.assertEqual(reasoning_history.FIELD["basalt"], "reasoning_content")


if __name__ == "__main__":
    unittest.main()
