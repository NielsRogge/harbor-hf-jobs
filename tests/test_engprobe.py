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
            # the probes' specs as they ran: the full rows' later settings stay out of them
            self.assertNotIn("BASALT_ANSWER_ROOM", env)
            self.assertNotIn("BASALT_SAMPLING", env)
        self.assertEqual(SUITES["engprobe-tb21r2"], SUITES["engprobe-tb21"])  # the rerun after the relay-host fix
        # besides the probes, only the full rows' suites (2027-01-02) run these rows
        others = [s for s, c in SUITES.items() if s not in ("engprobe-tb21", "engprobe-tb21r2")
                  and any(r[0] in ("basalt-muse15-stq3p50", "strata-qwen4-balanced") for r in c.get("rows", []))]
        self.assertEqual(sorted(others), sorted(["bsl-deepswe-pi", "bsl-tb21-pi", "ab-pi-bsl", "bsl-tb41-pi",
                                                 "str-deepswe-pi", "str-tb21-pi", "ab-pi-str", "str-tb41-pi"]))

    def test_no_board_reads_the_probe(self):
        from scripts.build_leaderboard import runs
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


class FullRowTest(unittest.TestCase):
    """Basalt and Strata as full rows (2027-01-02): DeepSWE, TB 2.1, AutomationBench attempt 1, then TB 4.1 once TB 2.1
    is >= 20%; Basalt's thinking budget off."""
    ROWS = {"bsl": "basalt-muse15-stq3p50", "str": "strata-qwen4-balanced"}

    def test_suites(self):
        from scripts.queue_suites import SUITES, parse_settings
        for p, key in self.ROWS.items():
            ds, tb, ab, t41 = (SUITES[f"{p}-deepswe-pi"], SUITES[f"{p}-tb21-pi"], SUITES[f"ab-pi-{p}"], SUITES[f"{p}-tb41-pi"])
            self.assertEqual([r[0] for c in (ds, tb, ab, t41) for r in c["rows"]], [key] * 4)
            self.assertEqual(ds["rows"][0][2], 4)
            self.assertFalse(any(c.get("priority") or c.get("diagnostic") for c in (ds, tb, ab, t41)))
            self.assertIn("BENCHMARK=deep-swe AGENT=pi", ds["env"])
            self.assertIn("BENCHMARK=terminal-bench-2-1 AGENT=pi", tb["env"])
            self.assertIn("BENCHMARK=automationbench", ab["env"])
            self.assertIn("TB_REVISION=v4.1.0", t41["env"])
            self.assertIn("PI_MAX_TOKENS=131072", t41["env"])
            eng = "BASALT" if p == "bsl" else "STRATA"
            self.assertIn("--concurrency 1,4", parse_settings(tb["rows"][0][1])[f"{eng}_PREBENCH_ARGS"])
            for c in (ds, tb, ab, t41):
                env = parse_settings(c["rows"][0][1])
                self.assertEqual((env["JOB_FLAVOR"], env["N_CONCURRENT"], env["REASONING_EFFORT"]), ("rtx-pro-6000", "4", "xhigh"))
        b = parse_settings(SUITES["bsl-tb21-pi"]["rows"][0][1])
        self.assertEqual((b["BASALT_ANSWER_ROOM"], b["BASALT_SAMPLING"]), ("0", "--temperature 1.0 --top-p 0.95"))

    def test_tb41_gated_until_tb21(self):
        from scripts import queue_suites as q
        self.assertTrue(q.BSL_TB41_GATE and q.STR_TB41_GATE)
        self.assertIn("bsl-tb41-pi__basalt-muse15-stq3p50", q.OFF_KEYS)
        self.assertIn("str-tb41-pi__strata-qwen4-balanced", q.OFF_KEYS)

    def test_queue_tiers(self):
        from scripts.verify import logic, rules
        tier = logic.queue_category
        for s in ("bsl-deepswe-pi", "bsl-tb21-pi", "ab-pi-bsl"):
            self.assertEqual(tier(f"{s}__basalt-muse15-stq3p50"), "nfg")
        self.assertEqual(tier("bsl-tb41-pi__basalt-muse15-stq3p50"), "tb41")
        for s in ("str-deepswe-pi", "str-tb21-pi", "ab-pi-str", "str-tb41-pi"):
            self.assertEqual(tier(f"{s}__strata-qwen4-balanced"), "strata")
        self.assertEqual(rules.QUEUE_ORDER[-1][0], "strata")

    def test_boards_and_memory(self):
        from scripts.build_leaderboard import models as bm, runs
        for suite in ("bsl-tb21-pi", "str-tb21-pi", "bsl-tb41-pi", "str-tb41-pi"):
            self.assertEqual(runs.SUITE_ROWS[suite], set())   # each joins when a check publishes it
        for key, eng in (("basalt-muse15-stq3p50", "basalt"), ("strata-qwen4-balanced", "strata")):
            r = bm.describe(key, labels=False)
            self.assertEqual(r["engine"], eng)
            self.assertTrue(r["engine_mem"]["measured"] and r["engine_mem"]["load_gb"] > r["engine_mem"]["weights_gb"])
        self.assertTrue(bm.describe("basalt-muse15-stq3p50", labels=False)["model"].startswith("Muse-Glimmer-1.5-30B STQ 3.50bpw"))

    def test_memory_guard_holds_until_the_page_draws_them(self):
        from scripts import space_memory_check as smc
        from scripts.build_leaderboard import models as bm
        r = bm.describe("basalt-muse15-stq3p50", labels=False)
        res = {"rows": [r]}
        idx = {"rows": [{"deepswe_model": r["model"]}]}
        self.assertTrue(any("no engine_mem path" in p for p in smc.problems(res, idx, "<html></html>")))
        self.assertEqual(smc.problems(res, idx, "const x = r.engine_mem;"), [])

    def test_licences(self):
        from scripts.verify import rules
        import re
        notes = {k: v for pat, v in rules.LICENCE_NOTES.items() for k in self.ROWS.values() if re.search(pat, k)}
        self.assertIn("Usage Policy", notes["basalt-muse15-stq3p50"])
        self.assertIn("Apache 2.0", notes["strata-qwen4-balanced"])


class BasaltThinkingBudgetTest(unittest.TestCase):
    """v0.12.0's --answer-room defaults to auto, a server-side thinking cap; our rows run with none."""

    def test_answer_room_off_and_checked(self):
        src = (ROOT / "scripts/serve_basalt.sh").read_text()
        self.assertIn('--answer-room "${BASALT_ANSWER_ROOM:-0}"', src)
        self.assertIn('budget_check || {', src)
        self.assertIn('grep -c "thinking budget" "$LOG"', src)
        self.assertIn("BASALT_ANSWER_ROOM", (ROOT / "scripts/launch_job.sh").read_text())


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
