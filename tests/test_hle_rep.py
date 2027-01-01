"""2027-01-01 ~22:05 (user): "Ideally we have HLE Diamond + TB 4.1 for all ranked rows (3 attempts)": HLE-Diamond attempts 2
and 3 (hle-rep2 / hle-rep3) with each row's attempt-1 settings and their own results folders."""
import importlib.util
import subprocess
import unittest
from pathlib import Path

from scripts import queue_suites as q
from scripts.verify import logic as L

ROOT = Path(__file__).resolve().parents[1]
FIRST = ("hle-pilot", "hle-index", "hle-index2")
MUSE = ("muse15ora-2p5v2", "muse15gsq-iq3s", "muse15ac-gsqiq2xxss")
B13681 = {"LLAMA_BUILD_REPO": "OpenEvals/llama-cpp-b13681-build", "LLAMA_BUILD_FILE": "llama-server-b13681-1d113fe-sm80-90-120.tgz"}


def env(s):
    return dict(x.split("=", 1) for x in s.split())


def runner():
    spec = importlib.util.spec_from_file_location("hle_run", ROOT / "evals/hle/run.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class HleRepTest(unittest.TestCase):
    def test_rows_copy_attempt_one(self):
        first = {k: env(s) for suite in FIRST for k, s, _ in q.SUITES[suite]["rows"]}
        self.assertEqual(len(first), 26)
        first.update({k: env(s) for k, s, _ in q.SUITES["hle-index-fix"]["rows"]})
        self.assertEqual(q.HLE_REP_HELD, ("hy41acu-adq5q4",))
        for k in q.HLE_REP_HELD:  # held until hle-probe explains its attempt-1 failure
            first.pop(k)
        self.assertEqual(len(first), 25)
        for a in (2, 3):
            c = q.SUITES[f"hle-rep{a}"]
            self.assertEqual(c["env"], q.SUITES["hle-index"]["env"])
            self.assertTrue(c["diagnostic"] and not c["priority"] and c["defer"])  # filler: after all index work
            self.assertTrue(L.is_diagnostic(f"hle-rep{a}"))
            rows = {k: env(s) for k, s, _ in c["rows"]}
            self.assertEqual(set(rows), set(first))
            self.assertTrue(all(n == 1 for _, _, n in c["rows"]))
            for k, e in rows.items():
                self.assertEqual(e.pop("HLE_ATTEMPT"), str(a), k)
                self.assertEqual(e, first[k], k)

    def test_muse_rows_take_a_newer_build_for_hle_only(self):
        self.assertEqual(q.HLE_MUSE_ROWS, MUSE)
        fix = {k: env(s) for k, s, _ in q.SUITES["hle-index-fix"]["rows"]}
        idx = {k: env(s) for k, s, _ in q.SUITES["hle-index"]["rows"]}
        self.assertEqual(sorted(fix), sorted(MUSE))
        self.assertEqual(q.SUITES["hle-index-fix"]["env"], q.SUITES["hle-index"]["env"])
        self.assertTrue(q.SUITES["hle-index-fix"]["diagnostic"] and not q.SUITES["hle-index-fix"]["priority"])
        for k, e in fix.items():
            self.assertFalse(set(B13681) & set(idx[k]), k)  # attempt 1 ran the image's llama.cpp
            self.assertEqual(e, dict(idx[k], **B13681), k)
            self.assertNotIn("HLE_NO_IMAGES", e, k)  # images stay on
            self.assertIn("GGUF_MMPROJ", e, k)
        for k, s, _ in q.SUITES["hle-rep2"]["rows"]:
            self.assertEqual(k in MUSE, "LLAMA_BUILD_FILE=llama-server-b13681" in s and "hy41acu" not in k, k)
        # their other benchmarks keep the image
        for suite, c in q.SUITES.items():
            if suite.startswith("hle-"):
                continue
            for k, s, _ in c.get("rows", []):
                if k in MUSE:
                    self.assertNotIn("llama-cpp-b13681-build", s, (suite, k))

    def test_flavors(self):
        for k, s, _ in q.SUITES["hle-rep2"]["rows"]:
            self.assertEqual(env(s)["JOB_FLAVOR"], "rtx-pro-6000" if "nvfp4" in k else ("h200x2" if k.startswith(("dsf", "nemoflash")) else "h200"), k)

    def test_results_folder_per_attempt(self):
        run = runner()
        self.assertEqual(run.attempt_tag(1), "")
        self.assertEqual(run.attempt_tag(2), "__a2")
        self.assertEqual(run.attempt_tag(3), "__a3")

    def test_run_benchmark_passes_attempt(self):
        sh = (ROOT / "scripts/run_benchmark.sh").read_text()
        self.assertIn('${HLE_ATTEMPT:+--attempt "$HLE_ATTEMPT"}', sh)
        self.assertIn(" HLE_ATTEMPT ", (ROOT / "scripts/launch_job.sh").read_text())
        out = subprocess.run(["bash", "-n", str(ROOT / "scripts/run_benchmark.sh")], capture_output=True, text=True)
        self.assertEqual(out.returncode, 0, out.stderr)

    def test_run_tag(self):
        run = runner()
        self.assertEqual(run.run_tag(None), "")
        self.assertEqual(run.run_tag("probe-mm1"), "__probe-mm1")
        self.assertIn('${HLE_RUN_TAG:+--tag "$HLE_RUN_TAG"}', (ROOT / "scripts/run_benchmark.sh").read_text())
        self.assertIn(" HLE_RUN_TAG ", (ROOT / "scripts/launch_job.sh").read_text())

    def test_hy41acu_probe(self):
        c = q.SUITES["hle-probe"]
        self.assertTrue(c["diagnostic"] and c["priority"] and L.is_diagnostic("hle-probe"))
        self.assertEqual(env(c["env"]), {k: v for k, v in env(q.SUITES["hle-index"]["env"]).items() if k != "LIMIT"})
        for _, s, _ in c["rows"]:  # queue_build merges suite and row settings as keywords: no key in both
            self.assertFalse(set(env(c["env"])) & set(env(s)))
        base = {k: env(s) for k, s, _ in q.SUITES["hle-index"]["rows"]}["hy41acu-adq5q4"]
        rows = {k: env(s) for k, s, _ in c["rows"]}
        self.assertEqual(sorted(rows), ["hy41acu-adq5q4-mm1", "hy41acu-adq5q4-txt4"])
        mm1, txt4 = rows["hy41acu-adq5q4-mm1"], rows["hy41acu-adq5q4-txt4"]
        self.assertEqual(mm1, dict(base, N_CONCURRENT="1", LLAMA_PARALLEL="1", LIMIT="20", HLE_RUN_TAG="probe-mm1"))
        mm = ("GGUF_MMPROJ", "GGUF_MMPROJ_REPO", "GGUF_MMPROJ_REVISION")
        self.assertTrue(all(m in base for m in mm))
        self.assertEqual(txt4, dict({k: v for k, v in base.items() if k not in mm}, HLE_NO_IMAGES="1", LIMIT="10", HLE_RUN_TAG="probe-txt4"))
        self.assertEqual(base["N_CONCURRENT"], "4")  # production concurrency unchanged
        self.assertNotIn("HLE_MAX_TOKENS", mm1)

    def test_attempt_one_specs_unchanged(self):
        for suite in FIRST:
            self.assertFalse(any("HLE_ATTEMPT" in s for _, s, _ in q.SUITES[suite]["rows"]), suite)


if __name__ == "__main__":
    unittest.main()
