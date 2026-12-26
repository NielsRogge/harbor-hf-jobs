"""AngelSlim Hy4.1-flash GGUF rows (llama.cpp PR #32517 build) and their probe suite."""

import re
import unittest
from pathlib import Path


class Hy41AngelSlimTest(unittest.TestCase):
    def test_probe_is_one_diagnostic_h200_job_on_the_sabi_probe_tasks(self):
        from scripts.queue_suites import SABI_PROBE_TASKS, SUITES, parse_settings
        cfg = SUITES["hy41ag-probe"]
        self.assertTrue(cfg["priority"] and cfg["diagnostic"])
        self.assertEqual([r[0] for r in cfg["rows"]], ["hy41ag-q4km"])
        env = parse_settings(cfg["rows"][0][1])
        self.assertEqual(env["TASKS"].split(","), list(SABI_PROBE_TASKS))
        self.assertEqual((env["JOB_FLAVOR"], env["N_CONCURRENT"], env["GGUF_QUANT"]), ("h200", "4", "Q4_K_M"))
        self.assertIn("--concurrency 1,4", env["LLAMA_PREBENCH_ARGS"])
        self.assertEqual(env["REASONING_HISTORY"], "keep")

    def test_rows_pin_the_repo_and_the_build_and_match_the_int4_settings(self):
        from harbor_hf import models
        from scripts.queue_suites import parse_settings
        for key, spec, _ in models.rows("hy41ag-q4km", "hy41ag-q3k", "hy41ag-iq2ah", "hy41ag-iq2ch", "hy41ag-spark4"):
            env = parse_settings(spec)
            self.assertRegex(env["GGUF_REVISION"], r"^[0-9a-f]{40}$")
            self.assertTrue(env["LLAMA_BUILD_REPO"].startswith("OpenEvals/"))
            self.assertIn("6234f7e", env["LLAMA_BUILD_FILE"])
            self.assertEqual(env["LLAMA_SAMPLING"], "--temp 0.9 --top-p 1.0 --top-k 0 --min-p 0.0")
            self.assertIn('"preserved_thinking":true', env["LLAMA_ARGS"])
            self.assertNotIn("REASONING_EFFORT", env)
            self.assertEqual(env["JOB_FLAVOR"], "h200", key)

    def test_launch_job_passes_the_gguf_revision(self):
        src = Path(__file__).resolve().parent.parent.joinpath("scripts/launch_job.sh").read_text()
        self.assertTrue(re.search(r"\bGGUF_REVISION\b", src.split("for v in ")[1].split("; do")[0]))


if __name__ == "__main__":
    unittest.main()
