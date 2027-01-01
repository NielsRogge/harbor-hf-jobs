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
        self.assertTrue(set(q.HLE_REP_HELD) <= set(first))
        for a in (2, 3):
            c = q.SUITES[f"hle-rep{a}"]
            self.assertEqual(c["env"], q.SUITES["hle-index"]["env"])
            self.assertTrue(c["diagnostic"] and not c["priority"] and not c.get("defer"))
            self.assertTrue(L.is_diagnostic(f"hle-rep{a}"))
            rows = {k: env(s) for k, s, _ in c["rows"]}
            self.assertEqual(set(rows), set(first) - set(q.HLE_REP_HELD))
            self.assertTrue(all(n == 1 for _, _, n in c["rows"]))
            for k, e in rows.items():
                self.assertEqual(e.pop("HLE_ATTEMPT"), str(a), k)
                self.assertEqual(e, first[k], k)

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

    def test_attempt_one_specs_unchanged(self):
        for suite in FIRST:
            self.assertFalse(any("HLE_ATTEMPT" in s for _, s, _ in q.SUITES[suite]["rows"]), suite)


if __name__ == "__main__":
    unittest.main()
