"""User 2027-01-01 ~14:05: "Just set a score of 0 for those small models, no point in running them on the entire DeepSWE if you
think they'll end up with 0": minicpm5-q4km, sparkx26-q4km, ling3t-q6k; ~16:40 "yes, set Dory 2's DeepSWE to 0 too":
dory2-4b-bf16-loop4. Their DeepSWE specs are off, their remaining DeepSWE
tasks count as failed, their DeepSWE run-to-run interval has zero width, and the DeepSWE board gets a row note."""
import json
import re
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
import space_ds_zero_note as note  # noqa: E402
from scripts import build_index_json as bi  # noqa: E402
from scripts import queue_suites as q  # noqa: E402
from scripts.build_leaderboard import runs  # noqa: E402
from scripts.verify import rules  # noqa: E402

ROWS = ("minicpm5-q4km", "sparkx26-q4km", "ling3t-q6k")
DORY = "dory2-4b-bf16-loop4"   # user 2027-01-01 ~16:40: "yes, set Dory 2's DeepSWE to 0 too"


class DeepSweZero0101(unittest.TestCase):
    def test_override_table(self):
        self.assertEqual(set(runs.DEEPSWE_ZERO_0101), set(ROWS) | {DORY})
        for k in (*ROWS, DORY):
            g, p = runs.DEEPSWE_ZERO_0101[k]
            self.assertLess(g, bi.MIN_DEEPSWE)
            self.assertIn(f"stopped at {g} of 113", runs.DEEPSWE_UNGRADED_AS_FAILED[k])
            self.assertIn("user (2027-01-01)", runs.DEEPSWE_UNGRADED_AS_FAILED[k])
        self.assertIn("neutrino2", runs.DEEPSWE_UNGRADED_AS_FAILED)
        self.assertLessEqual(set(ROWS), runs.SUITE_ROWS["spr-tb21-pi"])
        self.assertIn(DORY, runs.SUITE_ROWS["dory-tb21-pi"])
        # Bonsai 2.5 had passing tasks (26 of 112): not part of this decision
        self.assertNotIn("bonsai25-q20", runs.DEEPSWE_UNGRADED_AS_FAILED)

    def test_deepswe_specs_off_the_rest_on(self):
        off = set(q.OFF_KEYS)
        for k in ROWS:
            for s in ("spr", "rep2cov3", "rep3cov3"):
                for i in (1, 2, 3, 4):
                    key = f"{s}-deepswe-pi__{k}-{i}"
                    self.assertIn(key, off)
                    self.assertTrue(any(re.match(r, key) for r in rules.OFF_KEYS_EXTRA))
            for key in (f"spr-tb21-pi__{k}", f"ab-pi-spr__{k}", f"rep2cov3-tb21-pi__{k}", f"ab-pi-rep3cov3__{k}",
                        f"cov3-tb41-pi__{k}", f"rep3cov3-tb41-pi__{k}"):
                if key == "ab-pi-rep3cov3__ling3t-q6k":  # its AutomationBench set to 0 too (2027-01-02, test_ab_zero_0102)
                    continue
                self.assertNotIn(key, off)
        for s in ("dory", "rep2cov3", "rep3cov3"):
            for i in (1, 2, 3, 4):
                key = f"{s}-deepswe-pi__{DORY}-{i}"
                self.assertIn(key, off)
                self.assertTrue(any(re.match(r, key) for r in rules.OFF_KEYS_EXTRA))
        for key in (f"dory-tb21-pi__{DORY}", f"ab-pi-dory__{DORY}", f"rep2cov3-tb21-pi__{DORY}", f"ab-pi-rep3cov3__{DORY}",
                    f"cov3-tb41-pi__{DORY}", f"rep2cov3-tb41-pi__{DORY}", f"rep3cov3-tb41-pi__{DORY}"):
            self.assertNotIn(key, off)
            self.assertFalse(any(re.match(r, key) for r in rules.OFF_KEYS_EXTRA), key)
        self.assertFalse(any("bonsai25" in k for k in off))

    def test_zero_width_run_interval(self):
        def row(key, d):
            return {"key": key, "deepswe": d, "deepswe_ci_low": 0.0, "deepswe_ci_high": 3.3, "deepswe_attempts": 0,
                    "deepswe_attempt_scores": [None, None, None], "tb21": 20.0, "tb21_ci_low": 12.0, "tb21_ci_high": 28.0,
                    "tb21_attempts": 1, "tb21_attempt_scores": [20.0, None, None], "ab": 10.0, "ab_task_ci_low": 7.0,
                    "ab_task_ci_high": 14.0, "ab_attempts": 1, "ab_attempt_scores": [10.0, None, None], "index": 10.0}
        other = [{"key": f"x{i}", "deepswe": 50.0, "deepswe_ci_low": 40.0, "deepswe_ci_high": 60.0, "deepswe_attempts": 2,
                  "deepswe_attempt_scores": [48.0 + i, 52.0, None], "tb21": 50.0, "tb21_ci_low": 40.0, "tb21_ci_high": 60.0,
                  "tb21_attempts": 2, "tb21_attempt_scores": [49.0, 51.0 + i, None], "ab": 30.0, "ab_attempts": 2,
                  "ab_attempt_scores": [29.0, 31.0, None], "index": None} for i in range(3)]
        z, n = row("ling3t-q6k", 0.0), row("plain-row", 0.0)
        bi.run_intervals([z, n], other, {"x": [29.0, 31.0 + 1]})
        self.assertEqual((z["deepswe_ci_low"], z["deepswe_ci_high"]), (0.0, 0.0))
        self.assertEqual((z["deepswe_task_ci_low"], z["deepswe_task_ci_high"]), (0.0, 3.3))
        self.assertGreater(n["deepswe_ci_high"], 0.0)
        self.assertLess(z["index_ci_high"] - z["index_ci_low"], n["index_ci_high"] - n["index_ci_low"])

    def test_board_note(self):
        html = '<script>\n  const DS_ROW_NOTES = [[/^Neutrino-2 1\\.45 bpw \\(fermion\\b/, "n"]];\n</script>'
        out = note.patch(html)
        line = next(x for x in out.splitlines() if "DS_ROW_NOTES" in x)
        added = [(re.compile(r), json.loads(t)) for r, t in re.findall(r'\[/(\^.*?)/, ("(?:[^"\\]|\\.)*")\]', line)]

        def text(model):
            return next((t for r, t in added if r.search(model)), None)
        self.assertIn("1 of 71 graded", text("MiniCPM5-15B-A2.5B Q4_K_M (llama.cpp, Pi)"))
        self.assertIn("1 of 62 graded", text("Spark-X2.6-4B Q4_K_M (llama.cpp, high, Pi)"))
        self.assertIn("0 of 95 graded", text("Ling-3.0-tiny Q6_K (llama.cpp, Pi)"))
        self.assertIn("graded tasks passed", text("NVIDIA Nemotron Labs Dory2.0 4B BF16 (llama.cpp, 4 loops, Pi)"))
        self.assertEqual(text("Neutrino-2 1.45 bpw (fermion, high, Pi)"), "n")
        self.assertIsNone(text("Ternary Bonsai 2.5 27B Q2_0 (llama.cpp, Pi)"))
        with self.assertRaises(SystemExit):
            note.patch(out)

    def test_board_note_added_to_a_patched_page(self):
        """A page that has the first three rows' notes gets only Dory 2's."""
        html = '<script>\n  const DS_ROW_NOTES = [[/^Neutrino-2 1\\.45 bpw \\(fermion\\b/, "n"]];\n</script>'
        first = "".join(f"[{r}, {json.dumps(t)}], " for r, t in note.entries() if "Dory" not in r)
        page = html.replace(note.ANCHOR, note.ANCHOR + first)
        out = note.patch(page)
        self.assertEqual(out.count("Dory2"), 1)
        for r, _ in note.entries():
            self.assertEqual(out.count(f"[{r}, "), 1)


if __name__ == "__main__":
    unittest.main()
