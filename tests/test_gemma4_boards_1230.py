"""Gemma 4 31B on the boards (user 2026-12-30 ~12:30), Flint's maker colour, and speed.json from a hidden index."""
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from scripts import build_speed_json as bs
from scripts import space_gemma4_page as page
from scripts.build_leaderboard import hidden, runs


class GemmaHiddenTest(unittest.TestCase):
    def test_iq3xxs_filtered_q4kxl_shown(self):
        for board in hidden.BOARDS:
            why = hidden.reasons(board)
            self.assertIn("gemma4-iq3xxs", why, board)
            if board not in hidden.REMOVED_ON:
                self.assertNotIn("gemma4-q4kxl", why, board)
        self.assertEqual(hidden.level("gemma4-iq3xxs"), "filter")
        why = hidden.reasons("tb21")["gemma4-iq3xxs"]
        self.assertEqual(hidden.label(why), "far below the Q4_K_XL")
        self.assertIn("TB 2.1 28.7 vs 40.9", why)

    def test_apply_moves_the_row(self):
        data = {"rows": [{"model": "Gemma 4 31B UD-IQ3_XXS (llama.cpp)"}, {"model": "Gemma 4 31B UD-Q4_K_XL (llama.cpp)"}]}
        keys = {"Gemma 4 31B UD-IQ3_XXS (llama.cpp)": "gemma4-iq3xxs", "Gemma 4 31B UD-Q4_K_XL (llama.cpp)": "gemma4-q4kxl"}
        hidden.apply("tb21", data, lambda r: keys[r["model"]])
        self.assertEqual([r["model"] for r in data["rows"]], ["Gemma 4 31B UD-Q4_K_XL (llama.cpp)"])
        (h,) = data["hidden_rows"]
        self.assertEqual((h["hidden_level"], h["hidden_label"]), ("filter", "far below the Q4_K_XL"))

    def test_q4kxl_off_index_and_speed_only(self):
        for board in ("index", "speed"):
            self.assertIn("gemma4-q4kxl", hidden.reasons(board))
            self.assertEqual(hidden.level("gemma4-q4kxl", board), "removed")
        for board in ("deepswe", "tb21", "tb41", "ab"):
            self.assertNotIn("gemma4-q4kxl", hidden.reasons(board))
        self.assertEqual(hidden.level("gemma4-q4kxl"), "filter")
        data = {"rows": [], "unranked": [{"key": "gemma4-q4kxl", "model": "Gemma 4 31B UD-Q4_K_XL (llama.cpp)"}]}
        hidden.apply("index", data, lambda r: r["key"], lists=("rows", "unranked"))
        self.assertEqual(data["unranked"], [])
        self.assertEqual(data["hidden_rows"][0]["hidden_level"], "removed")

    def test_tb21_board_gate(self):
        self.assertEqual(runs.SUITE_ROWS["new1229-tb21-pi"], {"gemma4-q4kxl", "gemma4-iq3xxs"})


HTML = """    const ORG_COLORS = {
      unsloth: ['#10B981', '#10B981'],
      FermionResearch: ['#2A6478', '#8CC3D6'],  // steel teal
    };
      'Hy4.1-flash': {lin: 5.23, fix: 0.04, at: 262144},
    };
  const BASE_MAKER = {'Flint v1.1': 'RecursiveSI',
    'GLM-5.4': 'zai-org', 'Hy4.1-flash': 'tencent'};
  const MAKER_EXTRA = {RecursiveSI: ['#57534E', '#D6D3D1']};   // Recursive Superintelligence (Flint): a black-and-white logo
  const MAKER_NAME = {RecursiveSI: 'Recursive SI'};
  const DS_ROW_NOTES = [[/^Neutrino-2/, "n"]];
      <li>Cost leaves out the CPU sandboxes, x</li>
"""


class PagePatchTest(unittest.TestCase):
    def test_patch_and_idempotent(self):
        out = page.patch(HTML)
        self.assertIn("FermionResearch: ['#2A6478', '#8CC3D6'],  // steel teal\n      RecursiveSI: ['#DB2777'", out)
        self.assertIn("google: ['#15803D', '#4ADE80']", out)
        self.assertIn("'Hy4.1-flash': 'tencent', 'Gemma-4-31B': 'google'};", out)
        self.assertIn("const MAKER_EXTRA = {};", out)
        self.assertIn("google: 'Google'", out)
        self.assertIn("'Gemma-4-31B': {lin: 21.47, fix: 1.26, at: 262144}", out)
        self.assertIn("/^Gemma 4 31B UD-Q4_K_XL \\(llama\\.cpp\\b/, \"DeepSWE run stopped early", out)
        self.assertIn("(Apache 2.0)", out)
        self.assertEqual(page.patch(out), out)

    def test_kv_matches_gguf_memory(self):
        from scripts.gguf_memory import KV_PRESETS
        per_tok, fixed = KV_PRESETS["gemma-4-31b"]
        self.assertAlmostEqual(per_tok * 262144 / 1e9, 21.47, places=2)
        self.assertAlmostEqual(fixed / 1e9, 1.26, places=2)

    def test_moved_anchor_fails(self):
        with self.assertRaises(SystemExit):
            page.patch(HTML.replace("const MAKER_NAME", "const MAKER_NAMES"))


class SpeedFromHiddenIndexTest(unittest.TestCase):
    def test_hidden_rows_are_built(self):
        index = {"rows": [{"key": "a", "model": "A"}], "unranked": [],
                 "hidden_rows": [{"key": "b", "model": "B", "hidden_from": "unranked", "hidden_reason": "x",
                                  "hidden_label": "x", "hidden_level": "filter"}]}
        seen = {}

        def build(ix, *a):
            seen["models"] = sorted(r["model"] for r in ix.get("rows", []) + ix.get("unranked", []))
            return {"rows": [], "meta": []}
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "index.json"
            p.write_text(json.dumps(index))
            with mock.patch.object(bs, "build", build), mock.patch.object(bs, "Results"), mock.patch.object(bs, "Archives"):
                bs.main([str(Path(d) / "speed.json"), "--index", str(p)])
        self.assertEqual(seen["models"], ["A", "B"])


if __name__ == "__main__":
    unittest.main()
