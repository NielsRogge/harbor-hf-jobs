"""Two levels of hidden rows (user 2026-12-30 ~09:50): "removed" rows never show; "filter" rows show behind the page toggle."""
import copy
import unittest

from scripts.build_leaderboard import hidden


class HiddenLevelTest(unittest.TestCase):
    def test_removed_rows(self):
        for board in hidden.BOARDS:
            why = hidden.reasons(board)
            for k in ("dsfgsq-iq1s", "giga4-q8", "giga4-q4km"):
                self.assertEqual(hidden.level(k), "removed", k)
                self.assertTrue(why[k].startswith("removed"), (board, k))
            self.assertIn("noncommercial licence", why["giga4-q8"])
        # only the high-effort IQ1_S row: its max twin, and other effort twins, stay filterable
        self.assertEqual(hidden.level("dsfgsq-iq1s-max"), "filter")
        self.assertIn("dsfgsq-iq1s-max", hidden.reasons("tb41"))
        self.assertEqual(hidden.level("nemo-q8-gt"), "filter")

    def test_nemochonk_lossless(self):
        for board in hidden.BOARDS:
            why = hidden.reasons(board)
            self.assertTrue(why["nemo-q8"].startswith(hidden.LOSSLESS), board)
            self.assertEqual(hidden.label(why["nemo-q8"]), hidden.LOSSLESS)
            for k in ("nemo-q4", "nemo-q4-max", "nemo-q4-gt", "nemo-q4-gt-max"):   # UD-Q4_K_XL is not lossless
                self.assertFalse(why.get(k, "").startswith(hidden.LOSSLESS), (board, k))
            # user 2026-12-31 ~08:20 ("drop NemoChonk Q4"): nemo-q4-gt-max (and its high twin) hidden as tied instead
            self.assertEqual(hidden.label(why["nemo-q4-gt-max"]), "tied with a smaller quant")
            # user 2026-12-30 ~13:55 ("keep Q4_K_XL and drop MXFP4"): Mistral's MXFP4 max is the hidden one now
            self.assertEqual(hidden.label(why["nemo-mxfp4-max"]), "tied with a smaller quant")

    def test_labels(self):
        self.assertEqual(hidden.label("left out of index v0.3: tied (2026-12-28): no better than a smaller kept quant"),
                         "tied with a smaller quant")
        self.assertEqual(hidden.label("effort twin of qwen4-q8, left out of index v0.3: pruned (2026-12-28): x"),
                         "pruned (effort twin)")
        self.assertEqual(hidden.label("left out of index v0.3: dropped (2026-12-28): a fine-tune"), "dropped by us")
        self.assertEqual(hidden.label(hidden.reasons("tb41")["nemo-q8-max"]), "no better than a smaller quant")
        self.assertEqual(hidden.label(hidden.reasons("tb41")["tcap-fp8"]), "tied with a smaller quant")
        self.assertEqual(hidden.label(hidden.REMOVED["giga4-q8"]), "removed")
        for board in hidden.BOARDS:
            self.assertNotIn("hidden", {hidden.label(v) for v in hidden.reasons(board).values()}, board)

    def test_apply_sets_levels_and_unhide_drops_them(self):
        data = {"rows": [{"model": "a", "key": "giga4-q8"}, {"model": "b", "key": "nemo-q8"},
                         {"model": "c", "key": "nemogsq-iq2xxs-max", "rank": 1}], "meta": []}
        orig = copy.deepcopy(data)
        hidden.apply("tb41", data, lambda r: r["key"])
        lv = {r["model"]: (r["hidden_level"], r["hidden_label"]) for r in data["hidden_rows"]}
        self.assertEqual(lv, {"a": ("removed", "removed"), "b": ("filter", hidden.LOSSLESS)})
        self.assertEqual([r["model"] for r in data["rows"]], ["c"])
        note = data["meta"][-1]["value"]
        self.assertIn('1 have hidden_level "filter"', note)
        self.assertIn('1 have hidden_level "removed"', note)
        hidden.unhide(data)
        self.assertEqual(sorted(data["rows"], key=lambda r: r["model"]), orig["rows"])


if __name__ == "__main__":
    unittest.main()
