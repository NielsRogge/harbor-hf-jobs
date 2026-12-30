"""The hidden-quants toggle / PLE-board removal patch (scripts/space_hidden_filter.py) on a stand-in page of its anchors."""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
import space_hidden_filter as shf  # noqa: E402


def stand_in() -> str:
    parts = []
    for old, _new, n in shf.EDITS:
        parts += [old + "\n"] * n
    return "<!doctype html>\n" + "".join(parts)


class SpaceHiddenFilterTest(unittest.TestCase):
    def test_patch(self):
        out = shf.patch(stand_in())
        self.assertNotIn("ple-leaderboard", out)
        self.assertNotIn("dsDraw('lbPle'", out)
        for needle in ("window.dsShowHidden = false", "data(name, base)", "setHidden(on)", "hidden_level !== 'removed'",
                       "rank: null", "Show hidden quants", 'data-draw="hidtoggles"', "dsMuteHidden(el);", "Hidden by default (",
                       "!r._hid && dsHardware(r.serving) !== 'API'", "idx.data.filter((x) => !x._hid)", "ds-hidbadge",
                       "dash.data('index', true)", "dash.data(b, true)", "dash.data('ab', true)"):
            self.assertIn(needle, out, needle)
        self.assertEqual(shf.patch(out), out)   # applied twice: unchanged

    def test_missing_anchor_refuses(self):
        page = stand_in().replace("d = dash.data('ab');", "d = dash.data('automationbench');")
        with self.assertRaises(SystemExit):
            shf.patch(page)


if __name__ == "__main__":
    unittest.main()
