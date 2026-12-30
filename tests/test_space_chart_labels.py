"""Run names under the column charts never overlap (user 2026-12-30 ~15:05: "I see much overlapping text at the bottom of those
charts"): scripts/space_chart_labels.py puts each name on one line and fits the columns' pitch and angle to the names (dsColFit);
scripts/verify/label_overlap.js checks the drawn page."""
import unittest
from pathlib import Path

from scripts import space_chart_labels as page

ROOT = Path(__file__).resolve().parents[1]


def stand_in() -> str:
    return "<!doctype html>\n" + "".join(old + "\n" for old, _new in page.EDITS)


class ChartLabelsPatchTest(unittest.TestCase):
    def test_patch_and_idempotent(self):
        out = page.patch(stand_in())
        self.assertIn(page.MARK, out)
        self.assertEqual(page.patch(out), out)   # applied twice: unchanged

    def test_leaderboards_draw_one_line_names_with_a_fitted_pitch(self):
        out = page.patch(stand_in())
        self.assertIn("window.dsName1 = (text, model) =>", out)
        self.assertIn("window.dsColFit = (nws, Wbox, lineH, maxStep, minLeft = 12) =>", out)
        self.assertIn("minStep = Math.ceil((lineH + 3) / sin)", out)   # pitch from the measured name height
        self.assertIn("dsName1(d3.select(this), short(r.model))", out)
        self.assertNotIn("dsName2(d3.select(this), short(r.model))", out)
        self.assertNotIn("MIN_STEP = 26", out)
        self.assertNotIn("rotate(-40)", out)   # the token chart's fixed angle
        self.assertNotIn("const ang = W / rows.length < 30 ? 65 : 45;", out)

    def test_scroll_axis_and_export(self):
        out = page.patch(stand_in())
        self.assertIn(".ds-chart.ds-colscroll { overflow-x: auto;", out)
        self.assertIn("window.dsColScroll = (el, svg, W, Wbox, scaled) =>", out)
        self.assertIn("attr('class', 'ds-sticky-y')", out)
        self.assertIn("gyl.raise();", out)
        self.assertIn("clone.querySelectorAll('.ds-sticky-y').forEach((g) => g.removeAttribute('transform'));", out)

    def test_fonts_stay_readable(self):
        out = page.patch(stand_in())
        self.assertIn("bw >= 14 ? 11 : 0", out)
        for small in ("font-size', '9px'", "font-size', '10px'"):
            self.assertNotIn(small, out)

    def test_first_version_is_upgraded_to_the_70_degree_step(self):
        old = page.patch(stand_in()).replace(page.NEW_LOOP, page.UPGRADES[0][0])
        self.assertIn("return fit(65);", old)
        out = page.patch(old)
        self.assertIn("return fit(70);", out)
        self.assertNotIn("return fit(65);", out)
        self.assertEqual(page.patch(out), out)

    def test_missing_anchor_refuses(self):
        with self.assertRaises(SystemExit):
            page.patch(stand_in().replace("rotate(-40)", "rotate(-45)"))

    def test_overlap_check_covers_every_bar_chart(self):
        js = (ROOT / "scripts/verify/label_overlap.js").read_text()
        for n in ("scoreChart", "lbDeepswe", "lbTb21", "lbTb41", "lbAb", "timeChart", "costChart", "tokenChart"):
            self.assertIn(f"'{n}'", js)
        for cfg in ("desktop-light", "desktop-dark", "iphone13-light", "iphone13-dark"):
            self.assertIn(cfg, js)


if __name__ == "__main__":
    unittest.main()
