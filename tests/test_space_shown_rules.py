"""The "Which models are shown, and why" methodology section (scripts/space_shown_rules.py) and its v0.3 sentence."""
import unittest

from scripts import space_index_v03 as v03
from scripts import space_shown_rules as shown


def stand_in() -> str:
    return "<!doctype html>\n" + "".join(old for old, _ in shown.EDITS)


class SpaceShownRulesTest(unittest.TestCase):
    def test_patch(self):
        out = shown.patch(stand_in())
        for needle in ('<h2 id="shown">', 'href="#shown"', "Show hidden quants", "hidden_rows", "8-bit", "within 5%",
                       "paired bootstrap", "Removed runs", "Top reasoning effort", "up to three attempts"):
            self.assertIn(needle, out, needle)
        self.assertLess(out.index('href="#shown"'), out.index('href="#serving"'))
        self.assertLess(out.index('<h2 id="shown">'), out.index('<h2 id="serving">'))
        self.assertEqual(shown.patch(out), out)   # applied twice: unchanged

    def test_no_version_or_pass_rates(self):
        self.assertNotIn("v0.3", shown.SECTION + shown.TOC)
        self.assertNotIn("v0.2", shown.SECTION + shown.TOC)
        self.assertNotIn("%", shown.SECTION.replace("95%", "").replace("5%", "").replace("50%", ""))

    def test_missing_anchor_refuses(self):
        with self.assertRaises(SystemExit):
            shown.patch(stand_in().replace('<h2 id="serving">', '<h2 id="hardware">'))

    def test_v03_patch_adds_section_and_sentence(self):
        page = stand_in() + "".join(old + "\n" for old, _ in v03.METHODOLOGY_EDITS if old != v03.M_SHOWN_ANCHOR)
        out = v03.apply(shown.patch(page), v03.METHODOLOGY_EDITS, "methodology.html")
        self.assertIn(v03.M_SHOWN_V03, out)
        self.assertIn('href="#shown"', v03.M_V03)
        self.assertEqual(out.count('<h2 id="shown">'), 1)


if __name__ == "__main__":
    unittest.main()
