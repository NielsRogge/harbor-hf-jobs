"""The "Which models are shown, and why" methodology section (scripts/space_shown_rules.py) and its v0.3 sentence."""
import re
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

    def test_v03_methodology_keeps_the_section(self):
        """The v0.3 methodology (scripts/space_methodology_v03.py) has the section, so patch() leaves it alone, and the two
        list items check tools compare with SECTION are word for word the same."""
        out = v03.methodology.main_html()
        self.assertEqual(shown.patch(out), out)
        for start in ("<li><b>Always shown:</b>", "<li><b>Hidden runs</b>"):
            self.assertIn(re.search(re.escape(start) + r".*?</li>", shown.SECTION).group(0), out)


if __name__ == "__main__":
    unittest.main()
