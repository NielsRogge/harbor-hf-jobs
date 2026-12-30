"""The hidden-quants switch at the bottom of the run menu (scripts/space_hidden_in_menu.py), on a stand-in page.

The stand-in is space_hidden_filter's stand-in page, patched by it, plus the run-menu anchors this patch edits.
"""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
import space_hidden_filter as shf  # noqa: E402
import space_hidden_in_menu as shm  # noqa: E402
from test_space_hidden_filter import stand_in as filter_stand_in  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))

MENU_ANCHORS = [old for old, _new, _n in shm.EDITS
                if old not in (shm.OLD_CSS, shm.TOGGLE_SPAN, shm.HID_TOGGLES)
                and not old.startswith("      hiddenCount(name)")]


def stand_in() -> str:
    return shf.patch(filter_stand_in()) + "".join(a + "\n" for a in MENU_ANCHORS)


class SpaceHiddenInMenuTest(unittest.TestCase):
    def test_patch(self):
        page = stand_in()
        self.assertIn("ds-hidtoggle", page)          # the header checkbox of space_hidden_filter.py
        out = shm.patch(page)
        self.assertNotIn("ds-hidtoggle", out)
        self.assertNotIn('data-draw="hidtoggles"', out)
        self.assertNotIn("dash.draw('hidtoggles'", out)
        for needle in ("hiddenRows(name) { return hid[name] || []; }", "const dsHidRow = (n) =>", "Show hidden quants (${k})",
                       "panel.append(search, chips, list, ...(hrow ? [hrow] : []), foot);", "all = dsMemKeep(n, all);",
                       "+ ${shownH} of ${allH.length} hidden", "if (!dsPickQuiet) search.focus", ".ds-phid {",
                       "mk('span', 'ds-hidbadge', 'hidden')", "dash.setHidden(!on)", "row.setAttribute('role', 'switch')",
                       "row.setAttribute('aria-checked', String(on))", "aria-labelledby", ".ds-phid:focus-visible",
                       '.ds-phid[aria-checked="true"] .ds-switch', "prefers-color-scheme: dark", shm.MARK2):
            self.assertIn(needle, out, needle)
        # the first version (checkbox at the top of the menu) is gone
        for gone in ("panel.append(...(hrow ? [hrow] : []), search", "dash.setHidden(cb.checked)", "accent-color: var(--color-fg); cursor: pointer; }"):
            self.assertNotIn(gone, out, gone)
        # what the toggle reveals is space_hidden_filter's, untouched
        for needle in ("setHidden(on)", "document.addEventListener('ds-hidden'", "const hidOff = ", "dsMuteHidden(el);",
                       "Hidden by default ("):
            self.assertIn(needle, out, needle)
        self.assertEqual(shm.patch(out), out)   # applied twice: unchanged

    def test_upgrades_first_version(self):
        # a page with the first version (Space 66fe4187: checkbox at the top of the menu) ends like a fresh build
        v1 = shm._apply(stand_in(), shm.EDITS)
        self.assertIn(shm.MARK, v1)
        self.assertNotIn(shm.MARK2, v1)
        self.assertEqual(shm.patch(v1), shm.patch(stand_in()))

    def test_needs_hidden_filter_first(self):
        with self.assertRaises(SystemExit):
            shm.patch("<!doctype html>\n" + "".join(a + "\n" for a in MENU_ANCHORS))

    def test_missing_anchor_refuses(self):
        page = stand_in().replace("    panel.append(search, chips, list, foot);\n", "    panel.append(search, list);\n")
        with self.assertRaises(SystemExit):
            shm.patch(page)
        v1 = shm._apply(stand_in(), shm.EDITS).replace("search, chips, list, foot);", "search, chips, list);")
        with self.assertRaises(SystemExit):   # upgrade anchor missing
            shm.patch(v1)


if __name__ == "__main__":
    unittest.main()
