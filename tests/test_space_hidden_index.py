"""scripts/space_hidden_index.py on the hidden-row code that space_hidden_filter.py puts on the page."""
import unittest

from scripts import space_hidden_filter, space_hidden_index as p


class HiddenIndexPatchTest(unittest.TestCase):
    def test_patch(self):
        page = space_hidden_filter.JOIN_HIDDEN
        out = p.patch(page)
        self.assertNotIn("x.hidden_from !== 'unranked'", out)
        self.assertIn("keepH(ix).filter((x) => x.index != null)", out)
        self.assertIn("x.provisional ? 'provisional' : 'official'", out)
        self.assertEqual(p.patch(out), out)

    def test_missing_anchor(self):
        with self.assertRaises(SystemExit):
            p.patch("<html></html>")


if __name__ == "__main__":
    unittest.main()
