"""scripts/space_menu_rows.py: the patch applies once, and the Harness row (run in node) needs two harnesses."""
import json
import shutil
import subprocess
import unittest

from scripts import space_menu_rows as p


class MenuRowsTest(unittest.TestCase):
    def setUp(self):
        self.out = p.patch("".join(old for old, _ in p.EDITS))

    def test_patch(self):
        self.assertEqual(p.patch(self.out), self.out)
        self.assertIn("['arch', 'Dense/MoE', ", self.out)
        with self.assertRaises(SystemExit):
            p.patch("<html></html>")

    @unittest.skipUnless(shutil.which("node"), "needs node")
    def test_harness_row(self):
        js = ("const rows = (...hs) => { const all = hs.map((harness) => ({harness})); return [\n" + p.EDITS[1][1] + "]; };\n"
              "console.log(JSON.stringify([rows('Pi', 'Pi'), rows('Pi', 'terminus-2'), rows()]))")
        got = json.loads(subprocess.run(["node", "-e", js], capture_output=True, text=True, check=True).stdout)
        self.assertEqual(got, [[], [["harness", "Harness", ["terminus-2", "Pi"]]], []])


if __name__ == "__main__":
    unittest.main()
