"""scripts/space_hidden_family.py: the patch applies once, and its rule (run in node) ticks and unticks a family's hidden runs."""
import json
import re
import shutil
import subprocess
import unittest

from scripts import space_hidden_family as p


class HiddenFamilyTest(unittest.TestCase):
    def setUp(self):
        self.page = "".join(old for old, _ in p.EDITS)
        self.out = p.patch(self.page)

    def test_patch(self):
        self.assertEqual(p.patch(self.out), self.out)
        self.assertIn("if (key === 'model') famHidden(n, st);", self.out)
        with self.assertRaises(SystemExit):
            p.patch("<html></html>")

    @unittest.skipUnless(shutil.which("node"), "needs node")
    def test_rule(self):
        fn = re.search(r"  const famHidden = .*?\n  \};\n", self.out, re.S).group(0)
        js = """const window = {dsShowHidden: false}, DS_SRC = {};
const row = (model, base_model, _hid) => ({model, base_model, _hid});
const dash = {data: () => ({status: 'ok', data: [row('a1', 'A', 'tied'), row('a2', 'A', 'tied'), row('a3', 'A'), row('b1', 'B', 'tied')]})};
""" + fn + """
const st = {off: new Set(['a1', 'a3', 'b1']), model: new Set(['A'])}, seen = [], go = () => { famHidden('x', st); seen.push([...st.off].sort().join()); };
go();                                          // toggle off: nothing
window.dsShowHidden = true; go();              // A's hidden runs on; its shown run a3 stays as it was
st.off.add('a2'); go();                        // unticked by hand: stays unticked
st.model.add('B'); go();                       // B too
st.model.delete('A'); go();                    // A dropped: a1 back to unticked
console.log(JSON.stringify(seen));"""
        got = json.loads(subprocess.run(["node", "-e", js], capture_output=True, text=True, check=True).stdout)
        self.assertEqual(got, ["a1,a3,b1", "a3,b1", "a2,a3,b1", "a2,a3", "a1,a2,a3"])


if __name__ == "__main__":
    unittest.main()
