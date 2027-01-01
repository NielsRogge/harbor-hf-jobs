"""scripts/space_api_off.py: the patch applies once; the API ticking rule, run in node."""
import json
import shutil
import subprocess
import unittest

from scripts import space_api_off as p

STUB = """
const rows = [{model: 'L', base_model: 'A', pass_rate: 1}, {model: 'A-api', base_model: 'A', pass_rate: 2, api: 1},
  {model: 'G-new', base_model: 'G', pass_rate: null}, {model: 'G-api', base_model: 'G', pass_rate: 3, api: 1}, {model: 'N-api', base_model: 'N', pass_rate: null, api: 1}];
const dash = {data: () => ({status: 'ok', data: rows})}, DS_SRC = {}, RANK_FIELD = {}, BYBASE = new Set(), ALL_BY_DEFAULT = new Set();
const dsIsRef = (r) => !!r.api;
const st = {off: new Set(['A-api', 'G-api', 'N-api']), model: new Set(), engine: new Set(), hardware: new Set()}, out = [];
const step = (f) => { f(); apiTick('x', st); out.push([...st.off].sort()); };
"""
STEPS = """
step(() => {}); step(() => st.engine.add('API')); step(() => st.hardware.add('API')); step(() => st.engine.clear()); step(() => st.hardware.clear());
step(() => st.model.add('A')); step(() => st.model.add('G')); step(() => st.model.clear());
step(() => { st.off.delete('A-api'); st.engine.add('API'); }); step(() => st.engine.clear());
st.engine.add('API'); apiTick('x', st); apiUntick(st); out.push([...st.off].sort()); console.log(JSON.stringify(out));
"""


class ApiOffTest(unittest.TestCase):
    def test_patch(self):
        out = p.patch("\n".join(old for old, _ in p.EDITS))
        self.assertEqual(p.patch(out), out)
        self.assertNotIn("API_MAX", out)
        with self.assertRaises(SystemExit):
            p.patch("<html></html>")

    @unittest.skipUnless(shutil.which("node"), "needs node")
    def test_ticks(self):
        r = subprocess.run(["node", "-e", STUB + p.TICK + STEPS], capture_output=True, text=True, check=True)
        none, unscored = ["A-api", "G-api", "N-api"], ["N-api"]
        self.assertEqual(json.loads(r.stdout), [
            none, unscored, unscored, unscored, none,   # either API chip ticks the scored API runs; dropping the last unticks them
            none, ["A-api", "N-api"], none,             # a model with local runs keeps its API run off; one whose local run has no score yet doesn't
            unscored, ["G-api", "N-api"],               # a run ticked by hand stays ticked
            ["G-api", "N-api"]])


if __name__ == "__main__":
    unittest.main()
