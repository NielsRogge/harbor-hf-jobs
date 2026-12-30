"""scripts/space_hidden_vs.py: the page renders hidden_vs with the same words as harbor_hf.keep_rule.sentence (2026-12-30)."""
import json
import shutil
import subprocess
import unittest

from harbor_hf import keep_rule as K
from scripts import space_hidden_vs as P

PAGE = ("<script>\n  const dsMuteHidden = (el) => {};\n  n.textContent = `Hidden by default (${d._hid})` + "
        "(d.hidden_reason ? `: ${d.hidden_reason}` : '');\n  hb.title = r.hidden_reason || '';\n</script>\n")
VS = [{"key": "s", "row": "M Q4 (llama.cpp, xhigh)", "gb": 13.44, "own_gb": 19.19, "diff": 0.9, "ci_low": -1.6, "ci_high": 3.4,
       "benchmarks": ["DeepSWE", "TB 2.1", "AutomationBench"], "worse_on": ["AutomationBench"], "finetune": False},
      {"key": "s", "row": "N", "gb": 8.88, "own_gb": 8.7, "diff": -9.1, "ci_low": -12.9, "ci_high": -5.2,
       "benchmarks": ["DeepSWE", "TB 2.1"], "worse_on": [], "finetune": True}]


class SpaceHiddenVsTest(unittest.TestCase):
    def test_patch_once(self):
        out = P.patch(PAGE)
        self.assertIn("const dsHidWhy", out)
        self.assertIn("hb.title = dsHidWhy(r);", out)
        self.assertIn("(dsHidWhy(d) ? `: ${dsHidWhy(d)}` : '')", out)
        self.assertEqual(P.patch(out), out)
        with self.assertRaises(SystemExit):
            P.patch(PAGE.replace("hb.title", "x.title"))

    @unittest.skipUnless(shutil.which("node"), "node not installed")
    def test_js_matches_python(self):
        js = P.HELPER + "".join(f"console.log(dsHidWhy({{hidden_vs: {json.dumps(v)}}}));\n" for v in VS)
        js += "console.log(dsHidWhy({hidden_reason: 'old text'}));\n"
        out = subprocess.run(["node", "-e", js], capture_output=True, text=True, check=True).stdout.splitlines()
        self.assertEqual(out, [K.sentence(v) for v in VS] + ["old text"])


if __name__ == "__main__":
    unittest.main()
