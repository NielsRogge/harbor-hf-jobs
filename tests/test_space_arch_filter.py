"""scripts/space_arch_filter.py: the patch applies once; the page's rule (run in node) and the Python check agree."""
import json
import re
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

from scripts import space_arch_filter as p

CASES = {  # from the models' configs / GGUF headers, 2027-01-01
    "Dense": ["Gemma-4-31B", "LFM3-1.7B", "Muse Glimmer 1.5", "Muse-Glimmer-1.5-30B", "Nanbeige4.3-3B", "Qwen3.8-27B", "Spark-X2.6-4B",
              "Ternary-Bonsai-2.5-27B", "NVIDIA-Nemotron-Labs-Dory2.0-4B"],
    "MoE": ["DeepSeek-V4.1-Flash", "Flint v1.1", "GLM-5.3-Flash", "GLM-5.4", "Gemma-4-26B-A4B", "GigaChat4-37B-A4B", "Hy4.1-flash",
            "Inkling 2 Mini", "Mistral-5-Flash-Preview", "NemoChonk-Nano-95B-A7B", "Qwen3.6-35B-A3B", "Qwen3.8-Flash-Next",
            "Qwen4-35B-A3B", "Ornith-1.5-35B-A3B", "MiniCPM5-15B-A2.5B", "Ling-3.0-tiny", "Nemotron-Labs-Cascade-3-30B-A3B"],
}
ROWS = [({"base_model": m}, k) for k, ms in CASES.items() for m in ms] + [
    ({"base_model": "New-7B"}, None), ({"base_model": "New-7B", "experts_gb": 3.2}, "MoE"), ({"base_model": "New-7B", "experts_gb": 0}, "Dense")]


class ArchFilterTest(unittest.TestCase):
    def setUp(self):
        self.out = p.patch("".join(old for old, _ in p.EDITS))

    def test_patch(self):
        self.assertEqual(p.patch(self.out), self.out)
        self.assertIn("['arch', 'Type', ", self.out)
        with self.assertRaises(SystemExit):
            p.patch("<html></html>")

    def test_python_rule_and_check(self):
        self.assertEqual([p.arch(r) for r, _ in ROWS], [k for _, k in ROWS])
        with tempfile.TemporaryDirectory() as d:
            Path(d, "a.json").write_text(json.dumps({"rows": [r for r, _ in ROWS]}))
            Path(d, "b.json").write_text("[]")
            self.assertEqual(p.unknown(d), ["New-7B"])

    @unittest.skipUnless(shutil.which("node"), "needs node")
    def test_page_rule(self):
        js = re.search(r"  const ARCH_DENSE.*?\n  const dsArch.*?\};\n", self.out, re.S).group(0)
        js += f"console.log(JSON.stringify({json.dumps([r for r, _ in ROWS])}.map(dsArch)))"
        got = json.loads(subprocess.run(["node", "-e", js], capture_output=True, text=True, check=True).stdout)
        self.assertEqual(got, [k for _, k in ROWS])


if __name__ == "__main__":
    unittest.main()
