"""scripts/space_ram_filter.py: the patch applies once, and its matching rule (run in node) keeps what fits both sizes."""
import json
import re
import shutil
import subprocess
import unittest

from scripts import space_ram_filter as p


class RamFilterTest(unittest.TestCase):
    def setUp(self):
        self.page = "\n".join(old for old, _ in p.EDITS)
        self.out = p.patch(self.page)

    def test_patch(self):
        self.assertIn("System RAM (GB)", self.out)
        self.assertEqual(p.patch(self.out), self.out)
        with self.assertRaises(SystemExit):
            p.patch("<html></html>")

    @unittest.skipUnless(shutil.which("node"), "needs node")
    def test_match(self):
        fn = re.search(r"const ramMatch = .*?\n  \};|const ramMatch = .*?\)\); \};", self.out, re.S).group(0)
        moe = {"min_offload_vram_gb": 6.5, "offload_ram_gb": 24.2, "min_vram_gb": 30.7, "min_unified_gb": 30.7}
        dense = {"min_offload_vram_gb": 13.4, "offload_ram_gb": 0, "min_vram_gb": 13.4, "min_unified_gb": 13.4}
        cases = [(moe, [8], [32], True), (moe, [8], [16], False), (moe, [], [32], True), (moe, [32], [16], True),  # wholly on GPU
                 (dense, [16], [16], True), (dense, [8], [192], False), ({"min_vram_gb": 4}, [8], [32], False)]
        js = fn + f";console.log(JSON.stringify({json.dumps([c[:3] for c in cases])}.map(([r,f,m])=>ramMatch({{fits:new Set(f),ram:new Set(m)}},r))))"
        got = json.loads(subprocess.run(["node", "-e", js], capture_output=True, text=True, check=True).stdout)
        self.assertEqual(got, [c[3] for c in cases])


if __name__ == "__main__":
    unittest.main()
