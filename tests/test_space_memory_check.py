import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
import space_memory_check as smc  # noqa: E402

HTML = """<script>
    const KV_SPLIT = {
      'Qwen4-35B-A3B': {lin: 5.6, fix: 0.1, at: 262144}, 'Muse Glimmer 30B': {lin: 1.8, fix: 0, at: 131072},
      // a comment: 'Not A Key': {lin: 1}
      'Nanbeige4.3-3B': {lin: 47.24, fix: 0, at: 262144},
    };
    const MEM_DRAFT = {'LFM3-1.7B': {kv: 5.9, dkv: 2.7, w: 0.36, name: 'DFlash2 drafter'}};
</script>"""
VM = {"kv": {"lin": 47.24, "fix": 0.0, "at": 262144}, "vram_gb": 57.0, "unified_gb": 57.0}


def gguf(name, base="Qwen4-35B-A3B", **kw):
    return {"model": name, "engine": "llama.cpp", "base_model": base, "min_vram_gb": 20.0, "min_unified_gb": 30.0,
            "experts_gb": 10.0} | kw


class MemoryCheck(unittest.TestCase):
    def run_check(self, rows, ranked=None):
        ranked = [r["model"] for r in rows] if ranked is None else ranked
        return smc.problems({"rows": rows}, {"rows": [{"deepswe_model": m} for m in ranked]}, HTML)

    def test_table_keys(self):
        self.assertEqual(smc.js_table_keys(HTML, "KV_SPLIT"), {"Qwen4-35B-A3B", "Muse Glimmer 30B", "Nanbeige4.3-3B"})
        self.assertEqual(smc.js_table_keys(HTML, "MEM_DRAFT"), {"LFM3-1.7B"})
        self.assertEqual(smc.js_table_keys(HTML, "NOPE"), set())

    def test_complete_rows_pass(self):
        rows = [gguf("a"), gguf("b", base="LFM3-1.7B", experts_gb=0.0),
                {"model": "c", "engine": "vLLM", "base_model": "Nanbeige4.3-3B", "vllm_mem": VM},
                {"model": "d", "engine": "API", "base_model": "GLM-5.4"},
                {"model": "e", "engine": "TabbyAPI", "base_model": "Qwen4-35B-A3B", "min_vram_gb": 19.5, "min_unified_gb": 31.1}]
        self.assertEqual(self.run_check(rows), [])

    def test_missing_gguf_figures_fail(self):
        p = self.run_check([gguf("q8", base="Nanbeige4.3-3B", min_vram_gb=None, min_unified_gb=None, experts_gb=None)])
        self.assertEqual(len(p), 2)
        self.assertIn("q8: no min_vram_gb / min_unified_gb", p[0])
        self.assertIn("no experts_gb", p[1])

    def test_new_base_model_without_kv_split_fails(self):
        p = self.run_check([gguf("x", base="Brand-New-7B")])
        self.assertEqual(len(p), 1)
        self.assertIn("'Brand-New-7B' has no KV_SPLIT entry", p[0])

    def test_vllm_without_vllm_mem_fails(self):
        p = self.run_check([{"model": "v", "engine": "vLLM", "base_model": "Nanbeige4.3-3B", "repo": "o/m", "vllm_mem": None}])
        self.assertEqual(len(p), 1)
        self.assertIn("vLLM row without vllm_mem", p[0])

    def test_fermion_rows_need_fermion_mem_and_the_page_path(self):
        sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
        from scripts import fermion_memory
        fm = fermion_memory.memory("FermionResearch/Neutrino-2")
        row = {"model": "n", "engine": "fermion", "base_model": "Inkling 2 Mini", "repo": "FermionResearch/Neutrino-2"}
        page = HTML + "<script>const own = (r) => r.fermion_mem;</script>"
        ranked = {"rows": [{"deepswe_model": "n"}]}
        self.assertEqual(smc.problems({"rows": [row | {"fermion_mem": fm}]}, ranked, page), [])
        self.assertIn("fermion row without fermion_mem", smc.problems({"rows": [row]}, ranked, page)[0])
        self.assertIn("no fermion_mem path", smc.problems({"rows": [row | {"fermion_mem": fm}]}, ranked, HTML)[0])

    def test_unknown_engine_fails(self):
        self.assertIn("engine 'oMLX'", self.run_check([{"model": "m", "engine": "oMLX", "base_model": "Qwen4-35B-A3B"}])[0])

    def test_only_ranked_rows_count(self):
        self.assertEqual(self.run_check([gguf("unranked", min_vram_gb=None)], ranked=[]), [])

    def test_missing_results_row_is_a_warning(self):
        self.assertEqual(self.run_check([], ranked=["ghost"]), [])
        self.assertEqual(len(smc.warnings({"rows": []}, {"rows": [{"deepswe_model": "ghost"}]})), 1)

    def test_main_exit_codes(self):
        import json
        import tempfile
        with tempfile.TemporaryDirectory() as d:
            for rows, code in (([gguf("ok")], 0), ([gguf("bad", min_vram_gb=None)], 1)):
                Path(d, "results.json").write_text(json.dumps({"rows": rows}))
                Path(d, "index.json").write_text(json.dumps({"rows": [{"deepswe_model": rows[0]["model"]}]}))
                Path(d, "index.html").write_text(HTML)
                with self.subTest(code=code):
                    self.assertEqual(smc.main([d]), code)


if __name__ == "__main__":
    unittest.main()
