"""2026-12-29 ~20:40 (user: "go with your 8-bit suggestion"): no new 8-bit quants; ThinkingCap NVFP4 xhigh replaces ThinkingCap
FP8 xhigh in index v0.3 (its AutomationBench attempts 2-3 queued), LFM3 Q8_0 leaves v0.3; dsf-q2kxl-max's attempt-2 DeepSWE fix."""
import unittest

from harbor_hf import models
from scripts import queue_suites as q
from scripts.verify import logic as L


class EightBitPolicyTest(unittest.TestCase):
    def test_no_new_8bit_rows(self):
        m = models.load()
        self.assertTrue(q.NO_NEW_8BIT)
        self.assertEqual(q.new_8bit_rows(m), [])  # add no 8-bit local row to models.yaml (RULES.md 2, "No new 8-bit quants")
        self.assertLessEqual(q.EIGHTBIT_ROWS_1229, set(m))
        for k in q.EIGHTBIT_ROWS_1229:
            self.assertTrue(q.is_8bit(k, m[k]["env"]), k)

    def test_detector(self):
        for env in ({"GGUF_QUANT": "Q8_0"}, {"GGUF_QUANT": "UD-Q8_K_XL"}, {"GGUF_QUANT": "Uncensored-Q8_0"},
                    {"VLLM_MODEL": "org/Model-FP8"}, {"VLLM_MODEL": "org/Model-INT8-W8A8"}, {"EXL3_MODEL": "org/m-8.0bpw"}):
            self.assertTrue(q.is_8bit("x", env), env)
        for env in ({"GGUF_QUANT": "Q4_K_M"}, {"VLLM_MODEL": "org/Qwen4-35B-A3B-NVFP4"}, {"GGUF_QUANT": "UD-IQ2_XXS"},
                    {"VLLM_MODEL": "org/Qwen4-35B-A3B"}, {"GGUF_QUANT": "BF16"}):
            self.assertFalse(q.is_8bit("x", env), env)
        self.assertFalse(q.is_8bit("api-x", {"MODEL_ID": "org/Model-FP8"}))  # API rows are not quants

    def test_v03_swap(self):
        from scripts import build_index_json as bij
        off = bij.v03_off_rows()
        self.assertEqual(off["tcap-fp8-xhigh"], "user 2026-12-29 ~20:40: 8-bit not better than 4-bit; replaced by NVFP4 in v0.3")
        self.assertEqual(off["lfm3-q80"], "user 2026-12-29 ~20:40: 8-bit not better than 4-bit; QAD-Q4_0 kept")
        for kept in ("lfm3-qadq40", "sabi15-q8"):
            self.assertNotIn(kept, off)
        # keep rule 2026-12-30 ~14:52: the fine-tune rows left v0.3 (no better than their base model's quants)
        for k in ("tcap-nvfp4-xhigh", "swift-fp8-xhigh", "qwen4-piad-q8"):
            self.assertIn("a fine-tune no better than its base model", off[k])

    def test_nvfp4_ab_repeats_on(self):
        for s in ("ab-pi-rep2", "ab-pi-rep3"):
            rows = {k: st for k, st, _ in q.SUITES[s]["rows"]}
            self.assertIn("tcap-nvfp4-xhigh", rows)
            self.assertIn("JOB_FLAVOR=rtx-pro-6000", rows["tcap-nvfp4-xhigh"])
            self.assertIn("REASONING_EFFORT=xhigh", rows["tcap-nvfp4-xhigh"])
            self.assertNotIn(f"{s}__tcap-nvfp4-xhigh", q.OFF_KEYS)
            self.assertIn(f"{s}__tcap-fp8-xhigh", [f"{s}__{k}" for k in rows])  # done (3 x 300/300); verify 2.2 guards new work

    def test_dsf_q2kxl_rep2_deepswe_fix(self):
        s = q.SUITES["rep2top-deepswe-pi-fix2"]
        self.assertTrue(s["fix"] and s["priority"])
        self.assertEqual(s["fix_prefix"], "rep2-deepswe-pi")
        self.assertEqual([r[0] for r in s["rows"]], ["dsf-q2kxl-max"])
        self.assertIn("JOB_FLAVOR=h200x2", s["rows"][0][1])
        self.assertIn("pwntools-tube-multiplexing=cpu-xl", s["env"])
        self.assertEqual(L.queue_category("rep2top-deepswe-pi-fix2"), "fix")
        self.assertEqual(L.attempt_of("rep2top-deepswe-pi-fix2"), 2)


if __name__ == "__main__":
    unittest.main()
