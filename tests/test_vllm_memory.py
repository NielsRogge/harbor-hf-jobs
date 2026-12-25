import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import vllm_memory  # noqa: E402


class PackedMemoryTest(unittest.TestCase):
    def test_puli15_counts_the_packed_gguf(self):
        m = vllm_memory.memory("LoyalAI/Loyal-Puli-1.5-30B")
        # TQ1_G GGUF: 6.75 GB without token_embd, 0.84 GB token_embd in system RAM; KV at its 131k maximum; 1.5 GB buffers.
        self.assertEqual((m["weights_gb"], m["embed_gb"], m["embed_ram"]), (6.75, 0.84, True))
        self.assertEqual(m["kv"], {"lin": 1.75, "fix": 0.1, "at": 131072})
        self.assertEqual((m["vram_gb"], m["unified_gb"]), (10.2, 11.0))
        self.assertTrue(m["unpacked"])
        self.assertEqual(m["unpacked_gb"], 55.71)
        self.assertEqual(m["packed"]["file_gb"], 7.6)

    def test_other_rows_unchanged(self):
        m = vllm_memory.memory("meta-models/Muse-Glimmer-1.5-30B-NVFP4")
        self.assertEqual((m["vram_gb"], m["unified_gb"], m["kv"]["at"]), (22.5, 22.5, 262144))
        self.assertNotIn("packed", m)


if __name__ == "__main__":
    unittest.main()
