"""The KV presets of scripts/gguf_memory.py against llama.cpp's own planner (llama-fit-params b13638, -c 262144 -np 1)."""
import sys
import types
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
_hub = types.ModuleType("huggingface_hub")
_hub.HfApi = _hub.get_session = _hub.hf_hub_url = None
_utils = types.ModuleType("huggingface_hub.utils")
_utils.build_hf_headers = None
with mock.patch.dict(sys.modules, {"huggingface_hub": _hub, "huggingface_hub.utils": _utils}):
    import gguf_memory  # noqa: E402

# context MiB at 262,144 tokens
PLANNER = {"qwen4-35b-a3b": 6463, "inkling-2-mini": 8435, "qwen3.8-flash-next": 7792, "qwen3.8-27b": 16533}


class KVPresets(unittest.TestCase):
    def test_match_llama_cpp(self):
        for name, mib in PLANNER.items():
            per_token, fixed = gguf_memory.KV_PRESETS[name]
            self.assertAlmostEqual((per_token * 262144 + fixed) / 1e9, mib * 2**20 / 1e9, delta=0.02, msg=name)


if __name__ == "__main__":
    unittest.main()
