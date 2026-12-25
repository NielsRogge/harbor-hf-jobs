"""harbor_hf/models.yaml: python3 -m unittest tests.test_models"""
import re
import unittest

from harbor_hf import models

GROUP = """
- env: {{GGUF_REPO: a/b, N_CONCURRENT: 4}}
  board: {{name: B}}
  rows:
    x: {{env: {{{x}}}}}
    y: {{env: {{GGUF_QUANT: Q8_0, N_CONCURRENT: 8}}, board: {{name: C}}, parts: 4}}
"""


class ModelsYaml(unittest.TestCase):
    def test_every_row(self):
        for key, r in models.load().items():
            with self.subTest(key):
                self.assertRegex(key, r"^[a-z0-9][a-z0-9-]*$")  # part of job names and labels
                self.assertTrue(models.repo(r["env"]), "no repo")
                if "MODEL_ID" not in r["env"]:
                    self.assertRegex(r["env"]["JOB_FLAVOR"], r"^(h200|rtx-pro-6000)(x\d)?$")

    def test_settings_survive_the_queue(self):
        from scripts import queue_suites
        for key, settings, parts in models.rows(*models.load()):
            self.assertEqual(queue_suites.parse_settings(settings), models.load()[key]["env"], key)

    def test_unpacked_models_are_pinned(self):
        for key, r in models.load().items():
            if r["env"].get("VLLM_UNPACK"):
                self.assertTrue(re.fullmatch(r"[0-9a-f]{40}", r["env"].get("VLLM_REVISION", "")), key)

    def test_rows_that_pi_ran_at_high(self):
        # Launched as xhigh, sent as high by Pi: labelled high even from a queue file that says xhigh.
        from scripts.build_leaderboard.models import describe
        for key, label in (("tcap-fp8", "vLLM, high"), ("swift-fp8", "vLLM, high"), ("tcap-nvfp4", "vLLM, high"),
                           ("api-qwen4-xhigh", "API, high"), ("tcap-fp8-xhigh", "vLLM, xhigh"), ("tcap-nvfp4-xhigh", "vLLM, xhigh")):
            env = {**models.load()[key]["env"], "REASONING_EFFORT": "xhigh"}
            r = describe(key, {"env": env})
            with self.subTest(key):
                self.assertTrue(r["model"].endswith(f"({label})"), r["model"])
                self.assertTrue(r["deepswe_model"].endswith(f"({label}, Pi)"), r["deepswe_model"])


class Parse(unittest.TestCase):
    def test_row_wins_over_group(self):
        m = models.parse(GROUP.format(x="GGUF_QUANT: Q4_K_M"))
        self.assertEqual(m["x"], {"env": {"GGUF_REPO": "a/b", "N_CONCURRENT": "4", "GGUF_QUANT": "Q4_K_M"},
                                  "board": {"name": "B"}, "parts": 1})
        self.assertEqual((m["y"]["env"]["N_CONCURRENT"], m["y"]["board"]["name"], m["y"]["parts"]), ("8", "C", 4))

    def test_refused(self):
        for bad in ("INTERLEAVED_THINKING: true", "TEMP: 0.10", "ARGS: a|b", "GGUF_QUANT: A, GGUF_QUANT: B"):
            with self.subTest(bad), self.assertRaises(ValueError):
                models.parse(GROUP.format(x=bad))
        with self.assertRaises(ValueError):
            models.parse(GROUP.format(x="") + GROUP.format(x=""))
        with self.assertRaises(ValueError):
            models.parse(GROUP.format(x="").replace("parts", "part"))


if __name__ == "__main__":
    unittest.main()
