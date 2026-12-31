"""harbor_hf/models.yaml: python3 -m unittest tests.test_models"""
import re
import unittest
import unittest.mock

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
                if "MODEL_ID" not in r["env"] and r.get("engine") != "mlx":  # MLX rows run on a Mac (docs/MLX.md)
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

    def test_labels_with_their_own_serving_parenthetical_are_not_doubled(self):
        from scripts.build_leaderboard.models import describe
        for key, name in (("nemo-q8-gt", "NemoChonk-Nano-95B-A7B UD-Q8_K_XL (llama.cpp, GGUF template)"),
                          ("nemo-q4-gt", "NemoChonk-Nano-95B-A7B UD-Q4_K_XL (llama.cpp, GGUF template)"),
                          ("nemo-q8-tpl", "NemoChonk-Nano-95B-A7B UD-Q8_K_XL (llama.cpp, GGUF template, reasoning kept)")):
            with self.subTest(key):
                self.assertEqual(describe(key, {"env": models.load()[key]["env"]})["model"], name)
        # A non-default effort goes inside the label's own parenthetical.
        env = {**models.load()["nemo-q8-gt"]["env"], "REASONING_EFFORT": "high"}
        with unittest.mock.patch.object(models, "load", return_value={"nemo-q8-gt": {"env": env, "board": models.board("nemo-q8-gt")}}), \
                unittest.mock.patch.object(models, "board", return_value=models.board("nemo-q8-gt")):
            self.assertEqual(describe("nemo-q8-gt", {"env": env})["model"],
                             "NemoChonk-Nano-95B-A7B UD-Q8_K_XL (llama.cpp, GGUF template, high)")
        # Labels without one keep the "(engine, effort)" suffix.
        self.assertEqual(describe("tcap-fp8", {"env": models.load()["tcap-fp8"]["env"]})["model"],
                         "Qwen4 ThinkingCap FP8 (vLLM, high)")

    def test_vllm_bf16_row_names_its_quant(self):
        from scripts.build_leaderboard.models import describe
        r = describe("nanb43-bf16v", {"env": models.load()["nanb43-bf16v"]["env"]})
        self.assertEqual((r["model"], r["quant"], r["precision"]), ("Nanbeige4.3-3B BF16 (vLLM, default)", "BF16", "16-bit"))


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
