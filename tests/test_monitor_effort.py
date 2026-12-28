import json
import os
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "scripts"))

import build_monitor_effort as B  # noqa: E402
from harbor_hf import models, monitor_effort as M, reasoning_effort as R  # noqa: E402


class Table(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.table = B.build(models.load())

    def test_every_models_yaml_repo_is_known(self):
        unk = {r: e for r, e in self.table["repos"].items() if M.UNKNOWN in (e["local"], e["api"])}
        self.assertEqual(unk, {})

    def test_labels_are_leaderboard_levels_or_none(self):
        for repo, e in self.table["repos"].items():
            self.assertIn(e["local"], (*M.LEVELS, M.NONE), repo)
            self.assertIn(e["api"], (*M.LEVELS, M.NONE, M.PROVIDER), repo)

    def test_defaults_follow_reasoning_effort_levels(self):
        r = self.table["repos"]
        self.assertEqual(r["unsloth/Qwen4-35B-A3B-GGUF"]["local"], R.LEVELS["Qwen4-35B-A3B"]["default"])
        self.assertEqual(r["unsloth/Qwen3.8-Flash-Next-GGUF"]["local"], "xhigh")
        self.assertEqual(r["unsloth/flint-v1.1-GGUF"]["local"], M.NONE)  # no effort setting
        self.assertEqual(r["LiquidAI/LFM3-1.7B-GGUF"]["local"], M.NONE)
        self.assertEqual(r["FermionResearch/Neutrino-2"]["local"], M.NONE)  # NO_EFFORT_ROWS
        self.assertEqual(r["Qwen/Qwen4-35B-A3B"]["api"], M.PROVIDER)
        self.assertEqual(r["zai-org/GLM-5.4"]["api"], "max")  # the router's default
        self.assertEqual(r["LoyalAI/Loyal-Puli-30B"]["local"], "xhigh")  # REPO_BASE: Muse Glimmer 1.5


class Label(unittest.TestCase):
    T = {"repos": {"unsloth/Qwen4-35B-A3B-GGUF": {"local": "high", "api": M.PROVIDER},
                   "Qwen/Qwen4-35B-A3B": {"local": "high", "api": M.PROVIDER},
                   "LiquidAI/LFM3-1.7B-GGUF": {"local": M.NONE, "api": M.PROVIDER}}}

    def test_explicit_effort_wins(self):
        self.assertEqual(M.effort_label({"GGUF_REPO": "unsloth/Qwen4-35B-A3B-GGUF", "REASONING_EFFORT": "XHigh"}, self.T), "xhigh")
        self.assertEqual(M.effort_label({"GGUF_REPO": "x/unknown", "REASONING_EFFORT": "max"}, self.T), "max")

    def test_default_falls_back_to_the_template(self):
        for eff in (None, "", "default"):
            env = {"GGUF_REPO": "unsloth/Qwen4-35B-A3B-GGUF", "REASONING_EFFORT": eff}
            self.assertEqual(M.effort_label(env, self.T), "high")
        self.assertEqual(M.effort_label({"GGUF_REPO": "LiquidAI/LFM3-1.7B-GGUF"}, self.T), M.NONE)

    def test_api_rows(self):
        self.assertEqual(M.effort_label({"MODEL_ID": "Qwen/Qwen4-35B-A3B", "PROVIDER": "x"}, self.T), M.PROVIDER)
        self.assertEqual(M.effort_label({"MODEL_ID": "some/new-api-model"}, self.T), M.PROVIDER)
        # MODEL_ID next to a local server is an alias, not an API row
        self.assertEqual(M.effort_label({"VLLM_MODEL": "Qwen/Qwen4-35B-A3B", "MODEL_ID": "alias"}, self.T), "high")

    def test_unknown_local_model_is_question_mark(self):
        self.assertEqual(M.effort_label({"GGUF_REPO": "x/new-model-GGUF"}, self.T), M.UNKNOWN)
        self.assertEqual(M.effort_label({"GGUF_REPO": "x/new-model-GGUF"}, {}), M.UNKNOWN)

    def test_mini_swe_agent_alias(self):
        env = {"AGENT": "mini-swe-agent", "GGUF_REPO": "unsloth/Qwen4-35B-A3B-GGUF", "MODEL_ID": "Qwen4-35B-A3B-q8-xhigh"}
        self.assertEqual(M.effort_label(env, self.T), "xhigh")

    def test_load_round_trip_and_missing_file(self):
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "effort_table.json")
            with open(p, "w") as f:
                json.dump(self.T, f)
            self.assertEqual(M.load(p), self.T)
            self.assertEqual(M.load(os.path.join(d, "missing.json")), {})


if __name__ == "__main__":
    unittest.main()
