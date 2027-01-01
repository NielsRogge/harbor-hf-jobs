"""TB 4.1 output cap 131072 per model call (user, 2027-01-01 ~15:50 UTC: "ok, raise the output cap to 128k")."""
import json
import os
import tempfile
import unittest
import unittest.mock
from pathlib import Path

from harbor_hf import benchmark, live, pi_config, run
from scripts import queue_suites as q
from scripts.queue_build import fit_pi_max_tokens, slot_context


class SuitesTest(unittest.TestCase):
    def test_every_tb41_suite_and_only_tb41_sets_the_cap(self):
        tb41 = {k for k, s in q.SUITES.items() if "TB_REVISION=v4.1.0" in s["env"]}
        capped = {k for k, s in q.SUITES.items() if "PI_MAX_TOKENS" in s["env"]}
        self.assertEqual(tb41, capped)
        for k in ("cov3-tb41-pi", "rep2cov3-tb41-pi", "rep3cov3-tb41-pi", "fill1230-tb41-pi"):
            self.assertEqual(q.parse_settings(q.SUITES[k]["env"])["PI_MAX_TOKENS"], "131072", k)

    def test_rows_do_not_override_it(self):
        for name, s in q.SUITES.items():
            for key, settings, _ in s.get("rows", q.ROWS):
                self.assertNotIn("PI_MAX_TOKENS", q.parse_settings(settings), (name, key))


class FitTest(unittest.TestCase):
    def test_default_contexts_keep_131072(self):
        for env in ({"GGUF_REPO": "r"}, {"EXL3_MODEL": "m"}, {"VLLM_MODEL": "m"}, {"MODEL_ID": "api"}):
            self.assertEqual(fit_pi_max_tokens(dict(env, PI_MAX_TOKENS="131072"))["PI_MAX_TOKENS"], "131072", env)

    def test_smaller_slot_or_window_caps_it(self):
        self.assertEqual(fit_pi_max_tokens({"GGUF_REPO": "r", "LLAMA_CTX": "65536", "PI_MAX_TOKENS": "131072"})["PI_MAX_TOKENS"],
                         "65536")
        self.assertEqual(fit_pi_max_tokens({"VLLM_MODEL": "m", "VLLM_MAX_LEN": "100000",
                                            "PI_MAX_TOKENS": "131072"})["PI_MAX_TOKENS"], "100000")
        self.assertEqual(fit_pi_max_tokens({"EXL3_MODEL": "m", "TABBY_CTX": "98304",
                                            "PI_MAX_TOKENS": "131072"})["PI_MAX_TOKENS"], "98304")
        self.assertEqual(fit_pi_max_tokens({"GGUF_REPO": "r", "PI_CONTEXT_WINDOW": "90000",
                                            "PI_MAX_TOKENS": "131072"})["PI_MAX_TOKENS"], "90000")
        self.assertEqual(fit_pi_max_tokens({"FERMION_MODEL": "m", "PI_MAX_TOKENS": "131072"})["PI_MAX_TOKENS"], "32768")

    def test_rows_without_the_cap_are_unchanged(self):
        env = {"GGUF_REPO": "r", "LLAMA_CTX": "65536"}
        self.assertEqual(fit_pi_max_tokens(env), env)

    def test_slot_context(self):
        self.assertEqual(slot_context({"GGUF_REPO": "r"}), 262144)
        self.assertEqual(slot_context({"FERMION_MODEL": "m", "FERMION_CTX": "128k"}), 131072)
        self.assertIsNone(slot_context({"MODEL_ID": "x"}))
        self.assertIsNone(slot_context({"GGUF_REPO": "r", "MODEL_BASE_URL": "http://x"}))

    def test_tb41_rows_never_above_their_slot(self):
        for name, s in q.SUITES.items():
            if "TB_REVISION=v4.1.0" not in s["env"]:
                continue
            for key, settings, _ in s.get("rows", q.ROWS):
                env = fit_pi_max_tokens(dict(q.parse_settings(s["env"]), **q.parse_settings(settings)))
                cap, ctx = int(env["PI_MAX_TOKENS"]), slot_context(env)
                self.assertLessEqual(cap, 131072, (name, key))
                if ctx is not None:
                    self.assertLessEqual(cap, ctx, (name, key))


class WrapperTest(unittest.TestCase):
    def _pi_kwargs(self, env):
        prof = benchmark.load("terminal-bench")
        a = run.parse_args(["--benchmark", "terminal-bench", "--agent", "pi", "--model-id", "m"])
        with unittest.mock.patch.dict(os.environ, dict(env, HF_TOKEN="x"), clear=False):
            return run.agent_config(prof, a, "m")["kwargs"]

    def test_pi_models_json_gets_the_cap(self):
        kw = self._pi_kwargs({"PI_MAX_TOKENS": "131072"})
        self.assertEqual(kw["max_tokens"], 131072)
        models, _, _ = pi_config.config("m", "http://relay/v1", max_tokens=kw["max_tokens"])
        self.assertEqual(models["providers"][pi_config.PROVIDER]["models"][0]["maxTokens"], 131072)

    def test_default_stays_32768(self):
        with unittest.mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("PI_MAX_TOKENS", None)
            self.assertEqual(self._pi_kwargs({})["max_tokens"], 32768)


class ResultsFieldTest(unittest.TestCase):
    def test_summary_records_the_cap_only_when_set(self):
        with tempfile.TemporaryDirectory() as tmp:
            with unittest.mock.patch.dict(os.environ, {"PI_MAX_TOKENS": "131072"}):
                self.assertEqual(live.summarize(Path(tmp))["pi_max_tokens"], 131072)
            with unittest.mock.patch.dict(os.environ, {}, clear=False):
                os.environ.pop("PI_MAX_TOKENS", None)
                self.assertNotIn("pi_max_tokens", live.summarize(Path(tmp)))

    def test_results_field_default(self):
        from scripts.build_leaderboard.io import Results
        with tempfile.TemporaryDirectory() as tmp:
            Path(tmp, "a.json").write_text(json.dumps({"tasks": {}, "pi_max_tokens": 131072}))
            Path(tmp, "b.json").write_text(json.dumps({"tasks": {}}))
            r = Results("x", local=Path(tmp))
            self.assertEqual(r.field("a", "pi_max_tokens", 32768), 131072)
            self.assertEqual(r.field("b", "pi_max_tokens", 32768), 32768)


if __name__ == "__main__":
    unittest.main()
