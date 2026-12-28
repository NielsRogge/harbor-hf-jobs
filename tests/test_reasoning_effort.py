import os
import unittest
from unittest import mock

from harbor_hf import reasoning_effort as re_

# Effort lines as the served templates write them (offline renders of each row's template, 2026-12-27).
DSF = "...schemas to invoke tool calls.\nReasoning Effort: {}\n<｜User｜>TASK<｜Assistant｜><think>"
NEMO = '[SYSTEM_PROMPT]x[/SYSTEM_PROMPT][MODEL_SETTINGS]{{"reasoning_effort": "{}"}}[/MODEL_SETTINGS][INST]TASK[/INST]'
NEMO_DETOK = '<s>x{{"reasoning_effort": "{}"}}TASK'  # special tokens dropped by a detokenizer
QWEN = "<|im_start|>system\nReasoning effort is set to {}\n<|im_end|>"
INKLING = "<|message_system|>Thinking effort level: {}<|end_message|>"
MUSE = "<|start|>system<|message|>Reasoning strength: {}<|eot|>"
HY = "<｜hy_place▁holder▁no▁2｜>reasoning_effort:{}<｜hy_User｜>"


class Verdict(unittest.TestCase):
    def test_top_levels_match(self):
        for prompt, effort in ((DSF.format(100), "max"), (NEMO.format("max"), "max"), (NEMO_DETOK.format("max"), "max"),
                               (QWEN.format("xhigh"), "xhigh"), (INKLING.format("0.99"), "xhigh"),
                               (MUSE.format(512), "xhigh"), (HY.format("high"), "high")):
            ok, why = re_.verdict(prompt, effort)
            self.assertTrue(ok, (prompt, effort, why))

    def test_silent_fallbacks_fail(self):
        # DeepSeek maps xhigh to 75 (= high): a row asking for xhigh would not run at its top level.
        self.assertFalse(re_.verdict(DSF.format(75), "max")[0])
        self.assertTrue(re_.verdict(DSF.format(75), "xhigh")[0])  # what the template does with xhigh: 75
        self.assertFalse(re_.verdict(QWEN.format("high"), "xhigh")[0])  # server dropped the request's effort
        self.assertFalse(re_.verdict(INKLING.format("0.9"), "xhigh")[0])
        self.assertFalse(re_.verdict(MUSE.format(256), "xhigh")[0])
        self.assertFalse(re_.verdict(NEMO.format("high"), "max")[0])

    def test_no_marker_fails(self):
        ok, why = re_.verdict("<|im_start|>user\nTASK<|im_end|>", "xhigh")
        self.assertFalse(ok)
        self.assertIn("no effort line", why)

    def test_unknown_value_fails(self):
        ok, why = re_.verdict(MUSE.format(512), "max")
        self.assertFalse(ok)
        self.assertIn("no known value", why)

    def test_hy_does_not_match_nemochonk_json(self):
        self.assertEqual(re_.find(NEMO.format("max")), ("nemochonk", "max"))
        self.assertEqual(re_.find(HY.format("high")), ("hy", "high"))


class Levels(unittest.TestCase):
    def test_received_and_top(self):
        self.assertEqual(re_.received("Qwen4-35B-A3B", None), "high")
        self.assertEqual(re_.received("Muse-Glimmer-1.5-30B", ""), "xhigh")
        self.assertEqual(re_.received("NemoChonk-Nano-95B-A7B", "max"), "max")
        self.assertEqual(re_.received("Qwen4-35B-A3B", None, api=True), re_.API_DEFAULT)
        self.assertEqual(re_.received("GLM-5.4", None, api=True), "max")
        self.assertEqual(re_.received("LFM3-1.7B", None), "default")
        self.assertEqual(re_.top("DeepSeek-V4.1-Flash"), "max")
        self.assertEqual(re_.top("Inkling 2 Mini"), "xhigh")
        self.assertIsNone(re_.top("Flint v1.1"))

    def test_verify_table_agrees(self):
        from scripts.verify import rules
        self.assertEqual(rules.TOP_EFFORT, {b: v["top"] for b, v in re_.LEVELS.items()})


class Preflight(unittest.TestCase):
    def run_pf(self, env, prompt=None, render_exc=None, accept_exc=None, server="llama.cpp", base="http://x/v1"):
        calls = {}

        def render(s, b, m, e):
            calls["render"] = (s, e)
            if render_exc:
                raise render_exc
            return prompt

        def accept(url, model, effort, headers=None):
            calls["accept"] = (url, effort, headers)
            if accept_exc:
                raise accept_exc

        with mock.patch.dict(os.environ, env, clear=False), mock.patch.object(re_, "render", render), \
                mock.patch.object(re_, "accept", accept):
            for k in ("REASONING_EFFORT", "REASONING_EFFORT_MODE"):
                if k not in env:
                    os.environ.pop(k, None)
            out = re_.preflight(server, base, "m", router="https://router/v1")
        return out, calls

    def test_no_effort_skips(self):
        out, calls = self.run_pf({})
        self.assertIsNone(out)
        self.assertEqual(calls, {})
        out, calls = self.run_pf({"REASONING_EFFORT": "default"})
        self.assertEqual(calls, {})

    def test_match_passes(self):
        out, calls = self.run_pf({"REASONING_EFFORT": "max"}, DSF.format(100))
        self.assertIn("100", out)
        self.assertEqual(calls["render"], ("llama.cpp", "max"))
        self.assertEqual(calls["accept"][:2], ("http://x/v1", "max"))

    def test_mismatch_fails_fast(self):
        with self.assertRaises(SystemExit) as e:
            self.run_pf({"REASONING_EFFORT": "max"}, DSF.format(75))
        self.assertIn("REASONING EFFORT MISMATCH", str(e.exception))

    def test_warn_mode_only_logs(self):
        out, _ = self.run_pf({"REASONING_EFFORT": "max", "REASONING_EFFORT_MODE": "warn"}, DSF.format(75))
        self.assertIn("75", out)

    def test_render_error_fails(self):
        with self.assertRaises(SystemExit):
            self.run_pf({"REASONING_EFFORT": "xhigh"}, render_exc=ConnectionError("refused"), server="tabbyapi")

    def test_refused_value_fails(self):
        with self.assertRaises(SystemExit) as e:
            self.run_pf({"REASONING_EFFORT": "max"}, NEMO.format("max"), server="vllm", accept_exc=ValueError("400"))
        self.assertIn("chat request", str(e.exception))

    def test_server_without_render_endpoint_checks_acceptance(self):
        out, calls = self.run_pf({"REASONING_EFFORT": "high"}, server="fermion")
        self.assertIsNone(out)
        self.assertNotIn("render", calls)
        self.assertIn("accept", calls)

    def test_api_provider_goes_through_router(self):
        with mock.patch.dict(os.environ, {"HF_TOKEN": "t", "HF_BILL_TO": "huggingface"}):
            out, calls = self.run_pf({"REASONING_EFFORT": "max"}, server="inferact-vllm", base=None)
        url, effort, headers = calls["accept"]
        self.assertEqual((url, effort), ("https://router/v1", "max"))
        self.assertEqual(headers["X-HF-Bill-To"], "huggingface")
        self.assertNotIn("render", calls)


class Render(unittest.TestCase):
    def test_request_shapes(self):
        sent = []

        def post(url, body, headers=None, timeout=300):
            sent.append((url, body))
            if url.endswith("/apply-template"):
                return {"prompt": "p"}
            if url.endswith("/tokenize"):
                return {"tokens": [1]}
            if url.endswith("/detokenize"):
                return {"prompt": "q"}
            if url.endswith("/encode"):
                return {"tokens": [1]}
            return {"text": "r"}

        with mock.patch.object(re_, "_post", post):
            self.assertEqual(re_.render("llama.cpp", "http://h:8080/v1", "m", "max"), "p")
            self.assertEqual(re_.render("vllm", "http://h:8080/v1", "m", "max"), "q")
            self.assertEqual(re_.render("tabbyapi", "http://h:8080/v1", "m", "xhigh"), "r")
        self.assertEqual(sent[0][0], "http://h:8080/apply-template")
        self.assertEqual(sent[0][1]["reasoning_effort"], "max")
        self.assertEqual(sent[1][1]["reasoning_effort"], "max")  # vLLM: top level (mistral mode refuses template kwargs)
        self.assertNotIn("chat_template_kwargs", sent[1][1])
        self.assertEqual(sent[3][1]["template_vars"], {"reasoning_effort": "xhigh"})


class BoardLabels(unittest.TestCase):
    def test_relabel(self):
        from scripts.build_leaderboard.models import relabel
        self.assertEqual(relabel("Qwen4 Q8_0 (llama.cpp, default)", "high"), "Qwen4 Q8_0 (llama.cpp, high)")
        self.assertEqual(relabel("Qwen4 Q8_0 (llama.cpp, default, Pi)", "high"), "Qwen4 Q8_0 (llama.cpp, high, Pi)")
        self.assertEqual(relabel("N UD-Q8_K_XL (llama.cpp, GGUF template, Pi)", "high"), "N UD-Q8_K_XL (llama.cpp, high, Pi)")
        self.assertEqual(relabel("N (llama.cpp, max)", "max", ("tools template",)), "N (llama.cpp, max, tools template)")
        self.assertEqual(relabel("N (llama.cpp, max, Pi)", "max", ("tools template",)), "N (llama.cpp, max, tools template, Pi)")
        self.assertEqual(relabel("Flint v1.1 Q8_0 (llama.cpp, default)", "default"), "Flint v1.1 Q8_0 (llama.cpp)")
        self.assertEqual(relabel("Qwen4 X (vLLM, xhigh)", "xhigh"), "Qwen4 X (vLLM, xhigh)")

    def test_describe_with_labels(self):
        from scripts.build_leaderboard.models import describe
        self.assertEqual(describe("muse15-q8", labels=True)["model"].split(" (")[1], "llama.cpp, xhigh)")
        q = describe("qwen4-q8", labels=True)
        self.assertEqual((q["model"], q["reasoning_effort"], q["effort_top"]), ("Qwen4 Q8_0 (llama.cpp, high)", "high", "xhigh"))
        t = describe("qwen4-q8-xhigh", labels=True)
        self.assertEqual(t["model"], "Qwen4 Q8_0 (llama.cpp, xhigh)")
        self.assertNotIn("effort_top", t)
        self.assertEqual(describe("nemo-q8-gt", labels=True)["deepswe_model"],
                         "NemoChonk-Nano-95B-A7B UD-Q8_K_XL (llama.cpp, high, Pi)")
        self.assertEqual(describe("nemo-q8-gt-max", labels=True)["deepswe_model"],
                         "NemoChonk-Nano-95B-A7B UD-Q8_K_XL (llama.cpp, max, Pi)")
        # the old max rows (our tools template, TB 4.1 board) stay apart from the new max twins
        self.assertEqual(describe("nemo-q8-max", labels=True)["model"],
                         "NemoChonk-Nano-95B-A7B UD-Q8_K_XL (llama.cpp, max, tools template)")
        # without EFFORT_LABELS nothing changes
        with mock.patch.dict(os.environ, {"EFFORT_LABELS": ""}):
            self.assertEqual(describe("qwen4-q8")["model"], "Qwen4 Q8_0 (llama.cpp, default)")

    def test_rename_map(self):
        from scripts import effort_relabel as er
        mp = er.rename_map()
        self.assertEqual(mp["Qwen4 Q8_0 (llama.cpp, default)"], "Qwen4 Q8_0 (llama.cpp, high)")
        self.assertEqual(mp["Muse Glimmer 1.5 Q8_0 (llama.cpp, default, Pi)"], "Muse Glimmer 1.5 Q8_0 (llama.cpp, xhigh, Pi)")
        self.assertNotIn("Qwen4 Q8_0 (llama.cpp, xhigh)", mp)
        self.assertEqual(len(set(mp.values())), len(set(mp.values())))
        data, n = er.apply({"rows": [{"model": "Qwen4 Q8_0 (llama.cpp, default)", "reasoning_effort": "default"}],
                            "x": {"Qwen4 Q8_0 (llama.cpp, default)": 1}}, mp)
        self.assertEqual(data["rows"][0], {"model": "Qwen4 Q8_0 (llama.cpp, high)", "reasoning_effort": "high"})
        self.assertIn("Qwen4 Q8_0 (llama.cpp, high)", data["x"])
        self.assertEqual(n, 2)


class Supersede(unittest.TestCase):
    def row(self, key, index):
        return {"key": key, "index": index, "index_ci_low": index, "index_ci_high": index, "status": "official"}

    def test_twin_ranked_takes_over(self):
        from scripts.build_index_json import supersede
        rows = [self.row("quasar-q8", 60.0), self.row("quasar-q8-xhigh", 62.0), self.row("muse15-q8", 70.0),
                self.row("api-qwen4", 50.0), self.row("api-qwen4-xhigh", 51.0), self.row("api-qwen4-xhigh2", None),
                self.row("tcap-fp8", 55.0), self.row("tcap-fp8-xhigh", 56.0)]
        supersede(rows)
        by = {r["key"]: r for r in rows}
        self.assertEqual((by["quasar-q8"]["status"], by["quasar-q8"]["superseded_by"], by["quasar-q8"]["index"]),
                         ("extra", "quasar-q8-xhigh", None))
        self.assertEqual(by["quasar-q8-xhigh"]["index"], 62.0)
        self.assertNotIn("provisional", by["muse15-q8"])  # Muse's default is its top level
        self.assertTrue(by["api-qwen4"]["provisional"])  # its xhigh twin is not ranked yet
        self.assertTrue(by["api-qwen4-xhigh"]["provisional"])  # ran at high
        self.assertEqual(by["tcap-fp8"]["superseded_by"], "tcap-fp8-xhigh")

    def test_no_effort_row_not_provisional(self):
        # user 2026-12-28: Neutrino-2 has no effort setting; not provisional (its base model Inkling 2 Mini tops at xhigh)
        from scripts.build_index_json import supersede
        from scripts.build_leaderboard.models import describe
        from scripts.verify import logic as L
        from harbor_hf import models
        self.assertEqual(re_.top("Inkling 2 Mini"), "xhigh")  # the other Inkling rows keep their top level
        self.assertIsNone(re_.row_top("neutrino2", "Inkling 2 Mini"))
        rows = [self.row("neutrino2", 6.4)]
        supersede(rows)
        self.assertNotIn("provisional", rows[0])
        self.assertNotIn("effort_top", rows[0])
        self.assertNotIn("effort_top", describe("neutrino2", labels=True))
        m = models.load()
        self.assertEqual(L.effort_verdict("neutrino2", m["neutrino2"]["env"], m), (L.PASS, "no effort setting"))


if __name__ == "__main__":
    unittest.main()
