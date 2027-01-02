"""New rows of 2026-12-29 (user, ~18:15): ISTA-DASLab Hy4.1-flash GSQ-RCO and Unsloth Gemma 4 31B quants, tier "new1229"."""
import unittest

from harbor_hf import models
from harbor_hf import reasoning_history as rh
from scripts import queue_suites as q
from scripts.build_leaderboard import runs
from scripts.verify import logic as L
from scripts.verify import rules as R

HY = ("hy41gsq-iq2xxs", "hy41gsq-iq2s")
GEMMA = ("gemma4-q4kxl", "gemma4-iq3xxs")


def env(s):
    return dict(t.split("=", 1) for t in s.split())


class New1229Test(unittest.TestCase):
    def test_rows(self):
        m = models.load()
        self.assertEqual(q.NEW1229_ROWS, HY + GEMMA)
        for k, quant in zip(HY, ("GSQ-RCO-IQ2_XXS", "GSQ-RCO-IQ2_S")):
            e = m[k]["env"]
            self.assertEqual(e["GGUF_REPO"], "ISTA-DASLab/Hy4.1-flash-GSQ-RCO-GGUF")
            self.assertEqual(e["GGUF_QUANT"], quant)
            self.assertEqual(e["GGUF_REVISION"], "3391f58804da748d8eb037a9c9be68d99726088e")
            self.assertEqual(e["GGUF_PLE"], "Hy4.1-flash-Engram-BF16.gguf")
            self.assertIn("b13681-1d113fe", e["LLAMA_BUILD_FILE"])  # verify ENGINE_RULES
            self.assertEqual(e["REASONING_EFFORT"], R.TOP_EFFORT["Hy4.1-flash"])
            self.assertEqual(e["REASONING_HISTORY"], "keep")
            self.assertIn('"preserved_thinking":true', e["LLAMA_ARGS"])
            self.assertEqual(e["JOB_FLAVOR"], "rtx-pro-6000")
            self.assertEqual(e["N_CONCURRENT"], "4")
            self.assertEqual(m[k]["board"]["base_model"], "Hy4.1-flash")
            self.assertTrue(L.engine_findings(k, e, e) == [] or all(st != L.FAIL for st, _ in L.engine_findings(k, e, e)))
        for k, quant in zip(GEMMA, ("UD-Q4_K_XL", "UD-IQ3_XXS")):
            e = m[k]["env"]
            self.assertEqual(e["GGUF_REPO"], "unsloth/gemma-4-31B-it-GGUF")
            self.assertEqual(e["GGUF_QUANT"], quant)
            self.assertEqual(e["GGUF_REVISION"], "c1ac76e99d5513b141e8adde7288b85c3f9c32ec")
            self.assertEqual(e["REASONING_HISTORY"], "tool-turns")
            self.assertIn('"enable_thinking":true', e["LLAMA_ARGS"])
            self.assertNotIn("REASONING_EFFORT", e)  # no effort levels: thinking on is the top setting
            self.assertEqual(e["LLAMA_SAMPLING"], "--temp 1.0 --top-p 0.95 --top-k 64 --min-p 0.0")
            self.assertEqual(e["JOB_FLAVOR"], "h200")  # 4 x 262k of KV (~89 GB) does not fit an RTX PRO 6000
            self.assertEqual(e["N_CONCURRENT"], "4")
            self.assertNotIn("Gemma-4-31B", R.TOP_EFFORT)

    def test_suites(self):
        for s in ("new1229-deepswe-pi", "new1229-tb21-pi", "ab-pi-new1229", "n1229-probe"):
            self.assertEqual([k for k, _, _ in q.SUITES[s]["rows"]], list(q.NEW1229_ROWS), s)
        for s in q.NEW1229_SUITES:
            self.assertFalse(q.SUITES[s].get("priority"), s)
        self.assertTrue(q.SUITES["n1229-probe"]["priority"])
        self.assertTrue(q.SUITES["n1229-probe"]["diagnostic"])
        for k, s2, _ in q.SUITES["n1229-probe"]["rows"]:
            self.assertEqual(len(env(s2)["TASKS"].split(",")), 8)
            self.assertEqual(env(s2)["LLAMA_PREBENCH_ARGS"], "--concurrency|1,4|--contexts|16000,64000|--n-predict|256")
        parts = {k: p for k, _, p in q.SUITES["new1229-deepswe-pi"]["rows"]}
        self.assertEqual(parts, {"hy41gsq-iq2xxs": 8, "hy41gsq-iq2s": 8, "gemma4-q4kxl": 1, "gemma4-iq3xxs": 1})
        self.assertTrue(q.SUITES["new1229-deepswe-pi"]["row_tasks"])
        self.assertEqual(env(q.SUITES["ab-pi-new1229"]["env"])["AGENT"], "pi")
        for s in ("new1229-deepswe-pi", "new1229-tb21-pi", "ab-pi-new1229", "n1229-probe"):
            self.assertTrue(env(q.SUITES[s]["env"])["TRACES_REPO"].startswith("OpenEvals/"), s)
        self.assertFalse([s for s in q.SUITES if s.startswith("new1229") and "tb41" in s])  # TB 4.1 only by rule 2.3

    def test_kept_not_off(self):
        for k in q.NEW1229_ROWS:
            for lst in (q.PRUNED_1228_ROWS, q.TIED_1228_ROWS, q.SKIP_1228_ROWS, q.DROP_1228_ROWS):
                self.assertNotIn(k, lst)
            self.assertFalse([x for x in q.OFF_KEYS if x.partition("__")[2].startswith(k)], k)
            self.assertFalse(k.startswith(q.OFF_QUEUE), k)
            self.assertFalse(R.matches(R.OFF_ROWS, k), k)

    def test_order_and_exceptions(self):
        for s in q.NEW1229_SUITES:
            self.assertEqual(L.queue_category(s), "new1229")
        self.assertIsNone(L.queue_category("n1229-probe"))
        names = [n for n, _ in R.QUEUE_ORDER]
        self.assertEqual(names[-4:], ["new1229", "cov3gsq", "tb41-gsq", "strata"])  # Hy4.1 GSQ tier, then Strata last (2027-01-02)
        self.assertLess(names.index("tb41"), names.index("new1229"))
        self.assertLess(names.index("requests"), names.index("new1229"))

        def spec(key, **kw):
            return {"labels": {"queue": key}, "env": {}, **kw}
        good = [spec("n1229-probe__gemma4-q4kxl", priority=True), spec("rep2-tb21-pi-fix__a", priority=True),
                spec("ab-pi-rest__b"), spec("rep3-tb41-pi__c"), spec("rq-tb21-pi__d"),
                spec("new1229-deepswe-pi__hy41gsq-iq2s-1"), spec("new1229-tb21-pi__gemma4-iq3xxs"),
                spec("ab-pi-new1229__hy41gsq-iq2xxs")]
        self.assertEqual(L.order_violations(good), [])
        self.assertEqual(len(L.order_violations([spec("new1229-tb21-pi__gemma4-q4kxl"), spec("rep3-tb41-pi__c")])), 1)
        for k in q.NEW1229_ROWS:
            self.assertTrue(L.top30_exception("ab-pi-new1229", k, []))
        self.assertIsNone(L.top30_exception("ab-pi-new1229", "qwen4-q4", []))
        self.assertEqual(L.bench_of_name("ab-pi-new1229__gemma4-q4kxl"), "ab")
        self.assertEqual(L.attempt_of("ab-pi-new1229"), 1)

    def test_tool_turns_reasoning_history(self):
        prompt = f"{rh.MARK_EARLY} ... {rh.MARK_LOOP}"
        self.assertEqual(rh.classify(prompt)[0], "tool-turns")
        self.assertEqual(rh.classify(prompt + rh.MARK_EARLY_FINAL)[0], "keep")
        self.assertIn("tool-turns", rh.VALUES)
        info = L.LogInfo() if hasattr(L, "LogInfo") else None
        if info is not None:
            info.preflight = "tool-turns (expected tool-turns; earlier reasoning sent as reasoning_content; markers seen: early, loop)"
            self.assertEqual(L.preflight_verdict(info, {"REASONING_HISTORY": "tool-turns"}, 60)[0], L.PASS)
            self.assertEqual(L.preflight_verdict(info, {"REASONING_HISTORY": "keep"}, 60)[0], L.FAIL)

    def test_boards_gated(self):
        self.assertIn("new1229-tb21-pi", runs.BOARDS["tb21"]["suites"])
        # Gemma 4 joined at the 2026-12-30 12:38 check (user ~12:30); the Hy4.1-flash GSQ-RCO rows are still gated
        self.assertEqual(runs.SUITE_ROWS["new1229-tb21-pi"], {"gemma4-q4kxl", "gemma4-iq3xxs"})
        self.assertIn("new1229-deepswe-pi-{k}[n]", runs.DEEPSWE_ATTEMPT1)


if __name__ == "__main__":
    unittest.main()
