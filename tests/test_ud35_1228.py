"""Unsloth Dynamic v3.5 Qwen4 quants (user, 2026-12-28 ~17:40): rows qwen4ud35-*, tier "ud35", revision pins."""
import unittest

from harbor_hf import models
from scripts import queue_suites as q
from scripts.build_leaderboard import runs
from scripts.verify import logic as L
from scripts.verify import rules as R

NEW = "b068eeccbecff93347583944ec4d42bca763b8ce"
OLD = "3260a77d6f04ad2a5b227b1915b6a1d148140fad"


def env(s):
    return dict(t.split("=", 1) for t in s.split())


class Ud35Test(unittest.TestCase):
    def test_rows(self):
        m = models.load()
        self.assertEqual(q.UD35_ROWS, ("qwen4ud35-iq2xs", "qwen4ud35-iq3s", "qwen4ud35-q4kxl"))
        quants = {"qwen4ud35-iq2xs": "UD-IQ2_XS", "qwen4ud35-iq3s": "UD-IQ3_S", "qwen4ud35-q4kxl": "UD-Q4_K_XL"}
        for k, quant in quants.items():
            e = m[k]["env"]
            self.assertEqual(e["GGUF_REPO"], "unsloth/Qwen4-35B-A3B-GGUF")
            self.assertEqual(e["GGUF_QUANT"], quant)
            self.assertEqual(e["GGUF_REVISION"], NEW)
            self.assertEqual(e["REASONING_EFFORT"], R.TOP_EFFORT["Qwen4-35B-A3B"])
            self.assertEqual(e["JOB_FLAVOR"], "rtx-pro-6000")
            self.assertEqual(e["N_CONCURRENT"], "4")
            for x in ("LLAMA_CTX", "LLAMA_SAMPLING", "LLAMA_ARGS", "GGUF_DRAFT", "LLAMA_BUILD_REPO"):
                self.assertNotIn(x, e)  # same serving as the qwen4-* Unsloth rows
            self.assertEqual(m[k]["board"]["base_model"], "Qwen4-35B-A3B")
            self.assertIn(k, R.SAMPLING_CHECKED)
        self.assertEqual(models.board("qwen4ud35-iq3s")["quant"], "IQ3_S")

    def test_old_rows_pinned_to_pre_v35_files(self):
        m = models.load()
        for k in ("qwen4-q4", "qwen4-q2", "qwen4-iq1", "qwen4-ud-q4-k-xl", "qwen4-ud-iq1-s",
                  "qwen4-q4-xhigh", "qwen4-q2-xhigh", "qwen4-iq1-xhigh"):
            self.assertEqual(m[k]["env"].get("GGUF_REVISION"), OLD, k)
        self.assertNotIn("GGUF_REVISION", m["qwen4-q8"]["env"])  # Q8_0 unchanged by v3.5

    def test_suites(self):
        for s in ("ud35-deepswe-pi", "ud35-tb21-pi", "ab-pi-ud35", "ud35-tb41-pi"):
            self.assertEqual([k for k, _, _ in q.SUITES[s]["rows"]], list(q.UD35_ROWS), s)
            self.assertFalse(q.SUITES[s].get("priority"), s)
            for k, s2, _ in q.SUITES[s]["rows"]:
                self.assertEqual(env(s2)["GGUF_REVISION"], NEW)
                self.assertEqual(env(s2)["REASONING_EFFORT"], "xhigh")
        self.assertTrue(q.SUITES["ud35-deepswe-pi"]["row_tasks"])
        self.assertEqual(q.SUITES["ud35-deepswe-pi"]["max_part"], 29)  # 113 tasks -> 4 parts
        self.assertEqual(env(q.SUITES["ab-pi-ud35"]["env"])["AGENT"], "pi")
        self.assertIn("v4.1.0", q.SUITES["ud35-tb41-pi"]["env"])
        for k, s2, _ in q.SUITES["ud35-tb21-pi"]["rows"]:
            self.assertEqual(env(s2)["LLAMA_PREBENCH_ARGS"], "--concurrency|1,4|--contexts|16000,64000|--n-predict|256")
        for a in (2, 3):
            self.assertEqual([k for k, _, _ in q.SUITES[f"ab-pi-rep{a}"]["rows"]][-3:], list(q.UD35_ROWS))

    def test_kept_not_off(self):
        for k in q.UD35_ROWS:
            for lst in (q.PRUNED_1228_ROWS, q.TIED_1228_ROWS, q.SKIP_1228_ROWS):
                self.assertNotIn(k, lst)
            # its TB 4.1 first attempt was deferred under the low-score rule (verify 12-30 12:08), folded 2026-12-30 ~14:00
            self.assertFalse([x for x in q.OFF_KEYS if x.partition("__")[2].startswith(k)
                              and x != "ud35-tb41-pi__qwen4ud35-q4kxl" and not x.startswith("om-qwen4__")], k)  # om-qwen4: diagnostic, off 12-31
            self.assertFalse(R.matches(R.OFF_ROWS, k), k)

    def test_order_and_exceptions(self):
        for s in ("ud35-deepswe-pi", "ud35-tb21-pi", "ab-pi-ud35"):
            self.assertEqual(L.queue_category(s), "ud35")
        self.assertEqual(L.queue_category("ud35-tb41-pi"), "tb41")
        self.assertEqual(L.queue_category("ab-pi-rest"), "ab-coverage")
        names = [n for n, _ in R.QUEUE_ORDER]
        self.assertEqual(names.index("ud35"), names.index("fix") + 1)
        # 2026-12-30 ~17:30 (user, Space discussion #125): tier "ora2" (Ora 2.5bpw v2) sits between ud35 and ab-coverage
        self.assertEqual(names.index("ora2"), names.index("ud35") + 1)
        # 2026-12-30 ~17:50 (user: NemoChonk-Flash + Gemma 4 26B-A4B): tier "nfg" right after ora2, before ab-coverage
        self.assertEqual(names.index("nfg"), names.index("ora2") + 1)
        self.assertEqual(names.index("ab-coverage"), names.index("nfg") + 1)

        def spec(key, **kw):
            return {"labels": {"queue": key}, "env": {}, **kw}
        good = [spec("rep2-tb21-pi-fix__a", priority=True), spec("ud35-deepswe-pi__qwen4ud35-iq3s-1"),
                spec("ud35-tb21-pi__qwen4ud35-iq3s"), spec("ab-pi-ud35__qwen4ud35-iq3s"), spec("ab-pi-rest__b"),
                spec("ab-pi-rep2__qwen4ud35-iq3s"), spec("ud35-tb41-pi__qwen4ud35-iq3s")]
        self.assertEqual(L.order_violations(good), [])
        self.assertEqual(len(L.order_violations([spec("ab-pi-rest__b"), spec("ud35-tb21-pi__qwen4ud35-iq3s")])), 1)
        for s in ("ab-pi-ud35", "ab-pi-rep2", "ab-pi-rep3", "ud35-tb41-pi"):
            self.assertTrue(L.top30_exception(s, "qwen4ud35-iq2xs", []), s)
        self.assertIsNone(L.top30_exception("ab-pi-rep2", "qwen4-q4", []))
        self.assertEqual(L.bench_of_name("ab-pi-ud35__qwen4ud35-iq3s"), "ab")
        self.assertEqual(L.attempt_of("ab-pi-ud35"), 1)

    def test_boards_gated(self):
        self.assertIn("ud35-tb21-pi", runs.BOARDS["tb21"]["suites"])
        self.assertIn("ud35-tb41-pi", runs.BOARDS["tb41"]["suites"])
        self.assertLessEqual(runs.SUITE_ROWS["ud35-tb21-pi"], set(q.UD35_ROWS))  # rows join as each is published (c1238: iq2xs)
        self.assertLessEqual(runs.SUITE_ROWS["ud35-tb41-pi"], set(q.UD35_ROWS))  # rows join as each attempt 1 reaches 48/50 (12-31 15:38: iq2xs)
        self.assertIn("ud35-deepswe-pi-{k}[n]", runs.DEEPSWE_ATTEMPT1)
        self.assertEqual(runs.first_attempt_runs("tb21", "qwen4ud35-iq3s", "ud35-tb21-pi-qwen4ud35-iq3s")[:2],
                         ["ud35-tb21-pi-qwen4ud35-iq3s", "ud35-tb21-pi-qwen4ud35-iq3s-fix"])


if __name__ == "__main__":
    unittest.main()
