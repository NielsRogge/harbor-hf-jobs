"""NemoChonk-Nano EXL3 2.12 / 3.12 bpw and Gemma 4 26B-A4B QAT UD-Q4_K_XL (user, 2026-12-31 ~13:15: "yes, add both sizes and
the Gemma QAT"): rows nemoexl3-2p12, nemoexl3-3p12 (TabbyAPI, as muse15ora-1p9or) and gemma426qat-q4kxl (served as
gemma426-q4kxl), their probe, suites (tier "nfg" after the nfg suites, cov3a / cov3b), the Gemma DeepSWE deferral, verify rules
and the boards' gating."""
import unittest

from harbor_hf import models
from scripts import queue_suites as q
from scripts.build_leaderboard import models as bm, runs
from scripts.gguf_memory import KV_PRESETS
from scripts.verify import logic as L, rules as R

EXL3 = {"nemoexl3-2p12": "424091217de2f83c133f7bc2cd07744de0beb7ac", "nemoexl3-3p12": "f4660a27f1dbafca10fc82f1b0fda5f5a7d0ef4e"}
QAT, QAT_REV = "gemma426qat-q4kxl", "7b92b5b28818151e8669af2e45e88d6086f490dd"
ROWS = (*EXL3, QAT)


def env(s):
    return {k: v.replace("|", " ") for k, v in (x.split("=", 1) for x in s.split())}


class NgqRowsTest(unittest.TestCase):
    def test_exl3_rows(self):
        m = models.load()
        ora = m["muse15ora-1p9or"]["env"]
        for k, rev in EXL3.items():
            e = m[k]["env"]
            self.assertEqual((e["EXL3_MODEL"], e["EXL3_REVISION"]), ("turboderp/NemoChonk-Nano-95B-A7B-Preview-exl3", rev))
            self.assertNotIn("EXL3_SUBDIR", e)  # the branch root holds the weights
            # the same ExLlamaV3 1.7.6 wheel (sha256) and TabbyAPI build as the Ora EXL3 row
            for v in ("EXL3_WHEEL", "EXL3_WHEEL_SHA256", "TABBY_REF"):
                self.assertEqual(e[v], ora[v], (k, v))
            self.assertEqual(e["TABBY_SAMPLING"], "temperature=1.0 top_p=1.0 top_k=0 min_p=0.005")  # generation_config.json
            self.assertEqual((e["JOB_FLAVOR"], e["N_CONCURRENT"]), ("rtx-pro-6000", "4"))
            self.assertEqual((e["REASONING_EFFORT"], e["REASONING_HISTORY"]), (R.TOP_EFFORT["NemoChonk-Nano-95B-A7B"], "keep"))
            self.assertEqual(e["REASONING_EFFORT"], m["nemogsq-iq2xxs-max"]["env"]["REASONING_EFFORT"])
            self.assertTrue(L.sampling_known(e, e, k))
            self.assertEqual(L.engine_findings(k, e, e), [])
            self.assertTrue(L.engine_findings(k, dict(e, EXL3_WHEEL=e["EXL3_WHEEL"].replace("1.7.6", "1.7.4")), e))
        r = bm.describe("nemoexl3-2p12", labels=False)
        self.assertEqual(r["model"], "NemoChonk-Nano-95B-A7B EXL3 2.12bpw (TabbyAPI, max)")
        self.assertEqual((r["org"], r["base_model"], r["engine"], r["precision"]),
                         ("turboderp", "NemoChonk-Nano-95B-A7B", "TabbyAPI", "2-bit"))
        self.assertEqual(bm.describe("nemoexl3-3p12", labels=False)["model"], "NemoChonk-Nano-95B-A7B EXL3 3.12bpw (TabbyAPI, max)")

    def test_qat_row_served_as_gemma426(self):
        m = models.load()
        e, g = m[QAT]["env"], m["gemma426-q4kxl"]["env"]
        self.assertEqual((e["GGUF_REPO"], e["GGUF_REVISION"], e["GGUF_QUANT"]),
                         ("unsloth/gemma-4-26B-A4B-it-qat-GGUF", QAT_REV, "UD-Q4_K_XL"))
        for k in ("LLAMA_SAMPLING", "LLAMA_ARGS", "REASONING_HISTORY", "N_CONCURRENT", "JOB_FLAVOR"):
            self.assertEqual(e[k], g[k], k)
        for k in ("LLAMA_BUILD_REPO", "LLAMA_BUILD_FILE", "GGUF_DRAFT", "GGUF_DRAFT_REPO", "GGUF_MMPROJ"):
            self.assertNotIn(k, e)  # image b13119 as gemma426-q4kxl; no MTP drafter, no projector
        self.assertEqual(L.engine_findings(QAT, e, e), [])
        self.assertTrue(L.engine_findings(QAT, dict(e, GGUF_DRAFT="mtp-gemma-4-26B-A4B-it.gguf"), e))
        self.assertEqual(bm.describe(QAT, labels=False)["model"], "Gemma 4 26B-A4B QAT UD-Q4_K_XL (llama.cpp, default)")
        self.assertEqual(bm.describe(QAT, labels=False)["base_model"], "Gemma-4-26B-A4B")

    def test_kv_preset(self):
        per, fix = KV_PRESETS["nemochonk-nano"]
        self.assertEqual(per, 10240)
        self.assertAlmostEqual(per * 262144 / 1e9, 2.68, places=2)
        self.assertAlmostEqual(fix / 1e9, 0.03, places=2)


class NgqSuitesTest(unittest.TestCase):
    def test_probe(self):
        p = q.SUITES["ngq-probe"]
        self.assertTrue(p["priority"] and p["diagnostic"])
        self.assertIsNone(L.queue_category("ngq-probe"))
        self.assertEqual([k for k, _, _ in p["rows"]], list(ROWS))
        for k, s, n in p["rows"]:
            e = env(s)
            self.assertEqual(n, 1)
            self.assertEqual(e["TASKS"].split(","), list(q.SABI_PROBE_TASKS))
            self.assertIn("--concurrency 1,4", e["TABBY_PREBENCH_ARGS" if k in EXL3 else "LLAMA_PREBENCH_ARGS"])
        self.assertTrue(env(p["env"])["TRACES_REPO"].startswith("OpenEvals/"))

    def test_first_attempts(self):
        self.assertEqual(q.NGQ_ROWS, ROWS)
        self.assertEqual(q.NGQ_SUITES, ("ngq-deepswe-pi", "ngq-tb21-pi", "ab-pi-ngq"))
        for s in q.NGQ_SUITES:
            self.assertEqual([k for k, _, _ in q.SUITES[s]["rows"]], list(ROWS), s)
            self.assertFalse(q.SUITES[s].get("priority"), s)
            self.assertEqual(L.queue_category(s), "nfg", s)
            self.assertEqual(env(q.SUITES[s]["env"])["AGENT"], "pi", s)
            self.assertTrue(env(q.SUITES[s]["env"])["TRACES_REPO"].startswith("OpenEvals/"), s)
        self.assertEqual([p for _, _, p in q.SUITES["ngq-deepswe-pi"]["rows"]], [4, 4, 4])
        self.assertTrue(q.SUITES["ngq-deepswe-pi"]["row_tasks"])
        tb = {k: s for k, s, _ in q.SUITES["ngq-tb21-pi"]["rows"]}
        self.assertNotIn("PREBENCH", tb["nemoexl3-2p12"] + tb["nemoexl3-3p12"])  # bench_llama.py is llama.cpp's
        self.assertIn("LLAMA_PREBENCH_ARGS", tb[QAT])
        self.assertTrue(all(env(s)["N_CONCURRENT"] == "4" for _, s, _ in q.SUITES["ab-pi-ngq"]["rows"]))
        for k in ROWS:
            self.assertTrue(L.top30_exception("ab-pi-ngq", k, []), k)
            self.assertIn(k, R.NFG_ROWS)
        self.assertIsNone(L.top30_exception("ab-pi-ngq", "qwen4-q4", []))

    def test_coverage_and_deferral(self):
        for a in (2, 3):
            for s in (f"rep{a}cov3-deepswe-pi", f"rep{a}cov3-tb21-pi", f"ab-pi-rep{a}cov3", f"rep{a}cov3-tb41-pi"):
                got = [k for k, _, _ in q.SUITES[s]["rows"]]
                for k in ROWS:
                    self.assertIn(k, got, s)
                    self.assertTrue(L.top30_exception(s, k, []), (s, k))
        self.assertTrue(set(ROWS) <= {k for k, _, _ in q.SUITES["cov3-tb41-pi"]["rows"]})
        for k in ROWS:
            self.assertIn(k, R.COV3_TB41_EARLY)
            self.assertIn(k, R.GPU_HOURS_APPROVED)
        # Gemma 4 QAT: DeepSWE attempt 1 only (user 12-30 "Gemma 4 is just bad at DeepSWE"); every other benchmark has 3
        # its attempts 2-3: deferred, then off (2027-01-01 ~14:00, user: "stop the Gemma QAT DeepSWE run")
        self.assertFalse([key for key in q.DEFER_KEYS if QAT in key])
        self.assertTrue({f"rep{a}cov3-deepswe-pi__{QAT}-{i}" for a in (2, 3) for i in (1, 2, 3, 4)} <= set(q.OFF_KEYS))
        self.assertFalse([key for key in q.DEFER_KEYS if "nemoexl3" in key])
        self.assertFalse(set(q.DEFER_KEYS) & set(q.OFF_KEYS))

    def test_order(self):
        names = [n for n, _ in R.QUEUE_ORDER]
        self.assertEqual(names.index("nfg"), names.index("ora2") + 1)
        for s in ("nfg-deepswe-pi", "ngq-deepswe-pi", "ab-pi-ngq", "ngq-tb21-pi"):
            self.assertEqual(L.queue_category(s), "nfg", s)


class NgqBoardsTest(unittest.TestCase):
    def test_gated(self):
        self.assertIn("ngq-tb21-pi", runs.BOARDS["tb21"]["suites"])
        self.assertEqual(runs.SUITE_ROWS["ngq-tb21-pi"], {"nemoexl3-2p12", "nemoexl3-3p12", "gemma426qat-q4kxl"})  # 03:38 / 06:38
        self.assertIn("ngq-deepswe-pi-{k}[n]", runs.DEEPSWE_ATTEMPT1)
        self.assertEqual(runs.first_attempt_runs("tb21", QAT, f"ngq-tb21-pi-{QAT}")[:2],
                         [f"ngq-tb21-pi-{QAT}", f"ngq-tb21-pi-{QAT}-fix"])


if __name__ == "__main__":
    unittest.main()
