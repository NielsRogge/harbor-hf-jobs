"""Nemotron Labs Cascade 3 30B-A3B LayerFit-Q4_K_XL and GLM-5.3-Flash UD-Q2_K_XL (user, 2026-12-31 ~15:15: "Ok some more
requests"): rows cascade3-lfq4kxl (NetProjects' GGUF, one RTX PRO 6000) and glm53f-q2kxl (Unsloth's GGUF, one H200), their
probe, suites (tier "nfg" after the ngq and spr suites, cov3a / cov3b), effort and reasoning-history settings, verify rules and the
boards' gating."""
import unittest

from harbor_hf import models, reasoning_effort as re_
from scripts import queue_suites as q
from scripts.build_leaderboard import models as bm, runs
from scripts.gguf_memory import KV_PRESETS
from scripts.verify import logic as L, rules as R

CAS, CAS_REV = "cascade3-lfq4kxl", "6f6429707a9cc862c6effeba57cb9811f52543d7"
GLM, GLM_REV = "glm53f-q2kxl", "a38483c8cd5df544f53d70fb281afe97369d5ab6"
ROWS = (CAS, GLM)


def env(s):
    return {k: v.replace("|", " ") for k, v in (x.split("=", 1) for x in s.split())}


class C3gRowsTest(unittest.TestCase):
    def test_cascade_row(self):
        e = models.load()[CAS]["env"]
        self.assertEqual((e["GGUF_REPO"], e["GGUF_REVISION"], e["GGUF_QUANT"]),
                         ("netprojects/Nemotron-Labs-Cascade-3-30B-A3B-GGUF", CAS_REV, "LayerFit-Q4_K_XL"))
        self.assertEqual(e["LLAMA_SAMPLING"], "--temp 1.0 --top-p 0.95 --top-k 0 --min-p 0.0")  # the card (NVIDIA's values)
        self.assertIn('"enable_thinking":true', e["LLAMA_ARGS"])
        self.assertEqual((e["REASONING_HISTORY"], e["JOB_FLAVOR"], e["N_CONCURRENT"]), ("keep", "rtx-pro-6000", "4"))
        self.assertNotIn("REASONING_EFFORT", e)  # thinking on/off only
        for k in ("LLAMA_BUILD_REPO", "LLAMA_BUILD_FILE", "GGUF_DRAFT", "GGUF_MMPROJ"):
            self.assertNotIn(k, e)  # stock image b13119
        self.assertTrue(L.sampling_known(e, e, CAS))
        self.assertEqual(L.engine_findings(CAS, e, e), [])
        r = bm.describe(CAS, labels=False)
        self.assertEqual(r["model"], "Nemotron Labs Cascade 3 30B-A3B LayerFit-Q4_K_XL (llama.cpp, default)")
        self.assertEqual((r["org"], r["base_model"], r["precision"]), ("netprojects", "Nemotron-Labs-Cascade-3-30B-A3B", "4-bit"))
        self.assertIsNone(re_.top("Nemotron-Labs-Cascade-3-30B-A3B"))

    def test_glm_row(self):
        m = models.load()
        e = m[GLM]["env"]
        self.assertEqual((e["GGUF_REPO"], e["GGUF_REVISION"], e["GGUF_QUANT"]),
                         ("unsloth/GLM-5.3-Flash-GGUF", GLM_REV, "UD-Q2_K_XL"))
        self.assertEqual(e["LLAMA_SAMPLING"], "--temp 1.0 --top-p 0.95 --top-k 0 --min-p 0.0")
        self.assertEqual((e["REASONING_EFFORT"], e["REASONING_HISTORY"]), (R.TOP_EFFORT["GLM-5.3-Flash"], "keep"))
        self.assertEqual((e["JOB_FLAVOR"], e["N_CONCURRENT"]), ("h200", "4"))  # fits one H200 at 4 x 262k (models.yaml)
        self.assertEqual(m[GLM]["parts"], 4)  # DeepSWE in 4 jobs, as dsf-q2kxl-max
        for k in ("LLAMA_BUILD_REPO", "LLAMA_BUILD_FILE", "GGUF_DRAFT", "GGUF_MMPROJ", "GGUF_SUBDIR"):
            self.assertNotIn(k, e)
        self.assertEqual(L.engine_findings(GLM, e, e), [])
        self.assertTrue(L.engine_findings(GLM, dict(e, GGUF_MMPROJ="mmproj-F16.gguf"), e))
        self.assertEqual(bm.describe(GLM, labels=False)["model"], "GLM-5.3-Flash UD-Q2_K_XL (llama.cpp, max)")
        self.assertEqual(bm.describe(GLM, labels=False)["precision"], "2-bit")

    def test_glm_effort_line(self):
        self.assertEqual(re_.top("GLM-5.3-Flash"), "max")
        self.assertEqual(re_.verdict("<|system|>Reasoning Effort: Max", "max"), (True, "glm53 template line 'Max' = effort 'max'"))
        self.assertFalse(re_.verdict("<|system|>Reasoning Effort: High", "max")[0])
        self.assertTrue(re_.verdict("Reasoning Effort: 100", "max")[0])  # DeepSeek's line is unchanged

    def test_kv_presets(self):
        per, fix = KV_PRESETS["nemotron-cascade-3"]
        self.assertAlmostEqual(per * 262144 / 1e9, 1.61, places=2)  # the card: "1.6 GB for 256K"
        self.assertAlmostEqual(fix / 1e9, 0.05, places=2)
        per, fix = KV_PRESETS["glm-5.3-flash"]
        self.assertEqual(per, 15360)
        self.assertLess((108.27e9 + 4 * (per * 262144 + fix)) / 1e9, 141 - 10)  # weights + KV for 4 slots on one H200


class C3gSuitesTest(unittest.TestCase):
    def test_probe(self):
        p = q.SUITES["c3g-probe"]
        self.assertTrue(p["priority"] and p["diagnostic"])
        self.assertIsNone(L.queue_category("c3g-probe"))
        self.assertEqual([k for k, _, _ in p["rows"]], list(ROWS))
        for k, s, n in p["rows"]:
            e = env(s)
            self.assertEqual(n, 1)
            self.assertEqual(e["TASKS"].split(","), list(q.SABI_PROBE_TASKS))
            self.assertIn("--concurrency 1,4", e["LLAMA_PREBENCH_ARGS"])
        self.assertTrue(env(p["env"])["TRACES_REPO"].startswith("OpenEvals/"))

    def test_first_attempts(self):
        self.assertEqual(q.C3G_ROWS, ROWS)
        self.assertEqual(q.C3G_SUITES, ("c3g-deepswe-pi", "c3g-tb21-pi", "ab-pi-c3g"))
        for s in q.C3G_SUITES:
            self.assertEqual([k for k, _, _ in q.SUITES[s]["rows"]], list(ROWS), s)
            self.assertFalse(q.SUITES[s].get("priority"), s)
            self.assertEqual(L.queue_category(s), "nfg", s)
            self.assertEqual(env(q.SUITES[s]["env"])["AGENT"], "pi", s)
            self.assertTrue(env(q.SUITES[s]["env"])["TRACES_REPO"].startswith("OpenEvals/"), s)
        self.assertEqual([p for _, _, p in q.SUITES["c3g-deepswe-pi"]["rows"]], [4, 4])
        self.assertTrue(q.SUITES["c3g-deepswe-pi"]["row_tasks"])
        self.assertTrue(all("LLAMA_PREBENCH_ARGS" in s for _, s, _ in q.SUITES["c3g-tb21-pi"]["rows"]))
        self.assertTrue(all(env(s)["N_CONCURRENT"] == "4" for _, s, _ in q.SUITES["ab-pi-c3g"]["rows"]))
        for k in ROWS:
            self.assertTrue(L.top30_exception("ab-pi-c3g", k, []), k)
            self.assertIn(k, R.NFG_ROWS)

    def test_coverage(self):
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
            self.assertFalse([key for key in q.DEFER_KEYS if k in key])
            self.assertFalse([key for key in q.OFF_KEYS if k in key])

    def test_order(self):
        for s in ("c3g-deepswe-pi", "ab-pi-c3g", "c3g-tb21-pi"):
            self.assertEqual(L.queue_category(s), "nfg", s)


class C3gBoardsTest(unittest.TestCase):
    def test_gated(self):
        self.assertIn("c3g-tb21-pi", runs.BOARDS["tb21"]["suites"])
        self.assertEqual(runs.SUITE_ROWS["c3g-tb21-pi"], {"glm53f-q2kxl", "cascade3-lfq4kxl"})  # DeepSWE rows 2027-01-01 21:38
        self.assertIn("c3g-deepswe-pi-{k}[n]", runs.DEEPSWE_ATTEMPT1)
        self.assertEqual(runs.first_attempt_runs("tb21", GLM, f"c3g-tb21-pi-{GLM}")[:2],
                         [f"c3g-tb21-pi-{GLM}", f"c3g-tb21-pi-{GLM}-fix"])


if __name__ == "__main__":
    unittest.main()
