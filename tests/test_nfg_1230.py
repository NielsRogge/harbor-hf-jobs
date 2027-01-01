"""NemoChonk-Flash MXFP4 and Gemma 4 26B-A4B (user, 2026-12-30 ~17:50): rows nemoflash-mxfp4 / gemma426-q4kxl, tier "nfg",
the page patch, the stop-list fold, and verify ignoring other sessions' PerceptionBench jobs."""
import subprocess
import unittest
from pathlib import Path

from harbor_hf import models
from scripts import queue_suites as q
from scripts import space_nfg_page as page
from scripts.build_leaderboard import models as bm, runs
from scripts.gguf_memory import KV_PRESETS
from scripts.verify import logic as L, rules as R

FLASH, GEMMA = "0ae3ff0111b4c61970dbc979d863cb626a465179", "c099eb48e663fd284577b04978a94ffccb261841"


def env(s):
    return dict(x.split("=", 1) for x in s.split())


class NfgRowsTest(unittest.TestCase):
    def test_rows_pinned(self):
        m = models.load()
        f, g = m["nemoflash-mxfp4"]["env"], m["gemma426-q4kxl"]["env"]
        self.assertEqual((f["GGUF_REPO"], f["GGUF_REVISION"], f["GGUF_QUANT"]),
                         ("ggml-org/NemoChonk-Flash-422B-A24B-Preview-GGUF", FLASH, "MXFP4"))
        self.assertEqual((f["REASONING_EFFORT"], f["REASONING_HISTORY"], f["JOB_FLAVOR"]), (R.TOP_EFFORT["Mistral-5-Flash-Preview"], "keep", "h200x2"))
        self.assertEqual(f["LLAMA_BUILD_REPO"], m["nemo-q4-gt"]["env"]["LLAMA_BUILD_REPO"])
        self.assertEqual(f["LLAMA_BUILD_FILE"], "llama-server-nemochonk-28c8a81-li8head-sm80-90-120.tgz")  # 8-head indexer
        self.assertEqual((g["GGUF_REPO"], g["GGUF_REVISION"], g["GGUF_QUANT"], g["JOB_FLAVOR"]),
                         ("unsloth/gemma-4-26B-A4B-it-GGUF", GEMMA, "UD-Q4_K_XL", "rtx-pro-6000"))
        g31 = m["gemma4-q4kxl"]["env"]
        for k in ("LLAMA_SAMPLING", "LLAMA_ARGS", "REASONING_HISTORY", "N_CONCURRENT", "GGUF_QUANT"):
            self.assertEqual(g[k], g31[k], k)
        self.assertNotIn("LLAMA_BUILD_REPO", g)

    def test_names_distinct_from_api_row(self):
        local, api = bm.describe("nemoflash-mxfp4", labels=False), bm.describe("api-nemoflash-preview", labels=False)
        self.assertEqual(local["model"], "Mistral 5 Flash Preview MXFP4 (llama.cpp, max)")
        self.assertEqual(api["model"], "Mistral 5 Flash Preview MXFP4 (API, max)")
        self.assertEqual((local["base_model"], local["family"]), (api["base_model"], api["family"]))
        self.assertEqual(bm.describe("gemma426-q4kxl", labels=False)["model"], "Gemma 4 26B-A4B UD-Q4_K_XL (llama.cpp, default)")

    def test_suites(self):
        self.assertEqual(q.NFG_SUITES, ("nfg-deepswe-pi", "nfg-tb21-pi", "ab-pi-nfg"))
        for s in q.NFG_SUITES:
            self.assertEqual([k for k, _, _ in q.SUITES[s]["rows"]], list(q.NFG_ROWS), s)
            self.assertFalse(q.SUITES[s].get("priority"), s)
            self.assertEqual(env(q.SUITES[s]["env"])["AGENT"], "pi")
            self.assertTrue(env(q.SUITES[s]["env"])["TRACES_REPO"].startswith("OpenEvals/"))
        self.assertEqual([p for _, _, p in q.SUITES["nfg-deepswe-pi"]["rows"]], [4, 4])
        self.assertTrue(q.SUITES["nfg-deepswe-pi"]["row_tasks"])
        self.assertTrue(all("LLAMA_PREBENCH_ARGS" in s for _, s, _ in q.SUITES["nfg-tb21-pi"]["rows"]))
        ab = {k: env(s) for k, s, _ in q.SUITES["ab-pi-nfg"]["rows"]}
        self.assertEqual(ab["nemoflash-mxfp4"]["N_CONCURRENT"], "6")   # 2-GPU AutomationBench row (verify 2.5)
        self.assertEqual(ab["gemma426-q4kxl"]["N_CONCURRENT"], "4")
        self.assertFalse([s for s in q.SUITES if s.startswith("nfg") and "tb41" in s])

    def test_order_and_exceptions(self):
        for s in q.NFG_SUITES:
            self.assertEqual(L.queue_category(s), "nfg")
        names = [n for n, _ in R.QUEUE_ORDER]
        self.assertEqual(names.index("nfg"), names.index("ora2") + 1)
        self.assertEqual(names.index("ab-coverage"), names.index("nfg") + 1)
        for k in q.NFG_ROWS:
            self.assertTrue(L.top30_exception("ab-pi-nfg", k, []))
        self.assertIsNone(L.top30_exception("ab-pi-nfg", "qwen4-q4", []))

    def test_boards_gated(self):
        self.assertIn("nfg-tb21-pi", runs.BOARDS["tb21"]["suites"])
        self.assertEqual(runs.SUITE_ROWS["nfg-tb21-pi"], {"gemma426-q4kxl", "nemoflash-mxfp4"})  # gemma426 12-31 12:38, nemoflash 01-01 00:38
        self.assertIn("nfg-deepswe-pi-{k}[n]", runs.DEEPSWE_ATTEMPT1)

    def test_kv_presets(self):
        per, fix = KV_PRESETS["nemochonk-flash"]
        self.assertEqual(per, 15360)
        self.assertAlmostEqual(per * 262144 / 1e9, 4.03, places=2)
        self.assertAlmostEqual(fix / 1e9, 0.06, places=2)
        per, fix = KV_PRESETS["gemma-4-26b-a4b"]
        self.assertAlmostEqual(per * 262144 / 1e9, 5.37, places=2)
        self.assertAlmostEqual(fix / 1e9, 0.31, places=2)

    def test_stop_list_folded(self):
        self.assertIn("rep3-tb41-pi__dsf-iq1s", q.OFF_KEYS)


class NfgPageTest(unittest.TestCase):
    HTML = ("    const ORG_COLORS = {\n      google: ['#15803D', '#4ADE80'],\n    };\n"
            "    const KV_SPLIT = {\n      'Gemma-4-31B': {lin: 21.47, fix: 1.26, at: 262144},\n    };\n"
            "  const BASE_MAKER = {'Hy4.1-flash': 'tencent', 'Gemma-4-31B': 'google'};\n"
            "  window.dsOrgName = {mistralai: 'Mistral AI', Jundot: 'Jundot'};\n")

    def test_patch(self):
        from scripts.space_memory_check import js_table_keys
        out = page.patch(self.HTML)
        self.assertEqual(page.patch(out), out)
        self.assertTrue({"Gemma-4-26B-A4B", "Mistral-5-Flash-Preview"} <= js_table_keys(out, "KV_SPLIT"))
        self.assertIn("'Mistral-5-Flash-Preview': 'mistralai'", out)
        self.assertIn("'ggml-org': ['#827A16', '#E8E07C']", out)
        with self.assertRaises(SystemExit):
            page.patch(self.HTML.replace("Jundot: 'Jundot'", ""))


class ForeignBenchTest(unittest.TestCase):
    PB = {"stage": "RUNNING", "flavor": "cpu-basic", "labels": {"perceptionbench": "1"},
          "env": {"BENCHMARK": "perceptionbench", "AGENT": "none", "N_CONCURRENT": "32"}}

    def test_perceptionbench_not_an_eval(self):
        self.assertTrue(L.is_foreign_bench(self.PB))
        self.assertTrue(L.is_foreign_bench({"labels": {}, "env": {"BENCHMARK": "perceptionbench"}}))
        self.assertTrue(L.is_foreign_bench({"labels": {"perceptionbench": "1"}, "env": {}}))
        self.assertFalse(L.is_foreign_bench({"labels": {"queue": "ab-pi-nfg__gemma426-q4kxl"},
                                             "env": {"BENCHMARK": "automationbench", "AGENT": "pi"}}))

    def test_ctx_evals_skip_it(self):
        from scripts.verify import checks
        src = Path(checks.__file__).read_text()
        self.assertIn("not L.is_foreign_bench(j)", src)

    def test_serve_llama_skips_mtp_sidecar(self):
        src = Path("scripts/serve_llama.sh").read_text()
        self.assertIn("! -name 'mtp-*'", src)
        r = subprocess.run(["bash", "-n", "scripts/serve_llama.sh"])
        self.assertEqual(r.returncode, 0)


if __name__ == "__main__":
    unittest.main()
