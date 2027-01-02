"""Gemma 4 12B QAT, Google's official Q4_0 GGUF, as a new row (user, 2027-01-02 ~09:45: "Lets use Googles one"): row
gemma412qat-q40 pinned and served as the other Gemma 4 rows, its suites (DeepSWE, TB 2.1 and AutomationBench attempt 1 in tier
"nfg" after the bsl suites; TB 4.1 gated on TB 2.1 >= 20%), verify rules and the boards' gating."""
import re
import unittest

from harbor_hf import models
from scripts import gguf_memory, queue_suites as q
from scripts.build_leaderboard import runs
from scripts.verify import logic as L, rules as R

ROW, REV, SIB = "gemma412qat-q40", "29d097773436b69ff9feafd636ab4cf873786537", "gemma426qat-q4kxl"


def env(s):
    return {k: v.replace("|", " ") for k, v in (x.split("=", 1) for x in s.split())}


class G12QRowTest(unittest.TestCase):
    def test_row(self):
        m = models.load()
        e, sib = m[ROW]["env"], m[SIB]["env"]
        self.assertEqual((e["GGUF_REPO"], e["GGUF_QUANT"], e["GGUF_REVISION"]),
                         ("google/gemma-4-12B-it-qat-q4_0-gguf", "q4_0", REV))
        # served as the Gemma 4 26B-A4B QAT row: image b13119 (no build), thinking on, tool-turns, the card's sampling, 4 slots,
        # one RTX PRO 6000
        for k in ("LLAMA_SAMPLING", "LLAMA_ARGS", "REASONING_HISTORY", "N_CONCURRENT", "JOB_FLAVOR"):
            self.assertEqual(e[k], sib[k], k)
        self.assertEqual(e["LLAMA_SAMPLING"], "--temp 1.0 --top-p 0.95 --top-k 64 --min-p 0.0")
        self.assertEqual(e["REASONING_HISTORY"], "tool-turns")
        for k in ("LLAMA_BUILD_REPO", "LLAMA_BUILD_FILE", "LLAMA_IMAGE", "LLAMA_CHAT_TEMPLATE", "GGUF_DRAFT", "GGUF_MMPROJ",
                  "LLAMA_CTX", "REASONING_EFFORT"):
            self.assertNotIn(k, e, k)
        self.assertTrue(L.sampling_known(e, e, ROW))
        self.assertEqual(L.engine_findings(ROW, e, e), [])
        self.assertTrue(L.engine_findings(ROW, dict(e, GGUF_DRAFT="x.gguf"), e))
        self.assertFalse([p for p in R.OFF_ROWS if re.search(p, ROW)])
        b = models.board(ROW)
        self.assertEqual((b["name"], b["org"], b["family"], b["base_model"], b["quant"], b["precision"]),
                         ("Gemma 4 12B", "google", "Gemma-4-12B", "Gemma-4-12B", "QAT Q4_0", "4-bit"))

    def test_kv_preset(self):
        per_tok, fixed = gguf_memory.KV_PRESETS["gemma-4-12b"]
        self.assertEqual(per_tok, 16 * 1024)  # 8 global layers x 1 KV head x 512, K and V apart, f16
        self.assertAlmostEqual(fixed / 1e9, 0.50, places=2)

    def test_hle_projector_recorded(self):
        mm = env(q.G12Q_HLE_MMPROJ)
        self.assertEqual(mm, {"GGUF_MMPROJ_REPO": "google/gemma-4-12B-it-qat-q4_0-gguf", "GGUF_MMPROJ_REVISION": REV,
                              "GGUF_MMPROJ": "mmproj-gemma-4-12b-it-qat-q4_0.gguf"})
        self.assertNotIn(ROW, q.HLE_INDEX_EXTRA)  # not queued for HLE now


class G12QSuitesTest(unittest.TestCase):
    def test_first_attempts(self):
        self.assertEqual(q.G12Q_ROWS, (ROW,))
        self.assertEqual(q.G12Q_SUITES, ("g12q-tb21-pi", "ab-pi-g12q"))  # DeepSWE set to 0 (test_g12q_deepswe_zero)
        for s, sb in zip(("g12q-deepswe-pi",) + q.G12Q_SUITES, q.BSL_SUITES):
            c, cb = q.SUITES[s], q.SUITES[sb]
            self.assertEqual([k for k, _, _ in c["rows"]], [ROW], s)
            self.assertEqual({k: v for k, v in c.items() if k != "rows"}, {k: v for k, v in cb.items() if k != "rows"}, s)
            self.assertFalse(c.get("priority") or c.get("diagnostic"), s)
            self.assertEqual(L.queue_category(s), "nfg", s)
            self.assertEqual(L.queue_category(f"{s}__{ROW}"), "nfg", s)
            self.assertEqual(env(c["env"])["AGENT"], "pi", s)
            self.assertTrue(env(c["env"])["TRACES_REPO"].startswith("OpenEvals/"), s)
            st = env(c["rows"][0][1])
            self.assertEqual((st["JOB_FLAVOR"], st["N_CONCURRENT"], st["GGUF_REVISION"]), ("rtx-pro-6000", "4", REV), s)
        self.assertEqual(q.SUITES["g12q-deepswe-pi"]["rows"][0][2], 4)  # DeepSWE in 4 parts
        self.assertIn("--concurrency 1,4", env(q.SUITES["g12q-tb21-pi"]["rows"][0][1])["LLAMA_PREBENCH_ARGS"])
        self.assertTrue(L.top30_exception("ab-pi-g12q", ROW, []))
        self.assertIn(ROW, R.NFG_ROWS)
        self.assertNotIn(ROW, q.PRIO_0101_ROWS)
        self.assertNotIn(ROW, q.LOW_0101_ROWS)
        self.assertFalse([k for k in q.DEFER_KEYS if ROW in k])
        # attempt 1 only: no cov3 repeats
        self.assertNotIn(ROW, R.COV3_NEW_ROWS)
        for a in (2, 3):
            for s in (f"rep{a}cov3-deepswe-pi", f"rep{a}cov3-tb21-pi", f"ab-pi-rep{a}cov3"):
                self.assertNotIn(ROW, [k for k, _, _ in q.SUITES[s]["rows"]], s)

    def test_tb41_gated_until_tb21(self):
        t41 = q.SUITES["g12q-tb41-pi"]
        self.assertEqual([k for k, _, _ in t41["rows"]], [ROW])
        self.assertIn("TB_REVISION=v4.1.0", t41["env"])
        self.assertIn("PI_MAX_TOKENS=131072", t41["env"])
        self.assertNotIn("LLAMA_PREBENCH_ARGS", t41["rows"][0][1])
        self.assertTrue(q.G12Q_TB41_GATE)
        self.assertIn(f"g12q-tb41-pi__{ROW}", q.OFF_KEYS)
        self.assertEqual(L.queue_category(f"g12q-tb41-pi__{ROW}"), "tb41")
        # the first-attempt specs are not off
        self.assertFalse([k for k in q.OFF_KEYS if ROW in k and "tb41" not in k and "deepswe" not in k])

    def test_queue_position(self):
        # tier "nfg" comes before AutomationBench coverage, the repeats, the low rows' repeats and all TB 4.1
        tiers = [t for t, _ in R.QUEUE_ORDER]
        for later in ("ab-coverage", "index-repeats", "tb41", "cov3a", "cov3a-low", "cov3b"):
            self.assertLess(tiers.index("nfg"), tiers.index(later), later)


class G12QBoardsTest(unittest.TestCase):
    def test_gated(self):
        self.assertIn("g12q-tb21-pi", runs.BOARDS["tb21"]["suites"])
        self.assertIn("g12q-tb41-pi", runs.BOARDS["tb41"]["suites"])
        self.assertEqual(runs.SUITE_ROWS["g12q-tb21-pi"], set())  # on the board once a check publishes it
        self.assertEqual(runs.SUITE_ROWS["g12q-tb41-pi"], set())
        self.assertIn("g12q-deepswe-pi-{k}[n]", runs.DEEPSWE_ATTEMPT1)
        self.assertEqual(runs.first_attempt_runs("tb21", ROW, f"g12q-tb21-pi-{ROW}")[:2],
                         [f"g12q-tb21-pi-{ROW}", f"g12q-tb21-pi-{ROW}-fix"])


if __name__ == "__main__":
    unittest.main()
