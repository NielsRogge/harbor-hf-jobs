"""NVIDIA Nemotron Labs Dory2.0 4B BF16 at 4 loops (user, 2026-12-31 ~14:50: "yes, build the fork and add Dory at 4 loops"):
row dory2-4b-bf16-loop4 on the card's llama.cpp fork, its probe, suites (tier "nfg" after the ngq suites, cov3a / cov3b),
verify rules and the boards' gating."""
import unittest

from harbor_hf import models
from scripts import queue_suites as q
from scripts.build_leaderboard import models as bm, runs
from scripts.gguf_memory import KV_PRESETS
from scripts.verify import logic as L, rules as R

ROW, REV = "dory2-4b-bf16-loop4", "6bdd132240c02cf2ba0c922079eb65a6532bf627"
NAME = "NVIDIA Nemotron Labs Dory2.0 4B BF16 (llama.cpp, 4 loops)"


def env(s):
    return {k: v.replace("|", " ") for k, v in (x.split("=", 1) for x in s.split())}


class DoryRowTest(unittest.TestCase):
    def test_row(self):
        e = models.load()[ROW]["env"]
        self.assertEqual((e["GGUF_REPO"], e["GGUF_REVISION"], e["GGUF_QUANT"]),
                         ("nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-GGUF", REV, "BF16"))
        self.assertEqual((e["LLAMA_BUILD_REPO"], e["LLAMA_BUILD_FILE"]),
                         ("OpenEvals/llama-cpp-dory2-build", "llama-server-dory2-c7a2009-sm80-90-120.tgz"))
        self.assertIn("--override-kv dory2.num_loops=int:4,dory2.recurrent_kv_cache_mode=str:per_loop", e["LLAMA_ARGS"])
        for flag in ("--reasoning on", "--cache-type-k f16", "--cache-type-v f16", "--flash-attn on", "--no-context-shift"):
            self.assertIn(flag, e["LLAMA_ARGS"])
        self.assertEqual(e["LLAMA_SAMPLING"], "--temp 1.0 --top-p 0.95 --top-k 0 --min-p 0 --repeat-penalty 1")
        self.assertEqual((e["REASONING_HISTORY"], e["JOB_FLAVOR"], e["N_CONCURRENT"]), ("keep", "rtx-pro-6000", "4"))
        self.assertNotIn("REASONING_EFFORT", e)  # the template has no reasoning_effort; the loop count is the label
        self.assertNotIn("LLAMA_CTX", e)  # 4 x 262,144, the usual llama.cpp row
        self.assertNotIn("Dory2.0-4B", R.TOP_EFFORT)
        self.assertTrue(L.sampling_known(e, e, ROW))
        self.assertFalse(q.is_8bit(ROW, e))  # BF16: the only release, not an 8-bit quant

    def test_engine_rules(self):
        e = models.load()[ROW]["env"]
        self.assertEqual(L.engine_findings(ROW, e, e), [])
        for bad in (dict(e, LLAMA_BUILD_REPO=""), dict(e, LLAMA_BUILD_FILE="llama-server-nemochonk-sm80-90-120.tgz"),
                    dict(e, LLAMA_ARGS=e["LLAMA_ARGS"].replace("int:4", "int:2")),
                    dict(e, LLAMA_ARGS=e["LLAMA_ARGS"].replace("per_loop", "last_loop")),
                    dict(e, LLAMA_SAMPLING="--temp 1.0 --top-p 0.95 --top-k 20")):
            self.assertTrue([f for f in L.engine_findings(ROW, bad, e) if f[0] == L.FAIL], bad)

    def test_names(self):
        for labels in (False, True):
            r = bm.describe(ROW, labels=labels)
            self.assertEqual(r["model"], NAME, labels)
            self.assertEqual(r["deepswe_model"], NAME[:-1] + ", Pi)")
            self.assertNotIn("effort_top", r)
        self.assertEqual((r["org"], r["base_model"], r["engine"], r["precision"], r["quant"]),
                         ("nvidia", "Dory2.0-4B", "llama.cpp", "16-bit", "BF16"))

    def test_kv_preset(self):
        per, fix = KV_PRESETS["dory2-4b-loop4"]
        self.assertEqual(per, 61440)  # 15 attention layers at 4 loops x 8 KV heads x 128 x K+V x f16
        self.assertAlmostEqual(per * 262144 / 1e9, 16.1, places=1)
        self.assertAlmostEqual(fix / 1e9, 0.05, places=2)


class DorySuitesTest(unittest.TestCase):
    def test_probe(self):
        p = q.SUITES["dory-probe"]
        self.assertTrue(p["priority"] and p["diagnostic"])
        self.assertIsNone(L.queue_category("dory-probe"))
        [(k, s, n)] = p["rows"]
        e = env(s)
        self.assertEqual((k, n), (ROW, 1))
        self.assertEqual(e["TASKS"].split(","), list(q.SABI_PROBE_TASKS))
        self.assertIn("--concurrency 1,4", e["LLAMA_PREBENCH_ARGS"])
        self.assertEqual(e["JOB_FLAVOR"], "rtx-pro-6000")
        self.assertTrue(env(p["env"])["TRACES_REPO"].startswith("OpenEvals/"))

    def test_first_attempts(self):
        self.assertEqual(q.DORY_SUITES, ("dory-deepswe-pi", "dory-tb21-pi", "ab-pi-dory"))
        for s in q.DORY_SUITES:
            self.assertEqual([k for k, _, _ in q.SUITES[s]["rows"]], [ROW], s)
            self.assertFalse(q.SUITES[s].get("priority"), s)
            self.assertEqual(L.queue_category(s), "nfg", s)
            self.assertEqual(env(q.SUITES[s]["env"])["AGENT"], "pi", s)
            self.assertTrue(env(q.SUITES[s]["env"])["TRACES_REPO"].startswith("OpenEvals/"), s)
        self.assertEqual([p for _, _, p in q.SUITES["dory-deepswe-pi"]["rows"]], [4])
        self.assertTrue(q.SUITES["dory-deepswe-pi"]["row_tasks"])
        self.assertIn("LLAMA_PREBENCH_ARGS", q.SUITES["dory-tb21-pi"]["rows"][0][1])
        self.assertEqual(env(q.SUITES["ab-pi-dory"]["rows"][0][1])["N_CONCURRENT"], "4")
        self.assertTrue(L.top30_exception("ab-pi-dory", ROW, []))
        self.assertIn(ROW, R.NFG_ROWS)

    def test_coverage(self):
        for a in (2, 3):
            for s in (f"rep{a}cov3-deepswe-pi", f"rep{a}cov3-tb21-pi", f"ab-pi-rep{a}cov3", f"rep{a}cov3-tb41-pi"):
                rows = {k: v for k, v, _ in q.SUITES[s]["rows"]}
                self.assertIn(ROW, rows, s)
                self.assertNotIn("PREBENCH", rows[ROW], s)
                self.assertTrue(L.top30_exception(s, ROW, []), s)
        self.assertIn(ROW, {k for k, _, _ in q.SUITES["cov3-tb41-pi"]["rows"]})
        self.assertIn(ROW, R.COV3_TB41_EARLY)
        self.assertIn(ROW, R.GPU_HOURS_APPROVED)
        self.assertFalse([key for key in q.DEFER_KEYS if ROW in key])


class DoryBoardsTest(unittest.TestCase):
    def test_gated(self):
        self.assertIn("dory-tb21-pi", runs.BOARDS["tb21"]["suites"])
        # DeepSWE set to 0 by the user (2027-01-01 ~16:40), so its DeepSWE row is complete by that rule: listed now (the TB 2.1
        # board filter keeps the TB 2.1 row off until dory-tb21-pi ends)
        self.assertEqual(runs.SUITE_ROWS["dory-tb21-pi"], {ROW})
        self.assertIn(ROW, runs.DEEPSWE_UNGRADED_AS_FAILED)
        self.assertIn("dory-deepswe-pi-{k}[n]", runs.DEEPSWE_ATTEMPT1)
        self.assertEqual(runs.first_attempt_runs("tb21", ROW, f"dory-tb21-pi-{ROW}")[:2],
                         [f"dory-tb21-pi-{ROW}", f"dory-tb21-pi-{ROW}-fix"])


if __name__ == "__main__":
    unittest.main()
