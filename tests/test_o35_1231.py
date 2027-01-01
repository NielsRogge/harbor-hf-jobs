"""Ora's Qwen4-35B-A3B 3.5bpw GGUF back on (user, 2026-12-31 ~17:45: "Skip the forks and uncensored, add Ora 3.5bpw only"):
row qwen4ora-3p5 pinned to the v2 file, served as the ranked Ora 2.6bpw row, its probe, suites (tier "nfg" after the dory suites,
cov3a / cov3b), the other 2026-12-28 request rows still off, verify rules and the boards' gating."""
import unittest

from harbor_hf import models, reasoning_effort as re_
from scripts import queue_suites as q
from scripts.build_leaderboard import runs
from scripts.verify import logic as L, rules as R

ROW, REV = "qwen4ora-3p5", "fda3c7a71e2b4539cee8cc3146a722965e707c29"
RANKED = "qwen4ora-2p6-xhigh"


def env(s):
    return {k: v.replace("|", " ") for k, v in (x.split("=", 1) for x in s.split())}


class O35RowTest(unittest.TestCase):
    def test_row(self):
        e = models.load()[ROW]["env"]
        self.assertEqual((e["GGUF_REPO"], e["GGUF_QUANT"], e["GGUF_REVISION"]),
                         ("oracomputing/Qwen4-35B-A3B-Ora-GGUF", "Ora-3.5bpw", REV))  # v2 (Ora replaced v1 on 12-31)
        self.assertEqual((e["REASONING_EFFORT"], e["REASONING_HISTORY"], e["JOB_FLAVOR"], str(e["N_CONCURRENT"])),
                         (re_.top("Qwen4-35B-A3B"), "keep", "rtx-pro-6000", "4"))
        self.assertEqual(R.TOP_EFFORT.get("Qwen4-35B-A3B", e["REASONING_EFFORT"]), e["REASONING_EFFORT"])
        ranked = models.load()[RANKED]["env"]
        for k in ("GGUF_REPO", "JOB_FLAVOR", "REASONING_EFFORT", "LLAMA_BUILD_REPO", "LLAMA_BUILD_FILE", "LLAMA_SAMPLING",
                  "LLAMA_ARGS", "LLAMA_CHAT_TEMPLATE", "GGUF_NGRAM", "GGUF_DRAFT"):
            self.assertEqual(e.get(k), ranked.get(k), k)  # served as the ranked 2.6bpw row
        self.assertIn(ROW, R.SAMPLING_CHECKED)
        self.assertTrue(L.sampling_known(e, e, ROW))
        self.assertEqual(L.engine_findings(ROW, e, e), [])
        self.assertFalse([p for p in R.OFF_ROWS if __import__("re").search(p, ROW)])


class O35SuitesTest(unittest.TestCase):
    def test_back_on_alone(self):
        self.assertEqual(q.RQ_1228_BACK, (ROW,))
        self.assertEqual(q.O35_ROWS, (ROW,))
        self.assertFalse([k for k in q.OFF_KEYS if ROW in k])
        for s in ("rq-tb21-pi", "rq-deepswe-pi"):
            self.assertNotIn(ROW, [k for k, _, _ in q.SUITES[s]["rows"]], s)
        for r in q.RQ_1228:
            if r != ROW:
                self.assertIn(f"rq-tb21-pi__{r}", q.OFF_KEYS, r)

    def test_probe(self):
        p = q.SUITES["o35-probe"]
        self.assertTrue(p["priority"] and p["diagnostic"])
        self.assertIsNone(L.queue_category("o35-probe"))
        [(k, s, n)] = p["rows"]
        e = env(s)
        self.assertEqual((k, n), (ROW, 1))
        self.assertEqual(e["TASKS"].split(","), list(q.SABI_PROBE_TASKS))
        self.assertIn("--concurrency 1,4", e["LLAMA_PREBENCH_ARGS"])
        self.assertEqual((e["JOB_FLAVOR"], e["GGUF_REVISION"]), ("rtx-pro-6000", REV))
        self.assertTrue(env(p["env"])["TRACES_REPO"].startswith("OpenEvals/"))

    def test_first_attempts(self):
        self.assertEqual(q.O35_SUITES, ("o35-deepswe-pi", "o35-tb21-pi", "ab-pi-o35"))
        for s in q.O35_SUITES:
            self.assertEqual([k for k, _, _ in q.SUITES[s]["rows"]], [ROW], s)
            self.assertFalse(q.SUITES[s].get("priority"), s)
            self.assertEqual(L.queue_category(s), "nfg", s)
            self.assertEqual(env(q.SUITES[s]["env"])["AGENT"], "pi", s)
            self.assertTrue(env(q.SUITES[s]["env"])["TRACES_REPO"].startswith("OpenEvals/"), s)
        self.assertEqual([p for _, _, p in q.SUITES["o35-deepswe-pi"]["rows"]], [4])
        self.assertTrue(q.SUITES["o35-deepswe-pi"]["row_tasks"])
        self.assertIn("LLAMA_PREBENCH_ARGS", q.SUITES["o35-tb21-pi"]["rows"][0][1])
        self.assertEqual(env(q.SUITES["ab-pi-o35"]["rows"][0][1])["N_CONCURRENT"], "4")
        self.assertTrue(L.top30_exception("ab-pi-o35", ROW, []))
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


class O35BoardsTest(unittest.TestCase):
    def test_gated(self):
        self.assertIn("o35-tb21-pi", runs.BOARDS["tb21"]["suites"])
        self.assertEqual(runs.SUITE_ROWS["o35-tb21-pi"], {"qwen4ora-3p5"})  # DeepSWE row 2027-01-01 21:38
        self.assertIn("o35-deepswe-pi-{k}[n]", runs.DEEPSWE_ATTEMPT1)
        self.assertEqual(runs.first_attempt_runs("tb21", ROW, f"o35-tb21-pi-{ROW}")[:2],
                         [f"o35-tb21-pi-{ROW}", f"o35-tb21-pi-{ROW}-fix"])


if __name__ == "__main__":
    unittest.main()
