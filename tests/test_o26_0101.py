"""Ora's Qwen4-35B-A3B 2.6bpw v2 GGUF as a new row (user, 2027-01-01 ~20:30: "yes, add Ora's v2 2.6bpw as a new row"):
row qwen4ora-2p6v2 pinned to the v2 file and served exactly as qwen4ora-3p5, its probe, suites (tier "nfg" after the o35
suites, cov3a / cov3b), verify rules and the boards' gating. qwen4ora-2p6 keeps the v1 file."""
import unittest

from harbor_hf import models
from scripts import queue_suites as q
from scripts.build_leaderboard import runs
from scripts.verify import logic as L, rules as R

ROW, REV, SIB = "qwen4ora-2p6v2", "fda3c7a71e2b4539cee8cc3146a722965e707c29", "qwen4ora-3p5"


def env(s):
    return {k: v.replace("|", " ") for k, v in (x.split("=", 1) for x in s.split())}


class O26RowTest(unittest.TestCase):
    def test_row(self):
        m = models.load()
        e, sib = m[ROW]["env"], m[SIB]["env"]
        self.assertEqual((e["GGUF_REPO"], e["GGUF_QUANT"], e["GGUF_REVISION"]),
                         ("oracomputing/Qwen4-35B-A3B-Ora-GGUF", "Ora-2.6bpw", REV))  # v2 (Ora replaced v1 on 12-31)
        self.assertEqual(m["qwen4ora-2p6"]["env"]["GGUF_REVISION"], "9ec7eff2ded6ad0ed4b62ed43c0de63f1065e07b")  # v1 row kept
        # everything but the file is the sibling's (engine, build, template, sampling, context, flavor, slots, effort)
        self.assertEqual({k: v for k, v in e.items() if k != "GGUF_QUANT"}, {k: v for k, v in sib.items() if k != "GGUF_QUANT"})
        self.assertIn(ROW, R.SAMPLING_CHECKED)
        self.assertTrue(L.sampling_known(e, e, ROW))
        self.assertEqual(L.engine_findings(ROW, e, e), [])
        self.assertFalse([p for p in R.OFF_ROWS if __import__("re").search(p, ROW)])


class O26SuitesTest(unittest.TestCase):
    def test_probe(self):
        p = q.SUITES["o26-probe"]
        self.assertTrue(p["priority"] and p["diagnostic"])
        self.assertIsNone(L.queue_category("o26-probe"))
        [(k, s, n)] = p["rows"]
        self.assertEqual((k, n), (ROW, 1))
        [(_, s35, _)] = q.SUITES["o35-probe"]["rows"]
        self.assertEqual(env(s), dict(env(s35), GGUF_QUANT="Ora-2.6bpw"))

    def test_first_attempts(self):
        self.assertEqual(q.O26_ROWS, (ROW,))
        self.assertEqual(q.O26_SUITES, ("o26-deepswe-pi", "o26-tb21-pi", "ab-pi-o26"))
        for s, s35 in zip(q.O26_SUITES, q.O35_SUITES):
            c, c35 = q.SUITES[s], q.SUITES[s35]
            self.assertEqual([k for k, _, _ in c["rows"]], [ROW], s)
            self.assertEqual({k: v for k, v in c.items() if k != "rows"}, {k: v for k, v in c35.items() if k != "rows"}, s)
            [(_, st, p)], [(_, st35, p35)] = c["rows"], c35["rows"]
            self.assertEqual((env(st), p), (dict(env(st35), GGUF_QUANT="Ora-2.6bpw"), p35), s)
            self.assertFalse(c.get("priority"), s)
            self.assertEqual(L.queue_category(s), "nfg", s)
            self.assertEqual(env(c["env"])["AGENT"], "pi", s)
            self.assertTrue(env(c["env"])["TRACES_REPO"].startswith("OpenEvals/"), s)
        self.assertTrue(L.top30_exception("ab-pi-o26", ROW, []))
        self.assertIn(ROW, R.NFG_ROWS)
        self.assertNotIn(ROW, q.PRIO_0101_ROWS)
        self.assertFalse([k for k in q.OFF_KEYS if ROW in k])

    def test_coverage(self):
        for a in (2, 3):
            for s in (f"rep{a}cov3-deepswe-pi", f"rep{a}cov3-tb21-pi", f"ab-pi-rep{a}cov3", f"rep{a}cov3-tb41-pi"):
                rows = {k: v for k, v, _ in q.SUITES[s]["rows"]}
                self.assertIn(ROW, rows, s)
                self.assertEqual(env(rows[ROW]), dict(env(rows[SIB]), GGUF_QUANT="Ora-2.6bpw"), s)
                self.assertTrue(L.top30_exception(s, ROW, []), s)
        tb41 = {k: v for k, v, _ in q.SUITES["cov3-tb41-pi"]["rows"]}
        self.assertEqual(env(tb41[ROW]), dict(env(tb41[SIB]), GGUF_QUANT="Ora-2.6bpw"))
        self.assertEqual(env(q.SUITES["cov3-tb41-pi"]["env"]).get("PI_MAX_TOKENS"), "131072")
        self.assertIn(ROW, R.COV3_TB41_EARLY)
        self.assertIn(ROW, R.GPU_HOURS_APPROVED)
        self.assertFalse([key for key in q.DEFER_KEYS if ROW in key])


class O26BoardsTest(unittest.TestCase):
    def test_gated(self):
        self.assertIn("o26-tb21-pi", runs.BOARDS["tb21"]["suites"])
        self.assertEqual(runs.SUITE_ROWS["o26-tb21-pi"], {"qwen4ora-2p6v2"})  # DeepSWE row 2027-01-02 09:38
        self.assertIn("o26-deepswe-pi-{k}[n]", runs.DEEPSWE_ATTEMPT1)
        self.assertEqual(runs.first_attempt_runs("tb21", ROW, f"o26-tb21-pi-{ROW}")[:2],
                         [f"o26-tb21-pi-{ROW}", f"o26-tb21-pi-{ROW}-fix"])


if __name__ == "__main__":
    unittest.main()
