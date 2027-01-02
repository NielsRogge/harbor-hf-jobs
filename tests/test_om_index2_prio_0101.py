"""2027-01-01 ~11:30 (user): Omniscience on the ranked local rows om-index leaves out (om-index2, diagnostic, not in the index),
Cascade 3 / Dory 2 / Ora 3.5bpw ahead of the five Space-request rows (PRIO_0101_ROWS), and the 09:15 stop-list key folded."""
import re
import unittest

from scripts import queue_suites as q
from scripts.verify import logic as L, rules as R

OM2 = ("nemoflash-mxfp4", "nemoexl3-3p12", "nemoexl3-2p12", "muse15ora-1p9or")
PRIO_SUITES = ("rep2cov3-deepswe-pi", "rep3cov3-deepswe-pi", "rep2cov3-tb21-pi", "rep3cov3-tb21-pi", "ab-pi-rep2cov3",
               "ab-pi-rep3cov3", "cov3-tb41-pi", "rep2cov3-tb41-pi", "rep3cov3-tb41-pi")


def env(s):
    return dict(x.split("=", 1) for x in s.split())


class OmIndex2Test(unittest.TestCase):
    def test_rows_and_terms(self):
        c, om = q.SUITES["om-index2"], q.SUITES["om-index"]
        self.assertEqual([k for k, _, _ in c["rows"]], list(OM2))
        self.assertEqual(c["env"], om["env"])
        e = env(c["env"])
        self.assertEqual(e["BENCHMARK"], "omniscience")
        self.assertEqual(e["N_ATTEMPTS"], "3")
        self.assertEqual(e["JOB_TIMEOUT"], "24h")
        self.assertEqual(e["TRACES_REPO"], "OpenEvals/aa-omniscience-results")
        self.assertNotIn("AGENT", e)  # direct setup, no Pi
        self.assertTrue(c["diagnostic"] and not c["priority"])
        self.assertTrue(L.is_diagnostic("om-index2"))
        self.assertIsNone(L.queue_category("om-index2"))
        self.assertFalse(set(OM2) & {k for k, _, _ in om["rows"]})
        self.assertFalse(set(OM2) & {k for k, _, _ in q.SUITES["om-qwen4"]["rows"]})

    def test_row_settings(self):
        base = {k: env(s) for k, s, _ in q.models.rows(*OM2)}
        for k, s, p in q.SUITES["om-index2"]["rows"]:
            e, b = env(s), base[k]
            self.assertEqual(p, 1)
            if "GGUF_REPO" in b:  # nemoflash-mxfp4: its models.yaml flavor (h200x2), llama.cpp 12 x 81,920
                self.assertEqual((e["N_CONCURRENT"], e["LLAMA_CTX"], e["JOB_FLAVOR"]), ("12", "81920", "h200x2"))
                extra = {"LLAMA_CTX"}
            else:  # TabbyAPI EXL3: its models.yaml engine settings, one H200, 12 x TABBY_CTX 81,920
                self.assertIn("EXL3_MODEL", b)
                self.assertEqual((e["N_CONCURRENT"], e["TABBY_CTX"], e["JOB_FLAVOR"]), ("12", "81920", "h200"))
                self.assertEqual(b["JOB_FLAVOR"], "rtx-pro-6000")
                extra = {"TABBY_CTX"}
            self.assertEqual(set(e), set(b) | extra)
            self.assertEqual({x: v for x, v in e.items() if x not in ("N_CONCURRENT", "JOB_FLAVOR", *extra)},
                             {x: v for x, v in b.items() if x not in ("N_CONCURRENT", "JOB_FLAVOR")})
            ok = L.concurrency_verdict({**e, "BENCHMARK": "omniscience"}, None, f"om-index2__{k}")
            self.assertEqual(ok[0], L.PASS, ok)

    def test_om_index_unchanged(self):
        # no om-index row is EXL3, so the TabbyAPI branch of _om leaves its specs as they were
        for k, s, _ in q.SUITES["om-index"]["rows"]:
            self.assertNotIn("EXL3_MODEL=", s, k)
            self.assertNotIn("TABBY_CTX", s, k)
            self.assertEqual(re.findall(r"\bN_CONCURRENT=(\d+)", s), ["12" if "GGUF_REPO=" in s else "16"], k)

    def test_concurrency_rule(self):
        exl3 = {"BENCHMARK": "omniscience", "N_CONCURRENT": "12", "EXL3_MODEL": "x/y"}
        self.assertEqual(L.concurrency_verdict(exl3, None, "om-index2__nemoexl3-3p12")[0], L.PASS)
        self.assertEqual(L.concurrency_verdict(dict(exl3, N_CONCURRENT="16"), None, "om-index2__nemoexl3-3p12")[0], L.FAIL)
        self.assertEqual(L.concurrency_verdict(exl3, None, "om-qwen4__nemoexl3-3p12")[0], L.FAIL)
        self.assertEqual(R.OM_INDEX_SUITES[:2], ("om-index", "om-index2"))


class Prio0101Test(unittest.TestCase):
    def test_prio_rows_ahead_of_spr(self):
        self.assertEqual(q.PRIO_0101_ROWS, ("cascade3-lfq4kxl", "dory2-4b-bf16-loop4", "qwen4ora-3p5"))
        both = [s for s, c in q.SUITES.items() if {k for k, _, _ in c.get("rows", [])} >= {*q.PRIO_0101_ROWS, *q.SPR_ROWS}]
        self.assertEqual(sorted(both), sorted(PRIO_SUITES))
        for s in PRIO_SUITES:
            ks = [k for k, _, _ in q.SUITES[s]["rows"]]
            self.assertEqual([k for k in ks if k in q.PRIO_0101_ROWS + q.SPR_ROWS], [*q.PRIO_0101_ROWS, *q.SPR_ROWS], s)
            self.assertEqual(len(ks), len(set(ks)), s)

    def test_others_keep_their_place(self):
        rows = [(k, "", 1) for k in ("a", "ornith15-q4km", "b", "cascade3-lfq4kxl", "bonsai25-q20", "qwen4ora-3p5", "c")]
        self.assertEqual([r[0] for r in q._prio_first(rows, q.PRIO_0101_ROWS, q.SPR_ROWS)],
                         ["a", "cascade3-lfq4kxl", "qwen4ora-3p5", "ornith15-q4km", "b", "bonsai25-q20", "c"])
        only = [(k, "", 1) for k in ("a", "cascade3-lfq4kxl")]
        self.assertIs(q._prio_first(only, q.PRIO_0101_ROWS, q.SPR_ROWS), only)

    def test_attempt1_suites_before_spr_pending_tiers(self):
        rank = {n: i for i, (n, _) in enumerate(R.QUEUE_ORDER)}
        for s in ("c3g-deepswe-pi", "c3g-tb21-pi", "ab-pi-c3g", "dory-deepswe-pi", "dory-tb21-pi", "ab-pi-dory",
                  "o35-deepswe-pi", "o35-tb21-pi", "ab-pi-o35"):
            self.assertEqual(L.queue_category(s), "nfg", s)
            self.assertLess(rank["nfg"], rank["cov3a"])


class Fold0101Test(unittest.TestCase):
    def test_nanb_tb41_attempt2_folded(self):
        self.assertIn("rep2cov3-tb41-pi__nanb43-bf16v", q.OFF_KEYS)
        self.assertNotIn("rep3cov3-tb41-pi__nanb43-bf16v", q.OFF_KEYS)


if __name__ == "__main__":
    unittest.main()
