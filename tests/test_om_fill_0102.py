"""2027-01-02 ~12:45 (user): AA-Omniscience, 3 attempts, on the 8 ranked rows without a score (om-index3) and 4 hidden rows
(om-hidden), on om-index's terms. Diagnostic: off every board and out of the index."""
import unittest

from harbor_hf import models, reasoning_effort as RE
from scripts import queue_suites as q
from scripts.verify import logic as L, rules as R

A = ("glm53f-q2kxl", "cascade3-lfq4kxl", "dory2-4b-bf16-loop4", "qwen4ora-3p5", "ornith15-q4km", "minicpm5-q4km",
     "sparkx26-q4km", "ling3t-q6k")
B = ("nemo-q4-gt-max", "muse15ora-3p1", "muse15gsq-iq3xxs", "dsf-iq2xxs-max")


def env(s):
    return dict(x.split("=", 1) for x in s.split())


class OmFillTest(unittest.TestCase):
    def test_rows_and_terms(self):
        om = q.SUITES["om-index"]
        for name, keys in (("om-index3", A), ("om-hidden", B)):
            c = q.SUITES[name]
            self.assertEqual([k for k, _, _ in c["rows"]], list(keys))
            self.assertEqual(c["env"], om["env"])
            e = env(c["env"])
            self.assertEqual((e["BENCHMARK"], e["N_ATTEMPTS"], e["JOB_TIMEOUT"], e["TRACES_REPO"]),
                             ("omniscience", "3", "24h", "OpenEvals/aa-omniscience-results"))
            self.assertNotIn("AGENT", e)  # direct setup, no Pi
            self.assertTrue(c["diagnostic"] and not c["priority"])
            self.assertTrue(L.is_diagnostic(name))
            self.assertIsNone(L.queue_category(name))
        done = {k for s in ("om-qwen4", "om-index", "om-index2") for k, _, _ in q.SUITES[s]["rows"]}
        self.assertFalse(done & {*A, *B})

    def test_row_settings(self):
        base = {k: env(s) for k, s, _ in models.rows(*A, *B)}
        for name in ("om-index3", "om-hidden"):
            for k, s, p in q.SUITES[name]["rows"]:
                e, b = env(s), base[k]
                self.assertEqual(p, 1)
                self.assertIn("GGUF_REPO", b)
                self.assertNotIn("nvfp4", k)
                # 12 x 81,920 on every row; all on H200 (dsf-iq2xxs-max keeps its two GPUs)
                want = "h200x2" if k == "dsf-iq2xxs-max" else "h200"
                self.assertEqual((e["N_CONCURRENT"], e["LLAMA_CTX"], e["JOB_FLAVOR"]), ("12", "81920", want), k)
                self.assertEqual(s.count("LLAMA_CTX="), 1, k)
                # engine, build, revision, template, sampling: the board row's
                for x in R.ENGINE_KEYS + ("LLAMA_ARGS", "INTERLEAVED_THINKING", "GGUF_SUBDIR"):
                    if x != "REASONING_EFFORT":
                        self.assertEqual(e.get(x), b.get(x), (k, x))
                self.assertEqual(set(e) - set(b), ({"LLAMA_CTX"} | ({"REASONING_EFFORT"} if k in q.OM_FILL_EFFORT else set())) - set(b), k)
                # top effort where the model has one, explicit
                bm = models.board(k)["base_model"]
                top = RE.LEVELS.get(bm, {}).get("top")
                self.assertEqual(e.get("REASONING_EFFORT"), top, k)
                if top:
                    self.assertEqual(top, R.TOP_EFFORT[bm])
                ok = L.concurrency_verdict(dict(e, BENCHMARK="omniscience"), models.load()[k]["env"], f"{name}__{k}")
                self.assertEqual(ok[0], L.PASS, (k, ok))
                self.assertEqual([f for f in L.engine_findings(k, q.parse_settings(s), models.load()[k]["env"]) if f[0] == L.FAIL], [], k)

    def test_dsf_at_max(self):
        e = env(dict((k, s) for k, s, _ in q.SUITES["om-hidden"]["rows"])["dsf-iq2xxs-max"])
        d = env(models.rows("dsf-iq2xxs")[0][1])
        self.assertEqual(e["REASONING_EFFORT"], "max")
        self.assertEqual({x: v for x, v in e.items() if x not in ("REASONING_EFFORT", "N_CONCURRENT", "LLAMA_CTX")},
                         {x: v for x, v in d.items() if x != "N_CONCURRENT"})

    def test_ling_ctx_rule(self):
        e = env(models.rows("ling3t-q6k")[0][1])
        fails = lambda v: [f for f in L.engine_findings("ling3t-q6k", dict(e, LLAMA_CTX=v), e) if f[0] == L.FAIL]  # noqa: E731
        self.assertEqual(fails("131072"), [])
        self.assertEqual(fails("81920"), [])
        self.assertTrue(fails("262144"))
        self.assertTrue([f for f in L.engine_findings("ling3t-q6k", {k: v for k, v in e.items() if k != "LLAMA_CTX"}, e)
                         if f[0] == L.FAIL])

    def test_concurrency_rule(self):
        self.assertEqual(R.OM_INDEX_SUITES, ("om-index", "om-index2", "om-index3", "om-hidden"))
        self.assertEqual((q.OM_INDEX3_ROWS, q.OM_HIDDEN_ROWS), (A, B))
        g = {"BENCHMARK": "omniscience", "N_CONCURRENT": "12", "GGUF_REPO": "x/y"}
        self.assertEqual(L.concurrency_verdict(g, None, "om-hidden__muse15ora-3p1")[0], L.PASS)
        self.assertEqual(L.concurrency_verdict(g, None, "om-qwen4__muse15ora-3p1")[0], L.FAIL)


if __name__ == "__main__":
    unittest.main()
