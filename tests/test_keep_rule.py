"""The keep rule (harbor_hf/keep_rule.py, docs/LEADERBOARD_RULES.md section 4; user 2026-12-30 ~14:00 / ~14:52) and its first batch."""
import random
import unittest

from harbor_hf import keep_rule as K

BENCH = {"deep-swe": 113, "terminal-bench-2-1": 88, "automationbench": 300}


def _row(key, base, p, attempts=3, seed=0):
    """A row whose tasks pass with probability p on every benchmark (same draws for the same seed: paired)."""
    rng = random.Random(seed)
    rewards = {b: {f"{b}-{i}": [1.0 if rng.random() < p else 0.0] for i in range(n)} for b, n in BENCH.items()}
    idx = sum(100 * sum(v[0] for v in r.values()) / len(r) for r in rewards.values()) / 3
    row = {"key": key, "model": key, "base_model": base, "index": round(idx, 2), "unscored": "drop", "status": "official",
           "deepswe_model": key, "deepswe_attempts": attempts, "tb21_attempts": attempts, "ab_attempts": attempts}
    return row, rewards


def _case(*specs):
    rows, outcomes, results = [], {}, {"rows": []}
    for key, base, p, gb, *rest in specs:
        r, o = _row(key, base, p, *rest)
        rows.append(r)
        outcomes[key] = o
        results["rows"].append({"model": key, "file_gb": gb, "engine": "llama.cpp"})
    rows.sort(key=lambda r: -r["index"])
    for i, r in enumerate(rows, 1):
        r["rank"] = i
    return {"rows": rows}, outcomes, results


class KeepRuleTest(unittest.TestCase):
    def run_rule(self, *specs):
        return K.candidates(*_case(*specs), draws=2000)

    def test_larger_tied_quant_is_a_candidate(self):
        out = self.run_rule(("m-q8", "M", 0.60, 30.0, 3, 1), ("m-q4", "M", 0.60, 16.0, 3, 1))
        self.assertEqual(list(out["candidates"]), ["m-q8"])
        self.assertIn("m-q4", out["candidates"]["m-q8"][0])

    def test_significantly_better_larger_quant_is_kept(self):
        out = self.run_rule(("m-q8", "M", 0.80, 30.0, 3, 1), ("m-q2", "M", 0.30, 10.0, 3, 2))
        self.assertEqual(out["candidates"], {})

    def test_only_kept_rows_count(self):
        # q8 is tied with q6 only; q6 is itself tied with q4, so q8 is judged against q4 too (fixed point over the kept set)
        out = self.run_rule(("m-q8", "M", 0.62, 30.0, 3, 1), ("m-q6", "M", 0.62, 22.0, 3, 1), ("m-q4", "M", 0.62, 16.0, 3, 1))
        self.assertEqual(set(out["candidates"]), {"m-q8", "m-q6"})

    def test_same_size_more_attempts_counts_as_smaller(self):
        out = self.run_rule(("m-a", "M", 0.6, 20.0, 1, 1), ("m-b", "M", 0.6, 20.5, 3, 1))
        self.assertEqual(list(out["candidates"]), ["m-a"])

    def test_exceptions_are_flagged_not_dropped(self):
        out = self.run_rule(("dsf-q2kxl-max", "D", 0.7, 300.0, 3, 1), ("dsf-iq1s-max", "D", 0.7, 230.0, 3, 1))
        self.assertEqual(out["candidates"], {})
        self.assertIn("dsf-q2kxl-max", out["flagged"])
        self.assertIn("launch condition (b)", out["flagged"]["dsf-q2kxl-max"][0])

    def test_both_nemochonk_rows_kept(self):
        # user 2027-01-01: "keep both NemoChonk rows"; whichever has more attempts, the other is flagged, not a candidate
        for a, b in ((1, 3), (3, 1)):
            out = self.run_rule(("nemoexl3-2p12", "N", 0.7, 28.28, a, 1), ("nemogsq-iq2xxs-max", "N", 0.7, 28.14, b, 1))
            self.assertEqual(out["candidates"], {})
            self.assertEqual(len(out["flagged"]), 1)

    def test_both_muse_rows_kept(self):
        # user 2026-12-31: "Keep both keep-rule rows", raised against the smaller Ora 1.9bpw-OR
        out = self.run_rule(("muse15ora-1p9or", "Muse", 0.6, 6.94, 1, 1), ("muse15ora-2p5v2", "Muse", 0.6, 8.88, 3, 1),
                            ("muse15ac-gsqiq2xxss", "Muse", 0.4, 7.95, 3, 2))
        self.assertEqual(out["candidates"], {})
        self.assertEqual(set(out["flagged"]), {"muse15ora-2p5v2", "muse15ac-gsqiq2xxss"})

    def test_api_rows_never_compared(self):
        out = self.run_rule(("api-m", "M", 0.6, None, 3, 1), ("m-q4", "M", 0.6, 16.0, 3, 1))
        self.assertEqual(out["candidates"], {})

    def test_finetune_clause(self):
        # a fine-tune no better than a no-larger base quant is a candidate; a smaller one is kept (memory frontier)
        out = self.run_rule(("m-q4", "Muse", 0.6, 9.0, 3, 1), ("muse15ac-x", "Muse", 0.5, 8.7, 3, 3),
                            ("muse15ac-small", "Muse", 0.3, 7.9, 3, 4))
        self.assertIn("muse15ac-x", out["candidates"])
        self.assertNotIn("muse15ac-small", out["candidates"])
        self.assertTrue(out["candidates"]["muse15ac-x"][0].startswith("fine-tune"))

    def test_sentence_and_hidden_vs(self):
        from scripts.build_leaderboard import hidden
        vs = {"key": "s", "row": "M Q4", "gb": 13.44, "own_gb": 19.19, "diff": 0.8, "ci_low": -1.6, "ci_high": 3.1,
              "benchmarks": ["DeepSWE", "TB 2.1", "AutomationBench"], "worse_on": ["AutomationBench"], "finetune": False}
        self.assertEqual(K.sentence(vs), "Not better than M Q4 (13.4 GB vs 19.2 GB): index +0.8 points [95% CI -1.6, +3.1]; "
                                         "significantly worse on AutomationBench.")
        w = dict(vs, diff=-5.0, ci_low=-9.8, ci_high=-0.2, benchmarks=["DeepSWE", "TB 2.1"], worse_on=[])
        self.assertEqual(K.sentence(w), "Worse than M Q4 (13.4 GB vs 19.2 GB): DeepSWE + TB 2.1 mean -5.0 points [95% CI -9.8, -0.2].")
        self.assertEqual(hidden.label(K.sentence(w) + " Left out of index v0.3: x"), "worse than a smaller quant")
        # apply() puts hidden_vs next to hidden_reason; unhide() takes it off again
        data = {"rows": [{"model": "a", "key": "muse15-q5km", "rank": 1}, {"model": "b", "key": "tcap-nvfp4", "rank": 2}]}
        hidden.apply("tb21", data, lambda r: r["key"])
        by = {r["key"]: r for r in data["hidden_rows"]}
        self.assertEqual(by["muse15-q5km"]["hidden_vs"]["key"], hidden.evidence()["muse15-q5km"]["key"])
        self.assertEqual(by["muse15-q5km"]["hidden_level"], "filter")
        self.assertNotIn("hidden_vs", by["tcap-nvfp4"])   # an effort twin keeps its twin text
        hidden.unhide(data)
        self.assertFalse([r for r in data["rows"] if "hidden_vs" in r])
        # the evidence file holds no task names, only aggregates
        for k, v in hidden.evidence().items():
            self.assertEqual(set(v), {"key", "row", "gb", "own_gb", "diff", "ci_low", "ci_high", "benchmarks", "worse_on",
                                      "finetune"}, k)

    def test_finetunes_are_their_own_group(self):
        self.assertEqual(K.finetune("swift-fp8-xhigh"), "Qwen4 Swift")
        self.assertIsNone(K.finetune("qwen4ud35-q4kxl"))
        self.assertEqual(K.exception("api-glm54"), "API row")
        self.assertTrue(K.exception("gemma4-q4kxl"))

    def test_first_batch_applied(self):
        # user 2026-12-30 ~13:55 / ~14:52: the seven rows are off the queue and out of v0.3, labelled on the boards
        from scripts import build_index_json as bij
        from scripts import queue_suites as q
        from scripts.build_leaderboard import hidden
        self.assertEqual(set(q.KEEP_1230_ROWS), {"nemo-mxfp4-max", "muse15-q5km", "muse15gsq-iq2xs", "qwen4-piad-q8",
                                                 "muse15ac-iq2xxsrm", "swift-fp8-xhigh", "tcap-nvfp4-xhigh"})
        off = bij.v03_off_rows()
        reasons = hidden.reasons("tb21")
        for k in q.KEEP_1230_ROWS:
            self.assertIn(k, q.TIED_1228_ROWS)
            self.assertIn("dropped from v0.3", off[k])
            self.assertEqual(hidden.level(k, "tb21"), hidden.FILTER)
            # the evidence sentence (keep_evidence.json, written by harbor_hf.keep_rule --evidence-out) leads the reason
            vs = hidden.evidence()[k]
            self.assertTrue(reasons[k].startswith(K.sentence(vs)), k)
            want = "worse than a smaller quant" if vs["ci_high"] < 0 else "tied with a smaller quant"
            self.assertEqual(hidden.label(reasons[k]), want, k)
        # nemo-q4-gt-max and muse15ora-2p5 left the kept set 2026-12-31 ~08:20 (DROP_1231_ROWS)
        for kept in ("nemogsq-iq2xxs-max", "muse15gsq-iq3s", "muse15ora-2p5v2", "muse15meta-nvfp4", "muse15ac-gsqiq2xxss", "nvfp4",
                     "qwen4ud35-q4kxl", "dsf-q2kxl-max", "hy41acu-adq5q4", "puli15"):
            self.assertNotIn(kept, q.TIED_1228_ROWS)
            self.assertNotIn(kept, off)
        self.assertEqual(hidden.TWIN_KEEP, frozenset())
        # lower-effort twins follow (tcap-nvfp4 is not in EFFORT_BASE)
        for twin in ("swift-fp8", "tcap-nvfp4", "qwen4-piad-q8-xhigh"):
            self.assertTrue(reasons[twin].startswith("effort twin of"), twin)
        self.assertEqual(q.TIED_1228_RELEASED, ())


if __name__ == "__main__":
    unittest.main()


class LowerEffortTest(unittest.TestCase):
    """hidden.lower_effort: the top-effort rule on every board (user 2026-12-30 ~09:50; coordinator ~15:05)."""

    def test_lower_effort_twins(self):
        from scripts.build_leaderboard import hidden as H
        shown = {"api-qwen4": {"tb21_score": 50.0}, "api-qwen4-xhigh": {"tb21_score": 55.0},
                 "api-qwen4-xhigh2": {"tb21_score": 60.0}, "dsf-q2kxl": {"tb21_score": 40.0}, "dsf-q2kxl-max": {"tb21_score": None}}
        out = H.lower_effort(shown)
        self.assertEqual(set(out), {"api-qwen4", "api-qwen4-xhigh"})      # dsf-q2kxl-max has no score here: high stays
        self.assertEqual(H.label(out["api-qwen4"]), "lower effort (ranked at xhigh)")
        self.assertEqual(H.level("api-qwen4"), H.FILTER)
        # only the lower rows have a score: the best of them stays shown
        self.assertEqual(set(H.lower_effort({"api-qwen4": {"tb41_score": 1.0}, "api-qwen4-xhigh": {"tb41_score": 2.0},
                                             "api-qwen4-xhigh2": {}})), {"api-qwen4"})


class LowerEffortIndexLinkTest(unittest.TestCase):
    """A lower-effort DeepSWE / speed row stays shown while the index shows it (the page builds index rows on DeepSWE rows)."""

    def test_keep(self):
        from scripts.build_leaderboard import hidden as H
        shown = {"dsf-iq1s": {"pass_rate": 70.0}, "dsf-iq1s-max": {"pass_rate": 75.0}}
        self.assertEqual(set(H.lower_effort(shown)), {"dsf-iq1s"})
        self.assertEqual(H.lower_effort(shown, {"dsf-iq1s"}), {})
        d = {"rows": [{"model": "a", "pass_rate": 70.0}, {"model": "b", "pass_rate": 75.0}]}
        keys = {"a": "dsf-iq1s", "b": "dsf-iq1s-max"}
        H.apply("deepswe", d, lambda r: keys[r["model"]], index_keys={"dsf-iq1s"})
        self.assertEqual([r["model"] for r in d["rows"]], ["a", "b"])
        H.apply("tb21", d, lambda r: keys[r["model"]], index_keys={"dsf-iq1s"})   # not index-linked: hidden
        self.assertEqual([r["model"] for r in d["hidden_rows"]], ["a"])
