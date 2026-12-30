"""2026-12-30 ~07:45 UTC (user: "Yes to all"): nemo-mxfp4-max gets attempts 2 and 3 on DeepSWE (parts 1-4), TB 2.1 and
AutomationBench (queue_suites.TIED_1228_RELEASED); hy41acu-adq5q4 gets AutomationBench attempts 2 and 3 (AB_REP_1230_ROWS)."""
import unittest

from scripts import queue_suites as q
from scripts.verify import logic as L

MXFP4 = {f"rep{a}top-deepswe-pi__nemo-mxfp4-max-{i}" for a in (2, 3) for i in range(1, 5)} | {
    f"rep{a}top-tb21-pi__nemo-mxfp4-max" for a in (2, 3)} | {f"ab-pi-rep{a}__nemo-mxfp4-max" for a in (2, 3)}
HY = {f"ab-pi-rep{a}__hy41acu-adq5q4" for a in (2, 3)}


class Mxfp4RepTest(unittest.TestCase):
    def test_released_and_on(self):
        self.assertEqual(set(q.TIED_1228_RELEASED), MXFP4)
        for k in MXFP4:
            self.assertNotIn(k, q.TIED_1228, k)
            # 2026-12-30 ~08:30: its AutomationBench attempts run per domain (ab-pi-rep<n>-split; tests/test_ab_domain_split.py)
            if k.startswith("ab-pi-rep"):
                self.assertIn(k, q.AB_SPLIT_OFF, k)
                continue
            self.assertNotIn(k, q.OFF_KEYS, k)
            suite, _, spec = k.partition("__")
            row = spec.rsplit("-", 1)[0] if "deepswe" in suite else spec
            self.assertIn(row, [r[0] for r in q.SUITES[suite]["rows"]], k)
        # its base stays tied; the row itself stays ranked in v0.3
        from scripts import build_index_json as bij
        self.assertIn("nemo-mxfp4", q.TIED_1228_ROWS)
        self.assertNotIn("nemo-mxfp4-max", q.TIED_1228_ROWS)
        self.assertNotIn("nemo-mxfp4-max", bij.v03_off_rows())
        # no other tied row's work comes back
        self.assertIn("ab-pi-rep2__nemo-q8-gt-max", q.TIED_1228)
        self.assertIn("rep2top-tb21-pi__nemo-q8-gt-max", q.TIED_1228)

    def test_tiers(self):
        cats = {k: L.queue_category(k.partition("__")[0]) for k in MXFP4 | HY}
        for k, c in cats.items():
            if k.startswith("ab-pi-rep2"):
                self.assertEqual(c, "ab-rep2", k)
            elif k.startswith("ab-pi-rep3"):
                self.assertEqual(c, "ab-rep3", k)
            else:
                self.assertEqual(c, "index-repeats", k)

    def test_same_spec_as_attempt_1(self):
        # DeepSWE / TB 2.1: the rep*top rows share the spec of nemo-q4-gt-max's repeats (H200, max, same N_CONCURRENT)
        for suite in ("rep2top-deepswe-pi", "rep3top-deepswe-pi", "rep2top-tb21-pi", "rep3top-tb21-pi"):
            rows = {k: s for k, s, _ in q.SUITES[suite]["rows"]}
            sm, s4 = q.parse_settings(rows["nemo-mxfp4-max"]), q.parse_settings(rows["nemo-q4-gt-max"])
            self.assertEqual(sm["JOB_FLAVOR"], s4["JOB_FLAVOR"])
            self.assertEqual(sm.get("N_CONCURRENT"), s4.get("N_CONCURRENT"))
            self.assertEqual(sm.get("REASONING_EFFORT"), "max")
            self.assertFalse(q.SUITES[suite].get("priority"))
        # AutomationBench: hy41acu's attempts 2/3 use its ab-pi-rest (attempt 1) row unchanged
        rest = {k: (s, p) for k, s, p in q.SUITES["ab-pi-rest"]["rows"]}
        for suite in ("ab-pi-rep2", "ab-pi-rep3"):
            rows = {k: (s, p) for k, s, p in q.SUITES[suite]["rows"]}
            self.assertEqual(rows["hy41acu-adq5q4"], rest["hy41acu-adq5q4"])
            self.assertEqual(q.SUITES[suite]["env"], q.SUITES["ab-pi-rest"]["env"])
            self.assertFalse(q.SUITES[suite].get("priority"))
        for k in HY:  # 2026-12-30 ~08:30: off here, run per domain as ab-pi-rep<n>-split (tests/test_ab_domain_split.py)
            self.assertIn(k, q.AB_SPLIT_OFF, k)
        # the ab-pi-rep3 fix suite: dsfgsq-iq1m-max, sabi15-q8's job-log fix runs (tests/test_ab_from_log.py), and dsf-iq1s-max
        # (2026-12-30 ~08:30, tests/test_ab_domain_split.py)
        self.assertEqual([r[0] for r in q.SUITES["ab-pi-rep3-fix"]["rows"]], ["dsfgsq-iq1m-max", "sabi15-q8", "dsf-iq1s-max"])

    def test_verify_excepts_hy41acu(self):
        ranked = [f"r{i}" for i in range(31)] + ["hy41acu-adq5q4"]  # #32 on the live v0.2 index
        for s in ("ab-pi-rep2", "ab-pi-rep3"):
            self.assertTrue(L.top30_exception(s, "hy41acu-adq5q4", ranked), s)


class Mxfp4RepVerifyTest(unittest.TestCase):
    def test_released_pending_repeat_is_not_a_tied_fail(self):
        from scripts.verify import checks as C
        ctx = object.__new__(C.Ctx)
        ctx.models, ctx.off_keys, ctx.off_queue = {}, set(q.OFF_KEYS), tuple(q.OFF_QUEUE)
        ctx.pruned, ctx.tied, ctx.tied_rows = set(q.PRUNED_1228), set(q.TIED_1228), set(q.TIED_1228_ROWS)
        ctx.tied_released = set(q.TIED_1228_RELEASED)
        key = "ab-pi-rep2__nemo-mxfp4-max"
        ctx.specs = [{"key": key.split("__")[1], "labels": {"queue": key}, "env": {}, "flavor": "h200"}]
        ctx.states, ctx.evals = {key: "pending"}, []
        ctx.index = {"rows": [{"key": k, "rank": i + 1} for i, k in enumerate(("dsf-q2kxl", "nemo-q4-gt", "nemo-mxfp4-max"))]}
        ctx.space_sha, ctx.now = "abcdef12", None
        r = C.check_repeats(ctx)
        self.assertNotEqual(r.status, L.FAIL, r.lines)
        self.assertNotIn("tied/skipped quant", " ".join(str(x) for x in r.lines))


if __name__ == "__main__":
    unittest.main()
