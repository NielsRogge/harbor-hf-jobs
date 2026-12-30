"""2026-12-29 ~07:20 UTC (user: "yes, queue the NemoChonk Q8 max attempts"): nemo-q8-gt-max's attempts 2 and 3 on DeepSWE
(parts 1-4) and TB 2.1 came off the tied-quant rule (queue_suites.TIED_1228_RELEASED). 2026-12-29 ~19:45 (user: "drop NemoChonk
Q8 max"): the release is withdrawn, the row leaves index v0.3 and those 10 specs are tied (off) again."""
import unittest

from scripts import queue_suites as q

RELEASED = {f"rep{a}top-deepswe-pi__nemo-q8-gt-max-{i}" for a in (2, 3) for i in range(1, 5)} | {
    f"rep{a}top-tb21-pi__nemo-q8-gt-max" for a in (2, 3)}


class Q8RepTest(unittest.TestCase):
    def test_release_withdrawn(self):
        # 2026-12-30 ~07:45: TIED_1228_RELEASED now holds nemo-mxfp4-max's repeats only (tests/test_mxfp4rep_1230.py)
        self.assertFalse([k for k in q.TIED_1228_RELEASED if "nemo-q8-gt-max" in k])
        self.assertIn("nemo-q8-gt-max", q.TIED_1228_ROWS)
        for k in RELEASED:
            self.assertIn(k, q.TIED_1228, k)
            self.assertIn(k, q.OFF_KEYS, k)
            suite, _, spec = k.partition("__")
            row = spec.rsplit("-", 1)[0] if "deepswe" in suite else spec
            self.assertIn(row, [r[0] for r in q.SUITES[suite]["rows"]], k)
        # no DeepSWE fix for its attempt 2
        self.assertFalse([s for s in q.SUITES if "fix" in s and any(r[0].startswith("nemo-q8-gt-max") for r in q.SUITES[s].get("rows", ()))
                          and s.startswith(("rep2", "rq-rep2"))])

    def test_rest_of_row_stays_off(self):
        for k in ("ab-pi-rep2__nemo-q8-gt-max", "ab-pi-rep3__nemo-q8-gt-max"):
            self.assertIn(k, q.TIED_1228)
            self.assertIn(k, q.OFF_KEYS)
        self.assertIn("nemo-q8-gt", q.TIED_1228_ROWS)
        # other tied rows' repeats unchanged
        for k in ("rep3top-deepswe-pi__dsfgsq-iq2xxs-max-1", "ab-pi-rep2__dsfgsq-iq2xxs-max"):
            self.assertIn(k, q.OFF_KEYS)

    def test_same_spec_as_q4_repeats(self):
        for suite in ("rep2top-deepswe-pi", "rep3top-deepswe-pi", "rep2top-tb21-pi", "rep3top-tb21-pi"):
            rows = {k: (s, p) for k, s, p in q.SUITES[suite]["rows"]}
            s8, s4 = q.parse_settings(rows["nemo-q8-gt-max"][0]), q.parse_settings(rows["nemo-q4-gt-max"][0])
            for key in ("JOB_FLAVOR", "N_CONCURRENT", "REASONING_EFFORT", "LLAMA_BUILD_FILE"):
                self.assertEqual(s8.get(key), s4.get(key), (suite, key))
            self.assertEqual(s8["JOB_FLAVOR"], "h200")
            self.assertFalse(q.SUITES[suite].get("priority"))


class Q8RepVerifyTest(unittest.TestCase):
    def test_pending_repeat_is_a_tied_fail_again(self):
        from scripts.verify import checks as C
        from scripts.verify import logic as L
        ctx = object.__new__(C.Ctx)
        ctx.models, ctx.off_keys, ctx.off_queue = {}, set(q.OFF_KEYS), tuple(q.OFF_QUEUE)
        ctx.pruned, ctx.tied, ctx.tied_rows = set(q.PRUNED_1228), set(q.TIED_1228), set(q.TIED_1228_ROWS)
        ctx.tied_released = set(q.TIED_1228_RELEASED)
        key = "rep2top-tb21-pi__nemo-q8-gt-max"
        ctx.specs = [{"key": key.split("__")[1], "labels": {"queue": key}, "env": {}, "flavor": "h200"}]
        ctx.states, ctx.evals = {key: "pending"}, []
        ctx.index = {"rows": [{"key": k, "rank": i + 1} for i, k in enumerate(("dsf-q2kxl", "nemo-q4-gt", "api-dsf",
                                                                               "nemo-mxfp4-max"))]}
        ctx.space_sha, ctx.now = "abcdef12", None
        r = C.check_repeats(ctx)
        self.assertEqual(r.status, L.FAIL)
        self.assertIn("tied/skipped quant", " ".join(str(x) for x in r.lines))


if __name__ == "__main__":
    unittest.main()
