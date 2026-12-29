"""2026-12-28 ~13:10 (user: "we probably don't need to include every single quant, we can throw away low performing ones/not
close to Pareto frontier from it"; ~13:15: "You can drop GigaChat4 and Neutrino-2. I hope also Nambeige is included")."""
import unittest

from harbor_hf.reasoning_effort import twin_base
from scripts import queue_suites as q
from scripts.verify import logic as L


class PrunedTest(unittest.TestCase):
    def test_keys_are_off_and_belong_to_pruned_rows(self):
        from harbor_hf import models
        m = models.load()
        self.assertEqual(len(q.PRUNED_1228), 228)
        self.assertEqual(len(set(q.PRUNED_1228)), len(q.PRUNED_1228))
        self.assertLessEqual(set(q.PRUNED_1228), set(q.OFF_KEYS))
        for key in q.PRUNED_1228:
            suite, _, spec = key.partition("__")
            row, _ = L.split_row(spec, m)  # DeepSWE parts: <row>-<n>
            self.assertIn(row, [k for k, _, _ in q.SUITES[suite]["rows"]], key)
            self.assertIn(twin_base(row), q.PRUNED_1228_ROWS, key)

    def test_only_the_coverage_push(self):
        # fix suites, repeats of other rows, and the kept rows are untouched
        suites = {k.partition("__")[0] for k in q.PRUNED_1228}
        self.assertFalse([s for s in suites if "fix" in s])
        self.assertLessEqual(suites, {"ab-pi-eff", "ab-pi-rep2", "ab-pi-rep3", "ab-pi-rest", "gap3-tb41-pi", "gapnanb-tb41-pi",
                                      *(f"effort-{f}-{b}-pi" for f in ("dsf", "inkling", "qwen4") for b in ("tb21", "deepswe"))})

    def test_kept_rows(self):
        for kept in ("nanb43-bf16v", "puli15", "muse15ac-iq3srco", "muse15ac-iq3xxs", "nvfp4", "tcap-nvfp4-xhigh", "swift-fp8",
                     "q38fn-q4", "inkling-q4", "flint-q4", "sabi15-q8", "lfm3-qadq40", "muse15ac-gsqiq2xxss", q.HY41ACU):
            self.assertNotIn(kept, q.PRUNED_1228_ROWS)
            self.assertFalse([k for k in q.PRUNED_1228 if twin_base(L.split_row(k.partition("__")[2], [kept, kept + "-xhigh",
                                                                                                         kept + "-max"])[0]) == kept])
        # Nanbeige: the best row keeps AutomationBench attempts 2 and 3 (attempt 1 ran)
        for s in ("ab-pi-rep2", "ab-pi-rep3"):
            self.assertIn("nanb43-bf16v", [k for k, _, _ in q.SUITES[s]["rows"]])
            self.assertNotIn(f"{s}__nanb43-bf16v", q.OFF_KEYS)
        for r in ("neutrino2", "giga4-q8", "giga4-q4km"):
            self.assertIn(r, q.PRUNED_1228_ROWS)


if __name__ == "__main__":
    unittest.main()


class TopEffortRepeatsTest(unittest.TestCase):
    """2026-12-28 ~13:35: attempts 2 and 3 on DeepSWE + TB 2.1 for the top-30 rows ranked (or to be ranked) at top effort."""

    def test_rep_top_suites(self):
        from scripts.queue_build import plan_parts  # noqa: F401  (import check)
        for a in (2, 3):
            for b in ("tb21", "deepswe"):
                s = q.SUITES[f"rep{a}top-{b}-pi"]
                self.assertEqual(s["job_prefix"], f"rep{a}-{b}-pi")
                self.assertFalse(s.get("priority"))
                self.assertEqual([k for k, _, _ in s["rows"]], q.REPEAT_TOP30_EFF)
                eff = {k: st for f in ("nemo", "dsf") for k, st, _ in q.SUITES[f"effort-{f}-{b}-pi"]["rows"]}
                for k, st, _ in s["rows"]:
                    self.assertEqual(st, eff[k])
                    self.assertNotIn(twin_base(k), q.PRUNED_1228_ROWS)
                self.assertEqual(L.attempt_of(f"rep{a}top-{b}-pi"), a)


class DsfRepeatFixAndHy41acuTest(unittest.TestCase):
    def test_dsf_repeat_fixes(self):
        for a in (2, 3):
            s = q.SUITES[f"rq-rep{a}dsf-deepswe-pi-fix"]
            self.assertTrue(s["fix"] and s["priority"])
            self.assertEqual(s["fix_prefix"], f"rep{a}-deepswe-pi")
            self.assertEqual([k for k, _, _ in s["rows"]], ["api-dsf-max"])
            self.assertIn("N_CONCURRENT=4", s["rows"][0][1])
            self.assertEqual(L.attempt_of(f"rq-rep{a}dsf-deepswe-pi-fix"), a)
            self.assertEqual(L.queue_category(f"rq-rep{a}dsf-deepswe-pi-fix"), "fix")
        self.assertEqual("rq-rep3dsf-deepswe-pi-fix__api-dsf-max" in q.OFF_KEYS, q.RQ_REP_DSF_SERIAL)
        self.assertNotIn("rq-rep2dsf-deepswe-pi-fix__api-dsf-max", q.OFF_KEYS)

    def test_hy41acu_tb41(self):
        self.assertIn(q.HY41ACU, [k for k, _, _ in q.SUITES["gap3-tb41-pi"]["rows"]])
        self.assertEqual(L.queue_category("gap3-tb41-pi"), "tb41")
        self.assertNotIn(f"gap3-tb41-pi__{q.HY41ACU}", q.OFF_KEYS)
