"""AutomationBench into the index (user, 2026-12-28 ~12:05): the ab-pi-eff / ab-pi-rep2 / ab-pi-rep3 suites."""
import unittest

import scripts.queue_suites as q
from harbor_hf import models, reasoning_effort


def env(s):
    return dict(t.split("=", 1) for t in s.split())


class AbIndexQueue(unittest.TestCase):
    def test_rows_at_top_effort_and_exclusions(self):
        keys = [r[0] for r in q.SUITES["ab-pi-rep2"]["rows"]]
        # the Unsloth Dynamic v3.5 Qwen4 rows (user, 2026-12-28 ~17:40) follow the index rows; the ranked API rows' attempts 2/3
        # (user, 2026-12-28 ~19:55, the $250 plan) come before them
        # (user, 2026-12-30 ~07:45: Hy4.1-flash Uncensored's attempts 2/3, AB_REP_1230_ROWS) right after the index rows
        self.assertEqual(keys, q.AB_IDX_TOP + list(q.AB_REP_1230_ROWS) + q.AB_API_REPS + list(q.UD35_ROWS))
        self.assertEqual(len(keys), len(set(keys)))
        for k in keys:
            if k in q.AB_API_REPS:
                continue
            self.assertFalse(k.startswith(("api-", "unbound-", "sa27-", "neutrino2", "breadchonk")), k)
        self.assertEqual([r[0] for r in q.SUITES["ab-pi-rep3"]["rows"]], keys)
        # a twin is used where the base ran below its top level
        self.assertIn("dsf-q2kxl-max", keys)
        self.assertNotIn("dsf-q2kxl", keys)

    def test_eff_reruns_are_twins_of_high_rows(self):
        eff = [r[0] for r in q.SUITES["ab-pi-eff"]["rows"]]
        self.assertEqual(len(eff), 22)
        for k in eff:
            base = reasoning_effort.twin_base(k)
            self.assertNotEqual(base, k)
            self.assertTrue(base in q.AB_REST_LAUNCHED_HIGH or base in q.AB_KEPT_HIGH["ab-pi-top30"]
                            or base in q.AB_KEPT_HIGH["ab-pi-probe"], k)
        self.assertNotIn("tcap-fp8-xhigh", eff)

    def test_specs_match_the_rows_and_ab_terms(self):
        rest = q.SUITES["ab-pi-rest"]
        for s in ("ab-pi-eff", "ab-pi-rep2", "ab-pi-rep3"):
            c = q.SUITES[s]
            self.assertEqual(c["env"], rest["env"])
            self.assertIn("AGENT=pi", c["env"])
            self.assertFalse(c.get("priority"))
            for k, settings, parts in c["rows"]:
                self.assertEqual(parts, 1)
                want = (q._ab_api_settings if k in q.AB_API_REPS else q._ab_settings)(k, models.rows(k)[0][1])
                self.assertEqual(settings, want, k)
                e = env(settings)
                if e.get("REASONING_EFFORT"):
                    self.assertIn(e["REASONING_EFFORT"], ("max", "xhigh", "high"), k)

    def test_ab_pi_rest_in_index_order(self):
        self.assertEqual([r[0] for r in q.SUITES["ab-pi-rest"]["rows"]], q.AB_REST)


if __name__ == "__main__":
    unittest.main()
