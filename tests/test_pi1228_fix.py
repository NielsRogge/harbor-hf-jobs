"""2026-12-29 06:38 check: fix suites for kept rows' trials lost to the 12-28 ~19:59 npm ETARGET on "Preinstalling pi"."""

import unittest


class Pi1228FixTest(unittest.TestCase):
    def test_suites(self):
        from scripts import queue_suites as q
        from scripts.queue_build import plan_parts
        from scripts.verify import rules
        import re
        want = {"rep2top-deepswe-pi-fix": ("rep2-deepswe-pi", "nemo-q4-gt-max"),
                "rep3top-deepswe-pi-fix": ("rep3-deepswe-pi", "nemo-q4-gt-max"),
                "effort-dsf-deepswe-pi-fix2": ("effort-dsf-deepswe-pi", "dsf-q2kxl-max"),
                "effort-inkling-deepswe-pi-fix": ("effort-inkling-deepswe-pi", "inkling-q4-xhigh"),
                "effort-nemo-deepswe-pi-fix2": ("effort-nemo-deepswe-pi", "nemogsq-iq2xxs-max"),
                "effort-qwen4-deepswe-pi-fix3": ("effort-qwen4-deepswe-pi", "qwen4-piad-q8-xhigh"),
                "effort-nemo-tb21-pi-fix2": ("effort-nemo-tb21-pi", "nemogsq-iq2xxs-max"),
                "effort-qwen4-tb21-pi-fix": ("effort-qwen4-tb21-pi", "qwen4-piad-q8-xhigh")}
        self.assertEqual(set(q.PI1228_FIX), set(want))
        off = set(q.PRUNED_1228_ROWS) | set(q.TIED_1228_ROWS) | set(q.SKIP_1228_ROWS) | set(q.DROP_1228_ROWS)
        for s, (prefix, key) in want.items():
            cfg = q.SUITES[s]
            self.assertTrue(cfg["fix"] and cfg["priority"] and not cfg["row_tasks"], s)
            self.assertEqual([r[0] for r in cfg["rows"]], [key])
            base = q.PI1228_FIX[s][0]
            self.assertEqual(cfg["rows"][0][1], [r for r in q.SUITES[base]["rows"] if r[0] == key][0][1], s)
            self.assertEqual(cfg["env"], q.SUITES[base]["env"], s)
            # the fixes ran before the keep rule dropped qwen4-piad-q8 (2026-12-30 ~14:52, KEEP_1230_ROWS) and the user dropped
            # nemo-q4-gt-max (2026-12-31 ~08:20, DROP_1231_ROWS)
            self.assertFalse(any(key == o or key.startswith(o + "-") for o in off
                                 if o not in q.KEEP_1230_ROWS + q.DROP_1231_ROWS), s)
            parts = list(plan_parts(s, cfg, fix={key: [f"t{i}" for i in range(40)]}))
            self.assertEqual([p[3] for p in parts], [f"{prefix}-{key}-fix"])
            self.assertTrue(re.search(rules.QUEUE_ORDER[0][1], s), s)


if __name__ == "__main__":
    unittest.main()
