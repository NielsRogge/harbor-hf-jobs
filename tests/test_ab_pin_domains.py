"""2026-12-31 ~09:35 (user, verbatim: "Keep the fix run's result."): dsf-iq1s-max's AutomationBench attempt 3 keeps the hr
domain of its fix run (ab-pi-rep3-dsf-iq1s-max-fix-1), as published with index v0.3, although the original run
(ab-pi-rep3-dsf-iq1s-max) later finished its own hr and FIX_RUNS would otherwise let the original's domain win
(build_ab_json.PIN_DOMAINS)."""
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))
from scripts import build_ab_json as ab  # noqa: E402
from scripts import build_index_json as bi  # noqa: E402
from test_build_ab_json import write_run  # noqa: E402

ROW = "dsf-iq1s-max"


class PinTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.base = Path(tmp.name)
        write_run(self.base, f"ab-pi-eff-{ROW}", ab.DOMAINS, passed_per_domain=20)  # attempt 1
        write_run(self.base, f"ab-pi-rep2-{ROW}", ab.DOMAINS, passed_per_domain=20)  # attempt 2
        self.fix1, self.fix2 = ab.fix_runs(ROW, 3)

    def test_pin_is_the_hr_fix_run(self):
        self.assertEqual(ab.PIN_DOMAINS, {ROW: {3: {"hr": "ab-pi-rep3-dsf-iq1s-max-fix-1"}}})
        self.assertEqual(self.fix1, "ab-pi-rep3-dsf-iq1s-max-fix-1")
        res = {d: [] for d in ab.DOMAINS}
        self.assertNotIn("hr", ab.pin_domains(ROW, 3, f"ab-pi-rep3-{ROW}", res))
        self.assertIn("hr", ab.pin_domains(ROW, 3, self.fix1, res))
        self.assertEqual(ab.pin_domains(ROW, 2, f"ab-pi-rep2-{ROW}", res), res)  # other attempts untouched
        self.assertEqual(ab.pin_domains("dsfgsq-iq1m-max", 3, "x", res), res)    # other rows untouched

    def test_attempt_3_hr_from_the_fix_run(self):
        # original finished every domain (hr: 30 passed); fix-1 hr 10 passed, fix-2 sales 5 passed (original wins sales)
        write_run(self.base, f"ab-pi-rep3-{ROW}", ab.DOMAINS, passed_per_domain=30)
        write_run(self.base, self.fix1, ["hr"], passed_per_domain=10, extra={"tasks_expected": 50})
        write_run(self.base, self.fix2, ["sales"], passed_per_domain=5, extra={"tasks_expected": 50})
        a = bi.ab_attempts(self.base, ROW)
        self.assertEqual(len(a), 3)
        self.assertEqual(a[2]["scored"], 300)
        self.assertEqual(sum(a[2]["tasks"].values()), 5 * 30 + 10)
        self.assertEqual(sum(v for t, v in a[2]["tasks"].items() if t.startswith("hr/")), 10)
        self.assertEqual(sum(v for t, v in a[2]["tasks"].items() if t.startswith("sales/")), 30)

    def test_attempt_waits_for_the_pinned_run(self):
        # the original's hr does not stand in for an unfinished pinned run
        write_run(self.base, f"ab-pi-rep3-{ROW}", ab.DOMAINS, passed_per_domain=30)
        write_run(self.base, self.fix1, ["hr"], passed_per_domain=10, summary=False)
        a = bi.ab_attempts(self.base, ROW)
        self.assertEqual((a[2]["scored"], a[2]["tasks"]), (250, None))


if __name__ == "__main__":
    unittest.main()
