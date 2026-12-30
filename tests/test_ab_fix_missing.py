"""AutomationBench fix runs that ADD tasks a timed-out run never finished (2026-12-30, ab-pi-rest-sabi15-q8: 48 h limit with
only operations uploaded): ab_merge.merge(add_missing=True), build_ab_json's FIX_RUNS / ab_scored, the index's ab_attempts,
and the ab-pi-rest-fix suite (one domain per job)."""
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))
from scripts import build_ab_json as ab  # noqa: E402
from scripts import build_index_json as bi  # noqa: E402
from test_build_ab_json import write_run  # noqa: E402

ROW = "sabi15-q8"
ORIG = f"ab-pi-rest-{ROW}"
LOST = [d for d in ab.DOMAINS if d != "operations"]


def fix_runs(base: Path, upto: int = 5) -> None:
    """The five domain fix runs (ab-pi-rest-sabi15-q8-fix-<n>, one lost domain each), the first `upto` finished."""
    for i, dom in enumerate(LOST[:upto], 1):
        write_run(base, f"{ORIG}-fix-{i}", [dom], passed_per_domain=10, extra={"tasks_expected": 50})


class MergeTest(unittest.TestCase):
    def test_add_missing(self):
        orig = {"operations": [{"name": "operations.a", "passed": True}]}
        fix = {"hr": [{"name": "hr.b", "passed": False}], "operations": [{"name": "operations.a", "passed": False}]}
        with self.assertRaises(ValueError):
            ab.ab_merge.merge(orig, [fix])  # default stays strict (ab_merge.py CLI: replacement fixes only)
        out, replaced = ab.ab_merge.merge(orig, [fix], add_missing=True)
        self.assertEqual(replaced, ["operations.a"])
        self.assertEqual({d: [t["name"] for t in ts] for d, ts in out.items()}, {"operations": ["operations.a"], "hr": ["hr.b"]})
        self.assertFalse(out["operations"][0]["passed"])
        self.assertEqual(orig, {"operations": [{"name": "operations.a", "passed": True}]})  # input untouched


class BuildAbFixTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.base = Path(tmp.name)
        write_run(self.base, ORIG, ["operations"], passed_per_domain=30)

    def row(self):
        spec = [x for x in ab.rows_spec() if x[0] == ROW]
        self.assertEqual(len(spec), 1)
        k, e, runs = spec[0]
        return ab.build_row(k, {x: v for x, v in e.items() if x != "extra"}, runs, self.base, None)

    def test_rows_spec_reads_the_fix_runs(self):
        runs = {k: r for k, _, r in ab.rows_spec()}[ROW]
        self.assertEqual(runs, [ORIG] + [f"{ORIG}-fix-{i}" for i in range(1, 6)])

    def test_fix_runs_count_toward_300(self):
        r = self.row()
        self.assertEqual((r["ab_status"], r["ab_scored"], r["ab_score"]), ("incomplete", 50, None))
        fix_runs(self.base, upto=3)
        r = self.row()
        self.assertEqual((r["ab_status"], r["ab_scored"], r["ab_score"]), ("incomplete", 200, None))
        fix_runs(self.base)
        r = self.row()
        self.assertEqual((r["ab_status"], r["ab_scored"]), ("done", 300))
        self.assertEqual(r["ab_passed"], 30 + 5 * 10)
        self.assertEqual(r["ab_domains"]["operations"], 60.0)
        self.assertEqual(r["ab_domains"]["hr"], 20.0)

    def test_unfinished_fix_run_is_not_counted(self):
        fix_runs(self.base, upto=4)
        write_run(self.base, f"{ORIG}-fix-5", ["support"], extra={"tasks_expected": 60})  # summary disagrees: unfinished
        r = self.row()
        self.assertEqual((r["ab_status"], r["ab_scored"]), ("incomplete", 250))

    def test_fix_run_at_another_revision_is_refused(self):
        fix_runs(self.base)
        p = self.base / f"{ORIG}-fix-1/attempt-1/summary.json"
        p.write_text(json.dumps(dict(json.loads(p.read_text()), revision="0" * 40)))
        with self.assertRaises(SystemExit):
            self.row()


class IndexAbFixTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.base = Path(tmp.name)
        write_run(self.base, ORIG, ["operations"], passed_per_domain=30)

    def test_attempt_1_done_once_fixes_finish(self):
        a = bi.ab_attempts(self.base, ROW)
        self.assertEqual((a[0]["scored"], a[0]["tasks"]), (50, None))
        fix_runs(self.base, upto=4)
        a = bi.ab_attempts(self.base, ROW)
        self.assertEqual((a[0]["scored"], a[0]["tasks"]), (250, None))
        fix_runs(self.base)
        a = bi.ab_attempts(self.base, ROW)
        self.assertEqual(a[0]["scored"], 300)
        self.assertEqual(sum(a[0]["tasks"].values()), 80)
        self.assertEqual(a[0]["runs"][0], ORIG)


class FixSuiteTest(unittest.TestCase):
    def test_one_domain_per_job_same_serving(self):
        from scripts import queue_build as qb
        from scripts.queue_suites import SUITES
        cfg, rest = SUITES["ab-pi-rest-fix"], SUITES["ab-pi-rest"]
        self.assertTrue(cfg["fix"] and cfg["priority"])
        self.assertEqual(cfg["env"], rest["env"].replace("JOB_TIMEOUT=48h", "JOB_TIMEOUT=24h"))
        self.assertEqual(cfg["rows"], [r for r in rest["rows"] if r[0] == ROW])
        self.assertIn("N_CONCURRENT=4", cfg["rows"][0][1])
        names = {d: [f"{d}.t{i:02d}" for i in range(50)] for d in LOST}
        interleaved = [names[d][j] for j in range(50) for d in LOST]
        parts = list(qb.plan_parts("ab-pi-rest-fix", cfg, fix={ROW: interleaved}))
        self.assertEqual([p[3] for p in parts], [f"{ORIG}-fix-{i}" for i in range(1, 6)])
        self.assertEqual([p[2] for p in parts], [f"{ROW}-{i}" for i in range(1, 6)])
        self.assertEqual([p[4] for p in parts], [names[d] for d in LOST])  # part n = exactly one lost domain
        from scripts.verify import logic as L
        self.assertEqual(L.queue_category("ab-pi-rest-fix"), "fix")
        self.assertEqual(L.bench_of_name("ab-pi-rest-fix__sabi15-q8-1"), "ab")


# 2026-12-30 ~07:30: FIX_RUNS keyed by attempt. dsfgsq-iq1m-max's attempt 3 (ab-pi-rep3) would lose its hr domain at the 48 h
# limit; ab-pi-rep3-dsfgsq-iq1m-max-fix reruns its 50 hr tasks in parallel. The fix fills attempt 3 only, and the original's
# results win for any task both finished.
ROW3 = "dsfgsq-iq1m-max"
REP3, FIX3 = f"ab-pi-rep3-{ROW3}", f"ab-pi-rep3-{ROW3}-fix"
OTHER5 = [d for d in ab.DOMAINS if d != "hr"]


class MergeKeepExistingTest(unittest.TestCase):
    def test_original_wins_and_missing_added(self):
        orig = {"hr": [{"name": "hr.a", "passed": True}]}
        fix = {"hr": [{"name": "hr.a", "passed": False}, {"name": "hr.b", "passed": False}]}
        out, replaced = ab.ab_merge.merge(orig, [fix], add_missing=True, keep_existing=True)
        self.assertEqual(replaced, [])
        self.assertEqual([(t["name"], t["passed"]) for t in out["hr"]], [("hr.a", True), ("hr.b", False)])

    def test_merge_fixes_fill_vs_replace(self):
        orig = {"hr": [{"name": "hr.a", "passed": True}]}
        rerun = {"hr": [{"name": "hr.a", "passed": False}]}
        self.assertFalse(ab.merge_fixes(orig, [("r", rerun)], fill=set())["hr"][0]["passed"])  # RUNS extra (api-dsf): replaces
        self.assertTrue(ab.merge_fixes(orig, [("r", rerun)], fill={"r"})["hr"][0]["passed"])  # FIX_RUNS: fills gaps only


class FixRunsByAttemptTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.base = Path(tmp.name)

    def test_fix_runs_lookup(self):
        self.assertEqual(ab.fix_runs(ROW), [f"{ORIG}-fix-{i}" for i in range(1, 6)])
        self.assertEqual(ab.fix_runs(ROW, 2), [f"ab-pi-rep2-{ROW}-joblog"])  # 2026-12-30: job-log rebuilds (test_ab_from_log)
        self.assertEqual(ab.fix_runs(ROW3), [])
        self.assertEqual(ab.fix_runs(ROW3, 3), [FIX3])

    def test_board_reads_attempt_1_fixes_only(self):
        runs = {k: r for k, _, r in ab.rows_spec()}
        self.assertNotIn(FIX3, [r for rs in runs.values() for r in rs])
        self.assertEqual(runs[ROW][1:], ab.fix_runs(ROW))

    def test_attempt_3_hr_fix(self):
        write_run(self.base, f"ab-pi-eff-{ROW3}", ab.DOMAINS, passed_per_domain=20)
        write_run(self.base, f"ab-pi-rep2-{ROW3}", ab.DOMAINS, passed_per_domain=20)
        write_run(self.base, REP3, OTHER5, passed_per_domain=20, summary=False)  # timed out: hr lost, no summary
        a = bi.ab_attempts(self.base, ROW3)
        self.assertEqual([x["scored"] for x in a], [300, 300, 250])
        self.assertIsNone(a[2]["tasks"])
        write_run(self.base, FIX3, ["hr"], summary=False)  # fix still running: nothing counted
        a = bi.ab_attempts(self.base, ROW3)
        self.assertEqual((a[2]["scored"], a[2]["tasks"]), (250, None))
        write_run(self.base, FIX3, ["hr"], passed_per_domain=10, extra={"tasks_expected": 50})
        a = bi.ab_attempts(self.base, ROW3)
        self.assertEqual(a[2]["scored"], 300)
        self.assertEqual(sum(a[2]["tasks"].values()), 5 * 20 + 10)
        self.assertEqual(a[2]["runs"], [REP3, FIX3])
        self.assertEqual([x["runs"] for x in a[:2]], [[f"ab-pi-eff-{ROW3}"], [f"ab-pi-rep2-{ROW3}"]])  # attempts 1-2 untouched
        self.assertEqual([sum(x["tasks"].values()) for x in a[:2]], [120, 120])

    def test_original_hr_wins_once_both_finish(self):
        write_run(self.base, f"ab-pi-eff-{ROW3}", ab.DOMAINS)
        write_run(self.base, REP3, ab.DOMAINS, passed_per_domain=40)  # the original made it after all
        write_run(self.base, FIX3, ["hr"], passed_per_domain=10, summary=False)  # fix not finished
        a = bi.ab_attempts(self.base, ROW3)
        # 2026-12-30: a fill run still running cannot change a task the attempt has, so the attempt no longer waits for it
        self.assertEqual((a[1]["scored"], sum(a[1]["tasks"].values())), (300, 6 * 40))
        write_run(self.base, FIX3, ["hr"], passed_per_domain=10, extra={"tasks_expected": 50})
        a = bi.ab_attempts(self.base, ROW3)
        self.assertEqual(sum(a[1]["tasks"].values()), 6 * 40)  # each hr task counted once, with the original's result
        self.assertEqual(len(a[1]["tasks"]), 300)

    def test_attempt_1_fix_not_read_into_repeats(self):
        write_run(self.base, ORIG, ["operations"], passed_per_domain=30)
        fix_runs(self.base)
        write_run(self.base, f"ab-pi-rep2-{ROW}", ["operations"], summary=False)
        a = bi.ab_attempts(self.base, ROW)
        self.assertEqual([x["scored"] for x in a], [300, 50])
        self.assertEqual(a[1]["runs"], [f"ab-pi-rep2-{ROW}"])

    def test_sabi_repeat_fixes_would_work(self):
        """Sabi's attempts 2-3 can take their own fix runs later (not queued: the user's call), e.g. ab-pi-rep2-sabi15-q8-fix-<n>."""
        write_run(self.base, ORIG, ["operations"], passed_per_domain=30)
        fix_runs(self.base)
        write_run(self.base, f"ab-pi-rep2-{ROW}", ["operations"], passed_per_domain=30, summary=False)
        rep2 = [f"ab-pi-rep2-{ROW}-fix-{i}" for i in range(1, 6)]
        for run, dom in zip(rep2, LOST):
            write_run(self.base, run, [dom], passed_per_domain=10, extra={"tasks_expected": 50})
        with mock.patch.dict(ab.FIX_RUNS, {ROW: {1: ab.fix_runs(ROW), 2: rep2}}):
            a = bi.ab_attempts(self.base, ROW)
        self.assertEqual([x["scored"] for x in a], [300, 300])
        self.assertEqual([sum(x["tasks"].values()) for x in a], [80, 80])


class Rep3FixSuiteTest(unittest.TestCase):
    def test_one_job_same_serving(self):
        from scripts import queue_build as qb
        from scripts.queue_suites import SUITES
        from scripts.verify import logic as L
        cfg, rep3 = SUITES["ab-pi-rep3-fix"], SUITES["ab-pi-rep3"]
        self.assertTrue(cfg["fix"] and cfg["priority"])
        self.assertEqual(cfg["env"], rep3["env"].replace("JOB_TIMEOUT=48h", "JOB_TIMEOUT=24h"))
        self.assertIn("JOB_TIMEOUT=24h", cfg["env"])
        # + sabi15-q8 (2026-12-30: attempt 3's job-log rebuild fix runs, test_ab_from_log); + dsf-iq1s-max (2026-12-30 ~08:30:
        # attempt 3's hr and sales, tests/test_ab_domain_split.py)
        self.assertEqual(cfg["rows"], [r for r in rep3["rows"] if r[0] in (ROW3, ROW)] + [r for r in rep3["rows"] if r[0] == "dsf-iq1s-max"])
        self.assertTrue(cfg["rows"][0][1].endswith("N_CONCURRENT=6"))  # the ab-pi-rep3 spec's slots, unchanged
        hr = [f"hr.t{i:02d}" for i in range(50)]
        parts = list(qb.plan_parts("ab-pi-rep3-fix", cfg, fix={ROW3: hr}))
        self.assertEqual([(p[2], p[3], p[4]) for p in parts], [(ROW3, FIX3, hr)])
        self.assertEqual(L.queue_category("ab-pi-rep3-fix"), "fix")
        self.assertEqual(L.bench_of_name(f"ab-pi-rep3-fix__{ROW3}"), "ab")
        self.assertEqual((L.attempt_of("ab-pi-rep3-fix"), L.attempt_of("ab-pi-rep3"), L.attempt_of("ab-pi-rest-fix")), (3, 3, 1))


if __name__ == "__main__":
    unittest.main()
