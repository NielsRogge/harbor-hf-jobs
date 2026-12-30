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


if __name__ == "__main__":
    unittest.main()
