"""2026-12-30 ~08:30 (user ~08:05 "Ok"): slow AutomationBench attempts run one domain per job. Fix jobs for the domains of
running repeats that would finish after ~06:00 12-31 (ab-pi-rep2-fix / ab-pi-rep3-fix), and the new attempts 2-3 of
nemo-mxfp4-max and hy41acu-adq5q4 as 6 one-domain jobs each (ab-pi-rep<n>-split), read by build_index_json.ab_attempts
with no base run."""
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))
from scripts import build_ab_json as ab  # noqa: E402
from scripts import build_index_json as bi  # noqa: E402
from scripts import queue_build as qb  # noqa: E402
from scripts import queue_suites as q  # noqa: E402
from scripts.verify import logic as L  # noqa: E402
from test_build_ab_json import write_run  # noqa: E402

SPLIT = ("hy41acu-adq5q4", "nemo-mxfp4-max")


def interleave(domains):
    """The domain-interleaved task list FIX_TASKS uses: part i of the [i::n] split is domain i."""
    lists = [[f"{d}.task{i:02d}" for i in range(50)] for d in domains]
    return [t for group in zip(*lists) for t in group]


class SuitesTest(unittest.TestCase):
    def test_split_rows_and_specs(self):
        self.assertEqual(q.AB_SPLIT_ROWS, SPLIT)
        self.assertEqual(ab.AB_SPLIT_ROWS, SPLIT)
        for a in (2, 3):
            cfg, base = q.SUITES[f"ab-pi-rep{a}-split"], q.SUITES[f"ab-pi-rep{a}"]
            # the attempt's own spec: same rows (serving, build, effort, flavor, N_CONCURRENT), 24 h limit, not priority
            self.assertEqual(cfg["rows"], [r for r in base["rows"] if r[0] in SPLIT])
            self.assertEqual(sorted(r[0] for r in cfg["rows"]), sorted(SPLIT))
            self.assertEqual(cfg["env"], base["env"].replace("JOB_TIMEOUT=48h", "JOB_TIMEOUT=24h"))
            self.assertTrue(cfg["fix"] and cfg["split_domains"])
            self.assertFalse(cfg.get("priority"))
            self.assertEqual(L.queue_category(f"ab-pi-rep{a}-split"), f"ab-rep{a}")
            self.assertEqual(L.attempt_of(f"ab-pi-rep{a}-split"), a)
            self.assertEqual(L.bench_of_name(f"ab-pi-rep{a}-split__nemo-mxfp4-max-1"), "ab")
            for k in SPLIT:  # the 300-task specs are off: no attempt runs twice
                self.assertIn(f"ab-pi-rep{a}__{k}", q.OFF_KEYS)
                self.assertTrue(L.top30_exception(f"ab-pi-rep{a}-split", k, ["nemo-mxfp4-max"]), k)
        self.assertEqual(set(q.AB_SPLIT_OFF), {f"ab-pi-rep{a}__{k}" for a in (2, 3) for k in SPLIT})

    def test_split_parts_are_one_domain_each(self):
        cfg = q.SUITES["ab-pi-rep2-split"]
        parts = list(qb.plan_parts("ab-pi-rep2-split", cfg, fix={k: interleave(ab.DOMAINS) for k in SPLIT}))
        self.assertEqual(len(parts), 12)
        for key, _settings, spec_key, job, tasks in parts:
            i = int(spec_key.rsplit("-", 1)[1])
            self.assertEqual(spec_key, f"{key}-{i}")
            self.assertEqual(job, f"ab-pi-rep2-split-{key}-fix-{i}")
            self.assertEqual({t.split(".")[0] for t in tasks}, {ab.DOMAINS[i - 1]})
            self.assertEqual(len(tasks), 50)
        self.assertEqual(ab.fix_runs("nemo-mxfp4-max", 2), [p[3] for p in parts if p[0] == "nemo-mxfp4-max"])
        self.assertEqual(ab.fix_runs("hy41acu-adq5q4", 3), [f"ab-pi-rep3-split-hy41acu-adq5q4-fix-{i}" for i in range(1, 7)])

    def test_domain_fixes_of_running_repeats(self):
        cfg2, cfg3 = q.SUITES["ab-pi-rep2-fix"], q.SUITES["ab-pi-rep3-fix"]
        # next to sabi15-q8's job-log fix runs (tests/test_ab_from_log.py)
        self.assertEqual([r[0] for r in cfg2["rows"]], ["sabi15-q8", "dsfgsq-iq1m-max"])
        self.assertEqual([r[0] for r in cfg3["rows"]], ["dsfgsq-iq1m-max", "sabi15-q8", "dsf-iq1s-max"])
        self.assertTrue(cfg2["split_domains"] and cfg3["split_domains"])
        for a, cfg in ((2, cfg2), (3, cfg3)):
            base = q.SUITES[f"ab-pi-rep{a}"]
            self.assertTrue(cfg["fix"] and cfg["priority"])
            self.assertEqual(cfg["env"], base["env"].replace("JOB_TIMEOUT=48h", "JOB_TIMEOUT=24h"))
            rows = {k: s for k, s, _ in base["rows"]}
            for k, s, _ in cfg["rows"]:
                self.assertEqual(s, rows[k], k)  # same serving and flavor as the running attempt
            self.assertEqual(L.queue_category(f"ab-pi-rep{a}-fix"), "fix")
            self.assertEqual(L.attempt_of(f"ab-pi-rep{a}-fix"), a)
        hr = [f"hr.task{i:02d}" for i in range(50)]
        p2 = list(qb.plan_parts("ab-pi-rep2-fix", cfg2, fix={"dsfgsq-iq1m-max": hr}))
        self.assertEqual([(p[2], p[3]) for p in p2], [("dsfgsq-iq1m-max", "ab-pi-rep2-dsfgsq-iq1m-max-fix")])
        p3 = list(qb.plan_parts("ab-pi-rep3-fix", cfg3, fix={"dsfgsq-iq1m-max": hr,
                                                            "dsf-iq1s-max": interleave(["hr", "sales"])}))
        got = {p[2]: (p[3], {t.split(".")[0] for t in p[4]}) for p in p3}
        # dsfgsq-iq1m-max's part keeps its key and job name (the controller's existing spec)
        self.assertEqual(got, {"dsfgsq-iq1m-max": ("ab-pi-rep3-dsfgsq-iq1m-max-fix", {"hr"}),
                               "dsf-iq1s-max-1": ("ab-pi-rep3-dsf-iq1s-max-fix-1", {"hr"}),
                               "dsf-iq1s-max-2": ("ab-pi-rep3-dsf-iq1s-max-fix-2", {"sales"})})
        self.assertEqual(ab.fix_runs("dsf-iq1s-max", 3), ["ab-pi-rep3-dsf-iq1s-max-fix-1", "ab-pi-rep3-dsf-iq1s-max-fix-2"])
        self.assertEqual(ab.fix_runs("dsfgsq-iq1m-max", 2), ["ab-pi-rep2-dsfgsq-iq1m-max-fix"])
        self.assertEqual(ab.fix_runs("dsf-iq1s-max", 2), [])


class AttemptsTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.base = Path(tmp.name)

    def test_split_attempt_has_no_base_run(self):
        row = "nemo-mxfp4-max"
        write_run(self.base, f"ab-pi-top30-{row}", ab.DOMAINS, passed_per_domain=20)  # attempt 1 (AB_ATTEMPT1 folder)
        a = bi.ab_attempts(self.base, row)
        self.assertEqual(len(a), 1)
        runs = ab.fix_runs(row, 2)
        for run, dom in list(zip(runs, ab.DOMAINS))[:5]:
            write_run(self.base, run, [dom], passed_per_domain=10, extra={"tasks_expected": 50})
        a = bi.ab_attempts(self.base, row)
        self.assertEqual(len(a), 2)
        self.assertEqual((a[1]["scored"], a[1]["tasks"]), (250, None))
        write_run(self.base, runs[5], [ab.DOMAINS[5]], passed_per_domain=10, summary=False)  # last part still running
        self.assertIsNone(bi.ab_attempts(self.base, row)[1]["tasks"])
        write_run(self.base, runs[5], [ab.DOMAINS[5]], passed_per_domain=10, extra={"tasks_expected": 50})
        a = bi.ab_attempts(self.base, row)
        self.assertEqual(a[1]["scored"], 300)
        self.assertEqual(sum(a[1]["tasks"].values()), 60)
        self.assertEqual(a[1]["runs"], runs)
        f = bi.ab_fields(a, False)
        self.assertEqual(f["ab_attempts"], 2)

    def test_split_part_must_be_a_pi_run(self):
        row = "hy41acu-adq5q4"
        write_run(self.base, f"ab-pi-rest-{row}", ab.DOMAINS)
        write_run(self.base, ab.fix_runs(row, 2)[0], [ab.DOMAINS[0]], harness="auto-bench", extra={"tasks_expected": 50})
        with self.assertRaises(SystemExit):
            bi.ab_attempts(self.base, row)

    def test_running_fix_does_not_hold_a_finished_attempt(self):
        row = "dsf-iq1s-max"
        write_run(self.base, f"ab-pi-eff-{row}", ab.DOMAINS, passed_per_domain=20)
        rep3 = f"ab-pi-rep3-{row}"
        fix1, fix2 = ab.fix_runs(row, 3)
        write_run(self.base, rep3, [d for d in ab.DOMAINS if d not in ("hr", "sales")], passed_per_domain=30, summary=False)
        write_run(self.base, fix1, ["hr"], passed_per_domain=10, extra={"tasks_expected": 50})  # hr fix done first
        a = bi.ab_attempts(self.base, row)
        self.assertEqual((a[1]["scored"], a[1]["tasks"]), (250, None))
        # the original finishes sales (and hr) before the sales fix: the attempt is done, original results win, except
        # hr, pinned to fix-1 (build_ab_json.PIN_DOMAINS, user 2026-12-31: "Keep the fix run's result.")
        write_run(self.base, rep3, ab.DOMAINS, passed_per_domain=30)
        write_run(self.base, fix2, ["sales"], passed_per_domain=5, summary=False)
        a = bi.ab_attempts(self.base, row)
        self.assertEqual(sum(a[1]["tasks"].values()), 5 * 30 + 10)

    def test_fix_fills_a_timed_out_domain(self):
        row = "dsfgsq-iq1m-max"
        write_run(self.base, f"ab-pi-eff-{row}", ab.DOMAINS, passed_per_domain=20)
        write_run(self.base, f"ab-pi-rep2-{row}", [d for d in ab.DOMAINS if d != "hr"], passed_per_domain=30, summary=False)
        write_run(self.base, ab.fix_runs(row, 2)[0], ["hr"], passed_per_domain=10, extra={"tasks_expected": 50})
        a = bi.ab_attempts(self.base, row)
        self.assertEqual((a[1]["scored"], sum(a[1]["tasks"].values())), (300, 5 * 30 + 10))


if __name__ == "__main__":
    unittest.main()
