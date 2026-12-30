"""AutomationBench attempts rebuilt from the job log (2026-12-30, Sabi's ab-pi-rep2 / ab-pi-rep3 at their 48 h limits):
scripts/ab_from_log.py, the <run>-joblog fill run in build_ab_json.fix_runs / build_index_json.ab_attempts, and the one-job-per-
domain fix suites ab-pi-rep2-fix / ab-pi-rep3-fix."""
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))
from scripts import ab_from_log as L  # noqa: E402
from scripts import build_ab_json as ab  # noqa: E402
from scripts import build_index_json as bi  # noqa: E402
from test_build_ab_json import write_run  # noqa: E402

ROW = "sabi15-q8"
REP2 = f"ab-pi-rep2-{ROW}"
NAMES = {d: [f"{d}.t{i:02d}" for i in range(50)] for d in ab.DOMAINS}
SUB, DIGEST = L.subset_of(NAMES)


def task_line(name, passed=True, stop="stop"):
    return (f"TASK {name} score={1.0 if passed else 0.5:.3f} passed={passed} steps=7 tool_calls=9 compactions=0 "
            f"last_stop={stop} (1/50, pass 1/1)")


def log_text(done: dict[str, int], fail_every=2, extra=()):
    """A job log whose first done[d] tasks (subset order) of each domain finished; every fail_every-th one failed."""
    lines = ["Running harbor-hf-jobs @ abc", "AutomationBench (pi) on org/model-Q8_0 at http://127.0.0.1:8080/v1 (llama.cpp), "
             "effort template default", f"Tasks: 300 in subset {DIGEST}"]
    for d, n in done.items():
        lines += [task_line(t, passed=i % fail_every != 0) for i, t in enumerate(SUB[d][:n])]
    return "\n".join(lines + list(extra)) + "\n"


class ParseTest(unittest.TestCase):
    def test_task_lines(self):
        p = L.parse_log(log_text({"hr": 3}, extra=["hr.t99: harness error RuntimeError: x",
                                                   'SUMMARY {"by_domain": {"operations": 50.0}}']))
        self.assertEqual((p["subset"], p["n_tasks"], p["agent"], p["provider"]), (DIGEST, 300, "pi", "llama.cpp"))
        self.assertEqual([t["name"] for t in p["tasks"]], SUB["hr"][:3])
        self.assertEqual([t["passed"] for t in p["tasks"]], [False, True, False])
        self.assertEqual(p["tasks"][1]["score"], 1.0)
        self.assertEqual((p["tasks"][0]["steps"], p["tasks"][0]["num_tool_calls"], p["tasks"][0]["last_stop"]), (7, 9, "stop"))
        self.assertEqual(p["harness_errors"], ["hr.t99"])
        self.assertEqual(p["summary_domains"], {"operations"})

    def test_refusal(self):
        p = L.parse_log(task_line("hr.t00", passed=False, stop="refusal") + "\n" + task_line("hr.t01", stop="-"))
        self.assertEqual([t["died_on_refusal"] for t in p["tasks"]], [True, False])
        self.assertIsNone(p["tasks"][1]["last_stop"])


class BuildTest(unittest.TestCase):
    def build(self, text, uploaded=frozenset(), row=ROW, suite="ab-pi-rep2-fix", run=REP2):
        with mock.patch.object(ab, "SUBSET", DIGEST):
            return L.build(text, run, suite, row, NAMES, set(uploaded), job_id="j1", revision=ab.REVISION)

    def test_rebuilds_unuploaded_domains_only(self):
        text = log_text({"operations": 50, "hr": 20, "sales": 50, "finance": 0})
        res, summary, fix = self.build(text, uploaded={"operations"})
        self.assertNotIn("operations", res)  # uploaded: never rebuilt
        self.assertEqual({d: len(ts) for d, ts in res.items()}, {"hr": 20, "sales": 50})
        self.assertTrue(all(t["source"] == "job-log" and t["job_id"] == "j1" for ts in res.values() for t in ts))
        self.assertTrue(all(t[k] is None for ts in res.values() for t in ts for k in L.NOT_IN_LOG))
        self.assertEqual(set(summary["missing"]), {"finance", "hr", "marketing", "support"})
        self.assertEqual(summary["missing"]["hr"], SUB["hr"][20:])
        self.assertEqual((summary["tasks"], summary["tasks_expected"], summary["source"]), (70, 70, "job-log"))
        self.assertEqual(summary["fix_runs"], [f"{REP2}-fix-{i}" for i in range(1, 5)])
        self.assertEqual(list(summary["fix_domains"].values()), ["finance", "hr", "marketing", "support"])
        self.assertEqual(fix[ROW], [t for d in ab.DOMAINS for t in summary["missing"].get(d, [])])
        self.assertEqual(len(fix[ROW]), 300 - 50 - 70)

    def test_refusals(self):
        with self.assertRaises(SystemExit):  # not a subset task
            self.build(log_text({"hr": 1}) + task_line("hr.zzz") + "\n")
        with self.assertRaises(SystemExit):  # the same task twice
            self.build(log_text({"hr": 2}) + task_line(SUB["hr"][0]) + "\n")
        with self.assertRaises(SystemExit):  # other subset
            self.build(log_text({"hr": 1}).replace(DIGEST, "0" * 12))
        with self.assertRaises(SystemExit):  # a token in the log
            self.build(log_text({"hr": 1}) + "hf_" + "a" * 34 + "\n")
        with self.assertRaises(SystemExit):  # the names given are not the subset
            L.build(log_text({"hr": 1}), REP2, "ab-pi-rep2-fix", ROW, NAMES, set())

    def test_nothing_missing(self):
        res, summary, fix = self.build(log_text({d: 50 for d in ab.DOMAINS}))
        self.assertEqual((summary["tasks"], summary["fix_runs"], fix), (300, [], {}))

    def test_dsfgsq_hr_only_fix_keeps_its_name(self):
        from scripts.queue_build import plan_parts
        from scripts.queue_suites import SUITES
        parts = list(plan_parts("ab-pi-rep3-fix", SUITES["ab-pi-rep3-fix"], fix={"dsfgsq-iq1m-max": SUB["hr"]}))
        self.assertEqual([(p[2], p[3], len(p[4])) for p in parts], [("dsfgsq-iq1m-max", "ab-pi-rep3-dsfgsq-iq1m-max-fix", 50)])


class AttemptTest(unittest.TestCase):
    """The index's attempt 2 of sabi15-q8: uploaded domains + the job-log rebuild + the fix runs it names reach 300/300."""

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.base = Path(tmp.name)
        write_run(self.base, f"ab-pi-rest-{ROW}", ab.DOMAINS, names=NAMES)  # attempt 1 complete
        self.fix1 = mock.patch.dict(ab.FIX_RUNS, {ROW: {2: [REP2 + ab.JOBLOG_SUFFIX]}})
        self.fix1.start()
        self.addCleanup(self.fix1.stop)

    def joblog(self, done, uploaded=()):
        with mock.patch.object(ab, "SUBSET", DIGEST):
            res, summary, fix = L.build(log_text(done), REP2, "ab-pi-rep2-fix", ROW, NAMES, set(uploaded), "j1", ab.REVISION)
        summary["subset"] = ab.SUBSET  # the synthetic names have their own digest; real ones match ab.SUBSET
        L.write(self.base, REP2, res, summary, "log")
        return summary, fix

    def fixes(self, summary, upto=None, passed=0):
        for run in summary["fix_runs"][:upto]:
            dom = summary["fix_domains"][run]
            names = {dom: summary["missing"][dom]}
            write_run(self.base, run, [dom], names=names, passed_per_domain=passed,
                      extra={"tasks_expected": len(names[dom])})

    def attempt2(self):
        a = bi.ab_attempts(self.base, ROW)
        self.assertEqual(len(a), 2)
        return a[1]

    def test_no_attempt_until_something_exists(self):
        self.assertEqual(len(bi.ab_attempts(self.base, ROW)), 1)

    def test_nothing_uploaded_joblog_and_fixes(self):
        summary, _ = self.joblog({"hr": 20, "sales": 50, "finance": 3})
        a = self.attempt2()
        self.assertEqual((a["scored"], a["tasks"]), (73, None))  # fix runs not there yet: not complete
        self.assertEqual(a["runs"], [REP2 + ab.JOBLOG_SUFFIX])
        self.fixes(summary, upto=2)
        self.assertIsNone(self.attempt2()["tasks"])
        self.fixes(summary)
        a = self.attempt2()
        self.assertEqual(a["scored"], 300)
        self.assertEqual(len(a["tasks"]), 300)
        # log tasks: every 2nd failed (i % 2 == 0); fix tasks all failed
        self.assertEqual(sum(a["tasks"].values()), 10 + 25 + 1)
        self.assertEqual(a["runs"], [REP2 + ab.JOBLOG_SUFFIX] + summary["fix_runs"])
        self.assertEqual(a["provider"], "local/llama.cpp")

    def test_uploaded_domain_wins(self):
        write_run(self.base, REP2, ["operations"], names=NAMES, passed_per_domain=50, summary=False)
        summary, _ = self.joblog({"operations": 50, "hr": 10}, uploaded={"operations"})
        self.assertNotIn("operations", summary["rebuilt"])
        self.fixes(summary, passed=50)
        a = self.attempt2()
        self.assertEqual(a["scored"], 300)
        self.assertTrue(all(a["tasks"][f"operations/{t}"] for t in NAMES["operations"]))
        self.assertEqual(a["runs"][:2], [REP2, REP2 + ab.JOBLOG_SUFFIX])

    def test_fix_runs_lookup_reads_the_summary(self):
        self.assertEqual(ab.fix_runs(ROW, 2), [REP2 + ab.JOBLOG_SUFFIX])
        self.assertEqual(ab.fix_runs(ROW, 2, self.base), [REP2 + ab.JOBLOG_SUFFIX])  # not uploaded yet
        summary, _ = self.joblog({"hr": 1})
        self.assertEqual(ab.fix_runs(ROW, 2, self.base), [REP2 + ab.JOBLOG_SUFFIX] + summary["fix_runs"])
        self.assertEqual(len(summary["fix_runs"]), 6)

    def test_not_a_joblog_summary_is_refused(self):
        write_run(self.base, REP2 + ab.JOBLOG_SUFFIX, ["hr"], names=NAMES)  # an ordinary run summary under the joblog name
        with self.assertRaises(SystemExit):
            ab.fix_runs(ROW, 2, self.base)


class LiveConfigTest(unittest.TestCase):
    def test_fix_runs_and_suites(self):
        from scripts.queue_suites import SUITES
        from scripts.verify import logic as V
        self.assertEqual(ab.FIX_RUNS[ROW][2], [REP2 + "-joblog"])
        self.assertEqual(ab.FIX_RUNS[ROW][3], [f"ab-pi-rep3-{ROW}-joblog"])
        for n in (2, 3):
            cfg, base = SUITES[f"ab-pi-rep{n}-fix"], SUITES[f"ab-pi-rep{n}"]
            self.assertTrue(cfg["fix"] and cfg["priority"] and cfg["split_domains"])
            self.assertEqual(cfg["env"], base["env"].replace("JOB_TIMEOUT=48h", "JOB_TIMEOUT=24h"))
            self.assertIn([r for r in base["rows"] if r[0] == ROW][0], cfg["rows"])
            self.assertEqual(V.attempt_of(f"ab-pi-rep{n}-fix"), n)
            self.assertEqual(V.queue_category(f"ab-pi-rep{n}-fix"), "fix")
        # + dsf-iq1s-max (2026-12-30 ~08:30: attempt 3's hr and sales per domain, tests/test_ab_domain_split.py)
        self.assertEqual([r[0] for r in SUITES["ab-pi-rep3-fix"]["rows"]], ["dsfgsq-iq1m-max", ROW, "dsf-iq1s-max"])


if __name__ == "__main__":
    unittest.main()
