"""2026-12-30 ~21:40 (user ~21:15, "Yes to both"): (A) the provisional v0.3 rows' top-effort twins get the work that makes them
rankable (tier "prov1230"); (B) the three Ora 2.5bpw runs that used the v2 file count for muse15ora-2p5v2, not the old row;
the Puli 1.5 DeepSWE attempt-3 stop-list prefix is folded into OFF_KEYS."""
import json
import sys
import tempfile
import unittest
from pathlib import Path

from harbor_hf import models
from harbor_hf.run_index import RunIndex
from scripts import build_ab_json as ab
from scripts import build_index_json as B
from scripts import queue_suites as q
from scripts.build_leaderboard import runs
from scripts.verify import logic as L, rules as R

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
import space_ora_v2_note as note  # noqa: E402


def env(s):
    return dict(x.split("=", 1) for x in s.split())


def spec(key, **kw):
    return {"labels": {"queue": key}, "env": {}, **kw}


class Prov1230Test(unittest.TestCase):
    def test_twins(self):
        self.assertEqual(q.PROV_1230_ROWS, {"nemogsq-iq2xxs": "nemogsq-iq2xxs-max", "nvfp4": "nvfp4-xhigh",
                                            "inkling-q4": "inkling-q4-xhigh"})
        for base, twin in q.PROV_1230_ROWS.items():
            self.assertEqual(L.effort_base(twin), base)
            self.assertIn(twin, models.load())
        self.assertEqual(q.PROV_1230_REP, ["nvfp4-xhigh", "inkling-q4-xhigh"])
        self.assertEqual([k for k, _, _ in q.SUITES["prov1230-deepswe-pi-a1"]["rows"]], ["nvfp4-xhigh"])
        for a in (2, 3):
            for b in ("deepswe", "tb21"):
                self.assertEqual([k for k, _, _ in q.SUITES[f"rep{a}prov-{b}-pi"]["rows"]], ["nvfp4-xhigh", "inkling-q4-xhigh"])

    def test_shown_rows_only(self):
        hidden = (*q.PRUNED_1228_ROWS, *q.TIED_1228_ROWS, *q.SKIP_1228_ROWS, *q.DROP_1228_ROWS, *q.KEEP_1230_ROWS)
        for k in q.PROV_1230_ROWS.values():
            self.assertNotIn(k, hidden)
            self.assertNotIn(L.effort_base(k), hidden)
            self.assertFalse(k.startswith("api-"), k)  # no paid API work
        for s in q.PROV_1230_SUITES:
            self.assertFalse([x for x in q.OFF_KEYS if x.startswith(s + "__")], s)

    def test_same_spec_as_attempt_1(self):
        first = {k: (s, p) for f in ("qwen4", "inkling") for k, s, p in q.SUITES[f"effort-{f}-deepswe-pi"]["rows"]}
        tb = {k: (s, p) for f in ("qwen4", "inkling") for k, s, p in q.SUITES[f"effort-{f}-tb21-pi"]["rows"]}
        for s in q.PROV_1230_SUITES:
            for k, st, p in q.SUITES[s]["rows"]:
                self.assertEqual((st, p), (tb if "tb21" in s else first)[k], (s, k))
                self.assertEqual(env(st)["REASONING_EFFORT"], "xhigh")
            self.assertFalse(q.SUITES[s].get("priority"), s)
            self.assertFalse(q.SUITES[s].get("defer"), s)
            self.assertTrue(env(q.SUITES[s]["env"])["TRACES_REPO"].startswith("OpenEvals/"), s)
        flav = {k: env(s)["JOB_FLAVOR"] for k, s, _ in q.SUITES["rep2prov-tb21-pi"]["rows"]}
        self.assertEqual(flav, {"nvfp4-xhigh": "rtx-pro-6000", "inkling-q4-xhigh": "h200"})
        for a in (2, 3):
            self.assertEqual(q.SUITES[f"rep{a}prov-deepswe-pi"]["env"], q.SUITES["effort-qwen4-deepswe-pi"]["env"])
            self.assertEqual(q.SUITES[f"rep{a}prov-tb21-pi"]["env"], q.SUITES["effort-inkling-tb21-pi"]["env"])
            self.assertTrue(q.SUITES[f"rep{a}prov-deepswe-pi"]["row_tasks"])
            self.assertEqual(q.SUITES[f"rep{a}prov-deepswe-pi"]["max_part"], 29)
        fix = q.SUITES["prov1230-deepswe-pi-a1"]
        self.assertTrue(fix["fix"])
        self.assertEqual(fix["fix_prefix"], "effort-qwen4-deepswe-pi")  # job effort-qwen4-deepswe-pi-nvfp4-xhigh-fix
        self.assertTrue(fix["env"].startswith(q.SUITES["effort-qwen4-deepswe-pi"]["env"] + " HF_JOBS_TASK_FLAVORS="))
        self.assertEqual(sorted(env(fix["env"])["HF_JOBS_TASK_FLAVORS"].split(",")),
                         sorted(f"{t}=cpu-xl" for t in q.PROV_1230_FIX_TASKS))

    def test_job_names_read_by_boards(self):
        for a in (2, 3):
            self.assertEqual(q.SUITES[f"rep{a}prov-deepswe-pi"]["job_prefix"], f"rep{a}-deepswe-pi")
            self.assertEqual(q.SUITES[f"rep{a}prov-tb21-pi"]["job_prefix"], f"rep{a}-tb21-pi")
        idx = RunIndex(["effort-qwen4-deepswe-pi-nvfp4-xhigh-1", "effort-qwen4-deepswe-pi-nvfp4-xhigh-fix",
                        "rep2-deepswe-pi-nvfp4-xhigh-1", "rep3-tb21-pi-inkling-q4-xhigh"])
        self.assertEqual(runs.deepswe_runs("nvfp4-xhigh", 1, idx),
                         ["effort-qwen4-deepswe-pi-nvfp4-xhigh-1", "effort-qwen4-deepswe-pi-nvfp4-xhigh-fix"])
        self.assertEqual(runs.deepswe_runs("nvfp4-xhigh", 2, idx), ["rep2-deepswe-pi-nvfp4-xhigh-1"])
        self.assertEqual(runs.tb21_runs("inkling-q4-xhigh", "effort-inkling-tb21-pi-inkling-q4-xhigh", 3, idx),
                         ["rep3-tb21-pi-inkling-q4-xhigh"])

    def test_published_twins(self):
        self.assertIn("nemogsq-iq2xxs-max", runs.SUITE_ROWS["effort-nemo-tb21-pi"])
        self.assertIn("inkling-q4-xhigh", runs.SUITE_ROWS["effort-inkling-tb21-pi"])
        self.assertNotIn("nvfp4-xhigh", runs.SUITE_ROWS["effort-qwen4-tb21-pi"])  # waits for its DeepSWE attempt-1 fix

    def test_order(self):
        for s in q.PROV_1230_SUITES:
            self.assertEqual(L.queue_category(s), "prov1230", s)
        names = [n for n, _ in R.QUEUE_ORDER]
        self.assertEqual(names.index("prov1230"), names.index("fill1230") + 1)
        self.assertEqual(names[-4:], ["new1229", "cov3gsq", "tb41-gsq", "strata"])  # Hy4.1 GSQ tier, then Strata last (2027-01-02)
        good = [spec("rep3fill-tb21-pi__sabi15-q8"), spec("prov1230-deepswe-pi-a1__nvfp4-xhigh"),
                spec("rep2prov-deepswe-pi__inkling-q4-xhigh-1"), spec("rep3prov-tb21-pi__nvfp4-xhigh"),
                spec("new1229-tb21-pi__e")]
        self.assertEqual(L.order_violations(good), [])
        self.assertEqual(len(L.order_violations([spec("rep2prov-tb21-pi__x"), spec("fill1230-tb41-pi__y")])), 1)
        self.assertEqual(len(L.order_violations([spec("new1229-tb21-pi__e"), spec("rep3prov-tb21-pi__x")])), 1)

    def test_attempts_and_exceptions(self):
        self.assertEqual([L.attempt_of(s) for s in q.PROV_1230_SUITES], [1, 2, 2, 3, 3])
        self.assertEqual([L.bench_of_name(s) for s in q.PROV_1230_SUITES], ["deepswe", "deepswe", "tb21", "deepswe", "tb21"])
        self.assertTrue(L.top30_exception("prov1230-deepswe-pi-a1", "nvfp4-xhigh", []))
        self.assertIsNone(L.top30_exception("prov1230-deepswe-pi-a1", "inkling-q4-xhigh", []))
        for a in (2, 3):
            for b in ("deepswe", "tb21"):
                for k in ("nvfp4-xhigh", "inkling-q4-xhigh"):
                    self.assertTrue(L.top30_exception(f"rep{a}prov-{b}-pi", k, []))
                self.assertIsNone(L.top30_exception(f"rep{a}prov-{b}-pi", "nvfp4", []))

    def test_puli_attempt3_off(self):
        for i in (1, 2, 3, 4):
            self.assertIn(f"rep3-deepswe-pi__puli15-{i}", q.OFF_KEYS)
        self.assertNotIn("puli15", [k for s in q.PROV_1230_SUITES for k, _, _ in q.SUITES[s]["rows"]])


OLD_TB = ["rq-tb21-pi-muse15ora-2p5", "rep2-tb21-pi-muse15ora-2p5", "rep3-tb21-pi-muse15ora-2p5", "ora2-tb21-pi-muse15ora-2p5v2"]


def ab_run(local, run, passed=1):
    d = local / run / "attempt-1"
    d.mkdir(parents=True)
    for dom in ab.DOMAINS:
        (d / f"{dom}.json").write_text(json.dumps([{"name": f"{dom}-{i}", "passed": i < passed, "score": 1.0}
                                                   for i in range(ab.PER_DOMAIN)]))
    (d / "summary.json").write_text(json.dumps({"harness": "pi", "subset": ab.SUBSET, "revision": ab.REVISION}))


class OraV2RunsTest(unittest.TestCase):
    def test_tb21_attempts(self):
        idx = RunIndex(OLD_TB)
        old = [runs.tb21_runs("muse15ora-2p5", "rq-tb21-pi-muse15ora-2p5", n, idx) for n in (1, 2, 3)]
        self.assertEqual(old, [["rq-tb21-pi-muse15ora-2p5"], ["rep2-tb21-pi-muse15ora-2p5"], []])
        v2 = [runs.tb21_runs("muse15ora-2p5v2", "ora2-tb21-pi-muse15ora-2p5v2", n, idx) for n in (1, 2, 3)]
        self.assertEqual(v2, [["rep3-tb21-pi-muse15ora-2p5"], ["ora2-tb21-pi-muse15ora-2p5v2"], []])
        # the TB 2.1 board reads the v2 row's attempt 1 from the moved run
        self.assertEqual(runs.first_attempt_runs("tb21", "muse15ora-2p5v2", "ora2-tb21-pi-muse15ora-2p5v2")[0],
                         "rep3-tb21-pi-muse15ora-2p5")
        # no run counts for both rows
        flat = lambda k, f: {x for n in (1, 2, 3) for x in runs.tb21_runs(k, f, n, idx)}  # noqa: E731
        self.assertFalse(flat("muse15ora-2p5", "rq-tb21-pi-muse15ora-2p5") & flat("muse15ora-2p5v2", "ora2-tb21-pi-muse15ora-2p5v2"))
        # other rows unchanged
        self.assertEqual(runs.tb21_runs("muse15ora-3p1", "rq-tb21-pi-muse15ora-3p1", 3, RunIndex(["rep3-tb21-pi-muse15ora-3p1"])),
                         ["rep3-tb21-pi-muse15ora-3p1"])

    def test_ab_attempts(self):
        with tempfile.TemporaryDirectory() as t:
            local = Path(t)
            for run in ("ab-pi-frontier-muse15ora-2p5", "ab-pi-rep2-muse15ora-2p5", "ab-pi-rep3-muse15ora-2p5"):
                ab_run(local, run)
            old = B.ab_attempts(local, "muse15ora-2p5")
            self.assertEqual([a["runs"] for a in old], [["ab-pi-frontier-muse15ora-2p5"]])
            v2 = B.ab_attempts(local, "muse15ora-2p5v2")
            self.assertEqual([a["runs"] for a in v2], [["ab-pi-rep2-muse15ora-2p5"], ["ab-pi-rep3-muse15ora-2p5"]])
            self.assertTrue(all(a["tasks"] is not None for a in v2))
            ab_run(local, "ab-pi-ora2-muse15ora-2p5v2")
            self.assertEqual(len(B.ab_attempts(local, "muse15ora-2p5v2")), 3)

    def test_ab_board_row(self):
        spec_runs = {k: r for k, _, r in ab.rows_spec()}
        self.assertEqual(spec_runs["muse15ora-2p5v2"][0], "ab-pi-rep2-muse15ora-2p5")
        self.assertEqual(spec_runs["muse15ora-2p5"][0], "ab-pi-frontier-muse15ora-2p5")

    def test_v2_specs_kept(self):
        # v2's own TB 2.1 run is its attempt 2 and its own AutomationBench run its attempt 3: both specs stay queued
        self.assertEqual(q.ORA2_SUITES, ("ora2-deepswe-pi", "ora2-tb21-pi", "ab-pi-ora2"))
        self.assertEqual(ab.ATTEMPT_RUNS["muse15ora-2p5v2"][3], ["ab-pi-ora2-muse15ora-2p5v2"])
        self.assertEqual(runs.TB21_ATTEMPT_RUNS["muse15ora-2p5v2"][2][0], "ora2-tb21-pi-muse15ora-2p5v2")


class OraNoteTest(unittest.TestCase):
    HTML = '<script>\n  const DS_ROW_NOTES = [[/^Sabi-Noema-1\\.5 Q8_0 \\(llama\\.cpp\\b/, "TB 2.1"]];\n</script>'

    def test_replaces_the_published_note(self):
        published = self.HTML.replace("DS_ROW_NOTES = [", "DS_ROW_NOTES = [" + f"[{note.REGEX}, {json.dumps(note.OLD_NOTE)}], ")
        out = note.patch(published)
        self.assertNotIn(json.dumps(note.OLD_NOTE), out)
        self.assertEqual(out.count(json.dumps(note.NOTE)), 1)
        self.assertIn("Sabi-Noema", out)
        with self.assertRaises(SystemExit):
            note.patch(out)

    def test_text(self):
        self.assertIn("only", note.NOTE)
        self.assertNotIn("in progress", note.NOTE)
        self.assertNotRegex(note.NOTE, r"PR #|user|muse15ora|discussion")


if __name__ == "__main__":
    unittest.main()
