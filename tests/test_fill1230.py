"""2026-12-30 ~19:40 queue filler (user ~17:40: fill the GPUs with useful work, only for rows shown by default): tier
"fill1230", DeepSWE / TB 2.1 attempts 2-3 (Sabi-Noema Q8_0; LFM3 QAD-Q4_0 TB 2.1 only) and TB 4.1 attempt 1 of the three
DeepSeek-V4.1-Flash max rows."""
import unittest

from harbor_hf import models
from scripts import queue_suites as q
from scripts.build_leaderboard import runs
from scripts.verify import logic as L, rules as R


def env(s):
    return dict(x.split("=", 1) for x in s.split())


def spec(key, **kw):
    return {"labels": {"queue": key}, "env": {}, **kw}


class Fill1230Test(unittest.TestCase):
    def test_rows(self):
        self.assertEqual(q.FILL_1230_REP, ["sabi15-q8"])
        self.assertEqual(q.FILL_1230_TB21, ["lfm3-qadq40"])
        self.assertEqual(q.FILL_1230_TB41, ["dsf-q2kxl-max", "dsfgsq-iq1m-max", "dsf-iq1s-max"])
        for a in (2, 3):
            self.assertEqual([k for k, _, _ in q.SUITES[f"rep{a}fill-deepswe-pi"]["rows"]], ["sabi15-q8"])
            self.assertEqual([k for k, _, _ in q.SUITES[f"rep{a}fill-tb21-pi"]["rows"]], ["sabi15-q8", "lfm3-qadq40"])

    def test_shown_rows_only(self):
        hidden = (*q.PRUNED_1228_ROWS, *q.TIED_1228_ROWS, *q.SKIP_1228_ROWS, *q.DROP_1228_ROWS, *q.KEEP_1230_ROWS)
        for k in (*q.FILL_1230_REP, *q.FILL_1230_TB21, *q.FILL_1230_TB41):
            self.assertNotIn(k, hidden)
            self.assertNotIn(L.effort_base(k), (*q.PRUNED_1228_ROWS, *q.KEEP_1230_ROWS))
            self.assertFalse(k.startswith(q.OFF_QUEUE), k)
            self.assertFalse(R.matches(R.OFF_ROWS, k), k)
            self.assertFalse(k.startswith("api-"), k)  # no paid API work
        for s in q.FILL_1230_SUITES:
            self.assertFalse([x for x in q.OFF_KEYS if x.startswith(s + "__")], s)

    def test_same_spec_as_first_attempt(self):
        first = {k: s for suite in ("rq-deepswe-pi", "rq-tb21-pi", "lfm3-tb21-pi", "effort-dsf-tb21-pi")
                 for k, s, _ in q.SUITES[suite]["rows"]}
        for s in q.FILL_1230_SUITES:
            for k, st, p in q.SUITES[s]["rows"]:
                self.assertEqual(st, first[k], (s, k))
                self.assertEqual(p, 1)
        for a in (2, 3):
            self.assertEqual(q.SUITES[f"rep{a}fill-deepswe-pi"]["env"], q.SUITES["rq-deepswe-pi"]["env"])
            self.assertEqual(q.SUITES[f"rep{a}fill-tb21-pi"]["env"], q.SUITES["rq-tb21-pi"]["env"])
            self.assertEqual(q.SUITES[f"rep{a}fill-tb21-pi"]["env"], q.SUITES["lfm3-tb21-pi"]["env"])
            self.assertTrue(q.SUITES[f"rep{a}fill-deepswe-pi"]["row_tasks"])
            self.assertEqual(q.SUITES[f"rep{a}fill-deepswe-pi"]["max_part"], 29)
        e = env(q.SUITES["fill1230-tb41-pi"]["env"])
        self.assertEqual((e["BENCHMARK"], e["TB_REVISION"], e["JOB_TIMEOUT"]), ("terminal-bench", "v4.1.0", "48h"))
        self.assertEqual(q.SUITES["fill1230-tb41-pi"]["subset"], "terminal-bench-4.1-50.txt")
        flav = {k: env(s)["JOB_FLAVOR"] for k, s, _ in q.SUITES["fill1230-tb41-pi"]["rows"]}
        self.assertEqual(flav, {"dsf-q2kxl-max": "h200x2", "dsfgsq-iq1m-max": "h200x2", "dsf-iq1s-max": "rtx-pro-6000x2"})
        self.assertTrue(all(env(s)["REASONING_EFFORT"] == "max" for _, s, _ in q.SUITES["fill1230-tb41-pi"]["rows"]))
        for s in q.FILL_1230_SUITES:
            self.assertFalse(q.SUITES[s].get("priority"), s)
            self.assertFalse(q.SUITES[s].get("defer"), s)
            self.assertTrue(env(q.SUITES[s]["env"])["TRACES_REPO"].startswith("OpenEvals/"), s)
        self.assertEqual(env(models.rows("lfm3-qadq40")[0][1])["N_CONCURRENT"], "8")  # unchanged from its first attempt

    def test_job_names_read_by_boards(self):
        for a in (2, 3):
            self.assertEqual(q.SUITES[f"rep{a}fill-deepswe-pi"]["job_prefix"], f"rep{a}-deepswe-pi")
            self.assertEqual(q.SUITES[f"rep{a}fill-tb21-pi"]["job_prefix"], f"rep{a}-tb21-pi")
        self.assertEqual(q.SUITES["fill1230-tb41-pi"]["job_prefix"], "gap3-tb41-pi")
        self.assertIn("gap3-tb41-pi", runs.BOARDS["tb41"]["suites"])
        self.assertNotIn("gap3-tb41-pi", runs.SUITE_ROWS)

    def test_order(self):
        for s in q.FILL_1230_SUITES:
            self.assertEqual(L.queue_category(s), "fill1230", s)
        names = [n for n, _ in R.QUEUE_ORDER]
        self.assertEqual(names.index("fill1230"), names.index("requests") + 1)
        self.assertEqual(names[-4:], ["new1229", "cov3gsq", "tb41-gsq", "strata"])  # Hy4.1 GSQ tier, then Strata last (2027-01-02)
        self.assertEqual(L.queue_category("rep3-tb41-pi"), "tb41")
        self.assertEqual(L.queue_category("gap4-tb41-res-fix"), "tb41")
        good = [spec("ab-pi-rep3__a"), spec("rep3-deepswe-pi__b-1"), spec("gap4-tb41-res-fix__c"), spec("ud35-tb41-pi__d"),
                spec("rep2fill-deepswe-pi__sabi15-q8-1"), spec("rep2fill-tb21-pi__lfm3-qadq40"),
                spec("fill1230-tb41-pi__dsf-q2kxl-max"), spec("new1229-tb21-pi__e")]
        self.assertEqual(L.order_violations(good), [])
        self.assertEqual(len(L.order_violations([spec("fill1230-tb41-pi__x"), spec("ud35-tb41-pi__d")])), 1)
        self.assertEqual(len(L.order_violations([spec("new1229-tb21-pi__e"), spec("rep3fill-tb21-pi__x")])), 1)

    def test_attempts_and_exceptions(self):
        self.assertEqual([L.attempt_of(s) for s in q.FILL_1230_SUITES], [2, 2, 3, 3, 1])
        self.assertEqual(L.bench_of_name("rep2fill-deepswe-pi__sabi15-q8-1"), "deepswe")
        self.assertEqual(L.bench_of_name("rep3fill-tb21-pi__lfm3-qadq40"), "tb21")
        self.assertEqual(L.bench_of_name("fill1230-tb41-pi__dsf-q2kxl-max"), "tb41")
        for a in (2, 3):
            self.assertTrue(L.top30_exception(f"rep{a}fill-deepswe-pi", "sabi15-q8", []))
            self.assertIsNone(L.top30_exception(f"rep{a}fill-deepswe-pi", "lfm3-qadq40", []))
            for k in ("sabi15-q8", "lfm3-qadq40"):
                self.assertTrue(L.top30_exception(f"rep{a}fill-tb21-pi", k, []))
            self.assertIsNone(L.top30_exception(f"rep{a}fill-tb21-pi", "qwen4-q4", []))


if __name__ == "__main__":
    unittest.main()
