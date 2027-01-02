"""2026-12-30 ~22:15 (user: "Yes, queue it all including the Qwen4 repeats"): three attempts on DeepSWE, TB 2.1, TB 4.1 and
AutomationBench for every row shown by default (tiers cov3a / cov3gsq / cov3b, fix suites), TB 4.1 as a 3-attempt board, and
the Qwen4 (API, xhigh) repeats as hand-launched CPU specs."""
import json
import unittest

from harbor_hf.run_index import RunIndex
from scripts import queue_build as qb, queue_suites as q
from scripts.build_leaderboard import runs
from scripts.verify import logic as L, rules as R


def env(s):
    return dict(x.split("=", 1) for x in s.split())


def spec(key, **kw):
    return {"labels": {"queue": key}, "env": {}, **kw}


def rows(s):
    return [k for k, _, _ in q.SUITES[s]["rows"]]


def prio(keys):
    """keys with PRIO_0101_ROWS moved up to just before the first SPR_ROWS row (tests/test_om_index2_prio_0101.py)."""
    up = [k for k in keys if k in q.PRIO_0101_ROWS]
    rest = [k for k in keys if k not in q.PRIO_0101_ROWS]
    i = next(n for n, k in enumerate(rest) if k in q.SPR_ROWS)
    return rest[:i] + up + rest[i:]


class Coverage3Test(unittest.TestCase):
    def test_rows(self):
        new = ["nemoflash-mxfp4", "gemma426-q4kxl"]
        for a in (2, 3):
            # Ora 1.9bpw-OR EXL3 (2026-12-31, tests/test_ora19_1231.py): attempts 2-3 on all three index benchmarks
            # NemoChonk-Nano EXL3 x2 + Gemma 4 QAT (2026-12-31 ~13:15, tests/test_ngq_1231.py): the same three
            ngq = ["nemoexl3-2p12", "nemoexl3-3p12", "gemma426qat-q4kxl"]
            # the six Space-request rows (2026-12-31 ~15:30, tests/test_spr_1231.py): the same three
            ngq += list(q.SPR_ROWS)
            # + Nemotron Labs Cascade 3 + GLM-5.3-Flash (2026-12-31 ~15:15, tests/test_c3g_1231.py): the same three
            ngq += ["cascade3-lfq4kxl", "glm53f-q2kxl"]
            # + Dory2.0 4B BF16 at 4 loops (2026-12-31 ~14:50, tests/test_dory2_1231.py): the same three
            ngq += list(q.DORY_ROWS)
            # + Ora Qwen4 3.5bpw v2 (2026-12-31 ~17:45, tests/test_o35_1231.py): the same three
            ngq += list(q.O35_ROWS)
            # + Ora Qwen4 2.6bpw v2 (2027-01-01 ~20:30, tests/test_o26_0101.py): the same three
            ngq += list(q.O26_ROWS)
            # Cascade 3, Dory 2 and Ora 3.5bpw ahead of the Space-request rows (user 2027-01-01 ~11:30, PRIO_0101_ROWS)
            ngq = prio(ngq)
            self.assertEqual(rows(f"rep{a}cov3-deepswe-pi"), new + ["muse15ora-2p5v2", "muse15ora-1p9or"] + ngq)
            # Ora v2: TB 2.1 attempts 1-2 mapped/queued (runs.TB21_ATTEMPT_RUNS), so only attempt 3; AB 1-3 mapped/queued
            self.assertEqual(rows(f"rep{a}cov3-tb21-pi"),
                             new + (["muse15ora-2p5v2"] if a == 3 else []) + ["muse15ora-1p9or"] + ngq)
            self.assertEqual(rows(f"ab-pi-rep{a}cov3"), new + ["muse15ora-1p9or"] + ngq)
            for s in (f"rep{a}cov3gsq-deepswe-pi", f"rep{a}cov3gsq-tb21-pi", f"ab-pi-rep{a}cov3gsq"):
                self.assertEqual(rows(s), ["hy41gsq-iq2xxs", "hy41gsq-iq2s"])
            self.assertEqual(rows(f"rep{a}cov3-tb41-pi"), prio(q.COV3_TB41_REP))
        self.assertEqual(rows("cov3-tb41-pi"), prio(q.COV3_TB41_A1))
        self.assertEqual(sorted(rows("rep2cov3-deepswe-pi-fix")), ["hy41acu-adq5q4", "puli15"])
        self.assertEqual(sorted(rows("cov3-tb41-pi-fix")), ["hy41f-int4", "muse15meta-nvfp4"])
        self.assertEqual(set(R.COV3_NEW_ROWS), set(q.COV3_NEW_A["nfg"] + q.COV3_NEW_A["ora2"] + q.COV3_NEW_GSQ
                                                   + q.COV3_NEW_A["ora19"] + q.COV3_NEW_A["ngq"] + q.COV3_NEW_A["spr"] + q.COV3_NEW_A["c3g"]
                                                   + q.COV3_NEW_A["dory"] + q.COV3_NEW_A["o35"] + q.COV3_NEW_A["o26"]))
        self.assertEqual(sorted(R.COV3_TB41_ROWS), sorted(q.COV3_TB41_REP))

    def test_rules_respected(self):
        hidden = (*q.PRUNED_1228_ROWS, *q.TIED_1228_ROWS, *q.SKIP_1228_ROWS, *q.DROP_1228_ROWS, *q.KEEP_1230_ROWS)
        deferred_tb41 = set(json.loads((runs.ROOT / "harbor_hf/benchmarks/deferred_low.json").read_text())["tb41"])
        for s in q.COV3_SUITES:
            for k in rows(s):
                self.assertNotIn(k, hidden, (s, k))
                self.assertFalse(k.startswith("api-"), (s, k))  # paid API work is hand-launched, never submitted
                if "tb41" in s:
                    self.assertNotIn(k, deferred_tb41, (s, k))
                    self.assertNotIn(L.effort_base(k), deferred_tb41, (s, k))  # nvfp4-xhigh / inkling-q4-xhigh stay out
            # the only cov3 keys off: Puli 1.5's TB 4.1 attempts 2 and 3 and Nanbeige 4.3 BF16's TB 4.1 attempt 2 (later-attempt
            # low score, folded from the stop list 2026-12-31 and 2027-01-01)
            self.assertEqual([x for x in q.OFF_KEYS if x.startswith(s + "__")],
                             {"rep2cov3-tb41-pi": [f"{s}__puli15", f"{s}__nanb43-bf16v"],
                              "rep3cov3-tb41-pi": [f"{s}__puli15"],
                              # Gemma 4 QAT's DeepSWE attempts 2-3 (user: "stop the Gemma QAT DeepSWE run"; 2027-01-01)
                              # ... and of MiniCPM5 / Spark-X2.6 / Ling-3.0-tiny (user 2027-01-01 ~14:05: DeepSWE set to 0)
                              **{f"rep{a}cov3-deepswe-pi": [f"rep{a}cov3-deepswe-pi__gemma426qat-q4kxl-{i}" for i in (1, 2, 3, 4)]
                                 + [f"rep{a}cov3-deepswe-pi__{k}-{i}" for k in ("minicpm5-q4km", "sparkx26-q4km", "ling3t-q6k",
                                                                                  "dory2-4b-bf16-loop4")  # ~16:40: Dory 2 too
                                    for i in (1, 2, 3, 4)]
                                 for a in (2, 3)},
                              # Ling-3.0-tiny's AutomationBench attempts 2-3 (set to 0, 2027-01-02; tests/test_ab_zero_0102.py)
                              **{f"ab-pi-rep{a}cov3": [f"ab-pi-rep{a}cov3__ling3t-q6k"] for a in (2, 3)}}.get(s, []), s)
            self.assertTrue(env(q.SUITES[s]["env"])["TRACES_REPO"].startswith("OpenEvals/"), s)
            self.assertFalse(q.SUITES[s].get("defer"), s)
        for k in ("lfm3-qadq40", "q38fn-q4", "qwen4ud35-q4kxl", "sabi15-q8", "flint-q4", "gemma4-q4kxl", "nvfp4-xhigh",
                  "inkling-q4-xhigh"):
            self.assertNotIn(k, R.COV3_TB41_ROWS)
        # Puli 1.5: only its DeepSWE attempt-2 fix; attempt 3 stays off
        self.assertNotIn("puli15", rows("rep2cov3-deepswe-pi") + rows("rep3cov3-deepswe-pi"))
        self.assertIn("rep3-deepswe-pi__puli15-1", q.OFF_KEYS)

    def test_same_spec_as_attempt_1(self):
        base = {k: (s, p) for k, s, p in q._NFG + q._ORA2 + q._NEW1229 + q._ORA19 + q._NGQ + q._SPR + q._C3G + q._DORY + q._O35 + q._O26}
        for a in (2, 3):
            for s in (f"rep{a}cov3-deepswe-pi", f"rep{a}cov3gsq-deepswe-pi"):
                for k, st, p in q.SUITES[s]["rows"]:
                    self.assertEqual((st, p), base[k], (s, k))
                self.assertTrue(q.SUITES[s]["row_tasks"])
                self.assertEqual(q.SUITES[s]["job_prefix"], f"rep{a}-deepswe-pi")
            for s in (f"rep{a}cov3-tb21-pi", f"rep{a}cov3gsq-tb21-pi"):
                for k, st, _ in q.SUITES[s]["rows"]:
                    self.assertEqual(st, base[k][0], (s, k))  # no speed prebench on repeats
                self.assertEqual(q.SUITES[s]["env"], q.SUITES["nfg-tb21-pi"]["env"])
                self.assertEqual(q.SUITES[s]["job_prefix"], f"rep{a}-tb21-pi")
            first_ab = {k: st for s in ("ab-pi-nfg", "ab-pi-new1229", "ab-pi-ora19", "ab-pi-ngq", "ab-pi-spr", "ab-pi-c3g", "ab-pi-dory", "ab-pi-o35", "ab-pi-o26") for k, st, _ in q.SUITES[s]["rows"]}
            for s in (f"ab-pi-rep{a}cov3", f"ab-pi-rep{a}cov3gsq"):
                for k, st, _ in q.SUITES[s]["rows"]:
                    self.assertEqual(st, first_ab[k], (s, k))
                self.assertEqual(q.SUITES[s]["job_prefix"], f"ab-pi-rep{a}")
                self.assertEqual(L.attempt_of(s), 1)  # suite name; jobs ab-pi-rep<n>-<row> are read as attempt n
        first41 = {k: st for s in ("fill1230-tb41-pi", "gap3-tb41-pi", "ud35-tb41-pi", "gap-tb41-pi", "gapnanb-tb41-pi")
                   for k, st, _ in q.SUITES[s]["rows"]}
        for a in (2, 3):
            s = f"rep{a}cov3-tb41-pi"
            self.assertEqual(q.SUITES[s]["job_prefix"], f"rep{a}-tb41-pi")
            self.assertEqual(q.SUITES[s]["env"], q.SUITES["rep3-tb41-pi"]["env"])
            self.assertEqual(q.SUITES[s]["subset"], "terminal-bench-4.1-50.txt")
            for k, st, _ in q.SUITES[s]["rows"]:
                if k in first41:
                    self.assertEqual(st, first41[k], k)
                else:
                    self.assertEqual(st, dict((r[0], r[1]) for r in q.SUITES["cov3-tb41-pi"]["rows"])[k], k)
        eff = {k: env(st).get("REASONING_EFFORT") for k, st, _ in q.SUITES["cov3-tb41-pi"]["rows"]}
        self.assertEqual(eff["nemogsq-iq2xxs-max"], "max")
        self.assertEqual(eff["nemoflash-mxfp4"], "max")
        self.assertEqual(eff["muse15ora-2p5v2"], "xhigh")

    def test_fixes(self):
        f = q.SUITES["rep2cov3-deepswe-pi-fix"]
        self.assertTrue(f["fix"] and f["priority"])
        self.assertEqual(f["fix_prefix"], "rep2-deepswe-pi")  # jobs rep2-deepswe-pi-<row>-fix
        self.assertEqual(f["env"], q.SUITES["rep2-deepswe-pi-fix"]["env"])
        t = q.SUITES["cov3-tb41-pi-fix"]
        self.assertTrue(t["fix"])
        self.assertFalse(t.get("priority"))  # TB 4.1 fixes stay in their tier
        self.assertEqual(t["fix_prefix"], "rep3-tb41-pi")
        self.assertEqual(L.queue_category("rep2cov3-deepswe-pi-fix"), "fix")
        self.assertEqual(L.queue_category("cov3-tb41-pi-fix"), "tb41-top")  # fixes of top-10 rows (2027-01-01)

    def test_queue_order(self):
        cats = [c for c, _ in R.QUEUE_ORDER]
        self.assertEqual(cats[-9:], ["prov1230", "cov3a", "tb41-top", "cov3a-low", "cov3b", "new1229", "cov3gsq", "tb41-gsq", "strata"])
        for s in q.COV3_SUITES_A:
            self.assertEqual(L.queue_category(s), "cov3a", s)
        for s in q.COV3_SUITES_GSQ:
            self.assertEqual(L.queue_category(s), "cov3gsq", s)
        for s in q.COV3_SUITES_B:
            self.assertEqual(L.queue_category(s), "tb41-top" if s == "cov3-tb41-pi-fix" else "cov3b", s)
        for s in ("rep2-tb41-pi", "rep3-tb41-pi", "gap3-tb41-pi", "ud35-tb41-pi", "rep2b-tb41-pi"):
            self.assertEqual(L.queue_category(s), "tb41", s)
        self.assertEqual(L.queue_category("fill1230-tb41-pi"), "fill1230")
        order = [spec("prov1230-deepswe-pi-a1__x"), spec("rep2cov3-deepswe-pi__x"), spec("rep3cov3-tb41-pi__x"),
                 spec("new1229-tb21-pi__x"), spec("rep2cov3gsq-tb21-pi__x"), spec("rep3cov3-tb41-pi__hy41gsq-iq2s")]
        self.assertEqual(L.order_violations(order), [])
        self.assertTrue(L.order_violations(list(reversed(order))))

    def test_top30_and_tb41_rules(self):
        self.assertTrue(L.top30_exception("rep2cov3-deepswe-pi", "nemoflash-mxfp4", []))
        self.assertTrue(L.top30_exception("ab-pi-rep3cov3gsq", "hy41gsq-iq2s", []))
        self.assertTrue(L.top30_exception("rep3cov3-tb41-pi", "dsf-iq1s-max", []))
        self.assertTrue(L.top30_exception("rep2apiq4-deepswe-pi", "api-qwen4-xhigh2", []))
        self.assertIsNone(L.top30_exception("rep2cov3-deepswe-pi", "lfm3-qadq40", []))
        self.assertIn("gemma426-q4kxl", R.COV3_TB41_EARLY)
        self.assertIn("nemoflash-mxfp4", R.GPU_HOURS_APPROVED)
        self.assertNotIn("lfm3-qadq40", R.GPU_HOURS_APPROVED)

    def test_tb41_board_three_attempts(self):
        cfg = runs.BOARDS["tb41"]
        self.assertEqual(cfg["max_attempts"], 3)
        self.assertIn("cov3-tb41-pi", cfg["suites"])
        self.assertIn("fill1230-tb41-pi", cfg["suites"])
        # gated until each row's attempt 1 is complete (>= 48/50 scored, ended); rows added by the 2027-01-02 09:38 check
        self.assertEqual(runs.SUITE_ROWS["cov3-tb41-pi"], {"nemoflash-mxfp4"})
        self.assertEqual(runs.SUITE_ROWS["fill1230-tb41-pi"], {"dsf-q2kxl-max", "dsfgsq-iq1m-max"})
        self.assertEqual(cfg["repeats"]("dsf-q2kxl-max", 2), "rep2-tb41-pi-dsf-q2kxl-max")
        # a fresh clone (no queue/ dir) names fill1230's attempt 1 by its job_prefix, as the jobs are named
        e = [x for x in runs.suite_entries("fill1230-tb41-pi") if x["key"] == "dsf-q2kxl-max"]
        if e and "JOB_NAME" in e[0]["env"]:
            self.assertEqual(e[0]["env"]["JOB_NAME"], "gap3-tb41-pi-dsf-q2kxl-max")

    def test_api_repeats(self):
        for a in (2, 3):
            ds, tb = q.SUITES[f"rep{a}apiq4-deepswe-pi"], q.SUITES[f"rep{a}apiq4-tb21-pi"]
            self.assertEqual(ds["rows"], [r for r in q.SUITES["effort-qwen4-deepswe-pi"]["rows"] if r[0] == "api-qwen4-xhigh2"])
            self.assertEqual(tb["rows"], [r for r in q.SUITES["effort-qwen4-tb21-pi"]["rows"] if r[0] == "api-qwen4-xhigh2"])
            self.assertEqual(ds["job_prefix"], f"rep{a}-deepswe-pi")
            self.assertEqual(tb["job_prefix"], f"rep{a}-tb21-pi")
            st = env(ds["rows"][0][1])
            self.assertEqual((st["PROVIDER"], st["REASONING_EFFORT"], st["N_CONCURRENT"]), ("primeintellect", "xhigh", "16"))
            self.assertNotIn(f"rep{a}apiq4-deepswe-pi", q.COV3_SUITES)
        fx = q.SUITES["apiq4-tb41-pi-fix"]
        self.assertEqual(fx["fix_prefix"], "rep3-tb41-pi")  # job rep3-tb41-pi-api-qwen4-xhigh2-fix: read as attempt 3
        self.assertEqual(fx["rows"], [r for r in q.SUITES["rep3apitop-tb41-pi"]["rows"] if r[0] == "api-qwen4-xhigh2"])
        # the boards read them as attempts 2-3 (DeepSWE, TB 2.1) and attempt 3's fix (TB 4.1)
        idx = RunIndex(["rep2-deepswe-pi-api-qwen4-xhigh2-1", "rep2-deepswe-pi-api-qwen4-xhigh2-4",
                        "rep3-tb21-pi-api-qwen4-xhigh2"])
        self.assertEqual(runs.deepswe_runs("api-qwen4-xhigh2", 2, idx),
                         ["rep2-deepswe-pi-api-qwen4-xhigh2-1", "rep2-deepswe-pi-api-qwen4-xhigh2-4"])
        self.assertEqual(runs.tb21_runs("api-qwen4-xhigh2", "effort-qwen4-tb21-pi-api-qwen4-xhigh2", 3, idx),
                         ["rep3-tb21-pi-api-qwen4-xhigh2"])

    def test_short_attempt2_tb41_fixes(self):
        # PR #387: TB 4.1 attempts 2-3 need >= 48 of 50 scored; finished short attempt 2s get fix reruns read as that attempt
        f2, pv2, api = q.SUITES["cov3-tb41-pi-fix2"], q.SUITES["cov3-tb41-pv2-fix"], q.SUITES["apiq4-tb41-pi-fix2"]
        self.assertEqual((f2["fix_prefix"], [r[0] for r in f2["rows"]]), ("rep2-tb41-pi", ["hy41f-int4"]))
        self.assertEqual((pv2["fix_prefix"], [r[0] for r in pv2["rows"]]), ("tb41-pv2", ["q38fn-q4"]))
        self.assertEqual((api["fix_prefix"], [r[0] for r in api["rows"]]), ("rep2-tb41-pi", ["api-qwen4-xhigh2"]))
        self.assertEqual(f2["rows"], [r for r in q.SUITES["rep2-tb41-pi"]["rows"] if r[0] == "hy41f-int4"])
        self.assertEqual(pv2["rows"], [r for r in q.SUITES["tb41-pv2"]["rows"] if r[0] == "q38fn-q4"])
        for s in q.COV3_SUITES_B2:
            self.assertTrue(q.SUITES[s]["fix"] and not q.SUITES[s].get("priority"))
            self.assertEqual(L.queue_category(s), "tb41-top" if s == "cov3-tb41-pi-fix2" else "cov3b", s)
        self.assertNotIn("apiq4-tb41-pi-fix2", q.COV3_SUITES + q.COV3_SUITES_B2)
        self.assertIn("apiq4-tb41-pi-fix2", q.COV3_API_SUITES)

    def test_ud35_tb41_res_fix(self):
        f = q.SUITES["ud35-tb41-res-fix"]
        self.assertTrue(f["fix"] and not f.get("priority"))
        self.assertEqual(f["fix_prefix"], "tb41-res")  # job tb41-res-qwen4ud35-iq2xs-fix: read after the first attempt
        self.assertEqual(f["rows"], [r for r in q.SUITES["ud35-tb41-pi"]["rows"] if r[0] == "qwen4ud35-iq2xs"])
        self.assertEqual(L.queue_category("ud35-tb41-res-fix"), "tb41")
        self.assertIn("tb41-res-qwen4ud35-iq2xs-fix", runs.first_attempt_runs("tb41", "qwen4ud35-iq2xs", "ud35-tb41-pi-qwen4ud35-iq2xs"))

    def test_ud35b_tb41_res_fix(self):
        f = q.SUITES["ud35b-tb41-res-fix"]
        self.assertTrue(f["fix"] and not f.get("priority"))
        self.assertEqual(f["fix_prefix"], "tb41-res")  # job tb41-res-qwen4ud35-iq3s-fix: read after the first attempt
        self.assertEqual(f["rows"], [r for r in q.SUITES["ud35-tb41-pi"]["rows"] if r[0] == "qwen4ud35-iq3s"])
        self.assertEqual(L.queue_category("ud35b-tb41-res-fix"), "tb41")
        self.assertIn("tb41-res-qwen4ud35-iq3s-fix", runs.first_attempt_runs("tb41", "qwen4ud35-iq3s", "ud35-tb41-pi-qwen4ud35-iq3s"))

    def test_hy41acu_tb41_res_fix4(self):
        # 2027-01-02: hy41acu-adq5q4's TB 4.1 attempt 1 at 46/50; its 4 unscored tasks rerun as tb41-res-hy41acu-adq5q4-fix-4
        f = q.SUITES["hy41acu-tb41-res-fix"]
        self.assertTrue(f["fix"] and not f.get("priority"))
        self.assertEqual((f["fix_prefix"], f["fix_part"], f["max_part"]), ("tb41-res", 4, 12))
        self.assertEqual(f["rows"], [r for r in q.SUITES["gap3-tb41-pi"]["rows"] if r[0] == "hy41acu-adq5q4"])
        self.assertIn("PI_MAX_TOKENS=131072", f["env"])
        self.assertEqual(L.queue_category("hy41acu-tb41-res-fix"), "tb41")
        tasks = ["interleaved-vigenere", "ontology-kg-querying", "sglang-qwen-burst", "uefi-bootkit"]
        (part,) = qb.plan_parts("hy41acu-tb41-res-fix", f, fix={"hy41acu-adq5q4": tasks})
        self.assertEqual(part[2:], ("hy41acu-adq5q4-4", "tb41-res-hy41acu-adq5q4-fix-4", tasks))
        order = runs.first_attempt_runs("tb41", "hy41acu-adq5q4", "gap3-tb41-pi-hy41acu-adq5q4")
        self.assertGreater(order.index("tb41-res-hy41acu-adq5q4-fix-4"), order.index("tb41-res-hy41acu-adq5q4-fix-3"))


if __name__ == "__main__":
    unittest.main()
