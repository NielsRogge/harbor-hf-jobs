"""Offline tests of the verify rules (scripts/verify/logic.py): GPU counting, the idle rule, the low-score rules, top-30 and
TB 4.1 eligibility, off-queue keys, engine rules, queue order and depth, log parsing. No network."""
import unittest
from unittest import mock
from datetime import datetime, timedelta, timezone
from pathlib import Path

from scripts.verify import logic as L, rules as R

FIX = Path(__file__).parent / "fixtures" / "verify"
T = lambda s: datetime.fromisoformat(s).replace(tzinfo=timezone.utc)  # noqa: E731


def job(flavor, stage="RUNNING", **labels):
    return {"id": "x", "flavor": flavor, "stage": stage, "labels": labels, "env": {}}


class GpuCount(unittest.TestCase):
    def test_counts_gpus_not_jobs_and_skips_farm_cpu_and_ended(self):
        jobs = [job("h200"), job("h200x2"), job("h200x4", stage="SCHEDULING"), job("rtx-pro-6000"), job("rtx-pro-6000x4"),
                job("rtx-pro-6000x4", project="farm"), job("cpu-basic"), job("h200", stage="COMPLETED"), job("l40sx1")]
        used, other = L.count_gpus(jobs)
        self.assertEqual(used, {"h200": 7, "rtx-pro-6000": 5})
        self.assertEqual([j["flavor"] for j in other], ["l40sx1"])

    def test_cap_status(self):
        self.assertEqual(L.cap_status({"h200": 50, "rtx-pro-6000": 15})[0], L.PASS)
        self.assertEqual(L.cap_status({"h200": 48, "rtx-pro-6000": 15})[0], L.WARN)
        self.assertEqual(L.cap_status({"h200": 50, "rtx-pro-6000": 16})[0], L.FAIL)

    def test_gpus(self):
        self.assertEqual(L.gpus("h200x2"), ("h200", 2))
        self.assertEqual(L.gpus("rtx-pro-6000"), ("rtx-pro-6000", 1))
        self.assertEqual(L.gpus("cpu-xl"), (None, 0))


class LogParse(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.lines = (FIX / "llama_deepswe.log").read_text().splitlines()
        cls.info = L.parse_log(cls.lines)

    def test_fields(self):
        i = self.info
        self.assertEqual(i.n_tasks, 14)
        self.assertEqual(i.progress, (13, 13, 0, 0.6154))
        self.assertTrue(i.preflight.startswith("keep"))
        self.assertEqual(i.model_gb, 11.0)
        self.assertEqual(i.model_revision, "910b6e20c9764098ef08b708df2e2be98a3c8394")
        self.assertEqual(i.git_ref, "506196808aec38b915b279ac44630dd017a5ee19")
        self.assertEqual(len(i.trials), 13)
        self.assertEqual(i.busy[-1][1], 0)
        self.assertGreaterEqual(len(i.agent_starts), 14)

    def test_trial_errors(self):
        i = L.LogInfo(trials=[(None, "a__1", "0.0", "AgentTimeoutError", "Agent execution timed out"),
                              (None, "b__1", "None", "RuntimeError", "HF sandbox unreachable while polling"),
                              (None, "c__1", "0.0", "RuntimeError", "model-server error: 503"),
                              (None, "d__1", "None", "RuntimeError", "429: admission_queue_full"),
                              (None, "e__1", "1.0", None, "")])
        c = L.trial_errors(i)
        self.assertEqual((c["agent_timeout"], c["sandbox"], c["server_error"], c["provider_429"]), (1, 1, 1, 1))

    def test_health_patterns(self):
        i = L.parse_log(["2026-12-27T01:00:00Z Body Timeout Error from the model",
                         "2026-12-27T01:00:01Z params: expected string, got object",
                         "2026-12-27T01:00:02Z SERVER_HEALTH llama.cpp parse_errors=3",
                         "2026-12-27T01:00:03Z TASK sales.x score=1.000 passed=True steps=50 tool_calls=9 compactions=0 last_stop=tool_use (1/50, pass 1/1)"])
        self.assertEqual(i.health["body_timeout"], 1)
        self.assertEqual(i.health["tool_arg_validation"], 1)
        self.assertEqual(i.ab_parse_errors, 3)
        self.assertEqual(i.ab_tasks[0][1:], (50, "tool_use"))


class IdleRule(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.info = L.parse_log((FIX / "llama_deepswe.log").read_text().splitlines())
        cls.last_start = max(cls.info.agent_starts)

    def v(self, now, **kw):
        kw.setdefault("n_tasks", 14)
        kw.setdefault("limit_s", 13500)
        return L.idle_verdict(now, self.info, **kw)

    def test_recent_trial_is_not_idle(self):
        idle, why = self.v(T("2026-12-27T10:40:00"))
        self.assertFalse(idle, why)

    def test_zero_busy_inside_agent_limit_is_not_idle(self):
        # the 00:08 sweep wrongly cancelled jobs like this: 0 busy for 45+ min, but a trial still inside its limit
        idle, why = self.v(T("2026-12-27T11:30:00"), live_busy=0)
        self.assertFalse(idle)
        self.assertIn("inside its agent limit", why)

    def test_zero_busy_past_limit_plus_30_is_idle(self):
        now = self.last_start + timedelta(seconds=13500, minutes=31)
        idle, why = self.v(now, live_busy=0)
        self.assertTrue(idle, why)
        self.assertFalse(self.v(now - timedelta(minutes=2), live_busy=0)[0])

    def test_requests_in_flight_never_idle(self):
        now = self.last_start + timedelta(hours=10)
        self.assertFalse(self.v(now, live_busy=2)[0])

    def test_dead_server_is_idle(self):
        self.assertTrue(self.v(T("2026-12-27T10:40:00"), server_ok=False)[0])

    def test_finished_job_with_stopped_server_is_not_idle(self):
        lines = ["2026-12-27T08:00:00Z ===== Job started =====",
                 "2026-12-27T09:50:00Z PROGRESS finished=2 scored=2 errored=0 mean=0.5",
                 "2026-12-27T09:55:00Z Uploaded 2 trace(s) to OpenEvals/x"]
        info = L.parse_log(lines)
        self.assertFalse(L.idle_verdict(T("2026-12-27T10:00:00"), info, n_tasks=2, limit_s=900, server_ok=False)[0])

    def test_orphan_sandboxes(self):
        sbx = [{"id": "a", "labels": {"harbor-session": "sqlite-utils-safe-import-checkpo__zPHvnQN__env"}},
               {"id": "b", "labels": {"harbor-session": "fix-git__Ab12Cd3__env"}},
               {"id": "c", "labels": {"harbor-session": "uefi-bootkit__Zz99Yy8__env"}}]
        done = {"sqlite-utils-safe-import-checkpo__zPHvnQN": T("2026-12-27T09:00:00"),
                "fix-git__Ab12Cd3": T("2026-12-27T09:50:00")}
        got = L.orphan_sandboxes(sbx, done, T("2026-12-27T10:00:00"))
        self.assertEqual([j["id"] for j, _ in got], ["a"])  # b finished 10 min ago, c still running

    def test_young_job_is_not_idle(self):
        info = L.parse_log(["2026-12-27T10:00:00Z ===== Job started ====="])
        self.assertFalse(L.idle_verdict(T("2026-12-27T10:30:00"), info, n_tasks=10, limit_s=900, live_busy=0)[0])

    def test_all_done_uploading_vs_silent(self):
        lines = ["2026-12-27T08:00:00Z ===== Job started =====",
                 "2026-12-27T09:00:00Z PROGRESS finished=2 scored=2 errored=0 mean=0.5",
                 "2026-12-27T09:50:00Z Final upload step failed; retrying in 5 min"]
        info = L.parse_log(lines)
        self.assertFalse(L.idle_verdict(T("2026-12-27T10:00:00"), info, n_tasks=2, limit_s=900)[0])  # retrying its upload
        self.assertTrue(L.idle_verdict(T("2026-12-27T11:00:00"), info, n_tasks=2, limit_s=900)[0])   # silent 45+ min

    def test_unfinished_limit_uses_remaining_tb21_tasks(self):
        info = L.parse_log(["2026-12-27T09:00:00Z TRIAL bn-fit-modify__abc reward=1.0 error=None"])
        lim = L.unfinished_limit("terminal-bench-2-1", ["bn-fit-modify", "build-pov-ray", "fix-git"], info, 2.5)
        self.assertEqual(lim, 12000 * 2.5)
        lim = L.unfinished_limit("terminal-bench-2-1", ["bn-fit-modify", "fix-git"], info, 2.5)
        self.assertEqual(lim, R.agent_limit("terminal-bench-2-1", "fix-git") * 2.5)
        self.assertIsNone(L.unfinished_limit("automationbench", None, info, 1.0))

    def test_agent_limits_table(self):
        self.assertEqual(R.agent_limit("deep-swe"), 5400)
        self.assertEqual(R.agent_limit("terminal-bench"), 28800)
        self.assertEqual(R.agent_limit("terminal-bench-2-1", "build-pov-ray"), 12000)


class LowScore(unittest.TestCase):
    def test_first_attempt_rule(self):
        self.assertEqual(L.low_score_verdict(1, 63, 2 / 63, "deep-swe", 40.0)[0], L.FAIL)     # GigaChat4 Q8_0, 12-25
        self.assertEqual(L.low_score_verdict(1, 63, 2 / 63, "deep-swe", 9.0)[0], L.INFO)      # small model runs on
        self.assertEqual(L.low_score_verdict(1, 40, 0.0, "deep-swe", 40.0)[0], L.INFO)        # under half scored
        self.assertEqual(L.low_score_verdict(1, 25, 0.0, "terminal-bench", 40.0)[0], L.FAIL)  # 25 of 50 = half
        self.assertEqual(L.low_score_verdict(1, 63, 0.06, "deep-swe", 40.0)[0], L.PASS)

    def test_later_attempt_rule(self):
        self.assertEqual(L.low_score_verdict(2, 39, 1 / 39, "terminal-bench", 40.0)[0], L.FAIL)  # qwen4-q2, 12-23 16:10
        self.assertEqual(L.low_score_verdict(3, 15, 0.0, "terminal-bench", 40.0)[0], L.INFO)  # < 25 tasks
        self.assertEqual(L.low_score_verdict(2, 39, 1 / 39, "terminal-bench", 5.0)[0], L.FAIL)   # no small exemption

    def test_attempt_of(self):
        self.assertEqual(L.attempt_of("rep2-deepswe-pi"), 2)
        self.assertEqual(L.attempt_of("rep3-tb41-pi-fix2"), 3)
        self.assertEqual(L.attempt_of("rq-rep3dsf-deepswe-pi"), 3)
        self.assertEqual(L.attempt_of("rq-deepswe-pi"), 1)
        self.assertEqual(L.attempt_of("tb41-pv2-rest"), 2)
        self.assertEqual(L.attempt_of("gap-tb41-pi"), 1)
        self.assertEqual(L.attempt_of("ab-pi-top30-r2"), 1)


class Eligibility(unittest.TestCase):
    RANKED = [f"row{i}" for i in range(1, 41)]

    def test_top30_repeats(self):
        self.assertEqual(L.repeat_verdict("row5", self.RANKED)[0], L.PASS)
        self.assertEqual(L.repeat_verdict("row30", self.RANKED)[0], L.PASS)
        self.assertEqual(L.repeat_verdict("row33", self.RANKED)[0], L.INFO)
        self.assertEqual(L.repeat_verdict("row40", self.RANKED)[0], L.FAIL)
        self.assertEqual(L.repeat_verdict("row40", self.RANKED, pending=False)[0], L.WARN)  # running only: let it finish
        self.assertEqual(L.repeat_verdict("unranked", self.RANKED)[0], L.FAIL)

    def test_top30_margin_keeps_queued_repeats(self):
        # PLAN 2026-12-27 12:04: #31-35 keep queued repeats (INFO), #36+ lose pending ones (FAIL), running ones WARN
        for row in ("row31", "row35"):
            self.assertEqual(L.repeat_verdict(row, self.RANKED)[0], L.INFO)
            self.assertEqual(L.repeat_verdict(row, self.RANKED, pending=False)[0], L.INFO)
        self.assertEqual(L.repeat_verdict("row36", self.RANKED)[0], L.FAIL)
        self.assertEqual(L.repeat_verdict("row36", self.RANKED, pending=False)[0], L.WARN)

    def test_ab_frontier_exception(self):
        # user 2026-12-27 ~13:40: AutomationBench for the four non-top-30 index-vs-VRAM frontier rows
        for row in ("puli15", "muse15ac-gsqiq2xxss", "muse15mag-iq2xxs", "muse15ac-iq2xxsrm"):
            self.assertTrue(L.top30_exception("ab-pi-frontier", row))
        self.assertIsNone(L.top30_exception("ab-pi-frontier", "lfm3-q80"))  # not approved
        self.assertIsNone(L.top30_exception("rep2-deepswe-pi", "lfm3-qadq40"))  # only AutomationBench is excepted
        self.assertTrue(L.top30_exception("rep2-deepswe-pi", "puli15"))  # since 2026-12-29: v0.3 top-30 filler
        # top-effort repeats (2026-12-28): the effort twin of a top-30 row only
        ranked = ["a"] * 29 + ["nemogsq-iq2s", "dsf-q2kxl"]
        self.assertTrue(L.top30_exception("rep2top-deepswe-pi", "nemogsq-iq2s-max", ranked))
        self.assertTrue(L.top30_exception("rep3top-tb21-pi", "nemogsq-iq2s-max", ranked))
        self.assertIsNone(L.top30_exception("rep2top-deepswe-pi", "dsf-q2kxl-max", ranked))  # #31
        self.assertIsNone(L.top30_exception("rep2top-deepswe-pi", "nemogsq-iq2s", ranked))  # not a twin
        self.assertIsNone(L.top30_exception("rep2top-tb21-pi", "nemogsq-iq2s-max", None))
        self.assertIsNone(L.top30_exception("ab-pi-top30", "puli15"))

    def test_ab_frontier_top30_rows(self):
        # user 2026-12-27 ~14:05: the Ora rows (index #10, #15) joined ab-pi-frontier; they are top-30 rows, so the
        # normal rule passes them by rank and the outside-the-top-30 exception does not list them
        ranked = ["x%d" % i for i in range(1, 10)] + ["muse15ora-3p1"] + ["y%d" % i for i in range(11, 15)] + ["muse15ora-2p5"]
        for row in ("muse15ora-3p1", "muse15ora-2p5"):
            self.assertIsNone(L.top30_exception("ab-pi-frontier", row))
            self.assertEqual(L.repeat_verdict(row, ranked)[0], L.PASS)
        self.assertEqual(L.repeat_verdict("muse15ora-3p1", ranked)[1], "#10")

    def test_ab_rest_exception(self):
        # user 2026-12-27 ~19:50: AutomationBench for every other ranked index row (ab-pi-rest), low scorers included
        ranked = ["x%d" % i for i in range(1, 94)] + ["lfm3-q80", "muse15ac-iq2xxs", "lfm3-q4km"]
        for row in ("lfm3-q80", "lfm3-q4km", "x40"):
            self.assertTrue(L.top30_exception("ab-pi-rest", row, ranked))
        self.assertIsNone(L.top30_exception("ab-pi-rest", "neutrino2", ranked))  # unranked: not excepted
        self.assertIsNone(L.top30_exception("ab-pi-rest", "lfm3-q80"))  # no live ranking read: not excepted
        self.assertIsNone(L.top30_exception("rep3-deepswe-pi", "lfm3-q80", ranked))
        self.assertIsNone(L.top30_exception("ab-pi-frontier", "lfm3-q80", ranked))

    def test_ab_rest_suite(self):
        # the ab-pi-rest suite: AB terms of ab-pi-top30 / ab-pi-frontier, each row on its index serving, no overlap
        from scripts import queue_suites as q
        from harbor_hf import models
        s, f = q.SUITES["ab-pi-rest"], q.SUITES["ab-pi-frontier"]
        self.assertEqual({k: v for k, v in s.items() if k != "rows"}, {k: v for k, v in f.items() if k != "rows"})
        self.assertIn("AGENT=pi", s["env"])
        self.assertFalse(s.get("priority"))
        keys = [r[0] for r in s["rows"]]
        self.assertEqual(sorted(keys), sorted(q.AB_REST))
        self.assertFalse(set(keys) & set(q.AB_TOP30 + q.AB_FRONTIER + ["dsf-q2kxl", "qwen4-q8"]))
        # API rows: only the two at real xhigh (user, 2026-12-27 ~20:45), with ab-pi-top30's API terms (6 slots)
        self.assertEqual([k for k in keys if k.startswith("api-")], ["api-qwen4-xhigh2", "api-inkling-xhigh"])
        # rows dropped 2026-12-28 ~19:25 (DROP_1228_ROWS) stay in AB_REST: their specs are built off by OFF_QUEUE
        self.assertFalse([k for k in keys if k.startswith(tuple(q.OFF_QUEUE)) and not k.startswith(q.DROP_1228_ROWS)])
        m = dict((k, st) for k, st, _ in models.rows(*keys))
        for k, st, _ in s["rows"]:
            if k.startswith("api-"):
                self.assertEqual(st, m[k] + f" N_CONCURRENT={q.AB_SLOTS}")
                continue
            self.assertEqual(st, m[k])  # one-GPU rows: models.yaml settings unchanged (server slots kept)

    def test_ab_rest_follows_effort_policy(self):
        # rows not launched by 2026-12-27 ~20:45 run as their top-effort twin; launched ones (at high) stay as they are
        from scripts import queue_suites as q
        from harbor_hf import models, reasoning_effort as re_
        m = models.load()
        for k in q.AB_REST:
            bm = m[k]["board"].get("base_model")
            got = re_.received(bm, m[k]["env"].get("REASONING_EFFORT"), api=k.startswith("api-"))
            if k in q.AB_REST_LAUNCHED_HIGH:
                self.assertEqual(got, "high", k)
            elif re_.top(bm):
                self.assertEqual(got, re_.top(bm), k)
        self.assertNotIn("tcap-nvfp4", q.AB_REST)  # its xhigh twin is in the list
        for k in ("gsq-q3kxl-xhigh", "nemogsq-iq2s-max", "inkling-iq1-xhigh", "q38fn-iq1", "muse15ac-iq2xxs", "quasar-q4km"):
            self.assertIn(k, q.AB_REST)

    def test_effort_suites(self):
        from scripts import queue_suites as q
        from harbor_hf import models
        m = models.load()
        for f, keys in q.EFFORT_FAMILIES.items():
            for b, base in (("deepswe", "rep2-deepswe-pi"), ("tb21", "rep2-tb21-pi")):
                s = q.SUITES[f"effort-{f}-{b}-pi"]
                self.assertEqual(s["env"], q.SUITES[base]["env"])
                self.assertFalse(s.get("priority"))
                self.assertEqual([r[0] for r in s["rows"]], keys)
                for k, st, parts in s["rows"]:
                    self.assertEqual(parts, 1)
                    base_env = dict(m[q.EFFORT_BASE[k]]["env"])
                    want = "max" if f in ("nemo", "dsf") else "xhigh"
                    self.assertEqual(dict(m[k]["env"], REASONING_EFFORT=None), dict(base_env, REASONING_EFFORT=None), k)
                    self.assertEqual(m[k]["env"]["REASONING_EFFORT"], want, k)
        self.assertEqual(q.EFFORT_FAMILIES["nemo"][0], "nemo-mxfp4-max")
        self.assertEqual(len(q.EFFORT_FAMILIES["qwen4"]), 32)  # 31 GPU rows + api-qwen4-xhigh2
        self.assertNotIn("tcap-fp8-xhigh", q.EFFORT_FAMILIES["qwen4"])
        # api-inkling-xhigh on (user, 2026-12-27 ~21:45: "yes queue Inkling API"): no effort spec is off
        # (2026-12-28 ~13:10: pending effort reruns of pruned rows are off: PRUNED_1228, tests/test_pruned_1228.py)
        # (2026-12-28 ~14:40: and those of tied quants: TIED_1228, tests/test_tied_1228.py)
        self.assertEqual([k for k in q.OFF_KEYS if k.startswith("effort-") and k not in {*q.PRUNED_1228, *q.TIED_1228}], [])
        self.assertEqual(q.EFFORT_FAMILIES["inkling"][0], "api-inkling-xhigh")

    def test_ab_kept_high_rows_labelled_high(self):
        # AutomationBench rows that ran at high stay (user, 2026-12-27 ~21:45); the boards name the level they got
        import os
        from unittest import mock
        from scripts import queue_suites as q
        from scripts.build_leaderboard.models import describe
        keys = [k for ks in q.AB_KEPT_HIGH.values() for k in ks] + list(q.AB_REST_LAUNCHED_HIGH)
        self.assertEqual(len(keys), 24)
        self.assertIn("gsq-q2kxl", q.AB_REST)  # kept at high (user, 2026-12-27 ~21:55)
        self.assertNotIn("gsq-q2kxl-xhigh", q.AB_REST)
        for s, ks in q.AB_KEPT_HIGH.items():
            self.assertTrue(set(ks) <= {r[0] for r in q.SUITES[s]["rows"]}, s)
        with mock.patch.dict(os.environ, {"EFFORT_LABELS": "1"}):
            for k in keys:
                want = "provider default" if k == "api-dsf" else "high"  # api-dsf sent no effort
                self.assertEqual(describe(k)["reasoning_effort"], want, k)
                if want == "high":
                    self.assertIn(", high", describe(k)["model"], k)

    def test_effort_twins_excepted_by_ranked_base(self):
        ranked = ["nemogsq-iq2s", "quasar-q8", "api-qwen4"]
        self.assertTrue(L.top30_exception("effort-nemo-deepswe-pi", "nemogsq-iq2s-max", ranked))
        self.assertTrue(L.top30_exception("effort-qwen4-tb21-pi", "api-qwen4-xhigh2", ranked))
        self.assertTrue(L.top30_exception("ab-pi-rest", "quasar-q8-xhigh", ranked))
        self.assertIsNone(L.top30_exception("effort-qwen4-tb21-pi", "gsq-iq2s-xhigh", ranked))  # base unranked
        self.assertIsNone(L.top30_exception("rep2-deepswe-pi", "nemogsq-iq2s-max", ranked))
        self.assertEqual(L.effort_base("api-qwen4-xhigh2"), "api-qwen4")
        self.assertEqual(L.effort_base("muse15-q8"), "muse15-q8")

    def test_effort_verdict(self):
        from harbor_hf import models
        m = models.load()
        self.assertEqual(L.effort_verdict("nemogsq-iq2s-max", m["nemogsq-iq2s-max"]["env"], m)[0], L.PASS)
        self.assertEqual(L.effort_verdict("muse15-q8", m["muse15-q8"]["env"], m)[0], L.PASS)  # default = xhigh = top
        st, why = L.effort_verdict("quasar-q8", m["quasar-q8"]["env"], m)
        self.assertEqual(st, L.INFO)
        self.assertIn("quasar-q8-xhigh", why)
        self.assertEqual(L.effort_verdict("api-qwen4-xhigh", m["api-qwen4-xhigh"]["env"], m)[0], L.INFO)
        self.assertEqual(L.effort_verdict("lfm3-q80", m["lfm3-q80"]["env"], m)[0], L.PASS)  # no effort setting
        fake = dict(m, **{"x-q4": {"env": {}, "board": {"base_model": "Qwen4-35B-A3B"}}})
        self.assertEqual(L.effort_verdict("x-q4", {}, fake)[0], L.FAIL)  # below top, no twin
        self.assertEqual(L.preflight_verdict(L.parse_log([]), {"REASONING_EFFORT_MODE": "warn"}, 0)[0], L.FAIL)

    def test_tb41_needs_tb21_20(self):
        self.assertEqual(L.tb41_verdict(20.0)[0], L.PASS)
        self.assertEqual(L.tb41_verdict(19.9)[0], L.FAIL)
        self.assertEqual(L.tb41_verdict(None)[0], L.WARN)

    def test_off_reasons(self):
        off = {"rep2-tb21-pi__muse15meta-nvfp4"}
        self.assertTrue(L.off_reasons("rep2-tb21-pi__muse15meta-nvfp4", "muse15meta-nvfp4", off, ()))
        self.assertTrue(L.off_reasons("glm-tb21-pi__glm54ac-iq1m", "glm54ac-iq1m", set(), ()))
        self.assertTrue(L.off_reasons("rq-tb21-pi__hy41ag-q4km", "hy41ag-q4km", set(), ()))
        self.assertTrue(L.off_reasons("ora-puli-tb21-pi__puli30b", "puli30b", set(), ()))
        self.assertTrue(L.off_reasons("n2-deepswe-pi__neutrino2-1", "neutrino2", set(), ()))
        self.assertTrue(L.off_reasons("x__sa27-q8", "sa27-q8", set(), ("sa27-",)))
        self.assertFalse(L.off_reasons("rep2-deepswe-pi__hy41f-int4-1", "hy41f-int4", off, ("sa27-",)))

    def test_concurrency_and_harness(self):
        self.assertEqual(L.concurrency_verdict({"N_CONCURRENT": "4"})[0], L.PASS)
        self.assertEqual(L.concurrency_verdict({"N_CONCURRENT": "8"})[0], L.FAIL)
        om = {"BENCHMARK": "omniscience", "N_CONCURRENT": "12", "GGUF_REPO": "x/y"}
        self.assertEqual(L.concurrency_verdict(om, None, "om-index__q38fn-q4")[0], L.PASS)
        self.assertEqual(L.concurrency_verdict(dict(om, N_CONCURRENT="16"), None, "om-index__q38fn-q4")[0], L.FAIL)
        self.assertEqual(L.concurrency_verdict({"BENCHMARK": "omniscience", "N_CONCURRENT": "16"}, None, "om-index__puli15")[0], L.PASS)
        self.assertEqual(L.concurrency_verdict(om, None, "om-qwen4__q4")[0], L.FAIL)  # om-index only
        self.assertEqual(L.concurrency_verdict(dict(om, BENCHMARK="tb21"), None, "om-index__q38fn-q4")[0], L.FAIL)
        self.assertEqual(L.concurrency_verdict({"N_CONCURRENT": "3"}, {"N_CONCURRENT": 3})[0], L.PASS)  # f16 KV row
        self.assertEqual(L.concurrency_verdict({"BENCHMARK": "automationbench", "N_CONCURRENT": "6"})[0], L.PASS)
        # one-GPU AutomationBench rows keep their server slots (ab-pi-top30 / ab-pi-frontier), 2-GPU rows run 6
        ab4 = {"BENCHMARK": "automationbench", "N_CONCURRENT": "4", "JOB_FLAVOR": "rtx-pro-6000"}
        self.assertEqual(L.concurrency_verdict(ab4)[0], L.PASS)
        self.assertEqual(L.concurrency_verdict(dict(ab4, JOB_FLAVOR="h200"), {"N_CONCURRENT": 4})[0], L.PASS)
        self.assertEqual(L.concurrency_verdict(dict(ab4, JOB_FLAVOR="h200x2"))[0], L.FAIL)
        self.assertEqual(L.concurrency_verdict(dict(ab4, N_CONCURRENT="3"))[0], L.FAIL)
        # API CPU jobs on primeintellect send 6 requests (DeepSeek API TB 4.1, user 2026-12-30 ~09:55); elsewhere 4
        api6 = {"BENCHMARK": "terminal-bench", "N_CONCURRENT": "6", "JOB_FLAVOR": "cpu-basic", "PROVIDER": "primeintellect"}
        self.assertEqual(L.concurrency_verdict(api6)[0], L.PASS)
        self.assertEqual(L.concurrency_verdict(dict(api6, PROVIDER="inferact-vllm"))[0], L.FAIL)
        self.assertEqual(L.concurrency_verdict(dict(api6, JOB_FLAVOR="h200"))[0], L.FAIL)
        self.assertEqual(L.ab_harness_verdict({"BENCHMARK": "automationbench", "AGENT": "pi"})[0], L.PASS)
        self.assertEqual(L.ab_harness_verdict({"BENCHMARK": "automationbench"})[0], L.FAIL)

    def test_split_row(self):
        rows = {"hy41f-int4", "muse15ora-3p1", "nemo-q4-gt"}
        self.assertEqual(L.split_row("hy41f-int4-5", rows), ("hy41f-int4", 5))
        self.assertEqual(L.split_row("muse15ora-3p1", rows), ("muse15ora-3p1", None))
        self.assertEqual(L.split_row("nemo-q4-gt-fix", rows), ("nemo-q4-gt", None))


def spec(key, flavor="h200", bench="deep-swe", tasks=15, **kw):
    env = {"BENCHMARK": bench, "N_CONCURRENT": "4", "TASKS": ",".join(f"t{i}" for i in range(tasks))}
    return {"labels": {"queue": key, "harbor-orchestrator": bench}, "flavor": flavor, "env": env, **kw}


class Queue(unittest.TestCase):
    def test_order(self):
        # user 2026-12-28 ~13:35, 2026-12-29 ~17:15: fix (not TB 4.1) > ab-pi-rest > ab-pi-eff > ab-pi-rep2 > ab-pi-rep3 >
        # effort-nemo/-dsf/-qwen4/-inkling > DeepSWE/TB 2.1 repeats (rep2/rep3, rep{2,3}top) > all TB 4.1 > requests
        good = [spec("rep2-tb21-pi-fix__a", priority=True), spec("ab-pi-rest__b", "rtx-pro-6000"), spec("ab-pi-eff__c-max"),
                spec("ab-pi-rep2__b"), spec("ab-pi-rep3__b"), spec("effort-nemo-tb21-pi__n-max"), spec("effort-dsf-deepswe-pi__d-max-1"), spec("effort-qwen4-tb21-pi__q-xhigh"),
                spec("effort-inkling-deepswe-pi__i-xhigh-1"), spec("rep2-deepswe-pi__d-1"), spec("rep3-tb21-pi__f"),
                spec("rep2top-deepswe-pi__d-max-1"), spec("rep3top-tb21-pi__d-max"),
                spec("gap3-tb41-pi__e"), spec("rep3-tb41-pi__e"), spec("tb41-res-fix__e"), spec("rq-tb21-pi__h")]
        self.assertEqual(L.order_violations(good), [])
        self.assertEqual(L.queue_category("ab-pi-rest"), "ab-coverage")
        self.assertEqual(L.queue_category("ab-pi-eff"), "ab-effort")
        self.assertEqual(L.queue_category("ab-pi-rep2"), "ab-rep2")
        self.assertEqual(L.queue_category("ab-pi-top30-fix"), "fix")
        self.assertEqual(L.queue_category("rep3-tb41-pi-fix"), "tb41")
        self.assertEqual(L.queue_category("rep2top-tb21-pi"), "index-repeats")
        self.assertEqual(L.attempt_of("ab-pi-rep3"), 3)
        self.assertEqual(L.attempt_of("rep3top-deepswe-pi"), 3)
        self.assertEqual(L.attempt_of("ab-pi-top30-r2"), 1)
        self.assertEqual(len(L.order_violations([spec("effort-nemo-tb21-pi__x-max"), spec("ab-pi-rest__h")])), 1)
        self.assertEqual(len(L.order_violations([spec("rep2-tb21-pi__y"), spec("ab-pi-rep2__h")])), 1)
        self.assertEqual(len(L.order_violations([spec("effort-dsf-tb21-pi__d-max"), spec("ab-pi-rep3__h")])), 1)
        self.assertEqual(len(L.order_violations([spec("ab-pi-rep3__g"), spec("ab-pi-rep2__h")])), 1)
        self.assertEqual(len(L.order_violations([spec("rep3-tb41-pi__f"), spec("ab-pi-rep3__g")])), 1)
        self.assertEqual(len(L.order_violations([spec("tb41-res-fix__f", priority=True), spec("ab-pi-rest__g")])), 1)
        self.assertEqual(len(L.order_violations([spec("effort-inkling-tb21-pi__x"), spec("effort-qwen4-tb21-pi__y")])), 1)
        self.assertEqual(len(L.order_violations([spec("rq-tb21-pi__h"), spec("rep2-deepswe-pi__d-1")])), 1)
        # deferred specs launch last by design and don't count
        self.assertEqual(L.order_violations([spec("rep3-tb41-pi__f-1"), spec("rep2-deepswe-pi__d-1", defer=True)]), [])

    def test_depth(self):
        pending = [spec(f"rep3-deepswe-pi__r-{i}", "rtx-pro-6000") for i in range(10)]  # 4 rounds x 1.2 h = 4.8 GPU-h
        d = L.queue_depth(pending)
        self.assertAlmostEqual(d["gpu_h"]["rtx-pro-6000"], 48.0)
        self.assertEqual(L.depth_verdict(d)[0], L.WARN)  # 3.2 h at 15 RTX
        many = pending * 5 + [spec(f"x__h-{i}", "h200x2") for i in range(60)]
        self.assertEqual(L.depth_verdict(L.queue_depth(many))[0], L.PASS)


class Setup(unittest.TestCase):
    def test_card_builds(self):
        f = L.engine_findings("sabi15-q8-128k", {"LLAMA_BUILD_FILE": "llama-server-b13119.tgz"}, None)
        self.assertEqual(f[0][0], L.FAIL)
        self.assertEqual(L.engine_findings("sabi15-q8-128k", {"LLAMA_BUILD_FILE": "llama-server-loopres-cbe28bb-sm80-90-120.tgz",
                                                               "GGUF_REPO": "x", "GGUF_REVISION": "abc"}, None), [])
        f = L.engine_findings("hy41f-int4", {"VLLM_ARGS": '--speculative-config {"method":"dfly"}'}, None)
        self.assertEqual(f[0][0], L.FAIL)
        self.assertEqual(L.engine_findings("hy41f-int4", {"VLLM_ARGS": "--reasoning-parser hy_v4"}, None), [])

    def test_gguf_revision_and_drift(self):
        self.assertEqual(L.engine_findings("qwen4-q8", {"GGUF_REPO": "u/Q"}, {"GGUF_REPO": "u/Q"}), [])  # row pins none
        f = L.engine_findings("hy41ag-q4km", {"GGUF_REPO": "u/Q", "LLAMA_BUILD_FILE": "hy41flash-6234f7e.tgz"},
                              {"GGUF_REPO": "u/Q", "GGUF_REVISION": "abc", "LLAMA_BUILD_FILE": "hy41flash-6234f7e.tgz"})
        self.assertEqual([s for s, _ in f], [L.FAIL, L.WARN])  # pinned in models.yaml, not passed (+ drift)
        f = L.engine_findings("qwen4-q8", {"GGUF_REPO": "u/Q", "GGUF_REVISION": "a", "LLAMA_SAMPLING": "--temp 0.6"},
                              {"GGUF_REPO": "u/Q", "LLAMA_SAMPLING": "--temp 1.0"})
        self.assertEqual([s for s, _ in f], [L.WARN])

    def test_fermion_flags(self):
        env = {"FERMION_MODEL": "neutrino-2", "FERMION_TOOL_LOOP_CUT": "1"}
        self.assertEqual([s for s, _ in L.engine_findings("neutrino2", env, None)], [L.FAIL])
        self.assertEqual(L.engine_findings("neutrino2", {"FERMION_MODEL": "neutrino-2"}, None), [])

    def test_preflight(self):
        keep = L.LogInfo(preflight="keep (expected keep; earlier reasoning sent as reasoning; markers seen: early)")
        self.assertEqual(L.preflight_verdict(keep, {}, 60)[0], L.PASS)
        self.assertEqual(L.preflight_verdict(keep, {"REASONING_HISTORY_MODE": "warn"}, 60)[0], L.FAIL)
        self.assertEqual(L.preflight_verdict(L.LogInfo(preflight="last-turn (expected keep ...)"), {}, 60)[0], L.FAIL)
        self.assertEqual(L.preflight_verdict(L.LogInfo(preflight="not checked (fermion has no ...)"), {}, 60)[0], L.INFO)
        self.assertEqual(L.preflight_verdict(L.LogInfo(), {}, 90)[0], L.WARN)

    def test_sampling(self):
        self.assertTrue(L.sampling_known({"LLAMA_SAMPLING": "--temp 1.0 --top-p 0.95"}, None))
        self.assertTrue(L.sampling_known({}, {"VLLM_ARGS": '--override-generation-config {"temperature":0.9}'}))
        self.assertFalse(L.sampling_known({"LLAMA_ARGS": "--jinja"}, {}))

    def test_sampling_checked_engine_default(self):
        # rows whose engine default was checked against the card (rules.SAMPLING_CHECKED) pass while it still applies
        vllm, gguf = {"VLLM_MODEL": "org/m", "VLLM_ARGS": "--reasoning-parser x"}, {"GGUF_REPO": "org/m-GGUF"}
        with mock.patch.dict(R.SAMPLING_CHECKED, {"rv": ("generation_config", ""), "rl": ("serve_llama", "")}, clear=True):
            self.assertTrue(L.sampling_known({}, vllm, "rv"))
            self.assertFalse(L.sampling_known({}, vllm, "other"))
            self.assertFalse(L.sampling_known({"VLLM_ARGS": "--generation-config vllm"}, vllm, "rv"))
            self.assertTrue(L.sampling_known({}, gguf, "rl"))
            self.assertFalse(L.sampling_known({}, vllm, "rl"))

    def test_publish_match_through_relabel(self):
        from scripts.verify import checks as C
        g_old, g_new = "GigaChat4-37B-A4B Q8_0 (llama.cpp, default, Pi)", "GigaChat4-37B-A4B Q8_0 (llama.cpp, Pi)"
        d_old, d_new = "DSF UD-IQ1_S (llama.cpp, default, Pi)", "DSF UD-IQ1_S (llama.cpp, high, Pi)"
        self.assertEqual(L.effort_free(d_new), "DSF UD-IQ1_S (llama.cpp, Pi)")
        self.assertEqual(L.effort_free("Q (API, provider default)"), "Q (API)")
        old = {g_old: {"model": g_old, "unscored_tasks": 0, "total_cost": 110.6},
               d_old: {"model": d_old, "total_cost": 5.0, "gpu_hours": 9.0}}
        new = {g_new: {"model": g_new, "unscored_tasks": 0, "total_cost": 110.6},
               d_new: {"model": d_new, "total_cost": 5.0, "gpu_hours": 9.0}}
        rename = {g_old: g_new, d_old: d_new}
        # a pure rename: every row matched (through the rename table, or without it by the effort-free name), no FAIL
        for mp in (rename, {}):
            self.assertEqual(L.match_rows(list(old), list(new), mp), {g_old: g_new, d_old: d_new})
            self.assertEqual([s for s, _ in C.results_findings(old, new, mp)], [L.PASS])
        # a field really dropped behind the rename, and a hand-set GigaChat value lost: both FAIL
        bad = {g_new: dict(new[g_new], unscored_tasks=3), d_new: {"model": d_new, "total_cost": 5.0}}
        f = C.results_findings(old, bad, rename)
        self.assertEqual([s for s, _ in f], [L.FAIL, L.FAIL])
        self.assertIn("unscored_tasks 0 live vs 3 new", f[0][1])
        self.assertIn("gpu_hours dropped", f[1][1])
        # an effort twin makes the effort-free name ambiguous: no guess; a missing GigaChat row FAILs
        twins = [d_new, "DSF UD-IQ1_S (llama.cpp, max, Pi)"]
        self.assertEqual(L.match_rows([d_old], twins, {}), {d_old: None})
        self.assertEqual(L.match_rows([d_old], twins, rename), {d_old: d_new})
        self.assertEqual([s for s, _ in C.results_findings({g_old: old[g_old]}, {}, rename)], [L.FAIL])

    def test_loop_run(self):
        call = {"toolCalls": [{"function": {"name": "bash", "arguments": "sed -n '700,800p' f"}}], "reasoningContent": "r"}
        msgs = [{"role": "assistant", "toolCalls": [{"function": {"name": "bash", "arguments": "ls"}}]}, {"role": "tool"}]
        msgs += [dict(call, role="assistant"), {"role": "tool"}] * 30
        run, at, top = L.loop_run(msgs)
        self.assertEqual((run, at, top), (30, 1, 30))

    def test_worst(self):
        self.assertEqual(L.worst([L.PASS, L.INFO, L.WARN]), L.WARN)
        self.assertEqual(L.worst([L.PASS, L.FAIL, L.WARN]), L.FAIL)
        self.assertEqual(L.worst([L.INFO]), L.PASS)


if __name__ == "__main__":
    unittest.main()


class TimeoutFixes(unittest.TestCase):
    """verify 1.6: a timed-out job's fix must be on the same benchmark AND row (2026-12-27: TB 4.1 timeouts of nemo-q8-gt and
    dsfgsq-iq2xxs were matched to their DeepSWE fixes)."""
    ROWS = {"nemo-q8-gt", "nemo-q8", "dsfgsq-iq2xxs", "dsfgsq-iq1m"}

    def test_deepswe_fix_does_not_cover_a_tb41_timeout(self):
        keys = {"nemogt-deepswe-pi-fix__nemo-q8-gt-1", "nemogt-deepswe-pi-nemo-q8-gt-fix-1",
                "n3-deepswe-pi-fix__dsfgsq-iq2xxs", "n3-deepswe-pi-dsfgsq-iq2xxs-fix", "rep2-tb21-pi-dsfgsq-iq2xxs-fix"}
        self.assertEqual(L.timeout_fixes("nemogt-tb41-pi__nemo-q8-gt", "nemo-q8-gt", keys, self.ROWS), [])
        self.assertEqual(L.timeout_fixes("gap-tb41-pi__dsfgsq-iq2xxs", "dsfgsq-iq2xxs", keys, self.ROWS), [])

    def test_tb41_fix_of_the_same_row_matches(self):
        keys = {"nemogt-tb41-res-fix__nemo-q8-gt-1", "tb41-res-nemo-q8-gt-fix-1", "gap-tb41-res-fix__dsfgsq-iq2xxs-1",
                "tb41-res-dsfgsq-iq1m-fix-3", "nemogt-deepswe-pi-fix__nemo-q8-gt-1"}
        self.assertEqual(L.timeout_fixes("nemogt-tb41-pi__nemo-q8-gt", "nemo-q8-gt", keys, self.ROWS),
                         ["nemogt-tb41-res-fix__nemo-q8-gt-1", "tb41-res-nemo-q8-gt-fix-1"])
        self.assertEqual(L.timeout_fixes("gap-tb41-pi__dsfgsq-iq2xxs", "dsfgsq-iq2xxs", keys, self.ROWS),
                         ["gap-tb41-res-fix__dsfgsq-iq2xxs-1"])

    def test_row_prefix_is_not_the_row(self):
        keys = {"tb41-res-fix__nemo-q8-gt-1", "tb41-res-nemo-q8-gt-fix-1"}
        self.assertEqual(L.timeout_fixes("tb41-pv__nemo-q8", "nemo-q8", keys, self.ROWS), [])

    def test_bench_of_name(self):
        for name, b in (("gap-tb41-res-fix__x", "tb41"), ("tb41-pv-x-fix", "tb41"), ("rep3-deepswe-pi-fix__x-1", "deepswe"),
                        ("tb21-pi2-x-fix", "tb21"), ("peg-tb21-pi-x-fix", "tb21"), ("ab-pi-top30-fix__x", "ab"),
                        ("deepswe-pi-migfix-x-fix", "deepswe"), ("gap-tb41-pi__muse15ab-x", "tb41")):
            self.assertEqual(L.bench_of_name(name), b, name)
