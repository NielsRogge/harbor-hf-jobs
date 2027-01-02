"""Plan queue entries without launching a worker or reading a token."""

import unittest

from scripts.queue_build import plan_parts


class QueuePartsTest(unittest.TestCase):
    cfg = {"rows": [("m", "K=V", 2), ("other", "", 1)], "max_part": 3}

    def test_subset_and_row_filter(self):
        plan = list(plan_parts("suite", self.cfg, only=["m"], tasks=list("abcde")))
        self.assertEqual(plan, [
            ("m", "K=V", "m-1", "suite-m-1", ["a", "c", "e"]),
            ("m", "K=V", "m-2", "suite-m-2", ["b", "d"]),
        ])

    def test_per_row_limits_and_missing_rows(self):
        for fine, count in [([], 3), (["m"], 4)]:
            plan = list(plan_parts("s", self.cfg, row_tasks={"m": list(range(7))}, fine=fine, fine_part=2))
            self.assertEqual([p[-1] for p in plan], [list(range(i, 7, count)) for i in range(count)])

    def test_fix_uses_original_prefix_and_its_own_part_count(self):
        cfg = dict(self.cfg, fix_prefix="original")
        plan = list(plan_parts("rerun", cfg, fix={"m": ["a"], "other": list("abcd")}))
        self.assertEqual([p[2:] for p in plan], [
            ("m", "original-m-fix", ["a"]),
            ("other-1", "original-other-fix-1", ["a", "c"]),
            ("other-2", "original-other-fix-2", ["b", "d"]),
        ])

    def test_fix_part_numbers_a_later_fix_run_after_the_first(self):
        cfg = dict(self.cfg, fix_prefix="original", fix_part=5, max_part=4)
        plan = list(plan_parts("rerun2", cfg, fix={"m": list("abcd")}))
        self.assertEqual([p[2:] for p in plan], [("m-5", "original-m-fix-5", ["a", "b", "c", "d"])])

    def test_profile_defaults_leave_tasks_unset(self):
        self.assertEqual(list(plan_parts("s", self.cfg, only=["other"])), [("other", "", "other", "s-other", None)])


class TB41GapSuitesTest(unittest.TestCase):
    def test_gap_suites_are_single_jobs_and_read_by_the_tb41_board(self):
        from scripts.build_leaderboard.runs import BOARDS
        from scripts.queue_suites import SUITES
        gap, nanb = SUITES["gap-tb41-pi"], SUITES["gapnanb-tb41-pi"]
        self.assertEqual(len(gap["rows"]), 17)
        self.assertTrue(all(p == 1 for _, _, p in gap["rows"] + nanb["rows"]))
        self.assertFalse(any(k.startswith(("flint-", "lfm3-")) for k, _, _ in gap["rows"] + nanb["rows"]))
        # 2026-12-29 15:38 check: gapnanb-tb41-pi is no longer deferred (H200 1-GPU gap); its pruned rows are off
        self.assertTrue(not nanb["defer"] and not nanb["priority"] and not gap["priority"])
        self.assertEqual(gap["subset"], "terminal-bench-4.1-50.txt")
        self.assertTrue({"gap-tb41-pi", "gapnanb-tb41-pi"} <= set(BOARDS["tb41"]["suites"]))

    def test_gap2_suite_is_the_new_top30_rows_without_tb41(self):
        """2026-12-27: TB 4.1 first attempts for the REPEAT_TOP30_B rows, as gap-tb41-pi, minus Hy4.1 (already run)."""
        from scripts.build_leaderboard.runs import BOARDS
        from scripts.queue_suites import REPEAT_TOP30_B, SUITES
        gap, gap2 = SUITES["gap-tb41-pi"], SUITES["gap2-tb41-pi"]
        self.assertEqual([k for k, _, _ in gap2["rows"]], [k for k in REPEAT_TOP30_B if k != "hy41f-int4"])
        self.assertTrue(all(p == 1 for _, _, p in gap2["rows"]))
        self.assertFalse(gap2["priority"] or gap2.get("defer"))
        self.assertEqual({k: v for k, v in gap2.items() if k != "rows"}, {k: v for k, v in gap.items() if k != "rows"})
        self.assertIn("gap2-tb41-pi", BOARDS["tb41"]["suites"])


class NightFixSuitesTest(unittest.TestCase):
    """2026-12-25: off keys for one suite of a row, and the two DeepSWE fix suites."""

    @staticmethod
    def spec_key_exists(suite, key):
        """A queue spec key: the row key, or <row>-<n> for one of its parts. A row_tasks suite splits a row by its
        ROW_TASKS file (any part count, e.g. rep2-deepswe-pi__muse15-q5km-5); other suites exactly as plan_parts."""
        import re
        from scripts.queue_suites import SUITES
        cfg = SUITES[suite]
        if key in {p[2] for p in plan_parts(suite, cfg)}:
            return True
        m = re.fullmatch(r"(.+)-([1-9][0-9]*)", key)
        # a fix suite with max_part splits a row by its FIX_TASKS file the same way (e.g. tb41-pv2-rest__<row>-2)
        split = cfg.get("row_tasks") or (cfg.get("fix") and cfg.get("max_part"))
        return bool(split and m and m[1] in [r[0] for r in cfg["rows"]])

    def test_off_keys_name_existing_specs_only_in_their_suite(self):
        from scripts.queue_suites import DROP_1228_ROWS, OFF_KEYS, OFF_QUEUE
        for q in OFF_KEYS:
            suite, key = q.split("__")
            self.assertTrue(self.spec_key_exists(suite, key), q)
            # rows dropped 2026-12-28 ~19:25 (DROP_1228_ROWS) keep their earlier OFF_KEYS entries (PRUNED_1228 ablit-q4)
            self.assertFalse(key.startswith(OFF_QUEUE) and not key.startswith(DROP_1228_ROWS), q)
        for bad in ("rep2-deepswe-pi__no-such-row-5", "rep2-deepswe-pi__muse15-q5km-0", "rep2-deepswe-pi__muse15-q5km-x",
                    "gap-tb41-pi__muse15gsq-iq3s-2", "gap-tb41-pi__no-such-row"):
            self.assertFalse(self.spec_key_exists(*bad.split("__")), bad)
        # the same rows' DeepSWE repeats stay on the queue (OFF_KEYS are exact queue keys)
        self.assertNotIn("rep3-deepswe-pi__gsq-q3kxl", OFF_KEYS)

    def test_fix_suites_name_jobs_the_boards_read(self):
        from scripts.queue_suites import SUITES
        for suite, row, tasks, job in [
            ("rep3-deepswe-pi-fix", "q38fn-q2", list("abcde"), "rep3-deepswe-pi-q38fn-q2-fix"),
            ("rep2-deepswe-pi-fix", "nemo-mxfp4", list("abcd"), "rep2-deepswe-pi-nemo-mxfp4-fix"),
            ("nanb-deepswe-pi-fix", "nanb43-bf16v", list("abcdef"), "nanb-deepswe-pi-nanb43-bf16v-fix"),
            ("rep2-deepswe-pi-fix", "nemo-q8-gt", list("abcd"), "rep2-deepswe-pi-nemo-q8-gt-fix"),
            ("rq-deepswe-pi-fix", "nemogsq-iq3s", list("abcd"), "rq-deepswe-pi-nemogsq-iq3s-fix"),
            ("rep3-deepswe-pi-fix", "nemo-q4-gt", list("abcd"), "rep3-deepswe-pi-nemo-q4-gt-fix"),
            ("rep2-deepswe-pi-fix", "muse15meta-nvfp4", list("abcd"), "rep2-deepswe-pi-muse15meta-nvfp4-fix"),
            ("rep2-deepswe-pi-fix", "tcap-nvfp4-xhigh", list("abcd"), "rep2-deepswe-pi-tcap-nvfp4-xhigh-fix"),
        ]:
            cfg = SUITES[suite]
            self.assertIn(row, [r[0] for r in cfg["rows"]])
            self.assertIn("HF_JOBS_TASK_FLAVORS=", cfg["env"])
            plan = list(plan_parts(suite, cfg, fix={row: tasks}))
            self.assertEqual([(p[3], p[4]) for p in plan], [(job, tasks)])


class MorningFixSuitesTest(unittest.TestCase):
    """2026-12-26 ~07:00: GLM-5.4's 3rd DeepSWE attempt (second fix, numbered after the first's parts) and the TB 4.1 gap
    runs that ended at 47 of 50 (fix jobs read as part of the first attempt)."""

    def test_glm_rep3_second_fix_is_part_5(self):
        from scripts.queue_suites import SUITES, parse_settings
        from scripts.build_leaderboard.runs import deepswe_runs
        from harbor_hf.run_index import RunIndex
        cfg = SUITES["rep3glm-deepswe-pi-fix2"]
        self.assertEqual([r[0] for r in cfg["rows"]], ["api-glm54"])
        self.assertEqual(parse_settings(cfg["rows"][0][1]).get("N_CONCURRENT"), "4")
        plan = list(plan_parts("rep3glm-deepswe-pi-fix2", cfg, fix={"api-glm54": list("abcde")}))
        self.assertEqual([(p[2], p[3]) for p in plan], [("api-glm54-5", "rep3-deepswe-pi-api-glm54-fix-5")])
        names = [f"rep3-deepswe-pi-api-glm54-{i}" for i in range(1, 9)] + [f"rep3-deepswe-pi-api-glm54-fix-{i}" for i in range(1, 6)]
        self.assertEqual(deepswe_runs("api-glm54", 3, RunIndex(set(names)))[-1], "rep3-deepswe-pi-api-glm54-fix-5")

    def test_gap_tb41_fix_jobs_are_read_by_the_board(self):
        from scripts.queue_suites import SUITES
        from scripts.build_leaderboard.runs import first_attempt_runs
        cfg = SUITES["gap-tb41-pi-fix"]
        plan = list(plan_parts("gap-tb41-pi-fix", cfg, fix={"api-glm54": list("abc"), "tcap-fp8-xhigh": list("abc")}))
        self.assertEqual([p[3] for p in plan], ["tb41-pv-api-glm54-fix", "tb41-pv-tcap-fp8-xhigh-fix"])
        for key in ("api-glm54", "tcap-fp8-xhigh"):
            self.assertIn(f"tb41-pv-{key}-fix", first_attempt_runs("tb41", key, f"gap-tb41-pi-{key}"))

    def test_hy41_tb41_fix_job_is_read_by_the_board(self):
        from scripts.queue_suites import SUITES
        from scripts.build_leaderboard.runs import first_attempt_runs
        cfg = SUITES["hy41-tb41-pi-fix"]
        plan = list(plan_parts("hy41-tb41-pi-fix", cfg, fix={"hy41f-int4": list("abcd")}))
        self.assertEqual([(p[3], p[4]) for p in plan], [("tb41-pv-hy41f-int4-fix", list("abcd"))])
        self.assertIn("tb41-pv-hy41f-int4-fix", first_attempt_runs("tb41", "hy41f-int4", "hy41-tb41-pi-hy41f-int4"))

    def test_hy41_tb41_second_rerun_is_read_after_the_first(self):
        from scripts.queue_suites import SUITES
        from scripts.build_leaderboard.runs import first_attempt_runs
        cfg = SUITES["hy41-tb41-pi-fix2"]
        plan = list(plan_parts("hy41-tb41-pi-fix2", cfg, fix={"hy41f-int4": list("abc")}))
        self.assertEqual([(p[2], p[3], p[4]) for p in plan], [("hy41f-int4-2", "tb41-pv-hy41f-int4-fix-2", list("abc"))])
        runs = first_attempt_runs("tb41", "hy41f-int4", "hy41-tb41-pi-hy41f-int4")
        self.assertLess(runs.index("tb41-pv-hy41f-int4-fix"), runs.index("tb41-pv-hy41f-int4-fix-2"))

    def test_rep3_tb41_api_dsf_second_rerun(self):
        from scripts.queue_suites import SUITES
        cfg = SUITES["rep3-tb41-pi-fix2"]
        plan = list(plan_parts("rep3-tb41-pi-fix2", cfg, fix={"api-dsf": ["sound-change-cascade"]}))
        self.assertEqual([(p[2], p[3], p[4]) for p in plan], [("api-dsf-2", "rep3-tb41-pi-api-dsf-fix-2", ["sound-change-cascade"])])
        self.assertIn("N_CONCURRENT=4", plan[0][1])

    def test_gap_tb41_fix_puli15(self):
        from scripts.queue_suites import SUITES
        from scripts.build_leaderboard.runs import first_attempt_runs
        plan = list(plan_parts("gap-tb41-pi-fix", SUITES["gap-tb41-pi-fix"], fix={"puli15": list("abc")}))
        self.assertEqual([p[3] for p in plan], ["tb41-pv-puli15-fix"])
        self.assertIn("tb41-pv-puli15-fix", first_attempt_runs("tb41", "puli15", "gap-tb41-pi-puli15"))

    def test_gap_tb41_res_fix_splits_rows_killed_by_the_job_limit(self):
        from scripts.queue_suites import SUITES
        from scripts.build_leaderboard.runs import first_attempt_runs
        cfg = SUITES["gap-tb41-res-fix"]
        self.assertTrue(cfg["priority"])
        fix = {"dsfgsq-iq1s": [f"s{i}" for i in range(27)], "dsfgsq-iq1m": [f"m{i}" for i in range(22)]}
        plan = list(plan_parts("gap-tb41-res-fix", cfg, fix=fix))
        self.assertEqual([(p[3], len(p[4])) for p in plan],
                         [("tb41-res-dsfgsq-iq1m-fix-1", 11), ("tb41-res-dsfgsq-iq1m-fix-2", 11),
                          ("tb41-res-dsfgsq-iq1s-fix-1", 9), ("tb41-res-dsfgsq-iq1s-fix-2", 9), ("tb41-res-dsfgsq-iq1s-fix-3", 9)])
        self.assertEqual(sorted(t for p in plan if p[0] == "dsfgsq-iq1s" for t in p[4]), sorted(fix["dsfgsq-iq1s"]))
        for key, n in (("dsfgsq-iq1s", 3), ("dsfgsq-iq1m", 2)):
            runs = first_attempt_runs("tb41", key, f"gap-tb41-pi-{key}")
            for i in range(1, n + 1):
                self.assertIn(f"tb41-res-{key}-fix-{i}", runs)

    def test_gap_tb41_res_fix2_reruns_server_errors_as_part_3(self):
        from scripts.queue_suites import SUITES
        from scripts.build_leaderboard.runs import first_attempt_runs
        cfg = SUITES["gap-tb41-res-fix2"]
        self.assertTrue(cfg["priority"])
        plan = list(plan_parts("gap-tb41-res-fix2", cfg, fix={"dsfgsq-iq1m": list("abcd")}))
        self.assertEqual([(p[2], p[3], p[4]) for p in plan], [("dsfgsq-iq1m-3", "tb41-res-dsfgsq-iq1m-fix-3", list("abcd"))])
        self.assertEqual(plan[0][1], next(plan_parts("gap-tb41-res-fix", SUITES["gap-tb41-res-fix"], fix={"dsfgsq-iq1m": ["a"]}))[1])
        runs = first_attempt_runs("tb41", "dsfgsq-iq1m", "gap-tb41-pi-dsfgsq-iq1m")
        self.assertLess(runs.index("tb41-res-dsfgsq-iq1m-fix-2"), runs.index("tb41-res-dsfgsq-iq1m-fix-3"))

    def test_tb41_fixes_for_first_attempts_short_of_48_after_the_24h_limit(self):
        from scripts.queue_suites import SUITES
        from scripts.build_leaderboard.runs import first_attempt_runs
        # nemo-q8-gt: its own suite, same serving as nemogt-tb41-pi, one job of <=12 tasks (a single part has no -<n>)
        cfg = SUITES["nemogt-tb41-res-fix"]
        self.assertTrue(cfg["priority"])
        plan = list(plan_parts("nemogt-tb41-res-fix", cfg, fix={"nemo-q8-gt": list("abcdefghi")}))
        self.assertEqual([(p[2], p[3], len(p[4])) for p in plan], [("nemo-q8-gt", "tb41-res-nemo-q8-gt-fix", 9)])
        first = next(plan_parts("nemogt-tb41-pi", SUITES["nemogt-tb41-pi"], only=["nemo-q8-gt"]))
        self.assertEqual(plan[0][1], first[1])
        # dsfgsq-iq2xxs: 12 tasks, one tb41-res job; muse15gsq-iq2s: one tb41-pv job; both the gap-tb41-pi serving
        for suite, key, n, job in (("late-tb41-res-fix", "dsfgsq-iq2xxs", 12, "tb41-res-dsfgsq-iq2xxs-fix"),
                                   ("late-tb41-pv-fix", "muse15gsq-iq2s", 5, "tb41-pv-muse15gsq-iq2s-fix")):
            self.assertTrue(SUITES[suite]["priority"])
            plan = list(plan_parts(suite, SUITES[suite], fix={key: [f"t{i}" for i in range(n)]}))
            self.assertEqual([(p[2], p[3], len(p[4])) for p in plan], [(key, job, n)])
            self.assertEqual(plan[0][1], next(plan_parts("gap-tb41-pi", SUITES["gap-tb41-pi"], only=[key]))[1])
        # the TB 4.1 board reads them after the first attempt
        for key, first, job in (("nemo-q8-gt", "nemogt-tb41-pi-nemo-q8-gt", "tb41-res-nemo-q8-gt-fix"),
                                ("dsfgsq-iq2xxs", "gap-tb41-pi-dsfgsq-iq2xxs", "tb41-res-dsfgsq-iq2xxs-fix"),
                                ("muse15gsq-iq2s", "gap-tb41-pi-muse15gsq-iq2s", "tb41-pv-muse15gsq-iq2s-fix")):
            runs = first_attempt_runs("tb41", key, first)
            self.assertLess(runs.index(first), runs.index(job))

    def test_rows_out_of_the_top30_have_their_pending_3rd_attempts_off(self):
        from scripts.queue_suites import OFF_KEYS
        # tcap-nvfp4-xhigh's came back on 2026-12-29 (#20 on index v0.3; tests/test_top30_filler_1229.py)
        self.assertIn("rep3-tb21-pi__nvfp4", OFF_KEYS)
        # approved before the top-30 rule, then dropped by the user (2026-12-27): off too
        for k in ("tb41-pv2-rest__qwen4-piad-q8", "tb41-pv2-rest__muse15ac-iq2xxsrm-1", "tb41-pv2-rest__muse15ac-iq2xxsrm-2"):
            self.assertIn(k, OFF_KEYS)
        self.assertNotIn("tb41-pv2-rest__qwen4-q2", OFF_KEYS)

    def test_rep3_deepswe_fix_dsfgsq_iq2xxs(self):
        from scripts.queue_suites import SUITES
        from scripts.build_leaderboard.runs import deepswe_runs
        from harbor_hf.run_index import RunIndex
        cfg = SUITES["rep3-deepswe-pi-fix"]
        plan = list(plan_parts("rep3-deepswe-pi-fix", cfg, fix={"dsfgsq-iq2xxs": ["koota-query-predicates"]}))
        self.assertEqual([(p[2], p[3]) for p in plan], [("dsfgsq-iq2xxs", "rep3-deepswe-pi-dsfgsq-iq2xxs-fix")])
        names = [f"rep3-deepswe-pi-dsfgsq-iq2xxs-{i}" for i in range(1, 9)] + ["rep3-deepswe-pi-dsfgsq-iq2xxs-fix"]
        self.assertEqual(deepswe_runs("dsfgsq-iq2xxs", 3, RunIndex(set(names)))[-1], "rep3-deepswe-pi-dsfgsq-iq2xxs-fix")


class NanbeigeQ4FixTest(unittest.TestCase):
    """2026-12-26: Nanbeige Q4_K_M DeepSWE fix parts, and the two Nanbeige TB 2.1 reruns taken off the queue."""

    def test_q4km_fix_parts_are_read_after_the_row(self):
        from scripts.queue_suites import SUITES, parse_settings
        from scripts.build_leaderboard.runs import DEEPSWE_ATTEMPT1
        cfg = SUITES["nanbq4-deepswe-pi-fix"]
        self.assertEqual([r[0] for r in cfg["rows"]], ["nanb43-q4km"])
        self.assertEqual(parse_settings(cfg["rows"][0][1]).get("JOB_FLAVOR"), "rtx-pro-6000")
        tasks = [f"t{i}" for i in range(25)]
        plan = list(plan_parts("nanbq4-deepswe-pi-fix", cfg, fix={"nanb43-q4km": tasks}))
        self.assertEqual([p[3] for p in plan], [f"nanb-deepswe-pi-nanb43-q4km-fix-{i}" for i in (1, 2, 3)])
        self.assertEqual(sorted(t for p in plan for t in p[4]), sorted(tasks))
        self.assertTrue(all(len(p[4]) <= 10 for p in plan))
        self.assertIn("nanb-deepswe-pi-{k}-fix[n]", DEEPSWE_ATTEMPT1)

    def test_nanbeige_tb21_reruns_are_off(self):
        from scripts.queue_suites import OFF_KEYS
        self.assertIn("nanbf16-tb21-pi__nanb43-q8", OFF_KEYS)
        self.assertIn("nanbf16-tb21-pi__nanb43-q4km", OFF_KEYS)


class GlmRepFixTest(unittest.TestCase):
    """2026-12-26: GLM-5.4's repeat DeepSWE trials lost to provider 429s are ungraded and rerun as rep<n>-...-fix."""

    def test_glm_rep_fix_suites(self):
        from scripts.queue_suites import SUITES, parse_settings
        from harbor_hf import grading
        for a in (2, 3):
            cfg = SUITES[f"rep{a}glm-deepswe-pi-fix"]
            self.assertEqual([r[0] for r in cfg["rows"]], ["api-glm54"])
            self.assertEqual(parse_settings(cfg["rows"][0][1])["N_CONCURRENT"], "4")
            plan = list(plan_parts(f"rep{a}glm-deepswe-pi-fix", cfg, fix={"api-glm54": list("abcdefghijkl")}))
            self.assertEqual([p[3] for p in plan], [f"rep{a}-deepswe-pi-api-glm54-fix-1", f"rep{a}-deepswe-pi-api-glm54-fix-2"])
            self.assertTrue(grading.server_error_trials()[f"rep{a}-deepswe-pi-api-glm54-1"])


class SabiNoemaTest(unittest.TestCase):
    def test_full_evals_run_on_one_h200_at_full_context(self):
        from scripts.queue_suites import SUITES, parse_settings
        for suite in ("rq-tb21-pi", "rq-deepswe-pi"):
            env = parse_settings(next(r[1] for r in SUITES[suite]["rows"] if r[0] == "sabi15-q8"))
            self.assertEqual(env["JOB_FLAVOR"], "h200")
            self.assertEqual(env["LLAMA_BUILD_REPO"], "OpenEvals/llama-cpp-loopres-build")
            self.assertNotIn("LLAMA_CTX", env)  # serve_llama.sh default: 262144


class NemoGsqMoreQuantsTest(unittest.TestCase):
    """2026-12-26 ~11:10: the GSQ-RCO repo's IQ3_XXS / IQ2_S / IQ2_XS builds, first attempts with the IQ3_S row's spec."""

    def test_new_quants_match_the_iq3s_row_except_the_file(self):
        from scripts.queue_suites import SUITES, parse_settings
        new = {"nemogsq-iq3xxs": "GSQ-RCO-IQ3_XXS", "nemogsq-iq2s": "GSQ-RCO-IQ2_S", "nemogsq-iq2xs": "GSQ-RCO-IQ2_XS"}
        for suite in ("rq-tb21-pi", "rq-deepswe-pi"):
            rows = {k: parse_settings(s) for k, s, _ in SUITES[suite]["rows"]}
            ref = rows["nemogsq-iq3s"]
            for k, quant in new.items():
                self.assertEqual(rows[k]["GGUF_QUANT"], quant)
                self.assertEqual({x: v for x, v in rows[k].items() if x != "GGUF_QUANT"},
                                 {x: v for x, v in ref.items() if x != "GGUF_QUANT"}, (suite, k))
                self.assertEqual(rows[k]["JOB_FLAVOR"], "rtx-pro-6000")
            self.assertFalse(SUITES[suite].get("priority"))


HELD_PI_KEYS = ("ab-pi-top30__muse15meta-nvfp4",)  # string arguments: reruns as ab-pi-top30-r2 (2026-12-26)


class AutomationBenchPiOnlyTest(unittest.TestCase):
    """2026-12-26 ~11:00: AutomationBench runs with Pi only: no auto-bench spec (BENCHMARK=automationbench, no AGENT=pi) launches."""

    def test_every_autobench_row_is_off_and_pi_rows_are_not(self):
        from scripts.queue_suites import (AB_API_HELD, AB_SPLIT_OFF, AB_AUTOBENCH_SUITES, OFF_KEYS, PRUNED_1228, SKIP_1228, STOP_1229, SUITES,
                                          TIED_1228, parse_settings)
        for name, cfg in SUITES.items():
            env = parse_settings(cfg.get("env", ""))
            if env.get("BENCHMARK") != "automationbench":
                continue
            pi = env.get("AGENT") == "pi"
            self.assertEqual(name in AB_AUTOBENCH_SUITES, not pi, name)
            for k, s, _ in cfg["rows"]:
                pi_row = parse_settings(s).get("AGENT", env.get("AGENT")) == "pi"
                if f"{name}__{k}" in HELD_PI_KEYS:  # a Pi row held for a harness fix, rerun under another suite
                    self.assertIn(f"{name}__{k}", OFF_KEYS)
                    continue
                if f"{name}__{k}" in PRUNED_1228:  # 2026-12-28 ~13:10: pruned off-frontier rows (tests/test_pruned_1228.py)
                    continue
                if f"{name}__{k}" in {*TIED_1228, *SKIP_1228}:  # 2026-12-28: tied / skipped quants (tests/test_tied_1228.py)
                    continue
                if f"{name}__{k}" in AB_API_HELD:  # 2026-12-28: API row waiting for its provider (tests/test_ab_api_1228.py)
                    continue
                if f"{name}__{k}" in STOP_1229:  # 2026-12-29: pruned row's AB repeats, folded from the stop list (tests/test_c0938_1229.py)
                    continue
                if f"{name}__{k}" in AB_SPLIT_OFF:  # 2026-12-30: attempt runs per domain (tests/test_ab_domain_split.py)
                    continue
                if f"{name}__{k}" in ("ab-pi-rep2cov3__ling3t-q6k", "ab-pi-rep3cov3__ling3t-q6k"):  # set to 0 (test_ab_zero_0102)
                    self.assertIn(f"{name}__{k}", OFF_KEYS)
                    continue
                self.assertEqual(f"{name}__{k}" in OFF_KEYS, not pi_row, (name, k))
        self.assertIn("ab-pi-probe", SUITES)
        self.assertIn("ab-probe__qwen4-q8", OFF_KEYS)
        self.assertNotIn("ab-pi-probe__qwen4-q8", OFF_KEYS)


class PauseAbAndTB41RepeatsTest(unittest.TestCase):
    """2026-12-26 ~10:00: AutomationBench top 30 paused (launched rows keep running), attempt 3 on TB 4.1 for the top 30."""

    def test_unlaunched_ab_top30_rows_are_off(self):
        from scripts.queue_suites import AB_TOP30, AB_TOP30_LAUNCHED, AB_TOP30_PAUSED, OFF_KEYS
        self.assertTrue(set(AB_TOP30_LAUNCHED) <= set(AB_TOP30))
        self.assertEqual(set(AB_TOP30_PAUSED), set(AB_TOP30) - set(AB_TOP30_LAUNCHED))
        self.assertEqual(len(AB_TOP30_PAUSED), 17)
        for k in AB_TOP30:
            self.assertIn(f"ab-top30__{k}", OFF_KEYS, k)  # 11:00: every auto-bench row off (AutomationBenchPiOnlyTest)


    def test_rep3_tb41_rows_take_their_first_attempt_settings(self):
        from scripts.queue_suites import REPEAT_TB41, REPEAT_TB41_B, SUITES
        cfg = SUITES["rep3-tb41-pi"]
        self.assertEqual(cfg["subset"], "terminal-bench-4.1-50.txt")
        self.assertFalse(cfg["priority"])
        self.assertIn("JOB_TIMEOUT=48h", cfg["env"])
        self.assertEqual(cfg["env"].replace("JOB_TIMEOUT=48h", "JOB_TIMEOUT=24h"), SUITES["tb41-pv"]["env"])
        self.assertEqual([k for k, _, _ in cfg["rows"]], REPEAT_TB41 + REPEAT_TB41_B)
        first = {k: s for suite in ("mag-tb41-pi", "new2-tb41-pi", "tb41-pv") for k, s, _ in SUITES[suite]["rows"]}
        first_b = {k: s for suite in ("nemogt-tb41-pi", "gap-tb41-pi", "hy41-tb41-pi") for k, s, _ in SUITES[suite]["rows"]}
        for k, s, parts in cfg["rows"]:
            self.assertEqual((s, parts), ((first if k in REPEAT_TB41 else first_b)[k], 1), k)
        self.assertEqual([p[3] for p in plan_parts("rep3-tb41-pi", cfg)],
                         [f"rep3-tb41-pi-{k}" for k in REPEAT_TB41 + REPEAT_TB41_B])
        self.assertNotIn("muse15mag-iq3xxs", REPEAT_TB41)

    def test_rep2_tb41_rows_have_no_second_attempt_and_take_first_attempt_settings(self):
        from scripts.queue_suites import REPEAT_TB41, REPEAT_TB41_B, SUITES
        cfg = SUITES["rep2-tb41-pi"]
        self.assertEqual({k: v for k, v in cfg.items() if k != "rows"},
                         {k: v for k, v in SUITES["rep3-tb41-pi"].items() if k != "rows"})
        self.assertEqual([k for k, _, _ in cfg["rows"]], REPEAT_TB41_B)
        self.assertFalse(set(REPEAT_TB41_B) & set(REPEAT_TB41))
        pv2 = {k for k, _, _ in SUITES["tb41-pv2"]["rows"]}
        self.assertFalse(set(REPEAT_TB41_B) & pv2)  # attempt 2 is rep2-tb41-pi only where there is no tb41-pv2 run
        first = {k: s for suite in ("nemogt-tb41-pi", "gap-tb41-pi", "hy41-tb41-pi") for k, s, _ in SUITES[suite]["rows"]}
        for k, s, parts in cfg["rows"]:
            self.assertEqual((s, parts), (first[k], 1), k)
        self.assertEqual([p[3] for p in plan_parts("rep2-tb41-pi", cfg)], [f"rep2-tb41-pi-{k}" for k in REPEAT_TB41_B])
        for k in ("nemo-q8-gt", "dsfgsq-iq2xxs", "dsfgsq-iq1m", "muse15gsq-iq2s"):
            self.assertNotIn(k, REPEAT_TB41_B)


class ApiDsfMaxRepeatsTest(unittest.TestCase):
    """2026-12-28: api-dsf-max's 2nd and 3rd attempts run in the requests tier (rq-) under the job names the boards read
    for repeats (job_prefix), at 4 requests per job."""

    def test_jobs_are_named_as_repeats_and_read_by_the_boards(self):
        from scripts.queue_suites import SUITES, parse_settings
        from scripts.build_leaderboard.runs import deepswe_runs, tb21_runs
        from harbor_hf.run_index import RunIndex
        for a in (2, 3):
            ds, tb = SUITES[f"rq-rep{a}dsf-deepswe-pi"], SUITES[f"rq-rep{a}dsf-tb21-pi"]
            for cfg in (ds, tb):
                self.assertEqual([r[0] for r in cfg["rows"]], ["api-dsf-max"])
                env = parse_settings(cfg["rows"][0][1])
                self.assertEqual((env["N_CONCURRENT"], env["REASONING_EFFORT"]), ("4", "max"))
                self.assertFalse(cfg["priority"])
            plan = list(plan_parts(f"rq-rep{a}dsf-deepswe-pi", ds, row_tasks={"api-dsf-max": [str(i) for i in range(113)]}))
            jobs = [p[3] for p in plan]
            self.assertEqual(jobs, [f"rep{a}-deepswe-pi-api-dsf-max-1", f"rep{a}-deepswe-pi-api-dsf-max-2"])
            self.assertEqual(sorted(t for p in plan for t in p[4]), sorted(str(i) for i in range(113)))
            self.assertEqual(deepswe_runs("api-dsf-max", a, RunIndex(set(jobs))), jobs)
            (tb_job,) = [p[3] for p in plan_parts(f"rq-rep{a}dsf-tb21-pi", tb)]
            self.assertEqual(tb_job, f"rep{a}-tb21-pi-api-dsf-max")
            self.assertEqual(tb21_runs("api-dsf-max", "x", a, RunIndex({tb_job})), [tb_job])


class H200FillerTB41Test(unittest.TestCase):
    """2026-12-29 15:38 check: TB 4.1 H200 filler (nemo-q4-gt-max attempt 1, dsfgsq-iq1m attempts 2-3)."""

    def test_filler_suites(self):
        from scripts.build_leaderboard.runs import BOARDS
        from scripts.queue_suites import OFF_KEYS, SUITES, _first_tb41_settings
        from scripts.verify import logic as L
        self.assertIn("nemo-q4-gt-max", [k for k, _, _ in SUITES["gap3-tb41-pi"]["rows"]])
        self.assertNotIn("gap3-tb41-pi__nemo-q4-gt-max", OFF_KEYS)
        for a in (2, 3):
            cfg = SUITES[f"rep{a}b-tb41-pi"]
            self.assertEqual({k: v for k, v in cfg.items() if k not in ("rows", "job_prefix")},
                             {k: v for k, v in SUITES["rep3-tb41-pi"].items() if k != "rows"})
            self.assertEqual(cfg["rows"], [("dsfgsq-iq1m", _first_tb41_settings("dsfgsq-iq1m"), 1)])
            self.assertEqual([p[3] for p in plan_parts(f"rep{a}b-tb41-pi", cfg)], [f"rep{a}-tb41-pi-dsfgsq-iq1m"])
            self.assertEqual(BOARDS["tb41"]["repeats"]("dsfgsq-iq1m", a), f"rep{a}-tb41-pi-dsfgsq-iq1m")
            self.assertEqual(L.attempt_of(f"rep{a}b-tb41-pi"), a)
            self.assertNotIn(f"rep{a}b-tb41-pi__dsfgsq-iq1m", OFF_KEYS)
            self.assertTrue(L.top30_exception(f"rep{a}b-tb41-pi", "dsfgsq-iq1m", ["x"] * 17 + ["dsfgsq-iq1m-max"]))
            self.assertIsNone(L.top30_exception(f"rep{a}b-tb41-pi", "dsfgsq-iq1m", ["x"] * 40 + ["dsfgsq-iq1m-max"]))
