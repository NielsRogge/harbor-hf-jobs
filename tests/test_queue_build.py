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
        self.assertTrue(nanb["defer"] and not nanb["priority"] and not gap["priority"])
        self.assertEqual(gap["subset"], "terminal-bench-4.1-50.txt")
        self.assertTrue({"gap-tb41-pi", "gapnanb-tb41-pi"} <= set(BOARDS["tb41"]["suites"]))


class NightFixSuitesTest(unittest.TestCase):
    """2026-12-25: off keys for one suite of a row, and the two DeepSWE fix suites."""

    def test_off_keys_name_existing_specs_only_in_their_suite(self):
        from scripts.queue_suites import OFF_KEYS, OFF_QUEUE, SUITES
        for q in OFF_KEYS:
            suite, key = q.split("__")
            self.assertIn(key, [r[0] for r in SUITES[suite]["rows"]])
            self.assertFalse(key.startswith(OFF_QUEUE))
        # the same rows' DeepSWE repeats stay on the queue (OFF_KEYS are exact queue keys)
        self.assertNotIn("rep3-deepswe-pi__gsq-q3kxl", OFF_KEYS)

    def test_fix_suites_name_jobs_the_boards_read(self):
        from scripts.queue_suites import SUITES
        for suite, row, tasks, job in [
            ("rep3-deepswe-pi-fix", "q38fn-q2", list("abcde"), "rep3-deepswe-pi-q38fn-q2-fix"),
            ("rep2-deepswe-pi-fix", "nemo-mxfp4", list("abcd"), "rep2-deepswe-pi-nemo-mxfp4-fix"),
            ("nanb-deepswe-pi-fix", "nanb43-bf16v", list("abcdef"), "nanb-deepswe-pi-nanb43-bf16v-fix"),
        ]:
            cfg = SUITES[suite]
            self.assertEqual([r[0] for r in cfg["rows"]], [row])
            self.assertIn("HF_JOBS_TASK_FLAVORS=", cfg["env"])
            plan = list(plan_parts(suite, cfg, fix={row: tasks}))
            self.assertEqual([(p[3], p[4]) for p in plan], [(job, tasks)])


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
