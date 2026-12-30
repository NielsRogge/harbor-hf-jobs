"""TB 4.1 for the top API rows at top effort (user, 2026-12-30 ~08:15): suites, job names, settings and board wiring."""
import unittest

from scripts import queue_suites as q
from scripts.build_leaderboard import runs
from scripts.queue_build import plan_parts
from scripts.verify import logic, rules


def env_of(suite, key):
    return q.parse_settings(dict((k, s) for k, s, _ in q.SUITES[suite]["rows"])[key])


class ApiTb41TopTest(unittest.TestCase):
    def test_rows_and_job_names(self):
        self.assertEqual([k for k, _, _ in q.SUITES["apitop-tb41-pi"]["rows"]],
                         ["api-dsf-max", "api-nemoflash-preview", "api-qwen4-xhigh2"])
        for a in (2, 3):
            s = f"rep{a}apitop-tb41-pi"
            names = [n for _, _, _, n, _ in plan_parts(s, q.SUITES[s], tasks=["t"])]
            self.assertEqual(names, [f"rep{a}-tb41-pi-{k}" for k in
                                     ("api-dsf-max", "api-nemoflash-preview", "api-glm54", "api-qwen4-xhigh2")])
            self.assertEqual(logic.attempt_of(s), a)
            self.assertEqual(logic.bench_of_name(s), "tb41")
        names = [n for _, _, _, n, _ in plan_parts("apitop-tb41-pi", q.SUITES["apitop-tb41-pi"], tasks=["t"])]
        self.assertEqual(names[0], "apitop-tb41-pi-api-dsf-max")

    def test_tb41_terms_and_cpu_only(self):
        for s in ("apitop-tb41-pi", "rep2apitop-tb41-pi", "rep3apitop-tb41-pi"):
            cfg = q.SUITES[s]
            env = q.parse_settings(cfg["env"])
            self.assertEqual(env["BENCHMARK"], "terminal-bench")
            self.assertEqual(env["TB_REVISION"], "v4.1.0")
            self.assertEqual(env["TRACES_REPO"], "OpenEvals/terminal-bench-harbor-traces")
            self.assertEqual(cfg["subset"], "terminal-bench-4.1-50.txt")
            self.assertFalse(cfg.get("fix"))
            for k, s2, _ in cfg["rows"]:
                e = q.parse_settings(s2)
                self.assertIn("MODEL_ID", e)  # API row: cpu-basic orchestrator, no GPU
                self.assertNotIn("JOB_FLAVOR", e)

    def test_same_provider_effort_requests_as_ranked_specs(self):
        self.assertEqual(env_of("apitop-tb41-pi", "api-dsf-max")["N_CONCURRENT"], "4")
        self.assertEqual(env_of("apitop-tb41-pi", "api-dsf-max")["REASONING_EFFORT"], "max")
        self.assertEqual(env_of("apitop-tb41-pi", "api-dsf-max")["PROVIDER"],
                         env_of("rq-rep2dsf-tb21-pi", "api-dsf-max")["PROVIDER"])
        self.assertEqual(env_of("apitop-tb41-pi", "api-nemoflash-preview"), env_of("nfp-tb21-pi", "api-nemoflash-preview"))
        self.assertEqual(env_of("apitop-tb41-pi", "api-qwen4-xhigh2"), env_of("effort-qwen4-tb21-pi", "api-qwen4-xhigh2"))
        self.assertEqual(env_of("rep2apitop-tb41-pi", "api-glm54"), env_of("gap-tb41-pi", "api-glm54"))

    def test_board_gated(self):
        self.assertIn("apitop-tb41-pi", runs.BOARDS["tb41"]["suites"])
        self.assertEqual(runs.SUITE_ROWS["apitop-tb41-pi"], set())
        self.assertEqual(runs.BOARDS["tb41"]["repeats"]("api-dsf-max", 2), "rep2-tb41-pi-api-dsf-max")

    def test_verify_exceptions(self):
        self.assertIn("api-glm54", rules.TOP30_EXCEPTIONS["rep2apitop-tb41-pi"])
        self.assertNotIn("api-inkling-xhigh", rules.TOP30_EXCEPTIONS["rep3apitop-tb41-pi"])


if __name__ == "__main__":
    unittest.main()
