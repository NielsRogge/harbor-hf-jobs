"""TB 4.1 for the top API rows at top effort (user, 2026-12-30 ~08:15): suites, job names, settings and board wiring."""
import unittest

from scripts import queue_suites as q
from scripts.build_leaderboard import runs
from scripts.build_leaderboard.models import describe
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
        self.assertEqual(env_of("apitop-tb41-pi", "api-dsf-max")["REASONING_EFFORT"], "max")
        self.assertEqual(env_of("apitop-tb41-pi", "api-nemoflash-preview"), env_of("nfp-tb21-pi", "api-nemoflash-preview"))
        self.assertEqual(env_of("apitop-tb41-pi", "api-qwen4-xhigh2"), env_of("effort-qwen4-tb21-pi", "api-qwen4-xhigh2"))
        self.assertEqual(env_of("rep2apitop-tb41-pi", "api-glm54"), env_of("gap-tb41-pi", "api-glm54"))

    def test_dsf_on_primeintellect_as_automationbench(self):
        # user 2026-12-30 ~09:55 UTC: api-dsf-max's TB 4.1 attempts 1-3 via primeintellect, as its AutomationBench runs
        for s in ("apitop-tb41-pi", "rep2apitop-tb41-pi", "rep3apitop-tb41-pi"):
            row = dict((k, st) for k, st, _ in q.SUITES[s]["rows"])["api-dsf-max"]
            for tok in ("PROVIDER", "PRICE_IN", "PRICE_OUT", "N_CONCURRENT", "MODEL_ID", "REASONING_EFFORT"):
                self.assertEqual(row.count(f"{tok}="), 1, (s, tok))  # one value each, no shadowed token
            e, ab = env_of(s, "api-dsf-max"), env_of("ab-pi-api", "api-dsf-max")
            for k in ("MODEL_ID", "PROVIDER", "PRICE_IN", "PRICE_OUT", "N_CONCURRENT", "REASONING_EFFORT"):
                self.assertEqual(e[k], ab[k], (s, k))
            self.assertEqual((e["PROVIDER"], e["N_CONCURRENT"], e["REASONING_EFFORT"]), ("primeintellect", "6", "max"))
            self.assertEqual(q.parse_settings(q.SUITES[s]["env"])["AGENT"], "pi")
        # its DeepSWE / TB 2.1 specs keep inferact-vllm
        self.assertEqual(env_of("rq-rep2dsf-tb21-pi", "api-dsf-max")["PROVIDER"], "inferact-vllm")
        e = [x for x in runs.suite_entries("apitop-tb41-pi") if x["key"] == "api-dsf-max"][0]
        r = describe("api-dsf-max", e)
        self.assertEqual(r["serving"], "PrimeIntellect via HF router")
        self.assertEqual(r["reasoning_effort"], "max")
        self.assertEqual(e["flavor"], "cpu-basic")

    def test_board_gated(self):
        self.assertIn("apitop-tb41-pi", runs.BOARDS["tb41"]["suites"])
        self.assertEqual(runs.SUITE_ROWS["apitop-tb41-pi"],  # dsf/nemoflash published 12-30 15:38; qwen4 after its attempt-1 fix
                         {"api-dsf-max", "api-nemoflash-preview", "api-qwen4-xhigh2"})
        self.assertEqual(runs.first_attempt_runs("tb41", "api-qwen4-xhigh2", "apitop-tb41-pi-api-qwen4-xhigh2")[-3],
                         "tb41-pv-api-qwen4-xhigh2-fix")
        self.assertEqual(runs.BOARDS["tb41"]["repeats"]("api-dsf-max", 2), "rep2-tb41-pi-api-dsf-max")

    def test_inkling_api_attempt3(self):
        # user 2027-01-01 ~12:15: "run Inkling attempt 3 only" (cap $60): same spec as attempts 1-2, read as attempt 3
        s = "rep3apiink-tb41-pi"
        cfg = q.SUITES[s]
        self.assertEqual(cfg["rows"], [r for r in q.SUITES["tb41-pv"]["rows"] if r[0] == "api-inkling"])
        self.assertEqual(cfg["rows"], [r for r in q.SUITES["tb41-pv2"]["rows"] if r[0] == "api-inkling"])
        e = env_of(s, "api-inkling")
        self.assertEqual((e["PROVIDER"], e["N_CONCURRENT"]), ("primeintellect", "16"))
        self.assertNotIn("REASONING_EFFORT", e)
        self.assertNotIn("JOB_FLAVOR", e)
        env = q.parse_settings(cfg["env"])
        self.assertEqual((env["JOB_TIMEOUT"], env["AGENT"], env["TRACES_REPO"]),
                         ("24h", "pi", "OpenEvals/terminal-bench-harbor-traces"))
        self.assertEqual(cfg["subset"], "terminal-bench-4.1-50.txt")
        self.assertFalse(cfg.get("fix") or cfg.get("priority"))
        names = [n for _, _, _, n, _ in plan_parts(s, cfg, tasks=["t"])]
        self.assertEqual(names, ["rep3-tb41-pi-api-inkling"])
        self.assertEqual(runs.BOARDS["tb41"]["repeats"]("api-inkling", 3), names[0])
        self.assertEqual((logic.attempt_of(s), logic.bench_of_name(s)), (3, "tb41"))
        self.assertTrue(logic.top30_exception(s, "api-inkling", []))

    def test_verify_exceptions(self):
        self.assertIn("api-glm54", rules.TOP30_EXCEPTIONS["rep2apitop-tb41-pi"])
        self.assertNotIn("api-inkling-xhigh", rules.TOP30_EXCEPTIONS["rep3apitop-tb41-pi"])


if __name__ == "__main__":
    unittest.main()
