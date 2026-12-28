"""Hy4.1-flash GGUFs on upstream llama.cpp b13681: AtomicChat's uncensored and unedited builds, AngelSlim's Q4_K_M, the
probe suite and the uncensored row's probe-gated full runs."""

import unittest

ROWS = ("hy41acu-adq5q4", "hy41ac-adq5q4", "hy41agb-q4km")


class Hy41B13681Test(unittest.TestCase):
    def test_probe_is_one_diagnostic_h200_job_per_row_on_the_sabi_probe_tasks(self):
        from scripts.queue_suites import SABI_PROBE_TASKS, SUITES, parse_settings
        cfg = SUITES["hy41ac-probe"]
        self.assertTrue(cfg["priority"] and cfg["diagnostic"])
        self.assertEqual(tuple(r[0] for r in cfg["rows"]), ROWS)
        for _key, spec, parts in cfg["rows"]:
            env = parse_settings(spec)
            self.assertEqual(parts, 1)
            self.assertEqual(env["TASKS"].split(","), list(SABI_PROBE_TASKS))
            self.assertEqual((env["JOB_FLAVOR"], env["N_CONCURRENT"]), ("h200", "4"))
            self.assertIn("--concurrency 1,4", env["LLAMA_PREBENCH_ARGS"])
            self.assertEqual((env["REASONING_HISTORY"], env["REASONING_EFFORT"]), ("keep", "high"))

    def test_rows_pin_repo_and_b13681_build_with_the_hy41ag_settings(self):
        from harbor_hf import models
        from scripts.queue_suites import parse_settings
        ag = parse_settings(models.rows("hy41ag-q4km")[0][1])
        for key, spec, _ in models.rows(*ROWS):
            env = parse_settings(spec)
            self.assertRegex(env["GGUF_REVISION"], r"^[0-9a-f]{40}$")
            self.assertEqual(env["LLAMA_BUILD_REPO"], "OpenEvals/llama-cpp-b13681-build")
            self.assertIn("b13681-1d113fe", env["LLAMA_BUILD_FILE"])
            self.assertEqual(env["LLAMA_SAMPLING"], ag["LLAMA_SAMPLING"])
            self.assertTrue(env["LLAMA_ARGS"].startswith(ag["LLAMA_ARGS"]), key)
            self.assertIn("-ot per_layer_token_embd[.]weight=CPU", env["LLAMA_ARGS"])
            self.assertEqual(env["JOB_FLAVOR"], "h200", key)
        agb = parse_settings(models.rows("hy41agb-q4km")[0][1])
        self.assertEqual({k: agb[k] for k in ("GGUF_REPO", "GGUF_REVISION", "GGUF_QUANT")},
                         {k: ag[k] for k in ("GGUF_REPO", "GGUF_REVISION", "GGUF_QUANT")})

    def test_uncensored_board_fields_and_top_effort(self):
        from harbor_hf import models, reasoning_effort
        b = models.board("hy41acu-adq5q4")
        self.assertEqual((b["name"], b["org"], b["family"], b["base_model"], b["quant"]),
                         ("Hy4.1-flash Uncensored", "AtomicChat", "Hy4.1-flash", "Hy4.1-flash", "AD-Q5_K-Q4_K"))
        self.assertEqual(b["deepswe_name"], "Hy4.1-flash Uncensored AD-Q5_K-Q4_K (llama.cpp, high, Pi)")
        self.assertEqual(reasoning_effort.top("Hy4.1-flash"), "high")

    def test_full_runs_are_request_rows_held_by_the_probe_gate(self):
        import scripts.queue_suites as q
        self.assertIn(q.HY41ACU, [r[0] for r in q.SUITES["rq-tb21-pi"]["rows"]])
        rows = {r[0]: r[2] for r in q.SUITES["rq-deepswe-pi"]["rows"]}
        self.assertEqual(rows[q.HY41ACU], 8)
        held = {f"rq-tb21-pi__{q.HY41ACU}", *(f"rq-deepswe-pi__{q.HY41ACU}-{i}" for i in range(1, 9)),
                f"ab-pi-rest__{q.HY41ACU}"}
        self.assertEqual(held <= set(q.OFF_KEYS), q.HY41ACU_PROBE_GATE)
        if not q.HY41ACU_PROBE_GATE:
            self.assertFalse(held & set(q.OFF_KEYS))

    def test_automationbench_in_ab_pi_rest_at_top_effort_and_excepted_by_verify(self):
        import scripts.queue_suites as q
        from scripts.verify import logic as L, rules as R
        rows = {k: q.parse_settings(s) for k, s, _ in q.SUITES["ab-pi-rest"]["rows"]}
        self.assertIn(q.HY41ACU, rows)
        self.assertEqual((rows[q.HY41ACU]["REASONING_EFFORT"], rows[q.HY41ACU]["JOB_FLAVOR"]), ("high", "h200"))
        self.assertEqual(set(q.AB_REST_REQUESTS), set(R.AB_REST_REQUESTS))
        self.assertTrue(L.top30_exception("ab-pi-rest", q.HY41ACU, []))
        self.assertIsNone(L.top30_exception("ab-pi-rest", "hy41ac-adq5q4", []))

    def test_angelslim_probe_is_off_it_does_not_load_upstream(self):
        import scripts.queue_suites as q
        self.assertIn("hy41ac-probe__hy41agb-q4km", q.OFF_KEYS)
        self.assertNotIn("hy41ac-probe__hy41acu-adq5q4", q.OFF_KEYS)

    def test_verify_holds_the_comparison_rows_outside_the_probe(self):
        from scripts.verify import logic as L
        self.assertFalse(L.off_reasons("hy41ac-probe__hy41ac-adq5q4", "hy41ac-adq5q4", set(), ()))
        self.assertFalse(L.off_reasons("hy41ac-probe__hy41agb-q4km", "hy41agb-q4km", set(), ()))
        self.assertTrue(L.off_reasons("rq-tb21-pi__hy41ac-adq5q4", "hy41ac-adq5q4", set(), ()))
        self.assertTrue(L.off_reasons("ab-pi-rest__hy41agb-q4km", "hy41agb-q4km", set(), ()))
        self.assertFalse(L.off_reasons("rq-tb21-pi__hy41acu-adq5q4", "hy41acu-adq5q4", set(), ()))

    def test_verify_requires_the_b13681_build(self):
        from scripts.verify import logic as L
        bad = L.engine_findings("hy41acu-adq5q4", {"GGUF_REPO": "u/Q", "GGUF_REVISION": "a",
                                                  "LLAMA_BUILD_FILE": "llama-server-hy41flash-6234f7e.tgz"}, None)
        self.assertTrue([x for x in bad if x[0] == L.FAIL and "b13681" in x[1]], bad)


if __name__ == "__main__":
    unittest.main()
