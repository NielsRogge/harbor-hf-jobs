"""AutomationBench for the ranked API rows (user, 2026-12-28 ~19:15: "yes we can queue CPU jobs for the API ones")."""
import unittest

from scripts import queue_suites as q
from scripts.verify import logic as L
from scripts.verify import rules as R


def env(s):
    return dict(t.split("=", 1) for t in s.split())


class AbApiTest(unittest.TestCase):
    def test_attempt1_suite(self):
        rows = q.SUITES["ab-pi-api"]["rows"]
        self.assertEqual([k for k, _, _ in rows], ["api-dsf-max"])
        e = env(q.SUITES["ab-pi-api"]["env"])
        self.assertEqual(e["BENCHMARK"], "automationbench")
        self.assertEqual(e["AGENT"], "pi")
        self.assertEqual(e["TRACES_REPO"], "OpenEvals/automationbench-local-results")
        self.assertEqual(e["JOB_TIMEOUT"], "48h")
        self.assertEqual(q.SUITES["ab-pi-api"]["env"], q.SUITES["ab-pi-rest"]["env"])
        self.assertFalse(q.SUITES["ab-pi-api"].get("priority"))
        s = env(rows[0][1])
        self.assertEqual(s["PROVIDER"], "inferact-vllm")
        self.assertEqual(s["REASONING_EFFORT"], "max")
        self.assertEqual(s["N_CONCURRENT"], "6")  # last token wins, as the earlier API AutomationBench runs
        self.assertNotIn("JOB_FLAVOR", s)  # cpu-basic orchestrator, no GPU

    def test_same_terms_as_ab_pi_rest_api_rows(self):
        rest = {k: env(s) for k, s, _ in q.SUITES["ab-pi-rest"]["rows"] if k.startswith("api-")}
        self.assertEqual(set(rest), {"api-qwen4-xhigh2", "api-inkling-xhigh"})
        for e in rest.values():
            self.assertEqual(e["N_CONCURRENT"], "6")

    def test_reps_wait_for_approval(self):
        self.assertFalse(q.AB_API_REPS_APPROVED)
        for a in (2, 3):
            self.assertFalse([k for k, _, _ in q.SUITES[f"ab-pi-rep{a}"]["rows"] if k.startswith("api-")])
        self.assertEqual(q.AB_API_REPS, ["api-dsf-max", "api-glm54", "api-qwen4-xhigh2", "api-inkling-xhigh"])

    def test_held_one_per_provider(self):
        for k in q.AB_API_HELD:
            self.assertIn(k, q.OFF_KEYS)
            self.assertTrue(k.startswith("ab-pi-api__"))

    def test_never_off_rows(self):
        for k in q.AB_API + q.AB_API_REPS:
            self.assertFalse(k.startswith(q.OFF_QUEUE))
            self.assertNotIn(k, q.PRUNED_1228_ROWS)
            self.assertNotIn(k, q.TIED_1228_ROWS)
            self.assertFalse(k.startswith("sa27-") or "unbound" in k)

    def test_verify_order_and_exceptions(self):
        self.assertEqual(L.queue_category("ab-pi-api"), "ab-coverage")
        self.assertEqual(L.queue_category("ab-pi-rest"), "ab-coverage")
        self.assertEqual(L.attempt_of("ab-pi-api"), 1)
        self.assertEqual(L.bench_of_name("ab-pi-api__api-dsf-max"), "ab")
        self.assertEqual(R.TOP30_EXCEPTIONS["ab-pi-api"], "*")
        e = {"BENCHMARK": "automationbench", "AGENT": "pi", "N_CONCURRENT": "6", "JOB_FLAVOR": "cpu-basic"}
        self.assertEqual(L.concurrency_verdict(e)[0], L.PASS)
        self.assertEqual(L.ab_harness_verdict(e)[0], L.PASS)


if __name__ == "__main__":
    unittest.main()
