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
        self.assertEqual(s["PROVIDER"], "primeintellect")  # $250 plan (12-28 ~19:55): AutomationBench via Prime Intellect
        self.assertEqual((s["PRICE_IN"], s["PRICE_OUT"]), ("1.2e-07", "4.8e-07"))
        self.assertEqual(s["MODEL_ID"], "deepseek-ai/DeepSeek-V4.1-Flash-1214")
        self.assertEqual(s["REASONING_EFFORT"], "max")
        self.assertEqual(s["N_CONCURRENT"], "6")  # last token wins, as the earlier API AutomationBench runs
        self.assertNotIn("JOB_FLAVOR", s)  # cpu-basic orchestrator, no GPU

    def test_same_terms_as_ab_pi_rest_api_rows(self):
        rest = {k: env(s) for k, s, _ in q.SUITES["ab-pi-rest"]["rows"] if k.startswith("api-")}
        self.assertEqual(set(rest), {"api-qwen4-xhigh2", "api-inkling-xhigh"})
        for e in rest.values():
            self.assertEqual(e["N_CONCURRENT"], "6")

    def test_reps_approved(self):
        self.assertTrue(q.AB_API_REPS_APPROVED)
        self.assertEqual(q.AB_API_REPS, ["api-dsf-max", "api-glm54", "api-qwen4-xhigh2", "api-inkling-xhigh"])
        for a in (2, 3):
            rows = {k: env(s) for k, s, _ in q.SUITES[f"ab-pi-rep{a}"]["rows"] if k.startswith("api-")}
            self.assertEqual(list(rows), q.AB_API_REPS)
            self.assertEqual({k: e["PROVIDER"] for k, e in rows.items()},
                             {"api-dsf-max": "primeintellect", "api-glm54": "modal", "api-qwen4-xhigh2": "primeintellect",
                              "api-inkling-xhigh": "primeintellect"})
            self.assertEqual(rows["api-dsf-max"]["REASONING_EFFORT"], "max")
            self.assertTrue(all(e["N_CONCURRENT"] == "6" for e in rows.values()))

    def test_dsf_other_benchmarks_keep_inferact(self):
        n = 0
        for name, cfg in q.SUITES.items():
            # TB 4.1 attempts 1-3 also run on primeintellect (user, 2026-12-30 ~09:55 UTC; tests/test_api_tb41_top.py)
            # and so do their output-cap reruns (capfix-tb41-api-a<n>, user 2027-01-01; tests/test_tb41_capfix.py)
            if name in ("ab-pi-api", "ab-pi-rep2", "ab-pi-rep3", "apitop-tb41-pi", "rep2apitop-tb41-pi", "rep3apitop-tb41-pi",
                        *q.CAPFIX_TB41_API):
                continue
            for k, s, _ in cfg.get("rows", []):
                if k == "api-dsf-max":
                    n += 1
                    self.assertEqual(env(s)["PROVIDER"], "inferact-vllm", name)
                    self.assertEqual((env(s)["PRICE_IN"], env(s)["PRICE_OUT"]), ("9e-07", "3.65e-06"), name)
        self.assertGreater(n, 5)

    def test_held_one_per_provider(self):
        order = q.AB_API_ORDER
        self.assertEqual(set(order), {"primeintellect", "modal"})
        keys = [k for ks in order.values() for k in ks]
        self.assertEqual(len(keys), len(set(keys)))
        self.assertEqual(sorted(keys), sorted(["ab-pi-api__api-dsf-max"] + [f"ab-pi-rep{a}__{r}" for a in (2, 3) for r in q.AB_API_REPS]))
        for prov, ks in order.items():
            released = [k for k in ks if k in q.AB_API_RELEASED]
            done = [k for k in ks if k in q.AB_API_DONE]
            self.assertLessEqual(len(released), 1, prov)  # one running job per provider
            self.assertEqual(done + released, list(ks[:len(done) + len(released)]), prov)  # finished, then released, in order
        for k in q.AB_API_HELD:
            self.assertIn(k, q.OFF_KEYS)
        for k in q.AB_API_RELEASED:
            self.assertNotIn(k, q.OFF_KEYS)
        for k in q.AB_API_DONE:
            self.assertNotIn(k, q.OFF_KEYS)
        self.assertEqual(set(q.AB_API_HELD) | set(q.AB_API_RELEASED) | set(q.AB_API_DONE), set(keys))
        self.assertLessEqual(len(q.RQ_REP_DSF_HELD), 3)  # inferact-vllm: api-dsf-max repeat fixes one at a time

    def test_ab_prices(self):
        from scripts.build_ab_json import API_PRICES
        self.assertEqual(API_PRICES[("deepseek-ai/DeepSeek-V4.1-Flash-1214", "primeintellect")], (0.12, 0.0024, 0.48))
        self.assertEqual(API_PRICES[("deepseek-ai/DeepSeek-V4.1-Flash-1214", "inferact-vllm")], (0.90, 0.085, 3.65))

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
