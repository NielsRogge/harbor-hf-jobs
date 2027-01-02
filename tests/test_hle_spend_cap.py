"""evals/hle/run.py --max-usd: a hard spend cap for paid API runs (coordinator 2027-01-02, HLE on three API rows, $45 in all)."""
import importlib.util
import subprocess
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def runner():
    spec = importlib.util.spec_from_file_location("hle_run_cap", ROOT / "evals/hle/run.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class HttpError(Exception):
    status_code = 400


class BudgetTest(unittest.TestCase):
    def setUp(self):
        self.run = runner()
        self.prices = {"m:p": (1.0, 2.0), "j:c": (0.5, 1.0)}   # USD per million tokens

    def test_charges_usage_and_refuses_past_the_cap(self):
        b = self.run.Budget(1.0, self.prices)
        out = b.call("m:p", 1000, 100_000, lambda: ("ok", {"prompt_tokens": 800, "completion_tokens": 50_000}))
        self.assertEqual(out, "ok")
        self.assertAlmostEqual(b.spent, (800 * 1 + 50_000 * 2) / 1e6)
        self.assertEqual(b.reserved, 0)
        # worst case of the next call: 1000 in + 500,000 out = 1.001 USD > what is left
        with self.assertRaises(self.run.BudgetExceeded):
            b.call("m:p", 1000, 500_000, lambda: self.fail("sent past the cap"))

    def test_failed_calls_are_charged_conservatively(self):
        b = self.run.Budget(10.0, self.prices)

        def boom():
            raise ConnectionError("stream cut")
        with self.assertRaises(ConnectionError):
            b.call("m:p", 1000, 100_000, boom)
        self.assertAlmostEqual(b.spent, (1000 + 200_000) / 1e6)   # the whole reservation

        def refused():
            raise HttpError("bad request")
        with self.assertRaises(HttpError):
            b.call("m:p", 1000, 100_000, refused)
        self.assertAlmostEqual(b.spent, (1000 + 200_000 + 1000) / 1e6)   # + the prompt only

    def test_earlier_spend_counts(self):
        b = self.run.Budget(1.0, self.prices, spent=0.99)
        with self.assertRaises(self.run.BudgetExceeded):
            b.call("j:c", 100, 16384, lambda: ("x", None))

    def test_no_cap_no_check(self):
        b = self.run.Budget(None, {})
        self.assertEqual(b.call("any", 10**9, 10**9, lambda: ("x", None)), "x")

    def test_retry_does_not_retry_a_refused_call(self):
        calls = []

        def fn():
            calls.append(1)
            raise self.run.BudgetExceeded("cap")
        r = self.run.retry(fn, 8, "q")
        self.assertEqual(len(calls), 1)
        self.assertTrue(r["error"].startswith("BudgetExceeded"))

    def test_prompt_estimate_is_high(self):
        msgs = [{"role": "system", "content": "abcd" * 10}, {"role": "user", "content": [{"type": "text", "text": "x" * 100},
                {"type": "image_url", "image_url": {"url": "data:"}}]}]
        self.assertGreaterEqual(self.run.prompt_estimate(msgs), 20 + 50 + 3000)


class LaunchTest(unittest.TestCase):
    def test_launch_passes_attempt_and_cap(self):
        src = (ROOT / "evals/hle/launch.sh").read_text()
        self.assertIn('${ATTEMPT:+--attempt "$ATTEMPT"} ${MAX_USD:+--max-usd "$MAX_USD"}', src)
        # a job label value allows only [A-Za-z0-9_-]: the cap's '.' becomes '_' there (HF Jobs refused max-usd=3.8)
        self.assertIn('${MAX_USD:+--label "max-usd=${MAX_USD//./_}"}', src)
        self.assertNotIn('"max-usd=$MAX_USD"', src)
        import re, subprocess
        out = subprocess.run(['bash', '-c', 'MAX_USD=3.8; echo "max-usd=${MAX_USD//./_}"'], capture_output=True, text=True).stdout.strip()
        self.assertRegex(out.split('=', 1)[1], r'^[a-zA-Z0-9_-]*$')
        self.assertIn('name="hle-${model#*/}${ATTEMPT:+-a$ATTEMPT}"', src)
        self.assertIn("Qwen/Qwen4-35B-A3B|modal|xhigh", src)   # not primeintellect (65,536-token cut)
        self.assertIn("mistralai/NemoChonk-Flash-422B-A24B-Preview|mistral|max", src)
        self.assertIn("thinkingmachines/Inkling-2-Mini|${INKLING_PROVIDER:-primeintellect}|xhigh", src)
        self.assertEqual(subprocess.run(["bash", "-n", str(ROOT / "evals/hle/launch.sh")]).returncode, 0)


if __name__ == "__main__":
    unittest.main()
