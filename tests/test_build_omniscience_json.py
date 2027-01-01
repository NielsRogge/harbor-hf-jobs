"""The Omniscience board's figures: net score, accuracy and hallucination rate from the grades."""
import unittest

from scripts.build_omniscience_json import row


class OmniscienceJsonTest(unittest.TestCase):
    def test_row(self):
        a = {"q1": "A", "q2": "B", "q3": "C", "q4": "D"}
        r = row("Qwen4 NVFP4 (vLLM, xhigh)", [a, {**a, "q4": "B"}], {"Qwen4 NVFP4 (vLLM, high)": "Qwen4-35B-A3B"})
        self.assertEqual((r["om_index"], r["acc"], r["halluc"]), (-12.5, 25.0, 50.0))   # 2 right, 3 wrong of 8; 3 wrong of 6 missed
        self.assertEqual((r["correct"], r["wrong"], r["partial"], r["abstained"]), (25.0, 37.5, 25.0, 12.5))
        self.assertEqual((r["mem_model"], r["base_model"], r["api"], r["attempt_index"]), ("Qwen4 NVFP4 (vLLM, high)", "Qwen4-35B-A3B", False, [0.0, -25.0]))

    def test_api_row_off_the_index(self):
        r = row("Hy4.1-flash (API, high)", [{"q1": "A", "q2": "B"}] * 2, {})
        self.assertEqual((r["api"], r["mem_model"], r["base_model"]), (True, None, "Hy4.1-flash"))


if __name__ == "__main__":
    unittest.main()
