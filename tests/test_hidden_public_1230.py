"""Published hidden_reason strings carry the reason and evidence only (no user/date notes, PR numbers or row keys)."""
import re
import unittest

from scripts.build_leaderboard import hidden


class PublicReasonTest(unittest.TestCase):
    def test_internal_notes_stripped(self):
        names = {"muse15-q5km": "Muse UD-Q5_K_M (llama.cpp, xhigh)"}
        cases = {
            "left out of index v0.3: user 2026-12-29 ~17:20: dropped from v0.3, tied with muse15-q5km":
                "Left out of index v0.3: dropped from v0.3, tied with Muse UD-Q5_K_M (llama.cpp, xhigh)",
            "left out of index v0.3: tied (2026-12-28): no better than a smaller kept quant":
                "Left out of index v0.3: tied: no better than a smaller kept quant",
            "removed (user 2026-12-30 ~09:50): GigaChat4 scores low": "Removed: GigaChat4 scores low",
            "dropped from v0.3, a fine-tune no better than its base model (keep rule), PR #359":
                "Dropped from v0.3, a fine-tune no better than its base model",
            "Lossless copy (unsloth.ai/docs/models/mistral-5-nemochonk)": "Lossless copy (unsloth.ai/docs/models/mistral-5-nemochonk)",
        }
        for raw, want in cases.items():
            self.assertEqual(hidden.public(raw, names), want)

    def test_apply_publishes_clean_reason_and_keeps_label(self):
        data = {"rows": [{"key": "giga4-q8", "model": "GigaChat4 Q8_0"}, {"key": "x", "model": "X"}]}
        hidden.apply("tb21", data, lambda r: r["key"])
        h = {r["key"]: r for r in data["hidden_rows"]}["giga4-q8"]
        self.assertEqual(h["hidden_label"], "removed")
        self.assertFalse(re.search(r"user 20|~\d|PR #", h["hidden_reason"]), h["hidden_reason"])


if __name__ == "__main__":
    unittest.main()
