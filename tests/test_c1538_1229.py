import unittest


class C1538Test(unittest.TestCase):
    def test_ud35_rows_on_board(self):
        from scripts.build_leaderboard import runs
        self.assertEqual(runs.SUITE_ROWS["ud35-tb21-pi"], {"qwen4ud35-iq2xs", "qwen4ud35-iq3s", "qwen4ud35-q4kxl"})
        # 2026-12-31 15:38: IQ2_XS TB 4.1 attempt 1 at 50/50; 2027-01-01 15:38: + IQ3_S (attempt 1 + tb41-res-qwen4ud35-iq3s-fix)
        self.assertEqual(runs.SUITE_ROWS["ud35-tb41-pi"], {"qwen4ud35-iq2xs", "qwen4ud35-iq3s"})


if __name__ == "__main__":
    unittest.main()
