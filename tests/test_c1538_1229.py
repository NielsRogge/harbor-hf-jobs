import unittest


class C1538Test(unittest.TestCase):
    def test_ud35_rows_on_board(self):
        from scripts.build_leaderboard import runs
        self.assertEqual(runs.SUITE_ROWS["ud35-tb21-pi"], {"qwen4ud35-iq2xs", "qwen4ud35-iq3s", "qwen4ud35-q4kxl"})
        self.assertEqual(runs.SUITE_ROWS["ud35-tb41-pi"], set())


if __name__ == "__main__":
    unittest.main()
