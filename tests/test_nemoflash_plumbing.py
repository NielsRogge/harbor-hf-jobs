"""Mistral 5 Flash Preview (api-nemoflash-preview, CPU API eval, user 2026-12-29 ~18:45): its suites are wired into the boards
and the index. Gated off until the 2026-12-29 21:38 check, which published the row (attempt 1 complete)."""
import unittest


class NemoFlashPlumbingTest(unittest.TestCase):
    def test_tb21_board_lists_row(self):
        from scripts.build_leaderboard import runs
        self.assertIn("nfp-tb21-pi", runs.BOARDS["tb21"]["suites"])
        self.assertEqual(runs.SUITE_ROWS["nfp-tb21-pi"], {"api-nemoflash-preview"})
        self.assertIn("api-nemoflash-preview", [k for k, _, _ in runs.queue_rows(runs.BOARDS["tb21"])])

    def test_ab_board_lists_row(self):
        from scripts import build_ab_json as ab
        self.assertIn("ab-pi-nfp", ab.EXTRA_SUITES)
        self.assertEqual(ab.SUITE_ROWS["ab-pi-nfp"], {"api-nemoflash-preview"})
        self.assertIn("api-nemoflash-preview", [k for k, _, _ in ab.rows_spec()])

    def test_index_reads_ab_attempt1(self):
        from scripts import build_index_json as b
        self.assertIn("ab-pi-nfp", b.AB_ATTEMPT1)
        self.assertLess(b.AB_ATTEMPT1.index("ab-pi-nfp"), b.AB_ATTEMPT1.index("ab-pi-probe"))


if __name__ == "__main__":
    unittest.main()
