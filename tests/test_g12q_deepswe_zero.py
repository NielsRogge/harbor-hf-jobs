"""User 2027-01-02 ~10:00: "You can already cancel it's DeepSWE run, set it to 0" (Gemma 4 12B QAT Q4_0, gemma412qat-q40).
Its DeepSWE is 0 over all 113 tasks without a run, g12q-deepswe-pi is never submitted, its TB 2.1 / AutomationBench go on."""
import re
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
import space_ds_zero_note as note  # noqa: E402
from harbor_hf import grading  # noqa: E402
from scripts import build_index_json as bi  # noqa: E402
from scripts import queue_suites as q  # noqa: E402
from scripts.build_leaderboard import runs  # noqa: E402
from scripts.verify import rules  # noqa: E402

ROW = "gemma412qat-q40"


class G12QDeepSweZero(unittest.TestCase):
    def test_zero_table(self):
        self.assertEqual(set(runs.DEEPSWE_ZERO_0102), {ROW})
        self.assertIn("before it ran", runs.DEEPSWE_UNGRADED_AS_FAILED[ROW])
        self.assertNotIn(ROW, runs.DEEPSWE_ZERO_0101)
        self.assertTrue(bi.zero_set({"key": ROW}, "deepswe"))
        self.assertFalse(bi.zero_set({"key": ROW}, "ab"))

    def test_no_run_scores_zero_over_113(self):
        ids = [f"t{i}" for i in range(113)]
        row = grading.ungraded_as_failed(grading.grade_runs([], ids))
        self.assertEqual(len(row.per_task), 113)
        self.assertTrue(all(v == [0.0] for v in row.per_task.values()))
        self.assertEqual(row.counted_failed, 113)

    def test_deepswe_never_submitted(self):
        self.assertNotIn("g12q-deepswe-pi", q.G12Q_SUITES)
        off = set(q.OFF_KEYS)
        for n in (1, 2, 3, 4):
            k = f"g12q-deepswe-pi__{ROW}-{n}"
            self.assertIn(k, off)
            self.assertTrue(any(re.match(r, k) for r in rules.OFF_KEYS_EXTRA))
        for k in (f"g12q-tb21-pi__{ROW}", f"ab-pi-g12q__{ROW}"):
            self.assertNotIn(k, off)
            self.assertFalse(any(re.match(r, k) for r in rules.OFF_KEYS_EXTRA), k)
        self.assertIn(f"g12q-tb41-pi__{ROW}", off)  # still gated on TB 2.1

    def test_board_note(self):
        notes = dict(note.entries())
        self.assertEqual(len(notes), len(runs.DEEPSWE_ZERO_0101) + 1)
        self.assertTrue(any("before it ran" in t for t in notes.values()))


if __name__ == "__main__":
    unittest.main()
