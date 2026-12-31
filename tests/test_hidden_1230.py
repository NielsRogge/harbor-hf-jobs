"""One rule hides overlapping quants on every board (user 2026-12-30 ~08:35 / ~08:45; scripts/build_leaderboard/hidden.py)."""
import copy
import unittest

from scripts.build_index_json import v03_off_rows
from scripts.build_leaderboard import hidden

# ranked in the index v0.3 preview of 2026-12-30 06:38: never hidden on any board
V03_RANKED = ("api-dsf-max", "dsf-q2kxl-max", "api-nemoflash-preview", "dsf-iq1s", "nemo-mxfp4-max", "nemo-q4-gt-max",
              "muse15-q5km", "hy41f-int4", "muse15gsq-iq3s", "muse15meta-nvfp4", "dsfgsq-iq1m-max", "muse15ora-2p5",
              "nemogsq-iq2xxs", "api-glm54", "muse15gsq-iq2xs", "hy41acu-adq5q4", "q38fn-q4", "swift-fp8-xhigh",
              "api-qwen4-xhigh2", "nvfp4", "qwen4ud35-q4kxl", "tcap-nvfp4-xhigh", "qwen4ud35-iq3s", "muse15ac-iq2xxsrm",
              "qwen4ud35-iq2xs", "qwen4-piad-q8", "muse15ac-gsqiq2xxss", "api-inkling-xhigh", "nanb43-bf16v", "inkling-q4",
              "flint-q4", "puli15", "lfm3-qadq40")
# the keep rule's first batch (2026-12-30 ~13:55 / ~14:52) left V03_RANKED: hidden at the filter level, with their lower-effort twins
KEEP_1230 = ("nemo-mxfp4-max", "muse15-q5km", "muse15gsq-iq2xs", "qwen4-piad-q8", "muse15ac-iq2xxsrm", "swift-fp8-xhigh", "tcap-nvfp4-xhigh")
# user 2026-12-31 ~08:20 ("Hide the old Ora row and drop NemoChonk Q4"): queue_suites.DROP_1231_ROWS, hidden with nemo-q4-gt
DROP_1231 = ("muse15ora-2p5", "nemo-q4-gt-max")
V03_RANKED = tuple(k for k in V03_RANKED if k not in KEEP_1230 + DROP_1231 and k != "dsf-iq1s") + ("dsf-iq1s-max",)
# the lower-effort rows of quants ranked at their top effort follow the index: shown
EXTRAS = ("dsf-q2kxl", "dsfgsq-iq1m")


class HiddenTest(unittest.TestCase):
    def test_index_decision_on_every_board(self):
        off = set(v03_off_rows())
        for board in hidden.BOARDS:
            why = hidden.reasons(board)
            self.assertLessEqual(off, set(why), board)
            for k in ("nemo-q8-gt-max", "muse15-q5kxl", "muse15-nvfp4", "tcap-fp8-xhigh", "lfm3-q80", "tcap-fp8", *DROP_1231,
                      "nemo-q4-gt"):
                self.assertIn(k, why, (board, k))
            self.assertFalse(set(V03_RANKED + EXTRAS) & set(why), board)

    def test_twins_and_board_tests(self):
        self.assertIn("qwen4ora-2p6-xhigh", hidden.reasons("tb41"))   # its base qwen4ora-2p6 is pruned
        self.assertIn("nemo-mxfp4-max", hidden.reasons("tb41"))       # keep rule 2026-12-30: TWIN_KEEP emptied
        for k in ("swift-fp8", "tcap-nvfp4"):                          # lower-effort twins of dropped rows
            self.assertTrue(hidden.reasons("tb21")[k].startswith("effort twin of"), k)
        self.assertIn("nemo-q8-max", hidden.reasons("tb41"))
        self.assertNotIn("nemo-q8-max", hidden.reasons("tb21"))       # the TB 4.1 test only
        self.assertNotIn("nemo-q4-max", hidden.reasons("tb41"))

    def test_apply_moves_rows_keeps_data_and_renumbers(self):
        data = {"rows": [{"model": "a", "key": "dsf-iq1s", "rank": 1, "index": 70.0},
                         {"model": "b", "key": "dsf-iq2xxs", "rank": 2, "index": 69.0},
                         {"model": "c", "key": "nemogsq-iq2xxs", "rank": 3, "index": 60.0}],
                "unranked": [{"model": "d", "key": "muse15-nvfp4", "rank": None}, {"model": "e", "key": None}],
                "meta": [{"label": "build", "value": "x"}]}
        orig = copy.deepcopy(data)
        hidden.apply("index", data, lambda r: r["key"], lists=("rows", "unranked"))
        self.assertEqual([(r["model"], r["rank"]) for r in data["rows"]], [("a", 1), ("c", 2)])
        self.assertEqual([r["model"] for r in data["unranked"]], ["e"])
        self.assertEqual({r["model"]: r["hidden_from"] for r in data["hidden_rows"]}, {"b": "rows", "d": "unranked"})
        self.assertTrue(all(r["hidden_reason"] for r in data["hidden_rows"]))
        self.assertEqual(data["hidden_rows"][0]["index"], 69.0)   # scores untouched
        self.assertEqual([m["label"] for m in data["meta"]], ["build", "hidden"])
        again = copy.deepcopy(data)
        hidden.apply("index", again, lambda r: r["key"], lists=("rows", "unranked"))
        self.assertEqual(again, data)   # idempotent
        hidden.unhide(data)
        self.assertEqual(sorted(r["model"] for r in data["rows"] + data["unranked"]),
                         sorted(r["model"] for r in orig["rows"] + orig["unranked"]))
        self.assertNotIn("hidden_rows", data)
        self.assertEqual([m["label"] for m in data["meta"]], ["build"])

    def test_rows_outside_the_queue_stay(self):
        data = {"rows": [{"model": "terminus row", "harness": "terminus-2"}], "meta": []}
        hidden.apply("deepswe", data, lambda r: None)
        self.assertEqual(len(data["rows"]), 1)
        self.assertEqual(data["hidden_rows"], [])

    def test_unknown_board(self):
        with self.assertRaises(ValueError):
            hidden.reasons("ple")


if __name__ == "__main__":
    unittest.main()
