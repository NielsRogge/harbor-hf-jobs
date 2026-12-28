import unittest

from harbor_hf.run_index import RunIndex


class RunIndexTest(unittest.TestCase):
    def test_numeric_keys_can_also_be_parts(self):
        runs = RunIndex({"m", "m-10", "m-2", "m-2-1", "m-2-fix", "m-2-fix-3", "m-2-seg1"})
        self.assertEqual(runs.expand(["{k}[n]"], "m"), ["m", "m-2", "m-10"])
        self.assertEqual(runs.expand(["{k}[n]", "{k}-fix"], "m-2"), ["m-2", "m-2-1", "m-2-fix"])

    def test_snapshots_precede_relaunch(self):
        runs = RunIndex({"r", "r-seg10", "r-seg2", "r-1", "r2-seg1"})
        self.assertEqual(runs.with_segments("r"), ["r-seg2", "r-seg10", "r"])
        self.assertEqual(runs.with_segments("r-1"), ["r-1"])

    def test_automatic_reruns_follow_their_run(self):
        runs = RunIndex({"r-1", "r-1-auto2", "r-1-auto1", "r-1-auto10", "r-2", "r-fix", "r-fix-auto1"})
        self.assertEqual(runs.with_reruns(runs.expand(["{k}[n]", "{k}-fix[n]"], "r")),
                         ["r-1", "r-1-auto1", "r-1-auto2", "r-1-auto10", "r-2", "r-fix", "r-fix-auto1"])
