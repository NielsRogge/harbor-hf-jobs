"""Standing policy (user 2026-12-30 ~13:45): new rows go on the individual charts once their evals are in, and on the index once
every benchmark it needs is in. The page's bar charts show every shown row with a score (scripts/space_all_rows_default.py),
the AutomationBench board reads every attempt-1 suite (build_ab_json.attempt1_suites), and so does the index's v0.3 reader."""
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from scripts import build_ab_json as ab
from scripts import build_index_json as bi
from scripts import queue_suites as q
from scripts import space_all_rows_default as page
from tests.test_build_ab_json import write_run


def stand_in() -> str:
    return "<!doctype html>\n" + "".join(old + "\n" for old, _new in page.EDITS)


class PageDefaultSetTest(unittest.TestCase):
    def test_patch_drops_the_cutoff(self):
        out = page.patch(stand_in())
        self.assertNotIn("TOP_N", out)
        self.assertNotIn("slice(0,", out)
        self.assertIn("return new Set(all.filter((r) => r[f] == null).map((r) => r.model));", out)   # only rows with no score off
        self.assertIn("'Reset to default'", out)
        self.assertIn(page.MARK, out)
        self.assertEqual(page.patch(out), out)   # applied twice: unchanged

    def test_gemma_index_note(self):
        li = "<li>Gemma ... so it has no DeepSWE score. Not in the index: no AutomationBench run yet.</li>\n"
        out = page.patch(stand_in() + li)
        self.assertIn("Not in the index, which needs a DeepSWE score.</li>", out)
        self.assertNotIn("no AutomationBench run yet", out)
        done = page.patch(page.patch(stand_in()) + li)   # a page that already has the default-set patch
        self.assertIn("which needs a DeepSWE score", done)

    def test_missing_anchor_refuses(self):
        with self.assertRaises(SystemExit):
            page.patch(stand_in().replace("slice(0, TOP_N)", "slice(0, 40)"))

    def test_leftover_top_n_refuses(self):
        with self.assertRaises(SystemExit):
            page.patch(stand_in() + "  bReset.title = `top ${TOP_N}`;\n")


class AbSuitesTest(unittest.TestCase):
    def test_attempt1_suites(self):
        s = ab.attempt1_suites()
        self.assertEqual(s[:len(ab.NAMED_EXTRA_SUITES)], ab.NAMED_EXTRA_SUITES)
        for name in ("ab-pi-ud35", "ab-pi-new1229", "ab-pi-api"):
            self.assertIn(name, s)
        for name in ("ab-pi-top30", "ab-pi-probe", "ab-pi-top30-r2", "ab-pi-rep2", "ab-pi-rep3", "ab-pi-rep2nfp",
                     "ab-pi-rep3nfp", "ab-pi-rep2-split", "ab-pi-rest-fix", "ab-pi-top30-fix"):
            self.assertNotIn(name, s)
        self.assertEqual(s, ab.EXTRA_SUITES)

    def test_a_later_suite_is_read_without_a_code_change(self):
        with mock.patch.dict(q.SUITES, {"ab-pi-later": dict(q.SUITES["ab-pi-rest"], rows=q.SUITES["ab-pi-rest"]["rows"][:1]),
                                        "ab-pi-later-fix": dict(q.SUITES["ab-pi-rest"], fix=True)}):
            self.assertIn("ab-pi-later", ab.attempt1_suites())
            self.assertNotIn("ab-pi-later-fix", ab.attempt1_suites())
            self.assertIn("ab-pi-later", bi.ab_attempt1_suites())

    def test_new1229_rows_are_expected(self):
        runs = {k: r for k, _, r in ab.rows_spec()}
        self.assertEqual(runs["gemma4-q4kxl"], ["ab-pi-new1229-gemma4-q4kxl"])
        self.assertEqual(runs["gemma4-iq3xxs"], ["ab-pi-new1229-gemma4-iq3xxs"])
        self.assertEqual(runs["qwen4ud35-q4kxl"], ["ab-pi-ud35-qwen4ud35-q4kxl"])
        self.assertEqual(runs["api-dsf-max"], ["ab-pi-api-api-dsf-max"])

    def test_index_reads_the_same_suites_before_the_probe(self):
        s = bi.ab_attempt1_suites()
        self.assertEqual(s[-1], "ab-pi-probe")
        self.assertEqual(s[:len(bi.AB_ATTEMPT1) - 1], bi.AB_ATTEMPT1[:-1])
        self.assertIn("ab-pi-new1229", s)


class AbBoardJoinTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.base = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def test_done_row_joins_partial_row_waits(self):
        write_run(self.base, "ab-pi-new1229-gemma4-q4kxl", ab.DOMAINS, passed_per_domain=9)
        write_run(self.base, "ab-pi-new1229-gemma4-iq3xxs", ab.DOMAINS[:3])   # 150 of 300: not on the board yet
        spec = [x for x in ab.rows_spec() if x[0] in ("gemma4-q4kxl", "gemma4-iq3xxs")]
        self.assertEqual(len(spec), 2)
        with mock.patch.object(ab, "rows_spec", return_value=spec):
            rows = ab.build(self.base, None)["rows"]
        (r,) = rows
        self.assertEqual((r["ab_status"], r["ab_scored"], r["ab_score"]), ("done", 300, 18.0))
        self.assertEqual(r["ab_runs"], ["ab-pi-new1229-gemma4-q4kxl"])

    def test_index_reads_a_new1229_attempt(self):
        write_run(self.base, "ab-pi-new1229-gemma4-q4kxl", ab.DOMAINS, passed_per_domain=9)
        (a,) = bi.ab_attempts(self.base, "gemma4-q4kxl")
        self.assertEqual(a["runs"], ["ab-pi-new1229-gemma4-q4kxl"])
        self.assertEqual(sum(a["tasks"].values()), 54)


if __name__ == "__main__":
    unittest.main()
