"""Index v0.3 (DeepSWE + TB 2.1 + AutomationBench, equal thirds) behind build_index_json.py --version v0.3, on synthetic data.

The default build must stay v0.2 byte for byte: tests/fixtures/index_v02_golden.json is the output of the builder as it was
before v0.3 (origin/main 14e96e6) on the synthetic scenario below. Every AutomationBench number here is made up.
"""
import json
import math
import os
import re
import statistics
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from harbor_hf import ties
from scripts import build_ab_json as ab
from scripts import build_index_json as bi
from scripts import space_index_v03 as page
from scripts.build_leaderboard import io

ROOT = Path(__file__).resolve().parent.parent
GOLDEN = ROOT / "tests/fixtures/index_v02_golden.json"
DS = [t for f in ("deep-swe-40.txt", "deep-swe-rest-73.txt") for t in (bi.SUBSETS / f).read_text().split()]
TB = [f"task-{i:02d}" for i in range(88)]
STAMP = {"label": "updated", "value": "2026-12-29 00:00 UTC"}
# key: ([(DeepSWE run, solved, graded)], [(TB 2.1 run, solved, graded)])
ROWS = {
    "qwen4-q8": ([("deepswe40-pi-qwen4-q8", 70, 113), ("rep2-deepswe-pi-qwen4-q8-1", 40, 60), ("rep2-deepswe-pi-qwen4-q8-2", 30, 113)],
                 [("tb21-pilot2-pi-qwen4-q8-0", 60, 88), ("rep2-tb21-pi-qwen4-q8", 55, 88)]),
    "tcap-q8": ([("deepswe40-pi-tcap-q8", 50, 111)], [("tb21-pi-tcap-q8", 40, 88)]),
    "nemo-q8-gt": ([("nemogt-deepswe-pi-nemo-q8-gt-1", 66, 113)], [("nemogt-tb21-pi-nemo-q8-gt", 70, 88)]),
    "nemo-q8-gt-max": ([("effort-nemo-deepswe-pi-nemo-q8-gt-max-1", 77, 112)], [("effort-nemo-tb21-pi-nemo-q8-gt-max", 76, 87)]),
    "nvfp4": ([("deepswe40-pi-nvfp4", 64, 113)], [("tb21-pi-nvfp4", 61, 88)]),
    "q38fn-q4": ([("deepswe40-pi-q38fn-q4", 68, 113)], [("tb21-pi-q38fn-q4", 67, 86)]),
    "api-dsf-max": ([("effort-dsf-deepswe-pi-api-dsf-max-1", 90, 113)], [("effort-dsf-tb21-pi-api-dsf-max", 77, 88)]),
    "flint-q4": ([("deepswe40-pi-flint-q4", 20, 100)], [("tb21-pi-flint-q4", 30, 88)]),
}
KEEP = set(ROWS) | {"api-dsf", "nemo-q8-gt"}


def ab_run(local: Path, run: str, passed: int, done: int = 300, provider: str = "local/llama.cpp") -> None:
    """A synthetic AutomationBench run folder: the first `passed` of its `done` tasks pass (50 per domain, in order)."""
    d = local / run / "attempt-1"
    d.mkdir(parents=True)
    k = 0
    for dom in ab.DOMAINS:
        tasks = []
        for i in range(ab.PER_DOMAIN):
            if k < done:
                tasks.append({"name": f"{dom}.task_{i:02d}", "score": 1.0, "passed": k < passed, "steps": 10})
            k += 1
        if tasks:
            (d / f"{dom}.json").write_text(json.dumps(tasks))
    (d / "summary.json").write_text(json.dumps({"harness": "pi", "subset": ab.SUBSET, "revision": ab.REVISION, "provider": provider,
                                                "tasks": done, "tasks_expected": 300, "pass_rate": round(100 * passed / 300, 1)}))


class V03Test(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.tmp = Path(tmp.name)
        self.dirs = {"ds": self.tmp / "ds", "tb": self.tmp / "tb"}
        for d in self.dirs.values():
            d.mkdir()
        for key, (ds, tb) in ROWS.items():
            for bench, ids, runs in (("ds", DS, ds), ("tb", TB, tb)):
                for name, solved, graded in runs:
                    (self.dirs[bench] / f"{name}.json").write_text(json.dumps(
                        {"tasks": {t: {"rewards": [1.0 if i < solved else 0.0]} for i, t in enumerate(ids[:graded])}}))
        self.ab = self.tmp / "ab"
        self.ab.mkdir()
        rows = [x for x in bi.queue_rows(bi.BOARDS["tb21"]) if x[0] in KEEP]
        for p in (mock.patch.object(bi, "queue_rows", lambda board: rows), mock.patch.object(bi, "updated", lambda: STAMP),
                  mock.patch.dict(os.environ, {"EFFORT_LABELS": "1"})):
            p.start()
            self.addCleanup(p.stop)

    def build(self):
        return bi.build(bi.Results("ds", local=self.dirs["ds"]), bi.Results("tb", local=self.dirs["tb"]), TB)

    def test_default_is_v02_byte_for_byte(self):
        data, _ = self.build()
        out = self.tmp / "index.json"
        io.write_json(out, data)
        self.assertEqual(out.read_bytes(), GOLDEN.read_bytes())

    def test_v03_rows_index_and_interval(self):
        ab_run(self.ab, "ab-pi-api-api-dsf-max", 180, provider="primeintellect")
        ab_run(self.ab, "ab-pi-rep2-api-dsf-max", 190, provider="primeintellect")
        ab_run(self.ab, "ab-pi-rep3-api-dsf-max", 100, done=150, provider="primeintellect")   # unfinished: not counted
        ab_run(self.ab, "ab-pi-eff-nemo-q8-gt-max", 150)
        ab_run(self.ab, "ab-pi-rest-q38fn-q4", 120)
        ab_run(self.ab, "ab-pi-rest-nvfp4", 90)            # its own (high) run
        ab_run(self.ab, "ab-pi-rest-nvfp4-xhigh", 99)      # its top-effort twin's: used
        ab_run(self.ab, "ab-pi-top30-tcap-q8", 30)         # pruned row: left out anyway
        data, outcomes = self.build()
        v3 = bi.v03(data, self.ab, outcomes, "abc")
        rows = {r["key"]: r for r in v3["rows"]}
        un = {r["key"]: r for r in v3["unranked"]}
        self.assertEqual(list(rows), ["api-dsf-max", "q38fn-q4", "nvfp4"])   # nemo-q8-gt-max left out (user 2026-12-29 ~19:45)
        d = rows["api-dsf-max"]
        self.assertEqual((d["ab"], d["ab_passed"], d["ab_attempts"], d["ab_attempt_scores"], d["ab_attempt_scored"]),
                         (61.7, 185, 2, [60.0, 63.3, None], [300, 300, 150]))
        self.assertEqual(d["ab_provider"], "primeintellect")
        # task sampling (kept as *_task_ci_*): AutomationBench as DeepSWE, a t-interval of the per-task means with 2 attempts
        xs = [1.0] * 180 + [0.5] * 10 + [0.0] * 110
        _, tlo, thi = bi.interval(xs, True, True)
        self.assertEqual([d["ab_task_ci_low"], d["ab_task_ci_high"]], [round(100 * tlo, 1), round(100 * thi, 1)])
        self.assertEqual(d["index"], round((d["deepswe"] + d["tb21"] + 61.7) / 3, 2))
        lo = math.sqrt((d["deepswe"] - d["deepswe_task_ci_low"]) ** 2 + (d["tb21"] - d["tb21_task_ci_low"]) ** 2
                       + (61.7 - d["ab_task_ci_low"]) ** 2) / 3
        self.assertEqual(d["index_task_ci_low"], round(d["index"] - lo, 1))
        v02 = next(r for r in data["rows"] if r["key"] == "api-dsf-max")
        self.assertEqual([d["deepswe_task_ci_low"], d["tb21_task_ci_high"]], [v02["deepswe_ci_low"], v02["tb21_ci_high"]])
        # run-to-run (the bars): pooled sd per benchmark / sqrt(k), combined as sqrt(a^2 + b^2 + c^2) / 3
        sd = {p: v for p, v in next(m["value"] for m in v3["meta"] if m["label"] == "run-to-run sd").items()}
        self.assertEqual(sd["ab"], {"sd": round(statistics.stdev([60.0, 63.3]), 3), "df": 1, "rows": 1})
        self.assertEqual(sd["deepswe"]["rows"], 1)   # only qwen4-q8 has two complete DeepSWE attempts (left out: still pooled)
        h_ab = bi.t975(1) * sd["ab"]["sd"] / math.sqrt(2)
        self.assertEqual([d["ab_ci_low"], d["ab_ci_high"]], [round(61.7 - h_ab, 1), round(61.7 + h_ab, 1)])
        hs = [bi.t975(sd[p]["df"]) * sd[p]["sd"] / math.sqrt(k) for p, k in (("deepswe", 1), ("tb21", 1), ("ab", 2))]
        h = math.sqrt(sum(x * x for x in hs)) / 3
        self.assertEqual([d["index_ci_low"], d["index_ci_high"]], [round(d["index"] - h, 1), round(d["index"] + h, 1)])
        self.assertEqual([d["deepswe_ci_low"], d["deepswe_ci_high"]],   # clipped to 0-100 (the synthetic sd is huge)
                         [round(max(0.0, d["deepswe"] - hs[0]), 1), round(min(100.0, d["deepswe"] + hs[0]), 1)])
        self.assertEqual(d["index_v02"], data["rows"][0]["index"])
        self.assertNotIn("ab_provider", rows["q38fn-q4"])   # local rows have no provider
        n = rows["nvfp4"]
        self.assertEqual((n["ab"], n["ab_key"], n["ab_effort"], n["provisional"]), (33.0, "nvfp4-xhigh", "xhigh", True))
        self.assertNotIn("ab_effort", rows["q38fn-q4"])
        self.assertEqual([r["rank"] for r in v3["rows"]], [1, 2, 3])
        self.assertEqual((un["nemo-q8-gt-max"]["status"], un["nemo-q8-gt-max"]["unranked_reason"]),
                         ("left out", "user 2026-12-29 ~19:45: dropped from v0.3, tied with nemo-mxfp4-max"))
        self.assertEqual((un["tcap-q8"]["status"], un["qwen4-q8"]["status"]), ("left out", "left out"))
        self.assertIn("pruned", un["tcap-q8"]["unranked_reason"])
        tq = un["tcap-q8"]   # left out, all three complete: an index for the "Show hidden quants" toggle, no rank
        self.assertEqual(tq["index"], round((tq["deepswe"] + tq["tb21"] + tq["ab"]) / 3, 2))
        self.assertNotIn("rank", tq)
        self.assertEqual(un["tcap-q8"]["index_v02"], next(r["index"] for r in data["rows"] if r["key"] == "tcap-q8"))
        meta = {m["label"]: m["value"] for m in v3["meta"]}
        self.assertEqual(meta["version"], "v0.3")
        self.assertIn("sqrt(a^2 + b^2 + c^2) / 3", meta["interval"])
        self.assertEqual(meta["interval method"], "run-to-run")
        self.assertTrue(meta["interval"].startswith("Run-to-run, fixed tasks"))
        # unranked rows: DeepSWE / TB 2.1 intervals switched too; an index interval with an index only
        self.assertEqual(un["tcap-q8"]["deepswe_task_ci_low"], next(r for r in data["rows"] if r["key"] == "tcap-q8")["deepswe_ci_low"])
        self.assertIsNotNone(un["tcap-q8"]["index_ci_low"])
        self.assertIsNone(un["qwen4-q8"]["index_ci_low"])
        self.assertTrue(meta["source"].endswith("OpenEvals/automationbench-local-results@abc"))
        self.assertIn("AutomationBench-300", meta["build"])
        ab_out = outcomes[d["model"]]["automationbench"]
        self.assertEqual((len(ab_out), ab_out["finance/finance.task_00"], ab_out["support/support.task_49"]), (300, [1.0, 1.0], [0.0, 0.0]))
        # the paired bootstrap weighs all three benchmarks and reproduces every row's index
        t = ties.build(ties.load(v3, outcomes), draws=200)
        self.assertEqual(set(t["meta"]["weights"]), {"deep-swe", "terminal-bench-2-1", "automationbench"})
        self.assertFalse([r for r in t["rows"] if r["vs_next"] and r["vs_next"]["verdict"] == "unknown"])

    def test_row_without_a_complete_attempt_is_unranked(self):
        ab_run(self.ab, "ab-pi-api-api-dsf-max", 180, done=299, provider="primeintellect")
        data, _ = self.build()
        un = {r["key"]: r for r in bi.v03(data, self.ab)["unranked"]}
        self.assertEqual((un["api-dsf-max"]["status"], un["api-dsf-max"]["ab_attempt_scored"]), ("incomplete", [299]))
        self.assertIn("AutomationBench", un["api-dsf-max"]["unranked_reason"])

    def test_left_out_rows_with_three_scores_get_an_index_but_no_rank(self):
        """The page's "Show hidden quants" toggle draws them (reported 2026-12-31 for NemoChonk-Nano GSQ-RCO IQ2_S)."""
        for run, n in (("ab-pi-api-api-dsf-max", 180), ("ab-pi-rep2-api-dsf-max", 190), ("ab-pi-rest-nvfp4-xhigh", 99)):
            ab_run(self.ab, run, n)
        data, _ = self.build()
        before = bi.v03(data, self.ab)
        ab_run(self.ab, "ab-pi-eff-nemo-q8-gt-max", 150)     # left out: tied
        ab_run(self.ab, "ab-pi-rep2-nemo-q8-gt-max", 90)
        ab_run(self.ab, "ab-pi-rest-nemo-q8-gt", 120)        # superseded by its max twin
        after = bi.v03(data, self.ab)
        self.assertEqual(after["rows"], before["rows"])      # scores, intervals and ranks of the ranked rows don't move
        un = {r["key"]: r for r in after["unranked"]}
        for key, status, score in (("nemo-q8-gt-max", "left out", 40.0), ("nemo-q8-gt", "extra", 40.0)):
            r = un[key]
            self.assertEqual((r["status"], r["ab"]), (status, score))
            self.assertEqual(r["index"], round((r["deepswe"] + r["tb21"] + r["ab"]) / 3, 2))
            self.assertLess(r["index_ci_low"], r["index"])
            self.assertNotIn("rank", r)
        self.assertIsNone(un["tcap-q8"]["index"])            # no AutomationBench score
        self.assertIsNone(un["flint-q4"]["index"])           # DeepSWE incomplete

    def test_ties_keeps_two_benchmarks_without_automationbench(self):
        data, outcomes = self.build()
        self.assertEqual(set(ties.load(data, outcomes)["weights"]), {"deep-swe", "terminal-bench-2-1"})

    def test_cli_default_and_flags(self):
        with self.assertRaises(SystemExit):
            bi.main(["out.json", "--base", "x.json"])   # --base is v0.3 only
        with self.assertRaises(SystemExit):
            bi.main(["out.json", "--version", "v0.3", "--base", "x.json", "--outcomes", "o.json"])

    def test_base_mode_matches_traces_mode(self):
        ab_run(self.ab, "ab-pi-eff-nemo-q8-gt-max", 150)
        data, _ = self.build()
        base = self.tmp / "v02.json"
        io.write_json(base, data)
        out = self.tmp / "v03.json"
        self.assertEqual(bi.main([str(out), "--version", "v0.3", "--base", str(base), "--ab-local", str(self.ab)]), 0)
        self.assertEqual(json.loads(out.read_text())["rows"], bi.v03(data, self.ab)["rows"])
        with self.assertRaises(SystemExit):   # a v0.3 file is not a base
            bi.main([str(self.tmp / "x.json"), "--version", "v0.3", "--base", str(out), "--ab-local", str(self.ab)])


class RunToRunTest(unittest.TestCase):
    """The pooled run-to-run sd and the half-width's scaling with the number of attempts."""
    def test_pooled_sd(self):
        self.assertIsNone(bi.pooled_sd([[50.0], []]))
        g = [[70.4, 71.8, 71.3], [60.0, 62.0]]
        ss = sum(sum((x - statistics.fmean(a)) ** 2 for x in a) for a in g)
        self.assertEqual(bi.pooled_sd(g + [[1.0]]), {"sd": round(math.sqrt(ss / 3), 3), "df": 3, "rows": 2})
        self.assertAlmostEqual(bi.pooled_sd([[1.0, 3.0]] * 4)["sd"], math.sqrt(2), places=3)

    def test_chi2(self):
        for df, q in ((1, 3.841), (2, 5.991), (3, 7.815), (4, 9.488), (10, 18.307)):
            self.assertAlmostEqual(bi.chi2_95(df), q, places=2)
        self.assertAlmostEqual(bi.t975(2), 4.303)
        self.assertEqual(bi.t975(40), bi.grading.t975(40))

    def test_k_scaling_and_own_sd(self):
        pooled = {"sd": 2.0, "df": 60, "rows": 30}
        h1, own1 = bi.run_half_width([70.0], 1, pooled)
        h3, own3 = bi.run_half_width([70.0, 72.0, 71.0], 3, pooled)
        self.assertAlmostEqual(h1, bi.grading.t975(60) * 2.0)
        self.assertAlmostEqual(h1 / h3, math.sqrt(3))
        self.assertFalse(own1 or own3)
        self.assertAlmostEqual(bi.run_half_width([70.0, 72.0], 2, pooled)[0], h1 / math.sqrt(2))   # 2 attempts: always pooled
        # a row whose spread is significantly larger than the pooled one shows its own sd
        noisy = [75.0, 80.5, 83.9]
        h, own = bi.run_half_width(noisy, 3, pooled)
        self.assertTrue(own)
        self.assertAlmostEqual(h, bi.grading.t975(60) * statistics.stdev(noisy) / math.sqrt(3))
        # at the bound: variance just below sd^2 * chi2_95(2) / 2 stays pooled
        s = 2.0 * math.sqrt(bi.chi2_95(2) / 2) * 0.99
        self.assertFalse(bi.run_half_width([70.0 - s, 70.0, 70.0 + s], 3, pooled)[1])

    def test_v02_build_has_no_run_to_run_fields(self):
        golden = json.loads(GOLDEN.read_text())
        text = GOLDEN.read_text()
        self.assertNotIn("_task_ci_", text)
        self.assertNotIn("run-to-run", text)
        self.assertTrue(all("index_ci_low" in r for r in golden["rows"]))


class PagePatchTest(unittest.TestCase):
    """The page switch: every edit's anchor once, applied once; the v0.2 strings stay behind the version check."""
    def test_edits(self):
        html = "".join(old + "\n" for old, _ in page.INDEX_EDITS)
        out = page.apply(html, page.INDEX_EDITS, "index.html")
        self.assertIn(page.MARK, out)
        self.assertIn("window.dsV03 = () => window.dsIndexVersion === 'v0.3'", out)
        for old, new in page.INDEX_EDITS:
            if "v0.2" in old and "dsV03()" in new:
                for text in re.findall(r"[^'`]*v0\.2[^'`]*", old):
                    self.assertIn(text, new)   # the v0.2 text is kept for v0.2
        with self.assertRaises(SystemExit):
            page.apply(out, page.INDEX_EDITS, "index.html")   # already patched
        self.assertNotIn("v0.2", page.V03_NOTE + page.V03_INDEX_TH + page.V03_WHISKERS)

    def test_repeated_index_parts_anchor(self):
        """The live page (2026-12-31) sets index_parts for shown and hidden rows: both copies get AutomationBench."""
        html = "".join(old + "\n" for old, _ in page.INDEX_EDITS) + page.INDEX_PARTS + "\n"
        out = page.apply(html, page.INDEX_EDITS, "index.html")
        self.assertEqual(out.count("ab: x.ab, ab_attempts: x.ab_attempts}"), 2)
        self.assertNotIn(page.INDEX_PARTS + "\n", out)
        twice = "".join(old + "\n" for old, _ in page.INDEX_EDITS[:1]) * 2
        with self.assertRaises(SystemExit):   # other anchors still have to be unique
            page.apply(twice, page.INDEX_EDITS[:1], "index.html")

    def test_speed_chart_caption_swapped(self):
        self.assertIn(".replace(/(an|its) index v0\\.2 score/g, '$1 index v0.3 score')", page.V03_SCRIPT)

    def test_run_to_run_text(self):
        """The index chart's whiskers are labelled run-to-run; the hover card gives both intervals (v0.3 only)."""
        html = "".join(old + "\n" for old, _ in page.INDEX_EDITS)
        out = page.apply(html, page.INDEX_EDITS, "index.html")
        self.assertIn("95% interval, run-to-run (same tasks)", page.V03_WHISKERS)
        self.assertIn("cap.innerHTML = " + json.dumps(page.V03_WHISKERS, ensure_ascii=False), out)
        self.assertNotIn("__WHISKERS__", out)
        tip = next(new for old, new in page.INDEX_EDITS if "Intelligence index v0.2 ${f1(d.index)}" in old)
        self.assertIn("if (dsV03()) {", tip)
        self.assertIn("95% interval, run-to-run (same tasks): ${f1(d.index_ci_low)}", tip)
        self.assertIn("d.index_task_ci_low", tip)
        self.assertIn("} else line(\n          `Intelligence index v0.2 ${f1(d.index)}, 95% interval ${f0(d.index_ci_low)}–${f0(d.index_ci_high)} (preview)`);", tip)
        self.assertIn("run-to-run", page.V03_NOTE)
        m = page.methodology.CALCULATION   # methodology.html: scripts/space_methodology_v03.py
        self.assertIn("Task sampling", m)
        self.assertIn("only more tasks would narrow it", m)
        self.assertNotIn("300 × n task results", m)   # no more pooled Wilson as AutomationBench's precision


if __name__ == "__main__":
    unittest.main()


class V03HiddenTest(V03Test):
    """The v0.3 build applies hidden.apply("index"), as v0.2 does (user 2026-12-31 ~08:15: "hide Gemma IQ3_XXS"; ~08:20:
    "Hide the old Ora row and drop NemoChonk Q4")."""

    def test_v03_cli_hides_rows_like_v02(self):
        from scripts.build_leaderboard import hidden
        ab_run(self.ab, "ab-pi-api-api-dsf-max", 180, provider="primeintellect")
        ab_run(self.ab, "ab-pi-rest-q38fn-q4", 120)
        ab_run(self.ab, "ab-pi-rest-nvfp4-xhigh", 99)
        data, _ = self.build()
        base = self.tmp / "v02.json"
        io.write_json(base, data)
        out = self.tmp / "v03.json"
        why = "Lower-scoring smaller quant with signs of quantization damage (test)"
        with mock.patch.dict(hidden.BOARD[hidden.ALL], {"q38fn-q4": why}), \
                mock.patch.dict(hidden.REASON_LABELS, {why: "far below (test)"}):
            self.assertEqual(bi.main([str(out), "--version", "v0.3", "--base", str(base), "--ab-local", str(self.ab)]), 0)
        v3 = json.loads(out.read_text())
        self.assertEqual([(r["key"], r["rank"]) for r in v3["rows"]], [("api-dsf-max", 1), ("nvfp4", 2)])   # renumbered
        hid = {r["key"]: r for r in v3["hidden_rows"]}
        q = hid["q38fn-q4"]
        self.assertEqual((q["hidden_from"], q["hidden_level"], q["hidden_label"]), ("rows", "filter", "far below (test)"))
        self.assertIsNotNone(q["index"])   # scores kept
        # rows v0.3 leaves out move from unranked to hidden_rows, with their reason
        self.assertEqual(hid["nemo-q8-gt-max"]["hidden_from"], "unranked")
        self.assertIn("hidden_reason", hid["tcap-q8"])
        self.assertNotIn("nemo-q8-gt-max", {r["key"] for r in v3["unranked"]})
        meta = {m["label"]: m["value"] for m in v3["meta"]}
        self.assertEqual(meta["version"], "v0.3")
        self.assertIn("hidden_rows", meta["hidden"])
        # hidden_rows round-trips: unhide() restores what v03() wrote
        self.assertEqual(sorted(r["key"] for r in hidden.unhide(json.loads(out.read_text()))["rows"]),
                         ["api-dsf-max", "nvfp4", "q38fn-q4"])

    def test_launch_decisions_1231(self):
        from scripts import queue_suites as q
        from scripts.build_leaderboard import hidden
        off = bi.v03_off_rows()
        for k in ("muse15ora-2p5", "nemo-q4-gt-max"):
            self.assertIn(k, q.TIED_1228_ROWS)
            self.assertTrue(off[k].startswith("user 2026-12-31 ~08:20: dropped from v0.3"))
            self.assertEqual(hidden.level(k, "index"), hidden.FILTER)
        self.assertNotIn("muse15ora-2p5v2", off)
        self.assertNotIn("nemogsq-iq2xxs-max", off)
        r = hidden.reasons("index")
        self.assertIn("gemma4-iq3xxs", r)
        self.assertEqual(hidden.label(r["gemma4-iq3xxs"]), "far below the Q4_K_XL")
        self.assertEqual(hidden.level("gemma4-iq3xxs", "index"), hidden.FILTER)
        for b in hidden.BOARDS:   # every board hides both drops
            self.assertLessEqual({"muse15ora-2p5", "nemo-q4-gt-max"}, set(hidden.reasons(b)))
        ora = r["muse15ora-2p5"]
        self.assertEqual(hidden.label(ora), "replaced by a newer file")
        self.assertTrue(hidden.public(ora).startswith("Not better than "))   # hidden_vs evidence sentence first
        self.assertEqual(hidden.evidence()["muse15ora-2p5"]["key"], "muse15ora-2p5v2")
        self.assertEqual(hidden.evidence()["nemo-q4-gt-max"]["key"], "nemogsq-iq2xxs-max")
        self.assertEqual(hidden.label(r["nemo-q4-gt-max"]), "tied with a smaller quant")
