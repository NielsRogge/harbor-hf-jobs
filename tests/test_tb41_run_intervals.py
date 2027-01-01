"""TB 4.1 board: run-to-run whiskers as index v0.3's (user 2027-01-01 ~14:45 UTC, "yes, switch to run-to-run intervals
for TB 4.1"), the task-sampling interval kept in tb41_task_ci_*, and the page text patch (scripts/space_tb41_run_ci.py)."""
import json
import math
import statistics
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
import build_tb_json  # noqa: E402

from harbor_hf import benchmark  # noqa: E402
from scripts import build_index_json as bij  # noqa: E402
from scripts import space_methodology_v03, space_tb41_run_ci as page  # noqa: E402

IDS = (build_tb_json.ROOT / "harbor_hf/benchmarks/subsets/terminal-bench-4.1-50.txt").read_text().split()


def entry(*rewards):
    return {"rewards": list(rewards), "errors": []}


def run(passed: int, n: int = 50) -> dict:
    return {t: entry(1.0 if i < passed else 0.0) for i, t in enumerate(IDS[:n])}


class RunToRunTest(unittest.TestCase):
    def build(self, runs: dict, keys: list[str]):
        directory = Path(self.enterContext(tempfile.TemporaryDirectory()))
        for name, tasks in runs.items():
            (directory / f"{name}.json").write_text(json.dumps({"tasks": tasks}))
        model = {"flavor": "h200", "env": {"GGUF_QUANT": "Q8_0"}}
        with patch.object(build_tb_json, "queue_rows", return_value=[(k, f"tb41-pv-{k}", {**model, "key": k}) for k in keys]), \
             patch.object(build_tb_json, "describe", lambda key, e: {"model": key, "deepswe_model": None}), \
             patch.object(benchmark, "load"):
            data, _ = build_tb_json.build("tb41", set(), build_tb_json.Results("test", local=directory))
        return data, {r["model"]: r for r in data["rows"]}

    def test_pooled_sd_and_half_widths_match_the_index(self):
        runs = {"tb41-pv-a": run(10), "tb41-pv2-a": run(14), "rep3-tb41-pi-a": run(12),   # a: 20, 28, 24
                "tb41-pv-b": run(20), "tb41-pv2-b": run(23),                              # b: 40, 46
                "tb41-pv-c": run(5),                                                      # c: 10, one attempt
                "tb41-pv2-c": run(20, n=40)}                                              # short repeat: not counted
        data, _ = self.build(runs, ["a", "b", "c"])
        rows = {r["tb41_attempt_scores"][0]: r for r in data["rows"]}
        a, b, c = rows[20.0], rows[40.0], rows[10.0]
        self.assertEqual((a["tb41_attempt_scores"], b["tb41_attempt_scores"], c["tb41_attempt_scores"]),
                         ([20.0, 28.0, 24.0], [40.0, 46.0], [10.0, None]))
        pooled = next(m["value"] for m in data["meta"] if m["label"] == "run-to-run sd")
        ss = sum((x - statistics.fmean(g)) ** 2 for g in ([20, 28, 24], [40, 46]) for x in g)
        self.assertEqual(pooled, {"sd": round(math.sqrt(ss / 3), 3), "df": 3, "rows": 2})
        self.assertEqual(pooled, bij.pooled_sd([[20.0, 28.0, 24.0], [40.0, 46.0], [10.0]]))
        for r, k in ((a, 3), (b, 2), (c, 1)):
            h = bij.t975(3) * pooled["sd"] / math.sqrt(k)
            self.assertEqual(r["tb41_ci_kind"], "run")
            self.assertEqual((r["tb41_ci_low"], r["tb41_ci_high"]),
                             (round(max(0.0, r["tb41_score"] - h), 1), round(min(100.0, r["tb41_score"] + h), 1)))
            self.assertLess(r["tb41_task_ci_low"], r["tb41_score"])   # the task-sampling interval is kept
        # fewer attempts, wider whiskers
        self.assertGreater(c["tb41_ci_high"] - c["tb41_ci_low"], b["tb41_ci_high"] - b["tb41_ci_low"])
        self.assertIn("run-to-run", next(m["value"] for m in data["meta"] if m["label"] == "build"))
        self.assertEqual(next(m["value"] for m in data["meta"] if m["label"] == "interval method"), "run-to-run")

    def test_task_interval_while_no_row_has_two_attempts(self):
        data, _ = self.build({"tb41-pv-a": run(10), "tb41-pv-b": run(20)}, ["a", "b"])
        for r in data["rows"]:
            self.assertEqual(r["tb41_ci_kind"], "task")
            self.assertEqual((r["tb41_ci_low"], r["tb41_ci_high"]), (r["tb41_task_ci_low"], r["tb41_task_ci_high"]))
        labels = [m["label"] for m in data["meta"]]
        self.assertNotIn("run-to-run sd", labels)
        self.assertIn("task-sampling", next(m["value"] for m in data["meta"] if m["label"] == "interval"))

    def test_unscored_rows_get_no_interval_fields(self):
        data, _ = self.build({"tb41-pv-a": run(10), "tb41-pv2-a": run(12)}, ["a", "q"])
        queued = [r for r in data["rows"] if r["tb41_score"] is None]
        self.assertEqual(len(queued), 1)
        self.assertNotIn("tb41_ci_kind", queued[0])

    def test_tb21_board_is_unchanged(self):
        self.assertIsNone(build_tb_json.run_to_run([], "tb41"))


class PageTextTest(unittest.TestCase):
    INDEX = ("<p class=\"ds-sub\">Share of a subset " + page.SUB_OLD + "</p>\n<li>TB 4.1 leaderboard: x. "
             + page.NOTE_ATTEMPTS[0][0] + " y. " + page.NOTE_OLD + " with terminus-2.</li>\n<script>\n" + page.HOVER_OLD
             + "\n      if (r.tb41_tb) tr.cells[13].title = `x` + (r.tb41_col != null ? " + page.CELL_OLD + " : '');\n</script>")

    def test_index_patch_is_idempotent_and_says_run_to_run(self):
        once = page.patch_index(self.INDEX)
        self.assertNotEqual(once, self.INDEX)
        self.assertEqual(page.patch_index(once), once)
        self.assertIn("Whiskers: 95% run-to-run interval", once)
        self.assertIn("Whiskers are 95% run-to-run intervals on these 50 tasks", once)
        self.assertIn("up to three attempts", once)
        self.assertIn("95% interval, run-to-run (same tasks)", once)
        self.assertIn("95% interval over tasks (task sampling)", once)
        self.assertIn("tb41_ci_kind === 'run' ? 'run-to-run '", once)
        self.assertIn(page.HOVER_OLD, once)   # TB 2.1 keeps its line

    def test_changed_page_shape_fails_loudly(self):
        with self.assertRaises(SystemExit):
            page.patch_index("<html></html>")

    def test_methodology_generator_has_the_tb41_paragraph(self):
        src = Path(space_methodology_v03.__file__).read_text()
        self.assertIn("<b>Terminal-Bench 4.1 board.</b>", src)
        self.assertEqual(page.patch_methodology(src), src)


if __name__ == "__main__":
    unittest.main()
