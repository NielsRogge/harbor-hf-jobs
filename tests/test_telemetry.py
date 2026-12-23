"""Telemetry metrics over a synthetic job dir: deterministic values, no network."""
import json
import tempfile
import unittest
from pathlib import Path

from harbor_hf.telemetry import _table, telemetry


def _iso(minute: int) -> str:
    return f"2026-12-21T10:{minute:02d}:00+00:00"


def _write_trial(root: Path, task: str, minute: int, *, finished: bool = True,
                 output_tokens: int | None = 1000, steps: list | None = None) -> Path:
    d = root / f"{task}__attempt-{minute}" / "agent"
    d.mkdir(parents=True)
    res = {"started_at": _iso(0), "finished_at": _iso(minute) if finished else None,
           "agent_context": {"n_output_tokens": output_tokens}}
    (root / f"{task}__attempt-{minute}" / "result.json").write_text(json.dumps(res))
    (d / "trajectory.json").write_text(json.dumps({
        "steps": steps if steps is not None else [
            {"source": "agent", "message": "a" * 300, "reasoning_content": "r" * 100},
            {"source": "user", "message": "q"},
            {"source": "agent", "message": "b" * 100, "reasoning_content": "s" * 100},
        ],
        "final_metrics": {"total_completion_tokens": 12345}}))
    return root / f"{task}__attempt-{minute}"


class Telemetry(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        self.job = self.root / "jobs" / "job-a"
        self.job.mkdir(parents=True)

    def tearDown(self):
        self._tmp.cleanup()

    def test_means_are_deterministic_across_tasks(self):
        _write_trial(self.job, "t-one", 2)                      # 2 min, 1000 tok, 200/600
        _write_trial(self.job, "t-one", 4)                      # 4 min, 1000 tok, 200/600
        _write_trial(self.job, "t-two", 6, output_tokens=3000)  # 6 min, 3000 tok
        doc = telemetry(self.job)
        self.assertEqual(doc["n_finished"], 3)
        one, two = doc["tasks"]["t-one"], doc["tasks"]["t-two"]
        self.assertEqual(one["trials"], 2)
        self.assertEqual(one["agent_minutes"], 3.0)             # mean(2, 4)
        self.assertEqual(one["output_tokens_per_task"], 1000.0)
        self.assertAlmostEqual(one["reasoning_share"], round(200 / 600, 6))
        self.assertEqual(two["agent_minutes"], 6.0)
        self.assertEqual(two["output_tokens_per_task"], 3000.0)

    def test_unfinished_trials_are_excluded(self):
        _write_trial(self.job, "t-one", 2)
        _write_trial(self.job, "t-one", 99, finished=False)
        doc = telemetry(self.job)
        self.assertEqual(doc["n_finished"], 1)
        self.assertEqual(doc["tasks"]["t-one"]["agent_minutes"], 2.0)

    def test_falls_back_to_trajectory_tokens_when_result_lacks_context(self):
        d = self.job / "t-old__attempt-1" / "agent"
        d.mkdir(parents=True)
        (self.job / "t-old__attempt-1" / "result.json").write_text(json.dumps(
            {"started_at": _iso(0), "finished_at": _iso(3)}))   # no agent_context
        (d / "trajectory.json").write_text(json.dumps(
            {"steps": [], "final_metrics": {"total_completion_tokens": 4321}}))
        doc = telemetry(self.job)
        self.assertEqual(doc["tasks"]["t-old"]["output_tokens_per_task"], 4321.0)

    def test_missing_pieces_become_none_without_crashing(self):
        d = self.job / "t-bare__attempt-1"
        d.mkdir()
        (d / "result.json").write_text(json.dumps(
            {"started_at": _iso(0), "finished_at": _iso(1)}))   # no agent dir, no ctx
        doc = telemetry(self.job)
        t = doc["tasks"]["t-bare"]
        self.assertEqual(t["agent_minutes"], 1.0)
        self.assertIsNone(t["output_tokens_per_task"])
        self.assertIsNone(t["reasoning_share"])

    def test_all_reasoning_is_share_one_and_silent_is_none(self):
        _write_trial(self.job, "t-all", 1,
                     steps=[{"source": "agent", "message": "", "reasoning_content": "only"}])
        _write_trial(self.job, "t-silent", 1,
                     steps=[{"source": "agent", "message": "hi", "reasoning_content": None}])
        _write_trial(self.job, "t-empty", 1,
                     steps=[{"source": "agent", "message": "", "reasoning_content": None}])
        doc = telemetry(self.job)
        self.assertEqual(doc["tasks"]["t-all"]["reasoning_share"], 1.0)
        self.assertEqual(doc["tasks"]["t-silent"]["reasoning_share"], 0.0)
        self.assertIsNone(doc["tasks"]["t-empty"]["reasoning_share"])

    def test_empty_job_exits(self):
        with self.assertRaises(SystemExit):
            telemetry(self.job)

    def test_table_and_json_render(self):
        _write_trial(self.job, "t-one", 2)
        lines = _table(telemetry(self.job)).splitlines()
        self.assertIn("task", lines[0])
        self.assertIn("t-one", lines[-1])


if __name__ == "__main__":
    unittest.main()
