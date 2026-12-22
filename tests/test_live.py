"""Offline checks for incremental live uploads."""
import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import Mock, patch

from huggingface_hub import HfApi

from harbor_hf import live
from harbor_hf.traces import convert_trial


class LiveSyncTest(unittest.TestCase):
    def setUp(self):
        self.job = Path(self.enterContext(tempfile.TemporaryDirectory())) / "demo"
        self.log = self.enterContext(redirect_stdout(io.StringIO()))
        self.api = Mock(spec=HfApi)
        self.api.file_exists.return_value = True
        self.api.create_commit.side_effect = self.capture
        self.files = {}

    def capture(self, repo, *, operations, **kwargs):
        self.files = {op.path_in_repo: Path(op.path_or_fileobj).read_text() for op in operations}

    def finish(self, name, reward):
        trial = self.job / name
        (trial / "agent").mkdir(parents=True, exist_ok=True)
        (trial / "agent/trajectory.json").write_text("{}")
        (trial / "result.json").write_text(json.dumps({
            "finished_at": "done",
            "verifier_result": {"rewards": {"reward": reward}},
            "agent_result": {"n_input_tokens": 10, "n_output_tokens": 5},
        }))
        return trial

    def sync(self, done):
        return live.sync(self.api, "org/test", self.job, done)

    def test_trial_finishing_during_conversion_waits_for_next_sync(self):
        trial = self.finish("task__a", 0)

        def finish_another(path, *, result):
            self.finish("task__b", 1)
            with patch("harbor_hf.traces.read_result", side_effect=AssertionError("second read")):
                return convert_trial(path, result=result)

        with patch.object(live, "convert_trial", finish_another):
            done = self.sync(set())
        self.assertEqual(done, {"task__a"})
        header = json.loads(self.files["traces/demo/task__a.jsonl"])
        self.assertEqual((header["reward"], header["prompt_tokens"], header["completion_tokens"]), (0, 10, 5))
        summary = json.loads(self.files["results/demo.json"])
        self.assertEqual((summary["n_finished"], summary["mean_reward"]), (1, 0))
        self.assertIn("TRIAL task__a reward=0", self.log.getvalue())
        self.assertEqual(convert_trial(trial)[0]["reward"], 0)
        self.assertEqual(self.sync(done), {"task__a", "task__b"})
        self.assertNotIn("traces/demo/task__a.jsonl", self.files)
        self.assertIn("traces/demo/task__b.jsonl", self.files)

    def test_partial_results_idle_polls_and_missing_card(self):
        trial = self.job / "task__a"
        trial.mkdir(parents=True)
        for data in (b'{"finished_at":null}', b'{"value":', b'{"value":"\xe2'):
            (trial / "result.json").write_bytes(data)
            self.assertEqual(self.sync(set()), set())
        self.assertFalse(self.api.mock_calls)
        self.api.file_exists.return_value = False
        self.finish("task__a", 0)
        self.finish("task__b", 1)
        self.finish("other__a", None)
        done = self.sync(set())
        self.assertEqual(self.sync(done), done)
        self.api.list_repo_files.assert_not_called()
        self.api.file_exists.assert_called_once_with("org/test", "README.md", repo_type="dataset")
        self.api.create_commit.assert_called_once()
        self.assertIn("README.md", self.files)
        summary = json.loads(self.files["results/demo.json"])
        self.assertEqual((summary["n_finished"], summary["n_scored"], summary["n_errored"]), (3, 2, 1))
        self.assertEqual(summary["tasks"]["task"]["rewards"], [0, 1])
        self.assertIsNone(summary["tasks"]["other"]["mean"])

    def test_requires_confirmed_private_dataset(self):
        self.api.repo_exists.return_value = True
        args = ["live", "--job-dir", str(self.job), "--repo", "org/test"]
        with patch("sys.argv", args), patch.object(live, "HfApi", return_value=self.api):
            for private in (False, None):
                self.api.repo_info.return_value.private = private
                with self.assertRaises(SystemExit):
                    live.main()
        self.api.create_commit.assert_not_called()

    def test_failed_commit_remains_retryable(self):
        self.finish("task__a", 1)
        done = set()
        self.api.create_commit.side_effect = OSError("offline")
        with self.assertRaises(OSError):
            self.sync(done)
        self.assertFalse(done)
        self.assertEqual(self.log.getvalue(), "")
        self.api.create_commit.side_effect = self.capture
        self.assertEqual(self.sync(done), {"task__a"})
        self.assertNotIn("README.md", self.files)
