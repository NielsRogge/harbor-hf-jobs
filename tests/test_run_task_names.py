"""TASKS / FIX_TASKS names that Harbor truncated in trial dirs still select their tasks (harbor_hf.run)."""
import io
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from harbor_hf import run

IDS = ["kombu-single-active-consumer-priority", "kombu-virtual-queue-dead-lettering", "koota-query-predicates",
       "koota-query-predicates-cache", "abs-stepped-slices"]


class ResolveTaskNamesTest(unittest.TestCase):
    def resolve(self, names):
        with redirect_stdout(io.StringIO()):
            return run.resolve_task_names(names, IDS, "deep-swe")

    def test_truncated_trial_names_resolve(self):
        # The 2026-12-29 fix jobs: FIX_TASKS built from results keys held Harbor's 32-character trial-name prefixes.
        names = ["kombu-virtual-queue-dead-letteri", "kombu-single-active-consumer-pri"]
        self.assertEqual(len(names[0]), 32)
        self.assertEqual(self.resolve(names),
                         ["kombu-virtual-queue-dead-lettering", "kombu-single-active-consumer-priority"])

    def test_exact_id_wins_over_longer_ids(self):
        self.assertEqual(self.resolve(["koota-query-predicates", "abs-stepped-slices"]),
                         ["koota-query-predicates", "abs-stepped-slices"])

    def test_unknown_name_stops(self):
        with self.assertRaisesRegex(SystemExit, "Tasks not found in deep-swe: \\['nope'\\]"):
            self.resolve(["abs-stepped-slices", "nope"])

    def test_ambiguous_prefix_stops(self):
        with self.assertRaisesRegex(SystemExit, "several tasks"):
            self.resolve(["kombu-"])


class FetchTasksTest(unittest.TestCase):
    def test_hf_source_downloads_by_prefix_and_returns_full_ids(self):
        dest = Path(self.enterContext(tempfile.TemporaryDirectory()))
        seen = {}

        def fake_download(repo, repo_type, revision, local_dir, allow_patterns):
            seen["patterns"] = allow_patterns
            for t in IDS:
                (Path(local_dir) / "tasks" / t).mkdir(parents=True)
                (Path(local_dir) / "tasks" / t / "task.toml").write_text("")

        profile = SimpleNamespace(name="deep-swe", source_type="hf", revision="r",
                                  source={"repo": "datacurve/deep-swe", "tasks_dir": "tasks"}, fmt=lambda s: s)
        with patch("huggingface_hub.snapshot_download", fake_download), redirect_stdout(io.StringIO()):
            root, ids = run.fetch_tasks(profile, ["kombu-virtual-queue-dead-letteri", "koota-query-predicates"], dest)
        self.assertEqual(seen["patterns"], ["tasks/kombu-virtual-queue-dead-letteri*/**",
                                            "tasks/koota-query-predicates*/**"])
        self.assertEqual(ids, ["kombu-virtual-queue-dead-lettering", "koota-query-predicates"])
        self.assertEqual(root, dest / "tasks")


if __name__ == "__main__":
    unittest.main()
