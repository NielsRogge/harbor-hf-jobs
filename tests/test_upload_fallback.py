"""Final upload: long retries, then a deferred archive in the fallback dataset; the job still succeeds."""

import os
import subprocess
import unittest
from pathlib import Path
from unittest import mock

from harbor_hf import run, upload_fallback


class Clock:
    def __init__(self):
        self.t = 0.0

    def __call__(self):
        return self.t

    def sleep(self, s):
        self.t += s


def runner(codes):
    calls = []

    def fake(cmd):
        calls.append(cmd[2])  # module name
        return subprocess.CompletedProcess(cmd, codes.pop(0) if codes else 0)
    return fake, calls


class FinalUploadTest(unittest.TestCase):
    def test_success_runs_both_steps_once(self):
        fake, calls = runner([0, 0])
        defer = mock.Mock()
        self.assertTrue(run.final_upload(Path("/j/job"), "OpenEvals/x", run=fake, defer=defer, hours=6))
        self.assertEqual(calls, ["harbor_hf.live", "harbor_hf.upload"])
        defer.assert_not_called()

    def test_retries_through_failures_without_deferring(self):
        clock = Clock()
        fake, calls = runner([1, 1, 0, 1, 0])
        defer = mock.Mock()
        self.assertTrue(run.final_upload(Path("/j/job"), "OpenEvals/x", run=fake, sleep=clock.sleep, clock=clock,
                                         defer=defer, hours=6))
        self.assertEqual(calls, ["harbor_hf.live"] * 3 + ["harbor_hf.upload"] * 2)
        defer.assert_not_called()

    def test_defers_after_the_window_and_succeeds(self):
        clock = Clock()
        fake, calls = runner([1] * 1000)
        defer = mock.Mock(return_value="OpenEvals/harbor-upload-fallback/deferred/OpenEvals/x/job-T.tar.gz")
        with mock.patch("builtins.print") as p:
            self.assertTrue(run.final_upload(Path("/j/job"), "OpenEvals/x", run=fake, sleep=clock.sleep, clock=clock,
                                             defer=defer, hours=6))
        defer.assert_called_once_with(Path("/j/job"), "OpenEvals/x")
        self.assertLessEqual(clock.t, 6 * 3600)
        self.assertGreater(len(calls), 30)
        self.assertTrue(any("FINAL UPLOAD DEFERRED" in str(c) for c in p.call_args_list))

    def test_fails_only_if_the_fallback_fails_too(self):
        clock = Clock()
        fake, _ = runner([1] * 1000)
        defer = mock.Mock(side_effect=SystemExit("not private"))
        with mock.patch("builtins.print"):
            self.assertFalse(run.final_upload(Path("/j/job"), "OpenEvals/x", run=fake, sleep=clock.sleep, clock=clock,
                                              defer=defer, hours=1))


class FallbackTest(unittest.TestCase):
    def test_paths_round_trip(self):
        p = upload_fallback.deferred_path("OpenEvals/terminal-bench-harbor-traces", "rep3-tb21-pi-q38fn-q4", "20261225T220000Z")
        self.assertEqual(upload_fallback.parse_deferred(p), ("OpenEvals/terminal-bench-harbor-traces", "rep3-tb21-pi-q38fn-q4"))
        with self.assertRaises(ValueError):
            upload_fallback.parse_deferred("pushed/OpenEvals/x/j-T.tar.gz")

    def test_repo_must_be_openevals(self):
        with mock.patch.dict(os.environ, {"UPLOAD_FALLBACK_REPO": "huggingface/x"}):
            with self.assertRaises(SystemExit):
                upload_fallback.fallback_repo()
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("UPLOAD_FALLBACK_REPO", None)
            self.assertEqual(upload_fallback.fallback_repo(), "OpenEvals/harbor-upload-fallback")

    def test_defer_uploads_an_archive_to_a_private_dataset(self):
        import tempfile
        api = mock.Mock()
        api.repo_info.return_value = mock.Mock(private=True)
        with tempfile.TemporaryDirectory() as tmp:
            job = Path(tmp) / "myjob"
            (job / "t1").mkdir(parents=True)
            (job / "t1" / "result.json").write_text("{}")
            where = upload_fallback.defer(job, "OpenEvals/terminal-bench-harbor-traces", api=api)
        self.assertTrue(where.startswith("OpenEvals/harbor-upload-fallback/deferred/OpenEvals/terminal-bench-harbor-traces/myjob-"))
        kw = api.upload_file.call_args.kwargs
        self.assertEqual(kw["repo_id"], "OpenEvals/harbor-upload-fallback")
        self.assertEqual(kw["repo_type"], "dataset")

    def test_push_runs_sync_and_upload_then_moves_the_archive(self):
        import tarfile
        import tempfile
        with tempfile.TemporaryDirectory() as tmp:
            job = Path(tmp) / "src" / "myjob"
            job.mkdir(parents=True)
            (job / "f").write_text("x")
            arc = Path(tmp) / "a.tar.gz"
            with tarfile.open(arc, "w:gz") as tar:
                tar.add(job, arcname="myjob")
            path = "deferred/OpenEvals/x/myjob-20261225T220000Z.tar.gz"
            api = mock.Mock()
            api.list_repo_files.return_value = [path, "pushed/OpenEvals/x/old-T.tar.gz", "README.md"]
            api.hf_hub_download.return_value = str(arc)
            seen = []

            def fake(cmd):
                seen.append((cmd[2], Path(cmd[4]).name, (Path(cmd[4]) / "f").exists(), cmd[6]))
                return subprocess.CompletedProcess(cmd, 0)
            with mock.patch("builtins.print"):
                self.assertEqual(upload_fallback.push(api=api, run=fake), 0)
        self.assertEqual(seen, [("harbor_hf.live", "myjob", True, "OpenEvals/x"),
                                ("harbor_hf.upload", "myjob", True, "OpenEvals/x")])
        ops = api.create_commit.call_args.kwargs["operations"]
        self.assertEqual([type(o).__name__ for o in ops], ["CommitOperationCopy", "CommitOperationDelete"])


if __name__ == "__main__":
    unittest.main()
