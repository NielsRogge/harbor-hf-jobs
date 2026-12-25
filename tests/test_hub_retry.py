"""Offline checks that final Hub uploads survive rate limits (429) and server errors."""
import io
import json
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from huggingface_hub import HfApi

from harbor_hf import hub_retry, live, upload


class FakeHTTPError(Exception):
    def __init__(self, status, headers=None):
        super().__init__(f"{status} Client Error")
        self.response = SimpleNamespace(status_code=status, headers=headers or {})


class Flaky:
    """Raises the given errors in order, then returns `result`."""

    def __init__(self, errors, result="ok"):
        self.errors, self.result, self.calls = list(errors), result, 0

    def __call__(self, *args, **kwargs):
        self.calls += 1
        if self.errors:
            raise self.errors.pop(0)
        return self.result


class CallWithRetryTest(unittest.TestCase):
    def setUp(self):
        self.enterContext(redirect_stdout(io.StringIO()))
        self.now = 0.0
        self.waits = []

    def sleep(self, s):
        self.waits.append(s)
        self.now += s

    def call(self, fn, **kw):
        return hub_retry.call_with_retry(fn, sleep=self.sleep, clock=lambda: self.now, **kw)

    def test_429s_then_success(self):
        fn = Flaky([FakeHTTPError(429)] * 4)
        self.assertEqual(self.call(fn), "ok")
        self.assertEqual(fn.calls, 5)
        self.assertEqual(len(self.waits), 4)
        self.assertTrue(all(1 <= w <= hub_retry.MAX_WAIT for w in self.waits))

    def test_honors_retry_after_and_caps_it(self):
        fn = Flaky([FakeHTTPError(429, {"Retry-After": "42"}), FakeHTTPError(503, {"Retry-After": "9999"})])
        self.assertEqual(self.call(fn), "ok")
        self.assertEqual(self.waits, [42.0, hub_retry.MAX_WAIT])

    def test_backoff_grows_and_is_capped(self):
        fn = Flaky([FakeHTTPError(502)] * 12)
        self.call(fn)
        self.assertLess(self.waits[0], 6)
        self.assertGreaterEqual(self.waits[-1], hub_retry.MAX_WAIT / 2)
        self.assertTrue(all(w <= hub_retry.MAX_WAIT for w in self.waits))

    def test_gives_up_after_budget(self):
        fn = Flaky([FakeHTTPError(429)] * 10_000)
        with self.assertRaises(FakeHTTPError):
            self.call(fn)
        self.assertLessEqual(self.now, hub_retry.BUDGET)
        self.assertGreater(self.now, hub_retry.BUDGET - hub_retry.MAX_WAIT)

    def test_client_errors_fail_fast(self):
        for status in (401, 403, 404):
            fn = Flaky([FakeHTTPError(status)])
            with self.assertRaises(FakeHTTPError):
                self.call(fn)
            self.assertEqual(fn.calls, 1)
        self.assertEqual(self.waits, [])

    def test_other_exceptions_and_system_exit_fail_fast(self):
        fn = Flaky([ValueError("bad")])
        with self.assertRaises(ValueError):
            self.call(fn)
        with self.assertRaises(SystemExit):
            self.call(Mock(side_effect=SystemExit("not private")))
        self.assertEqual(self.waits, [])

    def test_network_errors_retry(self):
        self.assertEqual(self.call(Flaky([ConnectionError("reset")])), "ok")

    def test_retry_after_http_date(self):
        exc = FakeHTTPError(429, {"Retry-After": "Wed, 21 Oct 2015 07:28:00 GMT"})
        self.assertEqual(hub_retry.retry_after(exc), 0.0)


class UploadRetryTest(unittest.TestCase):
    def test_final_upload_survives_429s(self):
        job = Path(self.enterContext(tempfile.TemporaryDirectory())) / "demo"
        trial = job / "task__a"
        (trial / "agent").mkdir(parents=True)
        (trial / "agent/trajectory.json").write_text("{}")
        (trial / "result.json").write_text(json.dumps({"finished_at": "done"}))
        api = Mock(spec=HfApi)
        api.repo_info.side_effect = Flaky([FakeHTTPError(429)], SimpleNamespace(private=True))
        api.list_repo_files.side_effect = Flaky([FakeHTTPError(500)], ["README.md"])
        commit = Flaky([FakeHTTPError(429, {"Retry-After": "3"})] * 3, SimpleNamespace(commit_url="u"))
        api.create_commit.side_effect = commit
        sleeps = []
        argv = ["upload", "--job-dir", str(job), "--repo", "OpenEvals/x"]
        with patch.object(upload, "HfApi", return_value=api), patch.object(sys, "argv", argv), \
                patch.object(upload, "convert_trial", return_value={}), \
                patch.object(upload, "write_trial", side_effect=lambda t, p: (p.write_text("{}"), p)[1]), \
                patch.object(hub_retry.time, "sleep", sleeps.append), redirect_stdout(io.StringIO()) as out:
            upload.main()
        self.assertEqual(commit.calls, 4)
        self.assertEqual(sleeps.count(3.0), 3)
        self.assertEqual(len(sleeps), 5)
        self.assertIn("Uploaded 1 trace(s)", out.getvalue())

    def test_upload_403_fails_fast(self):
        api = Mock(spec=HfApi)
        api.repo_info.side_effect = FakeHTTPError(403)
        job = Path(self.enterContext(tempfile.TemporaryDirectory()))
        sleeps = []
        with patch.object(upload, "HfApi", return_value=api), \
                patch.object(sys, "argv", ["upload", "--job-dir", str(job), "--repo", "OpenEvals/x"]), \
                patch.object(hub_retry.time, "sleep", sleeps.append), redirect_stdout(io.StringIO()):
            with self.assertRaises(FakeHTTPError):
                upload.main()
        self.assertEqual(sleeps, [])
        api.create_commit.assert_not_called()

    def test_final_live_sync_retries_but_watch_mode_does_not(self):
        job = Path(self.enterContext(tempfile.TemporaryDirectory())) / "demo"
        (job / "task__a/agent").mkdir(parents=True)
        (job / "task__a/agent/trajectory.json").write_text("{}")
        (job / "task__a/result.json").write_text(json.dumps({"finished_at": "done"}))
        sleeps = []
        with patch.object(live, "convert_trial", return_value={}), \
                patch.object(live, "write_trial", side_effect=lambda t, p: (p.write_text("{}"), p)[1]), \
                patch.object(hub_retry.time, "sleep", sleeps.append), redirect_stdout(io.StringIO()):
            api = Mock(spec=HfApi)
            api.file_exists.return_value = True
            api.create_commit.side_effect = Flaky([FakeHTTPError(429)])
            with self.assertRaises(FakeHTTPError):
                live.sync(api, "OpenEvals/x", job, set(), watch=True)
            api.create_commit.side_effect = Flaky([FakeHTTPError(429)] * 2)
            self.assertEqual(live.sync(api, "OpenEvals/x", job, set(), watch=False), {"task__a"})
        self.assertEqual(len(sleeps), 2)


if __name__ == "__main__":
    unittest.main()
