"""Sandbox calls end at a wall-clock deadline even when the server keeps sending keep-alive pings.

2026-12-26: trials whose sandbox command never reported an exit kept DeepSWE / TB 4.1 jobs at 0 busy slots for
70+ min, past both Harbor timeouts: the /exec stream's 15 s pings reset the SDK's 70 s read timeout, and the
poll / kill threads could not be cancelled.
"""
import asyncio
import contextvars
import time
import unittest
from contextlib import nullcontext
from unittest.mock import Mock, patch

import httpx2

from harbor_hf import hf_exec
from harbor_hf.hf_exec import ExecSandbox, SandboxCallTimeout, run_command


class PingsForever(httpx2.SyncByteStream):
    """An /exec response whose command never exits: only keep-alive pings, forever."""

    def __iter__(self):
        while True:
            time.sleep(0.02)
            yield b'{"event":"ping"}\n'


class HangingSandbox(ExecSandbox):
    """Starts background commands; every other command hangs (pings only), unless `polls` answers it."""

    def __init__(self, polls=None):
        server = Mock()
        server.stream.side_effect = lambda *a, **k: nullcontext(httpx2.Response(200, stream=PingsForever()))
        super().__init__(id="offline", server=server, local_id=None, owns_sandbox=False, owns_server=False)
        self.polls, self.commands = polls, []

    def run(self, cmd, **kwargs):
        self.commands.append(cmd)
        if kwargs.get("background"):
            return Mock(pid=42)
        if self.polls is not None and cmd.startswith("cat "):
            return Mock(stdout=self.polls)
        return super().run(cmd, **kwargs)


FAST = dict(_CALL_GRACE_SEC=0.2, _POLL_WALL_SEC=0.3, _KILL_WALL_SEC=0.4)


class DeadlineTest(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        for name, value in FAST.items():
            p = patch.object(hf_exec, name, value)
            p.start()
            self.addCleanup(p.stop)
        self.logger = Mock()

    def test_stream_stops_at_the_deadline_despite_pings(self):
        # The thread itself is freed, not only the awaiting coroutine.
        sbx, start = HangingSandbox(), time.monotonic()

        def run():
            hf_exec._CALL_DEADLINE.set(time.monotonic() + 0.3)
            return sbx.run("sleep infinity")

        with self.assertRaises(SandboxCallTimeout):
            contextvars.copy_context().run(run)
        self.assertLess(time.monotonic() - start, 1.5)

    async def test_short_command_ends_with_124(self):
        start = time.monotonic()
        result = await run_command(HangingSandbox(), self.logger, "task", cwd=None, env=None, timeout_sec=0.3)
        self.assertLess(time.monotonic() - start, 2)
        self.assertEqual(result.return_code, 124)
        self.assertIn("no exit status", result.stderr)

    async def test_agent_timeout_with_hanging_polls_and_kill(self):
        # Harbor's agent timeout (wait_for) cancels the exec: the kill is bounded, the timeout reaches Harbor
        # (AgentTimeoutError, scored 0 as before) and the trial moves on.
        sbx, start = HangingSandbox(), time.monotonic()
        with self.assertRaises(asyncio.TimeoutError):
            await asyncio.wait_for(run_command(sbx, self.logger, "agent", cwd=None, env=None, timeout_sec=None), 0.5)
        self.assertLess(time.monotonic() - start, 0.5 + FAST["_KILL_WALL_SEC"] + 1)
        self.assertTrue(any(c.startswith("kill -TERM -- -42") for c in sbx.commands))
        self.logger.warning.assert_called_once()

    async def test_verifier_timeout_with_hanging_kill(self):
        # Harbor's verifier timeout: same bounded kill, then the CancelledError surfaces as Harbor's timeout.
        sbx, start = HangingSandbox(polls=""), time.monotonic()
        with self.assertRaises(asyncio.TimeoutError):
            await asyncio.wait_for(run_command(sbx, self.logger, "verify", cwd=None, env=None, timeout_sec=None), 0.5)
        self.assertLess(time.monotonic() - start, 0.5 + FAST["_KILL_WALL_SEC"] + 1)

    async def test_own_timeout_with_hanging_kill(self):
        # A command's own timeout_sec: polls say "still running", the kill hangs, and the exec still times out.
        sbx, start = HangingSandbox(polls=""), time.monotonic()
        with patch.object(hf_exec, "STREAM_EXEC_MAX_SEC", 0):
            with self.assertRaises(asyncio.TimeoutError):
                await run_command(sbx, self.logger, "task", cwd=None, env=None, timeout_sec=0.5)
        self.assertLess(time.monotonic() - start, 0.5 + FAST["_KILL_WALL_SEC"] + 6)

    async def test_hanging_poll_counts_as_failed_poll(self):
        sbx = HangingSandbox()
        with patch.object(hf_exec, "_POLL_FAIL_MAX_SEC", 0.5), patch.object(hf_exec, "STREAM_EXEC_MAX_SEC", 0):
            with self.assertRaisesRegex(RuntimeError, "unreachable"):
                await asyncio.wait_for(run_command(sbx, self.logger, "task", cwd=None, env=None, timeout_sec=None), 10)

    async def test_sandbox_call_timeout_is_not_a_harbor_timeout(self):
        self.assertFalse(issubclass(SandboxCallTimeout, asyncio.TimeoutError))


if __name__ == "__main__":
    unittest.main()
