"""HF Sandbox command transport, including streamed event framing and detached polling."""

import asyncio
import shlex
import tempfile
import uuid
from contextlib import contextmanager
from pathlib import Path

from harbor.environments.base import ExecResult
from huggingface_hub import Sandbox

# Commands that may run longer than this are run detached and polled (see _detached_exec).
STREAM_EXEC_MAX_SEC = 300
_POLL_FAIL_MAX_SEC = 600  # give up on a sandbox that stays unreachable this long


class _ExecEvents:
    """Frame NDJSON on LF only, preserving Unicode separators inside JSON strings."""

    def __init__(self, response):
        self.response = response

    def iter_lines(self):
        pending = bytearray()
        for chunk in self.response.iter_bytes():
            parts = chunk.split(b"\n")
            pending.extend(parts[0])
            for part in parts[1:]:
                yield pending.removesuffix(b"\r").decode("utf-8")
                pending = bytearray(part)
        if pending:
            yield pending.decode("utf-8")


class ExecSandbox(Sandbox):
    # huggingface_hub 2.4.0 uses response.iter_lines() in _iter_events.
    # httpx2 splits even on U+0085, U+2028 and U+2029. Only adapt /exec
    # framing, leaving parsing, callbacks and exit handling to Sandbox.run.
    @contextmanager
    def _stream(self, method, resource, **kwargs):
        with super()._stream(method, resource, **kwargs) as response:
            yield _ExecEvents(response) if resource == "/exec" else response


async def run_command(
    sbx: Sandbox, logger, command: str, *, cwd: str | None, env: dict[str, str] | None,
    timeout_sec: float | None,
) -> ExecResult:
    if timeout_sec is None or timeout_sec > STREAM_EXEC_MAX_SEC:
        return await _detached_exec(sbx, logger, command, cwd=cwd, env=env, timeout_sec=timeout_sec)
    res = await asyncio.to_thread(
        sbx.run, command, shell=True, cwd=cwd, env=env or None,
        timeout=timeout_sec, check=False,
    )
    if res.exit_code is None:  # timed out or killed: no exit status from the sandbox
        note = f"\n[hf-jobs] command ended without an exit status (timeout={timeout_sec}s)"
        return ExecResult(stdout=res.stdout, stderr=(res.stderr or "") + note, return_code=124)
    return ExecResult(stdout=res.stdout, stderr=res.stderr, return_code=res.exit_code)


async def _detached_exec(
    sbx: Sandbox, logger, command: str, *, cwd: str | None, env: dict[str, str] | None,
    timeout_sec: float | None,
) -> ExecResult:
    """Run a possibly long command detached and poll for its exit code.

    One streaming exec request for an hours-long command (codex runs as a single
    `codex exec`) gets cut by the transport: RemoteProtocolError / truncated event
    lines killed 8 of 87 trials of the first codex run. Detached + short polls avoids
    holding a connection open. stdout/stderr go to files read back at the end.
    """
    base = f"/tmp/.hf-jobs-exec-{uuid.uuid4().hex}"
    wrapped = (f"( {command} ) >{base}.out 2>{base}.err </dev/null; "
               f"echo $? >{base}.rc.tmp; mv {base}.rc.tmp {base}.rc")
    proc = await asyncio.to_thread(
        sbx.run, f"exec setsid sh -c {shlex.quote(wrapped)}", shell=True, cwd=cwd,
        env=env or None, background=True)
    loop = asyncio.get_running_loop()
    deadline = None if timeout_sec is None else loop.time() + timeout_sec

    async def kill_session() -> None:  # setsid: the pid leads the command's session
        try:
            await asyncio.to_thread(
                sbx.run, f"kill -TERM -- -{proc.pid} 2>/dev/null; sleep 2; "
                f"kill -KILL -- -{proc.pid} 2>/dev/null; true", shell=True, check=False,
                timeout=60)
        except Exception:
            pass

    try:
        rc = await _poll_rc(sbx, logger, base, deadline, kill_session)
    except asyncio.CancelledError:  # e.g. Harbor's agent timeout: stop the command too
        await asyncio.shield(kill_session())
        raise
    out, err = await _read_back(sbx, base)
    await asyncio.to_thread(sbx.run, f"rm -f {base}.out {base}.err {base}.rc", shell=True,
                            check=False, timeout=60)
    if rc is None:
        raise asyncio.TimeoutError(f"Command timed out after {timeout_sec}s")
    return ExecResult(stdout=out, stderr=err, return_code=rc)


async def _poll_rc(sbx: Sandbox, logger, base: str, deadline: float | None, on_timeout) -> int | None:
    loop = asyncio.get_running_loop()
    delay = 0.2
    failing_since: float | None = None
    while True:
        await asyncio.sleep(delay)
        delay = min(delay * 2, 5.0)
        try:
            res = await asyncio.to_thread(sbx.run, f"cat {base}.rc 2>/dev/null", shell=True,
                                          timeout=60, check=False)
            failing_since = None
        except Exception as e:  # a failed poll is not a failed command...
            logger.debug(f"exec poll failed: {e}")
            now = loop.time()
            failing_since = failing_since or now
            # ...but a sandbox that stays unreachable is dead (one ERRORed mid-trial and the
            # old loop polled it for 6 h, hanging the whole job). Give up after 10 min or at
            # the deadline, whichever comes first.
            if now - failing_since > _POLL_FAIL_MAX_SEC or (deadline is not None and now > deadline):
                raise RuntimeError(f"HF sandbox unreachable while polling a command: {e}") from e
            continue
        if (res.stdout or "").strip():
            return int(res.stdout.strip())
        if deadline is not None and loop.time() > deadline:
            await on_timeout()
            return None


async def _read_back(sbx: Sandbox, base: str) -> tuple[str, str]:
    texts = []
    with tempfile.TemporaryDirectory() as tmp:
        for ext in ("out", "err"):
            local = Path(tmp) / ext
            try:
                # Keep at most the last 32 MB (agents tee their full logs to files anyway).
                await asyncio.to_thread(
                    sbx.run, f"tail -c 33554432 {base}.{ext} > {base}.{ext}.tail 2>/dev/null",
                    shell=True, check=False, timeout=120)
                await asyncio.to_thread(sbx.files.download, f"{base}.{ext}.tail", str(local))
                texts.append(local.read_text(errors="replace"))
            except Exception:
                texts.append("")
    await asyncio.to_thread(sbx.run, f"rm -f {base}.out.tail {base}.err.tail", shell=True,
                            check=False, timeout=60)
    return texts[0], texts[1]
