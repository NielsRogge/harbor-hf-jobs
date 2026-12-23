"""Harbor's Modal environment, adapted to the benchmarks this repo runs (SANDBOX_BACKEND=modal).

    harbor run ... --env harbor_hf.modal_env:ModalEnvironment   (harbor_hf.run sets this up)

Harbor 0.20.0's own ModalEnvironment (harbor/environments/modal.py, extra ``harbor[modal]``)
builds each task's Dockerfile on Modal (``Image.from_dockerfile``, multi-stage included; Modal
caches built images), starts one Modal sandbox per environment and switches the sandbox's
outbound network policy per phase (public build/setup, no-network agent, judge-only grader).
This subclass adds what the PLE tasks need on top:

- ``RUN --mount=type=secret,id=github_token,required=false``: the world tasks' optional
  secret mounts are dropped (the same edit scripts/build_world_image.sh makes for kaniko).
  The edited Dockerfile is written outside the build context, so the context is unchanged.
- ``verifier_image = "task"``: Harbor hands the grader environment the task's tests/ dir,
  which has no Dockerfile for these tasks, and never uploads tests/ to a separate grader (it
  expects the grader image to contain /tests). As the PLE kit builds it, the grader image is
  the task's own image (built from environment/, served from Modal's cache) plus tests/ copied
  to /tests as one extra layer.
- Sandboxes get the tags ``hf.run`` (MODAL_RUN_TAG, the run's job name) and ``hf.kind``
  (agent/verifier) for cost attribution.
- codex (HF_JOBS_AGENT_PREINSTALL / HF_JOBS_MODEL_RELAY, set by harbor_hf.run as for HF
  sandboxes): codex is preinstalled right after the sandbox starts (public phase; the same script
  as on HF), and the model relay (harbor_hf/relay.py) runs on the orchestrator, one per trial,
  holding the token; the sandbox reaches it on 127.0.0.1:18444 through harbor_hf/relay_link.py
  over a Modal exec stream, so the agent phase keeps no network and the token never enters
  Modal. In codex trials, commands that may run longer than 5 min (codex exec) run detached and
  are polled.

``image_for(environment_dir)`` returns the exact Image a sandbox would use, so
``harbor_hf.modal_prebuild`` can build every image once before the trials start.
"""

from __future__ import annotations

import asyncio
import base64
import hashlib
import os
import shlex
import socket
import sys
import tempfile
import tomllib
import uuid
from pathlib import Path

from harbor.environments.base import ExecResult

from harbor.environments.modal import ModalEnvironment as _HarborModalEnvironment

_SECRET_MOUNT = "--mount=type=secret,id=github_token,required=false "


def task_image_context(environment_dir: Path) -> Path | None:
    """For a ``verifier_image = "task"`` grader (tests/ without a Dockerfile): environment/."""
    if (environment_dir / "Dockerfile").exists():
        return None
    task_dir = environment_dir.parent
    env_dir = task_dir / "environment"
    try:
        meta = tomllib.loads((task_dir / "task.toml").read_text()).get("metadata", {})
    except (OSError, tomllib.TOMLDecodeError):
        return None
    if meta.get("verifier_image") == "task" and (env_dir / "Dockerfile").exists():
        return env_dir
    return None


def build_context(environment_dir: Path) -> Path:
    return task_image_context(environment_dir) or environment_dir


def dockerfile_for(context: Path) -> Path:
    """The context's Dockerfile, or a copy without the optional secret mounts (outside the context)."""
    src = context / "Dockerfile"
    text = src.read_text()
    if _SECRET_MOUNT not in text:
        return src
    new = text.replace(_SECRET_MOUNT, "")
    if "--mount=type=" in new:
        raise ValueError(f"{src}: unexpected RUN --mount left after dropping the optional secret mounts")
    out = Path(tempfile.gettempdir()) / "harbor-hf-modal-dockerfiles" / (
        hashlib.sha256(new.encode()).hexdigest()[:16] + ".Dockerfile")
    out.parent.mkdir(parents=True, exist_ok=True)
    if not out.exists():
        tmp = out.with_suffix(f".{os.getpid()}.tmp")
        tmp.write_text(new)
        tmp.replace(out)
    return out


def image_for(environment_dir: Path):
    """The Modal Image a sandbox for this environment dir is built from (cache-identical)."""
    from modal import Image

    context = build_context(environment_dir)
    image = Image.from_dockerfile(dockerfile_for(context), context_dir=context)
    if context != environment_dir:  # verifier_image = "task": task image + tests/ at /tests
        image = image.add_local_dir(environment_dir, "/tests", copy=True)
    return image


_RELAY_PORT = 18444  # in the sandbox, as on HF (harbor_hf.run points codex at it)
_LINK_PATH = "/opt/.hf-relay-link.py"
_LINK_SCRIPT = (Path(__file__).parent / "relay_link.py").read_text()
_RELAY_SCRIPT = Path(__file__).parent / "relay.py"
_STREAM_EXEC_MAX_SEC = 300  # longer commands run detached and are polled
_POLL_FAIL_MAX_SEC = 600
_MAX_CMD_BYTES = 60000  # Modal's exec limit is 65536 bytes for all arguments


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


class ModalEnvironment(_HarborModalEnvironment):
    def __init__(self, environment_dir: Path, *args, labels: dict[str, str] | None = None, **kwargs):
        labels = dict(labels or {})
        if os.environ.get("MODAL_RUN_TAG"):
            labels.setdefault("hf.run", os.environ["MODAL_RUN_TAG"][:63])
        self._is_agent_env = Path(environment_dir).name != "tests"
        labels.setdefault("hf.kind", "agent" if self._is_agent_env else "verifier")
        super().__init__(environment_dir, *args, labels=labels, **kwargs)
        self._relay_proc: asyncio.subprocess.Process | None = None
        self._link_task: asyncio.Task | None = None
        self._stopping = False

    @property
    def _context_dir(self) -> Path:
        return build_context(self.environment_dir)

    @property
    def _environment_definition_path(self) -> Path:
        return dockerfile_for(self._context_dir)

    def _validate_definition(self):
        if task_image_context(self.environment_dir) is not None:
            return
        super()._validate_definition()

    async def start(self, force_build: bool) -> None:
        await self._start_sandbox(force_build)
        if self._is_agent_env and os.environ.get("HF_JOBS_AGENT_PREINSTALL"):
            await self._preinstall_agent()
        if self._is_agent_env and os.environ.get("HF_JOBS_MODEL_RELAY"):
            await self._start_model_relay()

    async def _start_sandbox(self, force_build: bool) -> None:
        if task_image_context(self.environment_dir) is None:
            return await super().start(force_build)
        # verifier_image = "task": Harbor's direct strategy (_ModalDirect.start) with our image.
        from modal import App

        self._image = image_for(self.environment_dir)
        self._app = await App.lookup.aio(name=self._app_name, create_if_missing=True)
        self._sandbox = await self._create_sandbox(
            entrypoint=self._kwargs.get("keepalive", ["sh", "-c", "sleep infinity"]),
            experimental_options={"vm_runtime": True} if self._vm_runtime_enabled else None)
        if self.task_env_config.workdir:
            await self._sdk_exec(f"mkdir -p {shlex.quote(self.task_env_config.workdir)}")
        await self.ensure_dirs(self._mount_targets(writable_only=True))

    async def _apply_network_policy(self, network_policy) -> None:
        """Harbor's switch, then a check that the sandbox's outbound network matches the policy
        (MODAL_NET_CHECK=0 skips it): pypi.org must be unreachable unless the phase is public, and
        allowed hosts must be reachable. A policy that isn't enforced fails the trial."""
        await super()._apply_network_policy(network_policy)
        if os.environ.get("MODAL_NET_CHECK", "1") == "0":
            return
        mode = str(getattr(network_policy.network_mode, "value", network_policy.network_mode))
        if mode == "public":
            return
        allowed = list(network_policy.allowed_hosts or [])
        # A real HTTPS request (a TCP connect alone can succeed through Modal's egress proxy), plain
        # HTTP on port 80, and a raw TCP connect to an IP address; "open" = got any response.
        probe = r"""import socket, sys, urllib.request, urllib.error
def https(h):
    try:
        urllib.request.urlopen("https://%s/" % h, timeout=8); return "open"
    except urllib.error.HTTPError:
        return "open"
    except Exception as e:
        return "blocked:" + type(e).__name__
def http80(url="http://example.com/"):
    try:
        urllib.request.urlopen(url, timeout=8); return "open"
    except urllib.error.HTTPError:
        return "open"
    except Exception as e:
        return "blocked:" + type(e).__name__
def ip():
    try:
        socket.create_connection(("1.1.1.1", 443), timeout=6).close(); return "tcp-connect"
    except Exception as e:
        return "blocked:" + type(e).__name__
for h in sys.argv[1:]:
    print("https://" + h, https(h))
print("http://example.com", http80())
print("http://1.1.1.1", http80("http://1.1.1.1/"))
print("tcp:1.1.1.1:443", ip())
"""
        await asyncio.sleep(2)  # let the policy settle
        hosts = ["pypi.org"] + allowed
        res = await self._sdk_exec(f"python3 -c {shlex.quote(probe)} {' '.join(map(shlex.quote, hosts))}",
                                   timeout_sec=90)
        seen = dict(line.split(None, 1) for line in (res.stdout or "").splitlines() if " " in line)
        self.logger.info(f"NET_CHECK {mode} allowed={allowed} {seen}")
        leaks = [k for k, v in seen.items() if v == "open" and k.removeprefix("https://") not in allowed]
        if leaks:
            raise RuntimeError(f"Modal network policy {mode} not enforced: {leaks} reachable ({seen})")
        if any(seen.get("https://" + h) != "open" for h in allowed):
            self.logger.warning(f"NET_CHECK allowlist host not reachable: {seen}")

    async def stop(self, delete: bool) -> None:
        self._stopping = True
        if self._link_task:
            self._link_task.cancel()
        if self._relay_proc and self._relay_proc.returncode is None:
            self._relay_proc.terminate()
        await super().stop(delete)

    # ------------------------------------------------------------------ codex

    async def _preinstall_agent(self) -> None:
        """HF_JOBS_AGENT_PREINSTALL=<agent>@<version>: the HF backend's install script, as root."""
        from harbor_hf.hf_jobs import _PREINSTALL

        agent, _, version = os.environ["HF_JOBS_AGENT_PREINSTALL"].partition("@")
        res = await self._sdk_exec(_PREINSTALL[agent].replace("{version}", version), cwd="/",
                                   timeout_sec=1200)
        if res.return_code != 0:
            raise RuntimeError(f"Preinstalling {agent}@{version} failed: "
                               f"{(res.stdout or '')[-1500:]}{(res.stderr or '')[-1500:]}")
        self.logger.info(f"Preinstalled {agent}@{version}: {(res.stdout or '').strip()[-200:]}")

    async def _start_model_relay(self) -> None:
        """relay.py on the orchestrator (one per trial) + the in-sandbox end of the tunnel."""
        from harbor_hf.model_auth import relay_token

        host, model, bill = (os.environ["HF_JOBS_MODEL_RELAY"].split("|") + ["", ""])[:3]
        port = _free_port()
        fd, tok = tempfile.mkstemp(prefix=".hf-relay-")
        with os.fdopen(fd, "w") as f:
            f.write(relay_token(host))
        stats_dir = self.trial_paths.agent_dir
        stats_dir.mkdir(parents=True, exist_ok=True)
        env = {**os.environ, "HF_RELAY_STATS": str(stats_dir / "relay-stats.json")}
        self._relay_proc = await asyncio.create_subprocess_exec(
            sys.executable, str(_RELAY_SCRIPT), str(port), host, model, bill, tok, env=env,
            stdout=asyncio.subprocess.DEVNULL, stderr=asyncio.subprocess.DEVNULL)
        for _ in range(100):
            try:
                _, w = await asyncio.open_connection("127.0.0.1", port)
                w.close()
                break
            except OSError:
                await asyncio.sleep(0.1)
        else:
            raise RuntimeError("Model relay did not start on the orchestrator")
        await self._sdk_exec(f"mkdir -p /opt && printf %s {shlex.quote(base64.b64encode(_LINK_SCRIPT.encode()).decode())}"
                             f" | base64 -d > {_LINK_PATH}", timeout_sec=60)
        ready = asyncio.get_running_loop().create_future()
        self._link_task = asyncio.create_task(self._link_loop(port, ready))
        await asyncio.wait_for(ready, timeout=120)
        self.logger.info(f"Model relay: sandbox 127.0.0.1:{_RELAY_PORT} -> orchestrator :{port} -> {host} ({model})")

    async def _link_loop(self, port: int, ready: asyncio.Future) -> None:
        """Keep one tunnel exec running; restart it if the stream breaks."""
        restarts = 0
        while not self._stopping and self._sandbox is not None:
            try:
                await self._link_once(port, ready)
            except asyncio.CancelledError:
                raise
            except Exception as e:  # noqa: BLE001
                self.logger.warning(f"Relay link ended: {type(e).__name__}: {str(e)[:200]}")
            if self._stopping:
                return
            restarts += 1
            self.logger.info(f"Restarting relay link ({restarts})")
            await asyncio.sleep(min(30, 2 * restarts))

    async def _link_once(self, port: int, ready: asyncio.Future) -> None:
        proc = await self._sandbox.exec.aio("python3", _LINK_PATH, str(_RELAY_PORT), text=True, bufsize=1)
        conns: dict[str, asyncio.StreamWriter] = {}
        pumps: set[asyncio.Task] = set()
        lock = asyncio.Lock()

        async def send(line: str) -> None:
            async with lock:
                proc.stdin.write(line + "\n")
                await proc.stdin.drain.aio()

        async def pump(cid: str, reader: asyncio.StreamReader) -> None:
            try:
                while data := await reader.read(49152):
                    await send(f"D {cid} {base64.b64encode(data).decode()}")
            except Exception:
                pass
            finally:
                if conns.pop(cid, None) is not None:
                    try:
                        await send(f"C {cid}")
                    except Exception:
                        pass

        try:
            async for line in proc.stdout:
                op, _, rest = line.strip().partition(" ")
                cid, _, payload = rest.partition(" ")
                if op == "READY":
                    if not ready.done():
                        ready.set_result(True)
                elif op == "O":
                    try:
                        r, w = await asyncio.open_connection("127.0.0.1", port, limit=1 << 26)
                    except OSError:
                        await send(f"C {cid}")
                        continue
                    conns[cid] = w
                    t = asyncio.create_task(pump(cid, r))
                    pumps.add(t)
                    t.add_done_callback(pumps.discard)
                elif op == "D" and cid in conns:
                    conns[cid].write(base64.b64decode(payload))
                    await conns[cid].drain()
                elif op == "C" and cid in conns:
                    conns.pop(cid).close()
        finally:
            for t in pumps:
                t.cancel()
            for w in conns.values():
                w.close()
            try:  # stdin EOF ends the in-sandbox end
                proc.stdin.write_eof()
                await proc.stdin.drain.aio()
            except Exception:
                pass

    # ------------------------------------------------------------------ long commands

    async def exec(self, command: str, cwd: str | None = None, env: dict[str, str] | None = None,
                   timeout_sec: int | None = None, user: str | int | None = None) -> ExecResult:
        if len(command.encode()) > _MAX_CMD_BYTES:
            # Modal refuses exec arguments over 64 KB (ARG_MAX); HF sandboxes don't. terminus-2 can
            # send a long command (e.g. a file written through a heredoc): run it from a script file.
            script = f"/tmp/.hf-cmd-{uuid.uuid4().hex}.sh"
            with tempfile.NamedTemporaryFile("w", suffix=".sh", delete=False) as f:
                f.write(command)
            try:
                await self._sdk_upload_file(f.name, script)
            finally:
                os.unlink(f.name)
            await self._sdk_exec(f"chmod 755 {script}", timeout_sec=30)
            command = f"bash {script}; rc=$?; rm -f {script}; exit $rc"
        # Only codex trials (agent env with the relay) detach; everything else stays on Harbor's path.
        detach = self._is_agent_env and bool(os.environ.get("HF_JOBS_MODEL_RELAY"))
        if not detach or self._compose_mode or (timeout_sec is not None and timeout_sec <= _STREAM_EXEC_MAX_SEC):
            return await super().exec(command, cwd=cwd, env=env, timeout_sec=timeout_sec, user=user)
        return await self._detached_exec(command, cwd=cwd, env=env, timeout_sec=timeout_sec, user=user)

    async def _detached_exec(self, command: str, *, cwd, env, timeout_sec, user) -> ExecResult:
        """Run a possibly hours-long command (codex exec) detached and poll for its exit code,
        instead of holding one exec stream open for hours (on HF sandboxes such streams were cut).
        Same user/cwd/env handling as Harbor's direct strategy."""
        from harbor.environments.definition import effective_exec_cwd

        user = self._resolve_user(user)
        if user is not None:
            u = f"$(getent passwd {user} | cut -d: -f1)" if isinstance(user, int) else shlex.quote(str(user))
            command = f"su {u} -s /bin/bash -c {shlex.quote(command)}"
        cwd = effective_exec_cwd(cwd, self.task_env_config.workdir, self._workdir)
        base = f"/tmp/.hf-exec-{uuid.uuid4().hex}"
        # Newlines around the command: a trailing heredoc terminator (Harbor's codex setup ends
        # with one) must stay alone on its line.
        wrapped = (f"(\n{command}\n) >{base}.out 2>{base}.err </dev/null; "
                   f"echo $? >{base}.rc.tmp; mv {base}.rc.tmp {base}.rc")
        start = await self._sdk_exec(
            f"setsid sh -c {shlex.quote(wrapped)} >/dev/null 2>&1 </dev/null & echo $!",
            cwd=cwd, env=env, timeout_sec=120)
        pid = (start.stdout or "").strip().splitlines()[-1:] or [""]
        self.logger.debug(f"detached exec {base} pid={pid} rc={start.return_code} err={(start.stderr or '')[-300:]}")
        loop = asyncio.get_running_loop()
        deadline = None if timeout_sec is None else loop.time() + timeout_sec
        last_ok = loop.time()
        while True:
            await asyncio.sleep(10)
            try:
                alive = f"kill -0 {pid[0]} 2>/dev/null || " if pid[0].isdigit() else ""
                res = await self._sdk_exec(
                    f"cat {base}.rc 2>/dev/null || {{ {alive}echo gone; }}", timeout_sec=60)
                last_ok = loop.time()
                out_rc = (res.stdout or "").strip()
                if out_rc == "gone":  # exited without writing an exit code (e.g. a shell syntax error)
                    await asyncio.sleep(2)
                    res = await self._sdk_exec(f"cat {base}.rc 2>/dev/null", timeout_sec=60)
                    out_rc = (res.stdout or "").strip() or "125"
                if out_rc:
                    rc = int(out_rc)
                    break
            except Exception as e:  # noqa: BLE001 - transient control-plane errors
                if loop.time() - last_ok > _POLL_FAIL_MAX_SEC:
                    raise RuntimeError(f"Sandbox unreachable while polling a detached command: {e}") from e
            if deadline is not None and loop.time() > deadline:
                if pid[0].isdigit():
                    await self._sdk_exec(f"kill -TERM -- -{pid[0]} 2>/dev/null; sleep 2; "
                                         f"kill -KILL -- -{pid[0]} 2>/dev/null", timeout_sec=30)
                rc = 124
                break
        out = await self._sdk_exec(f"cat {base}.out 2>/dev/null", timeout_sec=120)
        err = await self._sdk_exec(f"cat {base}.err 2>/dev/null; rm -f {base}.*", timeout_sec=120)
        return ExecResult(stdout=out.stdout, stderr=err.stdout, return_code=rc)
