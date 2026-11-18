"""Harbor environment backed by Hugging Face Jobs sandboxes.

Use with Harbor's custom-environment import path:

    harbor run ... --env harbor_hf.hf_jobs:HFJobsEnvironment

Each Harbor environment (agent or separate verifier) becomes one dedicated
``huggingface_hub.Sandbox`` (a Job running a small exec/file server).

There is no image build: the task's Dockerfile is *replayed* inside the sandbox.
The sandbox starts from the Dockerfile's ``FROM`` image and ``RUN``/``ENV``/
``ARG``/``WORKDIR``/``USER``/``COPY``/``ADD`` (local sources only) are applied in
order. Anything else (multi-stage builds, ``COPY --from``, remote ``ADD``,
``SHELL``, ...) raises, so a task is never silently built differently.

Network: HF sandboxes have no NET_ADMIN and cannot create network namespaces,
so ``no-network`` is enforced with Landlock (kernel >= 6.7, ABI >= 4): every
command is started under a ruleset that denies outbound TCP ``connect``. The
restriction is inherited by children and cannot be lifted, even by root.
Because terminus-2 starts its tmux shell during agent setup (a public phase), an
environment with *any* no-network phase is confined from the end of the build
onward, like ``docker build`` with network then ``docker run --network none``.
tmux is pre-installed during the build so agent setup needs no network.
Limits: UDP is not blocked (Landlock has no UDP control), and TCP to localhost
is blocked too. If Landlock is unavailable, ``start`` fails unless
``HF_JOBS_ALLOW_UNENFORCED_NETWORK=1`` is set.

Environment variables:
    HF_TOKEN                          token with job.write on the namespace
    HF_JOBS_NAMESPACE                 user or org to run and bill Jobs under
    HF_JOBS_FLAVOR                    force a flavor instead of sizing from the task
    HF_JOBS_IDLE_TIMEOUT              sandbox idle timeout (default "60m")
    HF_JOBS_ALLOW_UNENFORCED_NETWORK  "1" to run no-network tasks without confinement
"""

from __future__ import annotations

import asyncio
import json
import os
import shlex
import tempfile
import uuid
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath
from typing import override

from harbor.environments.base import BaseEnvironment, ExecResult
from harbor.environments.capabilities import (
    EnvironmentCapabilities,
    EnvironmentResourceCapabilities,
)
from harbor.environments.definition import require_agent_environment_definition
from harbor.environments.tar_transfer import (
    extract_dir_from_file,
    pack_dir_to_file,
    remote_pack_command,
    remote_unpack_command,
)
from harbor.models.task.config import EnvironmentConfig, NetworkMode, NetworkPolicy
from harbor.models.trial.paths import TrialPaths

from huggingface_hub import Sandbox

# (name, vCPU, RAM GB), cheapest first. From `hf jobs hardware`.
_CPU_FLAVORS = [
    ("cpu-basic", 2, 16),
    ("cpu-upgrade", 8, 32),
    ("cpu-xl", 16, 124),
    ("cpu-performance", 32, 256),
]

_CONFINE_PATH = "/opt/.hf-jobs-noconnect.py"
# Exec argv with outbound TCP connect denied (Landlock ABI >= 4). Exits 111 if unsupported.
_CONFINE_SCRIPT = r"""import ctypes, os, struct, sys
libc = ctypes.CDLL(None, use_errno=True)
abi = libc.syscall(444, None, 0, 1)  # landlock_create_ruleset(VERSION)
if abi < 4:
    sys.stderr.write(f"landlock ABI {abi} < 4\n"); sys.exit(111)
attr = ctypes.create_string_buffer(struct.pack("QQ", 0, 1 << 1))  # NET_CONNECT_TCP
fd = libc.syscall(444, attr, 16, 0)
if fd < 0 or libc.prctl(38, 1, 0, 0, 0) != 0 or libc.syscall(446, fd, 0) != 0:
    sys.stderr.write("landlock setup failed\n"); sys.exit(111)
os.close(fd)
os.execvp(sys.argv[1], sys.argv[1:])
"""
_NET_CHECK = (
    "python3 -c \"import socket;socket.create_connection(('pypi.org',443),timeout=8)\""
)


class DockerfileReplayError(ValueError):
    pass


@dataclass
class _Instr:
    op: str
    args: str


@dataclass
class _BuildState:
    env: dict[str, str] = field(default_factory=dict)
    args: dict[str, str] = field(default_factory=dict)
    workdir: str = "/"
    user: str | None = None


def _parse_dockerfile(text: str) -> list[_Instr]:
    """Split a Dockerfile into instructions (joins continuations, drops comments)."""
    instrs: list[_Instr] = []
    buf = ""
    for raw in text.splitlines():
        line = raw.rstrip()
        stripped = line.strip()
        if not buf and (not stripped or stripped.startswith("#")):
            continue
        if buf and stripped.startswith("#"):
            continue  # comment lines inside a continuation are ignored by Docker
        if line.endswith("\\"):
            buf += line[:-1] + " "
            continue
        buf += line
        op, _, rest = buf.strip().partition(" ")
        instrs.append(_Instr(op.upper(), rest.strip()))
        buf = ""
    if buf.strip():
        op, _, rest = buf.strip().partition(" ")
        instrs.append(_Instr(op.upper(), rest.strip()))
    return instrs


def _parse_kv(args: str) -> dict[str, str]:
    """Parse ENV/ARG ``k=v k2="v 2"`` or legacy ``ENV k v`` forms."""
    tokens = shlex.split(args)
    if tokens and "=" not in tokens[0]:
        return {tokens[0]: " ".join(tokens[1:])}
    out: dict[str, str] = {}
    for tok in tokens:
        k, _, v = tok.partition("=")
        out[k] = v
    return out


def _substitute(value: str, scope: dict[str, str]) -> str:
    for k, v in scope.items():
        value = value.replace("${" + k + "}", v).replace("$" + k, v)
    return value


class HFJobsEnvironment(BaseEnvironment):
    @classmethod
    @override
    def preflight(cls) -> None:
        from huggingface_hub import get_token

        if not get_token():
            raise SystemExit("HF Jobs environment needs HF_TOKEN (with job.write).")

    def __init__(
        self,
        environment_dir: Path,
        environment_name: str,
        session_id: str,
        trial_paths: TrialPaths,
        task_env_config: EnvironmentConfig,
        *args,
        **kwargs,
    ):
        super().__init__(
            environment_dir=environment_dir,
            environment_name=environment_name,
            session_id=session_id,
            trial_paths=trial_paths,
            task_env_config=task_env_config,
            **kwargs,
        )
        self._sandbox: Sandbox | None = None
        self._state = _BuildState()
        self._confined = False  # Landlock active for every exec from now on
        self._landlock_ok = False
        policies = [self.network_policy, *self._phase_network_policies]
        self._needs_confinement = any(
            p.network_mode == NetworkMode.NO_NETWORK for p in policies
        )

    # ------------------------------------------------------------------ meta

    @staticmethod
    @override
    def type() -> str:  # custom environments are loaded by import path
        return "hf-jobs"

    @classmethod
    @override
    def resource_capabilities(cls) -> EnvironmentResourceCapabilities:
        # Flavors are fixed machine sizes: a request picks one at least that big.
        return EnvironmentResourceCapabilities(cpu_request=True, memory_request=True)

    @property
    @override
    def capabilities(self) -> EnvironmentCapabilities:
        return EnvironmentCapabilities(disable_internet=True, dynamic_network_policy=True)

    @property
    def _dockerfile(self) -> Path:
        return self.environment_dir / "Dockerfile"

    @override
    def _validate_definition(self):
        require_agent_environment_definition(
            self.environment_dir, docker_image=self.task_env_config.docker_image
        )

    def _flavor(self) -> str:
        if forced := os.environ.get("HF_JOBS_FLAVOR"):
            return forced
        cpus = self._effective_cpus or 1
        mem_gb = (self._effective_memory_mb or 1024) / 1024
        for name, vcpu, ram in _CPU_FLAVORS:
            if vcpu >= cpus and ram >= mem_gb:
                return name
        raise ValueError(f"No HF Jobs CPU flavor has {cpus} vCPU and {mem_gb:.0f} GB")

    # ------------------------------------------------------------- lifecycle

    @override
    async def start(self, force_build: bool):
        if self.task_env_config.docker_image and not self._dockerfile.exists():
            instrs = [_Instr("FROM", self.task_env_config.docker_image)]
        else:
            instrs = _parse_dockerfile(self._dockerfile.read_text())
        froms = [i for i in instrs if i.op == "FROM"]
        if len(froms) != 1 or instrs[0].op not in ("FROM", "ARG"):
            raise DockerfileReplayError("Only single-stage Dockerfiles are supported")

        pre_from_args: dict[str, str] = {}
        for ins in instrs:
            if ins.op == "FROM":
                break
            pre_from_args.update(_parse_kv(ins.args))
        image = _substitute(froms[0].args.split()[0], pre_from_args)

        flavor = self._flavor()
        namespace = os.environ.get("HF_JOBS_NAMESPACE")
        self.logger.info(f"Creating HF sandbox image={image} flavor={flavor} ns={namespace}")
        self._sandbox = await asyncio.to_thread(
            Sandbox.create,
            image=image,
            flavor=flavor,
            namespace=namespace,
            idle_timeout=os.environ.get("HF_JOBS_IDLE_TIMEOUT", "60m"),
            labels={
                "harbor-session": self.session_id[:63],
                "harbor-env": self.environment_name[:63].replace("/", "_"),
            },
            start_timeout=600.0,
        )
        self.logger.info(f"HF sandbox ready: {self._sandbox.id}")

        await self._replay(instrs[instrs.index(froms[0]) + 1 :])
        await self._setup_network_control()
        await self.ensure_dirs(self._mount_targets(writable_only=True))
        await self._upload_environment_dir_after_start()

    @override
    async def stop(self, delete: bool):
        if self._sandbox is None:
            return
        try:
            await asyncio.to_thread(self._sandbox.kill)
        except Exception as e:  # never mask the trial's own outcome
            self.logger.error(f"Error killing HF sandbox {self._sandbox.id}: {e}")
        finally:
            self._sandbox = None

    # -------------------------------------------------------- Dockerfile replay

    async def _build_run(self, command: str) -> None:
        res = await self._raw_exec(
            command, cwd=self._state.workdir, env=self._state.env | self._state.args,
            user=self._state.user, timeout_sec=self.task_env_config.build_timeout_sec,
        )
        if res.return_code != 0:
            raise DockerfileReplayError(
                f"RUN failed ({res.return_code}): {command}\n{(res.stdout or '')[-2000:]}"
                f"\n{(res.stderr or '')[-2000:]}"
            )

    async def _replay(self, instrs: list[_Instr]) -> None:
        st = self._state
        for ins in instrs:
            scope = st.args | st.env
            if ins.op in ("ENV", "ARG"):
                kv = {k: _substitute(v, scope) for k, v in _parse_kv(ins.args).items()}
                (st.env if ins.op == "ENV" else st.args).update(kv)
            elif ins.op == "WORKDIR":
                wd = str(PurePosixPath(st.workdir) / _substitute(ins.args, scope))
                # Create it from "/" before switching: the new dir is not a valid cwd yet.
                res = await self._raw_exec(f"mkdir -p {shlex.quote(wd)}", cwd="/", user="root")
                if res.return_code != 0:
                    raise DockerfileReplayError(f"WORKDIR {wd} failed: {res.stderr}")
                st.workdir = wd
            elif ins.op == "USER":
                st.user = _substitute(ins.args, scope).split(":")[0]
            elif ins.op == "RUN":
                body = ins.args
                if body.startswith("["):
                    body = shlex.join(json.loads(body))
                if body.startswith("--"):
                    raise DockerfileReplayError(f"RUN flags not supported: {body[:60]}")
                await self._build_run(_substitute(body, st.args) if st.args else body)
            elif ins.op in ("COPY", "ADD"):
                await self._replay_copy(ins)
            elif ins.op in ("LABEL", "EXPOSE", "CMD", "ENTRYPOINT", "HEALTHCHECK",
                            "STOPSIGNAL", "VOLUME", "MAINTAINER"):
                continue  # no effect on a sandbox driven through exec
            else:
                raise DockerfileReplayError(f"Unsupported Dockerfile instruction {ins.op}")
        self.logger.info("Dockerfile replay finished")

    async def _replay_copy(self, ins: _Instr) -> None:
        tokens = shlex.split(ins.args) if not ins.args.startswith("[") else json.loads(ins.args)
        chown = None
        while tokens and tokens[0].startswith("--"):
            flag = tokens.pop(0)
            if flag.startswith("--chown="):
                chown = flag.split("=", 1)[1]
            elif flag.startswith("--chmod=") or flag == "--link":
                continue
            else:
                raise DockerfileReplayError(f"{ins.op} flag not supported: {flag}")
        *srcs, dest = [_substitute(t, self._state.args | self._state.env) for t in tokens]
        if not PurePosixPath(dest).is_absolute():
            dest = str(PurePosixPath(self._state.workdir) / dest)
        multi = len(srcs) > 1 or dest.endswith("/")
        for src in srcs:
            if "://" in src:
                raise DockerfileReplayError(f"Remote {ins.op} not supported: {src}")
            local = (self.environment_dir / src).resolve()
            if not local.is_relative_to(self.environment_dir.resolve()):
                raise DockerfileReplayError(f"{ins.op} source outside context: {src}")
            if local.is_dir():
                target = dest
                await self.upload_dir(local, target)
            else:
                target = str(PurePosixPath(dest) / local.name) if multi else dest
                await self._build_run(f"mkdir -p {shlex.quote(str(PurePosixPath(target).parent))}")
                await self.upload_file(local, target)
            if chown:
                await self._build_run(f"chown -R {shlex.quote(chown)} {shlex.quote(target)}")

    # ---------------------------------------------------------------- network

    async def _setup_network_control(self) -> None:
        if not self._needs_confinement:
            return
        # Agent setup runs in a public phase but its tmux shell must be confined,
        # so install tmux now, while the build still has network.
        await self._raw_exec(
            "command -v tmux >/dev/null 2>&1 || "
            "(command -v apt-get >/dev/null && apt-get update -qq && "
            "DEBIAN_FRONTEND=noninteractive apt-get install -y -qq --no-install-recommends tmux "
            "&& rm -rf /var/lib/apt/lists/*) || "
            "(command -v apk >/dev/null && apk add -q tmux)",
            user="root", timeout_sec=900,
        )
        sbx = self._require()
        await asyncio.to_thread(sbx.files.write, _CONFINE_PATH, _CONFINE_SCRIPT)
        self._confined = True
        check = await self._raw_exec(_NET_CHECK, user="root", timeout_sec=60)
        if check.return_code == 0 or "Permission denied" not in (check.stderr or ""):
            self._confined = False
            msg = (
                "Landlock network confinement is not working in this HF sandbox, so "
                f"network_mode='no-network' cannot be enforced ({(check.stderr or '')[-300:]})"
            )
            if os.environ.get("HF_JOBS_ALLOW_UNENFORCED_NETWORK") == "1":
                self.logger.warning(msg + " (continuing: HF_JOBS_ALLOW_UNENFORCED_NETWORK=1)")
                return
            raise RuntimeError(msg + ". Set HF_JOBS_ALLOW_UNENFORCED_NETWORK=1 to run anyway.")
        self.logger.info("Landlock confinement active: outbound TCP denied")

    @override
    async def _apply_network_policy(self, network_policy: NetworkPolicy) -> None:
        if network_policy.network_mode == NetworkMode.ALLOWLIST:
            raise ValueError("HF Jobs environment does not support network allowlists")
        if self._confined and network_policy.network_mode == NetworkMode.PUBLIC:
            # Landlock cannot be lifted from running processes; staying stricter
            # than requested is safe for the phases that follow (collection).
            self.logger.info("Public phase requested; environment stays confined")

    # ------------------------------------------------------------------- exec

    def _require(self) -> Sandbox:
        if self._sandbox is None:
            raise RuntimeError("Sandbox not found. Please start the environment first.")
        return self._sandbox

    async def _raw_exec(
        self,
        command: str,
        *,
        cwd: str | None = None,
        env: dict[str, str] | None = None,
        user: str | int | None = None,
        timeout_sec: float | None = None,
    ) -> ExecResult:
        sbx = self._require()
        if user is not None and str(user) not in ("root", "0"):
            command = f"exec runuser -u {shlex.quote(str(user))} -- sh -c {shlex.quote(command)}"
        if self._confined:
            command = f"exec python3 {_CONFINE_PATH} sh -c {shlex.quote(command)}"
        res = await asyncio.to_thread(
            sbx.run, command, shell=True, cwd=cwd, env=env or None,
            timeout=timeout_sec, check=False,
        )
        return ExecResult(stdout=res.stdout, stderr=res.stderr, return_code=res.exit_code)

    @override
    async def exec(
        self,
        command: str,
        cwd: str | None = None,
        env: dict[str, str] | None = None,
        timeout_sec: int | None = None,
        user: str | int | None = None,
    ) -> ExecResult:
        user = self._resolve_user(user)
        if user is None:
            user = self._state.user
        merged = self._state.env | (self._merge_env(env) or {})
        workdir = cwd or self.task_env_config.workdir or self._state.workdir
        return await self._raw_exec(
            command, cwd=workdir, env=merged, user=user, timeout_sec=timeout_sec
        )

    # ------------------------------------------------------------------ files

    @override
    async def upload_file(self, source_path: Path | str, target_path: str):
        sbx = self._require()
        await self._raw_exec(f"mkdir -p {shlex.quote(str(PurePosixPath(target_path).parent))}")
        await asyncio.to_thread(sbx.files.upload, str(source_path), target_path)

    @override
    async def upload_dir(self, source_dir: Path | str, target_dir: str):
        sbx = self._require()
        remote = f"/tmp/.harbor-up-{uuid.uuid4().hex}.tar.gz"
        with tempfile.TemporaryDirectory() as tmp:
            archive = Path(tmp) / "up.tar.gz"
            await asyncio.to_thread(pack_dir_to_file, source_dir, archive)
            await asyncio.to_thread(sbx.files.upload, str(archive), remote)
        res = await self._raw_exec(f"{remote_unpack_command(remote, target_dir)}; rm -f {remote}")
        if res.return_code != 0:
            raise RuntimeError(f"Unpacking into {target_dir} failed: {res.stderr}")

    @override
    async def download_file(self, source_path: str, target_path: Path | str):
        sbx = self._require()
        Path(target_path).parent.mkdir(parents=True, exist_ok=True)
        await asyncio.to_thread(sbx.files.download, source_path, str(target_path))

    @override
    async def download_dir(self, source_dir: str, target_dir: Path | str):
        sbx = self._require()
        remote = f"/tmp/.harbor-down-{uuid.uuid4().hex}.tar.gz"
        res = await self._raw_exec(remote_pack_command(source_dir, remote))
        if res.return_code != 0:
            raise RuntimeError(f"Packing {source_dir} failed: {res.stderr}")
        try:
            with tempfile.TemporaryDirectory() as tmp:
                archive = Path(tmp) / "down.tar.gz"
                await asyncio.to_thread(sbx.files.download, remote, str(archive))
                Path(target_dir).mkdir(parents=True, exist_ok=True)
                await asyncio.to_thread(extract_dir_from_file, archive, target_dir)
        finally:
            await self._raw_exec(f"rm -f {remote}")
