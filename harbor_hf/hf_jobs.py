"""Harbor environment backed by Hugging Face Jobs sandboxes.

Use with Harbor's custom-environment import path:

    harbor run ... --env harbor_hf.hf_jobs:HFJobsEnvironment

Each Harbor environment (agent or separate verifier) becomes one dedicated
``huggingface_hub.Sandbox`` (a Job running a small exec/file server).

There is no image build: the task's Dockerfile is *replayed* inside the sandbox.
The sandbox starts from the Dockerfile's ``FROM`` image and ``RUN``/``ENV``/
``ARG``/``WORKDIR``/``USER``/``COPY``/``ADD`` (local sources only) are applied in
order. ``COPY --from=<image>`` (e.g. the ``uv`` binary from ghcr.io/astral-sh/uv)
is served by pulling those paths from the registry on the orchestrator
(``harbor_hf.image_files``) and uploading them; ``SHELL`` changes how later ``RUN``s
are invoked. Anything else (multi-stage builds, ``COPY --from=<stage>``, remote
``ADD``, ``RUN --mount``, ...) raises, so a task is never silently built differently.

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

Prebuilt images: a Dockerfile that can't be replayed (multi-stage) runs from a
prebuilt image when ``HF_JOBS_IMAGE_TEMPLATE`` is set, e.g.
``cr.hf.co/huggingface/ple-world-{task}:e0c21fa`` (``{task}`` = the task dir name;
see scripts/build_world_image.sh). Only the final stage's WORKDIR/USER are applied
(the image carries its own ENV). A ``verifier_image = "task"`` grader uses the same
image plus tests/ at /tests. Private ``cr.hf.co`` images (Jobs can't pull them) are
applied as layers on the public base image inside the sandbox (harbor_hf/registry.py).

Service tasks ("worlds"): a task with an [environment.healthcheck] starts services
inside the sandbox (PLE: MCP gateway on 8000, MCP servers, web apps, databases).
Docker's ``--network none`` still lets processes reach each other on loopback; with
Landlock that becomes a TCP port allowlist: the ports from the Dockerfile's EXPOSE,
the task's loopback MCP server URLs, environment/tools/{mcp,webapps}.json and
HF_JOBS_SERVICE_PORTS (the apps' internal ports: databases, app servers). Services
(started by the healthcheck) and the agent run under the same confinement, so the
agent reaches the services, and nothing reaches other hosts except on those ports.

Environment variables:
    HF_TOKEN                          token with job.write on the namespace
    HF_JOBS_NAMESPACE                 user or org to run and bill Jobs under
    HF_JOBS_FLAVOR                    force a flavor instead of sizing from the task
    HF_JOBS_IDLE_TIMEOUT              sandbox idle timeout (default "60m")
    HF_JOBS_ALLOW_UNENFORCED_NETWORK  "1" to run no-network tasks without confinement
    HF_JOBS_IMAGE_TEMPLATE            prebuilt image for non-replayable Dockerfiles ({task})
    HF_JOBS_SERVICE_PORTS             extra loopback TCP ports allowed for service tasks
    HF_JOBS_START_TIMEOUT             seconds to wait for a sandbox to start (default 600;
                                      1800 for prebuilt images, which can be large)
"""

from __future__ import annotations

import asyncio
import glob
import json
import os
import re
import shlex
import tempfile
import tomllib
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

from harbor_hf.image_files import fetch_image_paths, is_image_ref

from huggingface_hub import Sandbox

from harbor_hf import registry

# (name, vCPU, RAM GB), cheapest first. From `hf jobs hardware`.
_CPU_FLAVORS = [
    ("cpu-basic", 2, 16),
    ("cpu-upgrade", 8, 32),
    ("cpu-xl", 16, 124),
    ("cpu-performance", 32, 256),
]

_CONFINE_PATH = "/opt/.hf-jobs-noconnect.py"
# Exec argv with outbound TCP connect denied (Landlock ABI >= 4), except to the TCP ports
# given as `--ports=p1,p2` (Landlock filters by port, not by address). Exits 111 if unsupported.
_CONFINE_SCRIPT = r"""import ctypes, os, struct, sys
libc = ctypes.CDLL(None, use_errno=True)
args = sys.argv[1:]
ports = []
if args and args[0].startswith("--ports="):
    ports = [int(p) for p in args.pop(0).split("=", 1)[1].split(",") if p]
abi = libc.syscall(444, None, 0, 1)  # landlock_create_ruleset(VERSION)
if abi < 4:
    sys.stderr.write(f"landlock ABI {abi} < 4\n"); sys.exit(111)
CONNECT_TCP = 1 << 1
attr = ctypes.create_string_buffer(struct.pack("QQ", 0, CONNECT_TCP))
fd = libc.syscall(444, attr, 16, 0)
if fd < 0:
    sys.stderr.write("landlock create failed\n"); sys.exit(111)
for p in ports:  # landlock_add_rule(fd, LANDLOCK_RULE_NET_PORT, {allowed_access, port})
    rule = ctypes.create_string_buffer(struct.pack("QQ", CONNECT_TCP, p))
    if libc.syscall(445, fd, 2, rule, 0) != 0:
        sys.stderr.write(f"landlock rule for port {p} failed\n"); sys.exit(111)
if libc.prctl(38, 1, 0, 0, 0) != 0 or libc.syscall(446, fd, 0) != 0:
    sys.stderr.write("landlock setup failed\n"); sys.exit(111)
os.close(fd)
os.execvp(args[0], args)
"""
# Commands that may run longer than this are run detached and polled (see _detached_exec).
_STREAM_EXEC_MAX_SEC = 300

_NET_CHECK = (
    "python3 -c \"import socket;socket.create_connection(('pypi.org',443),timeout=8)\""
)

# Allowlist mode: an HTTPS CONNECT proxy on loopback, started outside Landlock, forwards
# only to the allowed hosts; confined processes may connect only to its port (plus the
# loopback service ports in HF_JOBS_LOOPBACK_PORTS, e.g. PLE's judge relay on 8765).
_PROXY_PORT = 18443
_PROXY_PATH = "/opt/.hf-jobs-proxy.py"
_PROXY_SCRIPT = r"""import asyncio, sys
ALLOWED = set(h.lower() for h in sys.argv[2].split(",") if h)
async def pipe(r, w):
    try:
        while data := await r.read(65536):
            w.write(data); await w.drain()
    except Exception:
        pass
    finally:
        w.close()
async def handle(r, w):
    try:
        line = (await r.readline()).decode("latin-1").split()
        while (await r.readline()) not in (b"\r\n", b"\n", b""):
            pass
        host, _, port = (line[1] if len(line) > 1 else "").rpartition(":")
        if len(line) < 2 or line[0] != "CONNECT" or host.lower() not in ALLOWED or port != "443":
            w.write(b"HTTP/1.1 403 Forbidden\r\n\r\n"); await w.drain(); w.close(); return
        ur, uw = await asyncio.open_connection(host, 443)
        w.write(b"HTTP/1.1 200 Connection established\r\n\r\n"); await w.drain()
        await asyncio.gather(pipe(r, uw), pipe(ur, w))
    except Exception:
        w.close()
async def main():
    srv = await asyncio.start_server(handle, "127.0.0.1", int(sys.argv[1]))
    async with srv:
        await srv.serve_forever()
asyncio.run(main())
"""


def _proxy_check(host: str, expect_ok: bool) -> str:
    """Shell command: CONNECT to host:443 through the proxy; exit 0 iff the outcome matches."""
    return (
        "python3 -c \"import socket,sys;s=socket.create_connection(('127.0.0.1',"
        f"{_PROXY_PORT}),timeout=10);s.sendall(b'CONNECT {host}:443 HTTP/1.1\\r\\n\\r\\n');"
        "ok=b' 200 ' in s.recv(200);"
        f"sys.exit(0 if ok=={expect_ok} else 1)\""
    )


# Model relay for agents that call the model from inside the sandbox (codex): a loopback
# HTTP server started *before* confinement, so it alone can reach the model host. It holds
# the token (read from a file it deletes; the process is non-dumpable, and Landlock already
# forbids confined processes to ptrace it), forwards only /v1/* to the one upstream host,
# adds auth + X-HF-Bill-To, pins the model id, and serves the Responses API on top of the
# router's Chat Completions (harbor_hf/relay.py). The agent gets a dummy key.
_RELAY_PORT = 18444
_RELAY_PATH = "/opt/.hf-jobs-relay.py"
_RELAY_TOKEN_PATH = "/root/.hf-jobs-relay-token"
_RELAY_SCRIPT = (Path(__file__).parent / "relay.py").read_text()  # stdlib only
# Installs an agent CLI while the sandbox still has network (agent setup runs confined).
# {version} is substituted. Node from nodejs.org (the task images have python3, not node).
_PREINSTALL = {
    "codex": r"""set -e
# Private Node in /opt/hf-codex-node: world images run their own apps on the system Node.
N=/opt/hf-codex-node
python3 -c "import urllib.request;urllib.request.urlretrieve('https://nodejs.org/dist/v22.21.1/node-v22.21.1-linux-x64.tar.gz','/tmp/node.tgz')"
mkdir -p $N && tar -xzf /tmp/node.tgz -C $N --strip-components=1 && rm -f /tmp/node.tgz
PATH=$N/bin:$PATH $N/bin/npm install -g --prefix $N --no-fund --no-audit @openai/codex@{version} \
  >/tmp/.codex-install.log 2>&1 || { tail -20 /tmp/.codex-install.log; exit 1; }
JS=$(readlink -f $N/bin/codex)
# Launcher on PATH that uses the private Node. For `codex exec` with OPENAI_BASE_URL (the
# relay), register it as a custom provider: as the built-in "openai" provider codex uses
# OpenAI-only server-side compaction ("remote compaction v2 expected exactly one compaction
# output item") and WebSockets; a custom Responses provider compacts locally over HTTP.
cat > /usr/local/bin/codex <<SH
#!/bin/sh
if [ "\$1" = exec ] && [ -n "\$OPENAI_BASE_URL" ]; then
  shift
  exec $N/bin/node $JS exec -c model_provider=hfrelay \\
    -c "model_providers.hfrelay={name=\\"hf-relay\\",base_url=\\"\$OPENAI_BASE_URL\\",env_key=\\"OPENAI_API_KEY\\",wire_api=\\"responses\\"}" "\$@"
fi
exec $N/bin/node $JS "\$@"
SH
chmod 755 /usr/local/bin/codex; chmod -R a+rX $N
# codex provides apply_patch as a PATH alias of its native binary (argv[0] dispatch), but
# refuses to create aliases when CODEX_HOME is under /tmp (where Harbor puts it).
BIN=$(find $N/lib/node_modules/@openai -type f -name codex -perm -u+x 2>/dev/null | grep -v '/bin/codex.js' | head -1)
[ -n "$BIN" ] && ln -sf "$BIN" /usr/local/bin/apply_patch && ln -sf "$BIN" /usr/local/bin/applypatch
codex --version; printf '*** Begin Patch\n*** Add File: /tmp/.ap-test\n+ok\n*** End Patch\n' | apply_patch >/dev/null 2>&1 \
  && grep -qx ok /tmp/.ap-test && echo "apply_patch ok ($BIN)"; rm -f /tmp/.ap-test
""",
}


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
    shell: list[str] | None = None  # SHELL ["/bin/bash", "-o", "pipefail", "-c"]
    # The base image's own environment: only for substituting e.g. $PATH in
    # `ENV PATH=/opt/venv/bin:$PATH` (the sandbox's processes inherit it already).
    image_env: dict[str, str] = field(default_factory=dict)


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
    """Docker-style ``$VAR``, ``${VAR}``, ``${VAR:-default}``, ``${VAR:+alt}``; unknown stay."""
    def sub(m: re.Match) -> str:
        name = m.group(1) or m.group(4)
        op, word = m.group(2), m.group(3)
        val = scope.get(name)
        if op == ":-":
            return val if val else _substitute(word, scope)
        if op == ":+":
            return _substitute(word, scope) if val else ""
        return val if val is not None else m.group(0)
    return re.sub(r"\$\{(\w+)(?:(:[-+])([^}]*))?\}|\$(\w+)", sub, value)


def _stages(instrs: list[_Instr]) -> list[tuple[str, str | None, list[_Instr]]]:
    """Split into stages: (base image or parent stage, stage name, instructions)."""
    stages: list[tuple[str, str | None, list[_Instr]]] = []
    for ins in instrs:
        if ins.op == "FROM":
            toks = [t for t in ins.args.split() if not t.startswith("--")]
            name = toks[2].lower() if len(toks) >= 3 and toks[1].upper() == "AS" else None
            stages.append((toks[0], name, []))
        elif stages:
            stages[-1][2].append(ins)
    return stages


def _final_stage_chain(instrs: list[_Instr]) -> list[_Instr]:
    """Instructions of the final stage and the stages it is built FROM, root first."""
    stages = _stages(instrs)
    by_name = {name: (base, body) for base, name, body in stages if name}
    base, _, body = stages[-1]
    chain = [body]
    seen: set[str] = set()
    while base.lower() in by_name and base.lower() not in seen:
        seen.add(base.lower())
        base, body = by_name[base.lower()]
        chain.append(body)
    return [i for body in reversed(chain) for i in body]


def _final_base_image(instrs: list[_Instr]) -> str:
    """The external image the final stage is ultimately built FROM."""
    stages = _stages(instrs)
    by_name = {name: base for base, name, _ in stages if name}
    base = stages[-1][0]
    seen: set[str] = set()
    while base.lower() in by_name and base.lower() not in seen:
        seen.add(base.lower())
        base = by_name[base.lower()]
    return base


def _url_port(url: str | None) -> int | None:
    m = re.match(r"^\w+://(127\.0\.0\.1|localhost|\[::1\])(?::(\d+))?", url or "")
    if not m:
        return None
    return int(m.group(2)) if m.group(2) else (443 if url.startswith("https") else 80)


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
        self._sandbox_is_root = True  # set from `id -u` once the sandbox runs
        self._state = _BuildState()
        self._confined = False  # Landlock active for every exec from now on
        self._allowed_ports: list[int] = []
        policies = [self.network_policy, *self._phase_network_policies]
        # The strictest policy any phase needs decides the confinement for the whole
        # environment (Landlock cannot be relaxed or tightened for running processes).
        if any(p.network_mode == NetworkMode.NO_NETWORK for p in policies):
            self._net_mode = "no-network"
            self._allowed_hosts: list[str] = []
        elif any(p.network_mode == NetworkMode.ALLOWLIST for p in policies):
            self._net_mode = "allowlist"
            self._allowed_hosts = sorted({
                h for p in policies if p.network_mode == NetworkMode.ALLOWLIST
                for h in p.allowed_hosts
            })
        else:
            self._net_mode = "public"
            self._allowed_hosts = []
        self._needs_confinement = self._net_mode != "public"
        # Agent env only (the verifier env is built from tests/, not environment/).
        self._is_agent_env = self.environment_dir.name == "environment"
        relay = os.environ.get("HF_JOBS_MODEL_RELAY", "") if self._is_agent_env else ""
        # "host|model|bill_to", e.g. "router.huggingface.co|zai-org/GLM-5.3-Flash:fireworks-ai|huggingface"
        self._relay = relay.split("|") if relay else None
        self._preinstall = os.environ.get("HF_JOBS_AGENT_PREINSTALL", "") if self._is_agent_env else ""
        self._prebuilt: str | None = None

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
        return EnvironmentCapabilities(
            disable_internet=True,
            network_allowlist=True,
            network_allowlist_hostnames=True,
            dynamic_network_policy=True,
        )

    @staticmethod
    def _task_image_context(environment_dir: Path) -> Path | None:
        """For a `verifier_image = "task"` grader: the task's environment/ to build from.

        Harbor hands the verifier environment the task's tests/ dir. When that has no
        Dockerfile and the task declares `verifier_image = "task"`, the grader image is
        the task's own image plus tests/ at /tests (as the PLE kit builds it:
        `FROM <task image>` + `COPY . /tests`).
        """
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

    @property
    def _build_context(self) -> Path:
        return self._task_image_context(self.environment_dir) or self.environment_dir

    @property
    def _dockerfile(self) -> Path:
        return self._build_context / "Dockerfile"

    @override
    def _validate_definition(self):
        if self._task_image_context(self.environment_dir) is not None:
            return
        require_agent_environment_definition(
            self.environment_dir, docker_image=self.task_env_config.docker_image
        )

    @property
    def _task_name(self) -> str:
        # Both the agent env (environment/) and the verifier env (tests/) sit in the task dir.
        return self.environment_dir.resolve().parent.name

    def _service_ports(self) -> list[int]:
        """Loopback ports the task's services use (only for tasks with a healthcheck)."""
        if self.task_env_config.healthcheck is None:
            return []
        ports: set[int] = set()
        if self._dockerfile.exists():
            for ins in _parse_dockerfile(self._dockerfile.read_text()):
                if ins.op == "EXPOSE":
                    ports |= {int(p.split("/")[0]) for p in ins.args.split()
                              if p.split("/")[0].isdigit()}
        for srv in self.task_env_config.mcp_servers:
            if (p := _url_port(srv.url)) is not None:
                ports.add(p)
        tools = self._build_context / "tools"
        try:
            for srv in json.loads((tools / "mcp.json").read_text()).get("mcpServers", {}).values():
                if (p := _url_port(srv.get("url"))) is not None:
                    ports.add(p)
        except (OSError, ValueError, AttributeError):
            pass
        try:
            for app in json.loads((tools / "webapps.json").read_text()).get("web_apps", []):
                ports.add(int(app["port"]))
        except (OSError, ValueError, KeyError, TypeError):
            pass
        extra = os.environ.get("HF_JOBS_SERVICE_PORTS", "")
        for part in extra.split(","):
            if "-" in part:
                lo, hi = part.split("-")
                ports |= set(range(int(lo), int(hi) + 1))
            elif part.strip():
                ports.add(int(part))
        return sorted(ports)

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
            template = os.environ.get("HF_JOBS_IMAGE_TEMPLATE")
            if not template or not froms:
                raise DockerfileReplayError(
                    "Only single-stage Dockerfiles are supported (or set HF_JOBS_IMAGE_TEMPLATE "
                    "to run from a prebuilt image)"
                )
            self._prebuilt = template.replace("{task}", self._task_name)
            image = self._prebuilt
            if registry.is_private_hf_image(image):
                # Jobs can't pull private cr.hf.co images: start from the public base and
                # apply the build layers inside the sandbox (see harbor_hf/registry.py).
                image = _final_base_image(instrs)
        else:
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
                # Otherwise derived from the image ref, which with a pinned digest
                # exceeds the 100-character limit on job names.
                "name": f"harbor-{self.environment_name}"[:100],
                "harbor-session": self.session_id[:63],
                "harbor-env": self.environment_name[:63].replace("/", "_"),
            },
            start_timeout=float(os.environ.get(
                "HF_JOBS_START_TIMEOUT", 1800 if self._prebuilt else 600)),
        )
        self.logger.info(f"HF sandbox ready: {self._sandbox.id}")

        await self._load_image_env()
        uid = await self._raw_exec("id -u")
        self._sandbox_is_root = (uid.stdout or "").strip() == "0"
        if self._prebuilt and registry.is_private_hf_image(self._prebuilt):
            # Plan (incl. the short-lived pull token) only now: sandbox start can queue.
            # Retries get a fresh token (e.g. after a 401) and restart the stream: under load
            # (dozens of sandboxes pulling multi-GB layers) a CDN stream sometimes breaks off.
            attempts = 4
            for attempt in range(1, attempts + 1):
                layer_plan = await asyncio.to_thread(registry.plan, self._prebuilt, image)
                try:
                    log = await asyncio.to_thread(
                        registry.materialize, self._sandbox, layer_plan,
                        self.task_env_config.build_timeout_sec)
                    break
                except RuntimeError as e:
                    if attempt == attempts:
                        raise
                    self.logger.warning(f"Layer apply attempt {attempt} failed, retrying: {str(e)[-300:]}")
                    await asyncio.sleep(15 * attempt)
            self._state.env.update(layer_plan["env"])
            self._state.workdir = layer_plan["workdir"]
            self._state.user = layer_plan["user"]
            self.logger.info(f"Prebuilt image {self._prebuilt} applied on {image}: {log.strip()}")
        elif self._prebuilt:
            # The image is the built Dockerfile; only exec defaults are not in our hands.
            for ins in _final_stage_chain(instrs):
                if ins.op == "WORKDIR":
                    self._state.workdir = str(PurePosixPath(self._state.workdir) / ins.args)
                elif ins.op == "USER":
                    self._state.user = ins.args.split(":")[0]
            self.logger.info(f"Prebuilt image {image}: Dockerfile not replayed")
        else:
            await self._replay(instrs[instrs.index(froms[0]) + 1 :])
        if self._task_image_context(self.environment_dir) is not None:
            # Grader image = task image + tests/ (COPY . /tests).
            await self.upload_dir(self.environment_dir, "/tests")
            self.logger.info("Task-image grader: task image ready, tests/ copied to /tests")
        await self._preinstall_agent()
        await self._start_model_relay()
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

    async def _build_run(self, command: str, user: str | None = None) -> None:
        # Sandboxes can't chown to arbitrary uids (Docker builds can), so `tar -x` as
        # root fails on archives with foreign owners; extract as the current user.
        build_env = {"TAR_OPTIONS": "--no-same-owner"} | self._state.env | self._state.args
        res = await self._raw_exec(
            command, cwd=self._state.workdir, env=build_env,
            user=user or self._state.user, timeout_sec=self.task_env_config.build_timeout_sec,
        )
        if res.return_code != 0:
            raise DockerfileReplayError(
                f"RUN failed ({res.return_code}): {command}\n{(res.stdout or '')[-2000:]}"
                f"\n{(res.stderr or '')[-2000:]}"
            )

    async def _load_image_env(self) -> None:
        res = await self._raw_exec("cat /proc/self/environ | tr '\\000' '\\n'", user="root")
        if res.return_code != 0:
            raise DockerfileReplayError(f"Could not read the image environment: {res.stderr}")
        for line in (res.stdout or "").splitlines():
            k, sep, v = line.partition("=")
            if sep and re.fullmatch(r"\w+", k):
                self._state.image_env[k] = v

    async def _replay(self, instrs: list[_Instr]) -> None:
        st = self._state
        for ins in instrs:
            scope = st.image_env | st.args | st.env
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
                if st.user in ("root", "0") and not self._sandbox_is_root:
                    raise DockerfileReplayError(
                        "USER root, but the image runs as a non-root user and HF sandboxes "
                        "cannot switch to root"
                    )
            elif ins.op == "RUN":
                body = ins.args
                if body.startswith("["):
                    body = shlex.join(json.loads(body))
                if body.startswith("--"):
                    raise DockerfileReplayError(f"RUN flags not supported: {body[:60]}")
                body = _substitute(body, st.args) if st.args else body
                if st.shell:
                    body = shlex.join([*st.shell, body])
                await self._build_run(body)
            elif ins.op == "SHELL":
                st.shell = json.loads(ins.args)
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
        chown = chmod = None
        from_image = None
        while tokens and tokens[0].startswith("--"):
            flag = tokens.pop(0)
            if flag.startswith("--chown="):
                chown = flag.split("=", 1)[1]
            elif flag.startswith("--from=") and ins.op == "COPY":
                from_image = _substitute(flag.split("=", 1)[1], self._state.args)
                if not is_image_ref(from_image):
                    raise DockerfileReplayError(f"COPY --from a build stage: {from_image}")
            elif flag.startswith("--chmod="):
                chmod = flag.split("=", 1)[1]
            elif flag == "--link":
                continue
            else:
                raise DockerfileReplayError(f"{ins.op} flag not supported: {flag}")
        st = self._state
        *srcs, dest = [_substitute(t, st.image_env | st.args | st.env) for t in tokens]
        dest_is_dir = dest.endswith("/") or dest in (".", "..") or dest.endswith(("/.", "/.."))
        if not PurePosixPath(dest).is_absolute():
            dest = str(PurePosixPath(self._state.workdir) / dest)
        if dest_is_dir and not dest.endswith("/"):
            dest += "/"  # PurePosixPath drops a trailing "." ("COPY build.sbt ." -> /app/)
        context = self._build_context.resolve()
        if not from_image and any(c in s for s in srcs for c in "*?["):
            expanded = []
            for src in srcs:
                matches = sorted(glob.glob(src, root_dir=context)) if any(c in src for c in "*?[") else [src]
                if not matches:
                    raise DockerfileReplayError(f"{ins.op} pattern matched nothing: {src}")
                expanded += matches
            srcs = expanded
            dest = dest if dest.endswith("/") else dest + "/"  # Docker: a pattern copies into dest/
        multi = len(srcs) > 1 or dest.endswith("/")
        if from_image:
            self.logger.info(f"COPY --from={from_image}: fetching {srcs} from the registry")
            context = await asyncio.to_thread(fetch_image_paths, from_image, srcs)
            srcs = [s.lstrip("/") for s in srcs]
        for src in srcs:
            if "://" in src:
                raise DockerfileReplayError(f"Remote {ins.op} not supported: {src}")
            local = (context / src).resolve()
            if not local.is_relative_to(context):
                raise DockerfileReplayError(f"{ins.op} source outside context: {src}")
            if local.is_dir():
                target = dest
                await self.upload_dir(local, target)
            else:
                target = str(PurePosixPath(dest) / local.name) if multi else dest
                await self._build_run(f"mkdir -p {shlex.quote(str(PurePosixPath(target).parent))}", "root")
                await self.upload_file(local, target)
                # The file API doesn't keep permissions; COPY does (e.g. executables).
                mode = chmod or oct(local.stat().st_mode & 0o7777)[2:]
                await self._build_run(f"chmod {shlex.quote(mode)} {shlex.quote(target)}", "root")
            if chmod and local.is_dir():
                await self._build_run(f"chmod -R {shlex.quote(chmod)} {shlex.quote(target)}", "root")
            if chown:
                await self._build_run(f"chown -R {shlex.quote(chown)} {shlex.quote(target)}")

    # ---------------------------------------------------------------- network

    async def _preinstall_agent(self) -> None:
        """HF_JOBS_AGENT_PREINSTALL=<agent>@<version> (e.g. codex@0.162.1), agent env only."""
        if not self._preinstall:
            return
        agent, _, version = self._preinstall.partition("@")
        script = _PREINSTALL[agent].replace("{version}", version)
        res = await self._raw_exec(script, cwd="/", env=self._state.env or None, user="root",
                                   timeout_sec=1200)
        if res.return_code != 0:
            raise RuntimeError(f"Preinstalling {self._preinstall} failed: "
                               f"{(res.stdout or '')[-1500:]}{(res.stderr or '')[-1500:]}")
        self.logger.info(f"Preinstalled {self._preinstall}: {(res.stdout or '').strip()[-200:]}")

    async def _start_model_relay(self) -> None:
        if not self._relay:
            return
        host, model, bill = (self._relay + ["", ""])[:3]
        from huggingface_hub import get_token

        sbx = self._require()
        await asyncio.to_thread(sbx.files.write, _RELAY_PATH, _RELAY_SCRIPT)
        await asyncio.to_thread(sbx.files.write, _RELAY_TOKEN_PATH, get_token() or "")
        await asyncio.to_thread(
            sbx.run,
            f"chmod 600 {_RELAY_TOKEN_PATH}; exec python3 {_RELAY_PATH} {_RELAY_PORT} "
            f"{shlex.quote(host)} {shlex.quote(model)} {shlex.quote(bill)} {_RELAY_TOKEN_PATH}",
            shell=True, cwd="/", background=True,
        )
        wait = await self._raw_exec(
            f"for i in $(seq 1 50); do [ ! -e {_RELAY_TOKEN_PATH} ] && python3 -c \"import socket;"
            f"socket.create_connection(('127.0.0.1',{_RELAY_PORT}),timeout=1)\" 2>/dev/null && exit 0; "
            "sleep 0.2; done; exit 1", cwd="/", user="root", timeout_sec=30)
        if wait.return_code != 0:
            raise RuntimeError("Model relay did not start")
        self._allowed_ports = sorted(set(self._allowed_ports) | {_RELAY_PORT})
        self._needs_confinement = True  # the relay is pointless without it
        self.logger.info(f"Model relay on 127.0.0.1:{_RELAY_PORT} -> {host} (model {model})")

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
        if self._net_mode == "allowlist":
            await self._start_allowlist_proxy()
        if service_ports := self._service_ports():
            # Landlock filters ports, not addresses: never open the web's own ports.
            if bad := {80, 443} & set(service_ports):
                raise ValueError(f"Service ports {sorted(bad)} would allow web access to any host")
            self._allowed_ports = sorted(set(self._allowed_ports) | set(service_ports))
            self.logger.info(f"Service task: loopback TCP ports allowed: {self._allowed_ports}")
        self._confined = True
        check = await self._raw_exec(_NET_CHECK, user="root", timeout_sec=60)
        if check.return_code == 0 or "Permission denied" not in (check.stderr or ""):
            self._confined = False
            msg = (
                "Landlock network confinement is not working in this HF sandbox, so "
                f"network_mode='{self._net_mode}' cannot be enforced "
                f"({(check.stderr or '')[-300:]})"
            )
            if os.environ.get("HF_JOBS_ALLOW_UNENFORCED_NETWORK") == "1":
                self.logger.warning(msg + " (continuing: HF_JOBS_ALLOW_UNENFORCED_NETWORK=1)")
                return
            raise RuntimeError(msg + ". Set HF_JOBS_ALLOW_UNENFORCED_NETWORK=1 to run anyway.")
        if self._net_mode == "allowlist":
            for host in self._allowed_hosts:
                res = await self._raw_exec(_proxy_check(host, True), user="root", timeout_sec=60)
                if res.return_code != 0:
                    raise RuntimeError(f"Allowed host {host} not reachable through the proxy: "
                                       f"{(res.stderr or '')[-300:]}")
            res = await self._raw_exec(_proxy_check("pypi.org", False), user="root", timeout_sec=60)
            if res.return_code != 0:
                raise RuntimeError("Allowlist proxy forwarded a host that is not allowed")
            self.logger.info(
                f"Landlock confinement active: TCP only to ports {self._allowed_ports}; "
                f"HTTPS via proxy to {self._allowed_hosts}"
            )
        else:
            self.logger.info("Landlock confinement active: outbound TCP denied"
                             + (f" except to ports {self._allowed_ports}" if self._allowed_ports else ""))

    async def _start_allowlist_proxy(self) -> None:
        if not self._allowed_hosts:
            raise ValueError("network_mode='allowlist' without allowed hosts")
        bad = [h for h in self._allowed_hosts if "*" in h or h.replace(".", "").isdigit()]
        if bad:
            raise ValueError(f"Only exact hostnames are supported in allowlists, not {bad}")
        sbx = self._require()
        await asyncio.to_thread(sbx.files.write, _PROXY_PATH, _PROXY_SCRIPT)
        hosts = ",".join(self._allowed_hosts)
        # Started before confinement, so the proxy itself can reach the allowed hosts.
        await asyncio.to_thread(
            sbx.run, f"exec python3 {_PROXY_PATH} {_PROXY_PORT} {shlex.quote(hosts)}",
            shell=True, cwd="/", background=True,
        )
        wait = await self._raw_exec(
            "for i in $(seq 1 50); do python3 -c \"import socket;socket.create_connection("
            f"('127.0.0.1',{_PROXY_PORT}),timeout=1)\" 2>/dev/null && exit 0; sleep 0.2; done; exit 1",
            cwd="/", user="root", timeout_sec=30,
        )
        if wait.return_code != 0:
            raise RuntimeError("Allowlist proxy did not start")
        loopback = os.environ.get("HF_JOBS_LOOPBACK_PORTS", "8765")
        self._allowed_ports = sorted(set(self._allowed_ports) | {
            _PROXY_PORT, *(int(p) for p in loopback.split(",") if p)})
        proxy = f"http://127.0.0.1:{_PROXY_PORT}"
        self._state.env.update({
            "HTTPS_PROXY": proxy, "https_proxy": proxy, "HTTP_PROXY": proxy, "http_proxy": proxy,
            "NO_PROXY": "127.0.0.1,localhost", "no_proxy": "127.0.0.1,localhost",
        })

    @override
    async def _apply_network_policy(self, network_policy: NetworkPolicy) -> None:
        if network_policy.network_mode == NetworkMode.ALLOWLIST:
            extra = set(network_policy.allowed_hosts) - set(self._allowed_hosts)
            if self._net_mode != "allowlist" or extra:
                raise ValueError(
                    f"Allowlist {sorted(network_policy.allowed_hosts)} was not set up at start "
                    f"(this environment is {self._net_mode}, hosts {self._allowed_hosts})"
                )
            return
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
            ports = ",".join(str(p) for p in self._allowed_ports)
            command = (f"exec python3 {_CONFINE_PATH} --ports={ports} "
                       f"sh -c {shlex.quote(command)}")
        if timeout_sec is None or timeout_sec > _STREAM_EXEC_MAX_SEC:
            return await self._detached_exec(command, cwd=cwd, env=env, timeout_sec=timeout_sec)
        res = await asyncio.to_thread(
            sbx.run, command, shell=True, cwd=cwd, env=env or None,
            timeout=timeout_sec, check=False,
        )
        if res.exit_code is None:  # timed out or killed: no exit status from the sandbox
            note = f"\n[hf-jobs] command ended without an exit status (timeout={timeout_sec}s)"
            return ExecResult(stdout=res.stdout, stderr=(res.stderr or "") + note, return_code=124)
        return ExecResult(stdout=res.stdout, stderr=res.stderr, return_code=res.exit_code)

    async def _detached_exec(
        self, command: str, *, cwd: str | None, env: dict[str, str] | None,
        timeout_sec: float | None,
    ) -> ExecResult:
        """Run a possibly long command detached and poll for its exit code.

        One streaming exec request for an hours-long command (codex runs as a single
        `codex exec`) gets cut by the transport: RemoteProtocolError / truncated event
        lines killed 8 of 87 trials of the first codex run. Detached + short polls avoids
        holding a connection open. stdout/stderr go to files read back at the end.
        """
        sbx = self._require()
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
            rc = await self._poll_rc(base, deadline, kill_session)
        except asyncio.CancelledError:  # e.g. Harbor's agent timeout: stop the command too
            await asyncio.shield(kill_session())
            raise
        out, err = await self._read_back(base)
        await asyncio.to_thread(sbx.run, f"rm -f {base}.out {base}.err {base}.rc", shell=True,
                                check=False, timeout=60)
        if rc is None:
            raise asyncio.TimeoutError(f"Command timed out after {timeout_sec}s")
        return ExecResult(stdout=out, stderr=err, return_code=rc)

    async def _poll_rc(self, base: str, deadline: float | None, on_timeout) -> int | None:
        sbx = self._require()
        loop = asyncio.get_running_loop()
        delay = 0.2
        while True:
            await asyncio.sleep(delay)
            delay = min(delay * 2, 5.0)
            try:
                res = await asyncio.to_thread(sbx.run, f"cat {base}.rc 2>/dev/null", shell=True,
                                              timeout=60, check=False)
            except Exception as e:  # a failed poll is not a failed command
                self.logger.debug(f"exec poll failed: {e}")
                continue
            if (res.stdout or "").strip():
                return int(res.stdout.strip())
            if deadline is not None and loop.time() > deadline:
                await on_timeout()
                return None

    async def _read_back(self, base: str) -> tuple[str, str]:
        sbx = self._require()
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
