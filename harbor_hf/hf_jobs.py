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
# adds auth + X-HF-Bill-To and pins the model id. The agent gets a dummy key.
_RELAY_PORT = 18444
_RELAY_PATH = "/opt/.hf-jobs-relay.py"
_RELAY_TOKEN_PATH = "/root/.hf-jobs-relay-token"
_RELAY_SCRIPT = r"""import ctypes, http.client, http.server, json, os, ssl, sys
ctypes.CDLL(None).prctl(4, 0, 0, 0, 0)  # PR_SET_DUMPABLE=0
port, upstream, model, bill, tokfile = int(sys.argv[1]), sys.argv[2], sys.argv[3], sys.argv[4], sys.argv[5]
tok = open(tokfile).read().strip(); os.unlink(tokfile)
ctx = ssl.create_default_context()
class H(http.server.BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    def log_message(self, *a):
        pass
    def fwd(self):
        if not self.path.startswith("/v1/"):
            self.send_error(403); return
        n = int(self.headers.get("Content-Length") or 0)
        body = self.rfile.read(n) if n else None
        if body and model:
            try:
                d = json.loads(body)
                if isinstance(d, dict) and "model" in d:
                    d["model"] = model; body = json.dumps(d).encode()
            except ValueError:
                pass
        h = {"Authorization": "Bearer " + tok, "Accept-Encoding": "identity",
             "Content-Type": self.headers.get("Content-Type", "application/json"),
             "Accept": self.headers.get("Accept", "*/*")}
        if bill:
            h["X-HF-Bill-To"] = bill
        try:
            c = http.client.HTTPSConnection(upstream, 443, context=ctx, timeout=900)
            c.request(self.command, self.path, body=body, headers=h)
            r = c.getresponse()
        except Exception as e:
            self.send_error(502, str(e)[:200]); return
        self.send_response(r.status)
        for k, v in r.getheaders():
            if k.lower() not in ("transfer-encoding", "connection", "content-length", "content-encoding"):
                self.send_header(k, v)
        self.send_header("Transfer-Encoding", "chunked"); self.end_headers()
        try:
            while chunk := r.read1(65536):
                self.wfile.write(b"%x\r\n%s\r\n" % (len(chunk), chunk)); self.wfile.flush()
            self.wfile.write(b"0\r\n\r\n"); self.wfile.flush()
        finally:
            c.close()
    do_POST = do_GET = fwd
http.server.ThreadingHTTPServer(("127.0.0.1", port), H).serve_forever()
"""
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
# Wrapper on PATH: `codex exec` without sub-agents. multi_agent adds a "namespace" tool type
# that OpenAI-compatible routers (HF router) reject; Harbor has no kwarg for --disable.
cat > /usr/local/bin/codex <<SH
#!/bin/sh
if [ "\$1" = exec ]; then shift; exec $N/bin/node $JS exec --disable multi_agent "\$@"; fi
exec $N/bin/node $JS "\$@"
SH
chmod 755 /usr/local/bin/codex; chmod -R a+rX $N
codex --version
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
                "harbor-session": self.session_id[:63],
                "harbor-env": self.environment_name[:63].replace("/", "_"),
            },
            start_timeout=float(os.environ.get(
                "HF_JOBS_START_TIMEOUT", 1800 if self._prebuilt else 600)),
        )
        self.logger.info(f"HF sandbox ready: {self._sandbox.id}")

        if self._prebuilt and registry.is_private_hf_image(self._prebuilt):
            # Plan (incl. the short-lived pull token) only now: sandbox start can queue.
            for attempt in (1, 2):  # a retry gets a fresh token (e.g. after a 401 on a blob)
                layer_plan = await asyncio.to_thread(registry.plan, self._prebuilt, image)
                try:
                    log = await asyncio.to_thread(
                        registry.materialize, self._sandbox, layer_plan,
                        self.task_env_config.build_timeout_sec)
                    break
                except RuntimeError as e:
                    if attempt == 2:
                        raise
                    self.logger.warning(f"Retrying layer apply with a fresh token: {e}")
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
            local = (self._build_context / src).resolve()
            if not local.is_relative_to(self._build_context.resolve()):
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
