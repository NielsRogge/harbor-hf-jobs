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
``cr.hf.co/openevals/ple-world-{task}:e0c21fa`` (``{task}`` = the task dir name;
see scripts/build_world_image.sh; ``{env}`` = ``environment`` or ``tests``, the directory of
the Dockerfile, for tasks with a separate verifier image). Only the final stage's WORKDIR/USER are applied
(the image carries its own ENV). A ``verifier_image = "task"`` grader uses the same
image plus tests/ at /tests. Private ``cr.hf.co`` images (Jobs can't pull them) are
applied as layers on the public base image inside the sandbox (harbor_hf/registry.py).

Prebuilt task images (``HF_JOBS_REPLAY_IMAGE_TEMPLATE``): single-stage Dockerfiles that would
otherwise be replayed run from an image built ahead of time (scripts/build_task_image.sh), e.g.
``cr.hf.co/openevals/ple-{kind}-{task}:9ca4de8`` where ``{kind}`` is ``task`` for the agent
environment (and a ``verifier_image = "task"`` grader) and ``verifier`` for a tests/Dockerfile.
Its build layers are applied on the Dockerfile's base image like a private world image; if
no image exists for a task the Dockerfile is replayed as before.

Base images (``HF_JOBS_BASE_IMAGES``): a comma list of ``ref=replacement`` that swaps a
Dockerfile's base image for the sandbox's start image, e.g. ``python:3.12-slim=python@sha256:…``
(pin to the digest the prebuilt images were built on) or a mirror on cr.hf.co, so sandbox
starts don't depend on a moving tag or on Docker Hub's rate limits.

Task images (``[environment] docker_image``): like Harbor's docker environment, the
sandbox starts from the task's prebuilt image instead of building environment/Dockerfile
(unless ``force_build``). WORKDIR/USER come from the running image. Docker Hub can
rate-limit pulls (shared egress IPs), so starts are staggered (HF_JOBS_MAX_PARALLEL_STARTS)
and a failed start is retried with backoff (HF_JOBS_START_ATTEMPTS, default 4).

``network = false`` (task.toml schema 1.2, LHTB 2.0's reconstruction tasks) is not parsed by
Harbor 0.20.0, which runs such tasks with network. HF_JOBS_NETWORK_FALSE=no-network (default)
honours it here (agent env only, and only when no network_mode is set); "public" keeps
Harbor's behaviour.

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
    HF_JOBS_FLAVOR                    force the flavor of CPU tasks instead of sizing from the task
    HF_JOBS_TASK_FLAVORS              per-task flavors, "task=flavor,task=flavor" (task dir names); wins
                                      over sizing and HF_JOBS_FLAVOR, for agent and verifier sandboxes alike
    HF_JOBS_GPU_FLAVOR                force the flavor of tasks that need GPUs (default: the cheapest
                                      GPU flavor matching the task's gpus/gpu_types; H100 -> h200)
    HF_JOBS_IDLE_TIMEOUT              sandbox idle timeout (default "8h": a slow self-served model can take over an hour per reply)
    HF_JOBS_ALLOW_UNENFORCED_NETWORK  "1" to run no-network tasks without confinement
    HF_JOBS_IMAGE_TEMPLATE            prebuilt image for non-replayable Dockerfiles ({task}, {kind}:
                                      "task" for environment/, "verifier" for tests/)
    HF_JOBS_TASK_IMAGE_TEMPLATE       mirror for prebuilt task images ([environment] docker_image), e.g.
                                      "cr.hf.co/openevals/lhtb-task-images-public:{task_lower}"
                                      ({task}, {task_lower}); a digest-pinned task image keeps its
                                      digest (repo@sha256:...). Must be public (Jobs can't pull private
                                      cr.hf.co images); a failed start falls back to the original image
    HF_JOBS_REPLAY_IMAGE_TEMPLATE     prebuilt image for replayable ones ({task}, {kind}); "off" = replay
    HF_JOBS_BASE_IMAGES               "ref=replacement,..." start-image substitutions for base images
    HF_JOBS_SERVICE_PORTS             extra loopback TCP ports allowed for service tasks
    HF_JOBS_START_TIMEOUT             seconds to wait for a sandbox to start (default 600;
                                      1800 for prebuilt images, which can be large)
    HF_JOBS_START_ATTEMPTS            sandbox start attempts (default 4; image pulls can 429)
    HF_JOBS_START_EXEC                shell command run in the agent's environment after it starts, before the
                                      agent (a benchmark's profile sets it; HF_JOBS_START_EXEC_TIMEOUT, 900 s)
    HF_JOBS_RUN_ATTEMPTS              attempts for a Dockerfile RUN step that failed on a download (default 3)
    HF_JOBS_MAX_PARALLEL_STARTS       concurrent sandbox starts per process (default 6)
    HF_JOBS_PREFIX_IMAGE_TEMPLATE     prebuilt image of a replayed Dockerfile's steps before its first
                                      COPY/ADD ({task}, {task_lower}, {hash}; harbor_hf/dockerfile.py):
                                      start from it and replay only the rest; falls back to a full replay
    HF_JOBS_NETWORK_FALSE             no-network (default) | public: meaning of `network = false`
    HF_JOBS_URL_DENYLIST              comma list of "host" / "host/substring": public agent envs
                                      get a filtering proxy that refuses these URLs (see network.FILTER_SCRIPT)
    HF_JOBS_VERIFIER_NETWORK          confined (default) | public: "public" starts the verifier's
                                      commands without Landlock (from the upload of /tests on), so
                                      tests can reach localhost servers they start and download
                                      what test.sh fetches; processes the agent left running stay
                                      confined. DeepSWE needs it: its tests assume Docker-style
                                      loopback, which a port-based Landlock ruleset can't give.
    HF_JOBS_RELAY_SIDE                sandbox (default) | orchestrator: where the model relay runs. "orchestrator"
                                      runs relay.py on the orchestrator and carries the agent's loopback connections
                                      to it over a WebSocket the orchestrator opens into the sandbox through its
                                      authenticated proxy (harbor_hf/ws_link.py, ws_link_server.py): for a model only
                                      the orchestrator can reach, e.g. an MLX server behind an SSH tunnel (docs/MLX.md)
    HF_JOBS_RUN_LABEL                 adds the label harbor-run=<value> to every sandbox (to find and cancel a run's
                                      leftover sandboxes, harbor_hf/mlx_run.py)
"""

from __future__ import annotations

import ast
import asyncio
import glob
import json
import os
import random
import re
import shlex
import tempfile
import urllib.error
import uuid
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

from harbor_hf import hf_network as network
from harbor_hf import registry
from harbor_hf.agent_install import install_script
from harbor_hf.dockerfile import (
    _Instr, _parse_dockerfile, build_context, prefix_image, replayable, split_prefix, task_image_context,
)
from harbor_hf.dockerfile_replay import (
    BuildState, DockerfileReplayError, final_stage, json_array, map_base_image, parse_kv, substitute,
)
from harbor_hf.hf_exec import ExecSandbox, run_command
from harbor_hf.hf_flavors import cpu_flavor, gpu_flavor
from harbor_hf.image_files import fetch_image_paths, is_image_ref

# Output of a Dockerfile RUN step that failed on a download rather than on the step itself.
_TRANSIENT_FETCH = re.compile(
    r"Failed to fetch|Mirror sync in progress|Hash Sum mismatch|unexpected size|"
    r"Temporary failure resolving|Could not resolve|Could not connect|Connection (?:timed out|reset|refused)|"
    r"Unable to connect|404\s+Not Found|503\s+Service Unavailable|Unable to fetch some archives|"
    r"Some index files failed to download", re.I)

# Model relay for agents that call the model from inside the sandbox (codex): a loopback
# HTTP server started *before* confinement, so it alone can reach the model host. It holds
# the token (read from a file it deletes; the process is non-dumpable, and Landlock already
# forbids confined processes to ptrace it), forwards only /v1/* to the one upstream host,
# adds auth + X-HF-Bill-To, pins the model id, and serves the Responses API on top of the
# router's Chat Completions (harbor_hf/relay.py). The agent gets a dummy key.
_RELAY_PORT = 18444
# The relay and the loopback proxies are Python scripts. Bare task images (e.g. ubuntu:24.04 in
# Terminal-Bench 2.1) have no python3: fall back to the preinstalled agent's Python.
_FIND_PY = ("PY=$(command -v python3 || ls /opt/hf-mswea/tools/mini-swe-agent/bin/python3 "
            "/opt/hf-pi-py/bin/python3 2>/dev/null | head -1); ")
_RELAY_PATH = "/opt/.hf-jobs-relay.py"
_RELAY_TOKEN_PATH = "/root/.hf-jobs-relay-token"
_RELAY_SCRIPT = (Path(__file__).parent / "relay.py").read_text()  # stdlib only
# HF_JOBS_RELAY_SIDE=orchestrator: the in-sandbox end of the link (stdlib only) and the port the orchestrator's
# WebSocket reaches through the sandbox proxy. Read lazily: the file is not shipped to jobs (scripts/job_archive.txt).
_LINK_PORT = 18446  # not network.FILTER_PORT (18445): both run in the same sandbox
_LINK_PATH = "/opt/.hf-jobs-ws-link.py"
_LINK_KEY_PATH = "/root/.hf-jobs-ws-link-key"
_START_SLOTS: asyncio.Semaphore | None = None


def _private_pull() -> bool:
    """HF_JOBS_PRIVATE_PULL=1: sandboxes start from private cr.hf.co images directly (Jobs pull
    them since 2026-12-08) instead of streaming their layers onto the public base."""
    return os.environ.get("HF_JOBS_PRIVATE_PULL", "") == "1"


def _start_slots() -> asyncio.Semaphore:
    global _START_SLOTS
    if _START_SLOTS is None:
        _START_SLOTS = asyncio.Semaphore(int(os.environ.get("HF_JOBS_MAX_PARALLEL_STARTS", "6")))
    return _START_SLOTS


def _mirror_image(template: str, task_image: str, task: str) -> str:
    """Task image -> its mirror. Digest-pinned images keep the digest (same bytes, verified)."""
    mapped = template.replace("{task_lower}", task.lower()).replace("{task}", task)
    if "@sha256:" in task_image:
        repo = mapped.split("@")[0]
        last = repo.rsplit("/", 1)[-1]
        if ":" in last:  # drop the tag: pin by digest instead
            repo = repo[: len(repo) - len(last)] + last.split(":")[0]
        mapped = f"{repo}@{task_image.split('@', 1)[1]}"
    return mapped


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
        self._state = BuildState()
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
        # Agent env only (the verifier env is built from tests/, not environment/).
        self._is_agent_env = self.environment_dir.name == "environment"
        if (self._net_mode == "public" and self._is_agent_env
                and os.environ.get("HF_JOBS_NETWORK_FALSE", "no-network") == "no-network"
                and network.raw_network_false(self.environment_dir.parent / "task.toml")):
            self._net_mode = "no-network"
            self._network_false = True
        else:
            self._network_false = False
        # URL denylist for public agent envs (e.g. LHTB: keep agents away from the benchmark's
        # own solutions and published trajectories); see network.FILTER_SCRIPT.
        deny = os.environ.get("HF_JOBS_URL_DENYLIST", "") if self._is_agent_env else ""
        self._deny_hosts, self._deny_rules = network.parse_url_denylist(deny)
        if self._net_mode == "public" and (self._deny_hosts or self._deny_rules):
            self._net_mode = "filtered"
        self._needs_confinement = self._net_mode != "public"
        relay = os.environ.get("HF_JOBS_MODEL_RELAY", "") if self._is_agent_env else ""
        # "host|model|bill_to", e.g. "router.huggingface.co|zai-org/GLM-5.3-Flash:fireworks-ai|huggingface"
        self._relay = relay.split("|") if relay else None
        self._preinstall = os.environ.get("HF_JOBS_AGENT_PREINSTALL", "") if self._is_agent_env else ""
        self._prebuilt: str | None = None
        self._relay_proc = None  # HF_JOBS_RELAY_SIDE=orchestrator: relay.py on the orchestrator
        self._link_task: asyncio.Task | None = None
        self._link_stopping = False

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
            gpus=True,  # GPU flavors (_GPU_FLAVORS)
            disable_internet=True,
            network_allowlist=True,
            network_allowlist_hostnames=True,
            dynamic_network_policy=True,
        )

    @property
    def _build_context(self) -> Path:
        return build_context(self.environment_dir)

    @property
    def _dockerfile(self) -> Path:
        return self._build_context / "Dockerfile"

    @override
    def _validate_definition(self):
        if task_image_context(self.environment_dir) is not None:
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
            if (p := network.url_port(srv.url)) is not None:
                ports.add(p)
        tools = self._build_context / "tools"
        try:
            for srv in json.loads((tools / "mcp.json").read_text()).get("mcpServers", {}).values():
                if (p := network.url_port(srv.get("url"))) is not None:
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
        per_task = dict(part.strip().split("=", 1) for part in
                        os.environ.get("HF_JOBS_TASK_FLAVORS", "").split(",") if "=" in part)
        if flavor := per_task.get(self._task_name):
            return flavor.strip()
        cpus = self._effective_cpus or 1
        mem_gb = (self._effective_memory_mb or 1024) / 1024
        if self._effective_gpus > 0:
            if forced := os.environ.get("HF_JOBS_GPU_FLAVOR"):
                return forced
            name = gpu_flavor(self._effective_gpus, self.task_env_config.gpu_types, cpus, mem_gb)
            if name is None:
                raise ValueError(f"No HF Jobs GPU flavor has {self._effective_gpus}x "
                                 f"{self.task_env_config.gpu_types or 'GPU'}, {cpus} vCPU, {mem_gb:.0f} GB")
            return name
        if forced := os.environ.get("HF_JOBS_FLAVOR"):
            return forced
        if name := cpu_flavor(cpus, mem_gb):
            return name
        raise ValueError(f"No HF Jobs CPU flavor has {cpus} vCPU and {mem_gb:.0f} GB")

    # ------------------------------------------------------------- lifecycle

    @override
    async def start(self, force_build: bool):
        task_image = self.task_env_config.docker_image
        use_task_image = bool(task_image) and (not force_build or not self._dockerfile.exists())
        replay_image: str | None = None
        direct_cfg: dict | None = None  # set when the sandbox starts from a private image itself
        if use_task_image:
            # Like Harbor's docker environment: run the task's prebuilt image, no build.
            instrs = [_Instr("FROM", task_image)]
            froms = instrs
            image = task_image
        else:
            instrs = _parse_dockerfile(self._dockerfile.read_text())
            froms = [i for i in instrs if i.op == "FROM"]
        if use_task_image:
            pass
        elif not replayable(instrs):
            template = os.environ.get("HF_JOBS_IMAGE_TEMPLATE")
            if not template or not froms:
                raise DockerfileReplayError(
                    "Only single-stage Dockerfiles without heredocs are supported (or set "
                    "HF_JOBS_IMAGE_TEMPLATE to run from a prebuilt image)"
                )
            # {env}: the Dockerfile's directory, environment/ (agent) or tests/ (separate verifier);
            # {kind}: the same as task | verifier.
            env_name = self.environment_dir.resolve().name
            kind = "task" if env_name == "environment" else "verifier"
            self._prebuilt = (template.replace("{task}", self._task_name)
                              .replace("{env}", env_name).replace("{kind}", kind))
            image = self._prebuilt
            if registry.is_private_hf_image(image):
                if _private_pull():
                    direct_cfg = await asyncio.to_thread(registry.image_config, image)
                else:
                    # Without private pulls: start from the public base and apply the
                    # build layers inside the sandbox (see harbor_hf/registry.py).
                    image, _ = final_stage(instrs)
        else:
            pre_from_args: dict[str, str] = {}
            for ins in instrs:
                if ins.op == "FROM":
                    break
                pre_from_args.update(parse_kv(ins.args))
            image = substitute(froms[0].args.split()[0], pre_from_args)
            tmpl = os.environ.get("HF_JOBS_REPLAY_IMAGE_TEMPLATE", "")
            if tmpl and tmpl != "off":
                kind = "task" if self._build_context.resolve().name == "environment" else "verifier"
                replay_image = tmpl.replace("{task}", self._task_name).replace("{kind}", kind)
                if _private_pull() and registry.is_private_hf_image(replay_image):
                    try:
                        direct_cfg = await asyncio.to_thread(registry.image_config, replay_image)
                        image, replay_image = replay_image, None
                    except urllib.error.HTTPError as e:
                        if e.code not in (401, 403, 404):
                            raise
                        self.logger.warning(f"No prebuilt image {replay_image} (HTTP {e.code}): replaying the Dockerfile")
                        replay_image = None
        if direct_cfg is None and not use_task_image and not (
                self._prebuilt and not registry.is_private_hf_image(self._prebuilt)):
            image = map_base_image(image)

        flavor = self._flavor()
        namespace = os.environ.get("HF_JOBS_NAMESPACE")
        start_timeout = float(os.environ.get("HF_JOBS_START_TIMEOUT",
                                             1800 if (self._prebuilt or use_task_image or direct_cfg) else 600))
        mirror_tpl = os.environ.get("HF_JOBS_TASK_IMAGE_TEMPLATE", "").strip()
        if use_task_image and mirror_tpl:
            mirror = _mirror_image(mirror_tpl, task_image, self._task_name)
            try:
                # One attempt: a mirror that can't be pulled (missing tag, private repo) should
                # not cost the retry backoff before falling back to the task's own image.
                self._sandbox = await self._create_sandbox(mirror, flavor, namespace, start_timeout,
                                                           attempts=1)
                image = mirror
            except Exception as e:
                self.logger.warning(f"Mirror image {mirror} failed to start ({str(e)[-300:]}); "
                                    f"falling back to {task_image}")
        prefix_tpl = os.environ.get("HF_JOBS_PREFIX_IMAGE_TEMPLATE", "").strip()
        replay_from = None  # index into instrs where the replay starts (None: after the FROM)
        # Not with a replay image (HF_JOBS_REPLAY_IMAGE_TEMPLATE): its layers are applied on the
        # Dockerfile's base image, so the sandbox must start from that base, not from a prefix.
        if not use_task_image and not self._prebuilt and prefix_tpl and not replay_image:
            sp = split_prefix(instrs)
            if sp:
                pimg = prefix_image(prefix_tpl, self._task_name, sp[0])
                try:
                    self._sandbox = await self._create_sandbox(pimg, flavor, namespace, start_timeout,
                                                               attempts=1)
                    image, replay_from = pimg, len(sp[0])
                except Exception as e:
                    self.logger.warning(f"Prefix image {pimg} failed to start ({str(e)[-300:]}); "
                                        f"replaying the whole Dockerfile on {image}")
        if self._sandbox is None:
            self._sandbox = await self._create_sandbox(image, flavor, namespace, start_timeout)

        await self._load_image_env()
        # The sandbox's exec server runs from /tmp/.sbx-server, a file a docker container
        # doesn't have; graders that check for stray binaries (risk-scorer-replay) flag it.
        # The running server doesn't need the file, so remove it.
        await self._raw_exec("rm -f /tmp/.sbx-server 2>/dev/null || true", timeout_sec=60)
        uid = await self._raw_exec("id -u")
        self._sandbox_is_root = (uid.stdout or "").strip() == "0"
        if replay_image and not await self._apply_prebuilt(replay_image, image, missing_ok=True):
            replay_image = None
        if direct_cfg is not None:
            # Started from the private image itself: only its exec defaults are left to set.
            self._state.env.update(direct_cfg["env"])
            self._state.workdir = direct_cfg["workdir"]
            self._state.user = direct_cfg["user"]
            self.logger.info(f"Private image {image} pulled directly (HF_JOBS_PRIVATE_PULL=1)")
        elif self._prebuilt and registry.is_private_hf_image(self._prebuilt):
            await self._apply_prebuilt(self._prebuilt, image)
        elif use_task_image:
            # The image's own WORKDIR/USER/ENV: the sandbox server runs with them.
            res = await self._raw_exec("pwd; id -un", timeout_sec=60)
            lines = (res.stdout or "").split()
            if res.return_code == 0 and len(lines) >= 2:
                self._state.workdir, self._state.user = lines[0], lines[1]
            self.logger.info(f"Task image {image}: workdir={self._state.workdir} "
                             f"user={self._state.user} (Dockerfile not replayed)")
        elif self._prebuilt:
            # The image is the built Dockerfile; only exec defaults are not in our hands.
            _, chain = final_stage(instrs)
            for ins in chain:
                if ins.op == "WORKDIR":
                    self._state.workdir = str(PurePosixPath(self._state.workdir) / ins.args)
                elif ins.op == "USER":
                    self._state.user = ins.args.split(":")[0]
            self.logger.info(f"Prebuilt image {image}: Dockerfile not replayed")
        elif replay_image:
            pass  # build layers applied above; the image config gives Env/WorkingDir/User
        else:
            if replay_from is not None:
                # The image already holds the prefix: apply its state (ENV/ARG/WORKDIR/USER) only.
                await self._replay(instrs[instrs.index(froms[0]) + 1 : replay_from], state_only=True)
                self.logger.info(f"Prefix image {image}: skipped "
                                 f"{sum(i.op == 'RUN' for i in instrs[:replay_from])} RUN step(s)")
                await self._replay(instrs[replay_from:])
            else:
                await self._replay(instrs[instrs.index(froms[0]) + 1 :])
        if task_image_context(self.environment_dir) is not None:
            # Grader image = task image + tests/ (COPY . /tests).
            await self.upload_dir(self.environment_dir, "/tests")
            self.logger.info("Task-image grader: task image ready, tests/ copied to /tests")
        start_exec = os.environ.get("HF_JOBS_START_EXEC", "").strip()
        if start_exec and self.environment_dir.resolve().name == "environment":
            # A benchmark's own setup in the agent's environment, before the agent starts (DeepSWE:
            # drop git history past the task's base commit). Not in a separate verifier environment.
            res = await self.exec(start_exec, timeout_sec=int(os.environ.get("HF_JOBS_START_EXEC_TIMEOUT", "900")))
            out = ((res.stdout or "") + (res.stderr or "")).strip()
            if res.return_code != 0:
                raise RuntimeError(f"HF_JOBS_START_EXEC failed ({res.return_code}): {out[-2000:]}")
            self.logger.info(f"HF_JOBS_START_EXEC: {out[-800:]}")
        await self._preinstall_agent()
        await self._start_model_relay()
        await self._setup_network_control()
        await self.ensure_dirs(self._mount_targets(writable_only=True))
        await self._upload_environment_dir_after_start()

    async def _apply_prebuilt(self, prebuilt: str, base: str, missing_ok: bool = False) -> bool:
        """Apply a private cr.hf.co image's build layers on the running base (registry.py).

        With ``missing_ok``, a prebuilt image that doesn't exist returns False (the caller
        replays the Dockerfile instead).
        """
        # Plan (incl. the short-lived pull token) only now: sandbox start can queue.
        # Retries get a fresh token (e.g. after a 401) and restart the stream: under load
        # (dozens of sandboxes pulling multi-GB layers) a CDN stream sometimes breaks off.
        attempts = 4
        for attempt in range(1, attempts + 1):
            try:
                layer_plan = await asyncio.to_thread(registry.plan, prebuilt, base)
            except urllib.error.HTTPError as e:
                if missing_ok and e.code in (401, 403, 404):
                    self.logger.warning(f"No prebuilt image {prebuilt} (HTTP {e.code}): replaying the Dockerfile")
                    return False
                raise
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
        self.logger.info(f"Prebuilt image {prebuilt} applied on {base}: {log.strip()}")
        return True

    async def _create_sandbox(self, image: str, flavor: str, namespace: str | None,
                              start_timeout: float, attempts: int | None = None) -> Sandbox:
        """Sandbox.create with staggered starts and retries (Docker Hub pulls can 429)."""
        attempts = attempts or int(os.environ.get("HF_JOBS_START_ATTEMPTS", "4"))
        labels = {
            # Without an explicit name the Jobs API derives one from the image, and a
            # digest-pinned reference exceeds its 100-character limit (HTTP 400).
            "name": f"harbor-{self._task_name}"[:63],
            "harbor-session": self.session_id[:63],
            "harbor-env": self.environment_name[:63],
        }
        if os.environ.get("HF_JOBS_RUN_LABEL"):
            labels["harbor-run"] = os.environ["HF_JOBS_RUN_LABEL"][:63]
        # Jobs labels allow only [A-Za-z0-9_-]: task names like install-windows-3.11 would be refused.
        labels = {k: re.sub(r"[^A-Za-z0-9_-]", "_", v) for k, v in labels.items()}
        for attempt in range(1, attempts + 1):
            self.logger.info(f"Creating HF sandbox image={image} flavor={flavor} ns={namespace} "
                             f"(attempt {attempt}/{attempts})")
            try:
                async with _start_slots():
                    await asyncio.sleep(random.uniform(0, 3))
                    sbx = await asyncio.to_thread(
                        ExecSandbox.create, image=image, flavor=flavor, namespace=namespace,
                        idle_timeout=os.environ.get("HF_JOBS_IDLE_TIMEOUT", "8h"),
                        labels=labels, start_timeout=start_timeout)
                self.logger.info(f"HF sandbox ready: {sbx.id}")
                return sbx
            except Exception as e:
                if attempt == attempts:
                    raise
                wait = 60 * attempt + random.uniform(0, 30)
                self.logger.warning(f"Sandbox start failed ({str(e)[-400:]}); retrying in {wait:.0f}s")
                await asyncio.sleep(wait)
        raise AssertionError("unreachable")

    @override
    async def stop(self, delete: bool):
        await self._stop_orchestrator_relay()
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
        # No per-step limit: Harbor bounds the whole start by build_timeout_sec times
        # environment_build_timeout_multiplier and cancels it (which kills the step). Capping
        # each RUN at the unscaled build_timeout_sec ignored the multiplier (hbv-calibration-1's
        # one R install step takes longer than its 1000 s).
        # A step that failed on a download (package mirror mid-sync, 404 from a stale index, DNS
        # or connection error) is retried with a backoff: apt has no retries by default, and
        # one flaky mirror otherwise fails the whole trial. Other failures are final, since
        # rerunning an arbitrary step is not always safe.
        attempts = max(int(os.environ.get("HF_JOBS_RUN_ATTEMPTS", "3")), 1)
        for attempt in range(1, attempts + 1):
            res = await self._raw_exec(
                command, cwd=self._state.workdir, env=build_env,
                user=user or self._state.user, timeout_sec=None,
            )
            out = f"{res.stdout or ''}\n{res.stderr or ''}"
            if res.return_code == 0 or attempt == attempts or not _TRANSIENT_FETCH.search(out):
                break
            wait = 60 * 3 ** (attempt - 1) + random.uniform(0, 30)
            self.logger.warning(f"RUN failed on a download (attempt {attempt}/{attempts}), "
                                f"retrying in {wait:.0f}s: {out.strip()[-300:]}")
            await asyncio.sleep(wait)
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

    async def _replay(self, instrs: list[_Instr], state_only: bool = False) -> None:
        st = self._state
        for ins in instrs:
            if state_only and ins.op == "RUN":
                continue
            scope = st.image_env | st.args | st.env
            if ins.op in ("ENV", "ARG"):
                kv = {k: substitute(v, scope) for k, v in parse_kv(ins.args).items()}
                (st.env if ins.op == "ENV" else st.args).update(kv)
            elif ins.op == "WORKDIR":
                wd = str(PurePosixPath(st.workdir) / substitute(ins.args, scope))
                # Create it from "/" before switching: the new dir is not a valid cwd yet.
                res = await self._raw_exec(f"mkdir -p {shlex.quote(wd)}", cwd="/", user="root")
                if res.return_code != 0:
                    raise DockerfileReplayError(f"WORKDIR {wd} failed: {res.stderr}")
                st.workdir = wd
            elif ins.op == "USER":
                st.user = substitute(ins.args, scope).split(":")[0]
                if st.user in ("root", "0") and not self._sandbox_is_root:
                    raise DockerfileReplayError(
                        "USER root, but the image runs as a non-root user and HF sandboxes "
                        "cannot switch to root"
                    )
            elif ins.op == "RUN":
                body = ins.args
                exec_form = json_array(body)
                if exec_form is not None:  # else shell form, e.g. RUN [ "$(uname -m)" = x86_64 ]
                    body = shlex.join(exec_form)
                if body.startswith("--"):
                    raise DockerfileReplayError(f"RUN flags not supported: {body[:60]}")
                body = substitute(body, st.args) if st.args else body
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
        tokens = json_array(ins.args) or shlex.split(ins.args)
        chown = chmod = None
        from_image = None
        while tokens and tokens[0].startswith("--"):
            flag = tokens.pop(0)
            if flag.startswith("--chown="):
                chown = flag.split("=", 1)[1]
            elif flag.startswith("--from=") and ins.op == "COPY":
                from_image = substitute(flag.split("=", 1)[1], self._state.args)
                if not is_image_ref(from_image):
                    raise DockerfileReplayError(f"COPY --from a build stage: {from_image}")
            elif flag.startswith("--chmod="):
                chmod = flag.split("=", 1)[1]
            elif flag == "--link":
                continue
            else:
                raise DockerfileReplayError(f"{ins.op} flag not supported: {flag}")
        st = self._state
        *srcs, dest = [substitute(t, st.image_env | st.args | st.env) for t in tokens]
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
        script = install_script(self._preinstall)
        res = await self._raw_exec(script, cwd="/", env=self._state.env or None, user="root",
                                   timeout_sec=1200)
        if res.return_code != 0:
            raise RuntimeError(f"Preinstalling {self._preinstall} failed: "
                               f"{(res.stdout or '')[-1500:]}{(res.stderr or '')[-1500:]}")
        self.logger.info(f"Preinstalled {self._preinstall}: {(res.stdout or '').strip()[-200:]}")

    async def _start_model_relay(self) -> None:
        if not self._relay:
            return
        if os.environ.get("HF_JOBS_RELAY_SIDE", "sandbox") == "orchestrator":
            return await self._start_orchestrator_relay()
        host, model, bill = (self._relay + ["", ""])[:3]
        from huggingface_hub import get_token

        sbx = self._require()
        passback = ("HF_RELAY_REASONING_PASSBACK=0 "
                    if os.environ.get("HF_RELAY_REASONING_PASSBACK") == "0" else "")
        if os.environ.get("HF_RELAY_TEXT_ONLY") == "1":
            passback += "HF_RELAY_TEXT_ONLY=1 "
        await asyncio.to_thread(sbx.files.write, _RELAY_PATH, _RELAY_SCRIPT)
        await asyncio.to_thread(sbx.files.write, _RELAY_TOKEN_PATH, get_token() or "")
        # The relay is stdlib-only; images without python3 use the preinstalled agent's Python, for
        # the relay and for the readiness check alike.
        find_py = _FIND_PY
        await asyncio.to_thread(
            sbx.run,
            f"chmod 600 {_RELAY_TOKEN_PATH}; {find_py}"
            f"{passback}exec $PY {_RELAY_PATH} {_RELAY_PORT} "
            f"{shlex.quote(host)} {shlex.quote(model)} {shlex.quote(bill)} {_RELAY_TOKEN_PATH} >/tmp/.hf-jobs-relay.log 2>&1",
            shell=True, cwd="/", background=True,
        )
        wait = await self._raw_exec(
            f"{find_py}for i in $(seq 1 300); do [ ! -e {_RELAY_TOKEN_PATH} ] && $PY -c \"import socket;"
            f"socket.create_connection(('127.0.0.1',{_RELAY_PORT}),timeout=1)\" 2>/dev/null && exit 0; "
            "sleep 0.2; done; echo \"python3=$(command -v python3) mswea=$(ls /opt/hf-mswea/tools/mini-swe-agent/bin/python3 2>&1)\"; "
            "ls -la /tmp/.hf-jobs-relay.log 2>&1; tail -5 /tmp/.hf-jobs-relay.log 2>/dev/null; exit 1", cwd="/", user="root", timeout_sec=90)
        if wait.return_code != 0:
            raise RuntimeError(f"Model relay did not start: {(wait.stdout or '').strip()[-400:]}")
        self._allowed_ports = sorted(set(self._allowed_ports) | {_RELAY_PORT})
        self._needs_confinement = True  # the relay is pointless without it
        self.logger.info(f"Model relay on 127.0.0.1:{_RELAY_PORT} -> {host} (model {model})")

    async def _start_orchestrator_relay(self) -> None:
        """relay.py on the orchestrator (one per trial), reached from the sandbox's 127.0.0.1:18444 through
        ws_link_server.py and a WebSocket the orchestrator opens through the sandbox proxy (harbor_hf/ws_link.py)."""
        import socket
        import subprocess
        import sys

        from harbor_hf import ws_link

        host, model, bill = (self._relay + ["", ""])[:3]
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            port = s.getsockname()[1]
        fd, tok = tempfile.mkstemp(prefix=".hf-relay-")
        with os.fdopen(fd, "w") as f:
            # A plain-http upstream is a local endpoint (an SSH tunnel to a self-hosted server): it gets no HF token.
            if host.startswith("http://"):
                f.write("none")
            else:
                from huggingface_hub import get_token
                f.write(get_token() or "")
        self._relay_proc = subprocess.Popen(
            [sys.executable, str(Path(__file__).with_name("relay.py")), str(port), host, model, bill, tok],
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True)
        for _ in range(100):
            try:
                socket.create_connection(("127.0.0.1", port), timeout=1).close()
                break
            except OSError:
                await asyncio.sleep(0.1)
        else:
            raise RuntimeError("Model relay did not start on the orchestrator")
        sbx = self._require()
        key = uuid.uuid4().hex
        await asyncio.to_thread(sbx.files.write, _LINK_PATH, Path(__file__).with_name("ws_link_server.py").read_text())
        await asyncio.to_thread(sbx.files.write, _LINK_KEY_PATH, key)
        await asyncio.to_thread(
            sbx.run,
            f"chmod 600 {_LINK_KEY_PATH}; {_FIND_PY}exec $PY {_LINK_PATH} {_RELAY_PORT} {_LINK_PORT} {_LINK_KEY_PATH}"
            " >/tmp/.hf-jobs-link.log 2>&1", shell=True, cwd="/", background=True)
        wait = await self._raw_exec(
            f"{_FIND_PY}for i in $(seq 1 300); do [ ! -e {_LINK_KEY_PATH} ] && $PY -c \"import socket;"
            f"socket.create_connection(('127.0.0.1',{_LINK_PORT}),timeout=1)\" 2>/dev/null && exit 0; sleep 0.2; done; "
            "tail -5 /tmp/.hf-jobs-link.log 2>/dev/null; exit 1", cwd="/", user="root", timeout_sec=90)
        if wait.return_code != 0:
            raise RuntimeError(f"Relay link endpoint did not start: {(wait.stdout or '').strip()[-400:]}")

        def url_headers():
            return (sbx.proxy_url_for(_LINK_PORT, "/link", scheme="wss://"), sbx.proxy_headers)

        ready = asyncio.get_running_loop().create_future()
        self._link_stopping = False
        self._link_task = asyncio.create_task(ws_link.link_loop(
            url_headers, key, port, ready, lambda: self._link_stopping, self.logger))
        await asyncio.wait_for(ready, timeout=180)
        self._allowed_ports = sorted(set(self._allowed_ports) | {_RELAY_PORT})
        self._needs_confinement = True
        self.logger.info(f"Model relay: sandbox 127.0.0.1:{_RELAY_PORT} -> proxy WebSocket -> orchestrator "
                         f":{port} -> {host} (model {model})")

    async def _stop_orchestrator_relay(self) -> None:
        self._link_stopping = True
        if self._link_task is not None:
            self._link_task.cancel()
            self._link_task = None
        if self._relay_proc is not None and self._relay_proc.poll() is None:
            self._relay_proc.terminate()
            try:
                await asyncio.to_thread(self._relay_proc.wait, 10)
            except Exception:
                self._relay_proc.kill()
        self._relay_proc = None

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
        await asyncio.to_thread(sbx.files.write, network.CONFINE_PATH, network.CONFINE_SCRIPT)
        await asyncio.to_thread(sbx.files.write, network.CONFINE_PL_PATH, network.CONFINE_PL_SCRIPT)
        await asyncio.to_thread(sbx.files.write, network.CONFINE_SH_PATH, network.CONFINE_SH_SCRIPT)
        if self._net_mode == "allowlist":
            await self._start_allowlist_proxy()
        if self._net_mode == "filtered":
            await self._start_filter_proxy()
        if service_ports := self._service_ports():
            # Landlock filters ports, not addresses: never open the web's own ports.
            if bad := {80, 443} & set(service_ports):
                raise ValueError(f"Service ports {sorted(bad)} would allow web access to any host")
            self._allowed_ports = sorted(set(self._allowed_ports) | set(service_ports))
            self.logger.info(f"Service task: loopback TCP ports allowed: {self._allowed_ports}")
        if (await self._raw_exec("command -v Rscript >/dev/null 2>&1", user="root",
                                 timeout_sec=60)).return_code == 0:
            # R's parallel::makePSOCKcluster workers connect back to the master over loopback
            # on a random port in 11000-11999. Docker's network=none keeps loopback; Landlock
            # cannot tell loopback from other hosts, so open just that range.
            self._allowed_ports = sorted(set(self._allowed_ports) | set(range(11000, 12000)))
            self.logger.info("R found: TCP ports 11000-11999 allowed for PSOCK clusters")
        self._confined = True
        check = await self._raw_exec(network.NET_CHECK, user="root", timeout_sec=60)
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
                res = await self._raw_exec(network.proxy_check(host, True), user="root", timeout_sec=60)
                if res.return_code != 0:
                    raise RuntimeError(f"Allowed host {host} not reachable through the proxy: "
                                       f"{(res.stderr or '')[-300:]}")
            res = await self._raw_exec(network.proxy_check("pypi.org", False), user="root", timeout_sec=60)
            if res.return_code != 0:
                raise RuntimeError("Allowlist proxy forwarded a host that is not allowed")
            self.logger.info(
                f"Landlock confinement active: TCP only to ports {self._allowed_ports}; "
                f"HTTPS via proxy to {self._allowed_hosts}"
            )
        elif self._net_mode == "filtered":
            await self._check_filter()
        else:
            self.logger.info(("[network = false -> no-network] " if self._network_false else "")
                             + "Landlock confinement active: outbound TCP denied"
                             + (f" except to ports {self._allowed_ports}" if self._allowed_ports else ""))

    async def _start_filter_proxy(self) -> None:
        sbx = self._require()
        mitm = sorted(h for h in self._deny_rules if h != "*")
        ca, leaf, key = await asyncio.to_thread(network.mitm_certs, mitm or ["filter.invalid"])
        cfg = {"deny_hosts": sorted(self._deny_hosts), "rules": self._deny_rules,
               "cert": f"{network.FILTER_DIR}/leaf.pem", "key": f"{network.FILTER_DIR}/leaf.key",
               "log": f"{network.FILTER_DIR}/denied.log"}
        await self._raw_exec(f"mkdir -p {network.FILTER_DIR} && touch {network.FILTER_DIR}/denied.log",
                             cwd="/", user="root")
        for name, data in [("proxy.py", network.FILTER_SCRIPT.encode()), ("check.py", network.FILTER_CHECK.encode()),
                           ("config.json", json.dumps(cfg).encode()), ("ca.pem", ca),
                           ("leaf.pem", leaf), ("leaf.key", key)]:
            await asyncio.to_thread(sbx.files.write, f"{network.FILTER_DIR}/{name}", data)
        # Trust the CA everywhere clients look: the system store (+ update-ca-certificates),
        # a combined bundle for SSL_CERT_FILE & co, and every bundled certifi cacert.pem.
        bundle = f"{network.FILTER_DIR}/bundle.pem"
        res = await self._raw_exec(
            f"set -e; d={network.FILTER_DIR}; sys=''; for f in /etc/ssl/certs/ca-certificates.crt "
            "/etc/pki/tls/certs/ca-bundle.crt /etc/ssl/cert.pem; do [ -s $f ] && { sys=$f; break; }; done; "
            f"{{ [ -n \"$sys\" ] && cat $sys; cat $d/ca.pem; }} > {bundle}; "
            "if [ -d /usr/local/share/ca-certificates ] && command -v update-ca-certificates >/dev/null; then "
            "cp $d/ca.pem /usr/local/share/ca-certificates/hf-jobs-filter.crt && update-ca-certificates >/dev/null 2>&1 || true; "
            "elif [ -n \"$sys\" ]; then cat $d/ca.pem >> $sys; fi; "
            "for f in $(find / -xdev -name cacert.pem -path '*certifi*' 2>/dev/null); do cat $d/ca.pem >> $f; done; "
            "echo bundle-ok",
            cwd="/", user="root", timeout_sec=300)
        if "bundle-ok" not in (res.stdout or ""):
            raise RuntimeError(f"Filter CA install failed: {(res.stderr or '')[-300:]}")
        # Started before confinement, so the proxy itself can reach the web.
        await asyncio.to_thread(
            sbx.run, f"{_FIND_PY}exec $PY {network.FILTER_DIR}/proxy.py {network.FILTER_PORT} {network.FILTER_DIR}/config.json",
            shell=True, cwd="/", background=True,
        )
        wait = await self._raw_exec(
            f"{_FIND_PY}for i in $(seq 1 50); do $PY -c \"import socket;socket.create_connection("
            f"('127.0.0.1',{network.FILTER_PORT}),timeout=1)\" 2>/dev/null && exit 0; sleep 0.2; done; exit 1",
            cwd="/", user="root", timeout_sec=30,
        )
        if wait.return_code != 0:
            raise RuntimeError("Filter proxy did not start")
        loopback = os.environ.get("HF_JOBS_LOOPBACK_PORTS", "8765")
        self._allowed_ports = sorted(set(self._allowed_ports) | {
            network.FILTER_PORT, *(int(p) for p in loopback.split(",") if p)})
        proxy = f"http://127.0.0.1:{network.FILTER_PORT}"
        self._state.env.update({
            "HTTPS_PROXY": proxy, "https_proxy": proxy, "HTTP_PROXY": proxy, "http_proxy": proxy,
            "NO_PROXY": "127.0.0.1,localhost", "no_proxy": "127.0.0.1,localhost",
            "SSL_CERT_FILE": bundle, "REQUESTS_CA_BUNDLE": bundle, "CURL_CA_BUNDLE": bundle,
            "GIT_SSL_CAINFO": bundle, "PIP_CERT": bundle, "NODE_EXTRA_CA_CERTS": f"{network.FILTER_DIR}/ca.pem",
        })

    async def _check_filter(self) -> None:
        """Denied URLs must get 403, others must still work (when the web is reachable)."""
        probes = {}
        glob = self._deny_rules.get("*", [])
        for host, subs in sorted(self._deny_rules.items()):
            if host == "*":
                continue
            h = host.lstrip(".")
            probes[f"https://{h}/{subs[0].strip('/')}"] = "deny"
            if glob and not host.startswith("."):
                probes[f"https://{h}/x/{glob[-1].strip('/')}"] = "deny"
            if not host.startswith("."):  # a bare parent domain may serve nothing
                probes[f"https://{h}/"] = "allow"
        for host in sorted(self._deny_hosts):
            probes[f"https://{host.lstrip('.')}/"] = "deny"
        probes["https://pypi.org/simple/pip/"] = "allow"
        env = {k: v for k, v in self._state.env.items()
               if k.lower().endswith("_proxy") or k == "SSL_CERT_FILE"}
        res = await self._raw_exec(
            f"{_FIND_PY}$PY {network.FILTER_DIR}/check.py " + " ".join(shlex.quote(u) for u in probes),
            cwd="/", env=env, user="root", timeout_sec=180)
        # Drop the check.py script and the probes' log lines: the log is readable from the agent's
        # shell, and the probes spelled out the whole deny list (an agent used it as a map).
        await self._raw_exec(f"rm -f {network.FILTER_DIR}/check.py; : > {network.FILTER_DIR}/denied.log",
                             cwd="/", user="root", timeout_sec=30)
        try:
            got = ast.literal_eval((res.stdout or "").strip().splitlines()[-1])
        except Exception:
            raise RuntimeError(f"Filter check failed: {(res.stdout or '')[-300:]} {(res.stderr or '')[-300:]}")
        leaks = [u for u, want in probes.items() if want == "deny" and got.get(u) != "filtered"]
        if leaks:
            raise RuntimeError(f"URL filter let denied URLs through: { {u: got.get(u) for u in leaks} }")
        broken = {u: got.get(u) for u, want in probes.items()
                  if want == "allow" and not (isinstance(got.get(u), int) and got[u] < 500)}
        if broken and all(got.get(u) == "filtered" for u, want in probes.items() if want == "allow"):
            # Not a flaky web: something else answers on the filter's port, and the agent would have no internet.
            raise RuntimeError("URL filter refuses every allowed URL: the filter proxy is not the one listening on "
                               f"127.0.0.1:{network.FILTER_PORT}")
        if broken:
            # The web itself may be flaky; a denied-but-working filter is still safe.
            self.logger.warning(f"URL filter: allowed probes not OK: {broken}")
        self.logger.info(
            f"Landlock confinement active: TCP only to ports {self._allowed_ports}; web via URL filter "
            f"(denied hosts {sorted(self._deny_hosts)}, rules for {sorted(self._deny_rules)}); probes {got}"
        )

    async def _start_allowlist_proxy(self) -> None:
        if not self._allowed_hosts:
            raise ValueError("network_mode='allowlist' without allowed hosts")
        bad = [h for h in self._allowed_hosts if "*" in h or h.replace(".", "").isdigit()]
        if bad:
            raise ValueError(f"Only exact hostnames are supported in allowlists, not {bad}")
        sbx = self._require()
        await asyncio.to_thread(sbx.files.write, network.PROXY_PATH, network.PROXY_SCRIPT)
        hosts = ",".join(self._allowed_hosts)
        # Started before confinement, so the proxy itself can reach the allowed hosts.
        await asyncio.to_thread(
            sbx.run, f"{_FIND_PY}exec $PY {network.PROXY_PATH} {network.PROXY_PORT} {shlex.quote(hosts)}",
            shell=True, cwd="/", background=True,
        )
        wait = await self._raw_exec(
            f"{_FIND_PY}for i in $(seq 1 50); do $PY -c \"import socket;socket.create_connection("
            f"('127.0.0.1',{network.PROXY_PORT}),timeout=1)\" 2>/dev/null && exit 0; sleep 0.2; done; exit 1",
            cwd="/", user="root", timeout_sec=30,
        )
        if wait.return_code != 0:
            raise RuntimeError("Allowlist proxy did not start")
        loopback = os.environ.get("HF_JOBS_LOOPBACK_PORTS", "8765")
        self._allowed_ports = sorted(set(self._allowed_ports) | {
            network.PROXY_PORT, *(int(p) for p in loopback.split(",") if p)})
        proxy = f"http://127.0.0.1:{network.PROXY_PORT}"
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
            command = (f"exec sh {network.CONFINE_SH_PATH} --ports={ports} "
                       f"sh -c {shlex.quote(command)}")
        return await run_command(sbx, self.logger, command, cwd=cwd, env=env, timeout_sec=timeout_sec)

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
        # Harbor's Docker environment runs every command with `bash -c`; the sandbox runs them with
        # /bin/sh (dash on Debian/Ubuntu). Use bash when the image has it, as Docker does: this
        # also decides what runs a script without a shebang on its first line (Terminal-Bench-Science
        # test.sh files put the canary comment above `#!/bin/bash`, then `set -o pipefail`).
        fallback = command[len("set -o pipefail;"):] if command.startswith("set -o pipefail;") else command
        command = f"if command -v bash >/dev/null 2>&1; then exec bash -c {shlex.quote(command)}; else\n{fallback}\nfi"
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
        if (self._confined and str(target_dir) == "/tests"
                and os.environ.get("HF_JOBS_VERIFIER_NETWORK", "confined") == "public"):
            # Harbor's verifier uploads tests/ right before running test.sh: the agent is done.
            self._confined = False
            self.logger.info("Verifier phase: commands run without network confinement "
                             "(HF_JOBS_VERIFIER_NETWORK=public)")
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
