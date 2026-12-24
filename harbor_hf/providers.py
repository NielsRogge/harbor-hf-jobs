"""Small adjustments to Harbor's own sandbox backends (SANDBOX=modal | e2b | daytona in harbor_hf.run).

ModalEnvironment: decodes command output with replacement characters instead of failing the
trial on invalid UTF-8.

E2B drops the image's ENV: RUN steps of a template build always see the default PATH, and
commands in a running sandbox get neither the image's PATH nor its other ENV variables. 33 of 66
Terminal-Bench tasks set PATH, a virtualenv or similar there, so the agent and the grader would
run without the tools the image provides. prepare_e2b_dockerfile exports PATH in every RUN
step, and E2BEnvironment passes the image's final environment (base image config + the
Dockerfile's ENV lines) to every command.

E2BEnvironment: builds templates without E2B's layer cache (it served stale layers). Harbor 0.20.0 always asks E2B for a 24 h sandbox, which E2B's free Hobby tier
refuses ("Timeout cannot be greater than 1 hours"), so every trial would fail at creation. This
subclass asks for E2B_SANDBOX_TIMEOUT_SEC instead (default 3600, the Hobby maximum; Pro allows
86400). A trial still running when the sandbox expires fails.
"""

from __future__ import annotations

import asyncio
import hashlib
import inspect
import os
from pathlib import Path

from harbor.models.task.config import NetworkMode
from e2b.template.types import TemplateBuildStatus
from harbor.environments.e2b import AsyncSandbox, AsyncTemplate, E2BEnvironment as _E2BEnvironment, Template


class E2BEnvironment(_E2BEnvironment):
    _image_env: dict[str, str] | None = None

    def _dockerfile_env(self) -> dict[str, str]:
        if self._image_env is None:
            df = self._environment_definition_path
            self._image_env = dockerfile_env(df) if df.exists() else {}
            self.logger.debug(f"E2B: image env for {df}: {sorted(self._image_env)}")
        return self._image_env

    _build_locks: dict[str, asyncio.Lock] = {}

    async def _does_template_exist(self) -> bool:
        """Harbor checks only that the alias exists, but a failed build leaves the alias with its
        ``default`` tag on the failed build, so every later trial fails at sandbox creation
        ("tag 'default' does not exist"). Count the template only if a build of it is READY."""
        name = self._template_name
        if not await AsyncTemplate.alias_exists(name):
            return False
        builds = AsyncTemplate.list_builds(name, statuses=[TemplateBuildStatus.READY], limit=1)
        if inspect.isawaitable(builds):
            builds = await builds
        items = builds.next_items()
        if inspect.isawaitable(items):
            items = await items
        return bool(items)

    async def _create_template(self):
        """One build per template at a time (the attempts of a task start together), re-checked
        under the lock, and with skip_cache: E2B's layer cache served a COPY layer without its file
        (``/tmp/uv: No such file or directory`` in fin-saccr-rwa's grader build, which builds
        cleanly without the cache)."""
        lock = self._build_locks.setdefault(self._template_name, asyncio.Lock())
        async with lock:
            if await self._does_template_exist():
                return
            await self._build_template()

    async def _build_template(self):
        if self.task_env_config.docker_image:
            template = Template().from_image(image=self.task_env_config.docker_image)
        else:
            template = Template(file_context_path=str(self.environment_dir)).from_dockerfile(
                dockerfile_content_or_path=str(self._environment_definition_path))
        sizes = {k: v for k, v in (("cpu_count", self._effective_cpus),
                                   ("memory_mb", self._effective_memory_mb)) if v is not None}
        await AsyncTemplate.build(template=template, alias=self._template_name, skip_cache=True, **sizes)

    async def _dispatch_command(self, command, *, cwd, env, timeout_sec, user):
        merged = {**self._dockerfile_env(), **(env or {})}
        return await super()._dispatch_command(command, cwd=cwd, env=merged or None,
                                               timeout_sec=timeout_sec, user=user)

    async def _create_sandbox(self):
        self._sandbox = await AsyncSandbox.create(
            template=self._template_name,
            metadata={"environment_name": self.environment_name, "session_id": self.session_id},
            envs=self._startup_env(),
            timeout=int(os.environ.get("E2B_SANDBOX_TIMEOUT_SEC", "3600")),
            allow_internet_access=self.network_policy.network_mode != NetworkMode.NO_NETWORK,
            network=self._sandbox_create_network_options(),
        )


# ---------------------------------------------------------------- COPY --from=<image> for E2B

_FROM_DIR = "_copy_from_image"  # inside each build context; not a dot-dir, so build tools keep it


def _logical_lines(text: str) -> list[str]:
    """Dockerfile lines with backslash continuations joined (comments dropped inside them)."""
    out, cur = [], ""
    for raw in text.splitlines():
        if cur and raw.lstrip().startswith("#"):
            continue
        if raw.rstrip().endswith("\\"):
            cur += raw.rstrip()[:-1] + " "
            continue
        out.append(cur + raw)
        cur = ""
    if cur:
        out.append(cur)
    return out


def _env_pairs(args: str) -> list[tuple[str, str]]:
    """``ENV K=V K2="a b"`` or the legacy ``ENV K value with spaces``."""
    import shlex

    first = args.split(None, 1)
    if first and "=" not in first[0]:
        return [(first[0], first[1].strip() if len(first) > 1 else "")]
    return [tuple(t.split("=", 1)) for t in shlex.split(args, posix=True) if "=" in t]


def _base_env(dockerfile: Path) -> dict[str, str]:
    """``Env`` of the FROM image (parse_ref fills in Docker Hub for bare names); {} if FROM
    uses a build arg."""
    from harbor_hf.image_files import image_config

    for line in _logical_lines(dockerfile.read_text()):
        tokens = line.split()
        if tokens and tokens[0].upper() == "FROM":
            ref = next(t for t in tokens[1:] if not t.startswith("--"))
            if "$" in ref:
                return {}
            env = image_config(ref).get("Env") or []
            return dict(e.split("=", 1) for e in env if "=" in e)
    return {}


def dockerfile_env(dockerfile: Path) -> dict[str, str]:
    """The environment a container of this (single-stage) Dockerfile starts with."""
    from harbor_hf.dockerfile_replay import substitute

    env = _base_env(dockerfile)
    for line in _logical_lines(dockerfile.read_text()):
        tokens = line.split(None, 1)
        if len(tokens) == 2 and tokens[0].upper() == "ENV":
            for k, v in _env_pairs(tokens[1]):
                env[k] = substitute(v, env)
    return env


def _export_path(dockerfile: Path) -> int:
    """Prefix shell-form RUN steps after an ``ENV PATH`` with ``export PATH=...;``."""
    import shlex

    from harbor_hf.dockerfile_replay import substitute

    lines, env, n = _logical_lines(dockerfile.read_text()), None, 0
    for i, line in enumerate(lines):
        tokens = line.split(None, 1)
        if len(tokens) < 2:
            continue
        op = tokens[0].upper()
        if op == "ENV":
            for k, v in _env_pairs(tokens[1]):
                if env is None:
                    env = _base_env(dockerfile)
                env[k] = substitute(v, env)
        elif op == "RUN" and env and "PATH" in env and not tokens[1].lstrip().startswith(("[", "<<", "--")):
            lines[i] = f"RUN export PATH={shlex.quote(env['PATH'])}; {tokens[1]}"
            n += 1
    if n:
        dockerfile.write_text("\n".join(lines) + "\n")
    return n


def inline_copy_from(dockerfile: Path) -> int:
    """Rewrite ``COPY --from=<image> src... dst`` into a local ``COPY`` of the same files.

    Harbor's E2B backend rejects every ``COPY --from`` (E2B's template builder has no
    multi-stage support), and Terminal-Bench pulls binaries this way, e.g.
    ``COPY --from=ghcr.io/astral-sh/uv@sha256:... /uv /tmp/uv`` in 65 of 66 grader images.
    The files are pulled from the registry (harbor_hf.image_files, the same puller the HF
    Jobs backend uses) into the build context, so the image gets the same bytes. ``--from``
    a build stage is left alone (the build then fails as before). Returns the number of
    rewritten instructions.
    """
    import shlex
    import shutil

    from harbor_hf.image_files import fetch_image_paths, is_image_ref

    lines, n = _logical_lines(dockerfile.read_text()), 0
    for i, line in enumerate(lines):
        tokens = line.split()
        if not tokens or tokens[0].upper() != "COPY" or "[" in line:
            continue
        flags = [t for t in tokens[1:] if t.startswith("--")]
        args = [t for t in tokens[1:] if not t.startswith("--")]
        src_flag = next((f for f in flags if f.startswith("--from=")), None)
        if not src_flag or not is_image_ref(ref := src_flag.split("=", 1)[1]):
            continue
        *srcs, dest = args
        rootfs = fetch_image_paths(ref, srcs)
        key = hashlib.sha256(ref.encode()).hexdigest()[:12]
        local = []
        for s in srcs:
            rel = s.lstrip("/")
            target = dockerfile.parent / _FROM_DIR / key / rel
            target.parent.mkdir(parents=True, exist_ok=True)
            src = rootfs / rel
            if src.is_dir() and not src.is_symlink():
                shutil.copytree(src, target, symlinks=True, dirs_exist_ok=True)
            else:
                shutil.copy2(src, target, follow_symlinks=False)
            local.append(f"{_FROM_DIR}/{key}/{rel}")
        kept = [f for f in flags if f != src_flag]
        lines[i] = " ".join(["COPY", *kept, *map(shlex.quote, local), dest])
        n += 1
    if n:
        dockerfile.write_text("\n".join(lines) + "\n")
    return n


def inline_copy_from_tasks(root: Path, ids: list[str]) -> None:
    """Make every task's agent and grader Dockerfile build on E2B: inline ``COPY --from=<image>``
    and export PATH in RUN steps."""
    copies = paths = 0
    for t in ids:
        for sub in ("environment", "tests"):
            df = root / t / sub / "Dockerfile"
            if df.exists():
                copies += inline_copy_from(df)
                paths += _export_path(df)
    print(f"E2B: inlined {copies} COPY --from=<image> instruction(s); exported PATH in {paths} RUN step(s)")


# ---------------------------------------------------------------- Modal

from harbor.environments.modal import ExecResult, ModalEnvironment as _ModalEnvironment, _cached_env_secret  # noqa: E402


class ModalEnvironment(_ModalEnvironment):
    """Harbor's Modal backend reads command output as strict UTF-8, so one invalid byte in a
    command's output (e.g. a compose task's logs) kills the trial with UnicodeDecodeError.
    Read bytes and decode with replacement characters instead."""

    async def _sdk_exec(self, command, cwd=None, env=None, timeout_sec=None, shell="bash", login=False):
        env = self._merge_env(env)
        if not self._sandbox:
            raise RuntimeError("Sandbox not found. Please start the environment first.")
        process = await self._sandbox.exec.aio(
            shell, "-lc" if login else "-c", command, workdir=cwd,
            secrets=[_cached_env_secret(env)] if env else [], timeout=timeout_sec, text=False,
        )
        stdout = await process.stdout.read.aio()
        stderr = await process.stderr.read.aio()
        return_code = await process.wait.aio()
        return ExecResult(stdout=stdout.decode("utf-8", "replace"),
                          stderr=stderr.decode("utf-8", "replace"), return_code=return_code)
