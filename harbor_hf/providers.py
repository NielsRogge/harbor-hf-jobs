"""Small adjustments to Harbor's own sandbox backends (SANDBOX=modal | e2b | daytona in harbor_hf.run).

E2BEnvironment: Harbor 0.20.0 always asks E2B for a 24 h sandbox, which E2B's free Hobby tier
refuses ("Timeout cannot be greater than 1 hours"), so every trial would fail at creation. This
subclass asks for E2B_SANDBOX_TIMEOUT_SEC instead (default 3600, the Hobby maximum; Pro allows
86400). A trial still running when the sandbox expires fails.
"""

from __future__ import annotations

import hashlib
import os
from pathlib import Path

from harbor.models.task.config import NetworkMode
from harbor.environments.e2b import AsyncSandbox, E2BEnvironment as _E2BEnvironment


class E2BEnvironment(_E2BEnvironment):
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
    """inline_copy_from on every task's agent and grader Dockerfiles."""
    total = 0
    for t in ids:
        for sub in ("environment", "tests"):
            df = root / t / sub / "Dockerfile"
            if df.exists():
                total += inline_copy_from(df)
    print(f"E2B: inlined {total} COPY --from=<image> instruction(s) into build contexts")
