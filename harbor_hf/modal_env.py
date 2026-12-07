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
  which has no Dockerfile for these tasks. As the PLE kit builds it, the grader image is the
  task's own image (Harbor uploads tests/ to /tests before grading), so it is built from
  environment/ -- the same Modal image as the agent's, served from Modal's cache.
- Sandboxes get the tags ``hf.run`` (MODAL_RUN_TAG, the run's job name) and ``hf.kind``
  (agent/verifier) for cost attribution.

``image_for(environment_dir)`` returns the exact Image a sandbox would use, so
``harbor_hf.modal_prebuild`` can build every image once before the trials start.
"""

from __future__ import annotations

import hashlib
import os
import tempfile
import tomllib
from pathlib import Path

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
    return Image.from_dockerfile(dockerfile_for(context), context_dir=context)


class ModalEnvironment(_HarborModalEnvironment):
    def __init__(self, environment_dir: Path, *args, labels: dict[str, str] | None = None, **kwargs):
        labels = dict(labels or {})
        if os.environ.get("MODAL_RUN_TAG"):
            labels.setdefault("hf.run", os.environ["MODAL_RUN_TAG"][:63])
        labels.setdefault("hf.kind", "verifier" if Path(environment_dir).name == "tests" else "agent")
        super().__init__(environment_dir, *args, labels=labels, **kwargs)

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
        context = task_image_context(self.environment_dir)
        if context is None:
            return await super().start(force_build)
        # Harbor's direct strategy builds Image.from_dockerfile(definition, context_dir=
        # environment_dir); point environment_dir at environment/ for the build only.
        tests_dir = self.environment_dir
        self.environment_dir = context
        try:
            return await super().start(force_build)
        finally:
            self.environment_dir = tests_dir
