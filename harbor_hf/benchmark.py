"""Benchmark profiles: what differs between Harbor benchmarks run on the Hub.

A profile is a YAML file in harbor_hf/benchmarks/ (or any path) that says where the tasks
come from, how to prepare them, which sandbox and agent defaults to use, how to score a run and
where traces go. harbor_hf.run and harbor_hf.scoring read it; the sandbox backend
(harbor_hf.hf_jobs) stays benchmark-agnostic and is configured only through HF_JOBS_* variables.

    name: ple
    title: Physical-Engineering's Last Exam
    source:                       # where the Harbor task dirs come from
      type: hf                    # hf: a Hub repo with <tasks_dir>/<task>/task.toml
      repo: google/physical-engineerings-last-exam
      repo_type: dataset
      revision: 9ca4de8...        # pinned commit or tag (DATASET_REVISION overrides)
      tasks_dir: tasks
      # nested: true            # tasks sit deeper (tasks/<domain>/<field>/<task>/); ids are leaf names
      # type: harbor_hub          # a Harbor Hub dataset, e.g. silrlab/long-horizon-terminal-bench-2.0
      # dataset: org/name
    prepare: harbor_hf.benchmarks.ple:prepare   # optional hook(task_root, task_ids, ctx) -> task_root
    sandbox:                      # defaults for HF_JOBS_* (env vars set by the user win)
      HF_JOBS_SERVICE_PORTS: 5000-5020,5432
    env:                          # other env vars for the run (harness settings), same rule
      HB_VERIFIER_FEEDBACK_MODE: binary
    agents:                       # per-harness defaults; env vars (MAX_TURNS, ...) override
      terminus-2: {max_turns: 150}
      codex: {version: 0.162.1, reasoning_effort: high}
    harbor:                       # Harbor job-config fields (timeout_multiplier, quiet,
                                  # environment_build_timeout_multiplier, ...) plus the agent's
      override_timeout_sec: 10800 # override_timeout_sec
    scoring:
      metric: mean                # mean: mean over tasks of the per-task mean reward
                                  # solved: count of tasks whose reward >= threshold
      threshold: 0.95
      subsets: {}                 # name -> list of task ids or a regex, reported separately
      task_sets: {}               # name -> fixed list of task ids: TASKS=set:NAME[:I/N] runs it
                                  # (part I of N), `harbor_hf.scoring --task-set NAME` scores it
    traces:
      repo: OpenEvals/ple-harbor-traces
      job_prefix: ple
      card: harbor_hf/dataset_card.md   # README of a new traces dataset
    defaults: {tasks: all, n_attempts: 3, n_concurrent: 29, model_id: ..., provider: ...,
               skip_unsupported: false}

String values may use {namespace} (HF_JOBS_NAMESPACE) and {revision} placeholders, and
${VAR:-default} for environment variables (a value that is only such a reference keeps its
number type: "${MAX_TOKENS:-32768}" -> 32768). {task} is left for the backend (per-task image
templates). In agent kwargs, a value that expands to "" or "default" is not sent.
"""

from __future__ import annotations

import importlib
import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import yaml

PROFILES_DIR = Path(__file__).with_name("benchmarks")


@dataclass
class Profile:
    name: str
    title: str = ""
    source: dict[str, Any] = field(default_factory=dict)
    prepare: str | None = None
    sandbox: dict[str, Any] = field(default_factory=dict)
    env: dict[str, Any] = field(default_factory=dict)
    agents: dict[str, dict[str, Any]] = field(default_factory=dict)
    harbor: dict[str, Any] = field(default_factory=dict)
    scoring: dict[str, Any] = field(default_factory=dict)
    traces: dict[str, Any] = field(default_factory=dict)
    defaults: dict[str, Any] = field(default_factory=dict)
    path: Path | None = None

    # ------------------------------------------------------------------ source

    @property
    def source_type(self) -> str:
        return self.source.get("type", "hf")

    @property
    def revision(self) -> str | None:
        return os.environ.get("DATASET_REVISION") or expand(self.source.get("revision"))

    def fmt(self, value: Any) -> Any:
        """Expand ${VAR:-default}, fill {namespace} / {revision}; leave {task} for the backend.

        Recurses into dicts and lists.
        """
        if isinstance(value, dict):
            return {k: self.fmt(v) for k, v in value.items()}
        if isinstance(value, list):
            return [self.fmt(v) for v in value]
        value = expand(value)
        if not isinstance(value, str):
            return value
        ns = os.environ.get("HF_JOBS_NAMESPACE") or os.environ.get("HF_BILL_TO") or "huggingface"
        rev = self.revision or ""
        return value.replace("{namespace}", ns).replace("{revision}", rev).replace("{revision7}", rev[:7])

    def task_ids(self) -> list[str]:
        """All task ids of the pinned source (hf sources only; [] when unknown)."""
        if self.source_type != "hf":
            return list(self.source.get("task_ids") or [])
        from huggingface_hub import HfApi
        from huggingface_hub.hf_api import RepoFolder

        tasks_dir = self.source.get("tasks_dir", "tasks").strip("/")
        files = HfApi().list_repo_tree(
            self.source["repo"], repo_type=self.source.get("repo_type", "dataset"),
            revision=self.revision, path_in_repo=tasks_dir,
        )
        if self.source.get("nested"):  # tasks/<domain>/<field>/<task>/task.toml
            files = HfApi().list_repo_tree(
                self.source["repo"], repo_type=self.source.get("repo_type", "dataset"),
                revision=self.revision, path_in_repo=tasks_dir, recursive=True,
            )
            return sorted(f.path.rsplit("/", 2)[-2] for f in files if f.path.endswith("/task.toml"))
        # Task directories only: DeepSWE also keeps dataset.toml and manifests in tasks/.
        return sorted(f.path.rsplit("/", 1)[-1] for f in files if isinstance(f, RepoFolder))

    # ------------------------------------------------------------------ hooks

    def prepare_hook(self) -> Callable | None:
        if not self.prepare:
            return None
        module, _, attr = self.prepare.partition(":")
        return getattr(importlib.import_module(module), attr)

    def agent_defaults(self, agent: str) -> dict[str, Any]:
        return dict(self.agents.get(agent) or {})

    def default(self, key: str, fallback: Any = None) -> Any:
        return self.defaults.get(key, fallback)

    def task_set(self, spec: str) -> list[str]:
        """Resolve `set:NAME` or `set:NAME:I/N` (part I of N, every N-th task from I) to task ids."""
        name, _, part = spec.removeprefix("set:").partition(":")
        sets = self.scoring.get("task_sets") or {}
        if name not in sets:
            raise SystemExit(f"Unknown task set {name!r}; the profile has {sorted(sets)}")
        ids = list(sets[name])
        if part:
            i, n = (int(x) for x in part.split("/"))
            if not 1 <= i <= n:
                raise SystemExit(f"Bad task-set part {part!r}: want I/N with 1 <= I <= N")
            ids = ids[i - 1::n]
        return ids


_REF = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)(?::-([^}]*))?\}")


def expand(value: Any) -> Any:
    """${VAR} / ${VAR:-default} from the environment; a lone reference keeps its number type."""
    if not isinstance(value, str) or "${" not in value:
        return value
    out = _REF.sub(lambda m: os.environ.get(m.group(1)) or (m.group(2) or ""), value)
    if _REF.fullmatch(value):
        for typ in (int, float):
            try:
                return typ(out)
            except ValueError:
                pass
    return out


def load(name_or_path: str) -> Profile:
    """Load a profile by name (harbor_hf/benchmarks/<name>.yaml) or by path."""
    p = Path(name_or_path)
    if not p.suffix:
        p = PROFILES_DIR / f"{name_or_path.replace('-', '_')}.yaml"
    if not p.exists():
        known = sorted(x.stem for x in PROFILES_DIR.glob("*.yaml"))
        raise SystemExit(f"Unknown benchmark {name_or_path!r}; known: {known}")
    data = yaml.safe_load(p.read_text()) or {}
    known_keys = set(Profile.__dataclass_fields__) - {"path"}
    unknown = set(data) - known_keys
    if unknown:
        raise SystemExit(f"{p}: unknown profile keys {sorted(unknown)}")
    return Profile(**data, path=p)


def available() -> list[str]:
    return sorted(x.stem for x in PROFILES_DIR.glob("*.yaml"))
