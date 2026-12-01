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
      # type: harbor_hub          # a Harbor Hub dataset, e.g. silrlab/long-horizon-terminal-bench-2.0
      # dataset: org/name
    prepare: harbor_hf.benchmarks.ple:prepare   # optional hook(task_root, task_ids, ctx) -> task_root
    sandbox:                      # defaults for HF_JOBS_* (env vars set by the user win)
      HF_JOBS_SERVICE_PORTS: 5000-5020,5432
    agents:                       # per-harness defaults; env vars (MAX_TURNS, ...) override
      terminus-2: {max_turns: 150}
      codex: {version: 0.162.1, reasoning_effort: high}
    harbor: {override_timeout_sec: null, timeout_multiplier: 1.0}
    scoring:
      metric: mean                # mean: mean over tasks of the per-task mean reward
                                  # solved: count of tasks whose reward >= threshold
      threshold: 0.95
      subsets: {}                 # name -> list of task ids or a regex, reported separately
    traces:
      repo: OpenEvals/ple-harbor-traces
      job_prefix: ple
    defaults: {tasks: all, n_attempts: 3, n_concurrent: 29, model_id: ..., provider: ...}

String values may use {namespace} (HF_JOBS_NAMESPACE) and {revision} placeholders; {task} is left
for the backend (per-task image templates).
"""

from __future__ import annotations

import importlib
import os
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
        return os.environ.get("DATASET_REVISION") or self.source.get("revision")

    def fmt(self, value: Any) -> Any:
        """Fill {namespace} / {revision} placeholders; leave {task} for the backend."""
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

        tasks_dir = self.source.get("tasks_dir", "tasks").strip("/")
        files = HfApi().list_repo_tree(
            self.source["repo"], repo_type=self.source.get("repo_type", "dataset"),
            revision=self.revision, path_in_repo=tasks_dir,
        )
        return sorted(f.path.rsplit("/", 1)[-1] for f in files if not f.path.endswith(".md"))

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
