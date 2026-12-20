"""Terminal-Bench 2.1 preparation: internet through a URL filter for in-sandbox agents.

Every TB 2.1 task sets ``allow_internet = true`` (agents install packages with apt, pip, CRAN).
In-sandbox agents (Pi, codex, mini-swe-agent) reach the model through the loopback relay, and the
relay confines the sandbox to its own port (harbor_hf/hf_jobs.py), so without this hook those runs
are offline: in the first Pi pilot, 5 of 7 trials failed because nothing could be installed.

This hook sets HF_JOBS_URL_DENYLIST, which puts public agent envs in the "filtered" network mode:
the web through a loopback proxy (HTTP and HTTPS only), except the benchmark's own sources and
solutions (github.com/harbor-framework/terminal-bench-2-1, the laude-institute repos, the Hub
mirror, tbench.ai) and the mirrors, code-search engines and fetch proxies LHTB's filter refuses.
TB21_URL_FILTER=0, or HF_JOBS_URL_DENYLIST set beforehand (to "" for unfiltered internet),
disables it.
"""

from __future__ import annotations

import os
from pathlib import Path

from harbor_hf.benchmarks.lhtb import CODE_HOSTS, DENY_HOSTS

MARKERS = ["terminal-bench", "terminal_bench", "terminalbench", "tbench", "harborframework",
           "harbor-framework", "laude-institute"]
HOSTS = [".tbench.ai", ".harborframework.com"]


def url_denylist(task_ids: list[str]) -> str:
    deny = list(DENY_HOSTS) + HOSTS + [f"{h}/{m}" for h in CODE_HOSTS for m in MARKERS]
    # Forks and published trajectories carry the task names in their paths: only distinctive
    # ones, so ordinary package URLs still pass.
    deny += [f"*/{t}" for t in task_ids if len(t) >= 12]
    return ",".join(deny)


def prepare(task_root: Path, task_ids: list[str], ctx: dict) -> Path:
    if os.environ.get("TB21_URL_FILTER", "1") == "1" and "HF_JOBS_URL_DENYLIST" not in os.environ:
        all_ids = sorted(p.parent.name for p in task_root.glob("*/task.toml"))
        os.environ["HF_JOBS_URL_DENYLIST"] = url_denylist(all_ids)
        print(f"TB 2.1: URL filter on ({os.environ['HF_JOBS_URL_DENYLIST'].count(',') + 1} rules)")
    else:
        print("TB 2.1: URL filter off")
    return task_root
