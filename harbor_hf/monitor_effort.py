"""The reasoning effort an eval job runs at, as the eval-jobs-monitor Space shows it (its Effort column).

Standalone (stdlib only): the Space (OpenEvals/eval-jobs-monitor) runs this file as monitor_effort.py next to app.py, with
effort_table.json written by scripts/build_monitor_effort.py from harbor_hf/models.yaml and harbor_hf/reasoning_effort.py.
The label depends on the job's env alone, so live, queued and ended jobs of one run get the same one:

    1. REASONING_EFFORT in the env (not "default"): that level. Pi sends it with every request; the job's effort preflight
       checks the served template turns it into that level (harbor_hf/reasoning_effort.py).
    2. Otherwise the model's own default (reasoning_effort.received): the base model's template default for a local
       server (LEVELS), "none" when its template has no effort setting, "default (provider)" for an API row (GLM-5.4: max).
    3. A model the table does not know, with no REASONING_EFFORT: "?" (never a guess).
"""
from __future__ import annotations

import json
import os

LEVELS = ("low", "medium", "high", "xhigh", "max")  # the leaderboard's EFFORT_LABELS
NONE = "none"  # the template has no effort setting
PROVIDER = "default (provider)"  # API row without REASONING_EFFORT: the provider's default, not readable
UNKNOWN = "?"
# Env keys naming the model a local server loads (as the monitor's model_of); MODEL_ID alone is an API row.
LOCAL_KEYS = ("GGUF_REPO", "VLLM_MODEL", "EXL3_MODEL", "FERMION_REPO", "FERMION_MODEL", "SGLANG_MODEL", "BASALT_MODEL",
              "STRATA_MODEL")


def load(path: str | None = None) -> dict:
    """effort_table.json next to this file (or at path); {} if missing, so the monitor still starts."""
    path = path or os.path.join(os.path.dirname(os.path.abspath(__file__)), "effort_table.json")
    try:
        with open(path) as f:
            return json.load(f)
    except (OSError, ValueError):
        return {}


def model_repo(env: dict) -> tuple[str | None, bool]:
    """(the model repo or id the job serves, whether it is an API row)."""
    for k in LOCAL_KEYS:
        if env.get(k):
            return env[k], False
    return env.get("MODEL_ID") or None, bool(env.get("MODEL_ID"))


def effort_label(env: dict, table: dict) -> str:
    env = env or {}
    explicit = (env.get("REASONING_EFFORT") or "").strip().lower()
    if explicit and explicit != "default":
        return explicit
    # Local mini-swe-agent runs: harbor_hf.qwen.template_kwargs picks the effort from the model alias.
    if env.get("AGENT") == "mini-swe-agent" and env.get("GGUF_REPO"):
        alias = env.get("MODEL_ID") or ""
        if alias.startswith("Qwen4-35B-A3B-"):
            return "xhigh" if alias.endswith("-xhigh") else "high"
        if alias.startswith("Qwen3.8-Flash-Next-"):
            return "xhigh"
    repo, api = model_repo(env)
    entry = (table.get("repos") or {}).get(repo or "")
    if entry is None:
        return PROVIDER if api else UNKNOWN
    return entry["api" if api else "local"]
