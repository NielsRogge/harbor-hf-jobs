"""PLE task preparation: let judge-graded verifiers reach the judge (PLE README's documented route).

Judge-graded tasks (`checks-judge`, `rubric`) ship with a no-network verifier. With JUDGE_API_KEY
set, their task.toml gets `network_mode = "allowlist"` + the judge's host under [verifier] and
[verifier.environment]; the task's [verifier.env] then picks up JUDGE_API_KEY / JUDGE_BASE_URL /
JUDGE_MODEL from the Harbor process. Without a key the tasks run unchanged.
"""

from __future__ import annotations

import json
import os
import tomllib
import urllib.parse
import urllib.request
from pathlib import Path

from harbor_hf.judge_tasks import allow_judge

JUDGE_GRADINGS = ("checks-judge", "rubric")


def _judge_preflight(base_url: str, key: str, model: str) -> None:
    req = urllib.request.Request(
        base_url.rstrip("/") + "/chat/completions",
        data=json.dumps({"model": model, "max_tokens": 5,
                         "messages": [{"role": "user", "content": "Reply with: ok"}]}).encode(),
        headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
    )
    try:
        body = json.load(urllib.request.urlopen(req, timeout=120))
    except Exception as e:  # noqa: BLE001 - report any failure the same way
        raise SystemExit(f"Judge preflight failed ({model}): {type(e).__name__}: {str(e)[:300]}")
    if "choices" not in body:
        raise SystemExit(f"Judge preflight failed ({model}): {str(body)[:300]}")


def prepare(task_root: Path, task_ids: list[str], ctx: dict) -> Path:
    key = os.environ.get("JUDGE_API_KEY")
    if not key:
        print("PLE: no JUDGE_API_KEY, judge-graded tasks run with their no-network verifier")
        return task_root
    base = os.environ.setdefault("JUDGE_BASE_URL", "https://api.anthropic.com/v1")
    model = os.environ.setdefault("JUDGE_MODEL", "claude-opus-5-5")
    host = urllib.parse.urlparse(base).hostname
    _judge_preflight(base, key, model)
    print(f"Judge preflight ok: {model} at {host}")
    patched = []
    for t in task_ids:
        path = task_root / t / "task.toml"
        if tomllib.loads(path.read_text()).get("metadata", {}).get("grading") not in JUDGE_GRADINGS:
            continue
        new = allow_judge(path.read_text(), host)
        cfg = tomllib.loads(new)
        for sec in (cfg["verifier"], cfg["verifier"]["environment"]):
            assert sec["network_mode"] == "allowlist" and sec["allowed_hosts"] == [host], t
        path.write_text(new)
        patched.append(t)
    print(f"PLE: judge allowed for {patched}")
    return task_root
