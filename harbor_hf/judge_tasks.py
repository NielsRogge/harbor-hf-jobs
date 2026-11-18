"""Prepare a local copy of PLE tasks whose judge-graded verifiers may reach the judge.

PLE's judge-graded tasks (`checks-judge` and `rubric`) ship with `network_mode = "no-network"` for the verifier.
As the dataset README describes, they are run from a local copy whose task.toml allows
the judge's host under both [verifier] and [verifier.environment]. Other tasks are
copied unchanged.

    python -m harbor_hf.judge_tasks --tasks a,b,c --judge-host api.anthropic.com --out ple
    # then: harbor run -p ple/tasks -i a -i b -i c ...
"""

from __future__ import annotations

import argparse
import re
import tomllib
from pathlib import Path

from huggingface_hub import snapshot_download

DATASET = "google/physical-engineerings-last-exam"


def allow_judge(toml_text: str, host: str) -> str:
    """Set network_mode=allowlist + allowed_hosts=[host] in the verifier sections only."""
    out, section = [], None
    for line in toml_text.splitlines():
        header = re.match(r"^\s*\[([^\]]+)\]\s*$", line)
        if header:
            section = header.group(1).strip()
        if section in ("verifier", "verifier.environment") and re.match(
            r'^\s*network_mode\s*=\s*"no-network"\s*$', line
        ):
            out.append('network_mode = "allowlist"')
            out.append(f'allowed_hosts = ["{host}"]')
            continue
        out.append(line)
    return "\n".join(out) + "\n"


def prepare(tasks: list[str], judge_host: str, out: Path, revision: str | None) -> list[str]:
    snapshot_download(
        DATASET, repo_type="dataset", local_dir=out, revision=revision,
        allow_patterns=[f"tasks/{t}/**" for t in tasks],
    )
    patched = []
    for t in tasks:
        path = out / "tasks" / t / "task.toml"
        cfg = tomllib.loads(path.read_text())
        if cfg.get("metadata", {}).get("grading") not in ("checks-judge", "rubric"):
            continue
        new = allow_judge(path.read_text(), judge_host)
        new_cfg = tomllib.loads(new)
        for sec in (new_cfg["verifier"], new_cfg["verifier"]["environment"]):
            assert sec["network_mode"] == "allowlist" and sec["allowed_hosts"] == [judge_host], t
        path.write_text(new)
        patched.append(t)
    return patched


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", required=True, help="comma-separated task ids")
    ap.add_argument("--judge-host", required=True)
    ap.add_argument("--out", type=Path, default=Path("ple"))
    ap.add_argument("--revision", default=None, help="dataset commit (default: main)")
    args = ap.parse_args()
    tasks = [t for t in args.tasks.split(",") if t]
    patched = prepare(tasks, args.judge_host, args.out, args.revision)
    print(f"Prepared {len(tasks)} task(s) in {args.out}/tasks; judge allowed for: {patched}")


if __name__ == "__main__":
    main()
