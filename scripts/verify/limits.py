"""Refresh scripts/verify/agent_limits.json: each task's [agent] timeout_sec at the benchmark's pinned revision.

    python -m scripts.verify.limits          # reads the task.toml files from the Hub (needs read access), writes the JSON

Only the numbers and task names are stored (no task content). The idle rule needs them: a job is idle only once every
running trial is past its agent limit (x TIMEOUT_MULTIPLIER) + 30 min.
"""
from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path

OUT = Path(__file__).with_name("agent_limits.json")


def parse_limit(toml_text: str) -> float | None:
    m = re.search(r"^\[agent\]\s*$(.*?)(?=^\[|\Z)", toml_text, re.S | re.M)
    t = re.search(r"timeout_sec\s*=\s*([\d.]+)", m.group(1)) if m else None
    return float(t.group(1)) if t else None


def main() -> None:
    from huggingface_hub import HfApi, hf_hub_download

    old = json.loads(OUT.read_text())
    api = HfApi()
    for bench, src in old["_source"].items():
        repo, rev = src.split("@")
        limits = {}
        for f in api.list_repo_files(repo, repo_type="dataset", revision=rev):
            if f.endswith("task.toml"):
                limits[f.split("/")[-2]] = parse_limit(Path(hf_hub_download(repo, f, repo_type="dataset", revision=rev)).read_text())
        default = Counter(limits.values()).most_common(1)[0][0]
        old[bench] = {"default": default, "tasks": {k: v for k, v in sorted(limits.items()) if v != default}}
        print(bench, len(limits), "tasks, default", default)
    OUT.write_text(json.dumps(old, indent=1) + "\n")


if __name__ == "__main__":
    main()
