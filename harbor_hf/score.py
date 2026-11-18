"""Benchmark score over all 29 PLE dev tasks from several runs' results/<job>.json.

PLE's score is the mean over tasks of each task's mean reward over its attempts. Our
runs each cover a subset of tasks, so this combines the `results/<job>.json` summaries
that `harbor_hf.live` keeps in the traces dataset (read-only: nothing is uploaded).

    python -m harbor_hf.score --repo huggingface/ple-harbor-traces \\
        --runs ple-zai-org-GLM-5.3-Flash-20261117-173547,ple-...-20261118-110611,...

- --runs is explicit (smoke tests and pilots also live in the dataset). When a task is
  in several runs, the run listed last wins.
- An errored trial (no reward) counts as 0, as a failed attempt does in the benchmark,
  and is flagged. --attempts (default 3) flags tasks with fewer finished trials.
- Tasks of the dev set with no run are listed as missing; the headline covers the full
  29 only when none are missing (it also prints the mean over covered tasks).
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys

from huggingface_hub import HfApi, hf_hub_download

DATASET = "google/physical-engineerings-last-exam"
REVISION = "e0c21fa558c3127785656398e3b3bd7da5e5a5a6"


def dev_tasks(api: HfApi, revision: str) -> list[str]:
    files = api.list_repo_files(DATASET, repo_type="dataset", revision=revision)
    return sorted({f.split("/")[1] for f in files if f.startswith("tasks/") and f.endswith("/task.toml")})


def load_run(repo: str, job: str) -> dict:
    path = hf_hub_download(repo, f"results/{job}.json", repo_type="dataset")
    with open(path) as f:
        return json.load(f)


def combine(runs: list[dict], tasks: list[str], attempts: int) -> dict:
    per_task: dict[str, dict] = {}
    for run in runs:  # later runs override earlier ones
        for task, t in run["tasks"].items():
            scores = list(t["rewards"]) + [0.0] * len(t["errors"])
            per_task[task] = {
                "run": run["job"],
                "mean": statistics.mean(scores) if scores else None,
                "n": len(scores),
                "n_errored": len(t["errors"]),
            }
    rows, flags = [], []
    for task in tasks:
        t = per_task.get(task)
        if t is None:
            flags.append(f"{task}: missing")
            continue
        if t["n"] < attempts:
            flags.append(f"{task}: {t['n']}/{attempts} attempts")
        if t["n_errored"]:
            flags.append(f"{task}: {t['n_errored']} errored trial(s) counted as 0")
        rows.append({"task": task, **t})
    extra = sorted(set(per_task) - set(tasks))
    flags += [f"{t}: not a dev task at this revision (ignored)" for t in extra]
    covered = [r["mean"] for r in rows if r["mean"] is not None]
    return {
        "n_tasks": len(tasks),
        "n_covered": len(covered),
        "score": round(statistics.mean(covered), 4) if len(covered) == len(tasks) else None,
        "mean_over_covered": round(statistics.mean(covered), 4) if covered else None,
        "tasks": sorted(rows, key=lambda r: -(r["mean"] or 0)),
        "flags": flags,
    }


def to_markdown(res: dict) -> str:
    lines = ["| Task | Mean | Attempts | Run |", "|---|---|---|---|"]
    for r in res["tasks"]:
        mean = "—" if r["mean"] is None else f"{r['mean']:.3f}"
        lines.append(f"| {r['task']} | {mean} | {r['n']} | {r['run']} |")
    head = (f"**Score over all {res['n_tasks']} tasks: {res['score']:.3f}**" if res["score"] is not None
            else f"**Incomplete: {res['n_covered']}/{res['n_tasks']} tasks; "
                 f"mean over covered tasks {res['mean_over_covered']}**")
    out = [head, "", *lines]
    if res["flags"]:
        out += ["", "Flags:", *[f"- {f}" for f in res["flags"]]]
    return "\n".join(out)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", required=True, help="traces dataset with results/<job>.json")
    ap.add_argument("--runs", required=True, help="comma-separated job names; later wins")
    ap.add_argument("--attempts", type=int, default=3)
    ap.add_argument("--revision", default=REVISION, help="PLE dataset commit")
    ap.add_argument("--json", action="store_true", help="print JSON instead of markdown")
    args = ap.parse_args()
    api = HfApi()
    runs = [load_run(args.repo, j) for j in args.runs.split(",") if j]
    res = combine(runs, dev_tasks(api, args.revision), args.attempts)
    print(json.dumps(res, indent=1) if args.json else to_markdown(res))
    sys.exit(0 if res["score"] is not None and not res["flags"] else 2)


if __name__ == "__main__":
    main()
