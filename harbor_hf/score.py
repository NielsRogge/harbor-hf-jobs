"""Combine per-run results/<job>.json files from the traces dataset into one benchmark score.

    python -m harbor_hf.score --repo huggingface/ple-harbor-traces \
        JOB_A JOB_B ... [--prefer JOB_X:task1,task2] [--extra JOB_Y:task]

Each task takes its rewards from the *last* listed run that scored it, unless `--prefer`
pins it to a run. `--extra JOB:task` appends that run's rewards for the task (e.g. a re-run of
one attempt that failed for infrastructure reasons); `--drop JOB:task=value` removes one reward
(an infrastructure-killed trial that was still graded, when its re-run replaces it). Harbor trial names truncate long task
names, so result keys are matched to dataset task ids by prefix. Score = mean over tasks of
the per-task mean reward. Prints a markdown table.
"""

from __future__ import annotations

import argparse
import json

from huggingface_hub import HfApi, hf_hub_download

DATASET = "google/physical-engineerings-last-exam"
REVISION = "e0c21fa558c3127785656398e3b3bd7da5e5a5a6"


def task_ids() -> list[str]:
    files = HfApi().list_repo_tree(DATASET, repo_type="dataset", revision=REVISION, path_in_repo="tasks")
    return sorted(f.path.split("/", 1)[1] for f in files)


def load(repo: str, job: str) -> dict[str, list[float]]:
    path = hf_hub_download(repo, f"results/{job}.json", repo_type="dataset", force_download=True)
    return {t: [r for r in v.get("rewards", []) if r is not None]
            for t, v in json.load(open(path))["tasks"].items()}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", required=True)
    ap.add_argument("jobs", nargs="+")
    ap.add_argument("--prefer", action="append", default=[])
    ap.add_argument("--extra", action="append", default=[])
    ap.add_argument("--drop", action="append", default=[],
                    help="JOB:task=reward: drop one reward of that value from that run (e.g. a trial "
                         "graded after an infrastructure failure killed its agent, re-run elsewhere)")
    a = ap.parse_args()
    ids = task_ids()

    def full(name: str) -> str:
        m = [t for t in ids if t == name] or [t for t in ids if t.startswith(name)]
        if len(m) != 1:
            raise SystemExit(f"cannot map result key {name!r} to a task id: {m}")
        return m[0]

    runs = {j: {full(t): r for t, r in load(a.repo, j).items()} for j in a.jobs}
    for spec in a.drop:
        j, rest = spec.split(":", 1)
        t, v = rest.split("=", 1)
        lst = runs[j][full(t)]
        lst.remove(next(x for x in lst if abs(x - float(v)) < 1e-9))
    for spec in a.prefer + a.extra:
        j = spec.split(":", 1)[0]
        if j not in runs:
            runs[j] = {full(t): r for t, r in load(a.repo, j).items()}
    chosen: dict[str, tuple[str, list[float]]] = {}
    for j in a.jobs:
        for t, r in runs[j].items():
            if r:
                chosen[t] = (j, list(r))
    for spec in a.prefer:
        j, tasks = spec.split(":", 1)
        for t in tasks.split(","):
            chosen[full(t)] = (j, list(runs[j][full(t)]))
    for spec in a.extra:
        j, t = spec.split(":", 1)
        src, r = chosen.get(full(t), (None, []))
        chosen[full(t)] = (f"{src} + {j}" if src else j, r + runs[j][full(t)])

    print("| Task | Attempts | Rewards | Mean | Run |\n|---|---|---|---|---|")
    means = []
    for t in ids:
        if t not in chosen:
            print(f"| {t} | 0 | | n/a | |")
            continue
        j, r = chosen[t]
        m = sum(r) / len(r)
        means.append(m)
        print(f"| {t} | {len(r)} | {', '.join(f'{x:.3f}' for x in r)} | {m:.3f} | {j} |")
    print(f"\n{len(means)}/{len(ids)} tasks scored; mean over tasks = {sum(means) / len(means):.4f}")


if __name__ == "__main__":
    main()
