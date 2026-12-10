"""Score runs of a benchmark from the per-run results/<job>.json files in its traces dataset.

    python -m harbor_hf.scoring --benchmark ple JOB_A [JOB_B ...] \
        [--repo TRACES_REPO] [--prefer JOB:task1,task2] [--extra JOB:task] [--drop JOB:task=reward]

Each task takes its rewards from the *last* listed run that scored it, unless `--prefer` pins it
to a run. `--extra JOB:task` appends that run's rewards for the task (a re-run of attempts that
failed for infrastructure reasons); `--drop JOB:task=value` removes one reward (an
infrastructure-killed trial that was still graded, when its re-run replaces it). Result keys are
matched to the benchmark's task ids by prefix (Harbor truncates long trial names).

The metric comes from the profile's `scoring` section:
  mean    mean over tasks of the per-task mean reward (PLE); tasks without rewards count as
          missing, not zero, and are reported
  solved  number of tasks whose (mean) reward is >= threshold, plus the mean reward with
          unscored tasks counted as 0 (LHTB-style)
Subsets (profile `scoring.subsets`: name -> task list or regex) are reported separately; tasks in
`scoring.exclude` (ones the backend can't run faithfully) are left out of every count.
Prints a markdown table.
"""

from __future__ import annotations

import argparse
import json
import re

from huggingface_hub import hf_hub_download

from harbor_hf import benchmark


def load(repo: str, job: str) -> dict[str, list[float]]:
    path = hf_hub_download(repo, f"results/{job}.json", repo_type="dataset", force_download=True)
    return {t: [r for r in v.get("rewards", []) if r is not None]
            for t, v in json.load(open(path))["tasks"].items()}


def combine(repo: str, jobs: list[str], ids: list[str], prefer: list[str], extra: list[str],
            drop: list[str]) -> dict[str, tuple[str, list[float]]]:
    def full(name: str) -> str:
        if not ids:
            return name
        m = [t for t in ids if t == name] or [t for t in ids if t.startswith(name)]
        if len(m) != 1:
            raise SystemExit(f"cannot map result key {name!r} to a task id: {m}")
        return m[0]

    runs = {j: {full(t): r for t, r in load(repo, j).items()} for j in jobs}
    for spec in drop:
        j, rest = spec.split(":", 1)
        t, v = rest.split("=", 1)
        lst = runs[j][full(t)]
        lst.remove(next(x for x in lst if abs(x - float(v)) < 1e-9))
    for spec in prefer + extra:
        j = spec.split(":", 1)[0]
        if j not in runs:
            runs[j] = {full(t): r for t, r in load(repo, j).items()}
    chosen: dict[str, tuple[str, list[float]]] = {}
    for j in jobs:
        for t, r in runs[j].items():
            if r:
                chosen[t] = (j, list(r))
    for spec in prefer:
        j, tasks = spec.split(":", 1)
        for t in tasks.split(","):
            chosen[full(t)] = (j, list(runs[j][full(t)]))
    for spec in extra:
        j, t = spec.split(":", 1)
        src, r = chosen.get(full(t), (None, []))
        chosen[full(t)] = (f"{src} + {j}" if src else j, r + runs[j][full(t)])
    return chosen


def in_subset(task: str, spec) -> bool:
    if isinstance(spec, str):
        return re.search(spec, task) is not None
    return any(task == s or task.startswith(s) for s in spec)


def report(profile: benchmark.Profile, ids: list[str], chosen: dict[str, tuple[str, list[float]]]) -> str:
    sc = profile.scoring or {}
    metric, thr = sc.get("metric", "mean"), float(sc.get("threshold", 0.95))
    tasks = ids or sorted(chosen)
    lines = ["| Task | Attempts | Rewards | Mean | Run |", "|---|---|---|---|---|"]
    means: dict[str, float | None] = {}
    for t in tasks:
        if t not in chosen:
            lines.append(f"| {t} | 0 | | n/a | |")
            means[t] = None
            continue
        j, r = chosen[t]
        means[t] = sum(r) / len(r)
        lines.append(f"| {t} | {len(r)} | {', '.join(f'{x:.3f}' for x in r)} | {means[t]:.3f} | {j} |")

    def summarise(label: str, sel: list[str]) -> str:
        scored = [means[t] for t in sel if means[t] is not None]
        if metric == "solved":
            solved = sum(1 for t in sel if (means[t] or 0) >= thr)
            mean0 = sum(means[t] or 0 for t in sel) / max(len(sel), 1)
            return f"{label}: solved (>= {thr}) {solved}/{len(sel)}; mean reward {mean0:.4f} (unscored = 0)"
        m = sum(scored) / len(scored) if scored else float("nan")
        return f"{label}: {len(scored)}/{len(sel)} tasks scored; mean over tasks = {m:.4f}"

    out = ["\n".join(lines), "", summarise("all", tasks)]
    for name, spec in (sc.get("subsets") or {}).items():
        sel = [t for t in tasks if in_subset(t, spec)]
        rest = [t for t in tasks if t not in sel]
        out.append(summarise(name, sel))
        out.append(summarise(f"not {name}", rest))
    return "\n".join(out)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--benchmark", required=True)
    ap.add_argument("--repo", help="traces dataset (default: the profile's traces.repo)")
    ap.add_argument("jobs", nargs="+")
    ap.add_argument("--prefer", action="append", default=[])
    ap.add_argument("--extra", action="append", default=[])
    ap.add_argument("--drop", action="append", default=[])
    ap.add_argument("--exclude-set", action="append", default=[],
                    help="also exclude a named list from the profile's scoring.exclude_sets")
    a = ap.parse_args(argv)
    profile = benchmark.load(a.benchmark)
    repo = a.repo or profile.fmt(profile.traces.get("repo"))
    ids = profile.task_ids()
    excluded = set(profile.scoring.get("exclude") or [])
    sets = profile.scoring.get("exclude_sets") or {}
    for name in a.exclude_set:
        if name not in sets:
            raise SystemExit(f"Unknown exclude set {name!r}; the profile has {sorted(sets)}")
        excluded |= set(sets[name])
    chosen = {t: v for t, v in combine(repo, a.jobs, ids, a.prefer, a.extra, a.drop).items()
              if t not in excluded}
    if excluded:
        print(f"Excluded: {', '.join(sorted(excluded))}")
    print(report(profile, [t for t in ids if t not in excluded], chosen))


if __name__ == "__main__":
    main()
