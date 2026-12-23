"""Score runs of a benchmark from the per-run results/<job>.json files in its traces dataset.

    python -m harbor_hf.scoring --benchmark ple JOB_A [JOB_B ...] \
        [--repo TRACES_REPO] [--prefer JOB:task1,task2] [--extra JOB:task] [--drop JOB:task=reward]

Each task takes its rewards from the *last* listed run that scored it, unless `--prefer` pins it
to a run. With `--pool`, a task instead takes the graded rewards of *every* listed run (a rerun of
infrastructure-lost attempts then adds to the earlier attempts rather than replacing them). `--extra JOB:task` appends that run's rewards for the task (a re-run of attempts that
failed for infrastructure reasons); `--drop JOB:task=value` removes one reward (an
infrastructure-killed trial that was still graded, when its re-run replaces it). Result keys are
matched to the benchmark's task ids by prefix (Harbor truncates long trial names).

The metric comes from the profile's `scoring` section:
  mean    mean over tasks of the per-task mean reward (PLE)
  solved  number of tasks whose (mean) reward is >= threshold, plus the mean reward (LHTB-style)
Both are over the graded tasks, with the graded count next to them. harbor_hf.grading says what counts:
a trial without a reward scores 0 if the model ran into its time, context or output limit, and is ungraded
(missing, not zero) if the infrastructure failed.
Subsets (profile `scoring.subsets`: name -> task list or regex) are reported separately; tasks in
`scoring.exclude` (ones the backend can't run faithfully) are left out of every count.
Prints a markdown table. With the profile's `scoring.audit: true` (or `--audit`), the passing
trials of the scored runs are also checked for fetching the solution from outside during
grading (harbor_hf.audit): flagged trials are listed for manual review, with the score they
would give if they were invalid. `--no-audit` skips it.
"""

from __future__ import annotations

import argparse
import json
import re
import statistics
from functools import lru_cache

from huggingface_hub import hf_hub_download

from harbor_hf import benchmark, grading


@lru_cache(maxsize=None)  # downloaded once per process
def load_tasks(repo: str, job: str) -> dict[str, dict]:
    """The run's per-task entries, known model-server crashes marked as errors."""
    path = hf_hub_download(repo, f"results/{job}.json", repo_type="dataset", force_download=True)
    with open(path) as f:
        return grading.drop_server_errors(job, json.load(f)["tasks"])


def load(repo: str, job: str) -> dict[str, list[float]]:
    """The run's countable rewards per task (harbor_hf.grading); an ungraded task has none."""
    return {t: grading.rewards(v) for t, v in load_tasks(repo, job).items()}


def grade_row(repo: str, attempts: list[list[str]], ids: list[str]) -> grading.Row:
    """One leaderboard row from its runs: `attempts` lists each attempt's runs in reading order. Within an
    attempt the last run that graded a task wins (`combine`); a task's score is the mean over the attempts
    that graded it. Result keys that match no task in `ids`, or several, are ignored."""
    def full(name: str) -> str | None:
        m = [t for t in ids if t == name] or [t for t in ids if t.startswith(name)]
        return m[0] if len(m) == 1 else None

    per_task: dict[str, list[float]] = {}
    infra: dict[str, list[str]] = {}
    timed_out: set[str] = set()
    for runs in attempts:
        chosen: dict[str, tuple[list[float], bool]] = {}
        for run in runs:
            for name, entry in load_tasks(repo, run).items():
                if (t := full(name)) is None:
                    continue
                infra.setdefault(t, []).extend(grading.infra_errors(entry))
                if r := grading.rewards(entry):
                    chosen[t] = (r, len(r) > sum(x is not None for x in entry.get("rewards") or []))
        for t, (r, ungraded_timeout) in chosen.items():
            per_task.setdefault(t, []).append(statistics.mean(r))
            if ungraded_timeout:
                timed_out.add(t)
    return grading.Row(ids, per_task, {t: e for t, e in infra.items() if e and t not in per_task}, len(timed_out))


def combine(repo: str, jobs: list[str], ids: list[str], prefer: list[str], extra: list[str],
            drop: list[str], pool: bool = False) -> dict[str, tuple[str, list[float]]]:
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
            if r and pool and t in chosen:
                src, prev = chosen[t]
                chosen[t] = (f"{src} + {j}", prev + list(r))
            elif r:
                chosen[t] = (j, list(r))
    for spec in prefer:
        j, tasks = spec.split(":", 1)
        for t in tasks.split(","):
            chosen[full(t)] = (j, list(runs[j][full(t)]))
    for spec in extra:
        j, t = spec.split(":", 1)
        src, r = chosen.get(full(t), (None, []))
        r = r + runs[j].get(full(t), [])
        if r:  # a task with no reward in either run stays unscored
            chosen[full(t)] = (f"{src} + {j}" if src else j, r)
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
        m = sum(scored) / len(scored) if scored else float("nan")
        if metric == "solved":
            solved = sum(1 for x in scored if x >= thr)
            return (f"{label}: solved (>= {thr}) {solved} of {len(scored)} graded; mean reward {m:.4f}; "
                    f"{len(scored)}/{len(sel)} tasks graded")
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
    ap.add_argument("--pool", action="store_true",
                    help="pool every listed run's graded rewards per task instead of the last run's")
    ap.add_argument("--audit", action=argparse.BooleanOptionalAction, default=None,
                    help="scan passing trials' traces for outside fetches (default: profile scoring.audit)")
    ap.add_argument("--exclude-set", action="append", default=[],
                    help="also exclude a named list from the profile's scoring.exclude_sets")
    ap.add_argument("--task-set", help="score only this list from the profile's scoring.task_sets")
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
    chosen = {t: v for t, v in combine(repo, a.jobs, ids, a.prefer, a.extra, a.drop, a.pool).items()
              if t not in excluded}
    if excluded:
        print(f"Excluded: {', '.join(sorted(excluded))}")
    tasks = [t for t in ids if t not in excluded]
    if a.task_set:
        keep = set(profile.task_set(a.task_set))
        if missing := keep - set(ids):
            raise SystemExit(f"Task set {a.task_set!r} names tasks the profile lacks: {sorted(missing)}")
        tasks = [t for t in tasks if t in keep]
        chosen = {t: v for t, v in chosen.items() if t in keep}
        print(f"Task set {a.task_set}: {len(tasks)} tasks")
    print(report(profile, tasks, chosen))
    if a.audit if a.audit is not None else profile.scoring.get("audit", False):
        print()
        print(audit_report(repo, tasks or sorted(chosen), chosen))


def audit_report(repo: str, tasks: list[str], chosen: dict[str, tuple[str, list[float]]]) -> str:
    """Audit the traces behind the chosen rewards; report flagged trials and the adjusted score."""
    from harbor_hf import audit

    runs = sorted({j.strip() for src, _ in chosen.values() for j in src.split(" + ")})
    trials = [t for j in runs for t in audit.audit_job(repo, j)]
    # Trace names carry Harbor's truncated trial name: map them back to the task ids.
    def task_of(name: str) -> str | None:
        m = [t for t in tasks if t == name] or [t for t in tasks if t.startswith(name)]
        return m[0] if len(m) == 1 else None
    used = [t for t in trials if (tid := task_of(t.task)) and t.job in chosen.get(tid, ("", []))[0]]
    out = [audit.report(used)]
    flagged = {task_of(t.task) for t in used if t.flags}
    if flagged:
        means = {t: sum(r) / len(r) for t, (_, r) in chosen.items() if r and t in tasks}
        adj = sum(0.0 if t in flagged else m for t, m in means.items()) / max(len(means), 1)
        out.append(f"If the {len(flagged)} flagged tasks are invalid: mean over graded tasks = {adj:.4f}")
    return "\n".join(out)


if __name__ == "__main__":
    main()
