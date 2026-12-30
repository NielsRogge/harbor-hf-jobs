"""Merge an AutomationBench run with its -fix runs, as DeepSWE's -fix runs are read: a fix run's task results replace
the original's for those task names, every other task keeps its original result. Nothing in the dataset is deleted
or overwritten: the merged summary goes next to the fix run's results (<fix>/attempt-1/merged-summary.json).

A fix run (suite ab-pi-top30-fix, job <run>-fix) reruns only the tasks in its TASKS (evals/api/local.py), e.g. the
tasks of ab-pi-top30-api-dsf that ended on a provider 429. Runs locally, never in a job:

    python evals/api/ab_merge.py ab-pi-top30-api-dsf [--fix ab-pi-top30-api-dsf-fix] [--upload]
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

REPO = "OpenEvals/automationbench-local-results"
DOMAINS = ["finance", "hr", "marketing", "operations", "sales", "support"]


def wilson(p: float, n: int) -> list[float]:
    """As evals/api/run.py (PR #103)."""
    z = 1.96
    mid, half = p + z * z / (2 * n), z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return [round(100 * (mid - half) / (1 + z * z / n), 1), round(100 * (mid + half) / (1 + z * z / n), 1)]


def merge(orig: dict[str, list[dict]], fixes: list[dict[str, list[dict]]],
          add_missing: bool = False, keep_existing: bool = False) -> tuple[dict[str, list[dict]], list[str]]:
    """Per domain, the original's slim task results with each fix run's (later fix runs win) in place by name.
    add_missing: a fix task the original never finished (e.g. a domain lost when its job hit the time limit: run.py writes a
    domain only once all its tasks are done) is added to its domain instead of refused.
    keep_existing (with add_missing, a fix run that only fills gaps): a task already there keeps its result (the original's,
    or an earlier fix run's), so a task done in both counts once, as the original; only the missing tasks are added."""
    out, replaced = {d: list(ts) for d, ts in orig.items()}, []
    for fix in fixes:
        for dom, tasks in fix.items():
            if add_missing:
                out.setdefault(dom, [])
            pos = {t["name"]: i for i, t in enumerate(out.get(dom) or [])}
            for t in tasks:
                if t["name"] in pos and keep_existing and add_missing:
                    continue
                if t["name"] in pos:
                    out[dom][pos[t["name"]]] = dict(t, fix=True)
                    replaced.append(t["name"])
                elif add_missing:
                    pos[t["name"]] = len(out[dom])
                    out[dom].append(dict(t, fix=True))
                else:
                    raise ValueError(f"{t['name']}: not a task of the original run's {dom}")
    return out, replaced


def summarize(results: dict[str, list[dict]], meta: dict) -> dict:
    """The fields of run.py's summary.json, over the merged tasks."""
    tasks = [t for r in results.values() for t in r]
    p = sum(bool(t["passed"]) for t in tasks) / len(tasks)
    return {**meta, "tasks": len(tasks), "pass_rate": round(100 * p, 1), "ci95": wilson(p, len(tasks)),
            "partial_credit": round(100 * sum(t["score"] or 0 for t in tasks) / len(tasks), 1),
            "ended_without_stop": sum((t.get("stop_reasons") or ["none"])[-1] != "stop" for t in tasks),
            "by_domain": {d: round(100 * sum(bool(t["passed"]) for t in r) / len(r), 1) for d, r in results.items() if r},
            **{k: sum(t.get(k) or 0 for t in tasks) for k in ("input_tokens", "cached_input_tokens", "output_tokens")}}


def load(local: Path, run: str) -> tuple[dict[str, list[dict]], dict]:
    d = local / run / "attempt-1"
    res = {dom: json.loads((d / f"{dom}.json").read_text()) for dom in DOMAINS if (d / f"{dom}.json").exists()}
    meta = json.loads((d / "summary.json").read_text()) if (d / "summary.json").exists() else {}
    return res, meta


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("run")
    p.add_argument("--fix", action="append", help="fix runs in the order they apply (default: <run>-fix)")
    p.add_argument("--repo", default=REPO)
    p.add_argument("--local", type=Path, help="a local copy of the dataset instead of downloading")
    p.add_argument("--upload", action="store_true", help="upload <fix>/attempt-1/merged-summary.json")
    a = p.parse_args(argv)
    fixes = a.fix or [f"{a.run}-fix"]
    local = a.local
    if local is None:
        from huggingface_hub import snapshot_download

        local = Path(snapshot_download(a.repo, repo_type="dataset",
                                       allow_patterns=[f"{r}/attempt-1/*.json" for r in [a.run, *fixes]]))
    orig, meta = load(local, a.run)
    if sum(map(len, orig.values())) != meta.get("tasks_expected"):
        sys.exit(f"{a.run}: {sum(map(len, orig.values()))} tasks, not the {meta.get('tasks_expected')} of its subset")
    fix_res = []
    for f in fixes:
        res, fmeta = load(local, f)
        if sum(map(len, res.values())) != fmeta.get("tasks_expected"):
            sys.exit(f"{f}: unfinished ({sum(map(len, res.values()))}/{fmeta.get('tasks_expected')} tasks)")
        fix_res.append(res)
    merged, replaced = merge(orig, fix_res)
    keep = {k: v for k, v in meta.items() if k not in ("job_id",)}
    s = summarize(merged, {**keep, "merged_from": [a.run, *fixes], "replaced_tasks": replaced,
                           "original_pass_rate": meta.get("pass_rate")})
    print(json.dumps(s, indent=1))
    if a.upload:
        from huggingface_hub import HfApi

        assert a.repo.startswith("OpenEvals/"), a.repo
        api = HfApi()
        if not api.dataset_info(a.repo).private:
            sys.exit(f"{a.repo} is public: refusing to upload")
        api.upload_file(path_or_fileobj=json.dumps(s, indent=1).encode(), repo_id=a.repo, repo_type="dataset",
                        path_in_repo=f"{fixes[-1]}/attempt-1/merged-summary.json",
                        commit_message=f"{fixes[-1]}: merged with {a.run}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
