#!/usr/bin/env python3
"""Regrade the DeepSWE board (the Space's results.json) over graded tasks and add each row's coverage.

    python3 scripts/grade_results_json.py RESULTS.json OUT.json [RUNS.json]

RESULTS.json: the board file, downloaded from the Space. Pi rows get their first-attempt runs from deepswe_runs in
scripts/build_index_json.py (PR #47), matched by model name. RUNS.json, {row "model": [run, ...]}, replaces that,
e.g. for terminus-2 rows; list the runs in the documented reading order (PLAN.md: deepswe40-pi-<row>, its -fix, deepswe-pi-full-*, deepswe-pi-mig-*,
deepswe-pi-migfix-*; the last run that graded a task wins). The runs' results/<run>.json are read from
TRACES_REPO (default OpenEvals/deep-swe-harbor-traces).

Sets passed, pass_rate (passed / graded_tasks x100), graded_tasks, unscored_tasks, infra_errors and
agent_timeouts (harbor_hf.grading says what counts); total stays the number of tasks. A row without
known runs keeps its numbers and gets graded_tasks null: its coverage is unknown, not complete. Other fields
are left alone. Writes a local file and prints every pass rate that changes; it uploads nothing.
"""
import json, os, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from harbor_hf import benchmark, scoring  # noqa: E402
from scripts import build_tb_json as tb  # noqa: E402

REPO = os.environ.get("TRACES_REPO", "OpenEvals/deep-swe-harbor-traces")
assert REPO.startswith("OpenEvals/"), REPO


def pi_runs(rows, have):
    """{model: runs} for the board's Pi rows. Only those: a terminus-2 row can carry the same quant's name."""
    from scripts.build_index_json import deepswe_runs  # added by PR #47
    by_name = {}
    for key, _, e in tb.queue_rows(tb.BOARDS["tb21"]):
        d = tb.describe(key, e)
        for name in (d["deepswe_model"], d["model"][:-1] + ", Pi)"):
            by_name.setdefault(name, key)
    return {r["model"]: deepswe_runs(by_name[r["model"]], 1, have)
            for r in rows if r.get("harness") == "Pi" and r["model"] in by_name}


def regrade(data, runs, ids):
    """Update data["rows"] in place; returns [(model, old pass rate, new pass rate, graded)]."""
    changes = []
    for r in data["rows"]:
        if not runs.get(r["model"]):
            r["graded_tasks"] = None
            continue
        g = scoring.grade_row(REPO, [runs[r["model"]]], ids)
        r.update(g.fields(), total=len(ids), passed=round(sum(g.means())))
        old = r.get("pass_rate")
        r["pass_rate"] = round(g.score, 1) if g.graded else None
        if old is None or r["pass_rate"] is None or abs(old - r["pass_rate"]) >= 0.05:
            changes.append((r["model"], old, r["pass_rate"], g.graded))
    return changes


if __name__ == "__main__":
    src, out, *runs_file = sys.argv[1:]
    data = json.loads(Path(src).read_text())
    ids = benchmark.load("deep-swe").task_ids()
    if runs_file:
        runs = json.loads(Path(runs_file[0]).read_text())
    else:
        from huggingface_hub import HfApi
        runs = pi_runs(data["rows"], {Path(f).stem for f in HfApi().list_repo_files(REPO, repo_type="dataset")
                                      if f.startswith("results/")})
    changes = regrade(data, runs, ids)
    Path(out).write_text(json.dumps(data, indent=1, ensure_ascii=False) + "\n")
    for model, old, new, graded in changes:
        print(f"{old} -> {new}  {graded}/{len(ids)}  {model}")
    unknown = [r["model"] for r in data["rows"] if r["graded_tasks"] is None]
    print(f"{len(changes)} pass rates change; {len(unknown)} rows have no runs listed: {', '.join(unknown) or '-'}")
