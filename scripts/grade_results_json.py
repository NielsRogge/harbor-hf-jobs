#!/usr/bin/env python3
"""Regrade the DeepSWE board (the Space's results.json) over graded tasks and add each row's coverage.

    python3 scripts/grade_results_json.py RESULTS.json OUT.json [RUNS.json]

RESULTS.json: the board file, downloaded from the Space. Pi rows get their first-attempt runs from deepswe_runs in
scripts/build_leaderboard/runs.py, matched by model name. RUNS.json, {row "model": [run, ...]}, sets them for the rows it
names, e.g. terminus-2 rows or a row whose board score comes from other runs; list the runs in the documented reading order (PLAN.md: deepswe40-pi-<row>, its -fix, deepswe-pi-full-*, deepswe-pi-mig-*,
deepswe-pi-migfix-*; the last run that graded a task wins). The runs' results/<run>.json are read from
TRACES_REPO (default OpenEvals/deep-swe-harbor-traces).

Sets pass_rate (passed / graded_tasks x100), ci_low and ci_high (95% Wilson), graded_tasks, unscored_tasks, infra_errors and
agent_timeouts (harbor_hf.grading says what counts); total stays the number of tasks. A row without
known runs keeps its numbers and gets graded_tasks null: its coverage is unknown, not complete. The same goes for a
row whose runs give another `passed` than the board shows, unless RUNS.json names it: the rule can't change that
count, so those are not the runs behind the published score, or a rerun landed since. Other fields
are left alone. Writes a local file and prints every pass rate that changes; it uploads nothing.
"""
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from harbor_hf import benchmark, grading  # noqa: E402
from harbor_hf.run_index import RunIndex  # noqa: E402
from scripts.build_leaderboard import hidden  # noqa: E402
from scripts.build_leaderboard.io import Results, write_json  # noqa: E402
from scripts.build_leaderboard.models import describe, pi_name  # noqa: E402
from scripts.build_leaderboard.runs import BOARDS, DEEPSWE_UNGRADED_AS_FAILED, deepswe_runs, queue_rows  # noqa: E402

REPO = os.environ.get("TRACES_REPO", "OpenEvals/deep-swe-harbor-traces")
assert REPO.startswith("OpenEvals/"), REPO


# Rows whose board score comes from other runs than deepswe_runs gives: 87 of 113 passed here, where the
# index reads later runs (85 of 111 graded).
# Keyed by the row's name with and without the effort labels (EFFORT_LABELS=1 renames it to "provider default").
BOARD_RUNS = {pi_name(describe("api-dsf", labels=lab)["model"]): ["pi-deepswe-deepseek", "pi-deepswe-deepseek-rerun2"]
              for lab in (False, True)}


def pi_keys():
    """{board name: row key} of the queue's rows, by their DeepSWE board name and their Pi name."""
    by_name = {}
    for key, _, e in queue_rows({**BOARDS["tb21"], "retired": ()}):  # retired rows can stay on the DeepSWE board
        d = describe(key, e)
        for name in (d["deepswe_model"], pi_name(d["model"])):
            by_name.setdefault(name, key)
    return by_name


def ungraded_as_failed(rows):
    """Board names of the Pi rows whose ungraded tasks count as failed (runs.DEEPSWE_UNGRADED_AS_FAILED, user decisions)."""
    by_name = pi_keys()
    return {r["model"] for r in rows if r.get("harness") == "Pi" and by_name.get(r["model"]) in DEEPSWE_UNGRADED_AS_FAILED}


def pi_runs(rows, have):
    """{model: runs} for the board's Pi rows. Only those: a terminus-2 row can carry the same quant's name."""
    runs = RunIndex(have)
    by_name = pi_keys()
    return {r["model"]: BOARD_RUNS.get(r["model"]) or deepswe_runs(by_name[r["model"]], 1, runs)
            for r in rows if r.get("harness") == "Pi" and r["model"] in by_name}


def regrade(data, runs, ids, trusted=(), *, results: Results | None = None, as_failed=()):
    """Update data["rows"] in place (rows named in as_failed: their ungraded tasks count as failed, grading.ungraded_as_failed,
    so pass rate and interval are over all tasks; graded_tasks stays what was graded, counted_failed the rest); returns [(model, old pass rate, new pass rate, graded)] and the rows left alone
    because their runs give another number of passed tasks, [(model, passed on the board, passed in the runs)]."""
    if results is None:
        results = Results(REPO)
    results.fetch({run for row in data["rows"] for run in runs.get(row["model"], [])})
    changes, mismatched = [], []
    for r in data["rows"]:
        if not runs.get(r["model"]):
            r["graded_tasks"] = None
            continue
        g = results.grade([runs[r["model"]]], ids)
        if r["model"] in as_failed and g.graded:
            g = grading.ungraded_as_failed(g)
        passed = round(sum(g.means()))
        if not g.graded or (passed != r.get("passed") and r["model"] not in trusted):
            r["graded_tasks"] = None
            mismatched.append((r["model"], r.get("passed"), passed))
            continue
        r.update(g.fields(), total=len(ids), passed=passed)
        lo, hi = grading.wilson(g.score / 100, g.graded)
        r.update(ci_low=round(100 * lo, 1), ci_high=round(100 * hi, 1))
        old = r.get("pass_rate")
        r["pass_rate"] = round(g.score, 1)
        if old is None or abs(old - r["pass_rate"]) >= 0.05:
            changes.append((r["model"], old, r["pass_rate"], g.graded))
    return changes, mismatched


if __name__ == "__main__":
    src, out, *runs_file = sys.argv[1:]
    data = hidden.unhide(json.loads(Path(src).read_text()))   # regrade the hidden rows too
    ids = benchmark.load("deep-swe").task_ids()
    given = json.loads(Path(runs_file[0]).read_text()) if runs_file else {}
    results = Results(REPO)
    runs = pi_runs(data["rows"], results.have) | given
    changes, mismatched = regrade(data, runs, ids, given, results=results, as_failed=ungraded_as_failed(data["rows"]))
    unknown = [r["model"] for r in data["rows"] if not runs.get(r["model"])]
    by_name = pi_keys()
    # every harness's row of a hidden quant (a terminus-2 row carries the quant's DeepSWE name)
    hidden.apply("deepswe", data, lambda r: by_name.get(r["model"]))
    write_json(out, data)
    for model, old, new, graded in changes:
        print(f"{old} -> {new}  {graded}/{len(ids)}  {model}")
    for model, board, ours in mismatched:
        print(f"left alone: {model} has {board} passed on the board, {ours} in its runs; name its runs in RUNS.json")
    print(f"{len(changes)} pass rates change; {len(unknown)} rows have no runs listed: {', '.join(unknown) or '-'}")
