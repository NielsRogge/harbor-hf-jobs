#!/usr/bin/env python3
"""Build index.json for the Local LLM Leaderboard Space (OpenEvals/local-llm-leaderboard): the index over
DeepSWE-113 and Terminal-Bench 2.1 (both Pi), one row per quant, averaged over repeat attempts.

    python3 scripts/build_index_json.py OUT.json                     # every attempt there is
    python3 scripts/build_index_json.py OUT.json --max-attempts 1    # first attempts only: the index as
                                                                     # published up to 2026-12-24
    ... --as-of 2026-12-23T03:45:00Z   # read both traces datasets as they were at that time
    ... --compare index.json           # diff against a published index.json (or --compare-space [REVISION])
    ... --unscored zero                # count ungraded tasks as 0: the rule the index was published with
    ... --outcomes FILE                # also write every task's reward per attempt (keep it private)

Reads results/<run>.json from the two private traces datasets (HF_TOKEN with read access to OpenEvals); it
publishes nothing. A rewrite, from the rules in PLAN.md, of a script that was never committed.

Score of a row, per benchmark:
  1. Attempt 1 is the runs the boards use (deepswe_runs / first_attempt_runs, in that order);
     attempt n >= 2 is rep<n>-deepswe-pi-<row>-<k> / rep<n>-tb21-pi-<row>, then its -fix reruns. Within an
     attempt the last run that scored a task wins.
     A run is followed by the automatic reruns of its crashed tasks, <run>-auto<n> (scripts/auto_rerun.py).
  2. A task's score is its mean over the attempts that scored it. A repeat counts only once it has the first
     attempt's minimum of tasks scored (below): an unfinished one is skewed towards passes (3 to 5 points above
     attempt 1 on the same tasks over 16 partial repeats on 2026-12-24, about 0 over 21 full ones).
  3. The benchmark's score is the mean over the tasks some counted attempt graded x100, to 1 decimal.
     harbor_hf.grading says what is graded: a model that ran out of time, context or output scores 0, a task lost to
     an infrastructure failure is ungraded and left out. With --unscored zero, as published until 2026-12-24, every
     task without a reward counts 0. A row's `unscored` field ("drop" or "zero") says which rule made it.
Index = (DeepSWE + TB 2.1) / 2, of the two rounded scores (as published: 61.9 and 76.1 give 69.00).
A row is ranked (in `rows`, status official) once its first attempt has >= 110 of 113 DeepSWE tasks and >= 85 of 88
TB 2.1 tasks scored. The others are in `unranked` (status incomplete, index null), which the page doesn't read.
A row in RANK_EXCEPTIONS is ranked below the DeepSWE minimum (the TB 2.1 one still applies); its `rank_exception`
field says why. A row in runs.DEEPSWE_UNGRADED_AS_FAILED (a user decision per row) has its ungraded DeepSWE tasks counted
as failed (0): its DeepSWE score and Wilson interval are over all 113 tasks, deepswe_counted_failed says how many were
filled in, and it is ranked like a RANK_EXCEPTIONS row (its rank_exception is the reason given there).
Reasoning effort (index v0.2, user 2026-12-27): each model is ranked at the highest reasoning effort its developer
officially supports. Once a row's top-effort twin (models.yaml <row>-max / <row>-xhigh) is ranked, the base row and any
other lower-effort row of the same quant (same twin_base) move to `unranked` with status "extra" and `superseded_by`
naming the twin. A ranked row below its model's top level carries `provisional` (and `effort_top`) until then. With
EFFORT_LABELS=1 (scripts/build_leaderboard/models.py) rows name the level they ran at and meta carries version v0.2.

Field names are the ones the page reads (index, status, rank, deepswe, deepswe_passed, tb21, ...). The page lays a row
over its DeepSWE board row (deepswe_model), so a new field here must not reuse a results.json name (base_model does: same value).
"""

from __future__ import annotations

import argparse
import datetime
import json
import math
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from harbor_hf.task_ids import TaskIds  # noqa: E402
from harbor_hf import benchmark, grading  # noqa: E402
from harbor_hf.run_index import RunIndex  # noqa: E402
from scripts.build_leaderboard.io import SPACE, Results, updated, write_json  # noqa: E402
from harbor_hf import models, reasoning_effort  # noqa: E402
from scripts.build_leaderboard.models import describe, effort_labels, pi_name  # noqa: E402
from scripts.build_leaderboard.runs import (BOARDS, COUNTS, DEEPSWE_UNGRADED_AS_FAILED, deepswe_runs, queue_rows,  # noqa: E402
                                            tb21_runs)

DEEPSWE_REPO = "OpenEvals/deep-swe-harbor-traces"
TB_REPO = "OpenEvals/terminal-bench-harbor-traces"
SUBSETS = ROOT / "harbor_hf/benchmarks/subsets"
MIN_DEEPSWE, MIN_TB21 = 110, BOARDS["tb21"]["min_scored"]
MAX_ATTEMPTS = 3
# Rows ranked although their first attempt has fewer than MIN_DEEPSWE DeepSWE tasks scored: {row key: why}. Only the
# DeepSWE minimum is waived; TB 2.1's still applies. Remove an entry once the row reaches the minimum.
# (puli15, 2026-12-25 17:50-21:38: removed once its DeepSWE fix run brought it to 113 of 113 graded.)
RANK_EXCEPTIONS: dict[str, str] = {}

INDEX_VERSION = "v0.2"
EFFORT_NOTE = (
    "Each model is ranked at the highest reasoning effort its developer officially supports, and every quant of a model at "
    "the same level: Qwen4 (and its fine-tunes) and Inkling 2 Mini at xhigh, NemoChonk-Nano and DeepSeek-V4.1-Flash at "
    "max, Muse Glimmer 1.5 and Qwen3.8 at xhigh (their default), Hy4.1 at high, GLM-5.4 at max. Pi sends the level as the "
    "request's reasoning_effort and the chat template writes it into the prompt; every run checks at start-up that the "
    "served prompt carries it. Each row's name says the level it ran at. Rows marked provisional ran at a lower level "
    "(their template's default, high) and are ranked until their top-effort rerun lands; then the rerun is ranked and "
    "the earlier run stays listed as an unranked extra.")


def _level(key: str) -> tuple[str | None, str | None]:
    """(level the row ran at, its model's top level), from models.yaml."""
    m = models.load().get(key) or {}
    bm = (m.get("board") or {}).get("base_model")
    return (reasoning_effort.received(bm, (m.get("env") or {}).get("REASONING_EFFORT"), api=key.startswith("api-")),
            reasoning_effort.row_top(key, bm))


def supersede(rows: list[dict]) -> None:
    """Effort policy: a ranked row at its model's top level takes the ranking of every lower-effort row of the same quant
    (same twin_base): those become unranked extras (status "extra", superseded_by). Ranked rows below the top level with no
    ranked top-level twin are marked provisional."""
    top_rows = {}
    for r in rows:
        got, top = _level(r["key"])
        if r["index"] is not None and top is not None and got == top:
            top_rows.setdefault(reasoning_effort.twin_base(r["key"]), r["key"])
    for r in rows:
        got, top = _level(r["key"])
        if top is None or got == top:
            continue
        by = top_rows.get(reasoning_effort.twin_base(r["key"]))
        if by:
            r.update(index=None, index_ci_low=None, index_ci_high=None, status="extra", superseded_by=by)
        elif r["index"] is not None:
            r.update(provisional=True, effort_top=top)


# ---------------------------------------------------------------- scoring


def grade(results: Results, attempts: list[list[str]], ids: list[str], bad: dict[str, frozenset[str]]) -> list[dict[str, float]]:
    """Per attempt, {task id: reward} over the tasks it scored, by the rule of --unscored zero: only a verifier's
    reward scores a task. The default rule is grading.grade_runs."""
    tasks = TaskIds(ids)
    out = []
    for runs in attempts:
        got: dict[str, float] = {}
        for run in runs:
            for name, rw in results.rewards(run).items():
                t = tasks.resolve(name)
                if t and rw and name not in bad.get(run, ()):
                    got[t] = sum(rw) / len(rw)
        out.append(got)
    return out


def per_task(attempts: list[dict[str, float]]) -> dict[str, list[float]]:
    """{task id: [reward of each attempt that scored it]}, attempts in order."""
    out: dict[str, list[float]] = {}
    for a in attempts:
        for t, x in a.items():
            out.setdefault(t, []).append(x)
    return out


def counted(attempts: list[dict[str, float]], need: int) -> list[dict[str, float]]:
    """The first attempt, and each repeat with at least `need` tasks scored."""
    return attempts[:1] + [a for a in attempts[1:] if len(a) >= need]


def interval(xs: list[float], repeats: bool, wilson: bool) -> tuple[float, float, float]:
    """Mean and 95% interval over the tasks: Wilson for DeepSWE's 0/1 scores of one attempt (as on its board),
    else a t-interval of the per-task means (as on the TB boards)."""
    n, m = len(xs), sum(xs) / len(xs)
    if wilson and not repeats:
        return m, *grading.wilson(m, n)
    h = grading.t975(n - 1) * statistics.stdev(xs) / n ** 0.5
    return m, max(0.0, m - h), min(1.0, m + h)


def bench_fields(p: str, attempts: list[dict[str, float]], ids: list[str], runs: list[list[str]], need: int,
                 wilson: bool, row: grading.Row | None = None) -> dict:
    """The benchmark's fields of a row. `row` (the default rule) is the grading of the counted attempts: the scores
    are over the tasks it graded. Without it they are over all tasks, one without a reward counting 0."""
    used = counted(attempts, need)
    tasks = row.per_task if row else per_task(used)
    xs = [sum(tasks[t]) / len(tasks[t]) if t in tasks else 0.0 for t in ids if t in tasks or not row]
    passed = round(sum(xs), 2)  # a sum of task means, so fractional with repeats
    if len(xs) < 2:   # an interval needs two values; such a row is far below the ranking minimum
        xs = (xs or [0.0]) * 2
    m, lo, hi = interval(xs, len(used) > 1, wilson)
    return {p: round(100 * m, 1), f"{p}_passed": int(passed) if passed == int(passed) else passed,
            f"{p}_ci_low": round(100 * lo, 1), f"{p}_ci_high": round(100 * hi, 1),
            # scored: tasks graded in the first attempt, which the ranking minimum looks at; graded_tasks: in any counted one
            f"{p}_scored": len(attempts[0]), f"{p}_total": len(ids),
            **({f"{p}_{k}": v for k, v in row.fields().items()} if row else
               {f"{p}_graded_tasks": len(tasks), f"{p}_unscored_tasks": len(ids) - len(tasks)}),
            # attempts with enough tasks scored to count as a full pass
            f"{p}_attempts": sum(len(a) >= need for a in attempts),
            f"{p}_attempt_scored": [len(a) for a in attempts],
            f"{p}_attempt_scores": [round(100 * sum(a.values()) / len(a if row else ids), 1) if len(a) >= need else None for a in attempts],
            f"{p}_runs": [r for rs in runs for r in rs]}


def index_fields(r: dict) -> dict:
    """The index of a row from its two (rounded) benchmark scores, and its interval: sqrt(a^2 + b^2) / 2 of the
    two half-widths, per side."""
    d, t = r["deepswe"], r["tb21"]
    idx = (d + t) / 2
    lo = math.hypot(d - r["deepswe_ci_low"], t - r["tb21_ci_low"]) / 2
    hi = math.hypot(r["deepswe_ci_high"] - d, r["tb21_ci_high"] - t) / 2
    return {"index": round(idx, 2), "index_ci_low": round(idx - lo, 1), "index_ci_high": round(idx + hi, 1)}


def build(deepswe: Results, tb21: Results, tb21_ids: list[str], max_attempts: int = MAX_ATTEMPTS,
          unscored: str = "drop") -> tuple[dict, dict]:
    """(index.json, outcomes): outcomes[row model][benchmark] = {task id: [reward per attempt]}."""
    ds_ids = [t for f in ("deep-swe-40.txt", "deep-swe-rest-73.txt") for t in (SUBSETS / f).read_text().split()]
    assert len(set(ds_ids)) == 113 and len(set(tb21_ids)) == 88, (len(ds_ids), len(tb21_ids))
    bad = grading.server_error_trials() if unscored == "zero" else {}
    ns = range(1, max_attempts + 1)
    ds_runs, tb_runs = RunIndex(deepswe.have), RunIndex(tb21.have)
    plan = [(key, describe(key, e), [deepswe_runs(key, n, ds_runs) for n in ns],
             [tb21_runs(key, first, n, tb_runs) for n in ns])
            for key, first, e in queue_rows(BOARDS["tb21"])]
    deepswe.fetch({x for _, _, d, _ in plan for rs in d for x in rs})
    tb21.fetch({x for _, _, _, t in plan for rs in t for x in rs})
    rows, outcomes = [], {}
    for key, r, d_runs, t_runs in plan:
        if unscored == "drop":
            d_row = deepswe.grade(d_runs, ds_ids, min_repeat=MIN_DEEPSWE)
            if key in DEEPSWE_UNGRADED_AS_FAILED:  # user decision: ungraded tasks count 0, the score is over all 113
                d_row = grading.ungraded_as_failed(d_row)
            t_row = tb21.grade(t_runs, tb21_ids, min_repeat=MIN_TB21)
            d, t = d_row.attempts, t_row.attempts
        else:
            d_row = t_row = None
            d, t = grade(deepswe, d_runs, ds_ids, bad), grade(tb21, t_runs, tb21_ids, bad)
        name = r["deepswe_model"]  # the DeepSWE board has a terminus-2 row too for most quants; this is the Pi one
        r = {"key": key, "model": r["model"], "base_model": r["base_model"],
             "deepswe_model": pi_name(name), "deepswe_harness": "Pi",
             **({"reasoning_effort": r["reasoning_effort"]} if effort_labels() else {}),  # = its results.json row's
             **bench_fields("deepswe", d, ds_ids, d_runs, MIN_DEEPSWE, wilson=True, row=d_row),
             **bench_fields("tb21", t, tb21_ids, t_runs, MIN_TB21, wilson=False, row=t_row)}
        exceptions = {**RANK_EXCEPTIONS, **(DEEPSWE_UNGRADED_AS_FAILED if unscored == "drop" else {})}
        waived = key in exceptions and r["deepswe_scored"] < MIN_DEEPSWE
        ok = (r["deepswe_scored"] >= MIN_DEEPSWE or waived) and r["tb21_scored"] >= MIN_TB21
        if ok and waived:
            r["rank_exception"] = exceptions[key]
        r.update(index_fields(r) if ok else {"index": None, "index_ci_low": None, "index_ci_high": None})
        r["unscored"] = unscored
        r["status"] = "official" if ok else "incomplete"
        r["index_attempts"] = min(r["deepswe_attempts"], r["tb21_attempts"])
        rows.append(r)
        outcomes[r["model"]] = {"deep-swe": d_row.per_task if d_row else per_task(counted(d, MIN_DEEPSWE)),
                               "terminal-bench-2-1": t_row.per_task if t_row else per_task(counted(t, MIN_TB21))}
    supersede(rows)
    unranked = [r for r in rows if r["index"] is None]
    rows = sorted((r for r in rows if r["index"] is not None), key=lambda r: (-r["index"], r["model"]))
    for i, r in enumerate(rows, 1):
        r["rank"] = i
    meta = [
        {"label": "build", "value": f"Index = (DeepSWE-113 + Terminal-Bench 2.1) / 2, both with Pi, up to {max_attempts} attempt(s) "
         "per task, a repeat counting once it has the minimum of tasks scored: a task's score is its mean over the attempts that scored it, a benchmark's the mean over "
         + ("its graded tasks x100 (<benchmark>_graded_tasks of <benchmark>_total). " + COUNTS if unscored == "drop"
            else "all its tasks x100, tasks without a reward counting 0.") + " index_attempts is the number of full attempts on both benchmarks. "
         f"Ranked from {MIN_DEEPSWE} of 113 and {MIN_TB21} of 88 tasks scored in the first attempt"
         + (" (rows with rank_exception: DeepSWE minimum waived). " if any("rank_exception" in r for r in rows) else ". ")
         + ("Rows with deepswe_counted_failed: that many ungraded DeepSWE tasks count 0 by a user decision, so their DeepSWE "
            "score and interval are over all 113 tasks. " if any(r.get("deepswe_counted_failed") for r in rows) else "") +
         "Built by scripts/build_index_json.py in harbor-hf-jobs."},
        {"label": "interval", "value": "index_ci_low/index_ci_high: sqrt(a^2 + b^2) / 2 of the two benchmarks' 95% half-widths. "
         "It mostly reflects which tasks are in the benchmarks, so repeats barely narrow it."},
        {"label": "source", "value": f"{deepswe.repo}@{deepswe.revision}, {tb21.repo}@{tb21.revision}"},
        updated(),
    ]
    if effort_labels():
        meta[1:1] = [{"label": "version", "value": INDEX_VERSION}, {"label": "reasoning effort", "value": EFFORT_NOTE}]
    return {"rows": rows, "unranked": unranked, "meta": meta}, outcomes


# ---------------------------------------------------------------- comparing with a published index


def compare(ours: dict, published) -> list[str]:
    """Differences between our ranked rows and a published index.json's, in every score and interval both have.
    A 0.01 gap in the index is rounding: provisional rows were averaged before rounding their DeepSWE score."""
    theirs = published["rows"] if isinstance(published, dict) else published
    if not any(r.get("index") is not None for r in theirs):
        raise SystemExit("the published file has no row with an index: is it an index.json?")
    by_name = {r["model"]: r for r in ours["rows"]}
    waiting = {r["model"]: r for r in ours["unranked"]}
    out = []
    for p in theirs:
        name = p["model"]
        r = by_name.pop(name, None)
        if r is None:
            w = waiting.get(name)
            out.append(f"{name}: published {p['index']}, " + (
                f"unranked here: DeepSWE {w['deepswe']} ({w['deepswe_scored']}/113 scored), TB 2.1 {w['tb21']} "
                f"({w['tb21_scored']}/88 scored)" if w else "no such row here"))
            continue
        gaps = [f"{f} published {p[f]}, here {r[f]}" for f in
                [b + x for b in ("index", "deepswe", "tb21") for x in ("", "_ci_low", "_ci_high")]
                if p.get(f) is not None and abs(r[f] - p[f]) > (0.015 if f == "index" else 0.005)]
        if gaps:
            out.append(f"{name}: " + "; ".join(gaps))
    return out + [f"{r['model']}: {r['index']} here, not in the published index" for r in by_name.values()]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("out")
    ap.add_argument("--max-attempts", type=int, default=MAX_ATTEMPTS)
    ap.add_argument("--as-of", type=datetime.datetime.fromisoformat, metavar="TIME",
                    help="read the traces datasets at their last commit before this time (ISO 8601, UTC unless it says)")
    ap.add_argument("--unscored", choices=["drop", "zero"], default="drop",
                    help="tasks lost to infrastructure: left out of the score (default), or 0 as published until 2026-12-24")
    ap.add_argument("--outcomes", metavar="FILE", help="write {model: {benchmark: {task: [reward per attempt]}}}")
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--compare", metavar="FILE", help="compare with this published index.json")
    g.add_argument("--compare-space", nargs="?", const="main", metavar="REVISION", help="... with the Space's, at REVISION; --as-of then defaults to when that file was published")
    a = ap.parse_args(argv)
    if a.max_attempts < 1:
        ap.error("--max-attempts must be at least 1")
    if a.as_of and a.as_of.tzinfo is None:
        a.as_of = a.as_of.replace(tzinfo=datetime.timezone.utc)
    published = None
    if a.compare:
        published = json.loads(Path(a.compare).read_text())
    elif a.compare_space:
        from huggingface_hub import HfApi, hf_hub_download
        if not a.as_of:  # the traces as they were when that index.json was published
            info, = HfApi().get_paths_info(SPACE, "index.json", repo_type="space", revision=a.compare_space, expand=True)
            a.as_of = info.last_commit.date
            print(f"index.json at {a.compare_space} was published {a.as_of}: reading the traces as of then")
        published = json.loads(Path(hf_hub_download(SPACE, "index.json", repo_type="space", revision=a.compare_space)).read_text())

    cfg = BOARDS["tb21"]
    ids = [t for t in benchmark.load(cfg["benchmark"]).task_ids() if t not in cfg["exclude"]]
    data, outcomes = build(Results(DEEPSWE_REPO, a.as_of), Results(TB_REPO, a.as_of), ids, a.max_attempts, a.unscored)
    write_json(a.out, data)
    if a.outcomes:
        write_json(a.outcomes, outcomes)
    for r in data["rows"] + data["unranked"]:
        head = f"{r['rank']:3d} {r['index']:6.2f}" if r["index"] is not None else "  -      -"
        print(f"{head}  DeepSWE {r['deepswe']:5.1f} {r['deepswe_graded_tasks']}/{r['deepswe_total']} {r['deepswe_attempt_scored']}  "
              f"TB 2.1 {r['tb21']:5.1f} {r['tb21_graded_tasks']}/{r['tb21_total']} {r['tb21_attempt_scored']}  {r['model']}")
    if published is not None:
        diffs = compare(data, published)
        print(f"\n{len(diffs)} difference(s) from the published index" + "".join(f"\n  {d}" for d in diffs))
        return 1 if diffs else 0
    return 0


if __name__ == "__main__":
    sys.exit(main())
