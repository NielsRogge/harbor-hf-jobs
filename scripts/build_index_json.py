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
    ... --version v0.3                 # index v0.3: (DeepSWE + TB 2.1 + AutomationBench) / 3 (default v0.2)
    ... --version v0.3 --base INDEX.json   # v0.3 over the DeepSWE / TB 2.1 scores of an index.json built as v0.2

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

Index v0.3 (user, 2026-12-28; goes live as the official version, not a preview; --version v0.3): the index becomes
(DeepSWE-113 + Terminal-Bench 2.1 + AutomationBench-300) / 3, see v03() below. The default stays v0.2, byte for byte.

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
from scripts.build_leaderboard import hidden  # noqa: E402
from scripts.build_leaderboard.io import SPACE, Results, updated, write_json  # noqa: E402
from harbor_hf import models, reasoning_effort  # noqa: E402
from scripts.build_leaderboard.models import describe, effort_labels, pi_name  # noqa: E402
from scripts.build_leaderboard.runs import (AB_ZERO_0102, BOARDS, COUNTS, DEEPSWE_UNGRADED_AS_FAILED, deepswe_runs,  # noqa: E402
                                            queue_rows, tb21_runs)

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
VERSIONS = ("v0.2", "v0.3")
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


# ---------------------------------------------------------------- index v0.3: + AutomationBench

# AutomationBench results (private OpenEvals/automationbench-local-results, read with scripts/build_ab_json.py's reader).
# A row's attempt 1 is the first of these run folders that exists, <suite>-<row> (build_ab_json.RUNS names the rows whose
# results are elsewhere, with their -fix runs, merged by evals/api/ab_merge.py); attempt n >= 2 is ab-pi-rep<n>-<row>.
# ab-pi-ud35: attempt 1 of the Unsloth v3.5 Qwen4 rows (queue_suites UD35_ROWS; their attempts 2-3 are in ab-pi-rep2/3). Left out
# until the 2026-12-29 12:38 check, which put those rows in "incomplete" although their attempt 1 had 300/300.
# ab-pi-nfp: attempt 1 of Mistral 5 Flash Preview (api-nemoflash-preview, 2026-12-29); read only once the row is on the index
# (runs.SUITE_ROWS["nfp-tb21-pi"]). No attempts 2-3 without the user.
AB_ATTEMPT1 = ("ab-pi-eff", "ab-pi-api", "ab-pi-top30-r2", "ab-pi-top30", "ab-pi-frontier", "ab-pi-rest", "ab-pi-ud35",
               "ab-pi-nfp", "ab-pi-probe")
AB_REPEATS = ("ab-pi-rep2", "ab-pi-rep3")


def ab_attempt1_suites() -> tuple[str, ...]:
    """AB_ATTEMPT1, with every other attempt-1 suite build_ab_json reads (build_ab_json.attempt1_suites: e.g. ab-pi-new1229 and
    any later suite) before ab-pi-probe. 2026-12-30 ~13:45 (user, standing policy): a row joins the index "once all benchmarks
    that the index requires are in", so a new suite's attempt 1 is read without a code change here."""
    from scripts import build_ab_json as ab
    new = tuple(s for s in ab.attempt1_suites() if s not in AB_ATTEMPT1)
    i = AB_ATTEMPT1.index("ab-pi-probe")
    return AB_ATTEMPT1[:i] + new + AB_ATTEMPT1[i:]
AB_PROVIDER_NAMES = {"primeintellect": "Prime Intellect", "modal": "Modal", "inferact-vllm": "Inferact (vLLM)"}
V03_BUILD = (
    "Index v0.3 = (DeepSWE-113 + Terminal-Bench 2.1 + AutomationBench-300) / 3, all three with Pi, equal weights, of the three "
    "rounded scores. Each benchmark's score is the mean over the row's complete attempts (up to 3): DeepSWE and Terminal-Bench "
    "2.1 as in v0.2 (a repeat counts once it has the minimum of tasks scored); an AutomationBench attempt counts only once all "
    "300 tasks are done (ab_attempt_scored), and its score is the share of the 300 tasks whose every assertion passed x100 "
    "(AutomationBench 6d21054, subset 16f725b25a1b: the 50 lowest-SHA-256 task names of each of its 6 domains). "
    "Kept set: rows that were pruned, tied with a smaller quant of the same model, skipped or dropped on 2026-12-28 "
    "(scripts/queue_suites.py *_1228_ROWS) are left out of the ranking (unranked, status \"left out\", unranked_reason); their "
    "scores stay on the benchmark boards. Built by "
    "scripts/build_index_json.py --version v0.3 in harbor-hf-jobs.")
V03_INTERVAL = (
    "Run-to-run, fixed tasks (user 2026-12-29 ~21:20). index_ci_low/index_ci_high and each benchmark's <b>_ci_low/<b>_ci_high "
    "(b = deepswe, tb21, ab) are 95% intervals of the row's mean score on this fixed task set over repeat attempts: how much "
    "the score would move if the same tasks were run again. Per benchmark, half-width = t(0.975, df) x sd / sqrt(k), with k "
    "the row's complete attempts on it and sd the pooled run-to-run standard deviation of that benchmark (the within-row "
    "standard deviation of the per-attempt scores, <b>_attempt_scores, pooled over every row with 2 or more complete "
    "attempts; df = the pooled degrees of freedom; see \"run-to-run sd\"). A row with 3 or more attempts whose own spread is "
    "significantly larger than the pooled one (its variance above the 95% chi-square bound for k - 1 degrees of freedom) uses "
    "its own sd instead (run_sd_own lists those benchmarks). The index's half-width is sqrt(a^2 + b^2 + c^2) / 3 of the "
    "three. A row whose DeepSWE score is set by a user decision (rank_exception: ungraded tasks counted as failed) has a "
    "DeepSWE run-to-run interval of zero width. Every complete attempt is pooled: there is no machine-readable flag for a degraded attempt (e.g. provider "
    "429s), and tasks lost to such failures are ungraded rather than scored 0. "
    "Task sampling: index_task_ci_low/index_task_ci_high and <b>_task_ci_low/<b>_task_ci_high are the intervals over tasks "
    "(how much a score might change on a different set of similar tasks; only more tasks would narrow it, not more "
    "attempts): DeepSWE and AutomationBench a Wilson interval for one attempt, else a t-interval of the per-task means, "
    "Terminal-Bench 2.1 a t-interval of the per-task means; the index's is sqrt(a^2 + b^2 + c^2) / 3 of the three, per side.")
V03_BENCHES = ("deepswe", "tb21", "ab")
V03_EFFORT = (
    " AutomationBench runs at the same level: a provisional row whose top-effort AutomationBench run has finished takes its "
    "AutomationBench score from that run (ab_effort names the level), the other two from the row's own runs.")


def v03_off_rows() -> dict[str, str]:
    """{row key: why it is left out of the v0.3 ranking}: the 2026-12-28 pruned, tied, skipped and dropped rows."""
    from scripts import queue_suites as q
    out = {}
    for rows, why in ((q.DROP_1228_ROWS, "dropped (2026-12-28): a fine-tune that scores no better than its base model's quants"),
                      (q.SKIP_1228_ROWS, "skipped (2026-12-28): no new work for this quantizer's quants"),
                      (q.TIED_1228_ROWS, "tied (2026-12-28): no better than a smaller kept quant of the same model"),
                      (q.PRUNED_1228_ROWS, "pruned (2026-12-28): outside the top 30, away from the memory, time and cost "
                       "frontiers and not its model's best row")):
        out.update({k: why for k in rows})
    out.update({k: why for k, why in q.TIED_REASON.items() if k in out})
    return out


def ab_attempts(local: Path, key: str) -> list[dict]:
    """The row's AutomationBench attempts as {runs, scored, tasks (domain/name -> passed), provider}; tasks is None until
    the attempt has all 300 tasks (50 per domain), with every -fix run finished."""
    from scripts import build_ab_json as ab
    first = (ab.attempt_runs(key, 1) or ab.RUNS.get(key)
             or next(([f"{s}-{key}"] for s in ab_attempt1_suites() if (local / f"{s}-{key}" / "attempt-1").exists()), None))
    repeats = [ab.attempt_runs(key, n) if ab.attempt_runs(key, n) is not None else [f"{s}-{key}"]
               for n, s in enumerate(AB_REPEATS, 2)]  # build_ab_json.ATTEMPT_RUNS: runs moved between rows
    out = []
    for attempt, runs in enumerate([first] + repeats, 1):
        # The fix runs of this attempt (build_ab_json.FIX_RUNS, by attempt), e.g. sabi15-q8 attempt 1's five lost domains,
        # dsfgsq-iq1m-max attempt 3's hr: they add the tasks a timed-out run never finished. A job-log rebuild (<run>-joblog,
        # scripts/ab_from_log.py) brings the fix runs its summary names; it can exist with no domain of the run uploaded. An
        # attempt split into one job per domain (ab-pi-rep<n>-split, 2026-12-30) has no base run: its fix runs alone make it.
        fill = ab.fix_runs(key, attempt, local) if runs else []
        joblog = [r for r in fill if r.endswith(ab.JOBLOG_SUFFIX) and (local / r / "attempt-1").exists()]
        if not runs or not any((local / r / "attempt-1").exists() for r in runs[:1] + fill):
            continue
        runs = runs + fill
        res, meta, _ = ab.load_run(local, runs[0]) if (local / runs[0] / "attempt-1").exists() else ({}, {}, {})
        res = ab.pin_domains(key, attempt, runs[0], res)  # build_ab_json.PIN_DOMAINS: a domain kept from one named run
        if not meta and joblog:  # nothing of the run uploaded: the rebuild's summary (harness, subset, revision, provider)
            meta = ab.load_run(local, joblog[0])[1]
        if meta and (meta.get("harness") != "pi" or meta.get("subset") not in (None, ab.SUBSET)
                     or meta.get("revision") not in (None, ab.REVISION)):
            raise SystemExit(f"{runs[0]}: harness {meta.get('harness')}, subset {meta.get('subset')}, revision "
                             f"{meta.get('revision')}: not a Pi run of subset {ab.SUBSET} at {ab.REVISION}")
        fixes, pending = [], []
        for run in runs[1:]:
            fres, fmeta, _ = ab.load_run(local, run) if (local / run / "attempt-1").exists() else ({}, {}, {})
            if bool(fmeta) and sum(map(len, fres.values())) == fmeta.get("tasks_expected"):
                if fmeta.get("harness") != "pi" or fmeta.get("revision") not in (None, ab.REVISION):  # subset: its TASKS only
                    raise SystemExit(f"{run}: harness {fmeta.get('harness')}, revision {fmeta.get('revision')}: not a Pi "
                                     f"run at {ab.REVISION}")
                fixes.append((run, ab.pin_domains(key, attempt, run, fres)))
                meta = meta or fmeta  # a split attempt's provider: its first finished part's
            else:
                pending.append(run)
        # Finished fix runs add the tasks the run never finished (a timed-out run's lost domains), so they count toward
        # 300/300; a task done in both keeps the original's result (FIX_RUNS fill gaps; RUNS' extra runs, e.g. api-dsf's
        # 429 reruns, replace by name). The attempt is done once it has all 300 tasks and no replacing run is unfinished: a
        # fill run still running cannot change a task the attempt already has (2026-12-30: the original may finish first).
        res = ab.merge_fixes(res, fixes, set(fill))
        scored = len({(d, t["name"]) for d in ab.DOMAINS for t in res.get(d, [])})
        done = (all(r in fill for r in pending) and scored == ab.TOTAL
                and all(len(res.get(d, [])) == ab.PER_DOMAIN for d in ab.DOMAINS))
        tasks = {f"{d}/{t['name']}": bool(t["passed"]) for d in ab.DOMAINS for t in res.get(d, [])} if done else None
        if tasks is not None and len(tasks) != ab.TOTAL:
            raise SystemExit(f"{runs[0]}: {len(tasks)} distinct task names, not {ab.TOTAL}")
        out.append({"runs": [r for r in runs if (local / r / "attempt-1").exists()], "scored": scored, "tasks": tasks,
                    "provider": meta.get("provider")})
    return out


def ab_fields(attempts: list[dict], api: bool) -> dict:
    """The AutomationBench fields of an index row, from its complete attempts: pass rate x100 to 1 decimal (the mean over the
    attempts: every one has the same 300 tasks) and its task-sampling interval, as DeepSWE's: a 95% Wilson interval for one
    attempt, else a t-interval of the 300 per-task means. Its run-to-run interval (ab_ci_low/high) is set by run_intervals()."""
    from scripts import build_ab_json as ab
    done = [a for a in attempts if a["tasks"] is not None]
    n, passed = len(done), sum(sum(a["tasks"].values()) for a in done)
    if n == 1:
        lo, hi = ab.ab_merge.wilson(passed / ab.TOTAL, ab.TOTAL)
    else:
        xs = [sum(a["tasks"][t] for a in done) / n for t in done[0]["tasks"]]
        _, lo, hi = interval(xs, True, True)
        lo, hi = round(100 * lo, 1), round(100 * hi, 1)
    mean_passed = round(passed / n, 2)
    providers = sorted({a["provider"] for a in done if a["provider"]})
    return {"ab": round(100 * passed / (ab.TOTAL * n), 1), "ab_passed": int(mean_passed) if mean_passed == int(mean_passed) else mean_passed,
            "ab_task_ci_low": lo, "ab_task_ci_high": hi, "ab_total": ab.TOTAL, "ab_attempts": n,
            "ab_attempt_scored": [a["scored"] for a in attempts],
            "ab_attempt_scores": [round(100 * sum(a["tasks"].values()) / ab.TOTAL, 1) if a["tasks"] is not None else None
                                  for a in attempts],
            "ab_runs": [r for a in attempts for r in a["runs"]],
            **({"ab_provider": ", ".join(providers)} if api and providers else {})}


def chi2_sf(x: float, df: int) -> float:
    """P(X > x) for a chi-square variable with an integer number of degrees of freedom (closed forms, no scipy)."""
    if x <= 0:
        return 1.0
    if df % 2 == 0:
        term, total = 1.0, 1.0
        for i in range(1, df // 2):
            term *= x / 2 / i
            total += term
        return math.exp(-x / 2) * total
    total, term = 0.0, math.sqrt(2 * x / math.pi) * math.exp(-x / 2)
    for i in range(1, (df - 1) // 2 + 1):
        total += term
        term *= x / (2 * i + 1)
    return math.erfc(math.sqrt(x / 2)) + total


def chi2_95(df: int) -> float:
    """95% quantile of chi-square with df degrees of freedom (bisection on chi2_sf)."""
    lo, hi = 0.0, 10.0 * df + 20
    for _ in range(100):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if chi2_sf(mid, df) > 0.05 else (lo, mid)
    return (lo + hi) / 2


def attempt_values(r: dict, p: str) -> list[float]:
    """The row's complete attempts' scores on benchmark p (x100)."""
    return [x for x in r.get(f"{p}_attempt_scores") or [] if x is not None]


def zero_set(r: dict, p: str) -> bool:
    """A benchmark score set by a decision, not measured over full attempts: DeepSWE of runs.DEEPSWE_UNGRADED_AS_FAILED rows,
    AutomationBench of runs.AB_ZERO_0102 rows."""
    return (p == "deepswe" and r["key"] in DEEPSWE_UNGRADED_AS_FAILED) or (p == "ab" and r["key"] in AB_ZERO_0102)


def ab_zero(r: dict) -> None:
    """runs.AB_ZERO_0102: the row's AutomationBench score in the index is 0.0 (measured attempts stay in ab_attempt_scores)."""
    r.update(ab=0.0, ab_zero=AB_ZERO_0102[r["key"]])


def pooled_sd(groups: list[list[float]]) -> dict | None:
    """Pooled within-group standard deviation over groups of 2 or more values: sqrt(sum of squared deviations from each
    group's mean / sum of (n - 1)). None without any such group."""
    groups = [g for g in groups if len(g) >= 2]
    df = sum(len(g) - 1 for g in groups)
    if not df:
        return None
    ss = sum(sum((x - statistics.fmean(g)) ** 2 for x in g) for g in groups)
    return {"sd": round(math.sqrt(ss / df), 3), "df": df, "rows": len(groups)}


T975_SMALL = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262}


def t975(df: int) -> float:
    """97.5% quantile of Student's t: the table below 10 degrees of freedom (grading.t975's expansion is off there)."""
    return T975_SMALL.get(df) or grading.t975(df)


def run_half_width(values: list[float], k: int, pooled: dict) -> tuple[float, bool]:
    """(95% run-to-run half-width of the mean of k attempts, whether the row's own sd was used). The pooled sd, unless the
    row has 3 or more attempts and its own variance is significantly larger (above the 95% chi-square bound for k - 1
    degrees of freedom, scaled by the pooled variance): then its own sd, so an unusually noisy row shows it."""
    sd, own = pooled["sd"], False
    if len(values) >= 3:
        s = statistics.stdev(values)
        if s * s > pooled["sd"] ** 2 * chi2_95(len(values) - 1) / (len(values) - 1):
            sd, own = s, True
    return t975(pooled["df"]) * sd / math.sqrt(max(k, 1)), own


def index_fields_v03(r: dict, suffix: str = "_ci") -> dict:
    """The v0.3 index of a row from its three (rounded) benchmark scores, and an interval from the three benchmarks'
    <b><suffix>_low/high: sqrt(a^2 + b^2 + c^2) / 3 of the three half-widths, per side. suffix "_ci" gives index_ci_*,
    "_task_ci" index_task_ci_*."""
    parts = [(p, r[p]) for p in V03_BENCHES]
    idx = sum(x for _, x in parts) / 3
    lo = math.sqrt(sum((x - r[f"{p}{suffix}_low"]) ** 2 for p, x in parts)) / 3
    hi = math.sqrt(sum((r[f"{p}{suffix}_high"] - x) ** 2 for p, x in parts)) / 3
    return {"index": round(idx, 2), f"index{suffix}_low": round(idx - lo, 1), f"index{suffix}_high": round(idx + hi, 1)}


def run_intervals(rows: list[dict], unranked: list[dict], ab_groups: dict[str, list[float]]) -> dict:
    """Index v0.3's run-to-run intervals, in place. The pooled sd per benchmark comes from every row of the build with 2 or
    more complete attempts (DeepSWE and TB 2.1: ranked and unranked rows alike; AutomationBench: the runs read for the
    ranking, once per AutomationBench row key). Every row's v0.2 interval (over tasks) moves to <b>_task_ci_low/high; its
    <b>_ci_low/high becomes the run-to-run one, and an indexed row's index_ci_low/high their combination (index_task_ci_* the
    task-sampling one). Returns {benchmark: {sd, df, rows}} (None where no row has 2 attempts: the task interval then)."""
    seen, groups = set(), {"deepswe": [], "tb21": []}
    for r in rows + unranked:
        if r["key"] not in seen:
            seen.add(r["key"])
            for p in groups:
                groups[p].append(attempt_values(r, p))
    pooled = {p: pooled_sd(g) for p, g in groups.items()}
    pooled["ab"] = pooled_sd(list(ab_groups.values()))
    for r in rows + unranked:
        own = []
        for p in V03_BENCHES:
            if r.get(p) is None or (p != "ab" and f"{p}_ci_low" not in r):
                continue
            if p != "ab":
                r[f"{p}_task_ci_low"], r[f"{p}_task_ci_high"] = r[f"{p}_ci_low"], r[f"{p}_ci_high"]
            if pooled[p] is None:
                r[f"{p}_ci_low"], r[f"{p}_ci_high"] = r[f"{p}_task_ci_low"], r[f"{p}_task_ci_high"]
                continue
            if zero_set(r, p):   # a score set by a decision: no run-to-run spread
                r[f"{p}_ci_low"] = r[f"{p}_ci_high"] = r[p]
                continue
            h, mine = run_half_width(attempt_values(r, p), r[f"{p}_attempts"], pooled[p])
            r[f"{p}_ci_low"], r[f"{p}_ci_high"] = round(max(0.0, r[p] - h), 1), round(min(100.0, r[p] + h), 1)
            if mine:
                own.append(p)
        if own:
            r["run_sd_own"] = own
    for r in rows + unranked:
        if r["index"] is None:
            continue
        r.update(index_fields_v03(r, "_task_ci"))
        hs = [0.0 if zero_set(r, p) else
              run_half_width(attempt_values(r, p), r[f"{p}_attempts"], pooled[p])[0] if pooled[p] else
              (r[f"{p}_task_ci_high"] - r[f"{p}_task_ci_low"]) / 2 for p in V03_BENCHES]
        h = math.sqrt(sum(x * x for x in hs)) / 3
        r["index_ci_low"], r["index_ci_high"] = round(r["index"] - h, 1), round(r["index"] + h, 1)
    return pooled


def v03(data: dict, ab_local: Path, outcomes: dict | None = None, ab_source: str = "local") -> dict:
    """index.json v0.3 from a v0.2 one (`data`, ranked by build(), effort policy applied): every ranked row outside the kept
    set gets its AutomationBench score (at its model's top effort where that run is done) and the three-way index; rows
    left out go to `unranked` with `unranked_reason`. A row left out by a decision (off rows, lower-effort extras), not for
    lack of scores, still gets its index there when all three benchmarks are complete: never a rank, but the page's "Show
    hidden quants" toggle draws it. Those rows' AutomationBench runs stay out of the pooled run-to-run sd, so they never move
    a ranked row's interval. `outcomes` (build()'s) gains each row's "automationbench" per-task
    results, {domain/task: [1.0 or 0.0 per complete attempt]}, for harbor_hf.ties."""
    from scripts.queue_suites import EFFORT_BASE
    twin = {base: top for top, base in EFFORT_BASE.items()}   # a row below top effort -> its top-effort row
    off = v03_off_rows()
    rows, unranked = [], []
    ab_groups: dict[str, list[float]] = {}   # AutomationBench row key -> its complete attempts' pass rates

    def ab_source_of(r: dict) -> tuple[str, list[dict]]:
        """(AutomationBench row key, attempts): the top-effort twin's for a provisional row, where its attempt 1 is complete."""
        top = twin.get(r["key"]) if r.get("provisional") else None
        if top:
            top_attempts = ab_attempts(ab_local, top)
            if top_attempts and top_attempts[0]["tasks"] is not None:
                return top, top_attempts
        return r["key"], ab_attempts(ab_local, r["key"])

    def score(r: dict, ab_key: str, attempts: list[dict]) -> None:
        r.update(ab_fields(attempts, api=r["key"].startswith("api-")))
        if r["key"] in AB_ZERO_0102:
            ab_zero(r)
        if ab_key != r["key"]:
            r.update(ab_key=ab_key, ab_effort=r.get("effort_top"))
        r["index_attempts"] = min(r["deepswe_attempts"], r["tb21_attempts"], r["ab_attempts"])
        r["index"] = round((r["deepswe"] + r["tb21"] + r["ab"]) / 3, 2)

    def score_unranked(r: dict) -> dict:
        ab_key, attempts = ab_source_of(r)
        if any(a["tasks"] is not None for a in attempts):
            score(r, ab_key, attempts)
        return r

    for r0 in data["unranked"]:   # status "extra": complete in v0.2, superseded by its top-effort twin
        unranked.append(score_unranked(dict(r0)) if r0["status"] == "extra" and r0["deepswe_scored"] >= MIN_DEEPSWE
                        and r0["tb21_scored"] >= MIN_TB21 else dict(r0))
    for r0 in data["rows"]:
        r = {k: v for k, v in r0.items() if k != "rank"}
        r["index_v02"] = r0["index"]
        if r["key"] in off:
            unranked.append(score_unranked(r | {"index": None, "index_ci_low": None, "index_ci_high": None,
                                                "status": "left out", "unranked_reason": off[r["key"]]}))
            continue
        ab_key, attempts = ab_source_of(r)
        if not any(a["tasks"] is not None for a in attempts):
            unranked.append(r | {"index": None, "index_ci_low": None, "index_ci_high": None, "status": "incomplete",
                                 "ab_attempt_scored": [a["scored"] for a in attempts],
                                 "unranked_reason": "AutomationBench: no complete attempt yet (300 of 300 tasks)"})
            continue
        score(r, ab_key, attempts)
        if r["key"] not in AB_ZERO_0102:   # a score set by a decision stays out of the pooled run-to-run sd
            ab_groups[ab_key] = attempt_values(r, "ab")
        rows.append(r)
        if outcomes is not None and r["model"] in outcomes:
            done = [a["tasks"] for a in attempts if a["tasks"] is not None]
            outcomes[r["model"]]["automationbench"] = {t: [float(a[t]) for a in done] for t in done[0]}
    pooled = run_intervals(rows, unranked, ab_groups)
    rows.sort(key=lambda r: (-r["index"], r["model"]))
    for i, r in enumerate(rows, 1):
        r["rank"] = i
    meta = []
    for m in data["meta"]:
        label = m["label"]
        if label == "build":
            v02 = (m["value"].replace("Index = (DeepSWE-113 + Terminal-Bench 2.1) / 2, both with Pi, ", "")
                   .replace("full attempts on both benchmarks", "full attempts on all three benchmarks")
                   .replace(" Built by scripts/build_index_json.py in harbor-hf-jobs.", ""))
            m = {"label": "build", "value": V03_BUILD + " DeepSWE and Terminal-Bench 2.1, as in v0.2: " + v02}
        elif label == "version":
            m = {"label": "version", "value": "v0.3"}
        elif label == "reasoning effort":
            m = {"label": label, "value": m["value"] + V03_EFFORT}
        elif label == "interval":
            meta.append({"label": label, "value": V03_INTERVAL})
            meta.append({"label": "interval method", "value": "run-to-run"})
            m = {"label": "run-to-run sd", "value": {p: pooled[p] for p in V03_BENCHES}}
        elif label == "updated":
            m = updated()
        elif label == "source":
            from scripts import build_ab_json as ab
            m = {"label": label, "value": f"{m['value']}, {ab.REPO}@{ab_source}"}
        meta.append(m)
    if not any(m["label"] == "version" for m in meta):
        meta.insert(1, {"label": "version", "value": "v0.3"})
    return {"rows": rows, "unranked": unranked, "meta": meta}


def download_ab(revision: str | None = None) -> tuple[Path, str]:
    """The AutomationBench results' slim per-domain task files and summaries (no transcripts), at one revision."""
    from huggingface_hub import HfApi, snapshot_download
    from scripts import build_ab_json as ab
    assert ab.REPO.startswith("OpenEvals/")
    rev = revision or HfApi().dataset_info(ab.REPO).sha
    return Path(snapshot_download(ab.REPO, repo_type="dataset", revision=rev, allow_patterns=["ab-pi-*/attempt-1/*.json"])), rev


def main_v03(a) -> int:
    """--version v0.3: build v0.2 from the traces (or take --base), then v03()."""
    if a.ab_local:
        ab_local, ab_rev = a.ab_local, a.ab_revision or "local"
    else:
        ab_local, ab_rev = download_ab(a.ab_revision)
    outcomes, published = None, None
    if a.base:
        base = hidden.unhide(json.loads(Path(a.base).read_text()))   # v0.3 lists the hidden v0.2 rows as left out
        version = next((m["value"] for m in base.get("meta", []) if m["label"] == "version"), "v0.2")
        if version != "v0.2":
            raise SystemExit(f"{a.base} is index {version}: --base takes an index.json built as v0.2")
    else:
        if a.compare:
            published = json.loads(Path(a.compare).read_text())
        elif a.compare_space:
            from huggingface_hub import hf_hub_download
            published = json.loads(Path(hf_hub_download(SPACE, "index.json", repo_type="space", revision=a.compare_space)).read_text())
        if a.as_of and a.as_of.tzinfo is None:
            a.as_of = a.as_of.replace(tzinfo=datetime.timezone.utc)
        cfg = BOARDS["tb21"]
        ids = [t for t in benchmark.load(cfg["benchmark"]).task_ids() if t not in cfg["exclude"]]
        base, outcomes = build(Results(DEEPSWE_REPO, a.as_of), Results(TB_REPO, a.as_of), ids, a.max_attempts, a.unscored)
    data = v03(base, ab_local, outcomes, ab_rev)
    # As v0.2 (main below): hidden.py's rows leave the list and charts for hidden_rows (hidden_reason / hidden_label /
    # hidden_level / hidden_vs), scores unchanged, the ranked rows renumbered. Among ranked rows this takes out the set
    # board decisions (e.g. gemma4-iq3xxs, user 2026-12-31 ~08:15: "hide Gemma IQ3_XXS"); the rows v0.3 leaves out move
    # from unranked to hidden_rows with their evidence.
    hidden.apply("index", data, lambda r: r.get("key"), lists=("rows", "unranked"))
    write_json(a.out, data)
    if a.outcomes:
        write_json(a.outcomes, outcomes)
    for r in data["rows"]:
        print(f"{r['rank']:3d} {r['index']:6.2f}  DeepSWE {r['deepswe']:5.1f}  TB 2.1 {r['tb21']:5.1f}  AB {r['ab']:5.1f} "
              f"({r['ab_attempts']})  v0.2 {r['index_v02']:6.2f}{'  prov.' if r.get('provisional') else ''}  {r['model']}")
    sd = next(m["value"] for m in data["meta"] if m["label"] == "run-to-run sd")
    print("run-to-run sd (pooled): " + ", ".join(f"{p} {v['sd']} (df {v['df']}, {v['rows']} rows)" if v else f"{p} none: task interval"
                                                for p, v in sd.items()))
    for r in data["unranked"]:
        if r.get("unranked_reason"):
            print(f"  -      -  {r['status']}: {r['unranked_reason']}  {r['model']}")
    if published is not None:
        diffs = compare(data, published)
        print(f"\n{len(diffs)} difference(s) from the published index" + "".join(f"\n  {d}" for d in diffs))
        return 1 if diffs else 0
    return 0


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
    ap.add_argument("--version", choices=VERSIONS, default=VERSIONS[0],
                    help="index version: v0.2 (DeepSWE + TB 2.1, the default) or v0.3 (+ AutomationBench, equal thirds)")
    ap.add_argument("--base", metavar="INDEX.json", help="v0.3 only: take the DeepSWE / TB 2.1 scores and ranking from this "
                    "index.json (built as v0.2) instead of the traces; no --outcomes, --compare or --as-of then")
    ap.add_argument("--ab-local", type=Path, metavar="DIR", help="v0.3: a local copy of the AutomationBench results dataset "
                    "(default: download it at its current revision, or at --ab-revision)")
    ap.add_argument("--ab-revision", metavar="SHA", help="v0.3: read the AutomationBench results dataset at this revision")
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--compare", metavar="FILE", help="compare with this published index.json")
    g.add_argument("--compare-space", nargs="?", const="main", metavar="REVISION", help="... with the Space's, at REVISION; --as-of then defaults to when that file was published")
    a = ap.parse_args(argv)
    if a.max_attempts < 1:
        ap.error("--max-attempts must be at least 1")
    if a.version == "v0.2" and (a.base or a.ab_local or a.ab_revision):
        ap.error("--base, --ab-local and --ab-revision are for --version v0.3")
    if a.base and (a.outcomes or a.compare or a.compare_space or a.as_of):
        ap.error("--base takes the scores from that file: no --outcomes, --compare, --compare-space or --as-of")
    if a.version == "v0.3":
        return main_v03(a)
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
    # v0.2 (the live index): rows v0.3 leaves out are hidden from its list and charts, scores unchanged (hidden.py)
    hidden.apply("index", data, lambda r: r.get("key"), lists=("rows", "unranked"))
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
