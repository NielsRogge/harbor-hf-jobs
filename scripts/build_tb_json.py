#!/usr/bin/env python3
"""Build tb21.json / tb41.json for the Local LLM Leaderboard Space (OpenEvals/local-llm-leaderboard):
the Terminal-Bench 2.1 and Terminal-Bench 4.1 leaderboards (Pi harness), one row per quant.

    python3 scripts/build_tb_json.py tb21 OUT.json [--no-jobs]
    python3 scripts/build_tb_json.py tb41 OUT.json [--no-jobs]

Rows: one per row key of the board's gpu_queue suites (queue/tb21-pi.json, queue/tb41-pi.json, ...),
whose runs are read from results/<run>.json in TRACES_REPO (default OpenEvals/terminal-bench-harbor-traces)
at one pinned revision. A row's `model` is the board's name for it ("Model Quant (engine, effort)", no
harness suffix: every run here is Pi); `deepswe_model` is the results.json row of the same quant on the
DeepSWE board (its Pi row where there is one), which the page links it to; rows without one (new models)
carry everything the page needs (org, family, quant, engine, precision, serving, repo).

Terminal-Bench 2.1 (terminal-bench-2-1, 89 tasks at 3e235df, Pi 1.10.0, 1 attempt, 2.5x time limits):
  install-windows-3.11 is left out (it could not start before 2026-12-19 10:00 UTC: a sandbox label bug),
  so the score is the mean reward over the graded ones of the other 88 tasks x100. Per task the last
  run that scored it wins (tb21-pi-<row>, then its -fix rerun). Under 85 of 88 scored, or with a run still
  going, a row has no score yet (tb21_score null; the page lists it as running).
Terminal-Bench 4.1 (terminal-bench v4.1.0, the 50-task subset, Pi 1.10.0, 1x time limits): up to three attempts,
  tb41-pv-<row>, tb41-pv2-<row> (or rep2-tb41-pi-<row>) and rep3-tb41-pi-<row>; per task the mean reward over its
  finished attempts (1-3), then the mean over the graded tasks x100. A row is published once its first attempt
  is done (>= 48/50 scored and not running); its score moves as the later attempts land.
What counts (harbor_hf.grading): a trial without a reward scores 0 if the model ran out of time, context or
  output; any other missing reward is an infrastructure failure, left out of the mean and shown as coverage:
  <board>_graded_tasks (= <board>_scored), _unscored_tasks, _infra_errors, _agent_timeouts.
Interval: <board>_ci_low/_ci_high. TB 2.1: a 95% t-interval of the mean over the row's n graded tasks
  (mean +/- t(0.975, n-1) * sd / sqrt(n) of the per-task rewards), x100. TB 4.1 (user 2027-01-01): the run-to-run
  95% interval of index v0.3 (run_to_run(), reusing scripts/build_index_json.py's pooled_sd and run_half_width):
  +/- t * s / sqrt(k), k the row's complete attempts, s the pooled sd of the per-attempt scores (tb41_attempt_scores)
  over every row with 2+ complete attempts; tb41_ci_kind "run". The task-sampling interval stays in
  tb41_task_ci_low/_high (and is tb41_ci_* too, tb41_ci_kind "task", only if no row has 2 complete attempts).

Without --no-jobs, lists the HF Jobs of namespace huggingface (read only, ~2 min) to tell running runs.
"""
import argparse
import json
import os
import re
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from harbor_hf.run_index import RunIndex  # noqa: E402
from harbor_hf import benchmark, grading  # noqa: E402
from scripts.build_leaderboard import hidden  # noqa: E402
from scripts.build_leaderboard.io import SPACE, Results, updated, write_json  # noqa: E402
from scripts.build_leaderboard.models import describe  # noqa: E402
from scripts.build_leaderboard.runs import BOARDS, COUNTS, first_attempt_runs, queue_rows  # noqa: E402
from scripts.queue_suites import CAPFIX_TB41_DATE  # noqa: E402

REPO = os.environ.get("TRACES_REPO", "OpenEvals/terminal-bench-harbor-traces")
assert REPO.startswith("OpenEvals/"), REPO


TASK_INTERVAL = "95% t-interval of the mean over the row's n graded tasks (mean ± t(0.975, n-1) × sd/√n of the per-task rewards), ×100"
TB41_WHISKERS = ("Whiskers (tb41_ci_low/high): 95% run-to-run intervals on these 50 tasks, computed as index v0.3's: how far the "
                 "row's score could move if the same tasks were run again. Half-width t × s / √k, with k the row's complete attempts "
                 "and s the run-to-run standard deviation of the per-attempt scores, pooled over every TB 4.1 row with 2 or more "
                 "complete attempts (meta \"run-to-run sd\"); a row with one attempt uses the same pooled s with k = 1, so its "
                 "whiskers are wider. The task-sampling interval (how much the score could change on other similar tasks) is "
                 "tb41_task_ci_low/high, in the hover card.")
TB41_INTERVAL = ("tb41_ci_low/tb41_ci_high (tb41_ci_kind run): 95% run-to-run interval, as index v0.3's: score ± t(0.975, df) × s/√k, "
                 "clipped to 0-100, where k = the row's complete attempts (non-null tb41_attempt_scores; an attempt counts at 48 of 50 "
                 "tasks graded), s = the pooled within-row standard deviation of the per-attempt scores over every row of the build with "
                 "2 or more complete attempts, and df its degrees of freedom (meta \"run-to-run sd\"). A row with 3 or more attempts whose "
                 "own spread is above the 95% chi-square bound of the pooled one uses its own sd (tb41_run_sd_own). "
                 f"tb41_task_ci_low/tb41_task_ci_high: the task-sampling interval, {TASK_INTERVAL}.")


def run_to_run(rows: list[dict], p: str = "tb41") -> dict | None:
    """The TB 4.1 board's run-to-run intervals, in place, as index v0.3's (scripts/build_index_json.run_intervals, whose
    pooled_sd and run_half_width this reuses): the task-sampling interval moves to <p>_task_ci_low/high; <p>_ci_low/high
    becomes score ± t × s / √k, s pooled over every scored row with 2+ complete attempts. Returns the pooled
    {sd, df, rows}, or None (no row has 2 complete attempts: <p>_ci_* stay the task interval, <p>_ci_kind "task")."""
    from scripts.build_index_json import attempt_values, pooled_sd, run_half_width
    scored = [r for r in rows if r.get(f"{p}_score") is not None]
    pooled = pooled_sd([attempt_values(r, p) for r in scored])
    for r in scored:
        r[f"{p}_task_ci_low"], r[f"{p}_task_ci_high"] = r[f"{p}_ci_low"], r[f"{p}_ci_high"]
        r[f"{p}_ci_kind"] = "run" if pooled else "task"
        if not pooled:
            continue
        values = attempt_values(r, p)
        h, own = run_half_width(values, len(values), pooled)
        r[f"{p}_ci_low"], r[f"{p}_ci_high"] = round(max(0.0, r[f"{p}_score"] - h), 1), round(min(100.0, r[f"{p}_score"] + h), 1)
        if own:
            r[f"{p}_run_sd_own"] = True
    return pooled


def running_jobs():
    from huggingface_hub import HfApi
    names = set()
    for j in HfApi().list_jobs(namespace="huggingface"):
        stage = str(getattr(j.status, "stage", j.status))
        if stage.split(".")[-1] in ("RUNNING", "SCHEDULING", "QUEUED"):
            env = getattr(j, "environment", None) or {}
            if env.get("JOB_NAME"):
                names.add(env["JOB_NAME"])
    return names


PI_DEFAULT_MAX_TOKENS = 32768  # Pi's output cap per call before TB 4.1 set PI_MAX_TOKENS (harbor_hf/run.py default)


def build(board, running, results: Results | None = None):
    cfg, p = BOARDS[board], board
    prof = benchmark.load(cfg["benchmark"])
    if cfg.get("subset"):
        subset = ROOT / "harbor_hf/benchmarks/subsets" / cfg["subset"]
        ids = [line.strip() for line in subset.read_text().splitlines() if line.strip()]
    else:
        ids = [t for t in prof.task_ids() if t not in cfg.get("exclude", [])]
    assert len(ids) == cfg["total"], (board, len(ids))
    if results is None:
        results = Results(REPO)
    have = results.have
    index = RunIndex(have)
    plan = []
    for key, first, e in queue_rows(cfg):
        r = describe(key, e)
        runs = first_attempt_runs(board, key, first)
        runs = [x for x in runs if x in have]
        r2 = cfg["r2"](key) if cfg["r2"] else None
        r2 = r2 if r2 in have else None
        # attempts 2..max_attempts from the rep<n> suites (attempt 2 only where the row has no r2 run)
        later = [cfg["repeats"](key, n) for n in range(3 if r2 else 2, cfg.get("max_attempts", 2) + 1)] if cfg.get("repeats") else []
        # 2026-12-21: jobs that hit the 24h limit were relaunched from scratch under the same run name, and the
        # relaunch's live sync replaced results/<run>.json. Each earlier job's last snapshot was restored from the
        # dataset history as results/<run>-seg<k>.json (scripts/tb41_segments.py); read them before the run itself.
        # <run>-auto<n>: automatic reruns of a run's crashed tasks (scripts/auto_rerun.py), read right after it.
        runs = [y for x in index.with_reruns(runs) for y in index.with_segments(x)]
        r2runs = index.with_segments(r2) if r2 else []
        # 2026-12-24: unfinished tasks of cancelled second attempts rerun as <r2>-fix[-<n>] (gpu_queue tb41-pv2-rest), read last.
        r2runs += [x for x in [f"{r2}-fix"] + [f"{r2}-fix-{n}" for n in range(1, 6)] if r2 and x in have]
        r2runs = index.with_reruns(r2runs)
        reps = [index.with_reruns([y for x in [rep] + [f"{rep}-fix"] + [f"{rep}-fix-{n}" for n in range(1, 6)] if x in have
                                   for y in index.with_segments(x)]) for rep in later]
        capfix = []
        if board == "tb41":
            # 2027-01-01 (user ~16:15): trials of the 32k runs that ended on the output cap rerun at 128k as
            # capfix-tb41-a<n>-<row>-fix[-<k>] (queue_suites.CAPFIX_TB41_TASKS), read LAST in attempt n, so a task the rerun
            # grades replaces that attempt's capped trial (last run that graded a task wins); an ungraded rerun leaves the
            # original. Only an attempt the row already has takes them: never a new attempt.
            attempts = [runs] + ([r2runs] if r2 else []) + reps
            for n, att in enumerate(attempts, 1):
                cf = index.with_reruns([x for x in [f"capfix-tb41-a{n}-{key}-fix"] + [f"capfix-tb41-a{n}-{key}-fix-{k}" for k in range(1, 6)]
                                        if x in have])
                if att and cf:
                    att += cf
                    capfix += cf
        plan.append((r, runs, r2, [x for x in [r2runs] + reps if x], [rep for rep in [r2] + later if rep], capfix))

    results.fetch({run for _, runs, _, later, _, _ in plan if runs for run in runs + [x for a in later for x in a]})
    rows, changes = [], []
    for r, runs, r2, later, repeat_names, capfix in plan:
        if not runs:
            r.update({f"{p}_score": None, f"{p}_scored": 0, f"{p}_total": cfg["total"], f"{p}_runs": [], f"{p}_status": "queued",
                      **{f"{p}_{k}": v for k, v in grading.Row(ids, {}).fields().items()}})
            rows.append(r)
            continue
        # attempt 1: last run that graded a task wins; with a second attempt, the mean over the attempts that graded it
        # A repeat counts under the same threshold as attempt 1 (docs/LEADERBOARD_RULES.md section 2, "Complete"): an attempt
        # 2-3 that graded fewer than min_scored tasks (short, or still going) is left out of the score until it is complete.
        g = results.grade([runs] + later, ids, min_repeat=cfg["min_scored"])
        first_scores = g.attempts[0]
        # attempt-1 mean over the tasks it scored (x100): gpu_queue defers later attempts of rows under 5 (2026-12-23)
        r[f"{p}_r1_mean"] = round(100 * statistics.mean(first_scores.values()), 1) if first_scores else None
        live = [x for x in runs if x in running]
        # A -fix or -auto rerun of a row already scored keeps the row on the board (tb21_status rerunning), its tasks
        # re-graded as the rerun lands; a base run still going holds the row back.
        base_live = [x for x in live if not re.search(r"-(fix(-\d+)?|auto\d+)$", x)]
        ok = len(first_scores) >= cfg["min_scored"] and not base_live
        r.update({f"{p}_score": None, f"{p}_scored": g.graded, f"{p}_total": cfg["total"], f"{p}_runs": runs + [x for a in later for x in a],
                  **{f"{p}_{k}": v for k, v in g.fields().items()}})
        if board == "tb41":
            r2n = sum(1 for rw in g.per_task.values() if len(rw) > 1)
            r3n = sum(1 for rw in g.per_task.values() if len(rw) > 2)
            # Pi's output cap per model call of each run (results/<run>.json pi_max_tokens; runs before 2027-01-01 have none: 32768)
            r["tb41_run_max_tokens"] = {x: results.field(x, "pi_max_tokens", PI_DEFAULT_MAX_TOKENS) for x in r[f"{p}_runs"]}
            r.update(tb41_attempts=max([1] + [len(rw) for rw in g.per_task.values()]), tb41_scored_r1=len(first_scores),
                     tb41_scored_r2=r2n, tb41_scored_r3=r3n,
                     # per attempt: mean over the tasks it graded x100, None under min_scored (not complete: not counted)
                     tb41_attempt_scores=[round(100 * statistics.mean(a.values()), 1) if len(a) >= cfg["min_scored"] else None
                                          for a in g.attempts],
                     tb41_r2_running=any(x == rep or x.startswith(f"{rep}-fix") for x in running for rep in repeat_names))
            if capfix:
                # capped 32k trials replaced by their 128k rerun: (attempt, task) pairs a capfix run graded (grading.rewards)
                tid = grading.TaskIds(ids)
                done = {(re.match(r"capfix-tb41-a(\d+)-", x).group(1), tid.resolve(t)) for x in capfix
                        for t, e in grading.drop_server_errors(x, results.tasks(x)).items() if grading.rewards(e)}
                r["tb41_capfix"] = {"count": len({d for d in done if d[1]}), "runs": capfix, "date": CAPFIX_TB41_DATE,
                                    "running": any(x in running for x in capfix)}
        # running: a run of the row is still going; incomplete: finished under the minimum (trials to rerun)
        r[f"{p}_status"] = ("rerunning" if live else "done") if ok else "running" if live else "incomplete"
        if ok:
            m, lo, hi = g.interval()
            r.update({f"{p}_score": round(100 * m, 1), f"{p}_ci_low": round(100 * lo, 1), f"{p}_ci_high": round(100 * hi, 1)})
            old = round(g.zero_filled_score, 1)
            if old != r[f"{p}_score"]:
                changes.append((r["model"], old, r[f"{p}_score"], g))
        rows.append(r)
    rows.sort(key=lambda r: (r[f"{p}_score"] is None, -(r[f"{p}_score"] or 0), -r[f"{p}_scored"]))
    pooled = run_to_run(rows, p) if board == "tb41" else None
    if board == "tb21":
        build_txt = (f"Terminal-Bench 2.1 (harborframework/terminal-bench-2.1 @ 3e235df), Pi 1.10.0 harness, 1 attempt per task, "
                     f"262,144-token context, 2.5x time limits. install-windows-3.11 is left out for every row (it could not start "
                     f"before 2026-12-19 10:00 UTC: a sandbox label bug), so the score is the mean reward over the other 88 tasks x100, "
                     f"each row over its graded tasks ({p}_graded_tasks). {COUNTS} Per task the last run that scored it wins (tb21-pi-<row>, then its -fix reruns; tb21_status rerunning while a "
                     f"rerun of some tasks is still going, the score moving as it lands). "
                     f"Under {cfg['min_scored']} of 88 tasks scored, or with a run still going, a row has no score yet (tb21_score null; "
                     f"tb21_status running while a run is going, incomplete once finished short of {cfg['min_scored']}).")
    else:
        build_txt = ("Terminal-Bench 4.1 (harborframework/terminal-bench v4.1.0), a fixed 50-task subset "
                     "(harbor_hf/benchmarks/subsets/terminal-bench-4.1-50.txt), Pi 1.10.0 harness, 262,144-token context, 1x time "
                     "limits. Up to 131,072 output tokens per model call for runs launched from 2027-01-01 (fewer where a row's "
                     "per-slot serving context is smaller); earlier attempts used 32,768 (tb41_run_max_tokens gives each run's cap). Up to three attempts per task (tb41-pv-<row>, tb41-pv2-<row> or rep2-tb41-pi-<row>, and rep3-tb41-pi-<row>): "
                     "per task the mean reward over its finished attempts (1-3; tb41_attempts is the most any task has), then the mean over the row's graded tasks x100 "
                     f"(tb41_graded_tasks of 50). {COUNTS} A row is published once its first attempt is done (at least 48 of 50 tasks scored, job "
                     "finished; before that tb41_score is null and tb41_status running, or incomplete for a finished first attempt "
                     "under 48); a later attempt counts once it has also scored at least 48 of 50 tasks (tb41_scored_r2 tasks have at least two, tb41_scored_r3 three). Earlier TB 4.1 runs "
                     "with other harnesses (terminus-2, mini-swe-agent) are not on this board. Trials whose session ended on a model-server "
                     "error (llama-server crashed, a 502 from the job) are not counted: they are listed in "
                     "harbor_hf/benchmarks/server_error_trials.json and rerun as tb41-srv-<row>-fix, read after the first attempt. "
                     "First attempts killed by the 24h job limit have their unscored tasks rerun as tb41-res-<row>-fix[-<n>], and tasks "
                     "a first attempt left unscored (sandbox deaths) as tb41-pv-<row>-fix.")
    if board == "tb41":
        if fixed := [r["model"] for r in rows if r.get("tb41_capfix")]:
            build_txt += (f" Trials of the 32k runs that ended on the output cap (a length-cut reply at 32,768) were rerun at 128k "
                          f"and replace the originals (user {CAPFIX_TB41_DATE}) for {', '.join(fixed)}: each rerun that was graded "
                          "takes its capped trial's place in the same attempt (tb41_capfix.count per row), an ungraded rerun leaves "
                          "the original 0; no attempt is added.")
        build_txt += " " + TB41_WHISKERS
        interval_txt = (TB41_INTERVAL if pooled else
                        f"{p}_ci_low/{p}_ci_high: no row has 2 complete attempts yet, so the task-sampling interval ({TASK_INTERVAL}; tb41_ci_kind task).")
    else:
        interval_txt = f"{p}_ci_low/{p}_ci_high: {TASK_INTERVAL}."
    meta = [
        {"label": "build", "value": build_txt + f" From the results/<run>.json files in {REPO}. Built by scripts/build_tb_json.py in harbor-hf-jobs."},
        {"label": "interval", "value": interval_txt},
        *([{"label": "interval method", "value": "run-to-run"}, {"label": "run-to-run sd", "value": pooled}] if pooled else []),
        {"label": "coverage", "value": f"{p}_graded_tasks of {p}_total tasks have a grade; {p}_unscored_tasks have none, {p}_infra_errors of them after an infrastructure failure (the rest never finished a trial); {p}_agent_timeouts graded tasks count 0 because the model hit its time, context or output limit before a verifier could grade it."},
        {"label": "rows", "value": "model: the board's name for the quant (every run is Pi); deepswe_model: the DeepSWE board's row (results.json) of the same quant, its Pi run where there is one; org, family, base_model, quant, engine, precision, serving and repo make each row self-contained."},
        updated(),
    ]
    return {"rows": rows, "meta": meta}, changes


def check_links(data):
    from huggingface_hub import hf_hub_download
    try:
        path = hf_hub_download(SPACE, "results.json", repo_type="space")
        models = {r["model"] for r in json.loads(Path(path).read_text())["rows"]}
    except Exception as ex:  # the page works without the link
        print(f"(could not read {SPACE} results.json: {ex})", file=sys.stderr)
        return
    for r in data["rows"]:
        if r["deepswe_model"] not in models:
            r["deepswe_model"] = None


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("board", choices=sorted(BOARDS))
    ap.add_argument("out")
    ap.add_argument("--no-jobs", action="store_true", help="don't list HF Jobs (every run counts as finished)")
    a = ap.parse_args()
    running = set() if a.no_jobs else running_jobs()
    data, changes = build(a.board, running)
    # rows hidden by the one rule of every board (scripts/build_leaderboard/hidden.py): to hidden_rows, data kept
    keys = {describe(k, e)["model"]: k for k, _, e in queue_rows(BOARDS[a.board])}
    hidden.apply(a.board, data, lambda r: keys.get(r["model"]))
    check_links(data)
    write_json(a.out, data)
    p = a.board
    for r in data["rows"]:
        s = f"{r[p + '_score']:5.1f} [{r[p + '_ci_low']:4.1f}, {r[p + '_ci_high']:4.1f}]" if r[p + "_score"] is not None else f"  {r[p + '_status']}".ljust(19)
        extra = f"  att {r['tb41_attempts']} r1 {r['tb41_scored_r1']} r2 {r['tb41_scored_r2']} r3 {r['tb41_scored_r3']}" if p == "tb41" and "tb41_attempts" in r else ""
        print(f"{s}  {r[p + '_scored']:2d}/{r[p + '_total']}{extra}  {r['model']}  <- {r['deepswe_model'] or '-'}")
    if changes:
        print(f"\n{len(changes)} scores differ from counting ungraded tasks as 0 (the rule until 2026-12-23):")
        for model, old, new, g in sorted(changes, key=lambda c: c[1] - c[2]):
            print(f"{old:5.1f} -> {new:5.1f}  {g.graded}/{len(g.ids)}  {model}  {g.infra or 'no finished trial'}")
