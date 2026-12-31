#!/usr/bin/env python3
"""Build automationbench.json for the Local LLM Leaderboard Space (OpenEvals/local-llm-leaderboard): the AutomationBench
(preview) leaderboard, one row per run of the index top 30 with the Pi agent. NOT part of the Intelligence index.

    python3 scripts/build_ab_json.py OUT.json [--local DIR] [--no-jobs] [--require-done]

Rows: the ab-pi-top30 suite (scripts/queue_suites.py) plus qwen4-q8, whose Pi run is the probe ab-pi-probe-qwen4-q8.
These 31 rows are what --require-done waits for. After the first publish (2026-12-28 00:38) the ab-pi-frontier suite
(frontier rows outside the top 30, 2026-12-27) and ab-pi-rest (every other ranked index row, 2026-12-27 ~19:50) join
the board: their finished rows (300/300, no job live) only, each under its effort label (EFFORT_LABELS=1); rows of those
suites still queued or running are left out, and --require-done never waits for them (EXTRA_SUITES).
Only Pi runs (AGENT=pi, summary harness "pi"); the auto-bench runs (ab-top30-*, ab-probe-*) in the same dataset are never
read. Per row the run folders of the private OpenEvals/automationbench-local-results, read at one pinned revision:
  ab-pi-top30-<row>/attempt-1/ (evals/api/local.py: <domain>.json per finished domain, <domain>-full.json.gz, summary.json);
  muse15meta-nvfp4: ab-pi-top30-r2-muse15meta-nvfp4 (replaces the broken ab-pi-top30-muse15meta-nvfp4);
  api-dsf: ab-pi-top30-api-dsf with ab-pi-top30-api-dsf-fix's task results in place of those task names
  (evals/api/ab_merge.py, as its merged-summary.json; the row waits for that file).

Score: pass rate, the share of the 300 tasks (fixed subset 16f725b25a1b: the 50 lowest-SHA-256 task names of each of the
6 domains, AutomationBench at 6d21054) whose every assertion passed, x100; 95% Wilson interval (as run.py's summary).
A row is scored only at 300/300 (ab_status done); before that ab_score is null and ab_status running / incomplete /
queued. Also: per-domain pass rates, mean partial credit (share of assertions passed), steps, tokens and wall time per
task (Pi's run of the task, from the -full.json.gz exports), and cost per task: the GPU time of the row's jobs (every HF
Job whose JOB_NAME is one of its run folders, reruns included) at the other boards' rates (H200 $5/h, RTX PRO 6000
$2.75/h per GPU) / 300, or for API rows the recorded tokens at the router list prices results.json uses. Only aggregate
numbers are written: no task names, prompts or transcripts.
"""
from __future__ import annotations

import argparse
import gzip
import json
import re
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "evals" / "api"))
import ab_merge  # noqa: E402
from scripts.build_leaderboard import hidden  # noqa: E402
from scripts.build_leaderboard.io import updated, write_json  # noqa: E402

REPO = "OpenEvals/automationbench-local-results"
DOMAINS = ab_merge.DOMAINS
TOTAL, PER_DOMAIN = 300, 50
SUBSET, REVISION = "16f725b25a1b", "6d210543b7a046f0f451c828cd2dadef774276eb"
SUITE, PROBE_ROWS = "ab-pi-top30", ("qwen4-q8",)
# Rows whose results are not in ab-pi-top30-<row>: [run folders, in the order their task results apply].
RUNS = {"muse15meta-nvfp4": ["ab-pi-top30-r2-muse15meta-nvfp4"], "qwen4-q8": ["ab-pi-probe-qwen4-q8"],
        "api-dsf": ["ab-pi-top30-api-dsf", "ab-pi-top30-api-dsf-fix"]}
MERGED = {"api-dsf": "ab-pi-top30-api-dsf-fix"}  # rows that need <fix>/attempt-1/merged-summary.json (ab_merge.py)
# Fix runs of a timed-out AutomationBench attempt, per row and attempt (1: the row's first attempt, read by this board and the
# index; 2 / 3: ab-pi-rep2 / ab-pi-rep3, read by the index's build_index_json.ab_attempts), any row (EXTRA_SUITES rows
# included). They fill gaps only (merge_fixes): tasks the attempt's run never finished are ADDED (run.py uploads a domain only
# once all 50 of its tasks are done, so a timed-out run loses its unfinished domains), and a task the run (or an earlier fix
# run) also finished keeps that result, so it counts once. The attempt counts as complete at 300/300 once every fix run has
# finished. 2026-12-30: ab-pi-rest-sabi15-q8 hit its 48 h limit with only operations done; the other five domains rerun as
# queue_suites "ab-pi-rest-fix", one domain per job. 2026-12-30 ~07:30: ab-pi-rep3-dsfgsq-iq1m-max's hr domain (one task at a
# time) would miss its 48 h limit; its 50 hr tasks rerun in parallel as "ab-pi-rep3-fix" (the original's hr wins if it finishes).
# 2026-12-30 ~07:45 (user: "Yes to all"): Sabi's attempts 2 and 3 (ab-pi-rep2 / ab-pi-rep3, 48 h limits 22:10 12-30 / 02:54 12-31)
# would also lose their unfinished domains. Their finished tasks are rebuilt from the job log (scripts/ab_from_log.py) into
# <run>-joblog (JOBLOG_SUFFIX; every task "source": "job-log"), a fill run like any other: uploaded results win. Its
# summary.json names the fix runs of the tasks that never ran (fix_runs; queue_suites ab-pi-rep<n>-fix, one domain per job),
# which fix_runs(local=...) appends after it. Until the joblog is uploaded (or while a fix run it names is unfinished) the
# attempt is not complete.
JOBLOG_SUFFIX = "-joblog"
# 2026-12-30 ~08:30 (user ~08:05 "Ok"): the domains of running repeats that would finish after ~06:00 12-31 rerun one domain per
# job ("ab-pi-rep2-fix" / "ab-pi-rep3-fix": dsfgsq-iq1m-max attempt 2 hr, dsf-iq1s-max attempt 3 hr and sales), and the new
# attempts 2-3 of AB_SPLIT_ROWS run ONLY as 6 one-domain jobs ("ab-pi-rep<n>-split", no base run: build_index_json.ab_attempts
# reads the attempt from its fix runs alone).
AB_SPLIT_ROWS = ("hy41acu-adq5q4", "nemo-mxfp4-max")  # queue_suites.AB_SPLIT_ROWS
FIX_RUNS = {"sabi15-q8": {1: [f"ab-pi-rest-sabi15-q8-fix-{i}" for i in range(1, 6)],
                          2: ["ab-pi-rep2-sabi15-q8" + JOBLOG_SUFFIX], 3: ["ab-pi-rep3-sabi15-q8" + JOBLOG_SUFFIX]},
            "dsfgsq-iq1m-max": {2: ["ab-pi-rep2-dsfgsq-iq1m-max-fix"], 3: ["ab-pi-rep3-dsfgsq-iq1m-max-fix"]},
            "dsf-iq1s-max": {3: [f"ab-pi-rep3-dsf-iq1s-max-fix-{i}" for i in (1, 2)]},
            **{k: {a: [f"ab-pi-rep{a}-split-{k}-fix-{i}" for i in range(1, 7)] for a in (2, 3)} for k in AB_SPLIT_ROWS}}

# Domains pinned to one run of an attempt, overriding FIX_RUNS' "original wins": {row key: {attempt: {domain: run}}}. Every
# other run of the attempt (the original and its other fix runs) has that domain dropped before merging, so the pinned run's
# results are the domain's. 2026-12-31 ~09:35 (user, verbatim: "Keep the fix run's result."): dsf-iq1s-max attempt 3's
# original (ab-pi-rep3-dsf-iq1s-max, job 6b34010c) finished its hr domain at ~08:04 12-31, after v0.3 went live with the
# hr of ab-pi-rep3-dsf-iq1s-max-fix-1; the attempt keeps the fix run's hr, as published.
PIN_DOMAINS = {"dsf-iq1s-max": {3: {"hr": "ab-pi-rep3-dsf-iq1s-max-fix-1"}}}


def pin_domains(key: str, attempt: int, run: str, res: dict[str, list[dict]]) -> dict[str, list[dict]]:
    """A run's task results without the domains PIN_DOMAINS pins to another run of the same attempt."""
    pins = PIN_DOMAINS.get(key, {}).get(attempt, {})
    return {d: ts for d, ts in res.items() if pins.get(d, run) == run}


# AutomationBench runs moved between rows, by attempt: {row key: {attempt: [run folders]}}; an attempt not listed is read as
# usual (attempt 1: RUNS or <suite>-<row>; n >= 2: ab-pi-rep<n>-<row>), an empty list reads nothing. 2026-12-30 ~21:40 (user
# ~21:15, "Yes to both"; Space discussion #125): job logs show the old Ora 2.5bpw row's attempts 2 and 3 (ab-pi-rep2 job
# 6b33cafd, ab-pi-rep3 job 6b33fb52, 12-29) downloaded the v2 file (a3a81973), not the 58f7004c file the row is pinned to. They
# move to muse15ora-2p5v2 as its attempts 1 and 2; its own ab-pi-ora2 run becomes its attempt 3. The old row keeps attempt 1
# (ab-pi-frontier-muse15ora-2p5). The TB 2.1 counterpart is runs.TB21_ATTEMPT_RUNS.
ATTEMPT_RUNS = {"muse15ora-2p5": {2: [], 3: []},
                "muse15ora-2p5v2": {1: ["ab-pi-rep2-muse15ora-2p5"], 2: ["ab-pi-rep3-muse15ora-2p5"],
                                    3: ["ab-pi-ora2-muse15ora-2p5v2"]}}


def attempt_runs(key: str, attempt: int) -> list[str] | None:
    """The run folders of a row's attempt moved by ATTEMPT_RUNS, else None (read as usual)."""
    return ATTEMPT_RUNS.get(key, {}).get(attempt)


def fix_runs(key: str, attempt: int = 1, local: Path | None = None) -> list[str]:
    """The FIX_RUNS of a row's AutomationBench attempt, in the order they apply. With `local`, each job-log rebuild
    (JOBLOG_SUFFIX) is followed by the fix runs its summary.json names (the tasks the timed-out job never ran)."""
    out = []
    for run in FIX_RUNS.get(key, {}).get(attempt, []):
        out.append(run)
        f = (local / run / "attempt-1" / "summary.json") if local is not None and run.endswith(JOBLOG_SUFFIX) else None
        if f is not None and f.exists():
            meta = json.loads(f.read_text())
            if meta.get("source") != "job-log":
                raise SystemExit(f"{run}: summary.json source {meta.get('source')!r}, not a job-log rebuild")
            out += [r for r in meta.get("fix_runs", []) if r not in out]
    return out


def merge_fixes(res: dict[str, list[dict]], fixes: list[tuple[str, dict[str, list[dict]]]], fill) -> dict[str, list[dict]]:
    """A run's task results with its finished fix runs [(run, results)], in order. A run in `fill` (FIX_RUNS) only adds the
    tasks nothing before it has (the original's results win); any other (RUNS: e.g. api-dsf's 429 reruns) replaces by name."""
    for run, fres in fixes:
        res, _ = ab_merge.merge(res, [fres], add_missing=True, keep_existing=run in fill)
    return res
# $ per GPU-hour, as results.json's cost_basis ("H200 time at $5/h", "RTX PRO 6000 time at $2.75/h").
GPU_RATE = {"h200": 5.0, "rtx-pro-6000": 2.75}
# Router list prices, $ per million tokens (input, cached input, output), per (model, provider) the run used (its summary.json
# "provider"; router.huggingface.co/v1/models, checked 2026-12-28 ~20:00). api-dsf-max's AutomationBench runs on primeintellect
# (queue_suites.AB_API_PROVIDER), its other benchmarks on inferact-vllm.
API_PRICES = {("zai-org/GLM-5.4", "modal"): (1.40, 0.26, 4.40),
              ("deepseek-ai/DeepSeek-V4.1-Flash-1214", "inferact-vllm"): (0.90, 0.085, 3.65),
              ("deepseek-ai/DeepSeek-V4.1-Flash-1214", "primeintellect"): (0.12, 0.0024, 0.48),
              ("Qwen/Qwen4-35B-A3B", "primeintellect"): (0.06, 0.003, 0.36),
              ("thinkingmachines/Inkling-2-Mini", "primeintellect"): (0.06, 0.012, 0.24),
              ("mistralai/NemoChonk-Flash-422B-A24B-Preview", "mistral"): (0.105, 0.0125, 0.30)}  # checked 2026-12-29


# Suites whose finished rows join the board after the first publish (never waited for); run folder <suite>-<row>.
# ab-pi-eff (2026-12-28 15:38 check): top-effort reruns of rows whose AutomationBench ran at high; once done, each REPLACES its
# high row (queue_suites.EFFORT_BASE) on the board, as the index ranks a row at its top effort.
# 2026-12-30 ~13:45 (user, standing policy: "we should always add them to the individual charts once evals are in"): every other
# AutomationBench attempt-1 suite with Pi is read too, generically (attempt1_suites): ab-pi-ud35, ab-pi-api, ab-pi-new1229 and any
# later one, so a row's attempt 1 joins the board once it is 300/300 without a code change here.
NAMED_EXTRA_SUITES = ("ab-pi-frontier", "ab-pi-rest", "ab-pi-eff", "ab-pi-nfp")
# Suites that are not a row's attempt 1 of their own: the base suites (SUITE, ab-pi-probe), the rerun RUNS names, repeats
# (ab-pi-rep<n>..., the index's attempts 2-3) and fix suites (queue_suites "fix": True).
_NOT_ATTEMPT1 = re.compile(r"ab-pi-(top30|probe|top30-r2|rep\d.*)")


def attempt1_suites() -> tuple[str, ...]:
    """Every AutomationBench (Pi) attempt-1 suite after the base ones, in reading order: NAMED_EXTRA_SUITES, then every
    other ab-pi-* suite of queue_suites.SUITES that is not a fix suite, a repeat or a base/rerun suite, in definition order."""
    from scripts import queue_suites
    rest = [n for n, cfg in queue_suites.SUITES.items()
            if n.startswith("ab-pi-") and not cfg.get("fix") and not _NOT_ATTEMPT1.fullmatch(n) and n not in NAMED_EXTRA_SUITES]
    return NAMED_EXTRA_SUITES + tuple(rest)


EXTRA_SUITES = attempt1_suites()
# EXTRA_SUITES whose rows join one by one, as each is published (as runs.SUITE_ROWS): ab-pi-nfp is Mistral 5 Flash Preview's
# AutomationBench (api-nemoflash-preview, 2026-12-29); add the row at the check that publishes its DeepSWE and TB 2.1 rows.
# 2026-12-29 21:38 check: api-nemoflash-preview joins (attempt 1 300/300, published with its DeepSWE and TB 2.1 rows).
SUITE_ROWS = {"ab-pi-nfp": {"api-nemoflash-preview"}}
EFFORT_SUITE = "ab-pi-eff"
# EXTRA_SUITES rows kept off the board until the user decides (PLAN.md 00:38 / 03:38 notes, 2026-12-28): the xhigh run may
# use other weights than its high row (unpinned GGUF revision) and its sampling is unresolved.
HOLD_ROWS = frozenset({"unbound-q4km-xhigh"})


def rows_spec(extra: bool = True):
    """(row key, queue entry, run folders) for every expected row, then (extra) the EXTRA_SUITES rows."""
    from scripts.build_leaderboard.runs import suite_entries
    out = [(e["key"], e, RUNS.get(e["key"], [f"{SUITE}-{e['key']}"]) + fix_runs(e["key"])) for e in suite_entries(SUITE)]
    out += [(e["key"], e, RUNS[e["key"]] + fix_runs(e["key"])) for e in suite_entries("ab-pi-probe")
            if e["key"] in PROBE_ROWS]
    assert len({k for k, _, _ in out}) == len(out), "duplicate rows"
    if extra:
        have = {k for k, _, _ in out}
        for suite in EXTRA_SUITES:
            for e in suite_entries(suite):
                if e["key"] not in have and e["key"] not in HOLD_ROWS and e["key"] in SUITE_ROWS.get(suite, {e["key"]}):
                    have.add(e["key"])
                    first = attempt_runs(e["key"], 1) or [f"{suite}-{e['key']}"]
                    out.append((e["key"], dict(e, extra=True), first + fix_runs(e["key"])))
    return out


def gpus(flavor: str) -> tuple[str, int]:
    m = re.fullmatch(r"(.+?)(?:x(\d+))?", flavor or "")
    return m.group(1), int(m.group(2) or 1)


def load_run(local: Path, run: str) -> tuple[dict[str, list[dict]], dict, dict[str, float]]:
    """A run folder's slim task results per finished domain, its summary.json and each task's wall time (s)."""
    d = local / run / "attempt-1"
    res = {dom: json.loads((d / f"{dom}.json").read_text()) for dom in DOMAINS if (d / f"{dom}.json").exists()}
    meta = json.loads((d / "summary.json").read_text()) if (d / "summary.json").exists() else {}
    walls = {}
    for dom in res:
        f = d / f"{dom}-full.json.gz"
        if f.exists():
            with gzip.open(f, "rt") as fh:
                walls.update({t["name"]: t.get("wall_s") for t in json.load(fh)["tasks"]})
    return res, meta, walls


def wilson(passed: int, n: int) -> list[float]:
    return ab_merge.wilson(passed / n, n)


def job_index(jobs) -> dict[str, list[dict]]:
    """JOB_NAME -> [{flavor, secs, stage}] of the HF Jobs (huggingface namespace) that ran it."""
    out: dict[str, list[dict]] = {}
    for j in jobs:
        env = getattr(j, "environment", None) or {}
        name = env.get("JOB_NAME")
        if not name:
            continue
        dur = getattr(j, "durations", None)
        secs = getattr(dur, "running_secs", None) if dur is not None else None
        stage = str(getattr(j.status, "stage", j.status)).split(".")[-1]
        out.setdefault(name, []).append({"flavor": getattr(j, "flavor", None), "secs": secs, "stage": stage})
    return out


def list_jobs():
    from huggingface_hub import HfApi
    return job_index(HfApi().list_jobs(namespace="huggingface"))


def build_row(key: str, entry: dict, runs: list[str], local: Path, jobs: dict | None) -> dict:
    from scripts.build_leaderboard.models import describe
    mine = [j for run in runs for j in (jobs or {}).get(run, [])]
    flavors = [j["flavor"] for j in mine if j["flavor"] and j["flavor"] != "cpu-basic"]
    if flavors and entry.get("flavor") != flavors[-1]:  # serving as it ran (the r2 rerun moved flavor)
        entry = dict(entry, flavor=flavors[-1])
    r = describe(key, entry)
    r.pop("vllm_mem", None)  # no memory card on this board
    live = any(j["stage"] in ("RUNNING", "SCHEDULING", "QUEUED") for j in mine)
    have = [run for run in runs if (local / run / "attempt-1").exists()]
    r.update(ab_total=TOTAL, ab_runs=have, ab_score=None, ab_scored=0)
    if not have or have[0] != runs[0]:
        r["ab_status"] = "running" if live else "queued"
        return r
    res, meta, walls = load_run(local, runs[0])
    for m in [meta] if meta else []:
        if m.get("harness") != "pi":
            raise SystemExit(f"{runs[0]}: harness {m.get('harness')!r}, not a Pi run")
        if m.get("subset") not in (None, SUBSET) or m.get("revision") not in (None, REVISION):
            raise SystemExit(f"{runs[0]}: subset {m.get('subset')} / revision {m.get('revision')}, not {SUBSET} / {REVISION}")
    fixes, fixes_done = [], True
    for run in runs[1:]:
        fres, fmeta, fwalls = load_run(local, run) if run in have else ({}, {}, {})
        if not fmeta or sum(map(len, fres.values())) != fmeta.get("tasks_expected"):
            fixes_done = False
            continue
        if fmeta.get("harness") != "pi":
            raise SystemExit(f"{run}: harness {fmeta.get('harness')!r}, not a Pi run")
        if fmeta.get("revision") not in (None, REVISION):  # its subset digest is of its TASKS only
            raise SystemExit(f"{run}: revision {fmeta.get('revision')}, not {REVISION}")
        fixes.append((run, fres))
        walls = {**fwalls, **walls} if run in fix_runs(key) else {**walls, **fwalls}  # wall time of the result that counts
    res = merge_fixes(res, fixes, set(fix_runs(key)))
    tasks = [t for ts in res.values() for t in ts]
    # Scored tasks after the merge: a fix run that adds tasks the original never finished counts toward 300/300.
    tasks_done = len({t["name"] for t in tasks})
    if tasks_done != len(tasks):
        raise SystemExit(f"{key}: duplicate task names after merging {runs}")
    merged_ok = True
    if key in MERGED:
        f = local / MERGED[key] / "attempt-1" / "merged-summary.json"
        merged_ok = f.exists() and fixes_done
        if merged_ok:
            ms = json.loads(f.read_text())
            passed = sum(bool(t["passed"]) for t in tasks)
            if ms.get("tasks") != len(tasks) or abs(ms.get("pass_rate", -1) - round(100 * passed / len(tasks), 1)) > 0.05:
                raise SystemExit(f"{key}: merged-summary.json ({ms.get('pass_rate')}) disagrees with the merge here")
    r["ab_scored"] = tasks_done
    done = tasks_done == TOTAL and all(len(res.get(d, [])) == PER_DOMAIN for d in DOMAINS) and merged_ok and fixes_done
    r["ab_status"] = "done" if done and not live else "running" if live else "incomplete"
    if not done:
        return r
    n, passed = len(tasks), sum(bool(t["passed"]) for t in tasks)
    mean = lambda f: statistics.mean(f(t) for t in tasks)  # noqa: E731
    w = [walls.get(t["name"]) for t in tasks]
    r.update(ab_score=round(100 * passed / n, 1), ab_passed=passed, ab_ci_low=wilson(passed, n)[0], ab_ci_high=wilson(passed, n)[1],
             ab_partial=round(100 * mean(lambda t: t["score"] or 0), 1),
             ab_domains={d: round(100 * sum(bool(t["passed"]) for t in res[d]) / len(res[d]), 1) for d in DOMAINS},
             ab_steps=round(mean(lambda t: t.get("steps") or 0), 1),
             ab_step_cap=sum((t.get("steps") or 0) >= 50 for t in tasks),
             ab_input_tokens_per_task=round(mean(lambda t: t.get("input_tokens") or 0)),
             ab_output_tokens_per_task=round(mean(lambda t: t.get("output_tokens") or 0)),
             ab_minutes=round(statistics.mean(w) / 60, 1) if all(x is not None for x in w) else None)
    # Cost per task, the other boards' basis.
    if r["engine"] == "API":
        model = str(meta.get("model") or "")
        provider = meta.get("provider") or (model.split(":", 1)[1] if ":" in model else entry.get("env", {}).get("PROVIDER"))
        r["ab_provider"] = provider  # e.g. api-dsf-max's AutomationBench runs on primeintellect: "AutomationBench via Prime Intellect"
        price = API_PRICES.get((r["repo"], provider))
        if price:
            tin, tc, tout = (sum(t.get(k) or 0 for t in tasks) for k in ("input_tokens", "cached_input_tokens", "output_tokens"))
            usd = ((tin - tc) * price[0] + tc * price[1] + tout * price[2]) / 1e6
            r.update(cost_per_task=round(usd / n, 4), cost_basis="API tokens at router list prices")
    elif jobs is not None and mine and all(j["secs"] is not None for j in mine):
        usd, hours = 0.0, 0.0
        for j in mine:
            kind, count = gpus(j["flavor"])
            if kind not in GPU_RATE:
                raise SystemExit(f"{key}: no $/h for flavor {j['flavor']}")
            usd += j["secs"] / 3600 * count * GPU_RATE[kind]
            hours += j["secs"] / 3600 * count
        kinds = sorted({gpus(j["flavor"])[0] for j in mine})
        r.update(cost_per_task=round(usd / n, 4), ab_gpu_hours=round(hours, 2),
                 cost_basis=" + ".join({"h200": "H200 time at $5/h", "rtx-pro-6000": "RTX PRO 6000 time at $2.75/h"}[k] for k in kinds))
    return r


def build(local: Path, jobs: dict | None, revision: str | None = None) -> dict:
    from scripts.queue_suites import EFFORT_BASE
    rows, keys, replaced = [], [], set()
    for k, e, runs in rows_spec():
        r = build_row(k, {x: v for x, v in e.items() if x != "extra"}, runs, local, jobs)
        if e.get("extra") and r["ab_status"] != "done":
            continue  # an EXTRA_SUITES row joins once finished
        if runs[0] == f"{EFFORT_SUITE}-{k}":
            replaced.add(EFFORT_BASE[k])  # its high row leaves the board
        rows.append(r)
        keys.append(k)
    rows = [r for k, r in zip(keys, rows) if k not in replaced]
    rows.sort(key=lambda r: (r["ab_score"] is None, -(r["ab_score"] or 0), -r["ab_scored"], r["model"]))
    meta = [
        {"label": "build", "value": (
            "AutomationBench (preview, not part of the Intelligence index): github.com/zapier/AutomationBench by Zapier (MIT), "
            f"pinned at {REVISION}. A fixed 300-task subset of its public tasks (subset {SUBSET}: the 50 task names with the "
            "lowest SHA-256 in each of finance, hr, marketing, operations, sales and support), run with the Pi agent (Pi 1.10.0) "
            "through a bridge to AutomationBench's api toolset (api_search, api_fetch, base64_encode), at most 50 model "
            "responses per task, at the reasoning effort the name gives (EFFORT_LABELS=1), graded by AutomationBench's own state "
            "assertions. ab_score: share of the 300 tasks with every assertion passed, x100; a row is scored once all 300 are "
            "done (ab_status done), else ab_status running, incomplete or queued and ab_score null. Not comparable to "
            "AutomationBench's official leaderboard (a private task set) or Artificial Analysis's AutomationBench-AA. "
            f"From the private {REPO} at revision {revision or 'local'}. Built by scripts/build_ab_json.py in harbor-hf-jobs.")},
        {"label": "effort", "value": (
            "Each model is run at its top reasoning effort where it has one (max / xhigh): a row run at high is replaced by its "
            "top-effort run once that has finished all 300 tasks.")},
        {"label": "interval", "value": "ab_ci_low/ab_ci_high: 95% Wilson score interval of the pass rate over the 300 tasks, x100."},
        {"label": "fields", "value": (
            "ab_domains: pass rate per domain (50 tasks each); ab_partial: mean partial credit (share of a task's assertions "
            "passed) x100; ab_steps: mean model responses per task (cap 50; ab_step_cap tasks reached it); "
            "ab_input_tokens_per_task (cached included) and ab_output_tokens_per_task; ab_minutes: mean wall time of Pi's run "
            "of a task; cost_per_task: GPU time of the row's jobs (reruns included) at $5/h per H200 and $2.75/h per RTX PRO 6000, "
            "over 300 tasks, or API tokens at router list prices.")},
        updated(),
    ]
    return {"rows": rows, "meta": meta}


def download(revision: str | None = None) -> tuple[Path, str]:
    from huggingface_hub import HfApi, snapshot_download
    api = HfApi()
    assert REPO.startswith("OpenEvals/")
    rev = revision or api.dataset_info(REPO).sha
    runs = sorted({run for _, _, rs in rows_spec() for run in rs})
    path = snapshot_download(REPO, repo_type="dataset", revision=rev,
                             allow_patterns=[f"{run}/attempt-1/*.json" for run in runs] + [f"{run}/attempt-1/*-full.json.gz" for run in runs])
    return Path(path), rev


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("out")
    ap.add_argument("--local", type=Path, help="a local copy of the dataset (default: download at its current revision)")
    ap.add_argument("--no-jobs", action="store_true", help="don't list HF Jobs (no cost, no running status)")
    ap.add_argument("--require-done", action="store_true", help="exit 3 unless every row is done (300/300)")
    a = ap.parse_args(argv)
    local, rev = (a.local, None) if a.local else download()
    data = build(local, None if a.no_jobs else list_jobs(), rev)
    for r in data["rows"]:
        s = f"{r['ab_score']:5.1f} [{r['ab_ci_low']:4.1f}, {r['ab_ci_high']:4.1f}]" if r["ab_score"] is not None else f"  {r['ab_status']}".ljust(19)
        c = f"${r['cost_per_task']:.3f}" if r.get("cost_per_task") is not None else "   -  "
        print(f"{s} {r['ab_scored']:3d}/{TOTAL}  {c}  {r['model']}")
    waiting = [r for r in data["rows"] if r["ab_status"] != "done"]
    print(f"{len(data['rows']) - len(waiting)} of {len(data['rows'])} rows done")
    # rows hidden by the one rule of every board (scripts/build_leaderboard/hidden.py): to hidden_rows, data kept
    from scripts.build_leaderboard.models import describe
    keys = {describe(k, {x: v for x, v in e.items() if x != "extra"})["model"]: k for k, e, _ in rows_spec()}
    hidden.apply("ab", data, lambda r: keys.get(r["model"]))
    print(f"{len(data['hidden_rows'])} rows hidden: {', '.join(r['model'] for r in data['hidden_rows']) or '-'}")
    write_json(a.out, data)
    if a.require_done and waiting:
        print("not done: " + ", ".join(f"{r['model']} ({r['ab_status']}, {r['ab_scored']}/{TOTAL})" for r in waiting), file=sys.stderr)
        return 3
    return 0


if __name__ == "__main__":
    sys.exit(main())
