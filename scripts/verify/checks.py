"""The verify checks: each returns Check(section, id, title, status, evidence). Read-only: nothing here launches, cancels,
swaps, uploads or publishes. scripts/verify/__main__.py runs them and prints the report.
"""
from __future__ import annotations

import json
import re
import subprocess
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from pathlib import Path

from harbor_hf import reasoning_effort
from scripts.verify import live, logic as L, rules as R

ROOT = Path(__file__).resolve().parents[2]


@dataclass
class Check:
    section: str
    cid: str
    title: str
    status: str = L.PASS
    lines: list = field(default_factory=list)

    def add(self, status: str, text: str):
        self.lines.append((status, text))
        self.status = L.worst([self.status, status]) if status != L.INFO else self.status


class Ctx:
    """Everything fetched once and shared by the checks."""

    def __init__(self, probe: bool = True, logs: bool = True):
        import time
        t0 = time.time()
        step = lambda msg: print(f"[{time.time() - t0:5.0f}s] {msg}", file=sys.stderr, flush=True)  # noqa: E731
        self.api = live.api()
        self.now = live.now()
        self.jobs = live.active_jobs(self.api)
        self.do_probe, self.do_logs = probe, logs
        self.errors: list[str] = []
        try:
            from harbor_hf import models
            self.models = models.load()
        except Exception as e:  # noqa: BLE001
            self.models, _ = {}, self.errors.append(f"models.yaml: {e}")
        try:
            from scripts.queue_suites import (OFF_KEYS, OFF_QUEUE, PRUNED_1228, SKIP_1228, SKIP_1228_ROWS, TIED_1228,
                                              TIED_1228_RELEASED, TIED_1228_ROWS)
            self.off_keys, self.off_queue, self.pruned = set(OFF_KEYS), tuple(OFF_QUEUE), set(PRUNED_1228)
            # user-approved repeats of a tied row (2026-12-29: "yes, queue the NemoChonk Q8 max attempts")
            self.tied_released = set(TIED_1228_RELEASED)
            # SKIP_1228 (user 2026-12-28 ~16:15, Magnitude's quants get no new work) is checked like TIED_1228
            self.tied, self.tied_rows = {*TIED_1228, *SKIP_1228}, {*TIED_1228_ROWS, *SKIP_1228_ROWS}
        except Exception as e:  # noqa: BLE001
            self.off_keys, self.off_queue, self.pruned = set(), (), set()
            self.tied, self.tied_rows, self.tied_released = set(), set(), set()
            self.errors.append(f"scripts/queue_suites.py: {e}")
        step(f"{len(self.jobs)} active jobs listed")
        self.controllers = [j for j in self.jobs if j["labels"].get("gpu-queue-controller") == "1"]
        self.queue, self.specs, self.states, self.by_queue = {}, [], {}, {}
        if len(self.controllers) == 1 and self.controllers[0]["env"].get("QUEUE_B64"):
            try:
                controller = self.controllers[0]
                if controller["env"].get("QUEUE_CONTROL_VERSION") == "1":
                    from scripts.queue_control import effective
                    self.specs = effective(self.api, controller["id"])
                    for spec in self.specs:
                        suite = spec["labels"]["queue"].partition("__")[0]
                        self.queue.setdefault(suite, []).append(spec)
                else:
                    self.queue = live.controller_queue(controller["env"])
                    self.specs = [s for v in self.queue.values() for s in v]
                self.states = live.spec_states(self.api, self.specs)
            except Exception as e:  # noqa: BLE001
                self.errors.append(f"controller queue: {type(e).__name__}: {e}")
        # The stop list (scripts/stop_list.py, read by the controller every cycle): stopped pending specs are OFF in this
        # view, so 2.2 and 2.8 ignore them; 2.4 fails a running job launched after its key was stopped.
        self.stop, self.stopped = None, set()
        try:
            from scripts import gpu_queue as gq
            st = gq.StopList(self.api, log=lambda *a: None)
            st.refresh(force=True)
            if not st.loaded:
                raise RuntimeError(f"{gq.STOP_REPO}/{gq.STOP_FILE} not readable")
            self.stop = st.data
            for s in self.specs:
                k = s["labels"]["queue"]
                if gq.stop_match(self.stop, k) and self.states.get(k) == "pending":
                    self.states[k] = "off"
                    self.stopped.add(k)
        except Exception as e:  # noqa: BLE001
            self.errors.append(f"stop list: {type(e).__name__}: {e}")
        step(f"controller queue read: {len(self.specs)} specs ({len(self.stopped)} pending specs on the stop list)")
        # Eval jobs: Harbor orchestrators and AutomationBench runs (not sandboxes, not controllers, not other sessions'
        # benchmarks such as PerceptionBench: L.is_foreign_bench).
        self.evals = [j for j in self.jobs if j["stage"] == "RUNNING" and not j["labels"].get("hf-sandbox")
                      and not j["labels"].get("gpu-queue-controller") and not L.is_foreign_bench(j)
                      and (j["labels"].get("queue") or j["labels"].get("harbor-orchestrator")
                           or j["env"].get("BENCHMARK"))]
        self.logs, self.infos = {}, {}
        if logs:
            for jid, lines in live.many_logs(self.api, [j["id"] for j in self.evals]).items():
                if isinstance(lines, Exception):
                    self.errors.append(f"logs {jid}: {type(lines).__name__}: {lines}")
                    continue
                self.logs[jid] = lines
                self.infos[jid] = L.parse_log(lines)
        step(f"{len(self.infos)} job logs read")
        self.probes = {}
        if probe:
            import concurrent.futures as cf
            gpu_evals = [j for j in self.evals if L.gpus(j["flavor"])[0]]
            with cf.ThreadPoolExecutor(12) as ex:
                for j, res in zip(gpu_evals, ex.map(live.probe_server, gpu_evals)):
                    self.probes[j["id"]] = res
        step(f"{len(self.probes)} model servers probed")
        self.index = self.tb21 = None
        try:
            self.space_sha = live.space_sha()
            self.index = live.space_json("index.json", self.space_sha)
            self.tb21 = live.space_json("tb21.json", self.space_sha)
        except Exception as e:  # noqa: BLE001
            self.space_sha = None
            self.errors.append(f"Space index.json/tb21.json: {type(e).__name__}: {e}")

    # helpers
    def row_of(self, key: str) -> tuple[str, str, int | None]:
        suite, _, spec = key.partition("__")
        row, part = L.split_row(spec, self.models)
        return suite, row, part

    def ranked(self) -> list[str]:
        rows = (self.index or {}).get("rows") or []
        return [r["key"] for r in sorted(rows, key=lambda r: r.get("rank") or 10**6)]

    def tb21_of(self, row: str) -> float | None:
        for r in ((self.index or {}).get("rows") or []) + ((self.index or {}).get("unranked") or []):
            if r.get("key") == row and r.get("tb21") is not None:
                return float(r["tb21"])
        for r in (self.tb21 or {}).get("rows") or []:
            if any(re.search(rf"-{re.escape(row)}(-fix|-\d+)?$", x) for x in r.get("tb21_runs") or []):
                v = r.get("tb21_score", r.get("tb21_r1_mean"))
                return float(v) if v is not None else None
        return None

    def label(self, j: dict) -> str:
        return j["labels"].get("queue") or j["env"].get("JOB_NAME") or j["id"]

    def pending_or_live(self) -> list[dict]:
        return [s for s in self.specs if self.states.get(s["labels"]["queue"]) in ("pending", "live")]


def _age_min(ctx: Ctx, j: dict) -> float | None:
    t = j.get("started") or j.get("created")
    return (ctx.now - t).total_seconds() / 60 if t else None


def _engine(env: dict) -> str:
    if env.get("FERMION_MODEL") or "fermion" in str(env.get("ENTRY", "")):
        return "fermion"
    if env.get("CUCKOO_MODEL") or "cuckoo" in str(env.get("ENTRY", "")):
        return "cuckoo"
    if env.get("VLLM_MODEL"):
        return "vllm"
    if env.get("EXL3_MODEL"):
        return "tabby"
    if env.get("GGUF_REPO") or "llama" in str(env.get("ENTRY", "")):
        return "llama"
    return "api"


# ============================================================================================================ 1. GPUs

def check_caps(ctx: Ctx) -> Check:
    c = Check("1 GPUs busy", "1.1", "GPU caps: H200 = 50, RTX PRO 6000 = 15 (exactly full, never above)")
    used, other = L.count_gpus(ctx.jobs)
    st, text = L.cap_status(used)
    c.add(st, text + " (RUNNING + SCHEDULING, GPUs not jobs, project=farm excluded)")
    farm = sum(L.gpus(j["flavor"])[1] for j in ctx.jobs if L.is_farm(j))
    if farm:
        c.add(L.INFO, f"{farm} GPU(s) of project=farm jobs not counted (user 2026-12-24 08:40)")
    sched = [j for j in ctx.jobs if j["stage"] == "SCHEDULING" and L.gpus(j["flavor"])[0] in R.CAPS]
    if sched:
        c.add(L.INFO, f"{len(sched)} GPU job(s) SCHEDULING: " + ", ".join(ctx.label(j) for j in sched[:6]))
    return c


def check_flavors(ctx: Ctx) -> Check:
    c = Check("1 GPUs busy", "1.2", "No other GPU flavors; builds on cpu-performance / cpu-xl")
    _, other = L.count_gpus(ctx.jobs)
    ours = [j for j in other if L.is_ours(j)]
    for j in ours:
        c.add(L.FAIL, f"{ctx.label(j)} ({j['id']}) on {j['flavor']}: only h200 / rtx-pro-6000 are allowed")
    for j in other:
        if j not in ours:
            c.add(L.INFO, f"{j['id']} on {j['flavor']} is not ours (labels {sorted(j['labels'])[:4]}): ignored")
    for j in ctx.jobs:
        name = " ".join([j["labels"].get("name", ""), j["env"].get("JOB_NAME", ""), j["labels"].get("project", "")])
        if re.search(r"\bbuild\b|-build", name) and L.gpus(j["flavor"])[0]:
            c.add(L.FAIL, f"build job {j['id']} on GPU flavor {j['flavor']} (builds go on {'/'.join(R.CPU_BUILD_FLAVORS)})")
    if not c.lines:
        c.add(L.PASS, "every GPU job is h200* or rtx-pro-6000*; no build on a GPU")
    return c


def _diagnostic_source(ctx: Ctx, job_id: str) -> bool:
    """True if a (retired) source controller's manifest holds diagnostic suites only (rules.DIAGNOSTIC_SUITES)."""
    try:
        env = ctx.api.inspect_job(namespace=R.NS, job_id=job_id).environment or {}
        suites = list(live.controller_queue(env))
    except Exception:  # noqa: BLE001 - unreadable: not counted as diagnostic, so 1.3 fails on the count
        return False
    return bool(suites) and all(L.is_diagnostic(x) for x in suites)


def check_controller(ctx: Ctx) -> Check:
    c = Check("1 GPUs busy", "1.3", "Exactly one consolidated controller, four sources (+ at most one diagnostic dry source), "
              "cycling")
    n = len(ctx.controllers)
    if n != 1:
        c.add(L.FAIL, f"{n} active controllers (label gpu-queue-controller=1): " + ", ".join(j["id"] for j in ctx.controllers))
        return c
    j = ctx.controllers[0]
    env = j["env"]
    c.add(L.PASS, f"one controller {j['id']} ({j['labels'].get('queue-suites')}), {len(ctx.specs)} specs in "
          f"{len(ctx.queue)} suites")
    srcs = (env.get("SOURCES") or "").split()
    # A dry source whose suites are all diagnostic (rules.DIAGNOSTIC_SUITES) is the extra one the rules allow.
    dry = [s for s in srcs if s not in R.FIXED_SOURCES]
    diag = [s for s in dry if len(dry) > 1 and _diagnostic_source(ctx, s)]
    n_ok = R.N_SOURCES + len(diag) if len(diag) <= R.N_DIAGNOSTIC_SOURCES else R.N_SOURCES
    if j["labels"].get("queue-suites") != "consolidated" or len(srcs) != n_ok:
        c.add(L.FAIL, f"not a consolidated controller with {R.N_SOURCES} sources (+ at most {R.N_DIAGNOSTIC_SOURCES} "
              f"diagnostic dry source): SOURCES={srcs}, diagnostic {diag}")
    else:
        missing = [f"{i[:8]} ({n})" for i, n in R.FIXED_SOURCES.items() if i not in srcs]
        dry = [s for s in dry if s not in diag]
        if missing:
            c.add(L.FAIL, "fixed sources missing: " + ", ".join(missing))
        else:
            c.add(L.PASS, "sources: " + ", ".join(
                f"{R.FIXED_SOURCES.get(s, 'diagnostic dry' if s in diag else 'dry')} {s[:8]}" for s in srcs))
        active = {x["id"] for x in ctx.jobs}
        live_src = [s for s in srcs if s in active]
        if live_src:
            c.add(L.FAIL, f"source controller(s) still active (not retired): {live_src}")
        if len(dry) != 1:
            c.add(L.WARN, f"expected one dry source, found {dry}")
    try:
        tail = live.tail_lines(ctx.api, j["id"], 400)
        cyc = [x for x in tail if re.match(r"\d{4}-\d\d-\d\d \d\d:\d\d:\d\d H200 \d+/\d+", x)]
        if cyc:
            t = datetime.strptime(cyc[-1][:19], "%Y-%m-%d %H:%M:%S").replace(tzinfo=ctx.now.tzinfo)
            age = max(0.0, (ctx.now - t).total_seconds() / 60)
            st = L.PASS if age <= 15 else L.FAIL
            c.add(st, f"last cycle {age:.0f} min ago: {cyc[-1][20:140]}")
        else:
            c.add(L.WARN, "no cycle line in the last 400 log lines (still READY-waiting for its sources?)")
        bad = [x for x in tail[-200:] if re.search(r"Traceback|Rechecking job history next cycle", x)]
        if bad:
            c.add(L.WARN, f"{len(bad)} error line(s) in the recent log, e.g. {bad[-1][:120]}")
        for st, text in L.controls_verdict(tail, ctx.now) if env.get("QUEUE_CONTROL_VERSION") == "1" else []:
            c.add(st, text)
    except Exception as e:  # noqa: BLE001
        c.add(L.WARN, f"could not read the controller log: {type(e).__name__}: {e}")
    # Live controls (PR #261): the controller must have acknowledged the current stop.json / queues revision.
    if env.get("QUEUE_CONTROL_VERSION") != "1":
        c.add(L.WARN, "controller predates live controls (no QUEUE_CONTROL_VERSION=1): stop-list edits get no QUEUE_ACK")
    else:
        try:
            from scripts import gpu_queue as gq
            info = ctx.api.dataset_info(gq.STOP_REPO)
            commits = ctx.api.list_repo_commits(gq.STOP_REPO, repo_type="dataset")
            logs = live.log_lines(ctx.api, j["id"], timed=False)
            c.add(*L.ack_verdict(logs, j["id"], info.sha, commits[0].created_at if commits else None, ctx.now))
        except Exception as e:  # noqa: BLE001
            c.add(L.WARN, f"could not check QUEUE_ACK: {type(e).__name__}: {e}")
    return c


def check_depth(ctx: Ctx) -> Check:
    c = Check("1 GPUs busy", "1.4", f"Queue depth >= ~{R.QUEUE_DEPTH_H:.0f} h of launchable work per GPU kind")
    if not ctx.specs:
        c.add(L.FAIL, "no controller queue to read")
        return c
    pending = [s for s in ctx.specs if ctx.states.get(s["labels"]["queue"]) == "pending"]
    d = L.queue_depth(pending)
    st, text = L.depth_verdict(d)
    c.add(st, f"{len(pending)} pending specs: {text} (rough: ROUND_H per {R.N_CONCURRENT}-task round)")
    states = Counter(ctx.states.values())
    c.add(L.INFO, "spec states: " + ", ".join(f"{k} {v}" for k, v in states.most_common()))
    if st != L.PASS:
        c.add(L.INFO, "approved fillers (AGENTS.md: fill idle GPUs without asking): " + "; ".join(R.FILLERS))
    return c


def check_idle(ctx: Ctx) -> Check:
    c = Check("1 GPUs busy", "1.5", "No idle eval jobs (idle rule of 2026-12-27 01:55)")
    if not ctx.do_logs:
        c.add(L.SKIP, "logs not read (--no-logs)")
        return c
    idle, zero = [], []
    for j in ctx.evals:
        kind = L.gpus(j["flavor"])[0]
        info = ctx.infos.get(j["id"])
        if not kind or info is None:
            continue
        env = j["env"]
        bench = L.bench_of(env, j["labels"])
        tasks = [t for t in (env.get("TASKS") or "").split(",") if t and not t.startswith("set:")] or None
        n_tasks = len(tasks) if tasks else info.n_tasks
        if bench == "automationbench":
            n_tasks = 300
        mult = float(env.get("TIMEOUT_MULTIPLIER") or 1.0)
        limit = L.unfinished_limit(bench, tasks, info, mult)
        ok, busy, note = ctx.probes.get(j["id"], (None, None, "not probed"))
        is_idle, why = L.idle_verdict(ctx.now, info, n_tasks=n_tasks, limit_s=limit, live_busy=busy, server_ok=ok,
                                      engine=_engine(env))
        line = f"{ctx.label(j)} ({j['id'][:8]}, {j['flavor']}): {why}"
        if is_idle:
            idle.append(line)
        elif "0 busy" in why or "unknown" in why or "uploading" in why:
            zero.append(line)
    for x in idle:
        c.add(L.FAIL, "IDLE " + x)
    for x in zero:
        c.add(L.INFO, x)
    if not idle:
        c.add(L.PASS, f"none of {sum(1 for j in ctx.evals if L.gpus(j['flavor'])[0])} GPU eval jobs is idle by the rule")
    return c


def check_timeouts(ctx: Ctx, hours: int = 36) -> Check:
    c = Check("1 GPUs busy", "1.6", "Jobs that hit their 24 h limit have a fix suite for their unscored tasks")
    since = ctx.now - timedelta(hours=hours)
    try:
        ended = live.ended_jobs(ctx.api, ("ERROR",), since=since - timedelta(hours=25))
    except Exception as e:  # noqa: BLE001
        c.add(L.WARN, f"could not list ERROR jobs: {type(e).__name__}: {str(e)[:120]}")
        return c
    hit = [j for j in ended if j["stage"] == "ERROR" and j["labels"].get("queue") and "timeout" in j["message"].lower()
           and (j.get("finished") or j["created"]) >= since]
    if hit:  # fix runs start after the timeout: list ended jobs back to the earliest hit only (one stage per request)
        first = min(j["created"] for j in hit)
        for stage in ("COMPLETED", "CANCELED"):
            try:
                ended += live.ended_jobs(ctx.api, (stage,), since=first)
            except Exception as e:  # noqa: BLE001
                c.add(L.INFO, f"could not list {stage} jobs ({type(e).__name__}); older fix runs may be missed")
    # fix runs: controller specs, and every job (active or ended) by queue label or JOB_NAME (older fixes were named
    # <suite>-<row>-fix-<n> outside the controller)
    keys = set(ctx.states) | {x for j in ctx.jobs + ended for x in (j["labels"].get("queue", ""), j["env"].get("JOB_NAME", ""))}
    for j in hit:
        suite, row, _ = ctx.row_of(j["labels"]["queue"])
        fixes = L.timeout_fixes(j["labels"]["queue"], row, keys, ctx.models)  # same benchmark AND row
        if fixes:
            c.add(L.PASS, f"{j['labels']['queue']} timed out; fix: {', '.join(fixes[:3])}")
        else:
            c.add(L.WARN, f"{j['labels']['queue']} ({j['id'][:8]}) hit the 24 h limit, no fix spec found for {row}: "
                  "queue its unscored tasks (FIX_TASKS) or note why not")
    if not hit:
        c.add(L.PASS, f"no queue job hit its 24 h limit in the last {hours} h")
    return c


def check_orphans(ctx: Ctx) -> Check:
    c = Check("1 GPUs busy", "1.7", "No orphaned sandboxes (trial finished, sandbox still running)")
    if not ctx.do_logs:
        c.add(L.SKIP, "logs not read")
        return c
    finished = {}
    for info in ctx.infos.values():
        for t, trial, *_ in info.trials:
            if t:
                finished[trial] = t
    sbx = [j for j in ctx.jobs if j["labels"].get("hf-sandbox") and j["stage"] == "RUNNING"]
    orphans = L.orphan_sandboxes(sbx, finished, ctx.now)
    for j, why in orphans[:15]:
        c.add(L.WARN, f"sandbox {j['id']} ({j['flavor']}): {why}; cancel it (`hf jobs cancel {j['id']} --namespace huggingface`)")
    if len(orphans) > 15:
        c.add(L.WARN, f"... and {len(orphans) - 15} more")
    old = [j for j in sbx if L.sandbox_trial(j["labels"]) not in finished
           and (ctx.now - j["created"]).total_seconds() > 12 * 3600]
    if old:
        c.add(L.INFO, f"{len(old)} sandbox(es) older than 12 h with no TRIAL line in a running log (other sessions, TB 4.1 "
              f"trials, or parents that ended): check by hand, e.g. {', '.join(j['id'] for j in old[:3])}")
    if not orphans:
        c.add(L.PASS, f"no running sandbox (of {len(sbx)}) outlived its finished trial by 30+ min")
    return c


def check_busy(ctx: Ctx) -> Check:
    c = Check("1 GPUs busy", "1.8", "Busy-slot share (60-80% is normal for agentic evals) and fermion /health")
    rows, unknown = [], []
    for j in ctx.evals:
        if not L.gpus(j["flavor"])[0]:
            continue
        env = j["env"]
        slots = int(env.get("N_CONCURRENT") or 4)
        ok, busy, note = ctx.probes.get(j["id"], (None, None, ""))
        if _engine(env) == "fermion":
            c.add(L.PASS if ok else L.FAIL, f"{ctx.label(j)}: {note}")
            continue
        if busy is None:
            info = ctx.infos.get(j["id"])
            busy = info.busy[-1][1] if info and info.busy else None
        if busy is None:
            unknown.append(ctx.label(j))
            continue
        rows.append((min(busy, slots), slots))
    b, s, share = L.busy_share(rows)
    if share is None:
        c.add(L.WARN, "no busy-slot figure")
    else:
        c.add(L.PASS if share >= R.BUSY_SHARE_WARN else L.WARN, f"busy slots {b}/{s} = {share:.0%} over {len(rows)} jobs (live /metrics)")
    if unknown:
        c.add(L.INFO, f"no metrics for {len(unknown)} job(s): {', '.join(unknown[:5])}")
    return c


# ============================================================================================================ 2. worth

def _group_progress(ctx: Ctx, suite: str, row: str) -> tuple[int, float | None, list[str]]:
    """Scored tasks and mean over every part of (suite, row): running parts from their logs, ended ones from log tails."""
    scored, total, parts = 0, 0.0, []
    for j in ctx.evals:
        s, r, _ = ctx.row_of(ctx.label(j))
        info = ctx.infos.get(j["id"])
        if (s, r) == (suite, row) and info and info.progress and info.progress[3] is not None:
            scored += info.progress[1]
            total += info.progress[1] * info.progress[3]
            parts.append(j["id"])
    return scored, (total / scored if scored else None), parts


def check_low(ctx: Ctx) -> Check:
    c = Check("2 Worth running", "2.1", "Low-score rules: 1st attempt < 5% at >= 50% scored (small models exempt); "
              "later attempt < 5% after 25+")
    seen = set()
    for j in ctx.evals:
        env = j["env"]
        bench = L.bench_of(env, j["labels"])
        if bench == "automationbench" or bench not in R.BENCH_TASKS:
            continue  # AutomationBench scores stay private; no low-score rule there
        suite, row, _ = ctx.row_of(ctx.label(j))
        if L.is_diagnostic(suite):
            continue
        base = re.sub(r"-fix\d*$", "", suite)
        if (base, row) in seen:
            continue
        seen.add((base, row))
        scored, mean, parts = _group_progress(ctx, suite, row)
        info = ctx.infos.get(j["id"])
        gb = info.model_gb if info else None
        st, why = L.low_score_verdict(L.attempt_of(suite), scored, mean, bench, gb)
        if st != L.PASS:
            c.add(st, f"{suite}__{row} ({len(parts)} running part(s)): {why}")
    if c.status == L.PASS and not c.lines:
        c.add(L.PASS, f"no running row is under 5% where a rule applies ({len(seen)} row/suite groups)")
    c.add(L.INFO, "running parts only: an ended part's PROGRESS is not summed; check deferred_low.json candidates "
          "by hand when a row is close")
    return c


def check_repeats(ctx: Ctx) -> Check:
    c = Check("2 Worth running", "2.2", f"Repeats and AutomationBench only for the live index top {R.TOP_N}")
    ranked = ctx.ranked()
    if not ranked:
        c.add(L.FAIL, "live index.json not read")
        return c
    rows, excepted, tied = defaultdict(set), defaultdict(set), defaultdict(set)
    tied_rows = getattr(ctx, "tied_rows", set())
    # 2026-12-29 ~07:20 (user: "yes, queue the NemoChonk Q8 max attempts"): these specs of a tied row are approved new work
    released = getattr(ctx, "tied_released", set())

    def is_released(label):  # ab-pi-rep<n>-split parts of a released ab-pi-rep<n> spec (AB_SPLIT_ROWS, PR #329) count as it
        m = re.match(r"(ab-pi-rep\d)-split(?:-fix)?__(.+?)(?:-\d+)?$", label)
        return label in released or bool(m and f"{m.group(1)}__{m.group(2)}" in released)

    def tied_row(row):  # a tied twin is listed under its base (nemo-q8-gt) or itself (tcap-fp8-xhigh, 2026-12-29 8-bit policy)
        return row in tied_rows or L.effort_base(row) in tied_rows
    for j in ctx.evals:
        suite, row, _ = ctx.row_of(ctx.label(j))
        if L.is_diagnostic(suite):
            continue
        if L.attempt_of(suite) > 1 or suite.startswith(("ab-pi-", "effort-")):
            if tied_row(row) and not is_released(ctx.label(j)):
                tied[row].add(f"{suite} running")
                continue
            (excepted if L.top30_exception(suite, row, ranked) else rows)[row].add(f"{suite} running")
    for s in ctx.pending_or_live():
        suite, row, _ = ctx.row_of(s["labels"]["queue"])
        if L.is_diagnostic(suite):
            continue
        if L.attempt_of(suite) > 1 or suite.startswith(("ab-pi-", "effort-")):
            where = f"{suite} {ctx.states[s['labels']['queue']]}" + (" (deferred)" if s.get("defer") else "")
            if tied_row(row) and "fix" not in suite and not is_released(s["labels"]["queue"]):
                tied[row].add(where)
                continue
            (excepted if L.top30_exception(suite, row, ranked) else rows)[row].add(where)
    # 2026-12-28 ~14:40 (user: "yes, apply the tied-quant rule"): a larger quant tied with a smaller one of its model gets no
    # new work (queue_suites.TIED_1228); its jobs that launched before the swap finish
    for row in sorted(tied):
        pend = sorted(x for x in tied[row] if " pending" in x)
        if pend:
            c.add(L.FAIL, f"{row}: tied/skipped quant (TIED_1228/SKIP_1228) but would launch {', '.join(pend[:4])}")
        else:
            c.add(L.INFO, f"{row}: tied/skipped quant (TIED_1228/SKIP_1228), left to finish: {', '.join(sorted(tied[row])[:4])}")
    for row in sorted(excepted):
        r = L.top_rank(row, ranked)
        why = L.top30_exception(min(excepted[row]).split()[0], row, ranked)
        c.add(L.INFO, f"{row} ({'#%d' % r if r else 'unranked'}): {why}; {', '.join(sorted(excepted[row])[:4])}")
    for row in sorted(rows):
        st, why = L.repeat_verdict(row, ranked, pending=any(" pending" in x for x in rows[row]))
        if st != L.PASS:
            c.add(st, f"{row}: {why}; {', '.join(sorted(rows[row])[:4])}")
    c.add(L.PASS if c.status == L.PASS else L.INFO,
          f"{len(rows)} rows with repeats/AutomationBench running or queued, checked against index.json @ {ctx.space_sha[:8] if ctx.space_sha else '?'}")
    return c


def check_tb41(ctx: Ctx) -> Check:
    c = Check("2 Worth running", "2.3", f"TB 4.1 only for rows with TB 2.1 >= {R.TB41_MIN_TB21:.0f}%")
    rows = defaultdict(set)
    for j in ctx.evals:
        if L.bench_of(j["env"], j["labels"]) == "terminal-bench":
            _, row, _ = ctx.row_of(ctx.label(j))
            rows[row].add("running")
    for s in ctx.pending_or_live():
        if L.bench_of(s["env"], s["labels"]) == "terminal-bench":
            _, row, _ = ctx.row_of(s["labels"]["queue"])
            rows[row].add(ctx.states[s["labels"]["queue"]])
    for row in sorted(rows):
        st, why = L.tb41_verdict(ctx.tb21_of(row))
        if st == L.WARN and row in R.UD35_ROWS and ctx.tb21_of(row) is None:
            st, why = L.INFO, f"{why}: {R.UD35_ROWS[row]}, TB 4.1 queued in the TB 4.1 stage before its TB 2.1 lands"
        if st == L.WARN and row in R.COV3_TB41_EARLY and ctx.tb21_of(row) is None:
            st, why = L.INFO, f"{why}: {R.COV3_TB41_EARLY[row]}, TB 4.1 queued (tier cov3b) before its TB 2.1 lands"
        if st != L.PASS:
            c.add(st, f"{row}: {why} ({', '.join(sorted(rows[row]))})")
    if not c.lines:
        c.add(L.PASS, f"{len(rows)} TB 4.1 rows running/queued, all with TB 2.1 >= {R.TB41_MIN_TB21:.0f}")
    return c


def check_off(ctx: Ctx) -> Check:
    c = Check("2 Worth running", "2.4", "Nothing the user took off runs (OFF_KEYS, off rows, licence holds)")
    for j in ctx.evals:
        key = ctx.label(j)
        _, row, _ = ctx.row_of(key)
        why = L.off_reasons(key, row, ctx.off_keys, ctx.off_queue)
        if why and key in getattr(ctx, "pruned", ()) and not L.off_reasons(key, row, ctx.off_keys - ctx.pruned, ctx.off_queue):
            # pruned 2026-12-28 (PRUNED_1228: off the Pareto frontiers, outside the top 30): a job that launched before the
            # controller swap finishes; only its relaunch is off
            c.add(L.INFO, f"RUNNING {key} ({j['id'][:8]}): pruned 2026-12-28 (PRUNED_1228), left to finish")
        elif why and key in getattr(ctx, "tied", ()) and not L.off_reasons(key, row, ctx.off_keys - ctx.tied, ctx.off_queue):
            # tied quant 2026-12-28 ~14:40 (TIED_1228: a smaller quant of the same model is statistically tied): same
            c.add(L.INFO, f"RUNNING {key} ({j['id'][:8]}): tied/skipped quant 2026-12-28 (TIED_1228/SKIP_1228), left to finish")
        elif why:
            c.add(L.FAIL, f"RUNNING {key} ({j['id'][:8]}): {'; '.join(why)}")
        for _p, note in R.matches(R.LICENCE_NOTES, row):
            c.add(L.INFO, f"{key}: {note}")
            if row.startswith("neutrino2") and ctx.now.date().isoformat() > R.NEUTRINO_EVAL_UNTIL:
                c.add(L.FAIL, f"{key}: Neutrino-2 evaluation window ended {R.NEUTRINO_EVAL_UNTIL}")
    for s in ctx.specs:
        key = s["labels"]["queue"]
        state = ctx.states.get(key)
        _, row, _ = ctx.row_of(key)
        why = L.off_reasons(key, row, ctx.off_keys, ctx.off_queue)
        if why and state in ("pending", "live") and not s.get("off"):
            c.add(L.FAIL, f"controller would launch {key} ({state}): {'; '.join(why)}")
        elif why and key in ctx.off_keys and not s.get("off") and state not in ("pending", "live"):
            c.add(L.INFO, f"{key}: off in the repo, {state} in the controller (not launchable)")
    # 8-bit policy (user, 2026-12-29 ~20:40, "go with your 8-bit suggestion"): no new 8-bit quants (queue_suites.NO_NEW_8BIT);
    # the 8-bit rows of models.yaml at the decision (EIGHTBIT_ROWS_1229) are grandfathered
    from scripts.queue_suites import EIGHTBIT_ROWS_1229, is_8bit, new_8bit_rows
    m = getattr(ctx, "models", None) or {}
    for row in new_8bit_rows(m):
        c.add(L.WARN, f"{row}: new 8-bit row in models.yaml (no new 8-bit quants since 2026-12-29 ~20:40; RULES.md 2)")
    for s in ctx.specs:
        key = s["labels"]["queue"]
        _, row, _ = ctx.row_of(key)
        if (ctx.states.get(key) in ("pending", "live") and row not in EIGHTBIT_ROWS_1229
                and is_8bit(row, m.get(row, {}).get("env", {}))):
            c.add(L.WARN, f"{key} ({ctx.states.get(key)}): 8-bit row queued after the 2026-12-29 no-new-8-bit policy")
    stop = getattr(ctx, "stop", None)
    if stop is None:
        c.add(L.WARN, "stop list (OpenEvals/eval-queue-control stop.json) not read")
    else:
        from scripts.stop_list import launched_after_stop
        for j, st, why in launched_after_stop(stop, ctx.evals):
            if st == "FAIL":
                c.add(L.FAIL, f"RUNNING {ctx.label(j)} ({j['id'][:8]}) launched after its key was stopped: {why}")
            else:
                c.add(L.INFO, f"RUNNING {ctx.label(j)} ({j['id'][:8]}): on the stop list, launched before the entry ({why}); "
                      f"`python scripts/stop_list.py cancel ...` to stop it")
        n = sum(map(len, stop.values()))
        c.add(L.INFO, f"stop list: {n} entries, {len(getattr(ctx, 'stopped', ()))} pending specs held off by it"
              + (" (fold them into OFF_KEYS at the next rebuild)" if n else ""))
    if c.status == L.PASS:
        c.add(L.PASS, f"no running job or launchable spec is off the queue ({len(ctx.off_keys)} OFF_KEYS)")
    return c


def check_harness(ctx: Ctx) -> Check:
    c = Check("2 Worth running", "2.5", f"AutomationBench with AGENT=pi only; N_CONCURRENT={R.N_CONCURRENT} "
              f"(AutomationBench {R.AB_SLOTS})")
    bad = 0
    for env, name in [({"JOB_FLAVOR": j.get("flavor"), **j["env"]}, ctx.label(j)) for j in ctx.evals] + \
                     [({"JOB_FLAVOR": s.get("flavor"), **s["env"]}, s["labels"]["queue"] + " (spec)") for s in ctx.pending_or_live()]:
        model_env = (ctx.models.get(ctx.row_of(name.split(" ")[0])[1]) or {}).get("env")
        for st, why in (L.ab_harness_verdict(env), L.concurrency_verdict(env, model_env, name.split(" ")[0])):
            if st != L.PASS:
                bad += 1
                c.add(st, f"{name}: {why}")
    if not bad:
        c.add(L.PASS, f"{len(ctx.evals)} running jobs and {len(ctx.pending_or_live())} pending/live specs comply")
    return c


def check_speed(ctx: Ctx) -> Check:
    c = Check("2 Worth running", "2.6", f"Serving speed: >= ~{R.PROBE_TOK_S:.0f} tok/s per request at 4 in flight "
              "(the probe criterion for new engines)")
    slow = 0
    for j in ctx.evals:
        info = ctx.infos.get(j["id"])
        if not info or not info.tps:
            continue
        at4 = [t for _ts, n, t in info.tps if n == 4]
        if len(at4) >= 3:
            med = sorted(at4)[len(at4) // 2]
            if med < R.PROBE_TOK_S:
                slow += 1
                c.add(L.WARN, f"{ctx.label(j)}: median {med:.1f} tok/s per request at 4 in flight over {len(at4)} samples")
    if not slow:
        c.add(L.PASS, "no llama.cpp job below the speed criterion (vLLM jobs log no per-request rate)")
    return c


def check_gpu_hours(ctx: Ctx) -> Check:
    c = Check("2 Worth running", "2.7", f"GPU-hour sanity: no row with > ~{R.GPU_HOURS_ASK} GPU-h queued without the user")
    per = defaultdict(float)
    diag = 0.0
    for s in [s for s in ctx.specs if ctx.states.get(s["labels"]["queue"]) == "pending"]:
        suite, row, _ = ctx.row_of(s["labels"]["queue"])
        if L.is_diagnostic(suite):
            diag += L.spec_gpu_hours(s)[1]
            continue
        per[row] += L.spec_gpu_hours(s)[1]
    if diag:
        c.add(L.INFO, f"diagnostic suites (rules.DIAGNOSTIC_SUITES, not counted per row): ~{diag:.0f} GPU-h pending")
    big = {r: h for r, h in per.items() if h > R.GPU_HOURS_ASK and r not in R.GPU_HOURS_APPROVED}
    for r, h in sorted(((r, h) for r, h in per.items() if h > R.GPU_HOURS_ASK and r in R.GPU_HOURS_APPROVED), key=lambda x: -x[1]):
        c.add(L.INFO, f"{r}: ~{h:.0f} GPU-h pending ({R.GPU_HOURS_APPROVED[r]})")
    for r, h in sorted(big.items(), key=lambda x: -x[1]):
        c.add(L.WARN, f"{r}: ~{h:.0f} GPU-h pending (confirm the user approved this much)")
    if not big:
        top = sorted(per.items(), key=lambda x: -x[1])[:3]
        c.add(L.PASS, "largest pending rows: " + ", ".join(f"{r} ~{h:.0f} GPU-h" for r, h in top))
    return c


def check_order(ctx: Ctx) -> Check:
    c = Check("2 Worth running", "2.8", "Queue order: fix suites (not TB 4.1), ud35 (Unsloth v3.5 Qwen4 first attempts), ora2 (Ora 2.5bpw v2), "
              "nfg (NemoChonk-Flash + Gemma 4 26B-A4B, 2026-12-30; then ngq: NemoChonk-Nano EXL3 + Gemma 4 QAT, then spr: 5 Space requests, then c3g: "
              "Nemotron Labs Cascade 3 + GLM-5.3-Flash, then dory: Dory2.0 4B, then o35: Ora Qwen4 3.5bpw, 2026-12-31, then o26: Ora Qwen4 2.6bpw v2, 2027-01-01, then bsl: Basalt Muse Glimmer STQ, then g12q: Gemma 4 12B QAT Q4_0, 2027-01-02), "
              "AutomationBench coverage (ab-pi-rest, ab-pi-api), ab-pi-eff, ab-pi-rep2, ab-pi-rep3, "
              "effort-nemo, effort-dsf, effort-qwen4, effort-inkling, DeepSWE/TB 2.1 repeats, all TB 4.1, requests, "
              "fill1230, prov1230, cov3a (ranked rows' repeats), tb41-top (TB 4.1 of the top 10 local rows), cov3a-low (repeats of "
              "lower rows), cov3b (other TB 4.1), new1229, cov3gsq, tb41-gsq (Hy4.1-flash GSQ-RCO rows; user 2027-01-01), strata (Strata Qwen4, last; 2027-01-02)")
    pending = [s for s in ctx.specs if ctx.states.get(s["labels"]["queue"]) == "pending"]
    # tied quants (TIED_1228, 2026-12-28 ~14:40) are off: none of their specs may sit in the launch order
    tied = getattr(ctx, "tied", set())
    for s in [s for s in pending if s["labels"]["queue"] in tied][:8]:
        c.add(L.WARN, f"{s['labels']['queue']}: tied/skipped quant (TIED_1228/SKIP_1228) pending in the controller (should be off)")
    if tied and ctx.specs:
        n_off = sum(1 for s in ctx.specs if s["labels"]["queue"] in tied and ctx.states.get(s["labels"]["queue"]) == "off")
        c.add(L.INFO, f"TIED_1228: {n_off} of {len(tied)} tied/skipped-quant specs off in the controller (incl. SKIP_1228)")
    v = L.order_violations(pending)
    for x in v[:8]:
        c.add(L.WARN, x)
    if not v:
        seq = []
        for s in L.launch_order([s for s in pending if not s.get("defer")]):
            cat = L.queue_category(s["labels"]["queue"])
            if cat and (not seq or seq[-1] != cat):
                seq.append(cat)
        c.add(L.PASS, f"{len(pending)} pending, launch order by category: {' > '.join(seq) or '-'}")
    return c


# ============================================================================================================ 3. setup

def check_preflight(ctx: Ctx) -> Check:
    c = Check("3 Setup", "3.1", "Reasoning-history preflight in FAIL mode reports keep (interleaved thinking)")
    for j in ctx.evals:
        info = ctx.infos.get(j["id"])
        if info is None or _engine(j["env"]) == "api":
            continue
        st, why = L.preflight_verdict(info, j["env"], _age_min(ctx, j))
        if st != L.PASS:
            c.add(st, f"{ctx.label(j)}: {why}")
    for s in ctx.pending_or_live():
        if (s["env"].get("REASONING_HISTORY_MODE") or "fail") != "fail":
            c.add(L.FAIL, f"spec {s['labels']['queue']}: REASONING_HISTORY_MODE={s['env']['REASONING_HISTORY_MODE']}")
        if (s["env"].get("REASONING_EFFORT_MODE") or "fail") != "fail":
            c.add(L.FAIL, f"spec {s['labels']['queue']}: REASONING_EFFORT_MODE={s['env']['REASONING_EFFORT_MODE']}")
    if c.status == L.PASS:
        c.add(L.PASS, "every running local job that reached the preflight logged keep; no spec sets warn mode")
    c.add(L.INFO, "new rows: run `python scripts/check_template.py --row <key>` before queueing (offline render)")
    return c


def check_effort(ctx: Ctx) -> Check:
    c = Check("3 Setup", "3.10", "Reasoning effort: each running or queued row at its model's top level (rules.TOP_EFFORT) "
              "or a labelled extra; board rows below it are provisional")
    seen, extras = {}, []
    for j in ctx.evals:
        seen.setdefault(ctx.row_of(ctx.label(j))[1], (j["env"], f"{ctx.label(j)} running"))
    for s in ctx.pending_or_live():
        seen.setdefault(ctx.row_of(s["labels"]["queue"])[1], (s["env"], f"{s['labels']['queue']} {ctx.states[s['labels']['queue']]}"))
    n_top = 0
    for row, (env, where) in sorted(seen.items()):
        st, why = L.effort_verdict(row, env, ctx.models)
        if st == L.FAIL:
            c.add(st, f"{row}: {why} ({where})")
        elif st == L.INFO:
            extras.append(row)
        elif "top" in why:
            n_top += 1
        # the effort lines in running logs: the preflight's own verdict (harbor_hf/reasoning_effort.py)
    for j in ctx.evals:
        lines = ctx.logs.get(j["id"]) or []
        bad = [x for x in lines if "REASONING EFFORT MISMATCH" in x]
        if bad:
            c.add(L.FAIL, f"{ctx.label(j)}: {bad[-1][:160]}")
    if extras:
        c.add(L.INFO, f"{len(extras)} rows below their top level with a top-effort twin (labelled extras): "
              + ", ".join(extras[:12]) + (" ..." if len(extras) > 12 else ""))
    prov = []
    for r in (ctx.index or {}).get("rows") or []:
        m = ctx.models.get(r.get("key") or "")
        if not m:
            continue
        bm = (m.get("board") or {}).get("base_model")
        top = None if r["key"] in reasoning_effort.NO_EFFORT_ROWS else R.TOP_EFFORT.get(bm or "")
        if top and L.effort_received(bm, m.get("env") or {}, api=r["key"].startswith("api-")) != top:
            prov.append(f"{r['key']} #{r.get('rank')}")
    if prov:
        c.add(L.WARN, f"{len(prov)} ranked index rows below their model's top effort, provisional until rerun: "
              + ", ".join(prov[:10]) + (" ..." if len(prov) > 10 else ""))
    if c.status == L.PASS:
        c.add(L.PASS, f"{n_top} running/queued rows at their model's top effort")
    return c


def check_engine(ctx: Ctx) -> Check:
    c = Check("3 Setup", "3.2", "Right engine/build per row, pinned (card patches, models.yaml, GGUF revision)")
    unpinned = []
    for j in ctx.evals:
        env, key = j["env"], ctx.label(j)
        _, row, _ = ctx.row_of(key)
        model_env = (ctx.models.get(row) or {}).get("env")
        if env.get("VLLM_MODEL") and not env.get("VLLM_IMAGE") and j.get("image") and (model_env or {}).get("VLLM_IMAGE"):
            env = dict(env, VLLM_IMAGE=j["image"])  # the vLLM image is the job's image, not an env var
        info = ctx.infos.get(j["id"])
        for st, text in L.engine_findings(row, env, model_env):
            pin = (model_env or {}).get("GGUF_REVISION")
            if text.startswith("GGUF_REVISION not passed") and info and pin and info.model_revision == pin:
                # pinned after it launched (2026-12-28: the qwen4-* Unsloth rows, when v3.5 replaced their files): the job's
                # MODEL_REVISION shows it downloaded the pinned files
                st, text = L.INFO, f"launched before models.yaml pinned {pin[:10]}; its MODEL_REVISION is that revision"
            c.add(st, f"{key}: {text}")
        if env.get("GGUF_REPO") and not env.get("GGUF_REVISION"):
            unpinned.append(key)
        info = ctx.infos.get(j["id"])
        if info and env.get("GGUF_REVISION") and info.model_revision and info.model_revision != env["GGUF_REVISION"]:
            c.add(L.FAIL, f"{key}: downloaded revision {info.model_revision[:10]} != GGUF_REVISION {env['GGUF_REVISION'][:10]}")
        if info and env.get("GGUF_REPO") and info.model_revision is None and (_age_min(ctx, j) or 0) > 30:
            c.add(L.WARN, f"{key}: no MODEL_REVISION line (revision not recorded)")
        if info and _engine(env) == "fermion" and info.fermion_version not in (None, R.FERMION["version"]):
            c.add(L.FAIL, f"{key}: fermion-research {info.fermion_version} (want {R.FERMION['version']})")
        if model_env is None and _engine(env) != "api":
            c.add(L.WARN, f"{key}: row {row!r} not in models.yaml (engine not checkable)")
    if unpinned:
        c.add(L.INFO, f"{len(unpinned)} running GGUF job(s) serve the repo's latest files (their row pins no revision; "
              "MODEL_REVISION in the log records which)")
    for s in ctx.specs:
        if ctx.states.get(s["labels"]["queue"]) != "pending":
            continue
        _, row, _ = ctx.row_of(s["labels"]["queue"])
        pin = ((ctx.models.get(row) or {}).get("env") or {}).get("GGUF_REVISION")
        if pin and s["env"].get("GGUF_REVISION") != pin:
            c.add(L.FAIL, f"pending {s['labels']['queue']}: GGUF_REVISION {s['env'].get('GGUF_REVISION')!r}, models.yaml pins {pin[:10]}")
    if c.status == L.PASS:
        c.add(L.PASS, f"{len(ctx.evals)} running jobs match their card rules and models.yaml engine keys")
    return c


def check_sampling(ctx: Ctx) -> Check:
    c = Check("3 Setup", "3.3", "Sampling from the model card, or the server default known and recorded")
    rows = {}
    for j in ctx.evals:
        _, row, _ = ctx.row_of(ctx.label(j))
        if _engine(j["env"]) in ("api",) or row in rows:
            continue
        rows[row] = L.sampling_known(j["env"], (ctx.models.get(row) or {}).get("env"), row)
    missing = sorted(r for r, ok in rows.items() if not ok)
    recorded = sorted(r for r, ok in rows.items() if ok and r in R.SAMPLING_CHECKED)
    for r in recorded:
        c.add(L.INFO, f"{r}: engine default checked against the card ({R.SAMPLING_CHECKED[r][0]}): {R.SAMPLING_CHECKED[r][1]}")
    if missing:
        c.add(L.WARN, f"{len(missing)} running row(s) set no sampling (server/template default): {', '.join(missing[:12])}; "
              "confirm the card recommends none, or record the checked default in rules.SAMPLING_CHECKED (+ models.yaml comment)")
    else:
        c.add(L.PASS, f"all {len(rows)} running rows set sampling explicitly or use a card-checked engine default")
    return c


def check_env(ctx: Ctx) -> Check:
    c = Check("3 Setup", "3.4", "Job env: billing/namespace huggingface, TRACES_REPO OpenEvals/* and private, GIT_REF pushed")
    repos, refs = Counter(), Counter()
    for j in ctx.evals + [{"env": s["env"], "labels": s["labels"], "id": "spec"} for s in ctx.pending_or_live()]:
        env, key = j["env"], j["labels"].get("queue") or j["id"]
        for k in ("HF_BILL_TO", "HF_JOBS_NAMESPACE"):
            if env.get(k) != R.NS:
                c.add(L.FAIL, f"{key}: {k}={env.get(k)!r}")
        tr = env.get("TRACES_REPO")
        if tr:
            repos[tr] += 1
        if env.get("GIT_REF"):
            refs[env["GIT_REF"]] += 1
    for repo, n in repos.items():
        if not repo.startswith("OpenEvals/"):
            c.add(L.FAIL, f"TRACES_REPO {repo} ({n} jobs/specs) is not under OpenEvals/")
        priv = live.repo_private(ctx.api, repo)
        c.add(L.PASS if priv else L.FAIL, f"{repo}: {'private' if priv else 'NOT private or unreadable'} ({n})")
    for ref, n in refs.most_common():
        st, detail = live.ref_status(ref)
        c.add({"ok": L.PASS, "other-branch": L.WARN}.get(st, L.FAIL), f"GIT_REF {ref[:10]} ({n}): {detail}")
    return c


def check_code(ctx: Ctx) -> Check:
    c = Check("3 Setup", "3.5", "Code at each job's GIT_REF: Pi bash limit 1800 s, Pi 429 retries, AB string args, "
              "GGUF_REVISION passed")

    def applies(pred, env):
        ab = env.get("BENCHMARK") == "automationbench"
        return {"any": True, "pi": env.get("AGENT") == "pi" and not ab, "ab": ab,
                "ab_vllm": ab and bool(env.get("VLLM_MODEL")) and env.get("VLLM_TOOL_PARSER") == "muse_glimmer",
                "gguf": bool(env.get("GGUF_REVISION"))}[pred]

    cache, missing = {}, defaultdict(list)
    items = [(ctx.label(j), j["env"], "running") for j in ctx.evals] + \
            [(s["labels"]["queue"], s["env"], "pending") for s in ctx.specs if ctx.states.get(s["labels"]["queue"]) == "pending"]
    for name, env, kind in items:
        ref = env.get("GIT_REF")
        if not ref:
            continue
        for path, marker, pred, why, sev in R.CODE_MARKERS:
            if not applies(pred, env):
                continue
            if (ref, path) not in cache:
                cache[(ref, path)] = live.file_at(ref, path)
            text = cache[(ref, path)]
            if text is None or marker not in text:
                missing[(why, sev, kind)].append(f"{name}@{ref[:8]}")
        if applies("pi", env) and env.get("PI_BASH_TIMEOUT_S") not in (None, R.BASH_TIMEOUT_S):
            c.add(L.FAIL, f"{name}: PI_BASH_TIMEOUT_S={env['PI_BASH_TIMEOUT_S']} (want {R.BASH_TIMEOUT_S})")
    for (why, sev, kind), names in sorted(missing.items()):
        # A running job keeps the code it launched with (fixing it means a relaunch: the caller's call). A pending spec
        # still has a chance: point its suite at a newer GIT_REF before it launches.
        st = sev if kind == "pending" else L.WARN
        c.add(st, f"{len(names)} {kind} job(s) at a GIT_REF without: {why}: {', '.join(names[:5])}"
              + (" ..." if len(names) > 5 else ""))
    if not missing and c.status == L.PASS:
        c.add(L.PASS, f"all markers present at the {len({r for r, _ in cache})} GIT_REFs in use")
    return c


def check_budget(ctx: Ctx) -> Check:
    c = Check("3 Setup", "3.6", f"Job code archive < {R.ARCHIVE_BUDGET:,} base64 chars; controller request < {R.REQUEST_LIMIT:,}")
    try:
        import base64
        sys.path.insert(0, str(ROOT / "scripts"))
        import job_archive
        size = len(base64.b64encode(job_archive.build("HEAD")))
        c.add(L.PASS if size < R.ARCHIVE_BUDGET else L.FAIL, f"HEAD archive {size:,} chars")
    except Exception as e:  # noqa: BLE001
        c.add(L.WARN, f"could not build the archive: {type(e).__name__}: {e}")
    if ctx.controllers:
        env = ctx.controllers[0]["env"]
        size = len(json.dumps(env))
        c.add(L.PASS if size < R.REQUEST_LIMIT else L.WARN, f"live controller env {size:,} bytes")
    return c


def check_health(ctx: Ctx) -> Check:
    c = Check("3 Setup", "3.7", "Health from job logs: empty/unparsed replies, server errors, Body Timeouts, provider 429s, "
              "tool-arg validation, step-cap outliers")
    for j in ctx.evals:
        info = ctx.infos.get(j["id"])
        if info is None:
            continue
        key, env = ctx.label(j), j["env"]
        h, te = info.health, L.trial_errors(info)
        probs = []
        for k in ("body_timeout", "unparsed", "empty_reply", "tool_arg_validation", "server_crash"):
            if h[k]:
                probs.append(f"{k} x{h[k]}")
        for k in ("server_error", "provider_429"):
            if te[k]:
                probs.append(f"trials ended on {k} x{te[k]}")
        if info.ab_parse_errors:
            probs.append(f"SERVER_HEALTH parse_errors={info.ab_parse_errors}")
        if info.ab_tasks:
            cap = sum(1 for _t, steps, _s in info.ab_tasks if steps >= 50)
            if cap / len(info.ab_tasks) > 0.25 and len(info.ab_tasks) >= 10:
                probs.append(f"{cap}/{len(info.ab_tasks)} AutomationBench tasks at the 50-step cap (still calling tools?)")
        if probs:
            c.add(L.WARN, f"{key}: " + "; ".join(probs))
        notes = [f"{k} x{v}" for k, v in te.items() if k in ("sandbox", "verifier_timeout") and v]
        if h["traceback"]:
            notes.append(f"Traceback x{h['traceback']}")
        if h["hub_429"]:
            notes.append(f"Hub 429 lines x{h['hub_429']} (uploads retry)")
        if notes:
            c.add(L.INFO, f"{key}: " + "; ".join(notes))
    if c.status == L.PASS:
        c.add(L.PASS, f"no model-side failure pattern in {len(ctx.infos)} running job logs")
    c.add(L.INFO, "loops (identical tool calls): read by trace, not log: `python -m scripts.verify.loopscan TRACE.jsonl ...`; "
          "growing prompt tokens per request mean the context is seen (genuine model behaviour)")
    return c


def check_publish(ctx: Ctx, publish_dir: str | None) -> Check:
    c = Check("3 Setup", "3.8", "Before publishing: memory figures, GigaChat unscored_tasks, costs merged, parent commit")
    if not publish_dir:
        c.add(L.SKIP, "no --publish-dir given (run before a Space commit)")
        return c
    d = Path(publish_dir)
    p = subprocess.run([sys.executable, str(ROOT / "scripts/space_memory_check.py"), str(d)], capture_output=True, text=True)
    c.add(L.PASS if p.returncode == 0 else L.FAIL, f"space_memory_check exit {p.returncode}: {(p.stdout + p.stderr).strip()[-200:]}")
    if (d / "results.json").exists():
        # hidden rows (scripts/build_leaderboard/hidden.py) are kept in hidden_rows: they count as kept, fields and all
        both = lambda f: f["rows"] + f.get("hidden_rows", [])  # noqa: E731
        new = {r["model"]: r for r in both(json.loads((d / "results.json").read_text()))}
        old = {r["model"]: r for r in both(live.space_json("results.json", ctx.space_sha))}
        for status, text in results_findings(old, new, _rename_map()):
            c.add(status, text)
    pc = d / "PARENT_COMMIT"
    if pc.exists():
        c.add(L.PASS if pc.read_text().strip() == ctx.space_sha else L.FAIL,
              f"built on {pc.read_text().strip()[:8]}, live {str(ctx.space_sha)[:8]} (upload with parent_commit=<live sha>)")
    else:
        c.add(L.WARN, f"no {pc.name} file: record the live sha the files were built on and upload with parent_commit")
    return c


def _rename_map() -> dict:
    """scripts/effort_relabel.py's {old name: new name}, so a row renamed by the relabel is still compared with itself."""
    try:
        from scripts.effort_relabel import rename_map
        return rename_map()
    except (Exception, SystemExit):  # noqa: BLE001 (fall back to the effort-free name match in logic.match_rows)
        return {}


def results_findings(old: dict, new: dict, rename: dict | None = None) -> list:
    """3.8 on results.json: live rows (old) vs the rows about to be published (new), each live row matched to its new row
    through renames (logic.match_rows), so a relabel neither raises a false FAIL nor hides a dropped field."""
    out, match = [], L.match_rows(list(old), list(new), rename)
    renamed = sum(1 for m, n in match.items() if n and n != m)
    for m, r in old.items():
        n = match[m]
        if n is None:
            out.append((L.FAIL if "GigaChat" in m else L.WARN, f"{m}: live row has no row in the new results.json"))
            continue
        tag = m if n == m else f"{m} (now {n})"
        if "GigaChat" in m and r.get("unscored_tasks") != new[n].get("unscored_tasks"):
            out.append((L.FAIL, f"{tag}: unscored_tasks {r.get('unscored_tasks')} live vs {new[n].get('unscored_tasks')} new "
                        "(hand-set: restore from live)"))
        for k in ("total_cost", "cost_per_task", "gpu_hours", "output_tokens_m"):
            if r.get(k) is not None and new[n].get(k) is None:
                out.append((L.FAIL, f"{tag}: {k} dropped (merge costs/tokens, never overwrite)"))
    if not any(s == L.FAIL for s, _ in out):
        out.append((L.PASS, f"results.json: {sum(1 for n in match.values() if n)} of {len(old)} live rows matched ({renamed} by a relabelled name), GigaChat "
                            "unscored_tasks and costs/tokens kept"))
    return out


def check_page(ctx: Ctx, models_re: str | None, base: str | None) -> Check:
    c = Check("3 Setup", "3.9", "Page: hover cards name the model (light/dark/iPhone), chart downloads carry no description text")
    if not models_re:
        c.add(L.SKIP, "no --hover MODEL_REGEX given")
        return c
    js = Path(__file__).with_name("page_check.js")
    import os
    env = dict(os.environ)
    env["NODE_PATH"] = env.get("NODE_PATH") or subprocess.run(["npm", "root", "-g"], capture_output=True, text=True).stdout.strip()
    p = subprocess.run(["node", str(js), base or R.SPACE_STATIC, models_re], capture_output=True, text=True, env=env, timeout=900)
    out = (p.stdout + p.stderr).strip().splitlines()
    for x in out[-14:]:
        c.add(L.INFO, x[:220])
    c.add(L.PASS if p.returncode == 0 else L.FAIL, f"page_check.js exit {p.returncode}")
    return c


ALL = {"gpus": [check_caps, check_flavors, check_controller, check_depth, check_idle, check_timeouts, check_orphans, check_busy],
       "worth": [check_low, check_repeats, check_tb41, check_off, check_harness, check_speed, check_gpu_hours, check_order],
       "setup": [check_preflight, check_engine, check_sampling, check_env, check_code, check_budget, check_health,
                 check_effort]}
