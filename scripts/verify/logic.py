"""Pure logic of the verify checks: log parsing, GPU counting, the idle rule, the low-score rules, top-30 and TB 4.1
eligibility, engine rules, queue order and depth. No network here; scripts/verify/live.py fetches, tests/test_verify.py
tests this module with fixtures.
"""
from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone

from scripts.verify import rules as R

PASS, WARN, FAIL, INFO, SKIP = "PASS", "WARN", "FAIL", "INFO", "SKIP"
_ORDER = {FAIL: 0, WARN: 1, SKIP: 2, PASS: 3, INFO: 4}


def worst(statuses) -> str:
    s = [x for x in statuses if x != INFO]
    return min(s, key=_ORDER.get) if s else PASS


# ------------------------------------------------------------------------------------------------------------- jobs

def gpus(flavor: str | None) -> tuple[str | None, int]:
    """('h200', 2) for h200x2; (None, 0) for CPU; ('<other gpu>', n) for any other GPU flavor."""
    f = str(flavor or "")
    if not f or f.startswith("cpu"):
        return None, 0
    m = re.match(r"(.+?)(?:x(\d+))?$", f)
    return m.group(1), int(m.group(2) or 1)


def is_farm(job: dict) -> bool:
    return (job.get("labels") or {}).get("project") == "farm"


# Benchmarks other sessions run on HF Jobs that are not Harbor / AutomationBench evals of this queue (no slots, no Pi, no
# model server): e.g. PerceptionBench CPU jobs (cpu-basic, label perceptionbench=1, BENCHMARK=perceptionbench, AGENT=none,
# N_CONCURRENT=32; 2026-12-30). Verify never judges them as evals (2.5 harness / N_CONCURRENT, AutomationBench, idle, logs)
# and never touches them; their GPUs, if any, still count against the caps (count_gpus reads every job).
FOREIGN_BENCH_LABELS = ("perceptionbench", "omniscience", "hle")
FOREIGN_BENCHMARKS = ("perceptionbench", "omniscience", "hle")


def is_foreign_bench(job: dict) -> bool:
    """A job of another session's benchmark (FOREIGN_BENCH_LABELS / FOREIGN_BENCHMARKS), not an eval of this queue."""
    lab, env = job.get("labels") or {}, job.get("env") or {}
    return any(lab.get(k) for k in FOREIGN_BENCH_LABELS) or str(env.get("BENCHMARK") or "").lower() in FOREIGN_BENCHMARKS


def is_ours(job: dict) -> bool:
    """A job this project launched: queue runs, Harbor orchestrators and their sandboxes, controllers, builds, API evals."""
    lab = job.get("labels") or {}
    return bool(lab.get("queue") or lab.get("harbor-orchestrator") or lab.get("gpu-queue-controller") or lab.get("hf-sandbox")
                or lab.get("api-eval") or lab.get("project") in ("nanbbench",)
                or (job.get("env") or {}).get("HF_JOBS_NAMESPACE") == R.NS)


def count_gpus(jobs: list[dict]) -> tuple[dict, list[dict]]:
    """GPUs of RUNNING + SCHEDULING jobs per kind, as the controller counts them (every job but project=farm).

    Returns ({kind: n}, [jobs on a GPU kind other than the capped ones])."""
    used = {k: 0 for k in R.CAPS}
    other = []
    for j in jobs:
        if j.get("stage") not in ("RUNNING", "SCHEDULING") or is_farm(j):
            continue
        kind, n = gpus(j.get("flavor"))
        if kind in used:
            used[kind] += n
        elif kind:
            other.append(j)
    return used, other


def cap_status(used: dict) -> tuple[str, str]:
    over = [f"{k} {used[k]}/{c}" for k, c in R.CAPS.items() if used[k] > c]
    under = [f"{k} {used[k]}/{c}" for k, c in R.CAPS.items() if used[k] < c]
    text = ", ".join(f"{k} {used[k]}/{c}" for k, c in R.CAPS.items())
    if over:
        return FAIL, f"over the cap: {', '.join(over)} ({text})"
    if under:
        return WARN, f"idle GPUs: {', '.join(under)} ({text})"
    return PASS, f"exactly full: {text}"


def queue_key(key: str) -> tuple[str, str, int | None]:
    """'rep3-deepswe-pi__hy41f-int4-5' -> ('rep3-deepswe-pi', 'hy41f-int4-5', None). Row resolution: split_row()."""
    suite, _, spec = key.partition("__")
    return suite, spec, None


def split_row(spec_key: str, known_rows) -> tuple[str, int | None]:
    """('hy41f-int4', 5) for 'hy41f-int4-5' when hy41f-int4 is a models.yaml row; parts are a trailing -<n>."""
    if spec_key in known_rows:
        return spec_key, None
    m = re.match(r"(.+)-(\d+)$", spec_key)
    if m and m.group(1) in known_rows:
        return m.group(1), int(m.group(2))
    m = re.match(r"(.+)-fix(?:-(\d+))?$", spec_key)
    if m and m.group(1) in known_rows:
        return m.group(1), None
    return (m.group(1) if m else spec_key), None


def attempt_of(suite: str) -> int:
    """Attempt number a suite runs: rep2-* / rq-rep2* / tb41-pv2 / *-r2 -> 2, rep3-* / rq-rep3* -> 3, else 1 (fix suites keep
    their base's). rq-rep<n>dsf-*: api-dsf-max's repeats in the requests tier (2026-12-28)."""
    m = re.match(r"ab-pi-rep(\d)(?:nfp)?(?:-fix|-split)?$", suite)
    if m:
        return int(m.group(1))  # AB attempts 2 and 3 (2026-12-28); ab-pi-rep<n>nfp: one API row's (2026-12-29); -fix / -split: its base's
    if suite.startswith("ab-"):
        return 1  # ab-pi-top30-r2 is a rerun of the first AutomationBench attempt, not a second attempt
    m = re.match(r"(?:rq-)?rep(\d)", suite)
    if m:
        return int(m.group(1))
    if re.search(r"pv2|-r2\b|-r2-", suite):
        return 2
    return 1


def bench_of(env: dict, labels: dict | None = None) -> str | None:
    return (env or {}).get("BENCHMARK") or (labels or {}).get("harbor-orchestrator")


def bench_of_name(name: str) -> str | None:
    """Benchmark a suite, queue key or job name runs, from its name: 'gap-tb41-res-fix__x' / 'tb41-res-x-fix-1' -> 'tb41',
    'nemogt-deepswe-pi-fix__x' -> 'deepswe', 'tb21-pi2-x-fix' -> 'tb21', 'ab-pi-top30-fix__x' -> 'ab'; None if unknown."""
    suite = name.split("__")[0]
    for b in ("tb41", "tb21", "deepswe", "ple", "lhtb"):
        if re.search(rf"(^|-){b}(-|$)", suite):
            return b
    return "ab" if suite.startswith("ab-") else None


def timeout_fixes(hit_key: str, row: str, keys, known_rows) -> list[str]:
    """Fix runs (controller keys '<suite>__<row>[-<n>]' or job names '...-<row>-fix[-<n>]') that cover a timed-out
    queue job '<suite>__<row>': same benchmark AND same row. (Until 2026-12-27 a TB 4.1 timeout matched the row's DeepSWE
    fixes, and a row matched any row it is a prefix of, e.g. nemo-q8 for nemo-q8-gt.)"""
    bench = bench_of_name(hit_key)
    out = []
    for k in keys:
        if not k or "fix" not in k or bench_of_name(k) != bench:
            continue
        if "__" in k:
            if split_row(k.split("__", 1)[1], known_rows)[0] == row:
                out.append(k)
        elif re.search(rf"-{re.escape(row)}-fix(-\d+)?$", k):
            out.append(k)
    return sorted(out)


# ------------------------------------------------------------------------------------------------------------- logs

_TS = re.compile(r"^(\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d(?:\.\d+)?)Z?\s(.*)$")


def parse_ts(s: str) -> datetime:
    return datetime.fromisoformat(s.rstrip("Z")).replace(tzinfo=timezone.utc)


HEALTH = {
    "body_timeout": r"Body Timeout",
    "unparsed": r"does not match the expected|[Ff]ailed to parse tool|unparsed (reply|tool)",
    "empty_reply": r"[Ee]mpty (reply|response|assistant (turn|message))|ended on an empty turn",
    "tool_arg_validation": r"expected string, got object|[Vv]alidation failed for tool|must be (string|object), got",
    "server_crash": r"EngineDeadError|Engine core .*died|CUDA error|[Oo]ut of memory|llama-server (exited|crashed|died)|Segmentation fault",
    "traceback": r"^Traceback \(most recent call last\)",
    "hub_429": r"429.*(huggingface\.co|Hub|upload|commit)|(upload|commit).*429",
}


@dataclass
class LogInfo:
    started: datetime | None = None
    last: datetime | None = None
    busy: list = field(default_factory=list)          # [(ts, requests in flight)]
    tps: list = field(default_factory=list)           # [(ts, in_flight, gen tok/s per request)]
    agent_starts: list = field(default_factory=list)  # [ts]
    trials: list = field(default_factory=list)        # [(ts, trial name, reward, error, msg)]
    progress: tuple | None = None                     # (finished, scored, errored, mean)
    n_tasks: int | None = None
    preflight: str | None = None
    preflight_warning: bool = False
    model_gb: float | None = None
    model_revision: str | None = None
    fermion_version: str | None = None
    uploads: list = field(default_factory=list)       # [ts] upload/sync/exit activity
    ab_tasks: list = field(default_factory=list)      # [(ts, steps, last_stop)] -- scores deliberately not kept
    ab_parse_errors: int = 0
    health: Counter = field(default_factory=Counter)
    git_ref: str | None = None


_SIZE = re.compile(r"\((\d+(?:\.\d+)?)([KMGT])i?B?,")
_GB = {"K": 1e-6, "M": 1e-3, "G": 1.0, "T": 1e3}


def parse_log(lines) -> LogInfo:
    """Parse a job log whose lines start with an ISO timestamp (the SSE log stream); untimed lines get the last time."""
    info = LogInfo()
    ts = None
    for raw in lines:
        m = _TS.match(raw)
        if m:
            ts, text = parse_ts(m.group(1)), m.group(2)
        else:
            text = raw
        if ts:
            info.started = info.started or ts
            info.last = ts
        if text.startswith("LLAMA_METRICS"):
            fl = re.search(r"in_flight=(\d+)", text)
            pr = re.search(r"gen_tok_s_per_request=([\d.]+)", text)
            if fl:
                info.busy.append((ts, int(fl.group(1))))
                if pr:
                    info.tps.append((ts, int(fl.group(1)), float(pr.group(1))))
            continue
        vm = re.search(r"Running: (\d+) reqs", text)
        if vm:
            info.busy.append((ts, int(vm.group(1))))
            continue
        if text.startswith("Model relay on "):
            info.agent_starts.append(ts)
            continue
        tm = re.match(r"TRIAL (\S+) reward=(\S+) error=(\S+)(?: msg=(.*))?", text)
        if tm:
            info.trials.append((ts, tm.group(1), tm.group(2), None if tm.group(3) == "None" else tm.group(3), tm.group(4) or ""))
            continue
        pm = re.match(r"PROGRESS finished=(\d+) scored=(\d+) errored=(\d+)(?: mean=([\d.]+))?", text)
        if pm:
            info.progress = (int(pm.group(1)), int(pm.group(2)), int(pm.group(3)),
                             float(pm.group(4)) if pm.group(4) else None)
            continue
        if (am := re.match(r"TASK \S+ score=\S+ passed=\S+ steps=(\d+) .*last_stop=(\S+)", text)):
            info.ab_tasks.append((ts, int(am.group(1)), am.group(2)))
            continue
        if (sh := re.search(r"SERVER_HEALTH .*parse_errors=(\d+)", text)):
            info.ab_parse_errors = max(info.ab_parse_errors, int(sh.group(1)))
            continue
        if (tk := re.match(r"Tasks: (\d+) ", text)):
            info.n_tasks = int(tk.group(1))
        elif text.startswith("Reasoning history:"):
            info.preflight = text[len("Reasoning history:"):].strip()
        elif text.startswith("WARNING ") and "reasoning" in text.lower():
            info.preflight_warning = True
        elif text.startswith(("Model file:", "Downloaded ")) and (sz := _SIZE.search(text)):
            info.model_gb = float(sz.group(1)) * _GB[sz.group(2)]
        elif text.startswith("MODEL_REVISION") and (rv := re.search(r'"revision": "([0-9a-f]+)"', text)):
            info.model_revision = rv.group(1)
        elif (fv := re.match(r"fermion-research (\S+)", text)):
            info.fermion_version = fv.group(1)
        elif (gr := re.match(r"Running harbor-hf-jobs @ ([0-9a-f]+)", text)):
            info.git_ref = gr.group(1)
        if re.search(r"Uploaded |upload|Uploading|final sync|FINAL UPLOAD|Processing Files|New Data Upload|llama-server log \(tail\)",
                     text):
            info.uploads.append(ts)
        for name, pat in HEALTH.items():
            if re.search(pat, text):
                info.health[name] += 1
    # Pi's relay line is the per-trial agent start; fall back to sandbox confinement lines for agents without the relay.
    if not info.agent_starts:
        for raw in lines:
            m = _TS.match(raw)
            if m and m.group(2).startswith("Landlock confinement active"):
                info.agent_starts.append(parse_ts(m.group(1)))
    return info


def trial_errors(info: LogInfo) -> Counter:
    """Errors of finished trials, by kind: agent_timeout, verifier_timeout, sandbox, server_error, provider_429, other."""
    c = Counter()
    for _ts, _name, _reward, err, msg in info.trials:
        if not err:
            continue
        if err == "AgentTimeoutError":
            c["agent_timeout"] += 1
        elif err == "VerifierTimeoutError":
            c["verifier_timeout"] += 1
        elif "sandbox" in msg.lower():
            c["sandbox"] += 1
        elif re.search(r"\b429\b|Too Many Requests|admission_queue_full", msg):
            c["provider_429"] += 1
        elif re.search(r"model[- ]server|\b5\d\d\b|Internal Server Error|Connection (refused|reset)|Body Timeout", msg):
            c["server_error"] += 1
        else:
            c["other:" + err] += 1
    return c


# ------------------------------------------------------------------------------------------------------------- idle

def unfinished_limit(bench: str | None, tasks: list[str] | None, info: LogInfo, multiplier: float) -> float | None:
    """Longest agent limit (s, x multiplier) among the job's tasks that have no TRIAL line yet; None: no agent limit."""
    if not bench or R.max_agent_limit(bench) is None:
        return None
    done = [name.rsplit("__", 1)[0] for _ts, name, *_ in info.trials]
    pool = None
    if tasks:
        pool = [t for t in tasks if not any(t.startswith(d) for d in done)] or list(tasks)
    return R.max_agent_limit(bench, pool) * multiplier


def idle_verdict(now: datetime, info: LogInfo, *, n_tasks: int | None, limit_s: float | None, live_busy: int | None = None,
                 server_ok: bool | None = None, engine: str = "llama") -> tuple[bool, str]:
    """The idle rule (PLAN.md 2026-12-27 01:55). A job is idle only if
      (a) its server is dead or not serving; or
      (b) it had 0 busy slots and no requests for 45+ min AND every running trial is past its agent limit + 30 min; or
      (c) all its trials are done and it is not uploading or exiting.
    Agents inside their limit (long tool calls, sleeps) are not idle; a finished job retrying its upload is not idle."""
    win = timedelta(minutes=R.IDLE_WINDOW_MIN)
    age = now - info.started if info.started else None
    finished = info.progress[0] if info.progress else len(info.trials)
    total = n_tasks or info.n_tasks
    if total and finished >= total:  # before the server check: a finished job stops its server, then uploads
        recent = [t for t in info.uploads if t and t >= now - win] or ([info.last] if info.last and info.last >= now - win else [])
        if recent:
            return False, f"all {total} trials done; uploading/exiting (last activity {max(recent):%H:%M})"
        return True, f"all {total} trials done, no upload or exit activity for {R.IDLE_WINDOW_MIN}+ min"
    if server_ok is False and (age is None or age > timedelta(minutes=R.SERVER_GRACE_MIN)):
        return True, "model server not serving (live /health or /metrics probe failed)"
    if age is not None and age < win:
        return False, "started under 45 min ago"
    if live_busy:
        return False, f"{live_busy} request(s) in flight now"
    recent_busy = [b for t, b in info.busy if t and t >= now - win]
    if any(b > 0 for b in recent_busy):
        return False, f"requests in the last {R.IDLE_WINDOW_MIN} min"
    if any(t and t >= now - win for t, *_ in info.trials):
        return False, f"a trial finished in the last {R.IDLE_WINDOW_MIN} min"
    if any(t and t >= now - win for t, *_ in info.ab_tasks):
        return False, f"a task finished in the last {R.IDLE_WINDOW_MIN} min"
    if not recent_busy and engine == "llama" and live_busy is None:
        return False, "no metrics in the window and no live probe: unknown (check by hand)"
    zero = f"0 busy slots and no requests for {R.IDLE_WINDOW_MIN}+ min"
    if limit_s is None:
        return True, zero + " (no per-trial agent limit)"
    last_start = max([t for t in info.agent_starts if t] or [info.started or now])
    deadline = last_start + timedelta(seconds=limit_s) + timedelta(minutes=R.AGENT_GRACE_MIN)
    if now < deadline:
        return False, f"{zero}, but a trial may still be inside its agent limit (+30 min) until {deadline:%m-%d %H:%M} UTC"
    return True, f"{zero} and every running trial is past its agent limit + 30 min (since {deadline:%m-%d %H:%M} UTC)"


def sandbox_trial(labels: dict) -> str | None:
    """The trial a Harbor sandbox serves: its harbor-session label is '<task[:32]>__<trial id>__env'."""
    m = re.match(r"(.+__[A-Za-z0-9]{7})__env$", labels.get("harbor-session", ""))
    return m.group(1) if m else None


def orphan_sandboxes(sandboxes: list[dict], finished: dict, now: datetime, grace_min: int = 30) -> list[tuple[dict, str]]:
    """Running sandboxes whose trial already reported its TRIAL line more than `grace_min` ago in a running orchestrator's
    log (finished: trial -> time of its TRIAL line). Their parent is done with them; cleanup failed."""
    out = []
    for j in sandboxes:
        t = sandbox_trial(j["labels"])
        done = finished.get(t) if t else None
        if done and now - done > timedelta(minutes=grace_min):
            out.append((j, f"trial {t} finished {done:%m-%d %H:%M}"))
    return out


def busy_share(rows: list[tuple[int, int]]) -> tuple[int, int, float | None]:
    busy = sum(b for b, _ in rows)
    slots = sum(s for _, s in rows)
    return busy, slots, (busy / slots if slots else None)


# ------------------------------------------------------------------------------------------------------------- worth

def low_score_verdict(attempt: int, scored: int, mean: float | None, bench: str, weights_gb: float | None) -> tuple[str, str]:
    """(status, why) by the low-score rules (PLAN.md 2026-12-23 15:00 / 16:10, 2026-12-24 09:10):
      first attempt: mean < 5% once >= 50% of the benchmark's tasks are scored -> defer (small models run to the end);
      later attempt: mean < 5% after 25+ scored tasks -> defer."""
    if mean is None or bench not in R.BENCH_TASKS:
        return PASS, "no score yet"
    pct = f"{100 * mean:.1f}% over {scored}"
    if mean >= R.LOW_SCORE:
        return PASS, pct
    if attempt == 1:
        half = math.ceil(R.FIRST_ATTEMPT_FRACTION * R.BENCH_TASKS[bench])
        if scored < half:
            return INFO, f"{pct} (< 5%, first attempt, rule applies at {half} scored)"
        if weights_gb is not None and weights_gb <= R.SMALL_MODEL_GB:
            return INFO, f"{pct} (< 5% at half, but small model {weights_gb:.1f} GB: runs to the end)"
        return FAIL, f"{pct}: first attempt < 5% at >= 50% scored -> defer (deferred_low.json) and cancel"
    if scored < R.LATER_ATTEMPT_MIN_TASKS:
        return INFO, f"{pct} (< 5%, attempt {attempt}, rule applies at {R.LATER_ATTEMPT_MIN_TASKS} scored)"
    return FAIL, f"{pct}: attempt {attempt} < 5% after {R.LATER_ATTEMPT_MIN_TASKS}+ tasks -> defer and cancel"


def top_rank(row: str, ranked: list[str]) -> int | None:
    return ranked.index(row) + 1 if row in ranked else None


def top30_exception(suite: str, row: str, ranked: list[str] | None = None) -> str | None:
    """Why a suite may run this row outside the top 30 (rules.TOP30_EXCEPTIONS: user-approved), else None. A "*" entry
    (ab-pi-rest) covers every row ranked on the live index: `ranked` (index.json's ranked keys) must hold the row."""
    if suite == "ab-pi-rest" and row in R.AB_REST_REQUESTS:
        return f"ab-pi-rest: {R.AB_REST_REQUESTS[row]}"
    if suite in R.UD35_SUITES and row in R.UD35_ROWS:
        return f"{suite}: {R.UD35_ROWS[row]}"
    if suite in R.NEW1229_SUITES and row in R.NEW1229_ROWS:
        return f"{suite}: {R.NEW1229_ROWS[row]}"
    if suite in R.ORA2_SUITES and row in R.ORA2_ROWS:
        return f"{suite}: {R.ORA2_ROWS[row]}"
    if suite in R.NFG_SUITES and row in R.NFG_ROWS:
        return f"{suite}: {R.NFG_ROWS[row]}"
    if suite in R.AB_REP_1230_SUITES and row in R.AB_REP_1230_ROWS:
        return f"{suite}: {R.AB_REP_1230_ROWS[row]}"
    for s, rows in R.TOP30_EXCEPTIONS.items():
        if suite != s:
            continue
        if rows == "*":
            if ranked is not None and top_rank(row, ranked) is not None:
                return f"{s}: user-approved for every ranked index row (2026-12-27)"
            base = effort_base(row)  # an effort twin (<row>-max / -xhigh) of a ranked row
            if ranked is not None and base != row and top_rank(base, ranked) is not None:
                return f"{s}: top-effort twin of ranked {base} (effort policy, user 2026-12-27)"
        elif rows == "top30-twin":
            base = effort_base(row)
            r = top_rank(base, ranked) if ranked is not None and base != row else None
            if r is not None and r <= R.TOP_N:
                return f"{s}: top-effort repeat of #{r} {base} (user 2026-12-28)"
        elif rows == "top30-base":
            twins = [(top_rank(k, ranked), k) for k in (ranked or []) if k != row and effort_base(k) == row]
            twins = [(r, k) for r, k in twins if r is not None and r <= R.TOP_N]
            if twins:
                return f"{s}: lower-effort row of #{min(twins)[0]} {min(twins)[1]} (H200 filler, 2026-12-29)"
        elif row in rows:
            return f"{s}: user-approved outside the top {R.TOP_N} (2026-12-27)"
    return None


def effort_base(row: str) -> str:
    """The row an effort twin reruns at the model's top level: nemogsq-iq2s-max -> nemogsq-iq2s, quasar-q8-xhigh ->
    quasar-q8, api-qwen4-xhigh2 -> api-qwen4. Other rows map to themselves."""
    from harbor_hf import reasoning_effort

    return reasoning_effort.twin_base(row)


def effort_received(base_model: str | None, env: dict, api: bool = False) -> str:
    """The level a row runs at (harbor_hf/reasoning_effort.py received): REASONING_EFFORT, else its template's default."""
    from harbor_hf import reasoning_effort

    return reasoning_effort.received(base_model, env.get("REASONING_EFFORT"), api=api)


def effort_verdict(row: str, env: dict, models: dict) -> tuple[str, str]:
    """3.10: a running or queued row runs at its model's top effort (R.TOP_EFFORT), or is a labelled extra: a lower-effort
    row whose top-effort twin exists in models.yaml (its board label names the level it got; the twin is ranked once it
    lands). A lower-effort row with no twin FAILs: nothing would rank that model at its top level."""
    base_model = ((models.get(row) or {}).get("board") or {}).get("base_model")
    from harbor_hf import reasoning_effort

    top = None if row in reasoning_effort.NO_EFFORT_ROWS else R.TOP_EFFORT.get(base_model or "")
    if top is None:
        return PASS, "no effort setting"
    got = effort_received(base_model, env, api=row.startswith("api-"))
    if got == top:
        return PASS, f"{got} (top)"
    base = effort_base(row)
    twins = [k for k, m in models.items() if k != row and effort_base(k) == base
             and effort_received(base_model, m.get("env") or {}, api=k.startswith("api-")) == top]
    if twins:
        return INFO, f"{got}, below the top level {top}: labelled extra (top-effort twin {twins[0]})"
    return FAIL, f"{got}, below {base_model}'s top level {top}, and no top-effort twin in models.yaml"


def repeat_verdict(row: str, ranked: list[str], pending: bool = True) -> tuple[str, str]:
    """Repeats (2nd/3rd attempts) and AutomationBench only for the live index top 30 (PLAN 2026-12-25 20:40).
    Ranks move as results land. Margin (PLAN 2026-12-27 12:04): a row at #31-35 (TOP_MARGIN) keeps repeats queued while it
    was in the top 30 (INFO), since they decide whether it belongs there; a row at #36 or lower, or unranked, loses its
    pending repeats (FAIL: defer them before they take a GPU); running ones there only WARN (let them finish)."""
    r = top_rank(row, ranked)
    if r is not None and r <= R.TOP_N:
        return PASS, f"#{r}"
    where = "not ranked on the live index" if r is None else f"#{r}"
    if r is not None and r <= R.TOP_N + R.TOP_MARGIN:
        return INFO, (f"{where}: in the #{R.TOP_N + 1}-{R.TOP_N + R.TOP_MARGIN} margin, keeps its queued repeats "
                      f"(queue no new ones until it is back in the top {R.TOP_N})")
    return (FAIL if pending else WARN), f"{where}: outside the top {R.TOP_N} + {R.TOP_MARGIN} margin" + (
        " (defer its pending repeats)" if pending else " (running only: let it finish)")


def tb41_verdict(tb21: float | None) -> tuple[str, str]:
    """TB 4.1 runs only for rows with TB 2.1 >= 20% (PLAN 2026-12-25 20:10)."""
    if tb21 is None:
        return WARN, "no TB 2.1 score found"
    return (PASS, f"TB 2.1 {tb21:.1f}") if tb21 >= R.TB41_MIN_TB21 else (FAIL, f"TB 2.1 {tb21:.1f} < {R.TB41_MIN_TB21:.0f}")


def off_reasons(key: str, row: str, off_keys, off_queue) -> list[str]:
    out = []
    if key in off_keys:
        out.append("in OFF_KEYS")
    if row.startswith(tuple(off_queue)):
        out.append("row in OFF_QUEUE")
    out += [why for _p, why in R.matches(R.OFF_ROWS, row)]
    out += [why for _p, why in R.matches(R.OFF_KEYS_EXTRA, key)]
    return out


def concurrency_verdict(env: dict, model_env: dict | None = None, queue: str = "") -> tuple[str, str]:
    """N_CONCURRENT=4 (AutomationBench: AB_SLOTS); a row whose models.yaml entry sets fewer slots (memory: e.g. an f16 KV
    cache that fits 3 x 128K) keeps that value. AutomationBench on one GPU keeps the row's server slots (models.yaml, else
    4), as ab-pi-top30 does (scripts/queue_suites.py _ab_settings: 6 only for API rows and the 2-GPU DeepSeek and NemoChonk-Flash rows)."""
    want = R.AB_SLOTS if env.get("BENCHMARK") == "automationbench" else R.N_CONCURRENT
    got = env.get("N_CONCURRENT")
    if str(got) == str(want):
        return PASS, f"N_CONCURRENT={got}"
    card = (model_env or {}).get("N_CONCURRENT")
    if env.get("BENCHMARK") == "automationbench" and not re.search(r"x\d+$", str(env.get("JOB_FLAVOR") or "")) \
            and str(got) == str(card if card is not None else R.N_CONCURRENT):
        return PASS, f"N_CONCURRENT={got}: one-GPU AutomationBench row keeps its server slots"
    if card is not None and str(got) == str(card) and env.get("BENCHMARK") != "automationbench":
        return PASS, f"N_CONCURRENT={got} as set for this row in models.yaml"
    if queue.split("__")[0] in R.OM_INDEX_SUITES and str(env.get("BENCHMARK") or "") == "omniscience" \
            and str(got) == R.OM_INDEX_SLOTS["llama.cpp" if env.get("GGUF_REPO") else "tabbyapi" if env.get("EXL3_MODEL") else "vllm"]:
        return PASS, f"N_CONCURRENT={got}: om-index diagnostic slots (user approval 2026-12-31)"
    prov = env.get("PROVIDER")
    if str(env.get("JOB_FLAVOR") or "").startswith("cpu") and prov in R.API_PROVIDER_SLOTS \
            and str(got) == R.API_PROVIDER_SLOTS[prov]:
        return PASS, f"N_CONCURRENT={got}: API requests per CPU job on {prov} (no GPU slots)"
    return FAIL, f"N_CONCURRENT={got}, want {want}"


def ab_harness_verdict(env: dict) -> tuple[str, str]:
    if env.get("BENCHMARK") != "automationbench":
        return PASS, "not AutomationBench"
    return (PASS, "AGENT=pi") if env.get("AGENT") == "pi" else (FAIL, f"AGENT={env.get('AGENT')!r}: AutomationBench runs with Pi only")


def is_diagnostic(suite: str) -> bool:
    """A diagnostic suite (rules.DIAGNOSTIC_SUITES, e.g. the PerceptionBench pilot pb-qwen4): no board or index reads it."""
    return bool(re.search(R.DIAGNOSTIC_SUITES, suite))


def queue_category(queue: str) -> str | None:
    """Tier of a queue label <suite>__<key> (or of a bare suite). Patterns with "__" match the whole label, the others the
    suite (rules.QUEUE_ORDER)."""
    suite, _, key = queue.partition("__")
    for name, pat in R.QUEUE_ORDER:
        if re.search(pat, f"{suite}__{key}" if "__" in pat else suite):
            return name
    return None


def launch_order(specs: list[dict]) -> list[dict]:
    """The order in which gpu_queue.cycle() tries pending specs: stable sort by (deferred, not priority)."""
    return sorted(specs, key=lambda s: (bool(s.get("defer")), not s.get("priority")))


def order_violations(pending: list[dict]) -> list[str]:
    """Non-deferred pending specs (launch order) whose category comes after a later category's spec."""
    rank = {name: i for i, (name, _p) in enumerate(R.QUEUE_ORDER)}
    out, high = [], (-1, None)
    for s in launch_order([s for s in pending if not s.get("defer")]):
        suite = s["labels"]["queue"].split("__")[0]
        cat = queue_category(s["labels"]["queue"])
        if cat is None or is_diagnostic(suite):  # diagnostic suites may launch first (user 2026-12-31 ~08:50)
            continue
        if rank[cat] < high[0]:
            out.append(f"{s['labels']['queue']} ({cat}) launches after {high[1]}")
        elif rank[cat] > high[0]:
            high = (rank[cat], s["labels"]["queue"])
    return out


def spec_tasks(env: dict, bench: str | None) -> int:
    t = env.get("TASKS") or ""
    if t and not t.startswith("set:"):
        return len([x for x in t.split(",") if x])
    return R.DEFAULT_TASKS.get(bench or "", 50)


def spec_gpu_hours(spec: dict) -> tuple[str | None, float]:
    """(GPU kind, rough GPU-hours) of a queued spec: rounds of N_CONCURRENT tasks x ROUND_H x GPUs."""
    env = spec.get("env") or {}
    bench = bench_of(env, spec.get("labels"))
    kind, n = gpus(spec.get("flavor"))
    slots = int(env.get("N_CONCURRENT") or R.N_CONCURRENT)
    rounds = math.ceil(spec_tasks(env, bench) / max(1, slots))
    hours = min(24.0, rounds * R.ROUND_H.get(bench or "", 1.0))
    return kind, hours * max(n, 1)


def queue_depth(pending: list[dict]) -> dict:
    """Launchable (not deferred) GPU-hours per kind and the hours they keep the full cap busy."""
    gh = {k: 0.0 for k in R.CAPS}
    deferred = 0
    for s in pending:
        if s.get("defer"):
            deferred += 1
            continue
        kind, h = spec_gpu_hours(s)
        if kind in gh:
            gh[kind] += h
    total = sum(gh.values())
    return {"gpu_h": gh, "hours": {k: gh[k] / c for k, c in R.CAPS.items()},
            "combined_h": total / sum(R.CAPS.values()), "deferred": deferred}


def depth_verdict(d: dict) -> tuple[str, str]:
    h = d["hours"]
    text = (f"H200 {d['gpu_h']['h200']:.0f} GPU-h ({h['h200']:.1f} h at 50), RTX {d['gpu_h']['rtx-pro-6000']:.0f} GPU-h "
            f"({h['rtx-pro-6000']:.1f} h at 15), combined {d['combined_h']:.1f} h; {d['deferred']} deferred spec(s) not counted")
    # RTX work spills onto idle H200s, H200 work never onto RTX: RTX needs its own depth, H200 the combined.
    ok = h["rtx-pro-6000"] >= R.QUEUE_DEPTH_H and d["combined_h"] >= R.QUEUE_DEPTH_H
    return (PASS if ok else WARN), text


# ------------------------------------------------------------------------------------------------------------- setup

def engine_findings(row: str, env: dict, model_env: dict | None) -> list[tuple[str, str]]:
    """[(status, text)] for a running job of `row`: card-mandated builds (FAIL), forbidden flags (FAIL), drift from
    harbor_hf/models.yaml on the engine keys (WARN), a GGUF revision models.yaml pins but the job lacks (FAIL). Rows that pin
    no revision serve the repo's latest files; the job log's MODEL_REVISION line records which (checked by the caller)."""
    out = []
    for pat, key, need, why in R.ENGINE_RULES:
        if re.search(pat, row) and need not in str(env.get(key, "")):
            out.append((FAIL, f"{key}={env.get(key)!r} lacks {need!r}: {why} (stock build?)"))
    for pat, key, most, why in R.ENGINE_CTX_MAX:
        v = str(env.get(key) or "")
        if re.search(pat, row) and not (v.isdigit() and int(v) <= most):
            out.append((FAIL, f"{key}={env.get(key)!r} is not set to at most {most}: {why}"))
    for pat, key, bad, why in R.ENGINE_FORBID:
        if re.search(pat, row) and re.search(bad, str(env.get(key, "")), re.I):
            out.append((FAIL, f"{key} matches {bad!r}: {why}"))
    if env.get("FERMION_MODEL") or "serve_fermion" in str(env.get("ENTRY", "")):
        for k in ("FERMION_TOOL_ARGS_REPAIR", "FERMION_TOOL_LOOP_CUT"):
            if env.get(k, "0") != R.FERMION[k]:
                out.append((FAIL, f"{k}={env.get(k)} (must be {R.FERMION[k]})"))
        if env.get("FERMION_VERSION", R.FERMION["version"]) != R.FERMION["version"]:
            out.append((FAIL, f"FERMION_VERSION={env.get('FERMION_VERSION')} (want {R.FERMION['version']})"))
    if (model_env or {}).get("GGUF_REVISION") and not env.get("GGUF_REVISION"):
        out.append((FAIL, f"GGUF_REVISION not passed: models.yaml pins {str(model_env['GGUF_REVISION'])[:10]} "
                          "(a stale launch_job.sh or a spec built before the pin serves the repo's latest files)"))
    if model_env is not None:
        for k in R.ENGINE_KEYS:
            if k in ("GGUF_REVISION",) and not model_env.get(k):
                continue
            a, b = env.get(k), model_env.get(k)
            if (a or b) and str(a or "") != str(b or ""):
                out.append((WARN, f"{k} differs from models.yaml: job {str(a)[:70]!r} vs {str(b)[:70]!r}"))
    return out


# Effort labels a board name can carry inside its serving parenthetical (scripts/build_leaderboard/models.py relabel):
# "X (llama.cpp, default, Pi)" before the 2026-12-27 relabel, "X (llama.cpp, high, Pi)" or "X (llama.cpp, Pi)" after.
EFFORT_WORDS = {"default", "provider default", "GGUF template", "tools template", "none", "minimal", "low", "medium",
                "high", "xhigh", "max"}


def effort_free(name: str) -> str:
    """The name without its effort label: "X (llama.cpp, high, Pi)" -> "X (llama.cpp, Pi)"."""
    if not name.endswith(")") or " (" not in name:
        return name
    head, inner = name[:-1].rsplit(" (", 1)
    return f"{head} ({', '.join(p for p in inner.split(', ') if p not in EFFORT_WORDS)})"


def match_rows(old: list[str], new: list[str], rename: dict[str, str] | None = None) -> dict[str, str | None]:
    """Each old board row name -> its row in the new file (None: not there). Results rows carry no row or job key, so
    match by name: the same name, else the name scripts/effort_relabel.py renames it to, else the one new row with the
    same name once effort labels are dropped (ambiguous, e.g. a high row and its xhigh twin: no match)."""
    new_set, rename = set(new), rename or {}
    free = Counter(effort_free(n) for n in new)
    by_free = {effort_free(n): n for n in new}
    out = {}
    for m in old:
        if m in new_set:
            out[m] = m
        elif rename.get(m) in new_set:
            out[m] = rename[m]
        else:
            k = effort_free(rename.get(m, m))
            out[m] = by_free[k] if free[k] == 1 and k in by_free else None
    return out


def sampling_known(env: dict, model_env: dict | None, row: str | None = None) -> bool:
    """Sampling set explicitly, or the row's engine default checked against the card (rules.SAMPLING_CHECKED) and still
    the one in effect: a recorded generation_config row must not turn it off (--generation-config vllm) or override it,
    and a recorded serve_llama row must still leave LLAMA_SAMPLING unset."""
    merged = {**(model_env or {}), **env}
    blob = " ".join(f"{k}={v}" for k, v in merged.items()
                    if k in ("LLAMA_SAMPLING", "LLAMA_ARGS", "VLLM_ARGS", "TABBY_ARGS", "TABBY_SAMPLING", "FERMION_ARGS", "SAMPLING",
                             "BASALT_SAMPLING"))
    if re.search(R.SAMPLING_RE, blob) or merged.get("FERMION_MODEL"):  # fermion: documented default 0.6/0.95
        return True
    src = (R.SAMPLING_CHECKED.get(row or "") or ("",))[0]
    if src == "generation_config":
        return bool(merged.get("VLLM_MODEL")) and "--generation-config" not in str(merged.get("VLLM_ARGS") or "")
    if src == "serve_llama":
        return bool(merged.get("GGUF_REPO")) and not merged.get("LLAMA_SAMPLING")
    if src == "strata":  # the engine default, recorded; serve_strata.sh has no sampling flag to override it
        return bool(merged.get("STRATA_MODEL"))
    return False


def preflight_verdict(info: LogInfo, env: dict, age_min: float | None) -> tuple[str, str]:
    if (env.get("REASONING_HISTORY_MODE") or "fail").lower() != "fail":
        return FAIL, f"REASONING_HISTORY_MODE={env.get('REASONING_HISTORY_MODE')} (must be fail)"
    if (env.get("REASONING_EFFORT_MODE") or "fail").lower() != "fail":
        return FAIL, f"REASONING_EFFORT_MODE={env.get('REASONING_EFFORT_MODE')} (must be fail)"
    p = info.preflight
    if p is None:
        return (WARN if (age_min or 0) > 30 else INFO), "no 'Reasoning history:' line in the log yet"
    if p.startswith("keep"):
        field = re.search(r"sent as (\w+)", p)
        return PASS, f"keep (earlier reasoning sent as {field.group(1) if field else '?'})"
    if p.startswith("tool-turns") and (env.get("REASONING_HISTORY") or "").lower() == "tool-turns":
        # Gemma 4 (2026-12-29): the most its official template keeps with preserve_thinking=true, and what the row expects
        field = re.search(r"sent as (\w+)", p)
        return PASS, f"tool-turns as the official template (earlier reasoning sent as {field.group(1) if field else '?'})"
    if p.startswith("not checked (fermion"):
        return INFO, "not checked: fermion has no prompt-rendering endpoint (offline render at the probe = keep)"
    if p.startswith("not checked (API"):
        return INFO, p[:90]
    return FAIL, p[:120]


def loop_run(messages: list[dict]) -> tuple[int, int, int]:
    """(longest run of consecutive identical assistant tool calls+reasoning, its start turn, count of the most common call)
    over a Pi trace's messages (scripts/verify/loopscan.py)."""
    import json as _json
    asst = [m for m in messages if m and m.get("role") == "assistant"]
    calls = [_json.dumps([c.get("function") for c in (m.get("toolCalls") or [])], sort_keys=True) for m in asst]
    sig = [c + "|" + str(m.get("reasoningContent") or "") for c, m in zip(calls, asst)]
    best, i = (0, 0), 0
    while i < len(sig):
        j = i
        while j + 1 < len(sig) and sig[j + 1] == sig[i]:
            j += 1
        if j - i + 1 > best[0]:
            best = (j - i + 1, i)
        i = j + 1
    top = Counter(c for c in calls if c != "[]").most_common(1)
    return best[0], best[1], (top[0][1] if top else 0)


# ------------------------------------------------------------------------------------------------- live queue controls

def controls_verdict(lines, now: datetime, max_min: int = 10) -> list[tuple[str, str]]:
    """WARN when the controller's latest cycle lines are PAUSED lines (stop list or live queue file unreadable) and the
    pause has lasted more than max_min minutes, judged from the first PAUSED line of the current streak."""
    rx = re.compile(r"(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d) (PAUSED: .*|H200 \d+/\d+.*)$")
    marks = [(m.group(1), m.group(2)) for x in lines if (m := rx.search(x.rstrip()))]
    streak = []
    for t, text in reversed(marks):
        if not text.startswith("PAUSED"):
            break
        streak.append((t, text))
    if not streak:
        return []
    first = datetime.strptime(streak[-1][0], "%Y-%m-%d %H:%M:%S").replace(tzinfo=now.tzinfo)
    age = (now - first).total_seconds() / 60
    st = WARN if age > max_min else INFO
    return [(st, f"dispatch PAUSED for {age:.0f} min ({len(streak)} cycles): {streak[0][1][:160]}")]


def ack_verdict(lines, job_id: str, sha: str, committed: datetime | None, now: datetime, grace_min: int = 3) -> tuple[str, str]:
    """PASS if the controller logged QUEUE_ACK for the current control-dataset revision; WARN if not (INFO while the
    revision is younger than grace_min minutes: the controller acknowledges at its next cycle)."""
    if any(x.rstrip().endswith(f"QUEUE_ACK {job_id} {sha}") for x in lines):
        return PASS, f"QUEUE_ACK for the current stop.json/queues revision {sha[:8]}"
    if committed is not None and (now - committed).total_seconds() < grace_min * 60:
        return INFO, f"revision {sha[:8]} committed {(now - committed).total_seconds():.0f} s ago, not acknowledged yet"
    return WARN, f"no QUEUE_ACK for the current control revision {sha[:8]}: the controller has not loaded it (paused or stuck?)"
