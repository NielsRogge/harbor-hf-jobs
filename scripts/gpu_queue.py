#!/usr/bin/env python3
"""Keep the GPU budget busy: launch queued leaderboard runs as H200 / RTX PRO 6000 GPUs free up.

The budget (AGENTS.md) is at most 50 H200 and 15 RTX PRO 6000 GPUs across every running and
scheduling job in the huggingface namespace, whichever session launched them. Every CYCLE seconds
the controller counts GPUs (not jobs) and launches the next queued runs that fit under both caps.
PLAN.md lists what is queued and why.

  scripts/gpu_queue.py build SUITE [ROW ...]  # write queue/<suite>.json: one launch spec per job,
                                              # captured from scripts/launch_job.sh (nothing runs)
  scripts/gpu_queue.py list SUITE             # rows of a suite
  scripts/gpu_queue.py status SUITE...        # launched / pending per queued job
  scripts/gpu_queue.py run SUITE...           # controller loop (DRY_RUN=1: print, launch nothing)
  scripts/gpu_queue.py submit SUITE...        # run the controller itself as a CPU job (72h); SUITE@VIEW sends the
                                              # suite's rows in queue_suites.QUEUE_VIEWS[VIEW] at that place
  scripts/gpu_queue.py reruns SUITE|JOB_ID... # crashed tasks AUTO_RERUN=1 would rerun now, for suites or for the
                                              # queue of a controller job (reads only, launches nothing)

AUTO_RERUN=1 (default off) with run, submit or consolidate_queue.py stage: tasks lost to infrastructure failures
run again by themselves once their job ends (scripts/auto_rerun.py), never for paid API rows or rows off or held.

A spec is the exact `hf jobs run` that scripts/launch_job.sh would make (image, command, env,
flavor, labels, exposed port), captured with a stand-in `hf` on PATH, so a queued run is launched
just as by hand, from the committed GIT_REF. Each job carries the label queue=<suite>__<key>; the
controller launches a key again only if its last job ended in ERROR or was cancelled (at most MAX_TRIES
times); before each GPU launch it counts the namespace's GPUs again.
Secrets: only HF_TOKEN goes to the launched jobs (DeepSWE and Terminal-Bench need no other).

Suites:
  deepswe40-pi   DeepSWE, 40-task subset (harbor_hf/benchmarks/subsets/deep-swe-40.txt), Pi,
                 1 attempt, same serving as each row's DeepSWE (terminus-2) run on the leaderboard
  tb41-pi        Terminal-Bench 4.1, 50 HF-runnable tasks (subsets/terminal-bench-4.1-50.txt), Pi (removed from the queue
                 2026-12-18 in favour of TB 2.1; back as non-priority backfill from 2026-12-19)
  tb21-pilot2-pi TB 2.1 pilot: Qwen4 UD-Q4_K_XL and UD-IQ1_S on all 89 tasks, Pi, priority
  ctx-ab-pi2     Pi context-window A/B on Terminal-Bench 4.1: Qwen4 Q8_0 xhigh at 262k vs 1M (cancelled 2026-12-18)
  tb21-pi        TB 2.1 with Pi, all 89 tasks, every leaderboard row except the pilot quants; priority
  deepswe-t2-new DeepSWE all 113 tasks with terminus-2 for the two new models; priority
  deepswe-pi-full  every other row on the rest of the 113 DeepSWE tasks (ROW_TASKS), Pi; new models on all 113
  deepswe-rest-pi  the other 73 DeepSWE tasks (subsets/deep-swe-rest-73.txt), Pi, DeepSeek quants only;
                 priority over the other suites
"""

from __future__ import annotations

import base64
import json
import os
import re
import sys
import time
import zlib
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

QUEUE_DIR = ROOT / "queue"
NS = "huggingface"
CAPS = {"h200": int(os.environ.get("H200_CAP", 50)), "rtx-pro-6000": int(os.environ.get("RTX_CAP", 15))}
CYCLE = int(os.environ.get("CYCLE", 60))  # 60 s (user-approved follow-up to PR #261, 2026-12-28)
MAX_TRIES = int(os.environ.get("MAX_TRIES", 3))
MARGIN = int(os.environ.get("MARGIN", 2))  # GPUs under a cap below which a launch counts the namespace again afterwards


SPILL_KEEP = int(os.environ.get("H200_SPILL_KEEP", 0))  # H200s an RTX spill leaves free (user 2026-12-25: keep all 50 busy)
# Odd fill (user standing rule, PLAN.md live controls, 2026-12-31): while h200x2 specs wait the spill below is off, so at 49/50
# one H200 sat idle. Then one waiting 1-GPU RTX spec runs on it, with this label; at most ODD_FILL_MAX
# such jobs at a time (see cycle). Two since 2026-12-31 (user): with one, an H200 sat idle 12:54-13:20 behind a live odd fill.
ODD_FILL = os.environ.get("H200_ODD_FILL", "1") == "1"
ODD_FILL_MAX = int(os.environ.get("H200_ODD_FILL_MAX", 2))
ODD_FILL_LABEL = "h200-odd-fill"


def gpus(flavor: str | None) -> tuple[str | None, int]:
    m = re.match(r"(h200|rtx-pro-6000)(?:x(\d+))?$", str(flavor or ""))
    return (m.group(1), int(m.group(2) or 1)) if m else (None, 0)


# ---------------------------------------------------------------- controller

def _api():
    from huggingface_hub import HfApi
    return HfApi()


def say(*a):
    print(time.strftime("%Y-%m-%d %H:%M:%S"), *a, flush=True)


def load(suites: list[str]) -> list[dict]:
    if os.environ.get("QUEUE_B64"):  # in the controller job: specs without the code archive
        allq = json.loads(zlib.decompress(base64.b64decode(os.environ["QUEUE_B64"])))
        code = {k: v for k, v in os.environ.items() if k.startswith("CODE_B64_")}
        out = [s for name in suites for s in allq[name]]
        for s in out:
            s["env"].update(code)
        return out
    allq = view_queues(suites)
    return [s for name in suites for s in allq[name]]


def view_queues(names: list[str]) -> dict[str, list[dict]]:
    """{submit name: specs} from queue/<suite>.json. A name <suite>@<view> holds the suite's specs whose row is in
    queue_suites.QUEUE_VIEWS[view]; a plain <suite> named together with views of it keeps the other rows. Labels, keys and
    job names stay the suite's, so a view only moves specs in the launch order (user 2027-01-01 ~15:05)."""
    views: dict[str, list[str]] = {}
    for name in names:
        suite, at, view = name.partition("@")
        if at:
            views.setdefault(suite, []).append(view)
    if views:
        from scripts.queue_suites import QUEUE_VIEWS
    files = {suite: json.loads((QUEUE_DIR / f"{suite}.json").read_text()) for suite in {n.partition("@")[0] for n in names}}

    def row_in(spec, rows):
        key = spec["key"]
        return any(key == r or re.fullmatch(re.escape(r) + r"-\d+", key) for r in rows)

    out = {}
    for name in names:
        suite, at, view = name.partition("@")
        if at:
            out[name] = [s for s in files[suite] if row_in(s, QUEUE_VIEWS[view])]
        elif suite in views:
            taken = [r for v in views[suite] for r in QUEUE_VIEWS[v]]
            out[name] = [s for s in files[suite] if not row_in(s, taken)]
        else:
            out[name] = files[suite]
    for suite, vs in views.items():
        if suite not in names or len(set(vs)) != len(vs):
            sys.exit(f"view of {suite}: submit the plain suite too, and each view once")
        sizes = [len(out[f"{suite}@{v}"]) for v in vs] + [len(out[suite])]
        if sum(sizes) != len(files[suite]):
            sys.exit(f"views of {suite} overlap: {sizes} of {len(files[suite])} specs")
    return out


# ---------------------------------------------------------------- stop list (begin)
# Taking work off the queue without a rebuild or a controller swap (user, 2026-12-28 ~19:35: "yes, build the stop list").
# The controller reads stop.json from a PRIVATE OpenEvals dataset before every launch round (STOP_LIST_MAX_AGE s at most
# between reads; a read is one repo-info call unless the file changed). A spec it matches is "stopped": never launched or
# relaunched, like an off spec. Edit it with scripts/stop_list.py (add / remove / show / cancel).
# Fold entries into queue_suites.OFF_KEYS / OFF_QUEUE at the next rebuild and remove them here.
#   {"rows": {"<row>": {"reason": ..., "added": "<UTC ISO>"}}, "keys": {"<suite>__<key>": {...}},
#    "suites": {"<suite>": {...}}, "prefixes": {"<prefix of the row or of the queue key>": {...}}}
STOP_REPO = os.environ.get("STOP_LIST_REPO", "OpenEvals/eval-queue-control")
STOP_FILE = "stop.json"
STOP_KINDS = ("rows", "keys", "suites", "prefixes")
STOP_MAX_AGE = float(os.environ.get("STOP_LIST_MAX_AGE", 30))


def stop_parts(queue: str) -> tuple[str, str, str]:
    """(suite, key, row) of a queue label: an auto-rerun's -auto<n> and a part's -<n> are stripped for the row."""
    suite, _, key = queue.partition("__")
    key = re.sub(r"-auto\d+$", "", key)
    return suite, key, re.sub(r"-\d+$", "", key)


def stop_normalize(data) -> dict:
    """stop.json -> {kind: {value: entry}}; a plain list of strings is accepted (entries without a reason)."""
    if not isinstance(data, dict) or data.keys() - {*STOP_KINDS, "comment"}:
        raise ValueError("Expected a stop-list object with known fields")
    out = {}
    for kind in STOP_KINDS:
        v = data.get(kind, {})
        if isinstance(v, list):
            v = {str(x): {} for x in v}
        if not isinstance(v, dict):
            raise ValueError(f"stop.json: {kind} is not an object")
        out[kind] = {str(k): (e if isinstance(e, dict) else {"reason": str(e)}) for k, e in v.items() if str(k)}
    return out


def stop_match(stop: dict, queue: str) -> tuple[str, str, dict] | None:
    """(kind, value, entry) of the first stop entry that matches this queue label, else None."""
    suite, key, row = stop_parts(queue)
    full = f"{suite}__{key}"
    for kind, hit in (("keys", lambda v: v in (queue, full)), ("suites", lambda v: v == suite),
                      ("rows", lambda v: v in (key, row)),
                      ("prefixes", lambda v: key.startswith(v) or queue.startswith(v))):
        for v, e in (stop.get(kind) or {}).items():
            if hit(v):
                return kind, v, e
    return None


def stop_fetch_hub(api, known: str | None):
    """Only explicit initialization may treat a missing remote file as empty."""
    info = api.dataset_info(STOP_REPO)
    if not STOP_REPO.startswith("OpenEvals/") or not info.private or not info.sha:
        raise ValueError("Expected private OpenEvals control dataset with a revision")
    if info.sha == known:
        return known, None
    path = api.hf_hub_download(STOP_REPO, STOP_FILE, repo_type="dataset", revision=info.sha)
    return info.sha, json.loads(Path(path).read_text())


class StopList:
    """Preserve the last valid list and pause dispatch on failed reads."""

    def __init__(self, api=None, fetch=None, clock=time.monotonic, log=None):
        self.fetch = fetch or (lambda known: stop_fetch_hub(api, known))
        self.clock, self.log = clock, log or say
        self.data = {k: {} for k in STOP_KINDS}
        self.sha = None
        self.loaded = False
        self.read_ok = False  # the last read succeeded
        self.first_try = self.last_try = None
        self.skipped: dict[str, str] = {}  # queue -> why, logged once each
        self.error = None          # the last read error while reads fail
        self.failing_since = None  # UTC time of the first failed read in the current failing streak

    def refresh(self, force: bool = False) -> None:
        now = self.clock()
        if not force and self.last_try is not None and now - self.last_try < STOP_MAX_AGE:
            return
        self.first_try = now if self.first_try is None else self.first_try
        self.last_try = now
        try:
            sha, data = self.fetch(self.sha)
            if not sha or (data is None and (not self.loaded or sha != self.sha)):
                raise ValueError("Missing stop list")
            if data is not None:
                data = stop_normalize(data)
                n = sum(map(len, data.values()))
                if data != self.data or not self.loaded:
                    self.log(f"STOP list {STOP_REPO}@{str(sha)[:8]}: {n} entries "
                             + " ".join(f"{k}={sorted(v)}" for k, v in data.items() if v))
                self.data = data
            self.sha, self.loaded, self.read_ok = sha, True, True
            self.error = self.failing_since = None
        except Exception as exc:  # noqa: BLE001 - keep the last good list
            self.error = f"{type(exc).__name__}: {str(exc)[:160]}"
            self.failing_since = self.failing_since or time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime())
            if self.read_ok or self.first_try == now:
                self.log(f"STOP list read failed ({type(exc).__name__}: {str(exc)[:120]}); "
                         + ("keeping the last good list" if self.loaded else "launching nothing new until it is read"))
            self.read_ok = False

    def blocking(self) -> bool:
        return not self.read_ok

    def why(self, spec: dict) -> str | None:
        """Why this spec is stopped (logged once per key), else None (a release of a stopped key is logged)."""
        queue = spec["labels"]["queue"]
        m = stop_match(self.data, queue)
        if m is None:
            if self.skipped.pop(queue, None) is not None:
                self.log("STOP released", queue)
            return None
        kind, value, entry = m
        why = f"stop list {kind[:-1]} {value}: {entry.get('reason') or 'no reason'} ({entry.get('added') or '?'})"
        if self.skipped.get(queue) != why:
            self.skipped[queue] = why
            self.log("STOP skip", queue, "--", why)
        return why


STOP: StopList | None = None


def stop_list(api) -> StopList:
    global STOP
    if STOP is None:
        STOP = StopList(api)
    return STOP


def apply_stop(stop: StopList, specs, states: dict) -> int:
    """Pending specs the stop list matches become "stopped" (never launched). Returns how many."""
    n = 0
    for s in specs:
        q = s["labels"]["queue"]
        if stop.why(s) and states.get(q) == "pending":
            states[q] = "stopped"
            n += 1
    return n
# ---------------------------------------------------------------- stop list (end)


ACTIVE = ["RUNNING", "SCHEDULING"]


# Side controllers of other sessions (Puli) carry the controller label but own their own keys: not ours to wait for
# (as in the live controller code since 2026-12-26).
SIDE_CONTROLLERS = {"puli-tb21-pi_puli-deepswe-pi", "puli-tb21-pi", "puli-deepswe-pi"}


def controllers(api):
    return {j.id for j in api.list_jobs(namespace=NS, labels={"gpu-queue-controller": "1"}, status=ACTIVE)
            if (j.labels or {}).get("queue-suites") not in SIDE_CONTROLLERS}


def snapshot(api, specs, *, count=True):
    """Filter history by benchmark, falling back to exact keys for legacy specs."""
    filters = set()
    for spec in specs:
        labels = spec["labels"]
        bench = labels.get("harbor-orchestrator")
        filters.add(("harbor-orchestrator", bench) if bench else ("queue", labels["queue"]))
    by_queue, seen = {}, set()
    for field, value in sorted(filters):
        for j in api.list_jobs(namespace=NS, labels={field: value}):
            key = (j.labels or {}).get("queue")
            if key and j.id not in seen:
                by_queue.setdefault(key, []).append(j)
                seen.add(j.id)
    return (live_gpus(api) if count else {}), by_queue


def counts_toward_caps(job) -> bool:
    # Jobs labelled project=farm don't count toward our GPU caps (user, 2026-12-24 08:40).
    return (job.labels or {}).get("project") != "farm"


def live_gpus(api) -> dict[str, int]:
    """Count running and scheduling jobs across the namespace."""
    return gpu_counts(api.list_jobs(namespace=NS, status=ACTIVE))


def gpu_counts(active):
    used = {k: 0 for k in CAPS}
    for j in active:
        if not counts_toward_caps(j):
            continue
        kind, n = gpus(j.flavor)
        if kind:
            used[kind] += n
    return used


YIELDED: set[str] = set()  # jobs this controller cancelled right after launch to stay under a cap: not tries


# The 8 rep2 DeepSWE parts of the Qwen4 EXL3 24GB row burned their 3 tries on the TabbyAPI preflight bug fixed in #97
# (2026-12-25 10:02-10:09): forget those failed jobs. Only ERROR jobs created before the time are ignored.
# 2026-12-26 12:40: rep3-deepswe-pi-fix nemo-q4-gt burned its 3 tries on a misspelt task in FIX_TASKS
# ("sql-formatter-bigquery-pipe-form", "Tasks not found in deep-swe"; fixed): forget those 3 ERROR jobs too.
RESET_DEFAULT = ("rep2-deepswe-pi__qwen4-exl3@2026-12-25T11:15:00+00:00,"
                 "rep3-deepswe-pi-fix__nemo-q4-gt@2026-12-26T12:00:00+00:00")


def _reset(job) -> bool:
    """RESET_KEYS="<queue-key prefix>@<UTC ISO time>,...": jobs of those keys created before that time are ignored, so a
    key that burned its tries on a since-fixed startup bug launches afresh; only ERROR jobs (2026-12-25: TabbyAPI preflight)."""
    if str(getattr(getattr(job, "status", None), "stage", "")) != "ERROR":
        return False  # only failed jobs are forgotten; a completed or live one still counts
    q, t = (getattr(job, "labels", None) or {}).get("queue", ""), getattr(job, "created_at", None)
    for item in filter(None, os.environ.get("RESET_KEYS", RESET_DEFAULT).split(",")):
        prefix, _, when = item.partition("@")
        if q.startswith(prefix) and t is not None and t.isoformat() < when:
            return True
    return False


def state_of(spec, by_queue) -> str:
    if spec.get("off"):
        return "off"  # row taken off the queue (queue_suites.OFF_QUEUE): never launched
    js = sorted((j for j in by_queue.get(spec["labels"]["queue"], []) if j.id not in YIELDED and not _reset(j)), key=lambda j: j.created_at)
    if not js:
        return "pending"
    last = js[-1].status.stage
    if any(j.status.stage in ACTIVE for j in js):
        return "live"
    # A job killed by the job time limit is not relaunched: a relaunch reruns every task under the same run
    # name and its live sync overwrites the partial results/<run>.json (2026-12-21). Rerun the unscored tasks
    # with a fix suite instead (e.g. tb41-res-fix).
    # Any timeout in the key's history ends it (a later cancelled relaunch must not be relaunched either).
    if any(j.status.stage == "ERROR" and "timeout" in str(getattr(j.status, "message", "") or "").lower() for j in js):
        return "timeout"
    if last == "CANCELED" and spec.get("defer"):
        # Deferred row (DEFERRED) whose job we cancelled to free GPUs (2026-12-23): a relaunch would rerun every task
        # and overwrite the partial results, so it ends here; a first attempt's unscored tasks rerun as a deferred
        # tb41-res-<row>-fix, a later attempt's unfinished tasks keep the earlier attempts only (as after a timeout).
        return "canceled"
    if last in ("ERROR", "CANCELED") and len(js) < MAX_TRIES:  # cancelled: e.g. to get back under a cap
        return "pending"  # relaunch
    return last.lower()


def launch(api, spec) -> str:
    j = api.run_job(image=spec["image"], command=spec["command"], env=spec["env"],
                    secrets={"HF_TOKEN": os.environ["HF_TOKEN"]}, flavor=spec.get("flavor"),
                    timeout=spec.get("timeout", "24h"), labels=spec["labels"],
                    expose=spec.get("expose") or None, namespace=NS)
    return j.id


def rerun_planner(api):
    """The planner of reruns for crashed tasks, or None unless AUTO_RERUN=1 (scripts/auto_rerun.py)."""
    if os.environ.get("AUTO_RERUN") != "1":
        return None
    from scripts import auto_rerun
    return auto_rerun.Planner(auto_rerun.Hub(api), say, skip=auto_rerun.Skip.from_env())


def runtime():
    from scripts.live_queue import Runtime
    return Runtime(os.environ.get("QUEUE_CHANNEL") or os.environ.get("HF_JOB_ID"), os.getenv("QUEUE_PUBLIC_KEY", ""))


def cycle(api, specs, dry=False, planner=None, rt=None) -> bool:
    stop = stop_list(api)
    stop.refresh(force=True)
    if stop.blocking():
        if dry:
            raise RuntimeError("Cannot validate queue without stop list")
        # Loud, every cycle: verify 1.3 warns once this has lasted 10 min.
        say(f"PAUSED: stop list unreadable since {stop.failing_since} UTC: {stop.error}; launching nothing new")
        return True
    revision = stop.sha
    if rt and rt.channel:
        try:
            specs = rt.resolve(api, specs, revision, sys.modules[__name__])
        except Exception as exc:  # noqa: BLE001 - a bad queues/<channel>.json pauses dispatch, loudly
            if dry:
                raise
            say(f"PAUSED: live queue file queues/{rt.channel}.json at {str(revision)[:8]} unusable: "
                f"{type(exc).__name__}: {str(exc)[:160]}; launching nothing new")
            return True
    if rt and not dry:
        if rt.ack != revision and os.getenv("HF_JOB_ID"):
            say("QUEUE_ACK", os.environ["HF_JOB_ID"], revision)
            rt.ack = revision
        used, by_queue = rt.history.snapshot(api, specs, sys.modules[__name__])
    else:
        used, by_queue = snapshot(api, specs)
    if planner:
        # Each rerun right after its own job's spec: it launches at its suite's place in the queue order (TB 4.1 last).
        # Stopped specs get no rerun either (safeguard b); a rerun's own key (-auto<n>) matches its spec's entry too.
        plan = planner.plan([s for s in specs if not stop.why(s)], by_queue, state_of)
        specs = [y for s in specs for y in (s, *plan.get(s["labels"]["queue"], []))]
    states = {s["labels"]["queue"]: state_of(s, by_queue) for s in specs}
    n_stop = apply_stop(stop, specs, states)
    pending = [s for s in specs if states[s["labels"]["queue"]] == "pending"]
    say(f"H200 {used['h200']}/{CAPS['h200']}  RTX {used['rtx-pro-6000']}/{CAPS['rtx-pro-6000']}  "
        f"queue: {sum(v == 'live' for v in states.values())} live, {len(pending)} pending, "
        f"{sum(v not in ('live', 'pending') for v in states.values())} ended, {n_stop} stopped")
    reserved = set()  # GPU kinds a waiting priority job holds back from non-priority jobs
    # Deferred specs (rows under 5% on that benchmark, DEFERRED) go last, and only onto GPU kinds no other spec waits for;
    # among the others, priority specs go first.
    waiting = {gpus(s.get("flavor"))[0] for s in pending if not s.get("defer")}
    pending.sort(key=lambda s: (bool(s.get("defer")), not s.get("priority")))
    # H200 filler (spec "fill", suite option; coordinator 2027-01-01 ~23:55, HLE repeats): deferred like the specs above, so it
    # launches after all other work of its GPU kind, but the RTX spill below waits for it: dedicated H200 work takes a free H200
    # before spilled RTX work does. Order on a free H200: non-deferred H200 specs, deferred ones (fillers last, by request
    # order), then the spill.
    fill_wait = {gpus(s.get("flavor"))[0] for s in pending if s.get("defer") and s.get("fill")}
    # Odd fill: GPUs each waiting (non-deferred) H200 spec needs, and how many odd-fill jobs of ours are active.
    h200_wait = {s["labels"]["queue"]: gpus(s.get("flavor"))[1] for s in pending
                 if not s.get("defer") and gpus(s.get("flavor"))[0] == "h200"}
    odd_live = sum(bool(j.status.stage in ACTIVE and (j.labels or {}).get(ODD_FILL_LABEL))
                   for js in by_queue.values() for j in js)

    def odd_slot() -> bool:
        """A single free H200 that no waiting H200 spec fits, and an odd-fill job may take it (at most ODD_FILL_MAX)."""
        return (ODD_FILL and odd_live < ODD_FILL_MAX and "h200" not in reserved and bool(h200_wait)
                and 1 <= CAPS["h200"] - SPILL_KEEP - used["h200"] < min(h200_wait.values()))

    # Odd fill by an H200 filler (coordinator 2027-01-02, verify 02:08: H200 at 49/50 while only h200x2 specs waited and the
    # odd-fill slots held RTX spill): a 1-GPU deferred "fill" spec (hle-rep2 / hle-rep3, flavor h200) may take the odd H200
    # as an odd fill, labelled and counted in ODD_FILL_MAX like one, and ahead of the RTX odd fill, which waits while any such
    # filler is pending.
    odd_fillers = {s["labels"]["queue"] for s in pending if s.get("defer") and s.get("fill") and gpus(s.get("flavor")) == ("h200", 1)}
    for s in pending:
        kind, n = gpus(s.get("flavor"))
        if s.get("defer") and kind in waiting:
            if not (s["labels"]["queue"] in odd_fillers and kind not in reserved and odd_slot()):
                continue
            s = dict(s, labels=dict(s["labels"], **{ODD_FILL_LABEL: "1"}))
            odd_live += 1
        if kind in reserved and not s.get("priority"):
            continue
        # Spill (user, 2026-12-25 ~10:00: H200s sat idle while RTX jobs waited): when the RTX PRO 6000s are full and no
        # H200 job waits, an RTX job runs on as many H200s instead (llama.cpp/EXL3 builds cover sm90; H200 has more
        # memory), keeping H200_SPILL_KEEP H200s free for H200 work that may arrive. Same queue key, so it counts as launched.
        if (kind == "rtx-pro-6000" and used[kind] + n > CAPS[kind] and "h200" not in waiting and "h200" not in reserved
                and "h200" not in fill_wait
                and used["h200"] + n <= CAPS["h200"] - SPILL_KEEP):
            s = dict(s, flavor="h200" + (f"x{n}" if n > 1 else ""))
            kind = "h200"
        # Odd fill (user standing rule, 2026-12-31): the spill above stays off while an H200 spec waits, so when every waiting
        # H200 spec needs more H200s than are free (h200x2 specs at 49/50) the first waiting non-deferred 1-GPU RTX spec runs on a
        # free H200 instead. At most ODD_FILL_MAX odd-fill jobs are active at a time, so h200x2 specs lose at most that
        # many H200s to them (no starvation); a deferred (low-score) spec never takes it.
        elif (kind == "rtx-pro-6000" and n == 1 and not s.get("defer") and used[kind] + n > CAPS[kind]
              and not odd_fillers and odd_slot()):
            s = dict(s, flavor="h200", labels=dict(s["labels"], **{ODD_FILL_LABEL: "1"}))
            kind = "h200"
            odd_live += 1
        if kind and used[kind] + n > CAPS[kind]:
            if s.get("priority"):
                reserved.add(kind)
            continue  # a smaller job further down may still fit
        if not dry and os.environ.get("QUEUE_B64") and controllers(api) != {os.environ["HF_JOB_ID"]}:
            say("Waiting for exclusive controller ownership")
            return True
        if kind and not dry:
            # Other sessions launch into the same caps, so count again right before each launch. max: a job we just
            # launched can take a few seconds to show in the list.
            used[kind] = max(used[kind], live_gpus(api)[kind])
            if used[kind] + n > CAPS[kind]:
                if s.get("priority"):
                    reserved.add(kind)
                continue
        if dry:
            say("DRY launch", s["labels"]["queue"], s.get("flavor"))
        else:
            stop.refresh()
            if stop.blocking() or stop.sha != revision:
                return True  # rebuild the plan before dispatching under a different revision
            try:
                jid = launch(api, s)
            except Exception:
                if rt:
                    rt.history.until = 0  # ambiguous POST: force reconciliation
                raise
            if rt:
                rt.history.submitted.add(jid)
            say("launched", s["labels"]["queue"], s.get("flavor"), jid)
            if kind and used[kind] + n > CAPS[kind] - MARGIN:
                # Someone else may have launched in the same seconds: never stay over a cap, give our GPUs back.
                time.sleep(5)
                now = live_gpus(api)[kind]
                if now > CAPS[kind]:
                    api.cancel_job(job_id=jid, namespace=NS)
                    YIELDED.add(jid)
                    say("over the cap, cancelled our launch", kind, f"{now}/{CAPS[kind]}", jid)
                    reserved.add(kind)
                    continue
        if kind:
            used[kind] += n
        h200_wait.pop(s["labels"]["queue"], None)
        odd_fillers.discard(s["labels"]["queue"])
    # An explicitly named channel stays available to resume paused rows and accept new work.
    return (bool(rt and os.getenv("QUEUE_CHANNEL")) or bool(pending) or any(v == "live" for v in states.values())
            or bool(planner and planner.unread))


def main() -> None:
    cmd, args = sys.argv[1], sys.argv[2:]
    if cmd == "build":
        from scripts.queue_build import build
        build(args[0], args[1:], QUEUE_DIR, NS)
    elif cmd == "list":
        from scripts.queue_suites import ROWS, SUITES
        for k, s, p in SUITES[args[0]].get("rows", ROWS):
            print(k, p, s)
    elif cmd == "status":
        api = _api()
        specs = load(args)
        _, by_queue = snapshot(api, specs, count=False)
        for s in specs:
            js = sorted(by_queue.get(s["labels"]["queue"], []), key=lambda j: j.created_at)
            print(f"{s['labels']['queue']:40s} {state_of(s, by_queue):10s} {s.get('flavor'):16s} "
                  + " ".join(f"{j.id}:{j.status.stage}" for j in js))
    elif cmd == "run":
        api = _api()
        dry = bool(os.environ.get("DRY_RUN"))
        specs, planner = load(args), rerun_planner(api)
        rt = runtime()
        while True:
            try:
                if not cycle(api, specs, dry, planner, rt) or dry:
                    break
            except Exception as exc:
                if dry or not os.getenv("HF_JOB_ID"):
                    raise
                say("Retrying after", type(exc).__name__)
            time.sleep(CYCLE)
        say("queue done" if not dry else "dry run done")
    elif cmd == "reruns":
        from scripts import auto_rerun
        api, specs = _api(), []
        for a in args:
            if re.fullmatch(r"[0-9a-f]{24}", a):
                env = api.inspect_job(namespace=NS, job_id=a).environment
                specs += [s for q in json.loads(zlib.decompress(base64.b64decode(env["QUEUE_B64"]))).values() for s in q]
            else:
                specs += load([a])
        _, by_queue = snapshot(api, specs, count=False)
        planner = auto_rerun.Planner(auto_rerun.Hub(api), skip=auto_rerun.Skip.from_env())
        plan = planner.plan(specs, by_queue, state_of)
        for rs in plan.values():
            for s in rs:
                print(f"{s['labels']['queue']:48s} {state_of(s, by_queue):10s} {s.get('flavor'):16s} {s['env']['TASKS']}")
        reasons: dict[str, int] = {}
        for why in planner.skipped.values():
            reasons[why.split(":")[0]] = reasons.get(why.split(":")[0], 0) + 1
        print(f"ended specs never rerun (safeguards): {len(planner.skipped)}", reasons)
        print(f"{sum(state_of(s, by_queue) == 'pending' for rs in plan.values() for s in rs)} rerun jobs to launch")
    elif cmd == "submit":
        api = _api()
        if controllers(api):
            sys.exit("Controller already active. Use scripts/consolidate_queue.py to hand off the queue.")
        allq = view_queues(args)  # <suite>@<view>: part of a suite at another place (queue_suites.QUEUE_VIEWS)
        # Jobs refuse a request over ~256 KiB (2026-12-22: "request entity too large" at 275 KB), so send only the
        # specs still to launch or running: finished, timed-out and given-up keys are never launched again anyway.
        _, by_queue = snapshot(api, [s for rows in allq.values() for s in rows], count=False)
        if controllers(api):
            sys.exit("Another controller started during the history scan")
        planner = rerun_planner(api)
        if planner and planner.skip is None:
            sys.exit("AUTO_RERUN=1 needs scripts/queue_suites.py for its off/held list")
        reruns = planner.plan([s for q in allq.values() for s in q], by_queue, state_of) if planner else {}
        if planner and planner.unread:
            sys.exit("Could not read every results file: try again, or submit without AUTO_RERUN=1")

        def open_(s):  # still to launch or running, or an ended job with such a rerun
            return any(state_of(x, by_queue) in ("pending", "live") for x in [s, *reruns.get(s["labels"]["queue"], [])])

        allq = {name: [s for s in q if open_(s)] for name, q in allq.items()}
        # One code archive (same GIT_REF) for every spec, sent once: Jobs refuses an env var over 128 KiB.
        codes = {json.dumps({k: v for k, v in s["env"].items() if k.startswith("CODE_B64_")}, sort_keys=True)
                 for q in allq.values() for s in q}
        assert len(codes) == 1, "specs built from different commits: rebuild them"
        shared = json.loads(codes.pop())
        import io
        import tarfile
        archive = "".join(shared[f"CODE_B64_{i}"] for i in range(len(shared)))
        with tarfile.open(fileobj=io.BytesIO(base64.b64decode(archive)), mode="r:xz") as tar:
            if "scripts/live_queue.py" not in tar.getnames():
                sys.exit("Controller archive predates live controls: rebuild specs or use a staged handoff")
        for q in allq.values():
            for s in q:
                s["env"] = {k: v for k, v in s["env"].items() if not k.startswith("CODE_B64_")}
        packed = base64.b64encode(zlib.compress(json.dumps(allq).encode(), 9)).decode()
        assert len(packed) < 120_000, len(packed)
        env = {**shared, "QUEUE_B64": packed,
               "H200_CAP": str(CAPS["h200"]), "RTX_CAP": str(CAPS["rtx-pro-6000"]), "CYCLE": str(CYCLE)}
        from scripts.live_queue import controller_env
        env.update(controller_env())
        boot = ""
        if planner:  # AUTO_RERUN=1: the planner's files (not in the job archive) and its off/held list ride along
            sys.path.insert(0, str(ROOT / "scripts"))
            from consolidate_queue import BOOTSTRAP, pack
            from scripts import auto_rerun
            env.update({k: os.environ[k] for k in ("AUTO_RERUN", "AUTO_RERUN_ROUNDS") if os.environ.get(k)})
            env["AUTO_RERUN_SKIP"] = planner.skip.pack()
            env["CONTROLLER_FILES"] = pack(json.dumps({f: (ROOT / f).read_text() for f in auto_rerun.FILES}).encode())
            boot = f' && cd /code && python -c "{BOOTSTRAP}"'

        print("specs to send:", {name: len(q) for name, q in allq.items()},
              f"request ~{len(json.dumps(env)) // 1024} KiB (archive {sum(map(len, shared.values()))}, queue {len(packed)} chars)")
        if len(json.dumps(env)) > 255_000:  # the command, labels and secret come on top; Jobs refuses > ~256 KiB
            sys.exit("Request too large for HF Jobs: submit fewer suites, or trim scripts/job_archive.txt")
        # The controller runs scripts/gpu_queue.py from the specs' own code archive (same GIT_REF), not a second
        # copy: with both, the request reached Jobs' ~256 KiB limit (2026-12-23).
        j = api.run_job(image="python:3.12", flavor="cpu-basic", timeout="72h", namespace=NS,
                        command=["bash", "-c", "pip -q install huggingface_hub cryptography && mkdir -p /code && "
                                 "for i in $(seq 0 99); do v=CODE_B64_$i; [ -n \"${!v:-}\" ] || break; printf '%s' \"${!v}\"; done"
                                 " | base64 -d | tar -xJ -C /code" + boot +
                                 f" && python -u /code/scripts/gpu_queue.py run {' '.join(args)}"],
                        env=env,
                        secrets={"HF_TOKEN": os.environ["HF_TOKEN"]},
                        labels={"gpu-queue-controller": "1", "queue-suites": "_".join(args)[:100]})
        print("controller job", j.id)
    else:
        sys.exit(__doc__)


if __name__ == "__main__":
    main()
