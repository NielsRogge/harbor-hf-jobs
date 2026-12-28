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
  scripts/gpu_queue.py submit SUITE...        # run the controller itself as a CPU job (72h)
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
CYCLE = int(os.environ.get("CYCLE", 180))
MAX_TRIES = int(os.environ.get("MAX_TRIES", 3))
MARGIN = int(os.environ.get("MARGIN", 2))  # GPUs under a cap below which a launch counts the namespace again afterwards


SPILL_KEEP = int(os.environ.get("H200_SPILL_KEEP", 0))  # H200s an RTX spill leaves free (user 2026-12-25: keep all 50 busy)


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
    return [s for name in suites for s in json.loads((QUEUE_DIR / f"{name}.json").read_text())]


ACTIVE = ["RUNNING", "SCHEDULING"]


def controllers(api):
    return {j.id for j in api.list_jobs(namespace=NS, labels={"gpu-queue-controller": "1"}, status=ACTIVE)}


def snapshot(api, specs=()):
    # All attempts for these benchmarks, including ended jobs. Skip unrelated sandbox history.
    benches = {(s.get("labels") or {}).get("harbor-orchestrator") for s in specs}
    if benches and None not in benches:
        by_queue = {}
        for bench in sorted(benches):
            for j in api.list_jobs(namespace=NS, labels={"harbor-orchestrator": bench}):
                key = (j.labels or {}).get("queue")
                if key:
                    by_queue.setdefault(key, []).append(j)
        return live_gpus(api), by_queue
    jobs = list(api.list_jobs(namespace=NS))
    used = {"h200": 0, "rtx-pro-6000": 0}
    by_queue: dict[str, list] = {}
    for j in jobs:
        q = (j.labels or {}).get("queue")
        if q:
            by_queue.setdefault(q, []).append(j)
        if j.status.stage in ACTIVE and counts_toward_caps(j):
            kind, n = gpus(j.flavor)
            if kind:
                used[kind] += n
    return used, by_queue


def counts_toward_caps(job) -> bool:
    # Jobs labelled project=farm don't count toward our GPU caps (user, 2026-12-24 08:40).
    return (job.labels or {}).get("project") != "farm"


def live_gpus(api) -> dict[str, int]:
    """GPUs of the running and scheduling jobs only: ~1 s, where snapshot() lists every past job (~2 min)."""
    used = {k: 0 for k in CAPS}
    for j in api.list_jobs(namespace=NS, status=ACTIVE):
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


def cycle(api, specs, dry=False, planner=None) -> bool:
    used, by_queue = snapshot(api, specs)
    if planner:
        # Each rerun right after its own job's spec: it launches at its suite's place in the queue order (TB 4.1 last).
        plan = planner.plan(specs, by_queue, state_of)
        specs = [y for s in specs for y in (s, *plan.get(s["labels"]["queue"], []))]
    states = {s["labels"]["queue"]: state_of(s, by_queue) for s in specs}
    pending = [s for s in specs if states[s["labels"]["queue"]] == "pending"]
    say(f"H200 {used['h200']}/{CAPS['h200']}  RTX {used['rtx-pro-6000']}/{CAPS['rtx-pro-6000']}  "
        f"queue: {sum(v == 'live' for v in states.values())} live, {len(pending)} pending, "
        f"{sum(v not in ('live', 'pending') for v in states.values())} ended")
    reserved = set()  # GPU kinds a waiting priority job holds back from non-priority jobs
    # Deferred specs (rows under 5% on that benchmark, DEFERRED) go last, and only onto GPU kinds no other spec waits for;
    # among the others, priority specs go first.
    waiting = {gpus(s.get("flavor"))[0] for s in pending if not s.get("defer")}
    pending.sort(key=lambda s: (bool(s.get("defer")), not s.get("priority")))
    for s in pending:
        kind, n = gpus(s.get("flavor"))
        if s.get("defer") and kind in waiting:
            continue
        if kind in reserved and not s.get("priority"):
            continue
        # Spill (user, 2026-12-25 ~10:00: H200s sat idle while RTX jobs waited): when the RTX PRO 6000s are full and no
        # H200 job waits, an RTX job runs on as many H200s instead (llama.cpp/EXL3 builds cover sm90; H200 has more
        # memory), keeping H200_SPILL_KEEP H200s free for H200 work that may arrive. Same queue key, so it counts as launched.
        if (kind == "rtx-pro-6000" and used[kind] + n > CAPS[kind] and "h200" not in waiting and "h200" not in reserved
                and used["h200"] + n <= CAPS["h200"] - SPILL_KEEP):
            s = dict(s, flavor="h200" + (f"x{n}" if n > 1 else ""))
            kind = "h200"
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
            jid = launch(api, s)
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
    return bool(pending) or any(v == "live" for v in states.values()) or bool(planner and planner.unread)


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
        _, by_queue = snapshot(api)
        for s in load(args):
            js = sorted(by_queue.get(s["labels"]["queue"], []), key=lambda j: j.created_at)
            print(f"{s['labels']['queue']:40s} {state_of(s, by_queue):10s} {s.get('flavor'):16s} "
                  + " ".join(f"{j.id}:{j.status.stage}" for j in js))
    elif cmd == "run":
        api = _api()
        dry = bool(os.environ.get("DRY_RUN"))
        specs, planner = load(args), rerun_planner(api)
        while cycle(api, specs, dry, planner) and not dry:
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
        _, by_queue = snapshot(api, specs)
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
        allq = {name: json.loads((QUEUE_DIR / f"{name}.json").read_text()) for name in args}
        # Jobs refuse a request over ~256 KiB (2026-12-22: "request entity too large" at 275 KB), so send only the
        # specs still to launch or running: finished, timed-out and given-up keys are never launched again anyway.
        _, by_queue = snapshot(api)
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
        for q in allq.values():
            for s in q:
                s["env"] = {k: v for k, v in s["env"].items() if not k.startswith("CODE_B64_")}
        packed = base64.b64encode(zlib.compress(json.dumps(allq).encode(), 9)).decode()
        assert len(packed) < 120_000, len(packed)
        env = {**shared, "QUEUE_B64": packed,
               "H200_CAP": str(CAPS["h200"]), "RTX_CAP": str(CAPS["rtx-pro-6000"]), "CYCLE": str(CYCLE)}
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
                        command=["bash", "-c", "pip -q install huggingface_hub && mkdir -p /code && "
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
