#!/usr/bin/env python3
"""Take queued work off without a rebuild or a controller swap: the stop list the queue controller reads every cycle.

The list is stop.json in the PRIVATE dataset OpenEvals/eval-queue-control (gpu_queue.STOP_REPO). The controller
(scripts/gpu_queue.py, also inside scripts/consolidate_queue.py serve) reads it before every launch round, so an entry
takes effect once acknowledged: a matching spec is never launched or relaunched. Running jobs are not touched;
stop them with `cancel`.

  python scripts/stop_list.py show
  python scripts/stop_list.py add --row unbound-q4km --reason "user 12-28: dropped"   # every suite, every part
  python scripts/stop_list.py add --key tb41-pi__qwen4-q4 --reason "..."             # one spec (exact queue label)
  python scripts/stop_list.py add --suite ab-pi-rep3 --reason "..."                  # a whole suite
  python scripts/stop_list.py add --prefix nanb43- --reason "..."                    # rows (or queue labels) by prefix
  python scripts/stop_list.py remove --row unbound-q4km
  python scripts/stop_list.py cancel --row unbound-q4km [--dry-run] [--force] [--sandboxes]

Matching: a key matches its exact queue label (<suite>__<key>); a row matches the key part with a part suffix (-<n>) and
an auto-rerun suffix (-auto<n>) stripped (so "x" does not match its "x-xhigh" twin: add that row too); a suite matches the
part before "__"; a prefix matches the start of the key part or of the whole label.

`cancel` cancels our RUNNING/SCHEDULING jobs whose queue label the stop list matches (add the entry first), never a job
that finished its trials and is uploading or retrying its upload (unless --force), and lists the Harbor sandboxes each one
started, by trial name or by `HF sandbox ready: <id>` (--sandboxes cancels them too).

Priority changes: scripts/queue_control.py priority. Signed additions stay off until a signing key has a durable home, so
rebuilds are still needed to ADD work (docs/QUEUE_HANDOFF.md). At the next rebuild fold the entries into queue_suites.OFF_KEYS /
OFF_QUEUE and remove
them here. Every entry carries a reason and the UTC time it was added; uploads use parent_commit (no lost update).
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
import gpu_queue as q  # noqa: E402

NS = q.NS
SANDBOX_READY = re.compile(r"HF sandbox ready: ([0-9a-f]{24})\b")
UPLOADING = re.compile(r"Final upload step failed; retrying|FINAL UPLOAD|final sync|Uploading .*traces|harbor_hf\.upload")


def api():
    from huggingface_hub import HfApi
    return HfApi()


def ensure_repo(a) -> None:
    """The control dataset exists, is private and is in OpenEvals (created private if missing)."""
    if not q.STOP_REPO.startswith("OpenEvals/"):
        sys.exit("Expected OpenEvals dataset")
    from huggingface_hub.utils import RepositoryNotFoundError
    try:
        info = a.dataset_info(q.STOP_REPO)
    except RepositoryNotFoundError:
        a.create_repo(q.STOP_REPO, repo_type="dataset", private=True, exist_ok=True)
        info = a.dataset_info(q.STOP_REPO)
    if not info.private:
        sys.exit(f"{q.STOP_REPO} is not private: refusing to use it")


def read(a) -> tuple[str, dict]:
    sha, data = q.stop_fetch_hub(a, None)
    return sha, q.stop_normalize(data)


def write(a, change, message: str, tries: int = 3) -> dict:
    """Read, apply change(data) -> bool (changed), upload with parent_commit; re-read and retry if someone else wrote."""
    from huggingface_hub.utils import HfHubHTTPError
    ensure_repo(a)
    for i in range(tries):
        sha, data = read(a)
        if not change(data):
            print("no change")
            return data
        body = json.dumps({"comment": "Queue stop list read by scripts/gpu_queue.py; edit with scripts/stop_list.py",
                           **data}, indent=1, sort_keys=True).encode() + b"\n"
        try:
            a.upload_file(path_or_fileobj=body, path_in_repo=q.STOP_FILE, repo_id=q.STOP_REPO, repo_type="dataset",
                          commit_message=message, parent_commit=sha)
            return data
        except HfHubHTTPError as exc:
            if getattr(exc.response, "status_code", None) not in (409, 412) or i == tries - 1:
                raise
            print("the list changed meanwhile; retrying on the new revision")
    raise RuntimeError("unreachable")


def selector(args) -> tuple[str, str]:
    given = [(k, getattr(args, k[:-1] if k != "prefixes" else "prefix")) for k in q.STOP_KINDS]
    given = [(k, v) for k, v in given if v]
    if len(given) != 1:
        sys.exit("give exactly one of --row, --key, --suite, --prefix")
    return given[0]


def now_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def cmd_show(a, args) -> None:
    sha, data = read(a)
    print(f"{q.STOP_REPO}@{sha[:8]}")
    n = 0
    for kind in q.STOP_KINDS:
        for v, e in sorted(data[kind].items()):
            n += 1
            print(f"  {kind[:-1]:6s} {v:48s} {e.get('added', '?'):22s} {e.get('reason', '')}")
    print(f"{n} entries" if n else "empty: nothing stopped")


def cmd_add(a, args) -> None:
    kind, value = selector(args)
    if not args.reason:
        sys.exit("--reason is required")
    if kind == "keys" and "__" not in value:
        sys.exit("--key takes a whole queue label, <suite>__<key>")
    entry = {"reason": args.reason, "added": now_iso()}

    def change(data):
        if data[kind].get(value, {}).get("reason") == args.reason:
            return False
        data[kind][value] = entry
        return True

    write(a, change, f"stop list: add {kind[:-1]} {value} ({args.reason})")
    print(f"Requested stop for {kind[:-1]} {value}. Check with scripts/stop_list.py wait. "
          f"Running jobs go on: `python scripts/stop_list.py cancel --{kind[:-1] if kind != 'prefixes' else 'prefix'} {value}`")


def cmd_remove(a, args) -> None:
    kind, value = selector(args)

    def change(data):
        return data[kind].pop(value, None) is not None

    write(a, change, f"stop list: remove {kind[:-1]} {value}")
    print(f"released {kind[:-1]} {value}")


def uploading(lines: list[str]) -> str | None:
    """Why this job's log says it is past its trials (uploading / retrying the upload), else None."""
    total = done = None
    for line in lines:
        if (m := re.search(r"Tasks: (\d+) ", line)):
            total = int(m.group(1))
        if (m := re.search(r"PROGRESS finished=(\d+)", line)):
            done = int(m.group(1))
    hit = next((line for line in lines[-200:] if UPLOADING.search(line)), None)
    if hit:
        return f"upload activity: {hit.strip()[:120]}"
    if total and done is not None and done >= total:
        return f"all {total} trials finished (uploading)"
    return None


def cmd_init(a, args):
    """First setup only. Never replace a file after a local cache or transport failure."""
    from huggingface_hub.errors import RemoteEntryNotFoundError
    ensure_repo(a)
    sha = a.dataset_info(q.STOP_REPO).sha
    if not sha:
        sys.exit("No parent revision")
    try:
        a.hf_hub_download(q.STOP_REPO, q.STOP_FILE, revision=sha, repo_type="dataset")
    except RemoteEntryNotFoundError:
        a.upload_file(path_or_fileobj=b"{}", path_in_repo=q.STOP_FILE, repo_id=q.STOP_REPO,
                      repo_type="dataset", parent_commit=sha, commit_message="Initialize stop list")
    cmd_show(a, args)


def wait_ack(a, timeout):
    deadline = time.monotonic() + timeout
    while True:
        ids = q.controllers(a)
        if len(ids) != 1:
            sys.exit("Need exactly one active controller to confirm the revision")
        job = next(iter(ids))
        sha, data = read(a)
        logs = a.fetch_job_logs(namespace=NS, job_id=job)
        if any(line.rstrip().endswith(f"QUEUE_ACK {job} {sha}") for line in logs):
            if q.controllers(a) == ids and a.dataset_info(q.STOP_REPO).sha == sha:
                print(f"Acknowledged by {job} at {sha}")
                return job, sha, data
        if time.monotonic() >= deadline:
            sys.exit("No acknowledgement for the current revision")
        time.sleep(5)


def cmd_cancel(a, args) -> None:
    kind, value = selector(args)
    if args.dry_run:
        _, data = read(a)
    else:
        controller, sha, data = wait_ack(a, args.timeout)
    if value not in data[kind]:
        sys.exit(f"{kind[:-1]} {value} is not in the stop list: add it first (else the controller relaunches it)")
    only = {k: {} for k in q.STOP_KINDS}
    only[kind] = {value: data[kind][value]}
    active = list(a.list_jobs(namespace=NS, status=q.ACTIVE))
    targets = [j for j in active if (j.labels or {}).get("queue") and q.stop_match(only, j.labels["queue"])
               and not (j.labels or {}).get("gpu-queue-controller")]
    if not targets:
        print("no running or scheduling job matches")
        return
    sandboxes = [j for j in active if (j.labels or {}).get("hf-sandbox")]
    for j in targets:
        label, stage = j.labels["queue"], j.status.stage
        try:
            lines = list(a.fetch_job_logs(job_id=j.id, namespace=NS))
        except Exception as exc:  # noqa: BLE001
            if not args.force:
                print(f"SKIP {j.id}: cannot verify upload status")
                continue
            lines = []
            print(f"  (log of {j.id} not read: {type(exc).__name__})")
        why = uploading(lines) if stage == "RUNNING" else None
        text = "\n".join(lines)
        mine = job_sandboxes(text, sandboxes)
        tag = f"{j.id} {label} {stage} {j.flavor}"
        if why and not args.force:
            print(f"SKIP   {tag}: {why} -- not cancelled (its results would be lost); --force to cancel anyway")
            continue
        if why:
            print(f"WARNING {tag}: {why} -- cancelling anyway (--force): its upload is lost")
        if args.dry_run:
            print(f"WOULD CANCEL {tag}")
        else:
            if q.controllers(a) != {controller} or a.dataset_info(q.STOP_REPO).sha != sha:
                sys.exit("Controller or control revision changed, recheck before cancelling")
            a.cancel_job(job_id=j.id, namespace=NS)
            print(f"CANCELLED {tag}")
        for s in mine:
            if args.sandboxes and not args.dry_run:
                a.cancel_job(job_id=s.id, namespace=NS)
                print(f"    sandbox {s.id} {s.flavor}: cancelled")
            else:
                print(f"    sandbox {s.id} {s.flavor}: `hf jobs cancel {s.id} --namespace {NS}`")


def job_sandboxes(text: str, sandboxes) -> list:
    """The active sandboxes this job's log shows it started: by trial name (the harbor-session label) or, since DeepSWE logs
    print only `HF sandbox ready: <job id>`, by that id. Only ids of active hf-sandbox jobs count, so an id the log quotes
    for anything else is never cancelled."""
    ready = set(SANDBOX_READY.findall(text))
    return [s for s in sandboxes if s.id in ready or ((t := _trial(s.labels or {})) and t in text)]


def _trial(labels: dict) -> str | None:
    m = re.match(r"(.+__[A-Za-z0-9]{7})__env$", labels.get("harbor-session", ""))
    return m.group(1) if m else None


def launched_after_stop(stop: dict, jobs, grace_s: int = 180) -> list[tuple[object, str, str]]:
    """Running jobs whose queue label the stop list matches: (job, "FAIL" if created more than grace_s after the entry was
    added, else "INFO", why). Used by verify 2.4."""
    out = []
    for j in jobs:
        label = (j.get("labels") or {}).get("queue") if isinstance(j, dict) else (j.labels or {}).get("queue")
        m = label and q.stop_match(stop, label)
        if not m:
            continue
        kind, value, e = m
        created = j.get("created") if isinstance(j, dict) else j.created_at
        added = _parse(e.get("added"))
        late = bool(created and added and created > added + timedelta(seconds=grace_s))
        out.append((j, "FAIL" if late else "INFO",
                    f"stop list {kind[:-1]} {value} added {e.get('added', '?')} ({e.get('reason', '')})"))
    return out


def _parse(t):
    try:
        return datetime.fromisoformat(str(t).replace("Z", "+00:00"))
    except ValueError:
        return None


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("init")
    sub.add_parser("wait").add_argument("--timeout", type=int, default=180)
    for name in ("show", "add", "remove", "cancel"):
        sp = sub.add_parser(name)
        if name == "show":
            continue
        sp.add_argument("--row")
        sp.add_argument("--key")
        sp.add_argument("--suite")
        sp.add_argument("--prefix")
        if name == "add":
            sp.add_argument("--reason", required=True)
        if name == "cancel":
            sp.add_argument("--timeout", type=int, default=180)
            sp.add_argument("--dry-run", action="store_true")
            sp.add_argument("--force", action="store_true", help="also cancel jobs that are uploading their results")
            sp.add_argument("--sandboxes", action="store_true", help="also cancel the sandboxes the jobs started")
    args = p.parse_args(argv)
    if args.cmd == "wait":
        wait_ack(api(), args.timeout)
        return
    {"init": cmd_init, "show": cmd_show, "add": cmd_add, "remove": cmd_remove, "cancel": cmd_cancel}[args.cmd](api(), args)


if __name__ == "__main__":
    main()
