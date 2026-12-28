"""Combine existing HF Jobs queues, retaining each worker's exact code archive.

stage SOURCE_ID ... starts a CPU standby. Check READY in its log before retiring
the named CPU controllers. It cannot dispatch until all sources have stopped.
"""
import base64
import hashlib
import json
import os
import re
import sys
import time
import zlib

import gpu_queue as q

# The standby consumes prepared specs, so it needs no suite definitions or model files.
FILES = ("scripts/gpu_queue.py", "scripts/consolidate_queue.py", "scripts/live_queue.py")
# Writes them, with the same layout, to the current directory.
BOOTSTRAP = ("import base64,json,os,zlib,pathlib; "
             "[(p.parent.mkdir(parents=True, exist_ok=True), p.write_text(t)) for p, t in ((pathlib.Path(k), v) for k, v in "
             "json.loads(zlib.decompress(base64.b64decode(os.environ['CONTROLLER_FILES']))).items())]")


# API rows (inference-provider jobs) run on a CPU orchestrator: the live queue holds such specs since 2026-12-24.
CPU_WORKERS = ("cpu-basic", "cpu-upgrade")


def pack(data):
    return base64.b64encode(zlib.compress(data, 9)).decode()


def unpack(encoded):
    return json.loads(zlib.decompress(base64.b64decode(encoded)))


def merge(sources):
    queues, archives, names = {}, {}, set()
    for job in sources:
        env = job.environment
        if job.flavor != "cpu-basic" or (job.labels or {}).get("gpu-queue-controller") != "1":
            raise ValueError(f"{job.id} is not a CPU queue controller")
        if (env["H200_CAP"], env["RTX_CAP"], env.get("MAX_TRIES", "3")) != ("50", "15", "3"):
            raise ValueError(f"Different limits on {job.id}")
        code = {k: v for k, v in env.items() if k.startswith("CODE_B64_")}
        if not code or set(code) != {f"CODE_B64_{i}" for i in range(len(code))}:
            raise ValueError(f"Missing archive on {job.id}")
        for suite, specs in unpack(env["QUEUE_B64"]).items():
            for spec in specs:
                key = spec["labels"]["queue"]
                name = spec["env"]["JOB_NAME"]
                if key in archives or name in names:
                    raise ValueError(f"Duplicate queue key or result name: {key}, {name}")
                if (spec["namespace"] != q.NS or spec["secrets"] != ["HF_TOKEN"]
                        or not spec["env"]["TRACES_REPO"].startswith("OpenEvals/")
                        or not (q.gpus(spec["flavor"])[0] or spec["flavor"] in CPU_WORKERS)
                        or code.keys() & spec["env"].keys()):
                    raise ValueError(f"Unsupported worker: {key}")
                queues.setdefault(suite, []).append(spec)
                archives[key] = code
                names.add(name)
    if not archives:
        raise ValueError("Empty queue")
    return queues, archives


def digest(queues, archives):
    h = hashlib.sha256(json.dumps(queues, sort_keys=True).encode())
    hashes = {}
    for key, code in sorted(archives.items()):
        if id(code) not in hashes:
            hashes[id(code)] = hashlib.sha256(json.dumps(code, sort_keys=True).encode()).digest()
        h.update(key.encode())
        h.update(hashes[id(code)])
    return h.hexdigest()


def read_sources(api, ids):
    return [api.inspect_job(namespace=q.NS, job_id=i) for i in ids]


def stage(api, ids, recover=False):
    if not ids or len(ids) != len(set(ids)) or q.controllers(api) != (set() if recover else set(ids)):
        raise ValueError("Supply the exact set of active source controller IDs")
    queues, archives = merge(read_sources(api, ids))
    # Three worker archives exceed the Jobs request limit. The standby retrieves
    # them once from immutable job metadata and verifies them before handoff.
    env = {"QUEUE_B64": pack(json.dumps(queues).encode()), "SOURCES": " ".join(ids),
           "DIGEST": digest(queues, archives), "CYCLE": "60", "H200_CAP": "50", "RTX_CAP": "15"}
    from scripts.live_queue import controller_env
    env.update(controller_env())
    files = FILES
    if os.environ.get("AUTO_RERUN") == "1":  # rerun crashed tasks (scripts/auto_rerun.py)
        from scripts import auto_rerun
        files += auto_rerun.FILES
        env.update({k: os.environ[k] for k in ("AUTO_RERUN", "AUTO_RERUN_ROUNDS") if os.environ.get(k)})
        env["AUTO_RERUN_SKIP"] = auto_rerun.Skip.from_queue_suites().pack()  # safeguard (b): the off/held list
    env["CONTROLLER_FILES"] = pack(json.dumps({f: (q.ROOT / f).read_text() for f in files}).encode())
    if max(map(len, env.values())) > 120000 or len(json.dumps(env)) > 240000:
        raise ValueError("Queue exceeds HF Jobs payload limits")
    job = api.run_job(namespace=q.NS, image="python:3.12", flavor="cpu-basic", timeout="72h",
                      command=["bash", "-ec", f'mkdir -p /code && cd /code && pip -q install huggingface_hub cryptography && python -c "{BOOTSTRAP}" '
                               '&& python -u scripts/consolidate_queue.py serve'],
                      env=env, secrets={"HF_TOKEN": os.environ["HF_TOKEN"]},
                      labels={"gpu-queue-controller": "1", "queue-suites": "consolidated"})
    print(job.id, len(archives), env["DIGEST"])


def restore(api):
    ids = os.environ["SOURCES"].split()
    queues, archives = merge(read_sources(api, ids))
    if queues != unpack(os.environ["QUEUE_B64"]) or digest(queues, archives) != os.environ["DIGEST"]:
        raise ValueError("Source manifests or worker archives changed")
    specs = [s for rows in queues.values() for s in rows]
    for s in specs:
        s["env"].update(archives[s["labels"]["queue"]])
    return specs


def serve(api):
    specs, planner = restore(api), q.rerun_planner(api)
    me = os.environ["HF_JOB_ID"]
    sources = os.environ["SOURCES"].split()
    rt = q.runtime()
    q.cycle(api, specs, dry=True, planner=planner, rt=rt)
    q.say("READY", len(specs), os.environ["DIGEST"])
    while True:
        try:
            if all(j.status.stage in ("COMPLETED", "CANCELED", "ERROR") for j in read_sources(api, sources)):
                break
        except Exception as exc:
            q.say("Could not verify retirement", type(exc).__name__)
        time.sleep(5)
    # Allow for an in-flight submission at retirement. Rebuild all history after this barrier.
    time.sleep(15)
    for source in sources:
        while True:
            try:
                for line in api.fetch_job_logs(namespace=q.NS, job_id=source):
                    match = re.search(r"over the cap, cancelled our launch .* ([0-9a-f]{24})\s*$", line)
                    if match:
                        q.YIELDED.add(match[1])
                break
            except Exception as exc:
                q.say("Retrying source log read", source, type(exc).__name__)
                time.sleep(10)
    q.say("Sources retired. Ignoring", len(q.YIELDED), "capacity cancellations")
    while True:
        try:
            if q.controllers(api) != {me}:
                q.say("Waiting for exclusive controller ownership")
            elif not q.cycle(api, specs, planner=planner, rt=rt):
                q.say("queue done")
                return
        except Exception as exc:
            # No blind retry of a POST with an unknown outcome. Reconcile from Jobs first.
            q.say("Rechecking job history next cycle after", type(exc).__name__)
        time.sleep(q.CYCLE)


if __name__ == "__main__":
    if sys.argv[1:] == ["serve"]:
        serve(q._api())
    elif sys.argv[1:2] in (["stage"], ["recover"]):
        stage(q._api(), sys.argv[2:], recover=sys.argv[1] == "recover")
    else:
        sys.exit(__doc__)
