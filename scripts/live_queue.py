"""Runtime state owned by a single controller. No Hub writes."""
import base64
import json
import os
import re
import time
from pathlib import Path
from types import SimpleNamespace


def attempt(job):
    # Job environments can contain the entire worker archive. Never retain them in history.
    return SimpleNamespace(id=job.id, labels=job.labels, status=job.status, created_at=job.created_at)


class History:
    """Reconcile benchmark histories periodically, active jobs every cycle."""

    def __init__(self, clock=time.monotonic):
        self.clock = clock
        self.until = 0
        self.jobs = {}
        self.submitted = set()
        self.keys = None

    def snapshot(self, api, specs, q):
        keys = frozenset(s["labels"]["queue"] for s in specs)
        now = self.clock()
        jobs = self.jobs.copy()
        rebuild = self.keys != keys or now >= self.until
        if rebuild:
            _, history = q.snapshot(api, specs, count=False)
            jobs.update((j.id, attempt(j)) for group in history.values() for j in group)
        active = list(api.list_jobs(namespace=q.NS, status=q.ACTIVE))
        live = {j.id: attempt(j) for j in active if (j.labels or {}).get("queue")}
        missing = self.submitted | {i for i, j in jobs.items() if j.status.stage in q.ACTIVE}
        for jid in missing - live.keys():
            # A missing listing is not proof of completion (or even visibility).
            job = api.inspect_job(namespace=q.NS, job_id=jid)
            if job.status.stage in q.ACTIVE or not (job.labels or {}).get("queue"):
                raise RuntimeError("Waiting for consistent active job listing")
            jobs[jid] = attempt(job)
        jobs.update(live)
        grouped = {}
        for j in jobs.values():
            grouped.setdefault(j.labels["queue"], []).append(j)
        self.jobs, self.keys = jobs, keys
        self.submitted.clear()
        if rebuild:
            self.until = now + 900
        return q.gpu_counts(active), grouped


def payload(channel, spec):
    return json.dumps([channel, spec], sort_keys=True, separators=(",", ":")).encode()


def apply(base, config, channel, public_key, q):
    """Only signed new jobs can receive the worker token. The code comes from the immutable base."""
    if not isinstance(config, dict) or config.keys() - {"add", "priority"}:
        raise ValueError("Invalid live queue fields")
    if any(not isinstance(value, dict) for value in config.values()):
        raise ValueError("Expected objects for additions and priorities")
    specs = list(base)
    keys = {s["labels"]["queue"] for s in base}
    names = {s["env"]["JOB_NAME"] for s in base}
    archives = {s["env"].get("GIT_REF"): {k: v for k, v in s["env"].items() if k.startswith("CODE_B64_")}
                for s in base}
    for key, entry in config.get("add", {}).items():
        from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey
        spec = entry["spec"]
        Ed25519PublicKey.from_public_bytes(bytes.fromhex(public_key)).verify(
            base64.b64decode(entry["signature"], validate=True), payload(channel, spec))
        env, labels = spec["env"], spec["labels"]
        name, ref = env["JOB_NAME"], env["GIT_REF"]
        kind, n = q.gpus(spec["flavor"])
        supported = (kind and 1 <= n <= q.CAPS[kind]) or (spec["flavor"] == "cpu-basic" and env.get("PROVIDER"))
        if (key in keys or name in names or key != labels["queue"] or "__" not in key
                or any(re.search(r"-auto\d+$", x) for x in (key, name))
                or not labels.get("harbor-orchestrator") or labels.get("project") == "farm"
                or "gpu-queue-controller" in labels or spec.get("off")
                or not supported or spec["namespace"] != q.NS
                or spec["secrets"] != ["HF_TOKEN"] or not env["TRACES_REPO"].startswith("OpenEvals/")
                or not re.fullmatch("[a-f0-9]{40}", ref) or not archives.get(ref)
                or any(k.startswith("CODE_B64_") or k == "HF_TOKEN" for k in env)):
            raise ValueError(f"Duplicate or unsupported addition: {key}")
        specs.append(dict(spec, env={**env, **archives[ref]}))
        keys.add(key)
        names.add(name)
    priorities = config.get("priority", {})
    if priorities.keys() - keys or not all(type(v) is bool for v in priorities.values()):
        raise ValueError("Unknown queue key or invalid priority")
    return [dict(s, priority=priorities[k]) if (k := s["labels"]["queue"]) in priorities else s for s in specs]


def read(api, repo, sha, channel):
    from huggingface_hub.errors import RemoteEntryNotFoundError
    try:
        path = api.hf_hub_download(repo, f"queues/{channel}.json", repo_type="dataset", revision=sha)
    except RemoteEntryNotFoundError:
        return {}
    return json.loads(Path(path).read_text())


class Runtime:
    def __init__(self, channel, public_key):
        self.channel, self.public_key = channel, public_key
        self.history = History()
        self.sha = self.ack = None

    def resolve(self, api, base, sha, q):
        if sha != self.sha:
            config = read(api, q.STOP_REPO, sha, self.channel)
            self.specs = apply(base, config, self.channel, self.public_key, q)
            self.sha = sha
        return self.specs


def controller_env():
    env = {k: os.environ[k] for k in ("QUEUE_PUBLIC_KEY", "QUEUE_CHANNEL") if os.getenv(k)}
    if "QUEUE_PUBLIC_KEY" in env and not re.fullmatch("[0-9a-f]{64}", env["QUEUE_PUBLIC_KEY"]):
        raise ValueError("Expected hex Ed25519 public key")
    if "QUEUE_CHANNEL" in env and not re.fullmatch("[a-zA-Z0-9_-]+", env["QUEUE_CHANNEL"]):
        raise ValueError("Invalid channel")
    env["QUEUE_CONTROL_VERSION"] = "1"
    env["STOP_LIST_REPO"] = os.getenv("STOP_LIST_REPO", "OpenEvals/eval-queue-control")
    return env
