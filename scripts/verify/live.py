"""Read-only access to the live state: HF Jobs (list, env, logs), the model servers' /metrics and /health through the
jobs proxy, the controller's packed queue, the Space's index.json / tb21.json, and git. Nothing here launches, cancels,
uploads or edits anything.
"""
from __future__ import annotations

import base64
import concurrent.futures as cf
import threading
import time
import json
import os
import re
import subprocess
import urllib.request
import zlib
from datetime import datetime, timezone
from pathlib import Path

from scripts.verify import rules as R

ROOT = Path(__file__).resolve().parents[2]


def token() -> str | None:
    if os.environ.get("HF_TOKEN"):
        return os.environ["HF_TOKEN"]
    from huggingface_hub import get_token
    return get_token()


def api():
    from huggingface_hub import HfApi
    return HfApi(token=token())


def _job_dict(j) -> dict:
    st = getattr(j, "status", None)
    return {"id": j.id, "stage": str(getattr(st, "stage", "")), "message": getattr(st, "message", None) or "",
            "flavor": j.flavor, "labels": dict(j.labels or {}), "env": dict(getattr(j, "environment", None) or {}),
            "created": j.created_at, "started": getattr(j, "started_at", None), "finished": getattr(j, "finished_at", None),
            "image": getattr(j, "docker_image", None), "urls": list(getattr(st, "expose_urls", None) or []),
            "timeout": getattr(j, "timeout", None)}


def active_jobs(a) -> list[dict]:
    """RUNNING + SCHEDULING jobs of the namespace, all of them (= `hf jobs ps --namespace huggingface --limit 0`)."""
    return [_job_dict(j) for j in a.list_jobs(namespace=R.NS, status=["RUNNING", "SCHEDULING"])]


def jobs_with_label(a, **labels) -> list[dict]:
    return [_job_dict(j) for j in a.list_jobs(namespace=R.NS, labels=labels)]


def ended_jobs(a, statuses=("ERROR",), since=None) -> list[dict]:
    """Ended jobs, newest first. The listing is paged lazily and newest first, so `since` stops it early (the full
    COMPLETED history is tens of thousands of jobs, mostly sandboxes)."""
    out = []
    for j in a.list_jobs(namespace=R.NS, status=list(statuses), timeout=60):
        if since is not None and j.created_at and j.created_at < since:
            break
        out.append(_job_dict(j))
    return out


def log_lines(a, job_id: str, timed: bool = True) -> list[str]:
    """The job's log; with timed=True each line starts with its ISO timestamp (the SSE stream), else plain lines."""
    if timed:
        try:
            return [f"{ev.get('timestamp', '')} {ev['data']}" for ev in a._fetch_running_job_sse(
                job_id=job_id, route="logs", timeout=10, skip_previous_events_on_retry=True, follow=False,
                namespace=R.NS, token=None, params=None)]
        except Exception:  # private API: fall back to plain lines (idle windows then can't be judged)
            pass
    return list(a.fetch_job_logs(job_id=job_id, namespace=R.NS))


def tail_lines(a, job_id: str, n: int = 300) -> list[str]:
    return list(a.fetch_job_logs(job_id=job_id, namespace=R.NS, tail=n))


def many_logs(a, ids, workers: int = 12, deadline_s: float = 240) -> dict[str, list[str] | Exception]:
    """Logs of many jobs in parallel. A log stream that hangs (Jobs API trouble) is given up after `deadline_s` overall
    and reported as a TimeoutError for that job; its worker thread is a daemon and doesn't block exit."""
    out: dict = {}

    def one(i):
        try:
            out[i] = log_lines(a, i)
        except Exception as e:  # noqa: BLE001 - reported per job
            out[i] = e

    pending = list(ids)
    running: list[threading.Thread] = []
    end = time.monotonic() + deadline_s
    while pending or running:
        running = [t for t in running if t.is_alive()]
        while pending and len(running) < workers:
            t = threading.Thread(target=one, args=(pending.pop(0),), daemon=True)
            t.start()
            running.append(t)
        if time.monotonic() > end:
            break
        time.sleep(0.2)
    for i in ids:
        out.setdefault(i, TimeoutError(f"log not read within {deadline_s:.0f} s"))
    return dict(out)


def probe(job: dict, path: str, timeout: int = 15) -> tuple[bool | None, str]:
    """GET <job's exposed URL><path> through the jobs proxy with the HF token. (ok, body); ok None: no exposed URL."""
    urls = job.get("urls") or []
    if not urls:
        return None, "no exposed URL"
    req = urllib.request.Request(urls[0].rstrip("/") + path, headers={"Authorization": f"Bearer {token()}"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.status == 200, r.read(200_000).decode("utf-8", "replace")
    except Exception as e:  # noqa: BLE001
        return False, f"{type(e).__name__}: {e}"[:200]


def busy_from_metrics(body: str) -> int | None:
    for pat in (r"^llamacpp:requests_processing\s+([\d.]+)", r"^cuckoo:requests_processing\s+([\d.]+)",
                r"^vllm:num_requests_running\{[^}]*\}\s+([\d.]+)",
                r"^vllm:num_requests_running\s+([\d.]+)"):
        vals = [float(x) for x in re.findall(pat, body, re.M)]
        if vals:
            return int(round(sum(vals)))
    return None


def probe_server(job: dict) -> tuple[bool | None, int | None, str]:
    """(serving, requests in flight, note): fermion via /health (no metrics), llama.cpp / vLLM via /metrics."""
    env = job.get("env") or {}
    if env.get("FERMION_MODEL") or "fermion" in str(env.get("ENTRY", "")):
        ok, body = probe(job, "/health")
        if ok:
            try:
                h = json.loads(body)
                return h.get("status") == "ok", None, f"/health status={h.get('status')} version={h.get('version')}"
            except ValueError:
                return False, None, "/health not JSON"
        return ok, None, body[:120]
    ok, body = probe(job, "/metrics")
    if not ok:
        return ok, None, body[:120]
    return True, busy_from_metrics(body), "/metrics ok"


def controller_queue(env: dict) -> dict[str, list[dict]]:
    return json.loads(zlib.decompress(base64.b64decode(env["QUEUE_B64"])))


def spec_states(a, specs: list[dict]) -> dict[str, str]:
    """gpu_queue.state_of for each spec (pending / live / completed / timeout / canceled / off ...), from the job history."""
    import sys
    sys.path.insert(0, str(ROOT / "scripts"))
    from scripts import gpu_queue as q
    _, by_queue = q.snapshot(a, specs)
    return {s["labels"]["queue"]: q.state_of(s, by_queue) for s in specs}


def space_json(name: str, revision: str | None = None) -> dict:
    from huggingface_hub import hf_hub_download
    return json.loads(Path(hf_hub_download(R.SPACE, name, repo_type="space", revision=revision, token=token())).read_text())


def space_sha() -> str:
    from huggingface_hub import HfApi
    return HfApi(token=token()).space_info(R.SPACE).sha


def repo_private(a, repo: str) -> bool | None:
    try:
        return bool(a.repo_info(repo, repo_type="dataset").private)
    except Exception:  # noqa: BLE001
        return None


def git(*args: str) -> tuple[int, str]:
    p = subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True)
    return p.returncode, (p.stdout or p.stderr).strip()


def ref_status(ref: str, branch: str = R.WORK_BRANCH) -> tuple[str, str]:
    """('ok'|'other-branch'|'unpushed'|'unknown', detail) for a job's GIT_REF against origin/<branch>."""
    if git("cat-file", "-e", f"{ref}^{{commit}}")[0] != 0:
        return "unknown", "commit not in the local clone (git fetch?)"
    if git("merge-base", "--is-ancestor", ref, f"origin/{branch}")[0] == 0:
        return "ok", f"on origin/{branch}"
    rc, out = git("branch", "-r", "--contains", ref)
    if rc == 0 and out:
        return "other-branch", "on " + ", ".join(x.strip() for x in out.splitlines()[:3])
    return "unpushed", "on no origin branch"


def file_at(ref: str, path: str) -> str | None:
    rc, out = git("show", f"{ref}:{path}")
    return out if rc == 0 else None


def now() -> datetime:
    return datetime.now(timezone.utc)
