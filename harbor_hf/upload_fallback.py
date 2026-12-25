"""Deferred final uploads: park a finished job's dir when its traces dataset keeps refusing commits.

A job whose trials have all finished but whose final upload kept hitting Hub 429s used to end in ERROR, and the GPU
queue then relaunched it from scratch (2026-12-25: rep3-tb21-pi-q38fn-q4 reran all 88 tasks). harbor_hf.run now
retries the final upload for hours and, if the traces dataset still refuses, archives the job dir here and exits 0:

    deferred/<traces org>/<traces dataset>/<job>-<UTC time>.tar.gz   in OpenEvals/harbor-upload-fallback (private)

Push parked archives into their traces datasets later (final live sync + harbor_hf.upload, as the job would have
done); each pushed archive moves to pushed/...:

    python -m harbor_hf.upload_fallback push [--dry-run]
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import tarfile
import tempfile
import time
from pathlib import Path

from huggingface_hub import CommitOperationCopy, CommitOperationDelete, HfApi

from harbor_hf.hub_retry import call_with_retry
from harbor_hf.trace_dataset import ensure_private_dataset

DEFAULT_REPO = "OpenEvals/harbor-upload-fallback"


def fallback_repo() -> str:
    repo = os.environ.get("UPLOAD_FALLBACK_REPO") or DEFAULT_REPO
    if not repo.startswith("OpenEvals/"):
        raise SystemExit(f"Upload fallback repo must be under OpenEvals/: {repo}")
    return repo


def deferred_path(traces_repo: str, job: str, stamp: str) -> str:
    return f"deferred/{traces_repo}/{job}-{stamp}.tar.gz"


def parse_deferred(path: str) -> tuple[str, str]:
    """deferred/<org>/<dataset>/<job>-<stamp>.tar.gz -> (traces repo, job)."""
    parts = path.split("/")
    if len(parts) != 4 or parts[0] != "deferred" or not parts[3].endswith(".tar.gz"):
        raise ValueError(path)
    job = parts[3].removesuffix(".tar.gz").rsplit("-", 1)[0]
    return f"{parts[1]}/{parts[2]}", job


def defer(job_dir: Path, traces_repo: str, api: HfApi | None = None) -> str:
    """Upload job_dir as a tar.gz to the private fallback dataset; returns '<repo>/<path>'."""
    api = api or HfApi()
    repo = fallback_repo()
    job_dir = Path(job_dir).resolve()
    path = deferred_path(traces_repo, job_dir.name, time.strftime("%Y%m%dT%H%M%SZ", time.gmtime()))
    call_with_retry(lambda: ensure_private_dataset(api, repo), what="fallback visibility check")
    with tempfile.TemporaryDirectory() as tmp:
        archive = Path(tmp) / "job.tar.gz"
        with tarfile.open(archive, "w:gz") as tar:
            tar.add(job_dir, arcname=job_dir.name)
        call_with_retry(lambda: api.upload_file(path_or_fileobj=str(archive), path_in_repo=path, repo_id=repo,
                                                repo_type="dataset",
                                                commit_message=f"Defer final upload of {job_dir.name}"),
                        what="fallback upload")
    return f"{repo}/{path}"


def push(dry_run: bool = False, api: HfApi | None = None, run=subprocess.run) -> int:
    api = api or HfApi()
    repo = fallback_repo()
    files = sorted(f for f in api.list_repo_files(repo, repo_type="dataset") if f.startswith("deferred/"))
    failed = 0
    for path in files:
        traces_repo, job = parse_deferred(path)
        print(f"{path} -> {traces_repo} ({job})")
        if not traces_repo.startswith("OpenEvals/"):
            print(f"  skipped: traces repo is not under OpenEvals/")
            failed += 1
            continue
        if dry_run:
            continue
        with tempfile.TemporaryDirectory() as tmp:
            local = api.hf_hub_download(repo, path, repo_type="dataset", local_dir=tmp)
            out = Path(tmp) / "x"
            with tarfile.open(local) as tar:
                tar.extractall(out, filter="data")
            job_dir = out / job
            ok = all(run([sys.executable, "-m", mod, "--job-dir", str(job_dir), "--repo", traces_repo, *extra]).returncode == 0
                     for mod, extra in (("harbor_hf.live", []), ("harbor_hf.upload", ["--replace-traces"])))
        if not ok:
            print(f"  push failed; left in {path}")
            failed += 1
            continue
        done = "pushed/" + path.removeprefix("deferred/")
        call_with_retry(lambda: api.create_commit(repo, repo_type="dataset", commit_message=f"Pushed {job}",
                                                  operations=[CommitOperationCopy(path, done),
                                                              CommitOperationDelete(path)]),
                        what="fallback move")
        print(f"  pushed; archive moved to {done}")
    return 1 if failed else 0


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["push"])
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    sys.exit(push(dry_run=a.dry_run))


if __name__ == "__main__":
    main()
