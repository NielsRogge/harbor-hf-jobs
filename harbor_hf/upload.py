"""Upload a Harbor job's traces (+ an archive of the raw job dir) to a private HF dataset.

Strictly additive: the dataset is created private if it does not exist, an existing
dataset must already be private, and the upload fails rather than replace any file.

    python -m harbor_hf.upload --job-dir jobs/<job> --repo <org>/<dataset>

Layout in the dataset:
    traces/<job>/<trial>.jsonl   Session Trace Simple Format (Hub trace viewer)
    runs/<job>.tar.gz            the full Harbor job dir (results, logs, artifacts)
    README.md                    added once if missing: viewer config + agent-traces tag
"""

from __future__ import annotations

import argparse
import tarfile
import tempfile
import time
from pathlib import Path

from huggingface_hub import CommitOperationAdd, HfApi

from harbor_hf.hub_retry import call_with_retry
from harbor_hf.trace_dataset import card_for, ensure_private_dataset
from harbor_hf.traces import convert_trial, write_trial


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--job-dir", type=Path, required=True)
    ap.add_argument("--repo", required=True)
    ap.add_argument("--archive-suffix", default="",
                    help="e.g. __regraded: upload the archive as runs/<job><suffix>.tar.gz")
    ap.add_argument("--replace-traces", action="store_true",
                    help="allow overwriting this job's traces/<job>/*.jsonl (nothing else)")
    args = ap.parse_args()
    job = args.job_dir.resolve()
    api = HfApi()

    # Every Hub call retries through 429s/5xx (harbor_hf.hub_retry); 401/403/404 still fail at once.
    call_with_retry(lambda: ensure_private_dataset(api, args.repo), what="visibility check")
    existing = set(call_with_retry(lambda: api.list_repo_files(args.repo, repo_type="dataset"),
                                   what="file listing"))
    trials = sorted(p.parent.parent for p in job.glob("*/agent/trajectory.json"))
    with tempfile.TemporaryDirectory() as tmp:
        ops = []
        for trial in trials:
            local = write_trial(convert_trial(trial), Path(tmp) / f"{trial.name}.jsonl")
            ops.append(CommitOperationAdd(f"traces/{job.name}/{trial.name}.jsonl", str(local)))
        archive = Path(tmp) / f"{job.name}{args.archive_suffix}.tar.gz"
        with tarfile.open(archive, "w:gz") as tar:
            tar.add(job, arcname=job.name)
        ops.append(CommitOperationAdd(f"runs/{archive.name}", str(archive)))
        if "README.md" not in existing:
            # Card with the viewer config (traces/**/*.jsonl) and agent-traces tag.
            ops.append(CommitOperationAdd("README.md", str(card_for(args.repo))))

        replaceable = f"traces/{job.name}/" if args.replace_traces else None
        clashes = [
            op.path_in_repo for op in ops
            if op.path_in_repo in existing
            and not (replaceable and op.path_in_repo.startswith(replaceable))
        ]
        archive_path = f"runs/{archive.name}"
        if archive_path in clashes:
            # A relaunched job (e.g. after a Hub 429 failed its first try's final step) finds the earlier try's
            # archive: keep both, this one under a timestamped name, rather than fail the job after every trial
            # has finished (2026-12-22: three DeepSWE jobs relaunched until they ran out of tries this way).
            new = f"runs/{job.name}{args.archive_suffix}-{time.strftime('%Y%m%dT%H%M%S')}.tar.gz"
            for op in ops:
                if op.path_in_repo == archive_path:
                    op.path_in_repo = new
            clashes.remove(archive_path)
            print(f"{archive_path} exists (earlier try); adding this run's archive as {new}")
        if clashes:
            raise SystemExit(f"Refusing to overwrite existing files in {args.repo}: {clashes}")
        replaced = [op.path_in_repo for op in ops if op.path_in_repo in existing]
        verb = "Update" if replaced else "Add"
        info = call_with_retry(lambda: api.create_commit(
            args.repo, repo_type="dataset", operations=ops,
            commit_message=f"{verb} traces and add run archive for {job.name}{args.archive_suffix}",
        ), what="final upload commit")
    print(f"Uploaded {len(trials)} trace(s) ({len(replaced)} replaced) + "
          f"runs/{job.name}{args.archive_suffix}.tar.gz: {info.commit_url}")


if __name__ == "__main__":
    main()
