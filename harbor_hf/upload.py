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
from pathlib import Path

from huggingface_hub import CommitOperationAdd, HfApi

from harbor_hf.traces import convert_trial, write_trial


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--job-dir", type=Path, required=True)
    ap.add_argument("--repo", required=True)
    args = ap.parse_args()
    job = args.job_dir.resolve()
    api = HfApi()

    if api.repo_exists(args.repo, repo_type="dataset"):
        if not api.repo_info(args.repo, repo_type="dataset").private:
            raise SystemExit(f"{args.repo} is public; refusing to upload benchmark traces.")
    else:
        api.create_repo(args.repo, repo_type="dataset", private=True)
        print(f"Created private dataset {args.repo}")

    existing = set(api.list_repo_files(args.repo, repo_type="dataset"))
    trials = sorted(p.parent.parent for p in job.glob("*/agent/trajectory.json"))
    with tempfile.TemporaryDirectory() as tmp:
        ops = []
        for trial in trials:
            local = write_trial(convert_trial(trial), Path(tmp) / f"{trial.name}.jsonl")
            ops.append(CommitOperationAdd(f"traces/{job.name}/{trial.name}.jsonl", str(local)))
        archive = Path(tmp) / f"{job.name}.tar.gz"
        with tarfile.open(archive, "w:gz") as tar:
            tar.add(job, arcname=job.name)
        ops.append(CommitOperationAdd(f"runs/{job.name}.tar.gz", str(archive)))
        if "README.md" not in existing:
            # Card with the viewer config (traces/**/*.jsonl) and agent-traces tag.
            card = Path(__file__).with_name("dataset_card.md")
            ops.append(CommitOperationAdd("README.md", str(card)))

        clashes = [op.path_in_repo for op in ops if op.path_in_repo in existing]
        if clashes:
            raise SystemExit(f"Refusing to overwrite existing files in {args.repo}: {clashes}")
        info = api.create_commit(
            args.repo, repo_type="dataset", operations=ops,
            commit_message=f"Add traces and run archive for {job.name}",
        )
    print(f"Uploaded {len(trials)} trace(s) + run archive: {info.commit_url}")


if __name__ == "__main__":
    main()
