"""Push finished trials to the traces dataset while a Harbor job runs.

For every trial whose result.json has ``finished_at`` set, this uploads its trace
(traces/<job>/<trial>.jsonl) and rewrites results/<job>.json, a per-task summary of
rewards and errors. It prints one ``TRIAL ...`` line per finished trial and an
``ALERT ...`` line when trials fail, so problems show up in the job logs at once.

    python -m harbor_hf.live --job-dir jobs/<job> --repo <org>/<dataset> [--watch]

Only files belonging to this job (traces/<job>/..., results/<job>.json) are written;
the dataset must be private.
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import tempfile
import random
import time
from collections import defaultdict
from pathlib import Path

from huggingface_hub import CommitOperationAdd, HfApi

from harbor_hf.hub_retry import call_with_retry
from harbor_hf.trace_dataset import card_for, ensure_private_dataset
from harbor_hf.traces import convert_trial, read_result, trial_reward, write_trial


def _finished_results(job: Path) -> dict[str, dict]:
    finished = {}
    for path in sorted(job.glob("*/result.json")):
        result = read_result(path.parent)
        if result.get("finished_at"):
            finished[path.parent.name] = result
    return finished


def summarize(job: Path, *, finished: dict[str, dict] | None = None) -> dict:
    if finished is None:
        finished = _finished_results(job)
    tasks: dict[str, dict] = defaultdict(lambda: {"rewards": [], "errors": []})
    for name, res in finished.items():
        task = name.split("__")[0]
        reward = trial_reward(res)
        if reward is not None:
            tasks[task]["rewards"].append(reward)
            if exc := (res.get("exception_info") or {}).get("exception_type"):
                # Graded all the same (e.g. AgentTimeoutError, or the agent CLI exited on an API error): the
                # reward counts, the exception is kept so such trials can be found without the archives.
                tasks[task].setdefault("graded_errors", []).append(
                    {"trial": name, "error": exc, "reward": reward})
        else:
            info = res.get("exception_info") or {}
            tasks[task]["errors"].append({
                "trial": name,
                "error": info.get("exception_type") or "no reward",
                "message": (info.get("exception_message") or "")[-1500:],
            })
    for t in tasks.values():
        t["mean"] = round(statistics.mean(t["rewards"]), 4) if t["rewards"] else None
    rewards = [r for t in tasks.values() for r in t["rewards"]]
    # The exact weights served (scripts/gguf_revision.py, written by scripts/serve_llama.sh), if any.
    model_revision = None
    if os.environ.get("MODEL_REVISION_FILE"):
        try:
            model_revision = json.loads(Path(os.environ["MODEL_REVISION_FILE"]).read_text())
        except (OSError, ValueError):
            pass
    return {
        "job": job.name,
        "updated": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "n_finished": len(finished),
        "n_scored": len(rewards),
        "n_errored": sum(len(t["errors"]) for t in tasks.values()),
        "mean_reward": round(statistics.mean(rewards), 4) if rewards else None,
        "tasks": dict(sorted(tasks.items())),
        **({"model_revision": model_revision} if model_revision else {}),
        # Pi's output cap per model call, where the run set one (TB 4.1 from 2027-01-01: 131072, fitted to the row's
        # per-slot context by scripts/queue_build.py); runs without the field used Pi's default, 32768.
        **({"pi_max_tokens": int(os.environ["PI_MAX_TOKENS"])} if os.environ.get("PI_MAX_TOKENS") else {}),
    }


def sync(api: HfApi, repo: str, job: Path, done: set[str], watch: bool = True) -> set[str]:
    """Upload traces of newly finished trials (all finished ones if done is empty)."""
    # Use one snapshot so a trial finishing during upload waits for the next sync.
    finished = _finished_results(job)
    new = sorted(finished.keys() - done)
    if not new:
        return done
    summary = summarize(job, finished=finished)
    with tempfile.TemporaryDirectory() as tmp:
        ops = []
        for name in new:
            trial = job / name
            if (trial / "agent" / "trajectory.json").exists():
                local = write_trial(convert_trial(trial, result=finished[name]), Path(tmp) / f"{name}.jsonl")
                ops.append(CommitOperationAdd(f"traces/{job.name}/{name}.jsonl", str(local)))
        summary_path = Path(tmp) / "summary.json"
        summary_path.write_text(json.dumps(summary, indent=2))
        ops.append(CommitOperationAdd(f"results/{job.name}.json", str(summary_path)))
        # The watcher retries on its next round; the final (non-watch) sync must not lose the results to a 429.
        retry = (lambda fn, what: fn()) if watch else (lambda fn, what: call_with_retry(fn, what=what))
        if not retry(lambda: api.file_exists(repo, "README.md", repo_type="dataset"), "README check"):
            ops.append(CommitOperationAdd("README.md", str(card_for(repo))))
        retry(lambda: api.create_commit(repo, repo_type="dataset", operations=ops,
                                        commit_message=f"{job.name}: {summary['n_finished']} trial(s) finished"),
              "final sync commit")
    for name in new:
        res = finished[name]
        info = res.get("exception_info") or {}
        exc = info.get("exception_type")
        msg = " ".join((info.get("exception_message") or "").split())[:300]
        print(f"TRIAL {name} reward={trial_reward(res)} error={exc}" + (f" msg={msg}" if msg else ""),
              flush=True)
    s = summary
    print(f"PROGRESS finished={s['n_finished']} scored={s['n_scored']} errored={s['n_errored']} "
          f"mean={s['mean_reward']}", flush=True)
    if s["n_errored"] and (s["n_scored"] == 0 or s["n_errored"] >= 3):
        print(f"ALERT {s['n_errored']} trial(s) without a reward; see results/{job.name}.json",
              flush=True)
    return set(finished)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--job-dir", type=Path, required=True)
    ap.add_argument("--repo", required=True)
    ap.add_argument("--watch", action="store_true", help="keep syncing until killed")
    # Every Pi job commits its live traces to one shared dataset; at 60 s, ~25 TB jobs hit the Hub's per-repo
    # commit limit (429s from 2026-12-25 14:45) and starved the final uploads. 15 min, plus backoff on failure.
    ap.add_argument("--interval", type=int, default=int(os.environ.get("LIVE_UPLOAD_INTERVAL", 900)))
    args = ap.parse_args()
    api = HfApi()
    call_with_retry(lambda: ensure_private_dataset(api, args.repo), what="visibility check")
    done: set[str] = set()
    wait = args.interval
    while True:
        try:
            if args.job_dir.exists():
                done = sync(api, args.repo, args.job_dir.resolve(), done, watch=args.watch)
            wait = args.interval
        except Exception as exc:  # retried on the next round, backing off up to an hour
            print(f"live upload failed (will retry): {exc}", flush=True)
            if not args.watch:
                raise
            wait = min(2 * wait, 3600)
        if not args.watch:
            return
        time.sleep(wait * random.uniform(0.8, 1.2))


if __name__ == "__main__":
    main()
