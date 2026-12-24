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
import statistics
import tempfile
import os
import time
from collections import defaultdict
from pathlib import Path

from huggingface_hub import CommitOperationAdd, HfApi

from harbor_hf.traces import convert_trial, write_trial

def card_for(repo: str) -> Path:
    """Dataset card added to a new traces repo: the benchmark profile's card (HF_TRACES_CARD, set
    by harbor_hf.run); otherwise LHTB repos get the LHTB card, others the PLE one."""
    if os.environ.get("HF_TRACES_CARD"):
        return Path(os.environ["HF_TRACES_CARD"])
    name = "dataset_card_lhtb.md" if "lhtb" in repo.lower() else "dataset_card.md"
    return Path(__file__).with_name(name)


def _trial_result(trial: Path) -> dict | None:
    try:
        res = json.loads((trial / "result.json").read_text())
    except (OSError, json.JSONDecodeError):
        return None
    return res if res.get("finished_at") else None


def _reward(res: dict) -> float | None:
    return ((res.get("verifier_result") or {}).get("rewards") or {}).get("reward")


def summarize(job: Path) -> dict:
    tasks: dict[str, dict] = defaultdict(lambda: {"rewards": [], "errors": []})
    n_finished = 0
    for trial in sorted(p.parent for p in job.glob("*/result.json")):
        res = _trial_result(trial)
        if res is None:
            continue
        n_finished += 1
        task = trial.name.split("__")[0]
        reward = _reward(res)
        if reward is not None:
            tasks[task]["rewards"].append(reward)
            if exc := (res.get("exception_info") or {}).get("exception_type"):
                # Graded all the same (e.g. AgentTimeoutError, or the agent CLI exited on an API error): the
                # reward counts, the exception is kept so such trials can be found without the archives.
                tasks[task].setdefault("graded_errors", []).append(
                    {"trial": trial.name, "error": exc, "reward": reward})
        else:
            info = res.get("exception_info") or {}
            tasks[task]["errors"].append({
                "trial": trial.name,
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
        "n_finished": n_finished,
        "n_scored": len(rewards),
        "n_errored": sum(len(t["errors"]) for t in tasks.values()),
        "mean_reward": round(statistics.mean(rewards), 4) if rewards else None,
        "tasks": dict(sorted(tasks.items())),
        **({"model_revision": model_revision} if model_revision else {}),
    }


def sync(api: HfApi, repo: str, job: Path, done: set[str]) -> set[str]:
    """Upload traces of newly finished trials (all finished ones if done is empty)."""
    finished = {t.name: t for t in (p.parent for p in job.glob("*/result.json"))
                if _trial_result(t) is not None}
    new = sorted(set(finished) - done)
    if not new:
        return done
    existing = set(api.list_repo_files(repo, repo_type="dataset"))
    summary = summarize(job)
    with tempfile.TemporaryDirectory() as tmp:
        ops = []
        for name in new:
            trial = finished[name]
            if (trial / "agent" / "trajectory.json").exists():
                local = write_trial(convert_trial(trial), Path(tmp) / f"{name}.jsonl")
                ops.append(CommitOperationAdd(f"traces/{job.name}/{name}.jsonl", str(local)))
        summary_path = Path(tmp) / "summary.json"
        summary_path.write_text(json.dumps(summary, indent=2))
        ops.append(CommitOperationAdd(f"results/{job.name}.json", str(summary_path)))
        if "README.md" not in existing:
            ops.append(CommitOperationAdd("README.md", str(card_for(repo))))
        api.create_commit(repo, repo_type="dataset", operations=ops,
                          commit_message=f"{job.name}: {summary['n_finished']} trial(s) finished")
    for name in new:
        res = _trial_result(finished[name])
        info = res.get("exception_info") or {}
        exc = info.get("exception_type")
        msg = " ".join((info.get("exception_message") or "").split())[:300]
        print(f"TRIAL {name} reward={_reward(res)} error={exc}" + (f" msg={msg}" if msg else ""),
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
    ap.add_argument("--interval", type=int, default=60)
    args = ap.parse_args()
    api = HfApi()
    if api.repo_exists(args.repo, repo_type="dataset"):
        if not api.repo_info(args.repo, repo_type="dataset").private:
            raise SystemExit(f"{args.repo} is public; refusing to upload benchmark traces.")
    else:
        api.create_repo(args.repo, repo_type="dataset", private=True)
    done: set[str] = set()
    while True:
        try:
            if args.job_dir.exists():
                done = sync(api, args.repo, args.job_dir.resolve(), done)
        except Exception as exc:  # retried on the next round
            print(f"live upload failed (will retry): {exc}", flush=True)
            if not args.watch:
                raise
        if not args.watch:
            return
        time.sleep(args.interval)


if __name__ == "__main__":
    main()
