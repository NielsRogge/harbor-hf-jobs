"""Re-run only the verifier for trials whose grading failed, from saved artifacts.

The agent phase is not repeated: each trial is rebuilt from its config.json, its saved
artifacts (e.g. submission.zip) are graded by Harbor's own separate-verifier code, and
the trial's result.json is updated with the new verifier result.

    python -m harbor_hf.regrade --job-dir jobs/<job> [--error-type SandboxError] [-n 8]

Only trials whose result.json has the given exception type and no reward are regraded.
"""

from __future__ import annotations

import argparse
import asyncio
import json
from pathlib import Path

from harbor.models.trial.config import TrialConfig
from harbor.models.trial.result import TrialResult
from harbor.trial.trial import Trial


def _needs_regrade(trial_dir: Path, error_type: str) -> bool:
    res = json.loads((trial_dir / "result.json").read_text())
    exc = (res.get("exception_info") or {}).get("exception_type")
    rewards = (res.get("verifier_result") or {}).get("rewards")
    return exc == error_type and not rewards


async def regrade_trial(trial_dir: Path) -> TrialResult:
    cfg = json.loads((trial_dir / "config.json").read_text())
    cfg["trials_dir"] = str(trial_dir.parent)
    trial = await Trial.create(TrialConfig.model_validate(cfg))
    result = TrialResult.model_validate_json((trial_dir / "result.json").read_text())
    previous = result.exception_info
    result.exception_info = None
    trial._result = result
    try:
        await trial._run_verifier()
    except BaseException as exc:
        result.exception_info = previous
        raise RuntimeError(f"{trial_dir.name}: regrade failed: {exc}") from exc
    finally:
        trial._close_logger_handler()
    (trial_dir / "result.json").write_text(result.model_dump_json(indent=4))
    return result


async def main_async(job_dir: Path, error_type: str, concurrency: int) -> None:
    trials = sorted(
        p.parent for p in job_dir.glob("*/result.json") if _needs_regrade(p.parent, error_type)
    )
    print(f"Regrading {len(trials)} trial(s) in {job_dir.name}")
    sem = asyncio.Semaphore(concurrency)

    async def one(t: Path):
        async with sem:
            try:
                r = await regrade_trial(t)
                reward = (r.verifier_result.rewards or {}).get("reward") if r.verifier_result else None
                print(f"  {t.name}: reward={reward}", flush=True)
                return t.name, reward
            except Exception as exc:
                print(f"  {exc}", flush=True)
                return t.name, None

    results = await asyncio.gather(*(one(t) for t in trials))
    ok = [r for _, r in results if r is not None]
    print(f"Regraded {len(ok)}/{len(results)}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--job-dir", type=Path, required=True)
    ap.add_argument("--error-type", default="SandboxError")
    ap.add_argument("-n", "--concurrency", type=int, default=8)
    ap.add_argument("--only", help="regrade just this trial name (for testing)")
    args = ap.parse_args()
    if args.only:
        r = asyncio.run(regrade_trial(args.job_dir / args.only))
        print(args.only, r.verifier_result.rewards if r.verifier_result else None)
        return
    asyncio.run(main_async(args.job_dir.resolve(), args.error_type, args.concurrency))


if __name__ == "__main__":
    main()
