"""Score an LHTB 2.0 run from Harbor job dirs (e.g. extracted runs/<job>.tar.gz archives).

    python -m harbor_hf.lhtb_score JOB_DIR [JOB_DIR ...] [--baseline scores.json] [--md out.md]

Each task takes the trial from the *last* listed job dir that has one with a reward (re-runs of
infrastructure failures go last); `--exclude-trial NAME` drops a specific trial (e.g. an
infra-killed one that was still graded); `--zero-trial NAME` keeps a trial but scores it 0 (e.g. a
contaminated trial that read the task's reference solution online). Task names come from each
trial's result.json.

Reports, like the LHTB 2.0 leaderboard: solved = reward >= 0.95 and mean reward (unscored = 0)
over 76 tasks (chess-mate excluded, see EXCLUDED; all 77 with --include-excluded), the original
45 and the 31 additions (30 reconstruction tasks `__NN` + genetic-convergence-testing); strict passes (reward = 1.0); model tokens/cost; and an optional
per-task comparison with a leaderboard submission's scores.json (e.g. the Hunyuan hy4 run in
IntelligenceLab/LHTB-leaderboard).
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

NEW_NON_RECON = {"genetic-convergence-testing"}
# Harbor Hub task dir name -> LHTB GitHub/leaderboard name (same task.toml name).
# Tasks the HF Jobs backend can't run faithfully, left out of every count: chess-mate needs its
# referee/opponent sidecar (docker-compose), which the backend doesn't start (--include-excluded
# restores them, e.g. for runs made before they were skipped).
EXCLUDED = {"chess-mate"}
ALIASES = {"rush-hour-campaign": "rush_hour_campaign", "snake-obstacle-campaign": "snake_maze_campaign"}


def is_new(task: str) -> bool:
    return bool(re.search(r"__\d\d$", task)) or task in NEW_NON_RECON


def load_trials(job_dirs: list[Path], exclude: set[str], zero: set[str] = frozenset()) -> dict[str, dict]:
    best: dict[str, dict] = {}
    for job in job_dirs:
        for res_path in sorted(job.glob("*/result.json")):
            r = json.loads(res_path.read_text())
            if r.get("trial_name") in exclude or not r.get("finished_at"):
                continue
            task = (r.get("task_name") or "").split("/")[-1] or res_path.parent.name.split("__")[0]
            reward = ((r.get("verifier_result") or {}).get("rewards") or {}).get("reward")
            zeroed = r.get("trial_name") in zero
            if zeroed:
                reward = 0.0
            a = r.get("agent_result") or {}
            m = a.get("metadata") or {}
            row = {
                "task": task, "trial": r.get("trial_name"), "job": job.name, "reward": reward,
                "exception": "contaminated (scored 0)" if zeroed
                else (r.get("exception_info") or {}).get("exception_type"),
                "phases": m.get("continue_until_timeout_phases"),
                "checkpoints": [c.get("reward") for c in m.get("continue_until_timeout_checkpoints") or []],
                "episodes": m.get("n_episodes"),
                "in": a.get("n_input_tokens") or 0, "cached": a.get("n_cache_tokens") or 0,
                "out": a.get("n_output_tokens") or 0,
            }
            if reward is not None or task not in best:
                best[task] = row
    return best


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("jobs", nargs="+", type=Path)
    ap.add_argument("--baseline", type=Path, help="leaderboard scores.json for comparison")
    ap.add_argument("--baseline-name", default="hy4")
    ap.add_argument("--exclude-trial", action="append", default=[])
    ap.add_argument("--zero-trial", action="append", default=[],
                    help="trial name to score 0 (contaminated), repeatable")
    ap.add_argument("--price-in", type=float, default=0.07e-6)
    ap.add_argument("--price-cached", type=float, default=0.003e-6)
    ap.add_argument("--price-out", type=float, default=0.281e-6)
    ap.add_argument("--md", type=Path)
    ap.add_argument("--include-excluded", action="store_true",
                    help=f"also count {sorted(EXCLUDED)} (77 tasks instead of 76)")
    args = ap.parse_args()

    rows = load_trials(args.jobs, set(args.exclude_trial), set(args.zero_trial))
    excluded = set() if args.include_excluded else EXCLUDED
    rows = {t: r for t, r in rows.items() if t not in excluded}
    base = {}
    if args.baseline:
        for t in json.loads(args.baseline.read_text())["tasks"]:
            r = t.get("dense_reward", t.get("reward"))
            base[t["task"]] = r
    out = []
    p = out.append
    p(f"| Task | Set | Reward | Solved | Checkpoints (30 min) | Phases | Steps | End | "
      f"{args.baseline_name} |")
    p("|---|---|---|---|---|---|---|---|---|")
    for task in sorted(rows):
        r = rows[task]
        rew = r["reward"]
        b = base.get(ALIASES.get(task, task))
        ck = ", ".join("-" if c is None else f"{c:.2f}" for c in r["checkpoints"])
        p(f"| {task} | {'new' if is_new(task) else 'orig'} | "
          f"{'-' if rew is None else f'{rew:.3f}'} | {'yes' if (rew or 0) >= 0.95 else ''} | {ck} | "
          f"{r['phases'] if r['phases'] is not None else '-'} | {r['episodes'] or '-'} | "
          f"{r['exception'] or 'passed'} | {'-' if b is None else f'{b:.3f}'} |")
    p("")

    def summary(name: str, tasks: list[str], n_expected: int) -> str:
        rs = [rows[t]["reward"] if t in rows else None for t in tasks]
        scored = [x for x in rs if x is not None]
        mean = sum(scored) / n_expected
        solved = sum(1 for x in scored if x >= 0.95)
        strict = sum(1 for x in scored if x >= 1.0)
        line = (f"**{name}**: solved {solved}/{n_expected}, strict {strict}/{n_expected}, "
                f"mean reward {mean:.3f} (scored {len(scored)}/{n_expected}, unscored = 0)")
        if base:
            bs = [base.get(ALIASES.get(t, t)) for t in tasks]
            bsc = [x for x in bs if x is not None]
            line += (f"; {args.baseline_name}: solved {sum(1 for x in bsc if x >= 0.95)}, "
                     f"mean {sum(bsc) / n_expected:.3f}")
        return line

    tasks = sorted(rows)
    orig = [t for t in tasks if not is_new(t)]
    new = [t for t in tasks if is_new(t)]
    n_orig = 46 - len(excluded)  # the excluded tasks are all original 1.0 tasks
    p(summary(f"All {n_orig + 31}", tasks, n_orig + 31))
    p("")
    p(summary(f"Original {n_orig}", orig, n_orig))
    p("")
    p(summary("New 31", new, 31))
    tin = sum(r["in"] for r in rows.values())
    tc = sum(r["cached"] for r in rows.values())
    tout = sum(r["out"] for r in rows.values())
    cost = (tin - tc) * args.price_in + tc * args.price_cached + tout * args.price_out
    p("")
    p(f"Model tokens: {tin / 1e6:.0f}M prompt ({tc / 1e6:.0f}M cached), {tout / 1e6:.1f}M completion; "
      f"cost at router prices ~${cost:.2f}. Tasks found: {len(rows)}.")
    text = "\n".join(out)
    print(text)
    if args.md:
        args.md.write_text(text + "\n")


if __name__ == "__main__":
    main()
