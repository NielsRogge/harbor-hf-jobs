"""Per-task efficiency telemetry for benchmark jobs.

    python -m harbor_hf.telemetry jobs/<job> [--format table|json]

Three metrics per task (means across finished trials; ``--`` when no trial of the
task measured them):

- ``agent_minutes``       wall-clock minutes of the agent run (result.json
                          started_at -> finished_at).
- ``output_tokens_per_task`` completion tokens from result.json's agent_context
                          (pi trials record context.n_input/n_output_tokens there).
- ``reasoning_share``     share of completion characters that were reasoning:
                          sum(len(reasoning_content)) / sum(len(message) +
                          len(reasoning_content)) over the trajectory's agent
                          steps. Character-based (not token-based) because Pi's
                          session JSON carries no per-step token split.

Token totals fall back to trajectory.json final_metrics when result.json has no
agent_context (older trial layouts).
"""

from __future__ import annotations

import argparse
import json
import statistics
from datetime import datetime
from pathlib import Path


def _parse_ts(raw) -> datetime | None:
    if not raw:
        return None
    try:
        return datetime.fromisoformat(str(raw))  # fromisoformat handles the Z suffix
    except ValueError:
        return None


def _trial_minutes(trial: Path) -> float | None:
    try:
        res = json.loads((trial / "result.json").read_text())
    except (OSError, json.JSONDecodeError):
        return None
    if not res.get("finished_at"):
        return None
    start, end = _parse_ts(res.get("started_at")), _parse_ts(res.get("finished_at"))
    if start is None or end is None:
        return None
    return max((end - start).total_seconds() / 60.0, 0.0)


def _trial_output_tokens(trial: Path) -> int | None:
    try:
        res = json.loads((trial / "result.json").read_text())
    except (OSError, json.JSONDecodeError):
        return None
    if not res.get("finished_at"):
        return None
    ctx = res.get("agent_context") or {}
    n = ctx.get("n_output_tokens")
    if n is None:  # older layouts: token totals live in the trajectory only
        try:
            traj = json.loads((trial / "agent" / "trajectory.json").read_text())
            n = (traj.get("final_metrics") or {}).get("total_completion_tokens")
        except (OSError, json.JSONDecodeError):
            return None
    return int(n) if n is not None else None


def _trial_reasoning_share(trial: Path) -> float | None:
    try:
        traj = json.loads((trial / "agent" / "trajectory.json").read_text())
    except (OSError, json.JSONDecodeError):
        return None
    reasoning = answer = 0
    for step in traj.get("steps") or []:
        if step.get("source") != "agent":
            continue
        reasoning += len(step.get("reasoning_content") or "")
        answer += len(step.get("message") or "")
    total = reasoning + answer
    return reasoning / total if total else None


def _mean(values: list) -> float | None:
    vals = [v for v in values if v is not None]
    return round(statistics.mean(vals), 6) if vals else None


def telemetry(job: Path) -> dict:
    """Per-task telemetry means for one job dir. Raises SystemExit on an empty job."""
    tasks: dict[str, dict[str, list]] = {}
    n = 0
    for trial in sorted(p.parent for p in job.glob("*/result.json")):
        if not (trial / "result.json").exists() or not json.loads(
                (trial / "result.json").read_text()).get("finished_at"):
            continue
        n += 1
        task = trial.name.split("__")[0]
        t = tasks.setdefault(task, {"agent_minutes": [], "output_tokens_per_task": [],
                                    "reasoning_share": [], "trials": 0})
        t["trials"] += 1
        t["agent_minutes"].append(_trial_minutes(trial))
        t["output_tokens_per_task"].append(_trial_output_tokens(trial))
        t["reasoning_share"].append(_trial_reasoning_share(trial))
    if not n:
        raise SystemExit(f"telemetry: no finished trials under {job}")
    return {
        "job": job.name,
        "n_finished": n,
        "tasks": {name: {"trials": t["trials"],
                         "agent_minutes": _mean(t["agent_minutes"]),
                         "output_tokens_per_task": _mean(t["output_tokens_per_task"]),
                         "reasoning_share": _mean(t["reasoning_share"])}
                  for name, t in sorted(tasks.items())},
    }


def _table(doc: dict) -> str:
    cols = ("task", "trials", "agent_minutes", "output_tokens_per_task", "reasoning_share")
    rows = [[name, str(t["trials"]),
             f"{t['agent_minutes']:.2f}" if t["agent_minutes"] is not None else "--",
             f"{t['output_tokens_per_task']:.0f}" if t["output_tokens_per_task"] is not None else "--",
             f"{t['reasoning_share']:.4f}" if t["reasoning_share"] is not None else "--"]
            for name, t in doc["tasks"].items()]
    widths = [max(len(c), *(len(r[i]) for r in rows)) if rows else len(c)
              for i, c in enumerate(cols)]
    out = ["  ".join(c.ljust(w) for c, w in zip(cols, widths))]
    out.append("  ".join("-" * w for w in widths))
    out += ["  ".join(v.ljust(w) for v, w in zip(r, widths)) for r in rows]
    return "\n".join(out)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("job_dir", type=Path)
    ap.add_argument("--format", choices=("table", "json"), default="table")
    args = ap.parse_args(argv)
    doc = telemetry(args.job_dir)
    print(json.dumps(doc) if args.format == "json" else _table(doc))


if __name__ == "__main__":
    main()
