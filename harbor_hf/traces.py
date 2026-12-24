"""Convert Harbor trial trajectories (ATIF) to the Hub's Session Trace Simple Format.

Spec: https://huggingface.co/docs/hub/en/session-traces-format

Usage:
    python -m harbor_hf.traces jobs/<job>/<trial> [more trials...] -o traces/

Each trial dir must contain agent/trajectory.json. One <trial>.jsonl is written per
trial, with the task, model, reward and token counts in the session header.
Anything that looks like an HF/OpenAI/Anthropic key is redacted.
"""

from __future__ import annotations

import argparse
import json
import re
from datetime import datetime
from pathlib import Path

HARNESS = "harbor"  # + "-<agent name>", e.g. harbor-terminus-2, harbor-codex
_SECRET = re.compile(r"(hf_[A-Za-z0-9]{20,}|sk-[A-Za-z0-9_\-]{20,}|sk-ant-[A-Za-z0-9_\-]{20,})")


def _redact(text: str | None) -> str:
    return _SECRET.sub("[REDACTED]", text or "")


def _ms(ts: str | None) -> int | None:
    if not ts:
        return None
    return int(datetime.fromisoformat(ts.replace("Z", "+00:00")).timestamp() * 1000)


def read_result(trial: Path) -> dict:
    try:
        return json.loads((trial / "result.json").read_text())
    except (OSError, ValueError):
        # The runner can still be writing the file, including a partial UTF-8 character.
        return {}


def trial_reward(result: dict) -> float | None:
    return ((result.get("verifier_result") or {}).get("rewards") or {}).get("reward")


def _phase_trajectories(agent_dir: Path) -> list[dict]:
    """Earlier continue-until-timeout phases (phase-<n>.trajectory.json, see
    harbor_hf/lhtb_agent.py) in order, then the final trajectory.json."""
    def phase(p: Path) -> int:
        try:
            return int(p.name.split(".", 1)[0].split("-", 1)[1])
        except (IndexError, ValueError):
            return 0
    earlier = sorted(agent_dir.glob("phase-*.trajectory.json"), key=phase)
    return [json.loads(p.read_text()) for p in [*earlier, agent_dir / "trajectory.json"]]


def convert_trial(trial: Path, *, result: dict | None = None) -> list[dict]:
    if result is None:
        result = read_result(trial)
    trajs = _phase_trajectories(trial / "agent")
    traj = trajs[-1]
    if len(trajs) > 1:
        traj = dict(traj, steps=[s for t in trajs for s in t.get("steps", [])])
        sums = {}
        for key in ("total_prompt_tokens", "total_completion_tokens"):
            vals = [(t.get("final_metrics") or {}).get(key) for t in trajs]
            sums[key] = sum(v for v in vals if v) or None
        traj["final_metrics"] = sums
    cfg = json.loads((trial / "config.json").read_text()) if (trial / "config.json").exists() else {}
    task = (cfg.get("task") or {}).get("path", "").rsplit("/", 1)[-1] or trial.name.split("__")[0]
    agent = traj.get("agent") or {}
    metrics = traj.get("final_metrics") or {}
    header = {
        "type": "session",
        "harness": f"{HARNESS}-{agent.get('name') or 'agent'}",
        "id": traj.get("session_id") or trial.name,
        "name": f"{task} · {agent.get('model_name', '')}",
        "task": task,
        "model": agent.get("model_name"),
        "agent": f"{agent.get('name')} {agent.get('version')}",
        "reward": trial_reward(result),
        "prompt_tokens": metrics.get("total_prompt_tokens"),
        "completion_tokens": metrics.get("total_completion_tokens"),
        "trajectory_schema": traj.get("schema_version"),
    }
    if len(trajs) > 1:
        header["phases"] = len(trajs)
    # Whole-trial totals include all continue-until-timeout phases.
    agent_result = result.get("agent_result") or {}
    if agent_result.get("n_input_tokens") is not None:
        header["prompt_tokens"] = agent_result["n_input_tokens"]
        header["completion_tokens"] = agent_result.get("n_output_tokens")
    lines: list[dict] = [header]

    def msg(**m) -> None:
        lines.append({"type": "message", "message": {k: v for k, v in m.items() if v is not None}})

    for step in traj.get("steps", []):
        ts = _ms(step.get("timestamp"))
        if step.get("source") != "agent":
            msg(role="user" if step.get("source") == "user" else "system",
                content=_redact(step.get("message")), timestamp=ts)
            continue
        calls = step.get("tool_calls") or []
        msg(
            role="assistant",
            content=_redact(step.get("message")),
            reasoningContent=_redact(step.get("reasoning_content")) or None,
            toolCalls=[
                {
                    "id": c["tool_call_id"],
                    "function": {
                        "name": c.get("function_name", "tool"),
                        "arguments": _redact(json.dumps(c.get("arguments") or {})),
                    },
                }
                for c in calls
            ] or None,
            model=step.get("model_name"),
            timestamp=ts,
        )
        results = (step.get("observation") or {}).get("results") or []
        for r in results:
            # terminus-2 records one terminal snapshot per step: link it to the step's
            # last call unless the result names its call.
            call_id = r.get("source_call_id") or (calls[-1]["tool_call_id"] if calls else None)
            if call_id:
                msg(role="tool", toolCallId=call_id, content=_redact(r.get("content")), timestamp=ts)
            else:
                msg(role="user", content=_redact(r.get("content")), timestamp=ts)
    return lines


def write_trial(lines: list[dict], path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(line, ensure_ascii=False) + "\n" for line in lines))
    return path


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("trials", nargs="+", type=Path)
    ap.add_argument("-o", "--out", type=Path, default=Path("traces"))
    args = ap.parse_args()
    for trial in args.trials:
        lines = convert_trial(trial)
        path = write_trial(lines, args.out / f"{trial.name}.jsonl")
        print(f"{path}: {len(lines) - 1} messages, reward={lines[0]['reward']}")


if __name__ == "__main__":
    main()
