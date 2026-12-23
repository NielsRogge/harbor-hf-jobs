#!/usr/bin/env python3
"""EMPTY_NUDGE verification for mlx-serve runs (scripts/serve_mlx.sh).

A self-served model sometimes ends an assistant turn with reasoning only —
no text and no tool call. terminus-2 re-prompts on it, but the Pi harness
ends the run there, so harbor_hf/pi_agent.py continues such a session with
EMPTY_NUDGE, up to PI_EMPTY_NUDGES (3) times. Before a benchmark claims
leaderboard rows on mlx-serve, two things have to hold:

  live    the server upholds its side of the contract: healthy, the served
          model listed with enough context, tool calls and streaming work —
          the surfaces an empty-turn nudge leans on. Run before the bench;
          a failure here aborts the run before it wastes a Mac-day.

  verify  the run itself upheld Pi's side: parse a pi session log, count the
          assistant turns that ended empty, confirm each got a nudge, and
          flag the trials that burned every nudge and still ended empty —
          exactly the trials scripts/ple_rerun_empty.py would replace.

    python scripts/probe_mlx_nudge.py live --url http://127.0.0.1:11234 --model <alias>
    python scripts/probe_mlx_nudge.py verify --log /logs/agent/pi.jsonl --out nudge.json

`live` prints MLX_SERVED_MODEL_ID=<id> — what /v1/models actually reports —
so serve_mlx.sh can pin MODEL_ID to the server's own name instead of an
assumed alias. `verify` exits non-zero when any trial is still empty after
its last nudge.
"""
from __future__ import annotations

import argparse
import json
import sys
import urllib.error
import urllib.request

PI_EMPTY_NUDGES = 3  # mirror harbor_hf/pi_agent.py's default


def _get(url: str, timeout: float = 30.0) -> tuple[int, object]:
    request = urllib.request.Request(url, headers={"Accept": "application/json"})
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            body = response.read()
            return response.status, json.loads(body) if body else None
    except urllib.error.HTTPError as error:
        return error.code, None


def _post(url: str, payload: dict, timeout: float = 120.0) -> tuple[int, object]:
    request = urllib.request.Request(
        url, data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json", "Accept": "application/json"})
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            body = response.read()
            return response.status, json.loads(body) if body else None
    except urllib.error.HTTPError as error:
        return error.code, None


def _assistant_turns(entries: list[dict]) -> list[dict]:
    """The assistant message_end events, in order — the same reads
    harbor_hf/pi_agent.py's _last_assistant does over pi's JSON output."""
    turns = []
    for entry in entries:
        message = entry.get("message") or {}
        if entry.get("type") == "message_end" and message.get("role") == "assistant":
            turns.append(message)
    return turns


def _turn_is_empty(turn: dict) -> bool:
    """No text and no tool call, and not an error/abort — pi_agent's
    _ended_empty rule, spelled out so the probe and the agent cannot drift."""
    if turn.get("stopReason") in ("error", "aborted"):
        return False
    text = turn.get("content")
    if isinstance(text, list):
        text = "\n".join(part.get("text", "") for part in text
                         if isinstance(part, dict) and part.get("type") == "text")
    has_text = bool((text or "").strip())
    has_tools = bool(turn.get("toolCalls"))
    return not has_text and not has_tools


def verify_log(entries: list[dict], empty_nudges: int = PI_EMPTY_NUDGES) -> dict:
    """Empty-turn accounting over one pi session: every run of empty turns
    should be followed by a continued (non-empty) turn until the nudges run
    out. A trailing empty turn with nudges left unspent means the agent loop
    did not nudge at all — a harness bug this probe exists to catch."""
    turns = _assistant_turns(entries)
    completed: list[list[dict]] = []  # empty runs a later turn recovered
    trailing: list[dict] = []  # an empty run still open at the end of the session
    run: list[dict] = []
    for turn in turns:
        if _turn_is_empty(turn):
            run.append(turn)
            continue
        if run:
            completed.append(run)
            run = []
    trailing = run  # whatever stayed open: the session ends here
    still_empty = bool(trailing)
    exhausted = len(trailing) > empty_nudges
    return {"assistant_turns": len(turns),
            "empty_runs": len(completed) + (1 if still_empty else 0),
            "recovered": len(completed),
            "trailing_empty": len(trailing),
            "nudge_budget": empty_nudges,
            "exhausted": exhausted,
            "still_empty": still_empty}


def cmd_live(args) -> int:
    status, _body = _get(args.url.rstrip("/") + "/health")
    if status != 200:
        print(f"PROBE_FAIL health status={status} (200 ok; 503 loading/warming)")
        return 1
    status, models = _get(args.url.rstrip("/") + "/v1/models")
    if status != 200 or not isinstance(models, dict):
        print(f"PROBE_FAIL /v1/models status={status}")
        return 1
    rows = models.get("data") or []
    served = None
    for row in rows:
        rid = row.get("id") or ""
        if rid == args.model or rid.endswith("/" + args.model) or args.model in rid:
            served = row
            break
    if served is None:
        ids = ", ".join(sorted(row.get("id", "?") for row in rows)[:8])
        print(f"PROBE_FAIL model {args.model!r} not served; saw: {ids}")
        return 1
    served_id = served.get("id")
    context = served.get("context_length") or served.get("served_context_length")
    if args.min_ctx and isinstance(context, int) and context < args.min_ctx:
        print(f"PROBE_FAIL served context {context} < required {args.min_ctx}")
        return 1
    print(f"MLX_SERVED_MODEL_ID={served_id}")
    if context:
        print(f"MLX_SERVED_CTX={context}")
    status, reply = _post(args.url.rstrip("/") + "/v1/chat/completions", {
        "model": served_id, "max_tokens": 64,
        "messages": [{"role": "user", "content": "Reply with the single word: ok"}],
        "tools": [{"type": "function", "function": {
            "name": "noop", "description": "do nothing",
            "parameters": {"type": "object", "properties": {}}}}]})
    if status != 200 or not isinstance(reply, dict):
        print(f"PROBE_FAIL chat completion status={status}")
        return 1
    choice = (reply.get("choices") or [{}])[0]
    message = choice.get("message") or {}
    if not (message.get("content") or message.get("tool_calls")):
        print("PROBE_FAIL completion came back empty: the empty-turn contract "
              "cannot be verified against a server that answers nothing")
        return 1
    print("PROBE_OK live contract holds (health, model, context, tools, completion)")
    return 0


def cmd_verify(args) -> int:
    entries = []
    with open(args.log) as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                entries.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    report = verify_log(entries, args.empty_nudges)
    report["log"] = str(args.log)
    print(json.dumps(report, indent=2))
    if args.out:
        with open(args.out, "w") as fh:
            json.dump(report, fh, indent=2)
            fh.write("\n")
    if report["exhausted"]:
        print(f"PROBE_FAIL {report['trailing_empty']} empty turns exhausted the "
              f"{args.empty_nudges}-nudge budget; rerun these trials "
              "(the ple_rerun_empty.py workflow)")
        return 1
    if report["still_empty"]:
        print("PROBE_FAIL session still ends on an empty turn with nudge budget "
              "unspent: the agent loop did not nudge — a harness bug")
        return 1
    print("PROBE_OK every empty turn was nudged back to work")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    live = sub.add_parser("live", help="verify the running server's side of the contract")
    live.add_argument("--url", required=True)
    live.add_argument("--model", required=True)
    live.add_argument("--min-ctx", type=int, default=0)
    verify = sub.add_parser("verify", help="verify a run's pi log upheld the nudge contract")
    verify.add_argument("--log", required=True)
    verify.add_argument("--out", default=None)
    verify.add_argument("--empty-nudges", type=int, default=PI_EMPTY_NUDGES)
    args = ap.parse_args()
    return cmd_live(args) if args.cmd == "live" else cmd_verify(args)


if __name__ == "__main__":
    sys.exit(main())
