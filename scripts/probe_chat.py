"""Probe a llama-server chat template with a terminus-2-style turn: is the reasoning split out, and does
the answer parse as terminus-2 JSON?

    python3 scripts/probe_chat.py --url http://127.0.0.1:8080 [--n 3]

Run inside a GPU job with LLAMA_BENCH=1 LLAMA_BENCH_SCRIPT=scripts/probe_chat.py (scripts/serve_llama.sh).
For a new model family, before a full benchmark: a template llama.cpp does not parse leaves the reasoning
in `content` (or stops after it), and terminus-2 then fails to parse every reply.
Standard library only.
"""

from __future__ import annotations

import argparse
import json
import re
import time
import urllib.request

SYSTEM = """You are an AI assistant tasked with solving command-line tasks in a Linux environment.
Format your response as JSON with the following structure:

{
  "analysis": "Analyze the current state based on the terminal output provided.",
  "plan": "Describe your plan for the next steps.",
  "commands": [
    {"keystrokes": "ls -la\\n", "duration": 0.1}
  ],
  "task_complete": false
}

Required fields: "analysis", "plan", "commands". Respond with the JSON object only."""

USER = """Task: create a file /app/hello.txt containing the line `hello world`, then confirm it exists.

Current terminal state:
root@sandbox:/app# """

SECOND = """New terminal output:
root@sandbox:/app# echo 'hello world' > /app/hello.txt
root@sandbox:/app# cat /app/hello.txt
hello world
root@sandbox:/app# """


def post(url: str, body: dict, timeout: float = 900) -> dict:
    req = urllib.request.Request(url, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(req, timeout=timeout))


def parses(content: str) -> bool:
    m = re.search(r"\{.*\}", content or "", re.S)
    if not m:
        return False
    try:
        obj = json.loads(m.group(0))
    except json.JSONDecodeError:
        return False
    return isinstance(obj, dict) and {"analysis", "plan", "commands"} <= obj.keys()


def turn(base: str, messages: list[dict], label: str) -> dict:
    t0 = time.time()
    r = post(f"{base}/v1/chat/completions", {"messages": messages, "max_tokens": 16384})
    msg = r["choices"][0]["message"]
    content, reasoning = msg.get("content") or "", msg.get("reasoning_content") or ""
    out = {"label": label, "seconds": round(time.time() - t0, 1), "finish": r["choices"][0].get("finish_reason"),
           "completion_tokens": r.get("usage", {}).get("completion_tokens"),
           "reasoning_chars": len(reasoning), "content_chars": len(content), "parses": parses(content),
           "think_tag_in_content": "<think>" in content or "</think>" in content}
    print(json.dumps(out))
    print("  reasoning head:", json.dumps(reasoning[:300]))
    print("  content head:  ", json.dumps(content[:600]))
    return msg


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8080")
    ap.add_argument("--n", type=int, default=3, help="independent first turns")
    a = ap.parse_args()
    base = a.url.rstrip("/")
    msgs = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": USER}]
    try:  # the prompt the template builds, as llama-server renders it
        p = post(f"{base}/apply-template", {"messages": msgs})
        print("PROMPT (apply-template):\n" + p.get("prompt", "")[-1500:])
    except Exception as e:  # older servers
        print("apply-template unavailable:", e)
    first = None
    for i in range(a.n):
        m = turn(base, msgs, f"turn1#{i + 1}")
        first = first or m
    # Second turn with the first reply passed back, reasoning included (as INTERLEAVED_THINKING=true does).
    hist = msgs + [{"role": "assistant", "content": first.get("content") or "",
                    **({"reasoning_content": first["reasoning_content"]} if first.get("reasoning_content") else {})},
                   {"role": "user", "content": SECOND}]
    turn(base, hist, "turn2")


if __name__ == "__main__":
    main()
