"""Convert an IFBench results folder into Hub agent traces (one session file per prompt).

The Hub's trace viewer (https://huggingface.co/docs/hub/en/agent-traces) renders JSONL files in the
Session Trace Simple Format (https://huggingface.co/docs/hub/en/session-traces-format): a `session`
header line followed by `message` lines. Each IFBench prompt becomes one session: the user prompt,
then the assistant answer with its reasoning as a thinking block. The scores go in the header.

    python evals/ifbench/to_traces.py results/<model>__<provider>__t1.0 traces/t1
    hf upload <you>/<dataset> traces . --repo-type dataset

Only the standard library is needed. Prompts come from IFBench (ODC-BY-1.0); generations may
contain anything the model wrote, so review before publishing.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def convert(src: Path, out: Path, harness: str = "ifbench-eval") -> int:
    summary = json.loads((src / "summary.json").read_text())
    scores = {}
    with open(src / "scores.jsonl") as f:
        for line in f:
            s = json.loads(line)
            scores[s["key"]] = s
    out.mkdir(parents=True, exist_ok=True)
    n = 0
    with open(src / "responses.jsonl") as f:
        for line in f:
            r = json.loads(line)
            s = scores.get(r["key"], {})
            header = {
                "type": "session",
                "harness": harness,
                "id": f"{src.name}-{r['key']}",
                "name": r["prompt"][:80],
                "model": summary.get("model"),
                "provider": summary.get("provider"),
                "temperature": summary.get("temperature"),
                "instruction_id_list": s.get("instruction_id_list"),
                "strict": s.get("strict"),
                "loose": s.get("loose"),
                "follow_all_loose": s.get("follow_all_loose"),
                "finish_reason": r.get("finish_reason"),
                "usage": r.get("usage"),
            }
            messages = [
                {"role": "user", "content": r["prompt"]},
                {"role": "assistant", "content": r.get("response") or "",
                 "reasoningContent": r.get("reasoning") or "", "model": summary.get("model")},
            ]
            name = f"{int(r['key']):04d}.jsonl" if str(r["key"]).isdigit() else f"{r['key']}.jsonl"
            with open(out / name, "w") as g:
                g.write(json.dumps(header) + "\n")
                for m in messages:
                    g.write(json.dumps({"type": "message", "message": m}) + "\n")
            n += 1
    return n


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("src", type=Path, help="results folder with responses.jsonl, scores.jsonl, summary.json")
    ap.add_argument("out", type=Path, help="output folder for the session .jsonl files")
    ap.add_argument("--harness", default="ifbench-eval", help="harness id in each session header")
    a = ap.parse_args()
    print(f"Wrote {convert(a.src, a.out, a.harness)} sessions to {a.out}")


if __name__ == "__main__":
    main()
