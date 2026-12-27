"""Find trials that loop on identical tool calls, from Pi trace files (traces/<job>/<trial>.jsonl of a traces dataset).

    python -m scripts.verify.loopscan TRACE.jsonl ...

Per trace: reward, assistant turns, the longest run of consecutive identical tool calls + reasoning and the turn it
starts at, the count of the most common call, compactions and the first prompt-token count in the header. A long run is
a finding to look at, not a verdict: whether it is genuine model behaviour (the growing context is seen; the Neutrino-2
DeepSWE case of 2026-12-27) or a broken context is checked by request token counts growing turn over turn.
Download the traces first (private datasets, read-only), e.g. `hf download OpenEvals/deep-swe-harbor-traces --repo-type
dataset --include 'traces/<job>/*' --local-dir DIR`.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

from scripts.verify.logic import loop_run

FLAG_RUN = 20  # consecutive identical calls worth a look


def scan(path: str) -> str:
    lines = [json.loads(x) for x in Path(path).read_text().splitlines() if x.strip()]
    hdr, msgs = (lines[0] if lines else {}), [x.get("message") for x in lines[1:]]
    run, at, top = loop_run([m for m in msgs if m])
    comp = sum(1 for m in msgs if m and m.get("role") == "system" and "compacted" in str(m.get("content")))
    turns = sum(1 for m in msgs if m and m.get("role") == "assistant")
    flag = "LOOP " if run >= FLAG_RUN else "     "
    return (f"{flag}{Path(path).name[:40]:40s} reward={hdr.get('reward')} turns={turns} run={run}@turn{at} topcall={top} "
            f"compactions={comp}")


def main() -> int:
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    out = [scan(p) for p in sys.argv[1:]]
    print("\n".join(out))
    return 1 if any(x.startswith("LOOP") for x in out) else 0


if __name__ == "__main__":
    sys.exit(main())
