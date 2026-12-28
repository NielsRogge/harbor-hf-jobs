"""Verify the eval fleet end to end, read-only: (1) all GPUs busy and no idle eval jobs, (2) every running eval is worth
running by our rules, (3) the setup is right. Prints PASS / WARN / FAIL / SKIP per check with its evidence.

    python -m scripts.verify                          # every check (reads HF Jobs, job logs, /metrics, the Space)
    python -m scripts.verify --only gpus,worth        # sections: gpus, worth, setup
    python -m scripts.verify --no-probe --no-logs     # quick: job list and controller queue only
    python -m scripts.verify --publish-dir DIR        # + pre-publish checks on the files about to go to the Space
    python -m scripts.verify --hover 'IQ3_XXS|Ora'    # + Playwright hover/download check of the live page for those models
    python -m scripts.verify --json report.json       # also write the report as JSON

Exit status: 1 if any check FAILs, else 0. It never launches, cancels, swaps, uploads or publishes: fixes are separate
steps for the caller to decide. Rules: scripts/verify/rules.py and .claude/skills/verify/RULES.md (from PLAN.md).
Needs HF_TOKEN (or a cached login) with read access to the huggingface jobs namespace and OpenEvals; `git fetch` first so
GIT_REFs resolve.
"""
from __future__ import annotations

import argparse
import json
import sys
import time

from scripts.verify import checks as C, logic as L


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m scripts.verify", description=__doc__.split("\n\n")[0])
    ap.add_argument("--only", default="gpus,worth,setup")
    ap.add_argument("--no-probe", action="store_true", help="don't query the model servers' /metrics and /health")
    ap.add_argument("--no-logs", action="store_true", help="don't read job logs (idle, low-score, health checks skip)")
    ap.add_argument("--publish-dir", help="files about to be published to the Space (results.json, index.json, ...)")
    ap.add_argument("--hover", metavar="MODEL_REGEX", help="run the Playwright page check for models matching this")
    ap.add_argument("--base", help="page URL for --hover (default the Space's static URL)")
    ap.add_argument("--json", help="write the report here")
    ap.add_argument("-q", "--quiet", action="store_true", help="print only non-PASS evidence lines")
    a = ap.parse_args(argv)

    t0 = time.time()
    ctx = C.Ctx(probe=not a.no_probe, logs=not a.no_logs)
    results = []
    for sec in a.only.split(","):
        for fn in C.ALL[sec]:
            try:
                results.append(fn(ctx))
            except Exception as e:  # noqa: BLE001 - a check that could not run is reported, not hidden
                c = C.Check(sec, fn.__name__, fn.__name__, L.FAIL)
                c.add(L.FAIL, f"check did not run: {type(e).__name__}: {e}")
                results.append(c)
    if "setup" in a.only:
        results.append(C.check_publish(ctx, a.publish_dir))
        results.append(C.check_page(ctx, a.hover, a.base))

    print(f"verify @ {ctx.now:%Y-%m-%d %H:%M} UTC: {len(ctx.jobs)} active jobs, {len(ctx.evals)} running evals, "
          f"{len(ctx.specs)} controller specs, Space {str(ctx.space_sha)[:8]} ({time.time() - t0:.0f} s)")
    for e in ctx.errors:
        print("  ! could not read:", e)
    section = None
    for c in results:
        if c.section != section:
            section = c.section
            print(f"\n== {section}")
        print(f"[{c.status:4s}] {c.cid} {c.title}")
        for st, text in c.lines:
            if a.quiet and st in (L.PASS, L.INFO):
                continue
            print(f"       {st:4s} {text}")
    counts = {s: sum(c.status == s for c in results) for s in (L.PASS, L.WARN, L.FAIL, L.SKIP)}
    print("\nSUMMARY " + " ".join(f"{k} {v}" for k, v in counts.items()) + (" (read errors above)" if ctx.errors else ""))
    if a.json:
        with open(a.json, "w") as f:
            json.dump({"time": ctx.now.isoformat(), "errors": ctx.errors,
                       "checks": [{"section": c.section, "id": c.cid, "title": c.title, "status": c.status,
                                   "evidence": c.lines} for c in results]}, f, indent=1)
    return 1 if counts[L.FAIL] else 0


if __name__ == "__main__":
    sys.exit(main())
