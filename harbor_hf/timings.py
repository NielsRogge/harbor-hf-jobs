"""Phase timings and infrastructure errors of runs, for comparing sandbox backends (HF vs Modal).

    python -m harbor_hf.timings <job> [<job>...] [--repo OpenEvals/ple-harbor-traces] [--world a,b,...]
    python -m harbor_hf.timings path/to/run.tar.gz|path/to/job_dir ...

For each run: per-phase durations from each trial's result.json (environment_setup, agent_setup,
agent_execution, verifier; the verifier phase includes starting a separate grader sandbox),
split into world tasks (default: the PLE profile's `world` subset) and the others, as median /
p90 / max, plus trials by exception type. A job name is read from runs/<job>.tar.gz in --repo
(only the result.json members are extracted).
"""

from __future__ import annotations

import argparse
import json
import statistics
import tarfile
from collections import Counter
from datetime import datetime
from pathlib import Path

PHASES = ("environment_setup", "agent_setup", "agent_execution", "verifier")


def _dur(t: dict | None) -> float | None:
    if not t or not t.get("started_at") or not t.get("finished_at"):
        return None
    f = datetime.fromisoformat
    return (f(t["finished_at"]) - f(t["started_at"])).total_seconds()


def _results_from(src: str, repo: str) -> list[dict]:
    p = Path(src)
    if p.is_dir():
        return [json.loads(r.read_text()) for r in p.glob("*/result.json")]
    if not p.exists():
        from huggingface_hub import hf_hub_download

        p = Path(hf_hub_download(repo, f"runs/{src}.tar.gz", repo_type="dataset"))
    out = []
    with tarfile.open(p, "r|gz") as tf:
        for m in tf:
            parts = m.name.split("/")
            if m.isfile() and parts[-1] == "result.json" and "__" in (parts[-2] if len(parts) > 1 else ""):
                out.append(json.load(tf.extractfile(m)))
    return out


def _stats(xs: list[float]) -> str:
    if not xs:
        return "-"
    xs = sorted(xs)
    p90 = xs[min(len(xs) - 1, int(round(0.9 * (len(xs) - 1))))]
    return f"n={len(xs)} median={statistics.median(xs):.0f}s p90={p90:.0f}s max={xs[-1]:.0f}s"


def summarize(results: list[dict], world: set[str]) -> dict:
    groups: dict[str, dict[str, list[float]]] = {"world": {}, "other": {}}
    errors: Counter = Counter()
    for r in results:
        task = r.get("task_name", "").split("/")[-1] or r.get("trial_name", "").split("__")[0]
        g = groups["world" if task in world else "other"]
        for ph in PHASES:
            d = _dur(r.get(ph))
            if d is not None:
                g.setdefault(ph, []).append(d)
        info = r.get("exception_info") or {}
        if info:
            errors[info.get("exception_type") or "?"] += 1
    return {"n_trials": len(results), "errors": dict(errors),
            "phases": {g: {ph: _stats(v.get(ph, [])) for ph in PHASES} for g, v in groups.items()}}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--repo", default="OpenEvals/ple-harbor-traces")
    ap.add_argument("--world", default=None, help="comma list (default: PLE world subset)")
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args(argv)
    if a.world is None:
        from harbor_hf import benchmark

        world = set(benchmark.load("ple").scoring.get("subsets", {}).get("world", []))
    else:
        world = set(filter(None, a.world.split(",")))
    out = {run: summarize(_results_from(run, a.repo), world) for run in a.runs}
    if a.json:
        print(json.dumps(out, indent=1))
        return 0
    for run, s in out.items():
        print(f"== {run}: {s['n_trials']} trials, errors {s['errors'] or 'none'}")
        for g, phases in s["phases"].items():
            for ph, st in phases.items():
                print(f"  {g:5} {ph:16} {st}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
