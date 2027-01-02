"""Plan or launch the frontier API suites by hand (scripts/queue_suites.py FRONTIER_API_SUITES; harbor_hf/frontier.py).

These rows never go through a GPU controller (their rows are in OFF_QUEUE; a controller carries only HF_TOKEN): each job needs
the provider's evaluation key as a per-job secret and a hard spend cap, so it is launched from here, with scripts/launch_job.sh.

    python scripts/frontier_api.py plan fapi-smoke-tb21-pi [--row api-opus56]
        the jobs, their tasks and settings; no key read, nothing launched (the default)
    FRONTIER_LAUNCH_APPROVED=1 python scripts/frontier_api.py launch fapi-smoke-tb21-pi --row api-opus56 --max-usd 20
        launches the row's jobs of the suite, the cap split evenly over its jobs (each job's relay refuses calls past its share)

A launch spends money on the provider's API: only with the user's go-ahead for that suite, row and cap. The key is read from
EVAL_ANTHROPIC_API_KEY / EVAL_OPENAI_API_KEY (fallback ANTHROPIC_API_KEY / OPENAI_API_KEY) by launch_job.sh and goes to the job
as a secret. Start with fapi-smoke-tb21-pi (2 TB 2.1 tasks). Results go to the suite's OpenEvals traces repo, private.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from harbor_hf import frontier  # noqa: E402
from scripts.queue_build import SUBSETS, fit_pi_max_tokens, plan_parts  # noqa: E402
from scripts.queue_suites import FRONTIER_API, FRONTIER_API_SUITES, SUITES, parse_settings  # noqa: E402

DEEPSWE_ALL = ("deep-swe-40.txt", "deep-swe-rest-73.txt")  # the 113 DeepSWE tasks, for the ROW_TASKS suites


def jobs(suite: str, rows=()) -> list[dict]:
    """The suite's jobs for `rows` (default: every frontier row): {row, job, env, tasks}."""
    if suite not in FRONTIER_API_SUITES:
        raise SystemExit(f"{suite} is not a frontier API suite ({', '.join(FRONTIER_API_SUITES)})")
    cfg = SUITES[suite]
    rows = tuple(rows) or FRONTIER_API
    bad = [r for r in rows if r not in FRONTIER_API]
    if bad:
        raise SystemExit(f"not frontier API rows: {bad}")
    row_tasks = None
    if cfg.get("row_tasks"):
        every = [t for f in DEEPSWE_ALL for t in (SUBSETS / f).read_text().split() if t]
        row_tasks = {k: every for k in rows}
    tasks = [t for t in (SUBSETS / cfg["subset"]).read_text().split() if t] if cfg.get("subset") else None
    out = []
    for key, settings, _spec, job, part in plan_parts(suite, cfg, only=list(rows), tasks=tasks, row_tasks=row_tasks):
        env = dict(parse_settings(cfg["env"]), **parse_settings(settings), JOB_NAME=job, HF_BILL_TO="huggingface",
                   HF_JOBS_NAMESPACE="huggingface")
        if part is not None:
            env["TASKS"] = ",".join(part)
        env = fit_pi_max_tokens(env)
        assert env["TRACES_REPO"].startswith("OpenEvals/"), env["TRACES_REPO"]
        assert frontier.is_frontier(env.get("PROVIDER")), (job, env.get("PROVIDER"))
        out.append({"row": key, "job": job, "env": env,
                    "tasks": len(env["TASKS"].split(",")) if env.get("TASKS") else "all"})
    return out


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("action", choices=("plan", "launch"))
    p.add_argument("suite", choices=FRONTIER_API_SUITES)
    p.add_argument("--row", action="append", default=[], choices=FRONTIER_API)
    p.add_argument("--max-usd", type=float, help="launch: the spend cap for the row's jobs of this suite, in USD")
    a = p.parse_args(argv)
    todo = jobs(a.suite, a.row)
    if a.action == "plan":
        for j in todo:
            env = {k: v for k, v in j["env"].items() if k != "TASKS"}
            print(f"{j['job']}: {j['tasks']} tasks; {' '.join(f'{k}={v}' for k, v in sorted(env.items()))}")
        print(f"{len(todo)} jobs; nothing launched (launch needs --row, --max-usd and FRONTIER_LAUNCH_APPROVED=1)")
        return 0
    if os.environ.get("FRONTIER_LAUNCH_APPROVED") != "1":
        raise SystemExit("A launch spends money on the provider's API: set FRONTIER_LAUNCH_APPROVED=1 once the user has "
                         "approved this suite, row and cap")
    if len(a.row) != 1:
        raise SystemExit("launch one row at a time (--row KEY)")
    if not a.max_usd or a.max_usd <= 0:
        raise SystemExit("--max-usd (> 0) is required: the hard spend cap for these jobs")
    provider = todo[0]["env"]["PROVIDER"]
    try:
        _, var = frontier.api_key(provider)
    except RuntimeError as e:
        raise SystemExit(str(e)) from None
    share = round(a.max_usd / len(todo), 2)
    print(f"{a.suite} / {a.row[0]}: {len(todo)} job(s), ${share:.2f} cap each (${a.max_usd:.2f} in all), key from {var}")
    for j in todo:
        env = {**{k: v for k, v in os.environ.items() if k != "TRACES_REPO"}, **j["env"], "MAX_USD": str(share)}
        r = subprocess.run(["bash", "scripts/launch_job.sh"], cwd=ROOT, env=env)
        if r.returncode:
            raise SystemExit(f"{j['job']}: launch_job.sh failed ({r.returncode})")
        print(json.dumps({"launched": j["job"], "max_usd": share}), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
