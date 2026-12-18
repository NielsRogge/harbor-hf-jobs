"""Re-run the PLE trials that ended without a reward (infra errors) in finished Pi quant jobs.

For each finished PLE job (AGENT=pi, created since SINCE) whose log has TRIAL lines with reward=None,
launch one job with the same serving settings, TASKS = that job's tasks and RESUME_FROM = that job's
run name: harbor_hf.run then runs only the tasks without a reward. One H200 each; launches only while
the namespace stays within H200_CAP (50) H200 and RTX_CAP (15) RTX PRO 6000 GPUs (AGENTS.md). Launched jobs are recorded in
STATE (one job id per line) so a job is re-run once.
  STATE=rerun_done.txt SINCE=2026-12-17T12 python scripts/ple_rerun_failed.py [--dry-run]
Score with `python -m harbor_hf.scoring --benchmark ple <part runs...> <rerun>` (the last run wins).
"""
import json, os, re, subprocess, sys

NS = os.environ.get("HF_JOBS_NAMESPACE", "huggingface")
CAP = int(os.environ.get("H200_CAP", "50"))
STATE = os.environ["STATE"]
SINCE = os.environ.get("SINCE", "2026-12-17T12")
DRY = "--dry-run" in sys.argv
SKIP = {"TASKS", "JOB_NAME", "GIT_REF", "CODE_DIR", "ENTRY", "HF_JOBS_NAMESPACE", "RESUME_FROM"}


def ps(all_=False):
    cmd = ["hf", "jobs", "ps", "--namespace", NS, "--limit", "0", "--format", "json"] + (["-a"] if all_ else [])
    return json.loads(subprocess.run(cmd, capture_output=True, text=True, check=True).stdout)


CAPS = {"h200": CAP, "rtx-pro-6000": int(os.environ.get("RTX_CAP", "15"))}  # AGENTS.md caps


def used(prefix):
    n = lambda f: int(f.rsplit("x", 1)[1]) if re.search(r"x\d+$", f) else 1
    return sum(n(str(j["flavor"])) for j in ps()
               if str(j.get("status")) in ("RUNNING", "SCHEDULING") and str(j.get("flavor", "")).startswith(prefix))


done = set(open(STATE).read().split()) if os.path.exists(STATE) else set()
for j in ps(all_=True):
    e = j.get("environment") or {}
    if (e.get("BENCHMARK") != "ple" or e.get("AGENT") != "pi" or str(j.get("status")) != "COMPLETED"
            or str(j.get("created_at", ""))[:13] < SINCE or j["id"] in done or e.get("RESUME_FROM")):
        continue
    log = subprocess.run(["hf", "jobs", "logs", f"{NS}/{j['id']}"], capture_output=True, text=True).stdout
    failed = sorted({m.group(1) for m in re.finditer(r"^TRIAL (\S+?)__\S+ reward=None", log, re.M)})
    run = re.search(r"runs/(\S+?)\.tar\.gz", log)
    if not failed:
        continue
    if not run:
        print(f"RERUN skip {j['id']}: no run archive in the log"); continue
    flavor = str(j["flavor"])
    cap = next(((p, c) for p, c in CAPS.items() if flavor.startswith(p)), None)
    if cap and used(cap[0]) + 1 > cap[1]:
        print(f"RERUN wait: {cap[0]} cap {cap[1]}, {j['id']} ({len(failed)} failed)"); continue
    env = {k: v for k, v in e.items() if k not in SKIP and not k.startswith("CODE_B64_")}
    env.update(TASKS=e["TASKS"], RESUME_FROM=run.group(1), JOB_FLAVOR=flavor, JOB_TIMEOUT="24h")
    print(f"RERUN {j['id']} {run.group(1)} {flavor} failed={','.join(failed)}")
    if DRY:
        continue
    out = subprocess.run(["scripts/launch_job.sh"], env={**os.environ, **env}, capture_output=True, text=True)
    jid = re.search(r"huggingface/[0-9a-f]{24}", out.stdout + out.stderr)
    print("RERUN launched", jid.group(0) if jid else (out.stdout + out.stderr)[-400:])
    if jid:
        done.add(j["id"]); open(STATE, "w").write("\n".join(sorted(done)) + "\n")
