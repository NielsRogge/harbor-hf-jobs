"""Re-run the PLE Pi trials that ended on an empty assistant turn (reasoning only, no text, no tool
call), with Pi's empty-turn fix (harbor_hf/pi_agent.py, PI_EMPTY_NUDGES, merged 2026-12-18).

Before the fix Pi ended the run at such a turn, so the trial was cut short: on 80 PLE runs, 280 of
1,142 scored trials ended this way, averaging 0.013 reward vs 0.255 for the rest.

For each finished PLE Pi job (created since SINCE, launched before the fix: GIT_REF without it),
this finds the job's run name in its log, downloads that run's traces from TRACES_REPO and
launches one job with the same serving settings and TASKS = the trials whose last message is an
empty assistant turn (no RESUME_FROM: those tasks all have rewards). Launches only while both caps
in AGENTS.md hold (H200 <= 50, RTX PRO 6000 <= 15, every job in the namespace counted). Handled
jobs go to STATE (job id, one per line).
  STATE=empty_done.txt TRACES_REPO=OpenEvals/ple-harbor-traces HF_BILL_TO=huggingface \
    HF_JOBS_NAMESPACE=huggingface python3 scripts/ple_rerun_empty.py [--dry-run]
Score with `python -m harbor_hf.scoring --benchmark ple <runs...> <rerun>` (the last run wins).
"""
import glob, json, os, re, subprocess, sys, tempfile

NS = os.environ.get("HF_JOBS_NAMESPACE", "huggingface")
STATE = os.environ["STATE"]
REPO = os.environ["TRACES_REPO"]
SINCE = os.environ.get("SINCE", "2026-12-17T12:4")
DRY = "--dry-run" in sys.argv
CAPS = {"h200": 50, "rtx-pro-6000": 15}
SKIP = {"TASKS", "JOB_NAME", "GIT_REF", "CODE_DIR", "ENTRY", "HF_JOBS_NAMESPACE", "RESUME_FROM"}
assert REPO.startswith("OpenEvals/"), REPO


def ps(all_=False):
    cmd = ["hf", "jobs", "ps", "--namespace", NS, "--limit", "0", "--format", "json"] + (["-a"] if all_ else [])
    return json.loads(subprocess.run(cmd, capture_output=True, text=True, check=True).stdout)


def gpus(flavor):
    m = re.match(r"(h200|rtx-pro-6000)(?:x(\d+))?$", str(flavor or ""))
    return (m.group(1), int(m.group(2) or 1)) if m else (None, 0)


def used():
    c = dict.fromkeys(CAPS, 0)
    for j in ps():
        k, n = gpus(j.get("flavor"))
        if k and str(j.get("status")).upper() in ("RUNNING", "SCHEDULING"):
            c[k] += n
    return c


def ended_empty(path):
    msgs = []
    for line in open(path):
        try:
            x = json.loads(line)
        except ValueError:
            continue
        if x.get("type") == "message":
            msgs.append(x["message"])
    last = msgs[-1] if msgs else {}
    c = last.get("content")
    text = c if isinstance(c, str) else "".join(
        p.get("text", "") for p in (c or []) if isinstance(p, dict) and p.get("type") == "text")
    tool = bool(last.get("toolCalls")) or (isinstance(c, list) and any(
        isinstance(p, dict) and p.get("type") == "toolCall" for p in c))
    return last.get("role") == "assistant" and not tool and not text.strip()


def empty_tasks(run):
    with tempfile.TemporaryDirectory() as d:
        subprocess.run(["hf", "download", REPO, "--repo-type", "dataset", "--include", f"traces/{run}/*",
                        "--local-dir", d], capture_output=True, text=True)
        return sorted({os.path.basename(f).split("__")[0]
                       for f in glob.glob(f"{d}/traces/{run}/*.jsonl") if ended_empty(f)})


fixed = subprocess.run(["git", "rev-list", "HEAD"], capture_output=True, text=True).stdout.split()
has_fix = lambda ref: ref in fixed and subprocess.run(
    ["git", "grep", "-q", "PI_EMPTY_NUDGES", ref, "--", "harbor_hf/pi_agent.py"]).returncode == 0
done = set(open(STATE).read().split()) if os.path.exists(STATE) else set()
c = used()
for j in ps(all_=True):
    e = j.get("environment") or {}
    if (e.get("BENCHMARK") != "ple" or e.get("AGENT") != "pi" or str(j.get("status")) != "COMPLETED"
            or str(j.get("created_at", ""))[:15] < SINCE or j["id"] in done or has_fix(e.get("GIT_REF", ""))):
        continue
    kind, n = gpus(j.get("flavor"))
    if kind and c[kind] + n > CAPS[kind]:
        print(f"EMPTY wait: {kind} {c[kind]}/{CAPS[kind]}, {j['id']}"); continue
    log = subprocess.run(["hf", "jobs", "logs", f"{NS}/{j['id']}"], capture_output=True, text=True).stdout
    run = re.search(r"runs/(\S+?)\.tar\.gz", log)
    if not run:
        print(f"EMPTY skip {j['id']}: no run archive in the log")
        done.add(j["id"]); continue
    tasks = empty_tasks(run.group(1))
    if not tasks:
        done.add(j["id"]); open(STATE, "w").write("\n".join(sorted(done)) + "\n"); continue
    env = {k: v for k, v in e.items() if k not in SKIP and not k.startswith("CODE_B64_")}
    env.update(TASKS=",".join(tasks), JOB_FLAVOR=str(j["flavor"]), JOB_TIMEOUT="24h")
    print(f"EMPTY {j['id']} {run.group(1)} {j['flavor']} {len(tasks)}: {','.join(tasks)}")
    if DRY:
        continue
    out = subprocess.run(["scripts/launch_job.sh"], env={**os.environ, **env}, capture_output=True, text=True)
    jid = re.search(r"huggingface/[0-9a-f]{24}", out.stdout + out.stderr)
    print("EMPTY launched", jid.group(0) if jid else (out.stdout + out.stderr)[-400:])
    if jid:
        done.add(j["id"]); open(STATE, "w").write("\n".join(sorted(done)) + "\n")
        if kind:
            c[kind] += n
