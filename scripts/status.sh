#!/usr/bin/env bash
# Show benchmark orchestrator jobs (PLE, Terminal-Bench) and, for a run, its live results from the traces dataset.
# Reads only from the Hub API; nothing is downloaded except the small summary file.
#
# Usage: TRACES_REPO=<org>/<dataset> [HF_JOBS_NAMESPACE=<ns>] scripts/status.sh [JOB_NAME]
set -euo pipefail
NAMESPACE="${HF_JOBS_NAMESPACE:-${HF_BILL_TO:-}}"
export HF_TOKEN="${HF_TOKEN:-$(cat "${HF_HOME:-$HOME/.cache/huggingface}/token")}"

python3 - "$NAMESPACE" "${TRACES_REPO:-}" "${1:-}" <<'EOF'
import json, sys
from huggingface_hub import HfApi, hf_hub_download
ns, repo, job = sys.argv[1] or None, sys.argv[2], sys.argv[3]
api = HfApi()
print("Orchestrator jobs:")
for j in api.list_jobs(namespace=ns):
    labels = getattr(j, "labels", None) or {}
    if not labels.get("harbor-orchestrator"):
        continue
    stage = getattr(j.status, "stage", j.status)
    print(f"  {j.id}  {stage:10} {labels['harbor-orchestrator']:14} mode={labels.get('mode', 'run'):8} "
          f"code={labels.get('git-ref', '?')}  created={j.created_at:%Y-%m-%d %H:%M}Z")
sandboxes = [j for j in api.list_jobs(namespace=ns)
             if (getattr(j, "labels", None) or {}).get("harbor-session")
             and str(getattr(j.status, "stage", j.status)) == "RUNNING"]
print(f"Running task sandboxes: {len(sandboxes)}")
if not (repo and job):
    sys.exit(0)
try:
    s = json.load(open(hf_hub_download(repo, f"results/{job}.json", repo_type="dataset")))
except Exception as exc:
    sys.exit(f"No results/{job}.json in {repo} yet ({exc.__class__.__name__})")
print(f"\n{job}  (updated {s['updated']})")
print(f"finished={s['n_finished']} scored={s['n_scored']} errored={s['n_errored']} "
      f"mean={s['mean_reward']}")
for task, t in s["tasks"].items():
    rewards = " ".join(f"{r:.3f}" for r in t["rewards"])
    errs = f"  errors: {[e['error'] for e in t['errors']]}" if t["errors"] else ""
    mean = f"{t['mean']:.3f}" if t["mean"] is not None else "-"
    print(f"  {task:34} {rewards:24} mean={mean}{errs}")
EOF
