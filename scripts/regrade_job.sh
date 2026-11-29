#!/usr/bin/env bash
# Regrade a finished run from its archive in TRACES_REPO (runs inside an HF Job via
# `MODE=regrade RUN=<job> scripts/launch_job.sh`, or locally).
#
# Downloads runs/<ARCHIVE>.tar.gz, re-runs only the verifier for trials whose grading
# failed with ERROR_TYPE, then replaces that job's traces + results/<RUN>.json and
# uploads the regraded run as runs/<RUN>__regraded-<UTC time>.tar.gz (new file).
#
#   RUN          job name, e.g. ple-zai-org-GLM-5.3-Flash-20261117-173547   (required)
#   ARCHIVE      archive to start from (default: $RUN; e.g. $RUN__regraded-...)
#   TRACES_REPO  private dataset holding the run                              (required)
#   ERROR_TYPE   exception type to regrade (default: SandboxError)
#   N_CONCURRENT verifier sandboxes in parallel (default: 8)
set -euo pipefail

: "${RUN:?Set RUN to the job name}" "${TRACES_REPO:?Set TRACES_REPO}" "${HF_TOKEN:?Set HF_TOKEN}"
export HF_TOKEN HF_JOBS_NAMESPACE="${HF_JOBS_NAMESPACE:-${HF_BILL_TO:-}}"
export OPENAI_API_KEY="${OPENAI_API_KEY:-unused}"  # the agent is built but never run
ARCHIVE="${ARCHIVE:-$RUN}"
WORK="${JOBS_DIR:-jobs}/regrade-$(date -u +%Y%m%d-%H%M%S)"
mkdir -p "$WORK"

python3 - "$TRACES_REPO" "runs/$ARCHIVE.tar.gz" "$WORK" <<'EOF'
import sys, tarfile
from huggingface_hub import hf_hub_download
repo, path, work = sys.argv[1:]
local = hf_hub_download(repo, path, repo_type="dataset", local_dir=work)
with tarfile.open(local) as tar:
    tar.extractall(work, filter="data")
print(f"Extracted {path}")
EOF
JOB_DIR="$WORK/$RUN"
[[ -d "$JOB_DIR" ]] || { echo "$ARCHIVE does not contain $RUN/"; exit 1; }

# Same sandbox settings as run_ple.sh: world tasks' prebuilt images and service ports.
_rev="${DATASET_REVISION:-9ca4de831267dd81750f958c6c6c58df6407104b}"
_tmpl='cr.hf.co/'"${HF_JOBS_NAMESPACE:-huggingface}"'/ple-world-{task}:'"${WORLD_IMAGE_TAG:-e0c21fa}"
export HF_JOBS_IMAGE_TEMPLATE="${HF_JOBS_IMAGE_TEMPLATE:-$_tmpl}"
export HF_JOBS_SERVICE_PORTS="${HF_JOBS_SERVICE_PORTS:-5000-5020,5432,6379,8082,9000,9980}"

# Trials of judge runs point at the judge-patched local task copy (<jobs>/ple-data/tasks/<task>):
# recreate it at that path before regrading.
if [[ -n "${JUDGE_API_KEY:-}" ]]; then
  export JUDGE_API_KEY JUDGE_BASE_URL="${JUDGE_BASE_URL:-https://api.anthropic.com/v1}"
  export JUDGE_MODEL="${JUDGE_MODEL:-claude-opus-5-5}"
  read -r DATA_DIR TASK_LIST < <(python3 -c '
import json, sys
from pathlib import Path
paths = {json.loads(c.read_text())["task"]["path"] for c in Path(sys.argv[1]).glob("*/config.json")}
local = sorted(p for p in paths if "/ple-data/tasks/" in p)
if local:
    print(local[0].split("/tasks/")[0], ",".join(sorted({p.rsplit("/", 1)[-1] for p in local})))
' "$JOB_DIR") || true
  if [[ -n "${DATA_DIR:-}" ]]; then
    JUDGE_HOST="$(python3 -c "import sys,urllib.parse;print(urllib.parse.urlparse(sys.argv[1]).hostname)" "$JUDGE_BASE_URL")"
    python3 -m harbor_hf.judge_tasks --tasks "$TASK_LIST" --judge-host "$JUDGE_HOST" \
      --out "$DATA_DIR" --revision "$_rev"
  fi
fi

python3 -m harbor_hf.regrade --job-dir "$JOB_DIR" --error-type "${ERROR_TYPE:-SandboxError}" \
  -n "${N_CONCURRENT:-8}"
python3 -m harbor_hf.live --job-dir "$JOB_DIR" --repo "$TRACES_REPO"
python3 -m harbor_hf.upload --job-dir "$JOB_DIR" --repo "$TRACES_REPO" --replace-traces \
  --archive-suffix "__regraded-$(date -u +%Y%m%d-%H%M%S)"
