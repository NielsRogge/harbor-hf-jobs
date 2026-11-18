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

python3 -m harbor_hf.regrade --job-dir "$JOB_DIR" --error-type "${ERROR_TYPE:-SandboxError}" \
  -n "${N_CONCURRENT:-8}"
python3 -m harbor_hf.live --job-dir "$JOB_DIR" --repo "$TRACES_REPO"
python3 -m harbor_hf.upload --job-dir "$JOB_DIR" --repo "$TRACES_REPO" --replace-traces \
  --archive-suffix "__regraded-$(date -u +%Y%m%d-%H%M%S)"
