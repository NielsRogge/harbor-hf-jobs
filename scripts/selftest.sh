#!/usr/bin/env bash
# Check the backend's network enforcement in real sandboxes (MODE=selftest in launch_job.sh).
set -euo pipefail
export HF_JOBS_NAMESPACE="${HF_JOBS_NAMESPACE:-${HF_BILL_TO:-}}"
exec python3 -m harbor_hf.selftest --allow-host "${JUDGE_HOST:-api.anthropic.com}"
