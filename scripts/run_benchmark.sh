#!/usr/bin/env bash
# Run a Harbor benchmark profile (harbor_hf/benchmarks/<BENCHMARK>.yaml) with HF Jobs sandboxes.
# Works locally and inside an HF Job (scripts/launch_job.sh). All options are env vars or flags of
# harbor_hf.run: BENCHMARK TASKS MODEL_ID PROVIDER AGENT N_ATTEMPTS N_CONCURRENT MAX_TURNS
# AGENT_TIMEOUT JOB_NAME JOBS_DIR TRACES_REPO DATASET_REVISION CODEX_VERSION REASONING_EFFORT
# HF_BILL_TO RESUME_FROM, plus any HF_JOBS_* backend setting (overrides the profile's sandbox defaults).
set -euo pipefail
: "${HF_TOKEN:?Set HF_TOKEN}"
REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
export PYTHONPATH="${REPO_ROOT}${PYTHONPATH:+:$PYTHONPATH}"
if python3 -c "import harbor, huggingface_hub, yaml" 2>/dev/null; then
  exec python3 -m harbor_hf.run "$@"
fi
exec uvx --from harbor==0.20.0 --with huggingface_hub==2.4.0 python -m harbor_hf.run "$@"
