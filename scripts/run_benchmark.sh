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
# AutomationBench is not a Harbor profile: evals/api/local.py runs evals/api/run.py's subset against MODEL_BASE_URL.
if [[ "${BENCHMARK:-}" == automationbench ]]; then
  exec python3 "$REPO_ROOT/evals/api/local.py"
fi
# PerceptionBench (images, no agent): the first LIMIT questions of its fixed order against MODEL_BASE_URL.
if [[ "${BENCHMARK:-}" == perceptionbench ]]; then
  : "${MODEL_BASE_URL:?perceptionbench runs against a served model}" "${LIMIT:?Set LIMIT}"
  python3 -c "import os; from harbor_hf import reasoning_effort as r; r.preflight(os.environ['PROVIDER'], os.environ['MODEL_BASE_URL'], os.environ['MODEL_ID'])"
  # The job archive drops comments, so also run.py's "# /// script" header: its dependencies go here.
  exec uv run --no-project --with "openai>=1.60" --with "huggingface_hub>=0.34" --with pillow \
    python "$REPO_ROOT/evals/perceptionbench/run.py" --model "$MODEL_ID" --provider "$PROVIDER" --base-url "$MODEL_BASE_URL" \
    --effort "${REASONING_EFFORT:?Set REASONING_EFFORT}" --concurrency "${N_CONCURRENT:-4}" --limit "$LIMIT"
fi
# HLE-Diamond (knowledge and reasoning, 27% with an image, no agent): the first LIMIT questions of its fixed order.
if [[ "${BENCHMARK:-}" == hle ]]; then
  : "${MODEL_BASE_URL:?hle runs against a served model}" "${LIMIT:?Set LIMIT}"
  python3 -c "import os; from harbor_hf import reasoning_effort as r; r.preflight(os.environ['PROVIDER'], os.environ['MODEL_BASE_URL'], os.environ['MODEL_ID'])"
  exec uv run --no-project --with "openai>=1.60" --with "huggingface_hub>=0.34" --with pillow --with pyarrow \
    python "$REPO_ROOT/evals/hle/run.py" --model "$MODEL_ID" --provider "$PROVIDER" --base-url "$MODEL_BASE_URL" \
    ${REASONING_EFFORT:+--effort "$REASONING_EFFORT"} --concurrency "${N_CONCURRENT:-4}" --limit "$LIMIT" \
    --max-seconds 21600 --max-tokens "${HLE_MAX_TOKENS:-131072}" ${HLE_NO_IMAGES:+--no-images} ${HLE_ATTEMPT:+--attempt "$HLE_ATTEMPT"} ${HLE_RUN_TAG:+--tag "$HLE_RUN_TAG"}
fi
# AA-Omniscience (knowledge, no agent): all 300 questions, N_ATTEMPTS times, against MODEL_BASE_URL.
if [[ "${BENCHMARK:-}" == omniscience ]]; then
  : "${MODEL_BASE_URL:?omniscience runs against a served model}"
  python3 -c "import os; from harbor_hf import reasoning_effort as r; r.preflight(os.environ['PROVIDER'], os.environ['MODEL_BASE_URL'], os.environ['MODEL_ID'])"
  exec uv run --no-project --with "openai>=1.60" --with "huggingface_hub>=0.34" \
    python "$REPO_ROOT/evals/omniscience/run.py" --model "$MODEL_ID" --provider "$PROVIDER" --base-url "$MODEL_BASE_URL" \
    ${REASONING_EFFORT:+--effort "$REASONING_EFFORT"} --concurrency "${N_CONCURRENT:-4}" --attempts "${N_ATTEMPTS:-3}"
fi
if python3 -c "import harbor, huggingface_hub, yaml" 2>/dev/null; then
  exec python3 -m harbor_hf.run "$@"
fi
exec uvx --from harbor==0.20.0 --with huggingface_hub==2.4.0 python -m harbor_hf.run "$@"
