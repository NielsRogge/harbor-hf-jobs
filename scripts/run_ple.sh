#!/usr/bin/env bash
# Run a model (via HF Inference Providers) on Physical-Engineering's Last Exam (PLE) with
# Harbor, sandboxed on HF Jobs (default) or Modal (HARBOR_BACKEND=modal).
# Works locally and inside an HF Job (see scripts/launch_job.sh).
#
# Prerequisites:
#   - Access to https://huggingface.co/datasets/google/physical-engineerings-last-exam
#   - HF_TOKEN with: read access to public gated repos, Inference Providers, and job.write
#     on HF_JOBS_NAMESPACE (+ repo write there if TRACES_REPO is set)
#   - git + git-lfs, with git credentials for huggingface.co (Harbor clones the tasks)
#
# Usage: HF_TOKEN=... [env vars] scripts/run_ple.sh
#   TASKS          comma-separated task ids, or "all"   (default: frame-extension-method)
#   MODEL_ID       model repo id                        (default: zai-org/GLM-5.3-Flash)
#   PROVIDER       Inference Provider                   (default: fireworks-ai)
#   N_ATTEMPTS     runs per task                        (default: 1)
#   N_CONCURRENT   trials in parallel                   (default: 4)
#   MAX_TURNS      cap on terminus-2 turns              (default: unset = until timeout)
#   HF_BILL_TO     org billed for inference; also the default HF_JOBS_NAMESPACE
#   TRACES_REPO    private dataset to upload traces + run archive to (new files only)
#   JOBS_DIR       where Harbor writes results          (default: ./jobs)
set -euo pipefail

TASKS="${TASKS:-frame-extension-method}"
MODEL_ID="${MODEL_ID:-zai-org/GLM-5.3-Flash}"
PROVIDER="${PROVIDER:-fireworks-ai}"
MODEL="${MODEL_ID}:${PROVIDER}"
N_ATTEMPTS="${N_ATTEMPTS:-1}"
N_CONCURRENT="${N_CONCURRENT:-4}"
JOBS_DIR="${JOBS_DIR:-jobs}"
DATASET_URL="https://huggingface.co/datasets/google/physical-engineerings-last-exam"
BACKEND="${HARBOR_BACKEND:-hf-jobs}"
REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"

: "${HF_TOKEN:?Set HF_TOKEN}"
export HF_TOKEN

# Use an installed harbor (as in the HF Job) or fall back to uvx with this checkout.
if command -v harbor >/dev/null 2>&1 && python3 -c "import harbor_hf" 2>/dev/null; then
  HARBOR=(harbor)
  PY=(python3)
elif [[ "$BACKEND" == "modal" ]]; then
  HARBOR=(uvx --from "harbor[modal]==0.20.0" harbor)
  PY=(uvx --from harbor==0.20.0 --with huggingface_hub==2.4.0 python)
else
  HARBOR=(uvx --from harbor==0.20.0 --with huggingface_hub==2.4.0 harbor)
  PY=(uvx --from harbor==0.20.0 --with huggingface_hub==2.4.0 python)
fi
export PYTHONPATH="${REPO_ROOT}${PYTHONPATH:+:$PYTHONPATH}"

if [[ "$BACKEND" == "modal" ]]; then
  ENV_ARG="modal"
  # The 2023.12 Modal image builder's client deps need gcc on python:3.12 task images.
  export MODAL_IMAGE_BUILDER_VERSION="${MODAL_IMAGE_BUILDER_VERSION:-2025.06}"
else
  ENV_ARG="harbor_hf.hf_jobs:HFJobsEnvironment"
  export HF_JOBS_NAMESPACE="${HF_JOBS_NAMESPACE:-${HF_BILL_TO:-}}"
fi

BILL_HEADER=()
AGENT_KWARGS=(--ak api_base=https://router.huggingface.co/v1)
if [[ -n "${HF_BILL_TO:-}" ]]; then
  BILL_HEADER=(-H "X-HF-Bill-To: $HF_BILL_TO")
  AGENT_KWARGS+=(--ak "llm_kwargs={\"extra_headers\":{\"X-HF-Bill-To\":\"$HF_BILL_TO\"}}")
fi
if [[ -n "${MAX_TURNS:-}" ]]; then AGENT_KWARGS+=(--ak "max_turns=$MAX_TURNS"); fi

TASK_ARGS=()
if [[ "$TASKS" != "all" ]]; then
  IFS=',' read -ra _tasks <<< "$TASKS"
  for t in "${_tasks[@]}"; do TASK_ARGS+=(-i "$t"); done
fi

# Preflight: dataset access and the inference route.
code=$(curl -s -o /dev/null -w "%{http_code}" -H "Authorization: Bearer $HF_TOKEN" \
  "$DATASET_URL/resolve/main/eval.yaml")
[[ "$code" == 200 ]] || { echo "No dataset access (HTTP $code): request access and enable 'Read access to contents of all public gated repos' on the token."; exit 1; }
resp=$(curl -s https://router.huggingface.co/v1/chat/completions \
  -H "Authorization: Bearer $HF_TOKEN" -H "Content-Type: application/json" ${BILL_HEADER[@]+"${BILL_HEADER[@]}"} \
  -d "{\"model\":\"$MODEL\",\"messages\":[{\"role\":\"user\",\"content\":\"ok\"}],\"max_tokens\":5}")
echo "$resp" | grep -q '"choices"' || { echo "Router call failed: $resp"; exit 1; }

# terminus-2 calls the model from the Harbor process through LiteLLM's OpenAI client.
export OPENAI_API_KEY="$HF_TOKEN"

JOB_NAME="${JOB_NAME:-ple-$(echo "$MODEL_ID" | tr '/:' '--')-$(date -u +%Y%m%d-%H%M%S)}"
mkdir -p "$JOBS_DIR"
echo "JOB_NAME=$JOB_NAME"

# Push each trial's trace + results/<job>.json as soon as it finishes.
LIVE_PID=""
if [[ -n "${TRACES_REPO:-}" ]]; then
  "${PY[@]}" -m harbor_hf.live --job-dir "$JOBS_DIR/$JOB_NAME" --repo "$TRACES_REPO" --watch &
  LIVE_PID=$!
fi

set +e
"${HARBOR[@]}" run \
  --repo "$DATASET_URL" ${TASK_ARGS[@]+"${TASK_ARGS[@]}"} \
  -e "$ENV_ARG" \
  -a terminus-2 \
  -m "openai/${MODEL}" \
  "${AGENT_KWARGS[@]}" \
  -k "$N_ATTEMPTS" -n "$N_CONCURRENT" \
  -o "$JOBS_DIR" --job-name "$JOB_NAME"
status=$?
set -e

if [[ -n "${TRACES_REPO:-}" ]]; then
  kill "$LIVE_PID" 2>/dev/null || true
  wait "$LIVE_PID" 2>/dev/null || true
  # Final sync (remaining trials + summary), then the full run archive.
  "${PY[@]}" -m harbor_hf.live --job-dir "$JOBS_DIR/$JOB_NAME" --repo "$TRACES_REPO" || status=1
  "${PY[@]}" -m harbor_hf.upload --job-dir "$JOBS_DIR/$JOB_NAME" --repo "$TRACES_REPO" \
    --replace-traces || status=1
fi
exit $status
