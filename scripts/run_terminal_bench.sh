#!/usr/bin/env bash
# Run a model (via HF Inference Providers) on Terminal-Bench with Harbor + terminus-2,
# sandboxed on HF Jobs. Works locally and inside an HF Job
# (BENCHMARK=terminal-bench scripts/launch_job.sh).
#
# The tasks come from the Hub mirror https://huggingface.co/datasets/harborframework/terminal-bench,
# pinned to a release tag. Only tasks the HF Jobs backend can run are selected by default
# (`python -m harbor_hf.compat <tasks dir>` lists the others and why: docker-compose
# sidecars, GPUs, multi-stage builds).
#
# Usage: HF_TOKEN=... [env vars] scripts/run_terminal_bench.sh
#   TASKS          comma-separated task ids, "supported" (default) or "all"
#   TB_REVISION    dataset tag or commit                (default: v4.1.0)
#   MODEL_ID       model repo id                        (default: thinkingmachines/Inkling-2-Mini)
#   PROVIDER       Inference Provider                   (default: deepinfra)
#   N_ATTEMPTS     runs per task                        (default: 1)
#   N_CONCURRENT   trials in parallel                   (default: 8)
#   MAX_TURNS      cap on terminus-2 turns              (default: unset = until timeout)
#   BUILD_TIMEOUT_MULTIPLIER  environment build/start timeout multiplier (default: 3;
#                  replaying a Dockerfile in a sandbox is slower than a cached docker build)
#   HF_BILL_TO     org billed for inference; also the default HF_JOBS_NAMESPACE
#   TRACES_REPO    private dataset to upload traces + run archive to (new files only)
#   JOBS_DIR       where Harbor writes results          (default: ./jobs)
set -euo pipefail

TASKS="${TASKS:-supported}"
TB_REPO="harborframework/terminal-bench"
TB_REVISION="${TB_REVISION:-v4.1.0}"
MODEL_ID="${MODEL_ID:-thinkingmachines/Inkling-2-Mini}"
PROVIDER="${PROVIDER:-deepinfra}"
MODEL="${MODEL_ID}:${PROVIDER}"
N_ATTEMPTS="${N_ATTEMPTS:-1}"
N_CONCURRENT="${N_CONCURRENT:-8}"
JOBS_DIR="${JOBS_DIR:-jobs}"
REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"

: "${HF_TOKEN:?Set HF_TOKEN}"
export HF_TOKEN

if command -v harbor >/dev/null 2>&1 && python3 -c "import harbor_hf" 2>/dev/null; then
  HARBOR=(harbor)
  PY=(python3)
else
  HARBOR=(uvx --from harbor==0.20.0 --with huggingface_hub==2.4.0 harbor)
  PY=(uvx --from harbor==0.20.0 --with huggingface_hub==2.4.0 python)
fi
export PYTHONPATH="${REPO_ROOT}${PYTHONPATH:+:$PYTHONPATH}"
export HF_JOBS_NAMESPACE="${HF_JOBS_NAMESPACE:-${HF_BILL_TO:-}}"

BILL_HEADER=()
AGENT_KWARGS=(--ak api_base=https://router.huggingface.co/v1)
if [[ -n "${HF_BILL_TO:-}" ]]; then
  BILL_HEADER=(-H "X-HF-Bill-To: $HF_BILL_TO")
  AGENT_KWARGS+=(--ak "llm_kwargs={\"extra_headers\":{\"X-HF-Bill-To\":\"$HF_BILL_TO\"}}")
fi
if [[ -n "${MAX_TURNS:-}" ]]; then AGENT_KWARGS+=(--ak "max_turns=$MAX_TURNS"); fi

# Tasks at the pinned revision (Harbor 0.20.0 can't pin a ref of a Hub repo URL).
DATA_DIR="$JOBS_DIR/terminal-bench-$TB_REVISION"
"${PY[@]}" - "$TB_REPO" "$TB_REVISION" "$DATA_DIR" <<'EOF'
import sys
from huggingface_hub import snapshot_download
repo, rev, out = sys.argv[1:]
path = snapshot_download(repo, repo_type="dataset", revision=rev, local_dir=out,
                         allow_patterns=["tasks/**", "registry.json"])
print(f"Terminal-Bench {rev} -> {path}")
EOF
"${PY[@]}" -m harbor_hf.compat "$DATA_DIR/tasks"
case "$TASKS" in
  supported) TASKS="$("${PY[@]}" -m harbor_hf.compat "$DATA_DIR/tasks" --ids 2>/dev/null)" ;;
  all) TASKS="" ;;
esac
TASK_ARGS=()
if [[ -n "$TASKS" ]]; then
  IFS=',' read -ra _tasks <<< "$TASKS"
  for t in "${_tasks[@]}"; do TASK_ARGS+=(-i "$t"); done
  echo "Tasks (${#_tasks[@]}): $TASKS"
fi

# Preflight: the inference route.
resp=$(curl -s https://router.huggingface.co/v1/chat/completions \
  -H "Authorization: Bearer $HF_TOKEN" -H "Content-Type: application/json" ${BILL_HEADER[@]+"${BILL_HEADER[@]}"} \
  -d "{\"model\":\"$MODEL\",\"messages\":[{\"role\":\"user\",\"content\":\"ok\"}],\"max_tokens\":200}")
echo "$resp" | grep -q '"choices"' || { echo "Router call failed: $resp"; exit 1; }

# terminus-2 calls the model from the Harbor process through LiteLLM's OpenAI client.
export OPENAI_API_KEY="$HF_TOKEN"

# The random suffix keeps two runs launched in the same second from sharing a name
# (and colliding on runs/<job>.tar.gz in the traces repo).
JOB_NAME="${JOB_NAME:-tb-${TB_REVISION}-$(echo "$MODEL_ID" | tr '/:' '--')-$(date -u +%Y%m%d-%H%M%S)-$(od -An -N3 -tx1 /dev/urandom | tr -d ' \n')}"
mkdir -p "$JOBS_DIR"
echo "JOB_NAME=$JOB_NAME"

LIVE_PID=""
if [[ -n "${TRACES_REPO:-}" ]]; then
  "${PY[@]}" -m harbor_hf.live --job-dir "$JOBS_DIR/$JOB_NAME" --repo "$TRACES_REPO" --watch &
  LIVE_PID=$!
fi

set +e
"${HARBOR[@]}" run \
  -p "$DATA_DIR/tasks" ${TASK_ARGS[@]+"${TASK_ARGS[@]}"} \
  -e harbor_hf.hf_jobs:HFJobsEnvironment \
  -a terminus-2 \
  -m "openai/${MODEL}" \
  "${AGENT_KWARGS[@]}" \
  -k "$N_ATTEMPTS" -n "$N_CONCURRENT" \
  --environment-build-timeout-multiplier "${BUILD_TIMEOUT_MULTIPLIER:-3}" \
  -o "$JOBS_DIR" --job-name "$JOB_NAME" \
  --yes
status=$?
set -e

if [[ -n "${TRACES_REPO:-}" ]]; then
  kill "$LIVE_PID" 2>/dev/null || true
  wait "$LIVE_PID" 2>/dev/null || true
  "${PY[@]}" -m harbor_hf.live --job-dir "$JOBS_DIR/$JOB_NAME" --repo "$TRACES_REPO" || status=1
  "${PY[@]}" -m harbor_hf.upload --job-dir "$JOBS_DIR/$JOB_NAME" --repo "$TRACES_REPO" \
    --replace-traces || status=1
fi
exit $status
