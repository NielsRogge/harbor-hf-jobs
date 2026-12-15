#!/usr/bin/env bash
# Launch a benchmark run (MODE=run, default; BENCHMARK=<profile name or YAML path>) or a
# regrade (MODE=regrade RUN=<job>) inside an HF CPU Job, so nothing depends on a laptop.
# The committed code at GIT_REF is shipped to the job as a base64 tar.xz in an env var
# (no GitHub access needed); sandboxes are separate HF Jobs created by harbor_hf.
#
# Usage: [harbor_hf.run env vars, see scripts/run_benchmark.sh] scripts/launch_job.sh
#   MODE           run | regrade (needs RUN, see scripts/regrade_job.sh) | selftest
#                  | lhtb-audit (scan the LHTB leaderboard for answer lookups, scripts/lhtb_audit.sh)
#                  | modal-cost (Modal sandbox cost of RUN="<job>...", harbor_hf/modal_cost.py)
#                  (MODE=lhtb still works: it means MODE=run BENCHMARK=lhtb)
#   BENCHMARK      a profile in harbor_hf/benchmarks/: ple (default) | lhtb | terminal-bench,
#                  or a YAML path (scripts/run_benchmark.sh -> python -m harbor_hf.run)
#   GGUF_REPO, GGUF_QUANT  serve a GGUF quant with llama-server inside the orchestrator job and
#                  run the benchmark against it (scripts/serve_llama.sh): the job then uses
#                  LLAMA_IMAGE (default: a pinned llama.cpp CUDA image) and a GPU JOB_FLAVOR
#                  (default: h200). LLAMA_CTX, LLAMA_PARALLEL, LLAMA_SAMPLING, LLAMA_ARGS pass through.
#   SGLANG_MODEL   serve a Hub model with SGLang using the serving kit in its repo
#                  (scripts/serve_sglang.sh; SGLANG_KIT, SGLANG_SERVE, SGLANG_ARGS pass through)
#   HF_TOKEN       defaults to the locally saved HF token
#   JUDGE_API_KEY  the judge's API key (passed as a job secret); else JUDGE_API_KEY_FILE:
#   JUDGE_API_KEY_FILE  file holding the judge's API key (default
#                  ~/.config/harbor-hf-jobs/judge_api_key); passed as a job secret if present
#   GIT_REF        commit to run (default: HEAD; the working tree must be clean)
#   JOB_FLAVOR     orchestrator flavor (default: cpu-basic)
#   JOB_TIMEOUT    (default: 8h; one trial can take 6h + grading)
#   HF_JOBS_NAMESPACE / HF_BILL_TO   namespace for the orchestrator job (default: HF_BILL_TO)
#   SANDBOX_BACKEND  hf (default: sandboxes are HF Jobs) | modal (Modal sandboxes; the orchestrator
#                  still runs here; MODAL_TOKEN_ID/MODAL_TOKEN_SECRET are passed as job secrets)
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
NAMESPACE="${HF_JOBS_NAMESPACE:-${HF_BILL_TO:-}}"
HF_TOKEN="${HF_TOKEN:-$(cat "${HF_HOME:-$HOME/.cache/huggingface}/token")}"

if [[ -z "${GIT_REF:-}" ]]; then
  if [[ -n "$(git -C "$REPO_ROOT" status --porcelain)" ]]; then
    echo "Uncommitted changes in $REPO_ROOT: commit them (the job runs a commit), or set GIT_REF."
    exit 1
  fi
  GIT_REF="$(git -C "$REPO_ROOT" rev-parse HEAD)"
fi
# Code only, xz-compressed: one argument may not exceed 128 KB (docs would not fit).
CODE_B64="$(git -C "$REPO_ROOT" archive --format=tar "$GIT_REF" -- harbor_hf scripts pyproject.toml README.md | xz -9e | base64 | tr -d '\n')"
# One argument may not exceed 128 KB: ship the archive in up to three env vars of <=120000 chars.
if (( ${#CODE_B64} > 360000 )); then echo "Code archive too large (${#CODE_B64} bytes)"; exit 1; fi
CODE_B64_1="${CODE_B64:120000:120000}"; CODE_B64_2="${CODE_B64:240000}"; CODE_B64="${CODE_B64:0:120000}"

ENV_ARGS=(-e "GIT_REF=$GIT_REF" -e "CODE_B64=$CODE_B64")
[[ -n "$CODE_B64_1" ]] && ENV_ARGS+=(-e "CODE_B64_1=$CODE_B64_1")
[[ -n "$CODE_B64_2" ]] && ENV_ARGS+=(-e "CODE_B64_2=$CODE_B64_2")
MODE="${MODE:-run}"
# Every benchmark is a profile in harbor_hf/benchmarks/, run by harbor_hf.run.
BENCHMARK="${BENCHMARK:-ple}"
if [[ "$MODE" == lhtb ]]; then MODE=run; BENCHMARK=lhtb; fi  # old spelling of BENCHMARK=lhtb
IMAGE=python:3.12
CODE_DIR=/app   # where the job unpacks this repo (the llama.cpp images keep their binaries in /app)
case "$MODE" in
  run) ENTRY=scripts/run_benchmark.sh
       if [[ -n "${GGUF_REPO:-}" ]]; then
         : "${GGUF_QUANT:?GGUF_REPO needs GGUF_QUANT (e.g. UD-IQ1_S)}"
         ENTRY=scripts/serve_llama.sh
         IMAGE="${LLAMA_IMAGE:-ghcr.io/ggml-org/llama.cpp:full-cuda-b13119}"
         JOB_FLAVOR="${JOB_FLAVOR:-h200}"
         CODE_DIR=/work
       elif [[ -n "${SGLANG_MODEL:-}" ]]; then
         ENTRY=scripts/serve_sglang.sh
         # lmsysorg/sglang:v0.5.16-cu130, the digest RecursiveSI/flint-v1.1's kit was validated with
         IMAGE="${SGLANG_IMAGE:-lmsysorg/sglang@sha256:7b6a35df9839fd593a94a1eaee82d7777f472225d9f3ad1f8a2e0cb2bd1785d0}"
         JOB_FLAVOR="${JOB_FLAVOR:-h200}"
         CODE_DIR=/work
       elif [[ -n "${VLLM_MODEL:-}" ]]; then
         ENTRY=scripts/serve_vllm.sh
         IMAGE="${VLLM_IMAGE:-vllm/vllm-openai:qwen4}"
         JOB_FLAVOR="${JOB_FLAVOR:-h200}"
         CODE_DIR=/work
       fi ;;
  regrade) ENTRY=scripts/regrade_job.sh; : "${RUN:?MODE=regrade needs RUN=<job name>}" ;;
  selftest) ENTRY=scripts/selftest.sh ;;
  modal-selftest) ENTRY=scripts/modal_selftest.sh; SANDBOX_BACKEND=modal ;;
  modal-cost) ENTRY=scripts/modal_cost.sh; SANDBOX_BACKEND=modal; : "${RUN:?MODE=modal-cost needs RUN=<job name(s)>}" ;;
  lhtb-audit) ENTRY=scripts/lhtb_audit.sh ;;
  *) echo "MODE must be run, regrade, selftest, lhtb-audit or modal-cost"; exit 1 ;;
esac
ENV_ARGS+=(-e "ENTRY=$ENTRY" -e "CODE_DIR=$CODE_DIR")
ENV_ARGS+=(-e "BENCHMARK=$BENCHMARK")
for v in TASKS MODEL_ID PROVIDER N_ATTEMPTS N_CONCURRENT MAX_TURNS HF_BILL_TO TRACES_REPO \
         RUN ARCHIVE ERROR_TYPE JUDGE_BASE_URL JUDGE_MODEL DATASET_REVISION WORLD_IMAGE_TAG \
         HF_JOBS_IMAGE_TEMPLATE HF_JOBS_REPLAY_IMAGE_TEMPLATE HF_JOBS_BASE_IMAGES HF_JOBS_SERVICE_PORTS \
         HF_JOBS_FLAVOR AGENT CODEX_VERSION REASONING_EFFORT TB_REVISION BUILD_TIMEOUT_MULTIPLIER JOB_NAME \
         AGENT_TIMEOUT LHTB_CHECKPOINT_INTERVAL_SEC LHTB_DATASET MAX_INPUT_TOKENS PRICE_IN PRICE_OUT \
         HF_JOBS_NETWORK_FALSE HF_JOBS_MAX_PARALLEL_STARTS HF_JOBS_START_ATTEMPTS HF_JOBS_PRIVATE_PULL \
         MODAL_SANDBOX_TIMEOUT_SEC MODAL_SANDBOX_IDLE_TIMEOUT_SEC MAX_TOKENS LHTB_CONTINUATION LB_REPO \
         HF_JOBS_URL_DENYLIST LHTB_URL_FILTER SKIP_UNSUPPORTED HF_RELAY_REASONING_PASSBACK HF_RELAY_TEXT_ONLY \
         SANDBOX_BACKEND MODAL_COST_SINCE MODAL_APP MODAL_PREBUILD MODAL_PREBUILD_CONCURRENCY \
         MODAL_PREBUILD_ONLY LHTB_TASK_IMAGES HF_JOBS_TASK_IMAGE_TEMPLATE HF_JOBS_PREFIX_IMAGE_TEMPLATE \
         MSWEA_VERSION INTERLEAVED_THINKING HF_JOBS_VERIFIER_NETWORK GGUF_REPO GGUF_QUANT GGUF_SUBDIR \
         GGUF_NGRAM VLLM_MODEL VLLM_MAX_LEN VLLM_MAX_SEQS VLLM_ARGS VLLM_METRICS_INTERVAL SGLANG_MODEL \
         SGLANG_KIT SGLANG_SERVE SGLANG_ARGS SGLANG_METRICS_INTERVAL LLAMA_CTX LLAMA_PARALLEL LLAMA_SAMPLING \
         LLAMA_ARGS TIMEOUT_MULTIPLIER LLAMA_BENCH LLAMA_BENCH_ARGS LLAMA_BENCH_SCRIPT DIAG_TRAJECTORY \
         DIAG_POINTS DIAG_SAMPLES DIAG_NEEDLE_SIZES DIAG_REF_MODEL DIAG_SPEED DIAG_CONCURRENCY \
         GGML_CUDA_DISABLE_GRAPHS LLAMA_METRICS_INTERVAL MODEL_BASE_URL DEEPSWE_REVISION RESUME_FROM; do
  if [[ -n "${!v:-}" ]]; then ENV_ARGS+=(-e "$v=${!v}"); fi
done
if [[ -n "$NAMESPACE" ]]; then ENV_ARGS+=(-e "HF_JOBS_NAMESPACE=$NAMESPACE"); fi

# The token goes through a 0600 file so it never appears in the process list.
secrets_file=$(mktemp)
trap 'rm -f "$secrets_file"' EXIT
chmod 600 "$secrets_file"
printf 'HF_TOKEN=%s\n' "$HF_TOKEN" > "$secrets_file"
JUDGE_KEY_FILE="${JUDGE_API_KEY_FILE:-$HOME/.config/harbor-hf-jobs/judge_api_key}"
if [[ -n "${JUDGE_API_KEY:-}" ]]; then
  printf 'JUDGE_API_KEY=%s\n' "$JUDGE_API_KEY" >> "$secrets_file"
  echo "Judge key: passing JUDGE_API_KEY from the environment as a job secret"
elif [[ -s "$JUDGE_KEY_FILE" ]]; then
  printf 'JUDGE_API_KEY=%s\n' "$(tr -d '[:space:]' < "$JUDGE_KEY_FILE")" >> "$secrets_file"
  echo "Judge key: passing $JUDGE_KEY_FILE as a job secret"
fi

# SANDBOX_BACKEND=modal: Modal credentials go through the same 0600 secrets file.
if [[ "${SANDBOX_BACKEND:-hf}" == modal ]]; then
  : "${MODAL_TOKEN_ID:?SANDBOX_BACKEND=modal needs MODAL_TOKEN_ID}" "${MODAL_TOKEN_SECRET:?and MODAL_TOKEN_SECRET}"
  printf 'MODAL_TOKEN_ID=%s\nMODAL_TOKEN_SECRET=%s\n' "$MODAL_TOKEN_ID" "$MODAL_TOKEN_SECRET" >> "$secrets_file"
  echo "Sandboxes: Modal (credentials passed as job secrets)"
fi

read -r -d '' JOB_SCRIPT <<'EOF' || true
set -euo pipefail
apt-get update -qq >/dev/null && apt-get install -y -qq git-lfs >/dev/null
git lfs install >/dev/null
git config --global credential.helper store
printf 'https://user:%s@huggingface.co\n' "$HF_TOKEN" > ~/.git-credentials
chmod 600 ~/.git-credentials
mkdir -p "$CODE_DIR" && printf '%s' "$CODE_B64" "${CODE_B64_1:-}" "${CODE_B64_2:-}" | base64 -d | tar -xJ -C "$CODE_DIR" && unset CODE_B64 CODE_B64_1 CODE_B64_2
echo "Running harbor-hf-jobs @ $GIT_REF"
EXTRA=""; [[ "${SANDBOX_BACKEND:-hf}" == modal ]] && EXTRA="[modal]"
# --break-system-packages: the llama.cpp images are Ubuntu 24.04 (PEP 668)
cd "$CODE_DIR" && (pip install -q uv 2>/dev/null || pip install -q --break-system-packages uv)
if [[ -n "${VLLM_MODEL:-}" || -n "${SGLANG_MODEL:-}" ]]; then
  # Keep Harbor's dependencies out of the image's Python, which runs vLLM / SGLang.
  export HARBOR_VENV=/opt/harbor-venv
  uv venv -q "$HARBOR_VENV" && VIRTUAL_ENV="$HARBOR_VENV" uv pip install -q "$CODE_DIR$EXTRA"
else
  uv pip install --system --break-system-packages -q "$CODE_DIR$EXTRA"
fi
JOBS_DIR="$CODE_DIR/jobs" exec bash "$ENTRY"
EOF

NS_ARGS=()
if [[ -n "$NAMESPACE" ]]; then NS_ARGS=(--namespace "$NAMESPACE"); fi
hf jobs run --detach \
  --flavor "${JOB_FLAVOR:-cpu-basic}" --timeout "${JOB_TIMEOUT:-8h}" \
  ${NS_ARGS[@]+"${NS_ARGS[@]}"} \
  --label "harbor-orchestrator=$([[ $MODE == lhtb-audit ]] && echo lhtb || echo "$BENCHMARK")" --label "mode=$MODE" --label "git-ref=${GIT_REF:0:12}" \
  --secrets-file "$secrets_file" \
  "${ENV_ARGS[@]}" \
  "$IMAGE" bash -c "$JOB_SCRIPT"
