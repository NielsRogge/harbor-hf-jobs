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
#   EXL3_MODEL     serve an EXL3 quant with ExLlamaV3 behind TabbyAPI (scripts/serve_tabby.sh;
#                  EXL3_TEMPLATE and TABBY_* pass through) in the python:3.12 image on a GPU flavor
#   SGLANG_MODEL   serve a Hub model with SGLang using the serving kit in its repo
#                  (scripts/serve_sglang.sh; SGLANG_KIT, SGLANG_SERVE, SGLANG_ARGS pass through)
#   BASALT_MODEL / STRATA_MODEL  serve a .basalt / .strata pack with that engine (scripts/serve_basalt.sh,
#                  scripts/serve_strata.sh; BASALT_* / STRATA_* pass through) on an RTX PRO 6000 (Blackwell-only engines)
#   HF_TOKEN       defaults to the locally saved HF token
#   JUDGE_API_KEY  the judge's API key (passed as a job secret); else JUDGE_API_KEY_FILE:
#   JUDGE_API_KEY_FILE  file holding the judge's API key (default
#                  ~/.config/harbor-hf-jobs/judge_api_key); passed as a job secret if present
#   EVAL_ANTHROPIC_API_KEY / EVAL_OPENAI_API_KEY  the evaluation key of a frontier API row (PROVIDER=anthropic |
#                  openai), passed as a job secret under that name (fallback: ANTHROPIC_API_KEY / OPENAI_API_KEY);
#                  such a row also needs MAX_USD, the job's hard spend cap (harbor_hf/frontier.py)
#   GIT_REF        commit to run (default: HEAD; the working tree must be clean)
#   SANDBOX        hf-jobs (default) | modal | e2b | daytona (Harbor's own backends); the
#                  provider's credentials (MODAL_TOKEN_ID + MODAL_TOKEN_SECRET, E2B_API_KEY,
#                  DAYTONA_API_KEY) are read from the environment and passed as job secrets
#   JOB_FLAVOR     orchestrator flavor (default: cpu-basic)
#   JOB_TIMEOUT    (default: 8h; one trial can take 6h + grading)
#   HF_JOBS_NAMESPACE / HF_BILL_TO   namespace for the orchestrator job (default: HF_BILL_TO)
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
# Code only, xz-compressed, in 100 KB pieces CODE_B64_0, CODE_B64_1, ... in an env file: Jobs
# refuses an env var over 128 KiB (and Linux an argument that long). pyproject.toml declares no
# readme, so the install does not need README.md.
# Only what jobs run goes in: the pathspecs of scripts/job_archive.txt (at GIT_REF; the working tree's
# list for an older commit without one). gpu_queue.py submit sends this archive with the queue in one
# request, which HF Jobs caps at ~256 KiB, so local-only code (image builds, launchers, scoring, Space
# and leaderboard publishing) stays out.
# scripts/job_archive.py (the working tree's, for any GIT_REF) builds it: git archive of those paths, comments
# and most docstrings blanked (line numbers kept), xz -9e, base64. PYTHON: an interpreter with PyYAML.
CODE_B64="$("${PYTHON:-python3}" "$REPO_ROOT/scripts/job_archive.py" "$GIT_REF")"
[[ -n "$CODE_B64" ]] || { echo "scripts/job_archive.py built no archive"; exit 1; }
code_env_file=$(mktemp); trap 'rm -f "$code_env_file"' EXIT
for ((i = 0; i * 100000 < ${#CODE_B64}; i++)); do
  printf 'CODE_B64_%d=%s\n' "$i" "${CODE_B64:i*100000:100000}" >> "$code_env_file"
done

ENV_ARGS=(-e "GIT_REF=$GIT_REF" --env-file "$code_env_file")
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
       elif [[ -n "${EXL3_MODEL:-}" ]]; then
         ENTRY=scripts/serve_tabby.sh
         JOB_FLAVOR="${JOB_FLAVOR:-rtx-pro-6000}"
         CODE_DIR=/work
       elif [[ -n "${SGLANG_MODEL:-}" ]]; then
         ENTRY=scripts/serve_sglang.sh
         # lmsysorg/sglang:v0.5.16-cu130, the digest RecursiveSI/flint-v1.1's kit was validated with
         IMAGE="${SGLANG_IMAGE:-lmsysorg/sglang@sha256:7b6a35df9839fd593a94a1eaee82d7777f472225d9f3ad1f8a2e0cb2bd1785d0}"
         JOB_FLAVOR="${JOB_FLAVOR:-h200}"
         CODE_DIR=/work
       elif [[ -n "${BASALT_MODEL:-}" || -n "${STRATA_MODEL:-}" ]]; then
         # Basalt and Strata: Blackwell / CUDA 13 engines with their own servers (scripts/serve_basalt.sh, serve_strata.sh),
         # run in the llama.cpp image for its Ubuntu 24.04 and Python
         ENTRY=scripts/serve_strata.sh
         [[ -n "${BASALT_MODEL:-}" ]] && ENTRY=scripts/serve_basalt.sh
         IMAGE="${ENGINE_IMAGE:-ghcr.io/ggml-org/llama.cpp:full-cuda-b13119}"
         JOB_FLAVOR="${JOB_FLAVOR:-rtx-pro-6000}"
         CODE_DIR=/work
       elif [[ -n "${FERMION_MODEL:-}" ]]; then
         ENTRY=scripts/serve_fermion.sh
         IMAGE="${FERMION_IMAGE:-vllm/vllm-openai:nightly-5abeebdb5b181f4c625f00d58ae0cabb58c179d0}"
         JOB_FLAVOR="${JOB_FLAVOR:-rtx-pro-6000}"
         CODE_DIR=/work
       elif [[ -n "${VLLM_MODEL:-}" ]]; then
         ENTRY=scripts/serve_vllm.sh
         IMAGE="${VLLM_IMAGE:-vllm/vllm-openai:qwen4}"
         JOB_FLAVOR="${JOB_FLAVOR:-h200}"
         CODE_DIR=/work
       fi ;;
  regrade) ENTRY=scripts/regrade_job.sh; : "${RUN:?MODE=regrade needs RUN=<job name>}" ;;
  selftest) ENTRY=scripts/selftest.sh ;;
  modal-selftest) ENTRY=scripts/modal_selftest.sh; SANDBOX=modal ;;
  modal-cost) ENTRY=scripts/modal_cost.sh; SANDBOX=modal; : "${RUN:?MODE=modal-cost needs RUN=<job name(s)>}" ;;
  lhtb-audit) ENTRY=scripts/lhtb_audit.sh ;;
  *) echo "MODE must be run, regrade, selftest, lhtb-audit or modal-cost"; exit 1 ;;
esac
# In-sandbox agents (codex, claude-code, mini-swe-agent) with a self-hosted model: the task
# sandboxes are other jobs, so the server's port is exposed on the jobs domain (HF-token auth) and
# each sandbox's relay reaches it there (scripts/serve_*.sh, harbor_hf/run.py).
EXPOSE_ARGS=()
# AutomationBench with Pi (AGENT=pi) runs Pi inside this job, next to the server: nothing to expose.
if [[ "$ENTRY" == scripts/serve_* && "${AGENT:-terminus-2}" =~ ^(codex|claude-code|mini-swe-agent|pi)$ && "$BENCHMARK" != automationbench ]]; then
  EXPOSE_ARGS=(--expose 8080); ENV_ARGS+=(-e "SERVE_EXPOSED=1")
fi
# AutomationBench (evals/api/local.py) calls the served model with native tool calls: vLLM needs its tool-call parser.
[[ "$BENCHMARK" == automationbench ]] && ENV_ARGS+=(-e "SERVE_TOOLS=1")
ENV_ARGS+=(-e "ENTRY=$ENTRY" -e "CODE_DIR=$CODE_DIR")
ENV_ARGS+=(-e "BENCHMARK=$BENCHMARK")
for v in TASKS MODEL_ID PROVIDER N_ATTEMPTS N_CONCURRENT MAX_TURNS HF_BILL_TO TRACES_REPO \
         RUN ARCHIVE ERROR_TYPE JUDGE_BASE_URL JUDGE_MODEL DATASET_REVISION WORLD_IMAGE_TAG \
         HF_JOBS_IMAGE_TEMPLATE HF_JOBS_REPLAY_IMAGE_TEMPLATE HF_JOBS_BASE_IMAGES HF_JOBS_SERVICE_PORTS HF_JOBS_FLAVOR HF_JOBS_TASK_FLAVORS \
         AGENT CODEX_VERSION MSWEA_VERSION CC_VERSION PI_VERSION PI_CONTEXT_WINDOW PI_MAX_TOKENS PI_RESERVE_TOKENS PI_KEEP_RECENT_TOKENS PI_EMPTY_NUDGES PI_UNPARSED_RETRIES STRIP_GIT_HISTORY CC_MAX_OUTPUT_TOKENS CC_AUTO_COMPACT_WINDOW REASONING_EFFORT INTERLEAVED_THINKING REASONING_HISTORY REASONING_HISTORY_MODE REASONING_EFFORT_MODE TB_REVISION TBS_REVISION BUILD_TIMEOUT_MULTIPLIER JOB_NAME \
         AGENT_TIMEOUT LHTB_CHECKPOINT_INTERVAL_SEC LHTB_DATASET MAX_INPUT_TOKENS PRICE_IN PRICE_OUT \
         HF_JOBS_NETWORK_FALSE HF_JOBS_VERIFIER_NETWORK HF_JOBS_MAX_PARALLEL_STARTS \
         HF_JOBS_START_ATTEMPTS MAX_TOKENS LHTB_CONTINUATION LB_REPO HF_JOBS_URL_DENYLIST \
         LHTB_URL_FILTER SKIP_UNSUPPORTED HF_RELAY_REASONING_PASSBACK LHTB_TASK_IMAGES \
         HF_JOBS_TASK_IMAGE_TEMPLATE HF_JOBS_PREFIX_IMAGE_TEMPLATE GGUF_REPO GGUF_REVISION GGUF_QUANT GGUF_SUBDIR LLAMA_BUILD_REPO LLAMA_BUILD_FILE LLAMA_CHAT_TEMPLATE \
         GGUF_NGRAM GGUF_MMPROJ GGUF_MMPROJ_REPO GGUF_MMPROJ_REVISION TABBY_VISION HLE_NO_IMAGES HLE_MAX_TOKENS HLE_ATTEMPT HLE_RUN_TAG GGUF_PLE VLLM_DOWNLOAD VLLM_REVISION VLLM_UNPACK VLLM_GIT_REPO VLLM_GIT_REF VLLM_PRECOMPILED_COMMIT VLLM_MODEL VLLM_MAX_LEN VLLM_MAX_SEQS VLLM_ARGS VLLM_METRICS_INTERVAL LLAMA_CTX \
         LLAMA_PARALLEL LLAMA_SAMPLING LLAMA_ARGS VLLM_TOOL_PARSER TIMEOUT_MULTIPLIER LLAMA_BENCH \
         LLAMA_BENCH_ARGS LLAMA_BENCH_SCRIPT LLAMA_PREBENCH_ARGS DIAG_TRAJECTORY DIAG_POINTS DIAG_SAMPLES \
         DIAG_NEEDLE_SIZES DIAG_REF_MODEL DIAG_SPEED DIAG_CONCURRENCY GGML_CUDA_DISABLE_GRAPHS \
         LLAMA_METRICS_INTERVAL MODEL_BASE_URL DEEPSWE_REVISION RESUME_FROM GGUF_DRAFT GGUF_DRAFT_REPO FERMION_MODEL FERMION_REPO FERMION_VERSION FERMION_CTX FERMION_ARGS FERMION_KV FERMION_PARALLEL FERMION_PREBENCH_ARGS VLLM_PREBENCH_ARGS FERMION_TOOL_ARGS_REPAIR FERMION_TOOL_LOOP_CUT FERMION_SSE_KEEPALIVE_S SGLANG_MODEL \
         BASALT_MODEL BASALT_FILE BASALT_REVISION BASALT_VERSION BASALT_CTX BASALT_PARALLEL BASALT_KV BASALT_SPEC BASALT_SAMPLING BASALT_ANSWER_ROOM BASALT_ARGS BASALT_PREBENCH_ARGS \
         STRATA_MODEL STRATA_FAMILY STRATA_PACK STRATA_VERSION STRATA_CTX STRATA_PARALLEL STRATA_ARGS STRATA_RUN_CONFIG STRATA_PREBENCH_ARGS \
         SGLANG_KIT SGLANG_SERVE SGLANG_ARGS SGLANG_METRICS_INTERVAL EXL3_MODEL EXL3_TEMPLATE \
         EXL3_WHEEL EXL3_WHEEL_SHA256 EXL3_REVISION EXL3_SUBDIR TABBY_CTX TABBY_PARALLEL TABBY_CACHE_MODE TABBY_DRAFT_MODE TABBY_REF \
         TABBY_SAMPLING TABBY_PREBENCH_ARGS SANDBOX \
         E2B_SANDBOX_TIMEOUT_SEC HF_JOBS_PRIVATE_PULL MODAL_SANDBOX_TIMEOUT_SEC \
         MODAL_SANDBOX_IDLE_TIMEOUT_SEC HF_RELAY_TEXT_ONLY MODAL_COST_SINCE HF_JOBS_RUN_ATTEMPTS HF_JOBS_IDLE_TIMEOUT LIMIT AB_MAX_TOKENS \
         MAX_USD PI_CACHE_RETENTION; do
  if [[ -n "${!v:-}" ]]; then ENV_ARGS+=(-e "$v=${!v}"); fi
done
if [[ -n "$NAMESPACE" ]]; then ENV_ARGS+=(-e "HF_JOBS_NAMESPACE=$NAMESPACE"); fi

# The token goes through a 0600 file so it never appears in the process list.
secrets_file=$(mktemp)
trap 'rm -f "$secrets_file" "$code_env_file"' EXIT
chmod 600 "$secrets_file"
printf 'HF_TOKEN=%s\n' "$HF_TOKEN" > "$secrets_file"
case "${SANDBOX:-hf-jobs}" in
  hf-jobs) PROVIDER_SECRETS=() ;;
  modal) PROVIDER_SECRETS=(MODAL_TOKEN_ID MODAL_TOKEN_SECRET) ;;
  e2b) PROVIDER_SECRETS=(E2B_API_KEY) ;;
  daytona) PROVIDER_SECRETS=(DAYTONA_API_KEY) ;;
  *) echo "SANDBOX must be hf-jobs, modal, e2b or daytona"; exit 1 ;;
esac
for v in ${PROVIDER_SECRETS[@]+"${PROVIDER_SECRETS[@]}"}; do
  : "${!v:?SANDBOX=$SANDBOX needs $v in the environment}"
  printf '%s=%s\n' "$v" "${!v}" >> "$secrets_file"
done
JUDGE_KEY_FILE="${JUDGE_API_KEY_FILE:-$HOME/.config/harbor-hf-jobs/judge_api_key}"
if [[ -n "${JUDGE_API_KEY:-}" ]]; then
  printf 'JUDGE_API_KEY=%s\n' "$JUDGE_API_KEY" >> "$secrets_file"
  echo "Judge key: passing JUDGE_API_KEY from the environment as a job secret"
elif [[ -s "$JUDGE_KEY_FILE" ]]; then
  printf 'JUDGE_API_KEY=%s\n' "$(tr -d '[:space:]' < "$JUDGE_KEY_FILE")" >> "$secrets_file"
  echo "Judge key: passing $JUDGE_KEY_FILE as a job secret"
fi
# Frontier API rows (PROVIDER=anthropic | openai, harbor_hf/frontier.py): the evaluation key goes as a per-job secret, as
# JUDGE_API_KEY, under its EVAL_ name. EVAL_ANTHROPIC_API_KEY / EVAL_OPENAI_API_KEY; ANTHROPIC_API_KEY / OPENAI_API_KEY only as
# a fallback (in a shell that runs Claude Code, ANTHROPIC_API_KEY can be Claude Code's own key: set the EVAL_ name). A queue
# build (GPU_QUEUE_CAPTURE) never carries it: these rows are launched by hand (scripts/frontier_api.py), with MAX_USD.
case "${PROVIDER:-}" in
  anthropic) EVAL_KEY_VAR=EVAL_ANTHROPIC_API_KEY; EVAL_FALLBACK_VAR=ANTHROPIC_API_KEY ;;
  openai) EVAL_KEY_VAR=EVAL_OPENAI_API_KEY; EVAL_FALLBACK_VAR=OPENAI_API_KEY ;;
  *) EVAL_KEY_VAR="" ;;
esac
if [[ -n "$EVAL_KEY_VAR" && -z "${MODEL_BASE_URL:-}" && -z "${GPU_QUEUE_CAPTURE:-}" ]]; then
  eval_key="${!EVAL_KEY_VAR:-}"
  if [[ -z "$eval_key" && -n "${!EVAL_FALLBACK_VAR:-}" ]]; then
    eval_key="${!EVAL_FALLBACK_VAR}"
    echo "Evaluation key: $EVAL_KEY_VAR is unset, using $EVAL_FALLBACK_VAR (fallback)"
  fi
  [[ -n "$eval_key" ]] || { echo "PROVIDER=$PROVIDER needs $EVAL_KEY_VAR (or $EVAL_FALLBACK_VAR) in the environment"; exit 1; }
  [[ -n "${MAX_USD:-}" ]] || { echo "PROVIDER=$PROVIDER needs MAX_USD, the job's hard spend cap in USD"; exit 1; }
  printf '%s=%s\n' "$EVAL_KEY_VAR" "$eval_key" >> "$secrets_file"
  unset eval_key
  echo "Evaluation key: passing $EVAL_KEY_VAR as a job secret (spend cap \$$MAX_USD)"
fi


read -r -d '' JOB_SCRIPT <<'EOF' || true
set -euo pipefail
apt-get update -qq >/dev/null && apt-get install -y -qq git-lfs >/dev/null
git lfs install >/dev/null
git config --global credential.helper store
printf 'https://user:%s@huggingface.co\n' "$HF_TOKEN" > ~/.git-credentials
chmod 600 ~/.git-credentials
mkdir -p "$CODE_DIR" && for i in $(seq 0 99); do v=CODE_B64_$i; [[ -n "${!v:-}" ]] || break; printf '%s' "${!v}"; done \
  | base64 -d | tar -xJ -C "$CODE_DIR"
unset $(compgen -v CODE_B64_)
echo "Running harbor-hf-jobs @ $GIT_REF"
# Harbor's own sandbox backends (SANDBOX=modal | e2b | daytona) need the providers extra.
PKG="$CODE_DIR"; [[ "${SANDBOX:-hf-jobs}" != hf-jobs ]] && PKG="$CODE_DIR[providers]"
# --break-system-packages: the llama.cpp images are Ubuntu 24.04 (PEP 668)
cd "$CODE_DIR" && (pip install -q uv 2>/dev/null || pip install -q --break-system-packages uv)
if [[ -n "${VLLM_MODEL:-}" || -n "${SGLANG_MODEL:-}" || -n "${FERMION_MODEL:-}" ]]; then
  # Keep Harbor's dependencies out of the image's Python, which runs vLLM / SGLang / fermion.
  export HARBOR_VENV=/opt/harbor-venv
  uv venv -q "$HARBOR_VENV" && VIRTUAL_ENV="$HARBOR_VENV" uv pip install -q "$PKG"
else
  uv pip install --system --break-system-packages -q "$PKG"
fi
JOBS_DIR="$CODE_DIR/jobs" exec bash "$ENTRY"
EOF

NS_ARGS=()
if [[ -n "$NAMESPACE" ]]; then NS_ARGS=(--namespace "$NAMESPACE"); fi
hf jobs run --detach \
  --flavor "${JOB_FLAVOR:-cpu-basic}" --timeout "${JOB_TIMEOUT:-8h}" \
  ${NS_ARGS[@]+"${NS_ARGS[@]}"} \
  --label "harbor-orchestrator=$([[ $MODE == lhtb-audit ]] && echo lhtb || echo "$BENCHMARK")" --label "mode=$MODE" --label "sandbox=${SANDBOX:-hf-jobs}" --label "git-ref=${GIT_REF:0:12}" \
  --secrets-file "$secrets_file" \
  ${EXPOSE_ARGS[@]+"${EXPOSE_ARGS[@]}"} "${ENV_ARGS[@]}" \
  "$IMAGE" bash -c "$JOB_SCRIPT"
