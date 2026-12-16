#!/usr/bin/env bash
# Terminal-Bench-Science with Artificial Analysis's setup
# (https://artificialanalysis.ai/methodology/intelligence-benchmarking#terminal-bench-science):
# mini-swe-agent, at most 1,000 steps, its default 30 s limit per shell command, the tasks' own
# time limits, 3 attempts per task (pass@1 averaged), every task the backend runs.
#
#   scripts/tbs_aa.sh [LABEL ...]       # default: every run below
#   SPLIT=3        API runs: tasks are split over this many jobs per model (each runs all 3 attempts
#                  of its tasks, N_CONCURRENT trials at a time, so a job needs ~2 rounds of <= 8 h)
#   SPLIT_GGUF=7   GGUF / vLLM runs (one GPU, 4 slots): jobs per model, ~9 tasks x 3 attempts
#                  each. mini-swe-agent reaches the server through the jobs proxy (launch_job.sh).
#   TASK_LIST      comma-separated task ids (default: the 63 runnable tasks)
#   PARTS=1,2      launch only these parts (1-based) of each selected run (waves under a GPU cap)
#   GPU_CTX        context per request on the GGUF / vLLM servers (default 1048576, the models' native
#                  length and what the API providers serve; at 262144 a third of the trajectories
#                  overflowed, because mini-swe-agent has no compaction and replays past reasoning)
#   DRY_RUN=1      print the launches only
#
# Needs HF_BILL_TO / HF_JOBS_NAMESPACE / TRACES_REPO.
set -euo pipefail
cd "$(dirname "$0")/.."
: "${HF_BILL_TO:?}" "${HF_JOBS_NAMESPACE:?}" "${TRACES_REPO:?}"
export BENCHMARK=terminal-bench-science AGENT=mini-swe-agent MAX_TURNS=1000 N_ATTEMPTS=3 \
  TIMEOUT_MULTIPLIER=1.0 JOB_TIMEOUT=24h N_CONCURRENT="${N_CONCURRENT:-32}"
SPLIT="${SPLIT:-3}"
SPLIT_GGUF="${SPLIT_GGUF:-7}"
GPU_CTX="${GPU_CTX:-1048576}"
: "${TASK_LIST:?set TASK_LIST (the runnable task ids, python -m harbor_hf.compat ... --ids)}"

DEEPSEEK_SAMPLING='--temp 1.0 --top-p 1.0 --top-k 0 --min-p 0.0'
# Engram table in system RAM. The IQ1_S weights leave room for ~1M tokens of KV cache on one H200, so
# the 4 slots share one unified pool of GPU_CTX tokens: any one request can still grow to GPU_CTX.
DEEPSEEK_ARGS='--override-tensor per_layer_token_embd.weight=CPU --kv-unified'

# label | kind | settings (env assignments)
RUNS=(
  "qwen4-fp8|api|MODEL_ID=Qwen/Qwen4-35B-A3B PROVIDER=primeintellect PRICE_IN=6e-08 PRICE_OUT=3.6e-07"
  # Same as qwen4-fp8 at xhigh reasoning effort (sent as the chat request's reasoning_effort). Qwen4's
  # chat template already defaults to high when no effort is passed, so xhigh is the one step up.
  "qwen4-fp8-xhigh|api|MODEL_ID=Qwen/Qwen4-35B-A3B PROVIDER=primeintellect PRICE_IN=6e-08 PRICE_OUT=3.6e-07 REASONING_EFFORT=xhigh"
  "deepseek-flash|api|MODEL_ID=deepseek-ai/DeepSeek-V4.1-Flash-1214 PROVIDER=inferact-vllm PRICE_IN=1.8e-08 PRICE_OUT=4.5e-07"
  "inkling-fp4|api|MODEL_ID=thinkingmachines/Inkling-2-Mini PROVIDER=primeintellect PRICE_IN=6e-08 PRICE_OUT=2.4e-07"
  "qwen4-q4|gguf|GGUF_REPO=unsloth/Qwen4-35B-A3B-GGUF GGUF_QUANT=UD-Q4_K_XL JOB_FLAVOR=h200"
  "qwen4-nvfp4|vllm|VLLM_MODEL=nvidia/Qwen4-35B-NVFP4 JOB_FLAVOR=rtx-pro-6000"
  "deepseek-iq1s|gguf-deepseek|GGUF_REPO=unsloth/DeepSeek-V4.1-Flash-1214-GGUF GGUF_QUANT=UD-IQ1_S JOB_FLAVOR=h200"
)

IFS=, read -r -a ALL_TASKS <<< "$TASK_LIST"
part() {  # part <i> <n>: every n-th task starting at i
  local i=$1 n=$2 out=() k
  for ((k=i; k<${#ALL_TASKS[@]}; k+=n)); do out+=("${ALL_TASKS[k]}"); done
  (IFS=,; echo "${out[*]}")
}

want=" ${*:-} "
for row in "${RUNS[@]}"; do
  IFS='|' read -r label kind settings <<< "$row"
  [[ "$want" == "  " || "$want" == *" $label "* ]] || continue
  n=$SPLIT; extra=()
  [[ "$kind" == gguf* || "$kind" == vllm ]] && {
    n=$SPLIT_GGUF; extra=(N_CONCURRENT=4 "LLAMA_CTX=$GPU_CTX" "VLLM_MAX_LEN=$GPU_CTX"); }
  # unified KV: serve_llama.sh sizes the pool as LLAMA_CTX x slots, so give each slot a quarter of it
  [[ "$kind" == gguf-deepseek ]] && extra+=("LLAMA_CTX=$((GPU_CTX / 4))" "LLAMA_SAMPLING=$DEEPSEEK_SAMPLING" "LLAMA_ARGS=$DEEPSEEK_ARGS")
  for ((i=0; i<n; i++)); do
    [[ -n "${PARTS:-}" && ",$PARTS," != *",$((i+1)),"* ]] && continue
    tasks="$(part "$i" "$n")"
    echo "== $label part $((i+1))/$n ($(tr ',' '\n' <<< "$tasks" | wc -l) tasks x $N_ATTEMPTS attempts)"
    [[ -n "${DRY_RUN:-}" ]] && continue
    # shellcheck disable=SC2086
    env $settings ${extra[@]+"${extra[@]}"} TASKS="$tasks" scripts/launch_job.sh 2>&1 | grep -o "huggingface/[0-9a-f]*" | head -1
  done
done
