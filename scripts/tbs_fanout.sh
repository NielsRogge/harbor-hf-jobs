#!/usr/bin/env bash
# Launch the Terminal-Bench-Science comparison (one run per model/quant, 1 attempt, terminus-2),
# with the per-model settings of the DeepSWE comparison (NielsRogge/harbor-hf-jobs#12).
#
#   scripts/tbs_fanout.sh [RUN ...]     # default: every run below; RUN = a label from the table
#   SPLIT=1, SPLIT_INKLING=2  llama.cpp runs are split over that many jobs (TASKS partitioned), 4 slots each
#   TASK_LIST comma-separated task ids (default: every task the backend supports)
#
# Needs HF_BILL_TO / HF_JOBS_NAMESPACE / TRACES_REPO in the environment (checked below).
set -euo pipefail
cd "$(dirname "$0")/.."
: "${HF_BILL_TO:?}" "${HF_JOBS_NAMESPACE:?}" "${TRACES_REPO:?}"
export BENCHMARK=terminal-bench-science N_ATTEMPTS=1
SPLIT="${SPLIT:-1}"
SPLIT_INKLING="${SPLIT_INKLING:-2}"   # Inkling 2 Mini GGUFs generate ~36 tok/s per request
: "${TASK_LIST:?set TASK_LIST (python -m harbor_hf.compat on the tasks, --ids)}"
INKLING_SAMPLING='--temp 1.0 --top-p 1.0 --top-k 0 --min-p 0'
DEEPSEEK_SAMPLING='--temp 1.0 --top-p 1.0 --top-k 0 --min-p 0.0'
DEEPSEEK_ARGS='--override-tensor per_layer_token_embd.weight=CPU'  # Engram table stays in system RAM

# label | kind | settings (env assignments)
RUNS=(
  "qwen4-fp8|api|MODEL_ID=Qwen/Qwen4-35B-A3B PROVIDER=primeintellect PRICE_IN=6e-08 PRICE_OUT=3.6e-07"
  "qwen4-q8|gguf|GGUF_REPO=unsloth/Qwen4-35B-A3B-GGUF GGUF_QUANT=Q8_0"
  "qwen4-q4|gguf|GGUF_REPO=unsloth/Qwen4-35B-A3B-GGUF GGUF_QUANT=UD-Q4_K_XL"
  "qwen4-q2|gguf|GGUF_REPO=unsloth/Qwen4-35B-A3B-GGUF GGUF_QUANT=UD-Q2_K_XL"
  "qwen4-iq1|gguf|GGUF_REPO=unsloth/Qwen4-35B-A3B-GGUF GGUF_QUANT=UD-IQ1_S"
  "ablit-q4|gguf|GGUF_REPO=SC117/Qwen4-35B-A3B-abliterated-UD-GGUF GGUF_QUANT=UD-Q4_K_XL"
  "ablit-q2|gguf|GGUF_REPO=SC117/Qwen4-35B-A3B-abliterated-UD-GGUF GGUF_QUANT=UD-Q2_K_XL"
  "tcap-fp8|vllm|VLLM_MODEL=bottlecapai/ThinkingCap-Qwen4-35B-A3B-FP8 REASONING_EFFORT=xhigh INTERLEAVED_THINKING=true"
  "tcap-q8|gguf|GGUF_REPO=bottlecapai/ThinkingCap-Qwen4-35B-A3B-GGUF GGUF_QUANT=Q8_0"
  "tcap-q4km|gguf|GGUF_REPO=bottlecapai/ThinkingCap-Qwen4-35B-A3B-GGUF GGUF_QUANT=Q4_K_M"
  "swift-fp8|vllm|VLLM_MODEL=ukisai/Swift-Qwen4-35B-A3B-FP8 REASONING_EFFORT=xhigh INTERLEAVED_THINKING=true"
  "swift-q4|gguf|GGUF_REPO=ukisai/Swift-Qwen4-35B-A3B-GGUF GGUF_QUANT=Q4_K_XL"
  "inkling-fp4|api|MODEL_ID=thinkingmachines/Inkling-2-Mini PROVIDER=primeintellect PRICE_IN=6e-08 PRICE_OUT=2.4e-07"
  "deepseek-flash|api|MODEL_ID=deepseek-ai/DeepSeek-V4.1-Flash-1214 PROVIDER=inferact-vllm PRICE_IN=1.8e-08 PRICE_OUT=4.5e-07"
  "inkling-q8|gguf-inkling|GGUF_REPO=unsloth/Inkling-2-Mini-GGUF GGUF_SUBDIR=Mainline_Support GGUF_QUANT=UD-Q8_K_XL"
  "inkling-q4|gguf-inkling|GGUF_REPO=unsloth/Inkling-2-Mini-GGUF GGUF_SUBDIR=Mainline_Support GGUF_QUANT=UD-Q4_K_XL"
  "inkling-q2|gguf-inkling|GGUF_REPO=unsloth/Inkling-2-Mini-GGUF GGUF_SUBDIR=Mainline_Support GGUF_QUANT=UD-Q2_K_XL"
  "inkling-iq1|gguf-inkling|GGUF_REPO=unsloth/Inkling-2-Mini-GGUF GGUF_SUBDIR=Mainline_Support GGUF_QUANT=UD-IQ1_S"
  # DeepSeek-V4.1-Flash-1214 GGUFs (UD-Q8_K_XL skipped: its MXFP8 Engram table does not load in llama.cpp)
  "deepseek-iq1s|gguf-deepseek|GGUF_REPO=unsloth/DeepSeek-V4.1-Flash-1214-GGUF INTERLEAVED_THINKING=false GGUF_QUANT=UD-IQ1_S JOB_FLAVOR=h200"
  "deepseek-iq1m|gguf-deepseek|GGUF_REPO=unsloth/DeepSeek-V4.1-Flash-1214-GGUF INTERLEAVED_THINKING=false GGUF_QUANT=UD-IQ1_M JOB_FLAVOR=h200x2"
  "deepseek-iq2xxs|gguf-deepseek|GGUF_REPO=unsloth/DeepSeek-V4.1-Flash-1214-GGUF INTERLEAVED_THINKING=false GGUF_QUANT=UD-IQ2_XXS JOB_FLAVOR=h200x2"
  "deepseek-q2|gguf-deepseek|GGUF_REPO=unsloth/DeepSeek-V4.1-Flash-1214-GGUF INTERLEAVED_THINKING=false GGUF_QUANT=UD-Q2_K_XL JOB_FLAVOR=h200x2"
  "deepseek-iq3xxs|gguf-deepseek|GGUF_REPO=unsloth/DeepSeek-V4.1-Flash-1214-GGUF INTERLEAVED_THINKING=false GGUF_QUANT=UD-IQ3_XXS JOB_FLAVOR=h200x2"
  "deepseek-iq3s|gguf-deepseek|GGUF_REPO=unsloth/DeepSeek-V4.1-Flash-1214-GGUF INTERLEAVED_THINKING=false GGUF_QUANT=UD-IQ3_S JOB_FLAVOR=h200x2"
  "deepseek-q3|gguf-deepseek|GGUF_REPO=unsloth/DeepSeek-V4.1-Flash-1214-GGUF INTERLEAVED_THINKING=false GGUF_QUANT=UD-Q3_K_XL JOB_FLAVOR=h200x4"
  "deepseek-q4|gguf-deepseek|GGUF_REPO=unsloth/DeepSeek-V4.1-Flash-1214-GGUF INTERLEAVED_THINKING=false GGUF_QUANT=UD-Q4_K_XL JOB_FLAVOR=h200x4"
  "deepseek-q8|gguf-deepseek|GGUF_REPO=unsloth/DeepSeek-V4.1-Flash-1214-GGUF INTERLEAVED_THINKING=false GGUF_QUANT=Q8_0 JOB_FLAVOR=h200x4"
  "deepseek-bf16|gguf-deepseek|GGUF_REPO=unsloth/DeepSeek-V4.1-Flash-1214-GGUF INTERLEAVED_THINKING=false GGUF_QUANT=BF16 JOB_FLAVOR=h200x4"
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
  case "$kind" in
    api)  n=1; extra="N_CONCURRENT=20 JOB_TIMEOUT=24h" ;;
    vllm) n=1; extra="N_CONCURRENT=16 JOB_TIMEOUT=24h" ;;
    gguf) n=$SPLIT; extra="N_CONCURRENT=4 JOB_TIMEOUT=24h" ;;
    gguf-inkling) n=$SPLIT_INKLING; extra="N_CONCURRENT=4 JOB_TIMEOUT=24h" ;;
    gguf-deepseek) n=1; extra="N_CONCURRENT=4 JOB_TIMEOUT=24h" ;;
  esac
  for ((i=0; i<n; i++)); do
    tasks="$(part "$i" "$n")"
    echo "== $label part $((i+1))/$n: $(tr ',' '\n' <<< "$tasks" | wc -l) tasks"
    if [[ "$kind" == gguf-deepseek ]]; then
      env $settings $extra LLAMA_SAMPLING="$DEEPSEEK_SAMPLING" LLAMA_ARGS="$DEEPSEEK_ARGS" TASKS="$tasks" scripts/launch_job.sh 2>&1 | grep -o "huggingface/[0-9a-f]*" | head -1
    elif [[ "$kind" == gguf-inkling ]]; then
      env $settings $extra LLAMA_SAMPLING="$INKLING_SAMPLING" TASKS="$tasks" scripts/launch_job.sh 2>&1 | grep -o "huggingface/[0-9a-f]*" | head -1
    else
      env $settings $extra TASKS="$tasks" scripts/launch_job.sh 2>&1 | grep -o "huggingface/[0-9a-f]*" | head -1
    fi
  done
done
