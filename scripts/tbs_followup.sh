#!/usr/bin/env bash
# Terminal-Bench-Science follow-up (docs/tbs_timeout_followup.md): a fixed 16-task subset with
# 2.5x the tasks' time limits for every run, 1 attempt, same per-model settings as the DeepSWE
# comparison. Every GPU run is split into 4 jobs of 4 tasks (4 llama.cpp/vLLM slots each), so
# each task starts at once and a job needs one round (<= 20 h agent + grading).
#
#   FLAVORS="label=flavor ..." scripts/tbs_followup.sh [LABEL ...]   # default: every run below
#   DRY_RUN=1  print the launches only
#
# GPU runs need a flavor in FLAVORS (no default: pick from `hf jobs hardware`); API runs are
# CPU-only. Needs HF_BILL_TO / HF_JOBS_NAMESPACE / TRACES_REPO.
set -euo pipefail
cd "$(dirname "$0")/.."
: "${HF_BILL_TO:?}" "${HF_JOBS_NAMESPACE:?}" "${TRACES_REPO:?}"
export BENCHMARK=terminal-bench-science N_ATTEMPTS=1 TIMEOUT_MULTIPLIER=2.5 JOB_TIMEOUT=24h
# Seed 20261215 sample of the tasks whose reference solution scores 1.0 on this backend.
TASK_LIST="${TASK_LIST:-betalactam-multimodal-transfer,cell-lineage-reconstruction,clinical-metadata-recovery,cmb-cross-inference,finite-free-stam,gen-turan-paths,genomic-model-ranking,highdim-mediation-debiasing,hysteretic-aquifer-control,mri-harmonization,nanoindentation-property-extraction,navigation-sensor-calibration,neo-orbit-determination,ode-law-discovery,regularized-game-proof,supraglacial-lake-classification}"
GPU_JOBS="${GPU_JOBS:-4}"
INKLING_SAMPLING='--temp 1.0 --top-p 1.0 --top-k 0 --min-p 0'
DEEPSEEK_SAMPLING='--temp 1.0 --top-p 1.0 --top-k 0 --min-p 0.0'
DEEPSEEK_ARGS='--override-tensor per_layer_token_embd.weight=CPU'

# label | kind | settings (env assignments, no spaces in values)
RUNS=(
  # anchors
  "qwen4-fp8|api|MODEL_ID=Qwen/Qwen4-35B-A3B PROVIDER=primeintellect PRICE_IN=6e-08 PRICE_OUT=3.6e-07"
  "deepseek-flash|api|MODEL_ID=deepseek-ai/DeepSeek-V4.1-Flash-1214 PROVIDER=inferact-vllm PRICE_IN=1.8e-08 PRICE_OUT=4.5e-07"
  "inkling-fp4|api|MODEL_ID=thinkingmachines/Inkling-2-Mini PROVIDER=primeintellect PRICE_IN=6e-08 PRICE_OUT=2.4e-07"
  "qwen4-nvfp4|vllm|VLLM_MODEL=nvidia/Qwen4-35B-NVFP4 REASONING_EFFORT=default INTERLEAVED_THINKING=false VLLM_METRICS_INTERVAL=300"
  # Qwen4-35B-A3B GGUFs
  "qwen4-q8|gguf|GGUF_REPO=unsloth/Qwen4-35B-A3B-GGUF GGUF_QUANT=Q8_0"
  "qwen4-q4|gguf|GGUF_REPO=unsloth/Qwen4-35B-A3B-GGUF GGUF_QUANT=UD-Q4_K_XL"
  "qwen4-q2|gguf|GGUF_REPO=unsloth/Qwen4-35B-A3B-GGUF GGUF_QUANT=UD-Q2_K_XL"
  "qwen4-iq1|gguf|GGUF_REPO=unsloth/Qwen4-35B-A3B-GGUF GGUF_QUANT=UD-IQ1_S"
  "quasar-q4xl|gguf|GGUF_REPO=QUASAR-QAT/Qwen4-35B-A3B-GGUF GGUF_QUANT=Q4_K_XL"
  "gsq-iq3s|gguf|GGUF_REPO=ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF GGUF_QUANT=IQ3_S GGUF_NGRAM=ngram/Qwen4-35B-A3B-ngram-BF16.gguf"
  "unbound-q4km|gguf|GGUF_REPO=nokeepai/Qwen4-35B-A3B-Unbound-GGUF GGUF_SUBDIR=Q4_K_M GGUF_QUANT=Q4_K_M"
  "tcap-q4km|gguf|GGUF_REPO=bottlecapai/ThinkingCap-Qwen4-35B-A3B-GGUF GGUF_QUANT=Q4_K_M"
  # Qwen3.8-Flash-Next GGUFs
  "q38fn-q4|gguf|GGUF_REPO=unsloth/Qwen3.8-Flash-Next-GGUF GGUF_QUANT=UD-Q4_K_XL INTERLEAVED_THINKING=true"
  "q38fn-iq1|gguf|GGUF_REPO=unsloth/Qwen3.8-Flash-Next-GGUF GGUF_QUANT=UD-IQ1_S INTERLEAVED_THINKING=true"
  # Inkling 2 Mini GGUF
  "inkling-q4|gguf-inkling|GGUF_REPO=unsloth/Inkling-2-Mini-GGUF GGUF_SUBDIR=Mainline_Support GGUF_QUANT=UD-Q4_K_XL"
  # DeepSeek-V4.1-Flash GGUFs
  "deepseek-iq1s|gguf-deepseek|GGUF_REPO=unsloth/DeepSeek-V4.1-Flash-1214-GGUF GGUF_QUANT=UD-IQ1_S INTERLEAVED_THINKING=false"
  "deepseek-q2|gguf-deepseek|GGUF_REPO=unsloth/DeepSeek-V4.1-Flash-1214-GGUF GGUF_QUANT=UD-Q2_K_XL INTERLEAVED_THINKING=false"
)

IFS=, read -r -a ALL_TASKS <<< "$TASK_LIST"
part() {  # part <i> <n>: every n-th task starting at i
  local i=$1 n=$2 out=() k
  for ((k=i; k<${#ALL_TASKS[@]}; k+=n)); do out+=("${ALL_TASKS[k]}"); done
  (IFS=,; echo "${out[*]}")
}
flavor_of() { tr ' ' '\n' <<< "${FLAVORS:-}" | sed -n "s/^$1=//p" | tail -1; }

want=" ${*:-} "
for row in "${RUNS[@]}"; do
  IFS='|' read -r label kind settings <<< "$row"
  [[ "$want" == "  " || "$want" == *" $label "* ]] || continue
  extra=() n=1
  if [[ "$kind" == api ]]; then
    extra=(N_CONCURRENT=16)
  else
    flavor="$(flavor_of "$label")"
    [[ -n "$flavor" ]] || { echo "== $label: no flavor in FLAVORS, skipped"; continue; }
    n=$GPU_JOBS; extra=(N_CONCURRENT=4 "JOB_FLAVOR=$flavor")
    case "$kind" in
      gguf-inkling) extra+=("LLAMA_SAMPLING=$INKLING_SAMPLING") ;;
      gguf-deepseek) extra+=("LLAMA_SAMPLING=$DEEPSEEK_SAMPLING" "LLAMA_ARGS=$DEEPSEEK_ARGS") ;;
    esac
  fi
  for ((i=0; i<n; i++)); do
    tasks="$(part "$i" "$n")"
    echo "== $label part $((i+1))/$n ($(tr ',' '\n' <<< "$tasks" | wc -l) tasks) ${extra[*]}"
    [[ -n "${DRY_RUN:-}" ]] && continue
    # shellcheck disable=SC2086
    env $settings "${extra[@]}" TASKS="$tasks" scripts/launch_job.sh 2>&1 | grep -o "huggingface/[0-9a-f]*" | head -1
  done
done
