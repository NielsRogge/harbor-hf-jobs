#!/usr/bin/env bash
# Terminal-Bench-Science with Artificial Analysis's setup
# (https://artificialanalysis.ai/methodology/intelligence-benchmarking#terminal-bench-science):
# mini-swe-agent, at most 1,000 steps, its default 30 s limit per shell command, the tasks' own
# time limits, 3 attempts per task (pass@1 averaged), every task the backend runs.
#
#   scripts/tbs_aa.sh [LABEL ...]       # default: every run below
#   SPLIT=3        tasks are split over this many jobs per model (each runs all 3 attempts of its
#                  tasks, N_CONCURRENT trials at a time, so a job needs ~2 rounds of <= 8 h)
#   TASK_LIST      comma-separated task ids (default: the 63 runnable tasks)
#   DRY_RUN=1      print the launches only
#
# Needs HF_BILL_TO / HF_JOBS_NAMESPACE / TRACES_REPO.
set -euo pipefail
cd "$(dirname "$0")/.."
: "${HF_BILL_TO:?}" "${HF_JOBS_NAMESPACE:?}" "${TRACES_REPO:?}"
export BENCHMARK=terminal-bench-science AGENT=mini-swe-agent MAX_TURNS=1000 N_ATTEMPTS=3 \
  TIMEOUT_MULTIPLIER=1.0 JOB_TIMEOUT=24h N_CONCURRENT="${N_CONCURRENT:-32}"
SPLIT="${SPLIT:-3}"
: "${TASK_LIST:?set TASK_LIST (the runnable task ids, python -m harbor_hf.compat ... --ids)}"

# label | settings (env assignments)
RUNS=(
  "qwen4-fp8|MODEL_ID=Qwen/Qwen4-35B-A3B PROVIDER=primeintellect PRICE_IN=6e-08 PRICE_OUT=3.6e-07"
  "deepseek-flash|MODEL_ID=deepseek-ai/DeepSeek-V4.1-Flash-1214 PROVIDER=inferact-vllm PRICE_IN=1.8e-08 PRICE_OUT=4.5e-07"
  "inkling-fp4|MODEL_ID=thinkingmachines/Inkling-2-Mini PROVIDER=primeintellect PRICE_IN=6e-08 PRICE_OUT=2.4e-07"
)

IFS=, read -r -a ALL_TASKS <<< "$TASK_LIST"
part() {  # part <i> <n>: every n-th task starting at i
  local i=$1 n=$2 out=() k
  for ((k=i; k<${#ALL_TASKS[@]}; k+=n)); do out+=("${ALL_TASKS[k]}"); done
  (IFS=,; echo "${out[*]}")
}

want=" ${*:-} "
for row in "${RUNS[@]}"; do
  IFS='|' read -r label settings <<< "$row"
  [[ "$want" == "  " || "$want" == *" $label "* ]] || continue
  for ((i=0; i<SPLIT; i++)); do
    tasks="$(part "$i" "$SPLIT")"
    echo "== $label part $((i+1))/$SPLIT ($(tr ',' '\n' <<< "$tasks" | wc -l) tasks x $N_ATTEMPTS attempts)"
    [[ -n "${DRY_RUN:-}" ]] && continue
    # shellcheck disable=SC2086
    env $settings TASKS="$tasks" scripts/launch_job.sh 2>&1 | grep -o "huggingface/[0-9a-f]*" | head -1
  done
done
