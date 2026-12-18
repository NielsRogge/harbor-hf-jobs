#!/usr/bin/env bash
# PLE (29 dev tasks, Pi harness, 1 attempt) for the six best self-served quants on the Local LLM
# Leaderboard (OpenEvals/local-llm-leaderboard, DeepSWE pass rate, 2026-12-17), with the same
# serving as their DeepSWE runs. Agent: Pi (pi.dev, harbor_hf/pi_agent.py) in the task sandbox,
# reaching the job's model server through the relay on its exposed port (MODEL_RELAY_UPSTREAM). TIMEOUT_MULTIPLIER 2.0: the Qwen4 UD-Q4_K_XL smoke run
# (job 6b211a8b382910e4f024b995) took ~1.5x the API's wall time per trial.
# llama.cpp / TabbyAPI runs (4 slots) are split into GPU_JOBS jobs so each stays well inside
# JOB_TIMEOUT; the vLLM run (16 at a time) is one job. Score a split run with
#   python -m harbor_hf.scoring --benchmark ple <job name part 1> <job name part 2>
#
#   scripts/ple_quants.sh [LABEL ...]   # default: every run below (first six, then the next batch)
#   DRY_RUN=1  print the launches only
#   PLE_FLAVOR=rtx-pro-6000  run the listed H200 runs on another flavor (outside the H200 cap, but
#              inside the 15-GPU RTX PRO 6000 cap in AGENTS.md: count first; the
#              Qwen4-35B-A3B quants up to ~Q4 fit one RTX PRO 6000, as on DeepSWE)
#
# Needs HF_BILL_TO / HF_JOBS_NAMESPACE (huggingface), TRACES_REPO (OpenEvals/ple-harbor-traces)
# and the judge key (JUDGE_API_KEY or ~/.config/harbor-hf-jobs/judge_api_key).
# H200s: check `hf jobs ps --namespace huggingface --limit 0` against the cap in AGENTS.md first.
set -euo pipefail
cd "$(dirname "$0")/.."
: "${HF_BILL_TO:?}" "${HF_JOBS_NAMESPACE:?}" "${TRACES_REPO:?}"
[[ "$TRACES_REPO" == OpenEvals/* ]] || { echo "TRACES_REPO must be in OpenEvals/"; exit 1; }
export BENCHMARK=ple AGENT="${AGENT:-pi}" N_ATTEMPTS=1 TIMEOUT_MULTIPLIER="${TIMEOUT_MULTIPLIER:-2.0}" JOB_TIMEOUT="${JOB_TIMEOUT:-24h}"
TASK_LIST="backfeed-energization-reply,cooling-water-flush-plan,data-center-site-model,data-hall-device-takeoff,data-hall-mep-routing,data-hall-mep-routing-offset,division-26-specifications,emergency-spillway-check,engineers-estimate-check,eor-review-corrections,fill-compaction-acceptance,fire-solve-convergence,fire-test-validation-memo,footing-settlement-verification,foundation-strategy,frame-extension-method,heat-rejection-life-cycle-cost,landscape-sheet-revision,les-mesh-resolution,lv-cable-sizing,mv-conveyance-study,permission-to-operate-memo,pre-application-capacity-response,roof-deck-design,seismic-diaphragm-shear,shoring-design-verification,solar-supplemental-review,solar-witness-test-package,wind-diaphragm-shear"
GPU_JOBS="${GPU_JOBS:-2}"

# label | jobs | settings (env assignments, no spaces in values); DeepSWE pass rate in the comment
RUNS=(
  "q38fn-q4|split|GGUF_REPO=unsloth/Qwen3.8-Flash-Next-GGUF GGUF_QUANT=UD-Q4_K_XL INTERLEAVED_THINKING=true N_CONCURRENT=4 JOB_FLAVOR=h200"   # 60.2
  "q38fn-iq1|split|GGUF_REPO=unsloth/Qwen3.8-Flash-Next-GGUF GGUF_QUANT=UD-IQ1_S INTERLEAVED_THINKING=true N_CONCURRENT=4 JOB_FLAVOR=h200"    # 60.2
  "tcap-q8|split|GGUF_REPO=bottlecapai/ThinkingCap-Qwen4-35B-A3B-GGUF GGUF_QUANT=Q8_0 N_CONCURRENT=4 JOB_FLAVOR=h200"                          # 59.3
  "tcap-fp8|one|VLLM_MODEL=bottlecapai/ThinkingCap-Qwen4-35B-A3B-FP8 REASONING_EFFORT=xhigh INTERLEAVED_THINKING=true N_CONCURRENT=16 JOB_FLAVOR=h200"  # 57.5
  "q38fn-q2|split|GGUF_REPO=unsloth/Qwen3.8-Flash-Next-GGUF GGUF_QUANT=UD-Q2_K_XL INTERLEAVED_THINKING=true N_CONCURRENT=4 JOB_FLAVOR=h200"  # 57.5
  "qwen4-exl3|split|EXL3_MODEL=Mia-AiLab/Qwen4-35B-A3B-EXL3-v3-24GB N_CONCURRENT=4 JOB_FLAVOR=rtx-pro-6000"                                   # 57.5
  # Next batch (ranks 7-17 on DeepSWE, NVFP4 left out: FP4 needs the RTX PRO 6000, not H200).
  # The GSQ-RCO Q4_K_S / Q3_K_XL DeepSWE runs were on an RTX PRO 6000; here on H200, same llama.cpp.
  "tcap-q4km|split|GGUF_REPO=bottlecapai/ThinkingCap-Qwen4-35B-A3B-GGUF GGUF_QUANT=Q4_K_M N_CONCURRENT=4 JOB_FLAVOR=h200"   # 55.8
  "quasar-q4xl|split|GGUF_REPO=QUASAR-QAT/Qwen4-35B-A3B-GGUF GGUF_QUANT=Q4_K_XL N_CONCURRENT=4 JOB_FLAVOR=h200"              # 54.0
  "gsq-iq3s|split|GGUF_REPO=ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF GGUF_NGRAM=ngram/Qwen4-35B-A3B-ngram-BF16.gguf GGUF_QUANT=IQ3_S N_CONCURRENT=4 JOB_FLAVOR=h200"   # 54.0
  "qwen4-q4|split|GGUF_REPO=unsloth/Qwen4-35B-A3B-GGUF GGUF_QUANT=UD-Q4_K_XL N_CONCURRENT=4 JOB_FLAVOR=h200"                 # 53.1
  "gsq-q4ks|split|GGUF_REPO=ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF GGUF_NGRAM=ngram/Qwen4-35B-A3B-ngram-BF16.gguf GGUF_QUANT=Q4_K_S N_CONCURRENT=4 JOB_FLAVOR=h200"  # 53.1
  "gsq-q3kxl|split|GGUF_REPO=ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF GGUF_NGRAM=ngram/Qwen4-35B-A3B-ngram-BF16.gguf GGUF_QUANT=Q3_K_XL N_CONCURRENT=4 JOB_FLAVOR=h200" # 53.1
  "quasar-q4km|split|GGUF_REPO=QUASAR-QAT/Qwen4-35B-A3B-GGUF GGUF_QUANT=Q4_K_M N_CONCURRENT=4 JOB_FLAVOR=h200"              # 52.2
  "gsq-iq3xxs|split|GGUF_REPO=ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF GGUF_NGRAM=ngram/Qwen4-35B-A3B-ngram-BF16.gguf GGUF_QUANT=IQ3_XXS N_CONCURRENT=4 JOB_FLAVOR=h200" # 52.2
  "qwen4-q8|split|GGUF_REPO=unsloth/Qwen4-35B-A3B-GGUF GGUF_QUANT=Q8_0 N_CONCURRENT=4 JOB_FLAVOR=h200"                       # 51.3
  "gsq-q2kxl|split|GGUF_REPO=ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF GGUF_NGRAM=ngram/Qwen4-35B-A3B-ngram-BF16.gguf GGUF_QUANT=Q2_K_XL N_CONCURRENT=4 JOB_FLAVOR=h200" # 51.3
  # Third batch (DeepSWE ranks 18+), to fill the H200 cap; launched in this order as GPUs allow.
  "swift-fp8|one|VLLM_MODEL=ukisai/Swift-Qwen4-35B-A3B-FP8 REASONING_EFFORT=xhigh INTERLEAVED_THINKING=true N_CONCURRENT=16 JOB_FLAVOR=h200"  # 50.4
  "qwen4-q2|split|GGUF_REPO=unsloth/Qwen4-35B-A3B-GGUF GGUF_QUANT=UD-Q2_K_XL N_CONCURRENT=4 JOB_FLAVOR=h200"    # 49.6
  "swift-q4|split|GGUF_REPO=ukisai/Swift-Qwen4-35B-A3B-GGUF GGUF_QUANT=Q4_K_XL N_CONCURRENT=4 JOB_FLAVOR=h200"  # 49.6
  "gsq-iq2s|split|GGUF_REPO=ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF GGUF_NGRAM=ngram/Qwen4-35B-A3B-ngram-BF16.gguf GGUF_QUANT=IQ2_S N_CONCURRENT=4 JOB_FLAVOR=h200"     # 48.7
  "gsq-q3kxxs|split|GGUF_REPO=ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF GGUF_NGRAM=ngram/Qwen4-35B-A3B-ngram-BF16.gguf GGUF_QUANT=Q3_K_XXS N_CONCURRENT=4 JOB_FLAVOR=h200" # 48.7 (RTX PRO 6000 on DeepSWE)
  "ablit-q4|split|GGUF_REPO=SC117/Qwen4-35B-A3B-abliterated-UD-GGUF GGUF_QUANT=UD-Q4_K_XL N_CONCURRENT=4 JOB_FLAVOR=h200"  # 46.9
  "gsq-q3k|split|GGUF_REPO=ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF GGUF_NGRAM=ngram/Qwen4-35B-A3B-ngram-BF16.gguf GGUF_QUANT=Q3_K N_CONCURRENT=4 JOB_FLAVOR=h200"       # 46.9 (RTX PRO 6000 on DeepSWE)
  "quasar-q8|split|GGUF_REPO=QUASAR-QAT/Qwen4-35B-A3B-GGUF GGUF_QUANT=Q8_0 N_CONCURRENT=4 JOB_FLAVOR=h200"     # 44.2
  "quasar-iq3s|split|GGUF_REPO=QUASAR-QAT/Qwen4-35B-A3B-GGUF GGUF_QUANT=IQ3_S N_CONCURRENT=4 JOB_FLAVOR=h200"  # 42.5
  "unbound-q4km|split|GGUF_REPO=nokeepai/Qwen4-35B-A3B-Unbound-GGUF GGUF_SUBDIR=Q4_K_M GGUF_QUANT=Q4_K_M N_CONCURRENT=4 JOB_FLAVOR=h200"  # 41.6
  "ablit-q2|split|GGUF_REPO=SC117/Qwen4-35B-A3B-abliterated-UD-GGUF GGUF_QUANT=UD-Q2_K_XL N_CONCURRENT=4 JOB_FLAVOR=h200"  # 39.8
  # Fourth batch (the rest of the leaderboard's self-served quants), launched by
  # scripts/ple_refill.sh as H200s free up. "split-inkling": Inkling's sampling (as on DeepSWE).
  "quasar-q2kxl|split|GGUF_REPO=QUASAR-QAT/Qwen4-35B-A3B-GGUF GGUF_QUANT=Q2_K_XL N_CONCURRENT=4 JOB_FLAVOR=h200"  # 33.6
  "quasar-iq2s|split|GGUF_REPO=QUASAR-QAT/Qwen4-35B-A3B-GGUF GGUF_QUANT=IQ2_S N_CONCURRENT=4 JOB_FLAVOR=h200"     # 31.0
  "inkling-q4|split-inkling|GGUF_REPO=unsloth/Inkling-2-Mini-GGUF GGUF_SUBDIR=Mainline_Support GGUF_QUANT=UD-Q4_K_XL N_CONCURRENT=4 JOB_FLAVOR=h200"   # 30.1
  "inkling-q8|split-inkling|GGUF_REPO=unsloth/Inkling-2-Mini-GGUF GGUF_SUBDIR=Mainline_Support GGUF_QUANT=UD-Q8_K_XL N_CONCURRENT=4 JOB_FLAVOR=h200"   # 25.7
  "inkling-q2|split-inkling|GGUF_REPO=unsloth/Inkling-2-Mini-GGUF GGUF_SUBDIR=Mainline_Support GGUF_QUANT=UD-Q2_K_XL N_CONCURRENT=4 JOB_FLAVOR=h200"   # 21.2
  "sa27-q8|split|GGUF_REPO=prithivMLmods/Qwen3.8-27B-super-adapter-GGUF GGUF_QUANT=Q8_0 N_CONCURRENT=4 JOB_FLAVOR=h200"     # 18.6
  "sa27-q4km|split|GGUF_REPO=prithivMLmods/Qwen3.8-27B-super-adapter-GGUF GGUF_QUANT=Q4_K_M N_CONCURRENT=4 JOB_FLAVOR=h200" # 18.6
  "qwen4-iq1|split|GGUF_REPO=unsloth/Qwen4-35B-A3B-GGUF GGUF_QUANT=UD-IQ1_S N_CONCURRENT=4 JOB_FLAVOR=h200"   # 17.7
  "flint-q8|split|GGUF_REPO=unsloth/flint-v1.1-GGUF GGUF_QUANT=Q8_0 N_CONCURRENT=4 JOB_FLAVOR=h200"           # 17.7
  "quasar-iq1s|split|GGUF_REPO=QUASAR-QAT/Qwen4-35B-A3B-GGUF GGUF_QUANT=IQ1_S N_CONCURRENT=4 JOB_FLAVOR=h200"  # 17.7
  "inkling-iq1|split-inkling|GGUF_REPO=unsloth/Inkling-2-Mini-GGUF GGUF_SUBDIR=Mainline_Support GGUF_QUANT=UD-IQ1_S N_CONCURRENT=4 JOB_FLAVOR=h200"   # 15.0
  "flint-q4|split|GGUF_REPO=unsloth/flint-v1.1-GGUF GGUF_QUANT=UD-Q4_K_XL N_CONCURRENT=4 JOB_FLAVOR=h200"     # 12.4
  "flint-q2|split|GGUF_REPO=unsloth/flint-v1.1-GGUF GGUF_QUANT=UD-Q2_K_XL N_CONCURRENT=4 JOB_FLAVOR=h200"     # 12.4
  "flint-iq1m|split|GGUF_REPO=unsloth/flint-v1.1-GGUF GGUF_QUANT=UD-IQ1_M N_CONCURRENT=4 JOB_FLAVOR=h200"     # 11.5
)

IFS=, read -r -a ALL_TASKS <<< "$TASK_LIST"
part() {  # part <i> <n>: every n-th task starting at i
  local i=$1 n=$2 out=() k
  for ((k=i; k<${#ALL_TASKS[@]}; k+=n)); do out+=("${ALL_TASKS[k]}"); done
  (IFS=,; echo "${out[*]}")
}

want=" ${*:-} "
for row in "${RUNS[@]}"; do
  IFS='|' read -r label jobs settings <<< "$row"
  [[ -n "${PLE_FLAVOR:-}" ]] && settings="${settings/JOB_FLAVOR=h200/JOB_FLAVOR=$PLE_FLAVOR}"
  [[ "$want" == "  " || "$want" == *" $label "* ]] || continue
  n=1; [[ "$jobs" == split* ]] && n=$GPU_JOBS
  extra=(); [[ "$jobs" == split-inkling ]] && extra=("LLAMA_SAMPLING=--temp 1.0 --top-p 1.0 --top-k 0 --min-p 0")
  for ((i=0; i<n; i++)); do
    tasks="$(part "$i" "$n")"
    echo "== $label part $((i+1))/$n ($(tr ',' '\n' <<< "$tasks" | wc -l) tasks) $settings"
    [[ -n "${DRY_RUN:-}" ]] && continue
    # shellcheck disable=SC2086
    env $settings ${extra[@]+"${extra[@]}"} TASKS="$tasks" scripts/launch_job.sh 2>&1 | grep -oE "huggingface/[0-9a-f]{24}|Error.*|error.*" | head -2
  done
done
