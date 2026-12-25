#!/usr/bin/env bash
# Launch the API evals of evals/api/run.py as CPU jobs on HF Jobs: no GPU, so no GPU-queue slot.
#   bash evals/api/launch.sh                    # every model on both benchmarks
#   ONLY=GLM-5.4 BENCHES=aa-omniscience bash evals/api/launch.sh
#   LIMIT=1 bash evals/api/launch.sh            # smoke test, stored apart from the real runs
# Starting a run again continues from its uploaded results.
set -euo pipefail
cd "$(dirname "$0")/../.."
: "${HF_TOKEN:?}"
NS=${HF_JOBS_NAMESPACE:-huggingface}
[ -z "$(git status --porcelain evals/api)" ] || { echo "commit evals/api first" >&2; exit 1; }
REF=$(git rev-parse --short HEAD)
SCRIPT_B64=$(git show HEAD:evals/api/run.py | gzip -9n | base64 -w0)  # inline: `hf jobs uv run` would store it in a bucket

# model | provider | reasoning effort (the model's own default) | max output tokens
MODELS="
meta-models/Muse-Glimmer-1.5-30B|inworld|xhigh|131072
mistralai/NemoChonk-Nano-95B-A7B-Preview|mistral|high|131072
deepseek-ai/DeepSeek-V4.1-Flash-1214|inferact-vllm|high|131072
zai-org/GLM-5.4|baseten|max|131072
tencent/Hy4.1-flash|deepinfra|high|131072
mistralai/NemoChonk-Flash-422B-A24B-Preview|mistral|high|131072
Qwen/Qwen4-35B-A3B|primeintellect|high|65536
"
running=$(hf jobs ps --namespace "$NS" --limit 0 --label api-eval=1 --json)
for row in $MODELS; do
  IFS='|' read -r model provider effort max_tokens <<<"$row"
  [[ "$model" == *"${ONLY:-}"* ]] || continue
  for bench in ${BENCHES:-automationbench aa-omniscience}; do
    name="$bench-${model#*/}${LIMIT:+-limit$LIMIT}" name=${name//./_}
    if grep -q "\"$name\"" <<<"$running"; then echo "$name is already running"; continue; fi
    attempts=1 agent=auto-bench
    [ "$bench" = aa-omniscience ] && attempts=3 agent=none
    printf '%s ' "$name"
    hf jobs run --detach --quiet --namespace "$NS" --flavor cpu-basic --timeout "${TIMEOUT:-24h}" --name "$name" --label api-eval=1 --label "git-ref=$REF" \
      --secrets HF_TOKEN --env "HF_BILL_TO=${HF_BILL_TO:-huggingface}" --env PYTHONUNBUFFERED=1 --env "SCRIPT_B64=$SCRIPT_B64" \
      --env "BENCHMARK=$bench" --env "MODEL_ID=$model" --env "PROVIDER=$provider" --env "REASONING_EFFORT=$effort" \
      --env "AGENT=$agent" --env "N_ATTEMPTS=$attempts" --env "N_CONCURRENT=${CONCURRENCY:-32}" \
      ghcr.io/astral-sh/uv:python3.13-bookworm \
      bash -c 'mkdir -p /work && cd /work && base64 -d <<<"$SCRIPT_B64" | gunzip > run.py && exec uv run run.py "$@"' run \
      "$bench" --model "$model" --provider "$provider" --effort "$effort" --max-tokens "$max_tokens" \
      --attempts "$attempts" --concurrency "${CONCURRENCY:-32}" ${LIMIT:+--limit "$LIMIT"}
  done
done
