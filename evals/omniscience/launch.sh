#!/usr/bin/env bash
# Launch AA-Omniscience through HF Inference Providers, one cpu-basic HF Job per model (no GPU, no GPU-queue slot).
#   LIMIT=3 bash evals/omniscience/launch.sh                 # smoke test, stored apart from the real runs
#   ATTEMPTS=1 bash evals/omniscience/launch.sh              # a later launch with ATTEMPTS=3 continues from it
#   ONLY=Qwen4 bash evals/omniscience/launch.sh
set -euo pipefail
cd "$(dirname "$0")/../.."
: "${HF_TOKEN:?}"
NS=${HF_JOBS_NAMESPACE:-huggingface}
[ -z "$(git status --porcelain evals/omniscience)" ] || { echo "commit evals/omniscience first" >&2; exit 1; }
REF=$(git rev-parse --short HEAD)
SCRIPT_B64=$(git show HEAD:evals/omniscience/run.py | gzip -9n | base64 -w0)

# model | provider | the model's highest reasoning effort. Muse (xhigh), GLM-5.4 (max) and Hy4.1 (high) already ran at theirs.
MODELS="
deepseek-ai/DeepSeek-V4.1-Flash-1214|primeintellect|max
mistralai/NemoChonk-Flash-422B-A24B-Preview|mistral|max
mistralai/NemoChonk-Nano-95B-A7B-Preview|mistral|max
Qwen/Qwen4-35B-A3B|primeintellect|xhigh
thinkingmachines/Inkling-2-Mini|primeintellect|xhigh
"
running=$(hf jobs ps --namespace "$NS" --limit 0 --label omniscience=1 --json)
for row in $MODELS; do
  IFS='|' read -r model provider effort <<<"$row"
  [[ "$model" == *"${ONLY:-}"* ]] || continue
  name="omniscience-${model#*/}" name=${name//./_}
  if grep -q "\"$name\"" <<<"$running"; then echo "$name is already running"; continue; fi
  # Inside the command string: `hf jobs run` takes flags it knows (--attempts) even after the image name.
  args=$(printf '%q ' --model "$model" --provider "$provider" --effort "$effort" --attempts "${ATTEMPTS:-3}" --concurrency "${CONCURRENCY:-32}" ${LIMIT:+--limit "$LIMIT"})
  printf '%s ' "$name"
  hf jobs run --detach --quiet --namespace "$NS" --flavor cpu-basic --timeout "${TIMEOUT:-12h}" --name "$name" \
    --label omniscience=1 --label "git-ref=$REF" --secrets HF_TOKEN \
    --env "HF_BILL_TO=${HF_BILL_TO:-huggingface}" --env PYTHONUNBUFFERED=1 --env "SCRIPT_B64=$SCRIPT_B64" \
    --env BENCHMARK=omniscience --env "MODEL_ID=$model" --env "PROVIDER=$provider" --env "REASONING_EFFORT=$effort" \
    --env AGENT=none --env "N_ATTEMPTS=${ATTEMPTS:-3}" --env "N_CONCURRENT=${CONCURRENCY:-32}" \
    ghcr.io/astral-sh/uv:python3.13-bookworm \
    bash -c "mkdir -p /work && cd /work && base64 -d <<<\"\$SCRIPT_B64\" | gunzip > run.py && exec uv run run.py $args"
done
