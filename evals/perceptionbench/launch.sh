#!/usr/bin/env bash
# Launch PerceptionBench through HF Inference Providers, one cpu-basic HF Job per model (no GPU, no GPU-queue slot).
#   LIMIT=10 bash evals/perceptionbench/launch.sh            # smoke test; the full run continues from it
#   bash evals/perceptionbench/launch.sh                     # all 3,000 questions
#   ONLY=Qwen4 LIMIT=1000 bash evals/perceptionbench/launch.sh
set -euo pipefail
cd "$(dirname "$0")/../.."
: "${HF_TOKEN:?}"
NS=${HF_JOBS_NAMESPACE:-huggingface}
[ -z "$(git status --porcelain evals/perceptionbench)" ] || { echo "commit evals/perceptionbench first" >&2; exit 1; }
REF=$(git rev-parse --short HEAD)
SCRIPT_B64=$(git show HEAD:evals/perceptionbench/run.py | gzip -9n | base64 -w0)

# model | provider | the model's highest reasoning effort (as in Moonshot's paper and on our leaderboard)
MODELS="
meta-models/Muse-Glimmer-1.5-30B|inworld|xhigh
mistralai/NemoChonk-Nano-95B-A7B-Preview|mistral|max
deepseek-ai/DeepSeek-V4.1-Flash-1214|primeintellect|max
tencent/Hy4.1-flash|deepinfra|high
mistralai/NemoChonk-Flash-422B-A24B-Preview|mistral|max
Qwen/Qwen4-35B-A3B|primeintellect|xhigh
"
running=$(hf jobs ps --namespace "$NS" --limit 0 --label perceptionbench=1 --json)
for row in $MODELS; do
  IFS='|' read -r model provider effort <<<"$row"
  [[ "$model" == *"${ONLY:-}"* ]] || continue
  name="perceptionbench-${model#*/}" name=${name//./_}
  if grep -q "\"$name\"" <<<"$running"; then echo "$name is already running"; continue; fi
  printf '%s ' "$name"
  hf jobs run --detach --quiet --namespace "$NS" --flavor cpu-basic --timeout "${TIMEOUT:-24h}" --name "$name" \
    --label perceptionbench=1 --label "git-ref=$REF" --secrets HF_TOKEN \
    --env "HF_BILL_TO=${HF_BILL_TO:-huggingface}" --env PYTHONUNBUFFERED=1 --env "SCRIPT_B64=$SCRIPT_B64" \
    --env BENCHMARK=perceptionbench --env "MODEL_ID=$model" --env "PROVIDER=$provider" --env "REASONING_EFFORT=$effort" \
    --env AGENT=none --env "N_CONCURRENT=${CONCURRENCY:-32}" \
    ghcr.io/astral-sh/uv:python3.13-bookworm \
    bash -c 'mkdir -p /work && cd /work && base64 -d <<<"$SCRIPT_B64" | gunzip > run.py && exec uv run run.py "$@"' run \
    --model "$model" --provider "$provider" --effort "$effort" --concurrency "${CONCURRENCY:-32}" ${LIMIT:+--limit "$LIMIT"}
done
