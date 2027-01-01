#!/usr/bin/env bash
# Launch HLE-Diamond through HF Inference Providers, one cpu-basic HF Job per model (no GPU, no GPU-queue slot).
#   LIMIT=5 bash evals/hle/launch.sh      # smoke test; the full run continues from it
#   bash evals/hle/launch.sh              # LIMIT=300, the pilot's subset
set -euo pipefail
cd "$(dirname "$0")/../.."
: "${HF_TOKEN:?}"
NS=${HF_JOBS_NAMESPACE:-huggingface}
[ -z "$(git status --porcelain evals/hle)" ] || { echo "commit evals/hle first" >&2; exit 1; }
REF=$(git rev-parse --short HEAD)
SCRIPT_B64=$(git show HEAD:evals/hle/run.py | gzip -9n | base64 -w0)

# model | provider | the model's highest reasoning effort. Not primeintellect for Qwen4: it cuts answers off at 65,536 tokens.
MODELS="
mistralai/NemoChonk-Nano-95B-A7B-Preview|mistral|max
Qwen/Qwen4-35B-A3B|modal|xhigh
"
running=$(hf jobs ps --namespace "$NS" --limit 0 --label hle=1 --json)
for row in $MODELS; do
  IFS='|' read -r model provider effort <<<"$row"
  [[ "$model" == *"${ONLY:-}"* ]] || continue
  name="hle-${model#*/}" name=${name//./_}
  if grep -q "\"$name\"" <<<"$running"; then echo "$name is already running"; continue; fi
  # Inside the command string: `hf jobs run` takes flags it knows (--attempts) even after the image name.
  args=$(printf '%q ' --model "$model" --provider "$provider" --effort "$effort" --concurrency "${CONCURRENCY:-32}" --limit "${LIMIT:-300}")
  printf '%s ' "$name"
  hf jobs run --detach --quiet --namespace "$NS" --flavor cpu-basic --timeout "${TIMEOUT:-12h}" --name "$name" \
    --label hle=1 --label "git-ref=$REF" --secrets HF_TOKEN \
    --env "HF_BILL_TO=${HF_BILL_TO:-huggingface}" --env PYTHONUNBUFFERED=1 --env "SCRIPT_B64=$SCRIPT_B64" \
    --env BENCHMARK=hle --env "MODEL_ID=$model" --env "PROVIDER=$provider" --env "REASONING_EFFORT=$effort" \
    --env AGENT=none --env "N_CONCURRENT=${CONCURRENCY:-32}" \
    ghcr.io/astral-sh/uv:python3.13-bookworm \
    bash -c "mkdir -p /work && cd /work && base64 -d <<<\"\$SCRIPT_B64\" | gunzip > run.py && exec uv run run.py $args"
done
