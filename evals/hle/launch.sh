#!/usr/bin/env bash
# Launch HLE-Diamond through HF Inference Providers, one cpu-basic HF Job per model (no GPU, no GPU-queue slot).
#   LIMIT=5 bash evals/hle/launch.sh      # smoke test; the full run continues from it
#   bash evals/hle/launch.sh              # LIMIT=300, the pilot's subset
#   ONLY=Inkling ATTEMPT=2 MAX_USD=4 bash evals/hle/launch.sh   # one model, attempt 2 (<run>__a2), hard spend cap $4
# MAX_USD (run.py --max-usd): a hard cap for the results folder, model and judge together, counting earlier jobs' spend on it.
# Its job label reads the cap with '_' for '.' (max-usd=3_8): label values allow only letters, digits, '_' and '-'.
# Paid API runs are set by hand: this script never submits to the GPU queue, and a job of the same name already running is
# skipped, so it never duplicates one.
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
mistralai/NemoChonk-Flash-422B-A24B-Preview|mistral|max
thinkingmachines/Inkling-2-Mini|${INKLING_PROVIDER:-primeintellect}|xhigh
"
# The two added 2027-01-02 (coordinator, user delegated): the API rows Mistral 5 Flash Preview (api-nemoflash-preview, max) and
# Inkling 2 Mini (api-inkling-xhigh), at their top effort. Inkling: primeintellect, its row's provider, unless a LIMIT=10 run shows
# answers cut at 65,536 completion tokens (finish_reason length), as primeintellect does Qwen4's: then INKLING_PROVIDER=<one that
# allows 131,072>, e.g. deepinfra (a new results folder).
running=$(hf jobs ps --namespace "$NS" --limit 0 --label hle=1 --json)
for row in $MODELS; do
  IFS='|' read -r model provider effort <<<"$row"
  [[ "$model" == *"${ONLY:-}"* ]] || continue
  name="hle-${model#*/}${ATTEMPT:+-a$ATTEMPT}" name=${name//./_}
  if grep -q "\"$name\"" <<<"$running"; then echo "$name is already running"; continue; fi
  # Inside the command string: `hf jobs run` takes flags it knows (--attempts) even after the image name.
  args=$(printf '%q ' --model "$model" --provider "$provider" --effort "$effort" --concurrency "${CONCURRENCY:-32}" --limit "${LIMIT:-300}" \
    ${ATTEMPT:+--attempt "$ATTEMPT"} ${MAX_USD:+--max-usd "$MAX_USD"})
  printf '%s ' "$name"
  hf jobs run --detach --quiet --namespace "$NS" --flavor cpu-basic --timeout "${TIMEOUT:-12h}" --name "$name" \
    --label hle=1 --label "git-ref=$REF" ${MAX_USD:+--label "max-usd=${MAX_USD//./_}"} --secrets HF_TOKEN \
    --env "HF_BILL_TO=${HF_BILL_TO:-huggingface}" --env PYTHONUNBUFFERED=1 --env "SCRIPT_B64=$SCRIPT_B64" \
    --env BENCHMARK=hle --env "MODEL_ID=$model" --env "PROVIDER=$provider" --env "REASONING_EFFORT=$effort" \
    --env AGENT=none --env "N_CONCURRENT=${CONCURRENCY:-32}" \
    ghcr.io/astral-sh/uv:python3.13-bookworm \
    bash -c "mkdir -p /work && cd /work && base64 -d <<<\"\$SCRIPT_B64\" | gunzip > run.py && exec uv run run.py $args"
done
