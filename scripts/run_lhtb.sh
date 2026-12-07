#!/usr/bin/env bash
# Run a model on Long-Horizon Terminal-Bench 2.0: the `lhtb` benchmark profile
# (harbor_hf/benchmarks/lhtb.yaml, prepare hook harbor_hf/benchmarks/lhtb.py) through the generic
# runner. Meant to run inside an HF Job: BENCHMARK=lhtb (or MODE=lhtb) scripts/launch_job.sh.
# Options: see scripts/run_benchmark.sh, plus AGENT_TIMEOUT, LHTB_CHECKPOINT_INTERVAL_SEC,
# LHTB_DATASET, LHTB_CONTINUATION, MAX_TOKENS, MAX_INPUT_TOKENS, REASONING_EFFORT, PRICE_IN,
# PRICE_OUT and LHTB_URL_FILTER / HF_JOBS_URL_DENYLIST (docs/LHTB.md).
set -euo pipefail
export BENCHMARK=lhtb
exec "$(dirname "$0")/run_benchmark.sh" "$@"
