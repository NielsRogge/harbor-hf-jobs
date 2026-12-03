#!/usr/bin/env bash
# Run a model on Physical-Engineering's Last Exam: the `ple` benchmark profile
# (harbor_hf/benchmarks/ple.yaml) through the generic runner. See scripts/run_benchmark.sh and
# harbor_hf/run.py for the options; JUDGE_API_KEY (+ JUDGE_BASE_URL, JUDGE_MODEL) enables the
# judge-graded tasks' verifier route (harbor_hf/benchmarks/ple.py).
set -euo pipefail
export BENCHMARK=ple
exec "$(dirname "$0")/run_benchmark.sh" "$@"
