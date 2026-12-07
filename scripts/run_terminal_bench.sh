#!/usr/bin/env bash
# Run a model on Terminal-Bench: the `terminal-bench` benchmark profile
# (harbor_hf/benchmarks/terminal_bench.yaml) through the generic runner. Only tasks the backend can
# run are selected (python -m harbor_hf.compat <tasks dir> lists the others and why).
# Options: see scripts/run_benchmark.sh, plus TB_REVISION (default v4.1.0) and
# BUILD_TIMEOUT_MULTIPLIER (default 3). TASKS=supported (the old default) = all runnable tasks.
set -euo pipefail
export BENCHMARK=terminal-bench
exec "$(dirname "$0")/run_benchmark.sh" "$@"
