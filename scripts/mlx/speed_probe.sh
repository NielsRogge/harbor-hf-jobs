#!/usr/bin/env bash
# The new-engine probe of .claude/skills/verify/RULES.md for an MLX row: per-request prefill and decode tok/s at 1 and 4
# requests in flight (16k and 64k-token prompts, 256 tokens; a raw microbenchmark, no sandboxes), then the 8 TB 2.1 probe
# tasks with Pi at 4 in flight. Writes a JSON (MLX_RESULTS_DIR, default ~/.cache/harbor-mlx/probes) and prints a summary
# comparable to the GPU probes. Exit 3: below the >= 20 tok/s per request at 4 in flight rule. See docs/MLX.md.
#
#   MLX_SSH=<user>@<mac> scripts/mlx/speed_probe.sh <row> [--bench-only] [--keep-server]
set -euo pipefail
REPO_ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$REPO_ROOT"
PY="${PYTHON:-$REPO_ROOT/.venv/bin/python}"
[[ -x "$PY" ]] || PY=python3
[[ -n "${1:-}" && "$1" != -* ]] || { sed -n '2,8p' "$0"; exit 2; }
export HF_TOKEN="${HF_TOKEN:-$(cat "${HF_HOME:-$HOME/.cache/huggingface}/token" 2>/dev/null || true)}"
[[ -n "$HF_TOKEN" ]] || { echo "Set HF_TOKEN or run: hf auth login"; exit 1; }
ROW="$1"; shift
exec "$PY" -m harbor_hf.mlx_run probe --row "$ROW" "$@"
