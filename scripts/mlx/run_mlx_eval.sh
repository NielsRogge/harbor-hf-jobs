#!/usr/bin/env bash
# Run a benchmark on an MLX row from a machine on the Mac's tailnet (e.g. a VPS): server on the Mac over SSH, Harbor here,
# sandboxes on HF Jobs, traces to the benchmark's private OpenEvals/... dataset. Everything is cleaned up on exit
# (Ctrl-C included). See docs/MLX.md and harbor_hf/mlx_run.py.
#
#   MLX_SSH=<user>@<mac> scripts/mlx/run_mlx_eval.sh <row> [tb21|deepswe|ab] [--tasks a,b] [--resume] [--keep-server]
#   scripts/mlx/run_mlx_eval.sh status | stop
# ab = AutomationBench (no sandboxes: Pi runs here; --limit N per domain instead of --tasks).
#
# Needs: HF_TOKEN (or `hf auth login`), SSH key auth to the Mac. Optional: GIT_REF (must be HEAD), MLX_LOCAL_PORT
# (18080), MLX_SSH_OPTS, TRACES_REPO (must be OpenEvals/... and private).
set -euo pipefail
REPO_ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$REPO_ROOT"
PY="${PYTHON:-$REPO_ROOT/.venv/bin/python}"
[[ -x "$PY" ]] || PY=python3
export HF_TOKEN="${HF_TOKEN:-$(cat "${HF_HOME:-$HOME/.cache/huggingface}/token" 2>/dev/null || true)}"
[[ -n "$HF_TOKEN" ]] || { echo "Set HF_TOKEN or run: hf auth login"; exit 1; }
case "${1:-}" in
  status|stop) exec "$PY" -m harbor_hf.mlx_run "$1" ;;
  ""|-h|--help) sed -n '2,11p' "$0"; exit 2 ;;
esac
ROW="$1"; shift
SUITE=tb21
if [[ "${1:-}" =~ ^(tb21|deepswe|ab)$ ]]; then SUITE="$1"; shift; fi
exec "$PY" -m harbor_hf.mlx_run run --row "$ROW" --suite "$SUITE" "$@"
