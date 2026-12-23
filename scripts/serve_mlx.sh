#!/usr/bin/env bash
# Serve an MLX pack with mlx-serve on this Mac, then run a benchmark profile against it
# (MODEL_BASE_URL=http://127.0.0.1:11234/v1, terminus-2). The Apple Silicon counterpart of
# scripts/serve_llama.sh, and the sibling of scripts/serve_omlx.sh (PR #16): Harbor and the
# model run on the Mac, the sandboxes stay remote as HF Jobs, the agent calls 127.0.0.1.
#
#   MLX_MODEL       required. a local model dir or org/repo (e.g.
#                   joshuaswarren/SelfForge-30B-Dense mlx-4bit/, any mlx-community pack)
#   MLX_REVISION    pin the repo to one commit (default: its head now); recorded with each
#                   file's sha256 in results/<job>.json ("model_revision", via harbor_hf.live)
#   MLX_CTX         context tokens (default 262144, as the llama.cpp GGUF rows use)
#   MLX_PORT        server port (default 11234, mlx-serve's own default)
#   MLX_GPU_CEILING_GIB  plan memory as a smaller Mac would (default: this Mac's wired set)
#   MLX_ALLOW_OVERSIZE   1 to start even when min unified exceeds the wired limit (default:
#                        refuse — the exact min_unified_gb accounting in scripts/mlx_memory.py)
#   MLX_MAX_RESTARTS     supervisor restarts after a healthy start (default 20, as llama-server)
#   MLX_SERVE_BIN   the server binary (default mlx-serve)
#   MLX_SERVE_ARGS  extra mlx-serve flags (e.g. --memory-preset m5-256)
#   MLX_SKIP_NUDGE_PROBE  1 to skip the EMPTY_NUDGE live verification (not for leaderboard runs)
#
# plus everything scripts/run_benchmark.sh takes (BENCHMARK, TASKS, N_ATTEMPTS, ...).
#
# Memory contract: scripts/mlx_memory.py measures the exact bill — every safetensors tensor
# at its stored dtype, KV at MLX_CTX (sliding-window layers capped at their window), compute
# overhead — and refuses a start above the Mac's ~75% wired limit unless allowed. The measured
# MLX_MIN_UNIFIED_GB is echoed for the run log, so a leaderboard row carries its memory bound.
set -euo pipefail
: "${MLX_MODEL:?Set MLX_MODEL (a local dir or org/repo)}"
REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
MLX_CTX="${MLX_CTX:-262144}"
PORT="${MLX_PORT:-11234}"
ALIAS="$(basename "${MLX_MODEL%%/}")"
export HF_XET_HIGH_PERFORMANCE=0

# ---- weights: local dir, or one pinned commit of MLX_MODEL ---------------------------------
if [[ -d "${MLX_MODEL%%/}" ]]; then
  MODEL_DIR="${MLX_MODEL%%/}"
  echo "Model dir: $MODEL_DIR"
else
  MLX_REVISION="${MLX_REVISION:-$(python3 "$REPO_ROOT/scripts/gguf_revision.py" resolve "$MLX_MODEL" || true)}"
  REV_ARGS=(); [[ -n "$MLX_REVISION" ]] && REV_ARGS=(--revision "$MLX_REVISION")
  MODEL_DIR="${MLX_MODEL_DIR:-/tmp/mlx-model}"
  mkdir -p "$MODEL_DIR"
  echo "Downloading $MLX_MODEL at ${MLX_REVISION:-default branch}"
  hf download "$MLX_MODEL" "${REV_ARGS[@]}" --local-dir "$MODEL_DIR" >/dev/null
fi
export MODEL_REVISION_FILE=/tmp/model_revision.json
if [[ -n "${MLX_REVISION:-}" ]]; then
  python3 "$REPO_ROOT/scripts/gguf_revision.py" record "$MLX_MODEL" "$MLX_REVISION" \
    "$MODEL_DIR" "$MODEL_REVISION_FILE" || true
fi

# ---- exact min_unified_gb accounting, then the start gate ----------------------------------
MEASURE="$(python3 "$REPO_ROOT/scripts/mlx_memory.py" measure "$MODEL_DIR" --ctx "$MLX_CTX")"
echo "$MEASURE"
MIN_UNIFIED="$(sed -n 's/^MLX_MIN_UNIFIED_GB=//p' <<<"$MEASURE")"
echo "MLX_MIN_UNIFIED_GB=$MIN_UNIFIED"
HOST_GB="$(python3 - <<'PY'
import subprocess, sys
try:
    out = subprocess.run(["sysctl", "-n", "hw.memsize"], capture_output=True, text=True)
    if out.returncode != 0:
        sys.exit(1)  # not a Mac (a dev-box dry run): the gate runs inside mlx_memory --check
    print(float(out.stdout.strip()) / 1e9)
except Exception:
    sys.exit(1)
PY
)" || HOST_GB=""
if [[ -n "$HOST_GB" ]]; then
  if python3 -c "import sys; sys.exit(0 if float('$MIN_UNIFIED') > float('$HOST_GB') * 0.75 else 1)"; then
    if [[ "${MLX_ALLOW_OVERSIZE:-0}" != "1" ]]; then
      echo "Refusing to start: min unified $MIN_UNIFIED GB exceeds the wired limit \\
(0.75 x $HOST_GB GB host). Free a RAM tier or pass MLX_ALLOW_OVERSIZE=1 — the serve would \\
swap, and the rows would lie."
      exit 1
    fi
    echo "MLX_ALLOW_OVERSIZE=1: starting past the wired limit at your request"
  fi
fi

# ---- serve under a small supervisor, wait for /health --------------------------------------
LOG=/tmp/mlx-serve.log
HOST="${MLX_HOST:-127.0.0.1}"
CEILING_ARGS=()
if [[ -n "${MLX_GPU_CEILING_GIB:-}" ]]; then CEILING_ARGS=(--gpu-ceiling-gib "$MLX_GPU_CEILING_GIB"); fi
CHILD_PID_FILE=/tmp/mlx-serve.pid
supervise_server() {
  local restarts=0 rc
  while :; do
    # shellcheck disable=SC2086
    "$MLX_SERVE_BIN" --model "$MODEL_DIR" --serve --host "$HOST" --port "$PORT" \
      --ctx-size "$MLX_CTX" ${CEILING_ARGS[@]+"${CEILING_ARGS[@]}"} ${MLX_SERVE_ARGS:-} \
      >>"$LOG" 2>&1 &
    echo $! >"$CHILD_PID_FILE"
    wait $! && rc=0 || rc=$?
    [[ -f /tmp/mlx-serve.healthy ]] || return "$rc"
    restarts=$((restarts + 1))
    echo "MLX_SERVER_RESTART n=$restarts exit=$rc at $(date -u +%FT%TZ)" >>"$LOG"
    [[ "$restarts" -le "${MLX_MAX_RESTARTS:-20}" ]] || { echo "mlx-serve: too many restarts"; return "$rc"; }
    sleep 5
  done
}
rm -f /tmp/mlx-serve.healthy
: >"$LOG"
supervise_server &
SERVER_PID=$!
trap 'kill "$SERVER_PID" 2>/dev/null || true; kill "$(cat "$CHILD_PID_FILE" 2>/dev/null)" 2>/dev/null || true' EXIT

echo "Waiting for mlx-serve (pid $SERVER_PID, ctx $MLX_CTX)"
for _ in $(seq 1 360); do
  code="$(curl -s -o /dev/null -w '%{http_code}' "http://127.0.0.1:$PORT/health" || true)"
  if [[ "$code" == "200" ]]; then touch /tmp/mlx-serve.healthy; break; fi
  if ! kill -0 "$SERVER_PID" 2>/dev/null; then echo "mlx-serve exited:"; tail -50 "$LOG"; exit 1; fi
  sleep 5
done
[[ "$(curl -s -o /dev/null -w '%{http_code}' "http://127.0.0.1:$PORT/health")" == "200" ]] \
  || { echo "mlx-serve not healthy after 30 min"; tail -50 "$LOG"; exit 1; }
echo "mlx-serve healthy"

# ---- EMPTY_NUDGE verification: the server's side, before the bench -------------------------
if [[ "${MLX_SKIP_NUDGE_PROBE:-0}" != "1" ]]; then
  PROBE_OUT="$(python3 "$REPO_ROOT/scripts/probe_mlx_nudge.py" live \
    --url "http://127.0.0.1:$PORT" --model "$ALIAS" --min-ctx 8192)"
  echo "$PROBE_OUT"
  SERVED_ID="$(sed -n 's/^MLX_SERVED_MODEL_ID=//p' <<<"$PROBE_OUT")"
  [[ -n "$SERVED_ID" ]] && MODEL_ID="$SERVED_ID"
fi

# ---- metrics: an MLX_METRICS line every 5 minutes, like LLAMA_METRICS ----------------------
metrics_loop() {
  local interval="${MLX_METRICS_INTERVAL:-300}"
  while kill -0 "$SERVER_PID" 2>/dev/null; do
    sleep "$interval"
    kill -0 "$SERVER_PID" 2>/dev/null || return 0
    curl -sf "http://127.0.0.1:$PORT/metrics.json" \
      | python3 -c 'import json,sys
try:
  m=json.load(sys.stdin)
except Exception:
  sys.exit()
pick={k:m[k] for k in m if any(s in k.lower() for s in ("token","memory","footprint","request"))}
print("MLX_METRICS", json.dumps(pick, default=str)[:600])' || true
  done
}
metrics_loop &

# ---- the benchmark -------------------------------------------------------------------------
export PROVIDER="mlx-serve"
export MODEL_BASE_URL="http://127.0.0.1:$PORT/v1"
export MODEL_ID="${MODEL_ID:-$ALIAS}"
status=0
bash "$REPO_ROOT/scripts/run_benchmark.sh" "$@" || status=$?

echo "--- EMPTY_NUDGE verification of this run (pi log) ---"
PI_LOG="$(ls -t /logs/agent/*.jsonl 2>/dev/null | head -1 || true)"
if [[ -n "$PI_LOG" && "${MLX_SKIP_NUDGE_PROBE:-0}" != "1" ]]; then
  python3 "$REPO_ROOT/scripts/probe_mlx_nudge.py" verify --log "$PI_LOG" \
    --out /tmp/mlx-nudge-verify.json || status=$?
fi

echo "--- mlx-serve log (tail) ---"
grep -c "MLX_SERVER_RESTART" "$LOG" | sed 's/^/mlx-serve restarts: /' || true
grep -iE "error|fail|out of memory|refus" "$LOG" | tail -20 || true
tail -5 "$LOG"
exit "$status"
