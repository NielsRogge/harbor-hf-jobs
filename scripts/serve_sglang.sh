#!/usr/bin/env bash
# Serve a Hub model with SGLang on this machine's GPU, then run a benchmark profile against it
# (MODEL_BASE_URL=http://127.0.0.1:8080/v1, terminus-2). What scripts/launch_job.sh runs when
# SGLANG_MODEL is set. Made for models that ship their own SGLang serving kit in the repo
# (e.g. RecursiveSI/flint-v1.1: sglang/install.sh + sglang/serve_h200.sh), so a GGUF port can be
# checked against the reference implementation.
#
#   SGLANG_MODEL    Hub repo to serve, e.g. RecursiveSI/flint-v1.1
#   SGLANG_KIT      directory in the repo holding install.sh and the serve script (default: sglang)
#   SGLANG_SERVE    serve script in that directory (default: serve_h200.sh)
#   SGLANG_ARGS     extra sglang.launch_server flags (appended, so they override the script's)
# plus everything scripts/run_benchmark.sh takes (BENCHMARK, TASKS, N_ATTEMPTS, ...).
set -euo pipefail
: "${SGLANG_MODEL:?Set SGLANG_MODEL}"
REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
KIT="${SGLANG_KIT:-sglang}"
SERVE="${SGLANG_SERVE:-serve_h200.sh}"
MODEL_DIR="${MODEL_DIR:-/models/sglang-model}"
PORT=8080
ALIAS="$SGLANG_MODEL"

nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader || true

echo "Downloading $SGLANG_MODEL"
t0=$(date +%s)
python3 -c "import sys; from huggingface_hub import snapshot_download as s; s(sys.argv[1], local_dir=sys.argv[2], max_workers=16)" "$SGLANG_MODEL" "$MODEL_DIR" >/dev/null
echo "Downloaded $(du -sh "$MODEL_DIR" | cut -f1) in $(( $(date +%s) - t0 ))s"

echo "Installing the model's SGLang kit ($KIT/install.sh)"
bash "$MODEL_DIR/$KIT/install.sh" "$MODEL_DIR/$KIT"
python3 -c "import sglang; print('sglang', sglang.__version__)" || true

LOG=/tmp/sglang-server.log
# shellcheck disable=SC2086
MODEL="$MODEL_DIR" PORT="$PORT" bash "$MODEL_DIR/$KIT/$SERVE" \
  --host "${SERVE_HOST:-127.0.0.1}" --served-model-name "$ALIAS" \
  --max-running-requests "${N_CONCURRENT:-4}" ${SGLANG_ARGS:-} >"$LOG" 2>&1 &
SERVER_PID=$!
trap 'kill "$SERVER_PID" 2>/dev/null || true' EXIT

health() { python3 -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:$PORT/health_generate', timeout=30)" 2>/dev/null; }
echo "Waiting for SGLang (pid $SERVER_PID)"
for _ in $(seq 1 540); do
  if health; then break; fi
  if ! kill -0 "$SERVER_PID" 2>/dev/null; then echo "SGLang exited:"; tail -80 "$LOG"; exit 1; fi
  sleep 5
done
health || { echo "SGLang not healthy after 45 min"; tail -80 "$LOG"; exit 1; }
grep -E "weights loaded|fired up|max_total_num_tokens|KV" "$LOG" | head -10 || true

# Every SGLANG_METRICS_INTERVAL seconds (default 300; 0 = off): SGLang's own decode log line.
( interval="${SGLANG_METRICS_INTERVAL:-300}"; [[ "$interval" -gt 0 ]] || exit 0
  while kill -0 "$SERVER_PID" 2>/dev/null; do sleep "$interval"; grep "Decode batch" "$LOG" | tail -1; done ) &

export MODEL_BASE_URL="http://127.0.0.1:$PORT/v1" MODEL_ID="$ALIAS" PROVIDER=sglang
export PATH="${HARBOR_VENV:+$HARBOR_VENV/bin:}$PATH"
status=0
bash "$REPO_ROOT/scripts/run_benchmark.sh" "$@" || status=$?
echo "--- SGLang log (tail) ---"
grep -iE "error|out of memory" "$LOG" | tail -20 || true
tail -5 "$LOG"
exit "$status"
