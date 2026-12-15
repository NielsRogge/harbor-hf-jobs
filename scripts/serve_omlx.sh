#!/usr/bin/env bash
# Serve an MLX checkpoint (e.g. Jundot's oQh trellis quants) with oMLX on this Apple Silicon Mac,
# then run a benchmark profile against it (MODEL_BASE_URL=http://127.0.0.1:$OMLX_PORT/v1,
# terminus-2). The Mac counterpart of scripts/serve_llama.sh: Harbor runs here, the model is
# served here, and the sandboxes stay remote as HF Jobs (HFJobsEnvironment), so only the model
# runs on the Mac. terminus-2 runs in the Harbor process; mini-swe-agent would run inside the
# sandbox and could not reach the Mac.
#
# Setup (once, no admin needed): a Python 3.12 venv in $OMLX_HOME/.venv with the oMLX release
# wheel (0.8.6rc2+ for oQh v2; the wheel ships the trellis Metal kernels, a source build needs
# full Xcode), huggingface_hub[cli], and xgrammar + tiktoken, which the Qwen4 repos' tokenizer
# code imports (trust_remote_code). Harbor goes in its own venv first on PATH. Each server log
# line "Chat completion: ... (N tok/s)" is one request's generation speed.
#
#   OMLX_REPO        e.g.Jundot/Qwen4-35B-A3B-oQ4h-mtp (downloaded to $OMLX_HOME/models/<name>)
#   OMLX_HOME        working directory (default ~/omlx-eval): venv in .venv, settings in base/
#   OMLX_BIN         omlx executable (default $OMLX_HOME/.venv/bin/omlx)
#   OMLX_CTX         max prompt tokens per request (default 262144; keep MAX_INPUT_TOKENS below it)
#   OMLX_PARALLEL    max concurrent requests (default N_CONCURRENT, else 1)
#   OMLX_SAMPLING    JSON of per-model sampling settings (default: Qwen's thinking-mode
#                    recommendation, as LLAMA_SAMPLING in serve_llama.sh)
#   OMLX_MTP         1 (default) to draft with the checkpoint's embedded MTP head
#   OMLX_NGRAM_SSD   1 to keep Qwen4's n-gram table on SSD (default 0: it stays in memory, as on llama.cpp)
#   OMLX_SETTINGS    extra JSON merged into the model's settings
#   OMLX_ARGS        extra `omlx serve` flags (default: --memory-guard safe, for shared Macs)
#   OMLX_PORT        default 8000
#   OMLX_LOG         server log (default $OMLX_HOME/logs/omlx-server-<model>-<timestamp>.log, one per run)
#   OMLX_METRICS_INTERVAL  seconds between OMLX_METRICS lines (default 300; 0 = off)
# plus everything scripts/run_benchmark.sh takes (BENCHMARK, TASKS, N_ATTEMPTS, ...).
#
# Each OMLX_METRICS line has, over the interval: generation tok/s per request (generated tokens /
# time spent generating, as LLAMA_METRICS), aggregate generated tok/s, and the oMLX process's
# memory footprint; OMLX_PEAK at the end has the peak footprint and the wall-clock time.
set -euo pipefail
: "${OMLX_REPO:?Set OMLX_REPO}"
REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
OMLX_HOME="${OMLX_HOME:-$HOME/omlx-eval}"
OMLX_BIN="${OMLX_BIN:-$OMLX_HOME/.venv/bin/omlx}"
PY="$(dirname "$OMLX_BIN")/python"
PORT="${OMLX_PORT:-8000}"
PARALLEL="${OMLX_PARALLEL:-${N_CONCURRENT:-1}}"
CTX="${OMLX_CTX:-262144}"
QWEN_SAMPLING='{"temperature": 1.0, "top_p": 0.95, "top_k": 20, "min_p": 0.0, "presence_penalty": 0.0, "repetition_penalty": 1.0}'
SAMPLING="${OMLX_SAMPLING:-$QWEN_SAMPLING}"
NAME="${OMLX_REPO##*/}"
MODELS="$OMLX_HOME/models"
export OMLX_BASE_PATH="$OMLX_HOME/base"
mkdir -p "$MODELS" "$OMLX_BASE_PATH"

sysctl -n machdep.cpu.brand_string hw.memsize | paste -sd' ' - || true
sw_vers -productVersion || true
"$PY" -c "import omlx; print('oMLX', omlx.__version__); from omlx.custom_kernels import native_kernel_status as s; print('kernels', {k: v['available'] for k, v in s().items()})"

echo "Downloading $OMLX_REPO"
t0=$(date +%s)
"$(dirname "$OMLX_BIN")/hf" download "$OMLX_REPO" --local-dir "$MODELS/$NAME" >/dev/null
echo "Model dir: $MODELS/$NAME ($(du -sh "$MODELS/$NAME" | cut -f1), $(( $(date +%s) - t0 ))s)"

# Per-model settings (model_settings.json in OMLX_BASE_PATH), keyed by the directory name. The
# served name is the repo id (model_alias).
"$PY" - "$OMLX_BASE_PATH/model_settings.json" "$NAME" "$OMLX_REPO" "$CTX" "$SAMPLING" \
  "${OMLX_MTP:-1}" "${OMLX_NGRAM_SSD:-0}" "${OMLX_SETTINGS:-"{}"}" <<'PY'
import json, sys
path, name, repo, ctx, sampling, mtp, ngram_ssd, extra = sys.argv[1:]
s = {"model_alias": repo, "trust_remote_code": True, "max_context_window": int(ctx),
     "mtp_enabled": mtp == "1", "qwen4_ple_ssd_offload": ngram_ssd == "1", "is_default": True,
     **json.loads(sampling), **json.loads(extra)}
json.dump({"version": 4, "models": {name: s}}, open(path, "w"), indent=2)
print("model settings:", json.dumps(s))
PY

LOG="${OMLX_LOG:-$OMLX_HOME/logs/omlx-server-$NAME-$(date +%Y%m%d-%H%M%S).log}"  # one per run
mkdir -p "$(dirname "$LOG")"
echo "oMLX server log: $LOG"
# shellcheck disable=SC2086
"$OMLX_BIN" serve --model-dir "$MODELS" --host 127.0.0.1 --port "$PORT" \
  --max-concurrent-requests "$PARALLEL" ${OMLX_ARGS:---memory-guard safe} >"$LOG" 2>&1 &
SERVER_PID=$!
trap 'kill "$SERVER_PID" 2>/dev/null || true' EXIT

echo "Waiting for oMLX (pid $SERVER_PID, $PARALLEL concurrent, $CTX ctx)"
for _ in $(seq 1 120); do
  if curl -sf "http://127.0.0.1:$PORT/health" >/dev/null; then break; fi
  if ! kill -0 "$SERVER_PID" 2>/dev/null; then echo "oMLX exited:"; tail -50 "$LOG"; exit 1; fi
  sleep 5
done
curl -sf "http://127.0.0.1:$PORT/health" >/dev/null || { echo "oMLX not healthy after 10 min"; tail -50 "$LOG"; exit 1; }
curl -sf "http://127.0.0.1:$PORT/v1/models" | "$PY" -c "import json,sys; print('models:', [m['id'] for m in json.load(sys.stdin)['data']])"

footprint_gb() {  # the oMLX process's physical footprint (unified memory incl. Metal buffers), GB
  footprint -p "$SERVER_PID" 2>/dev/null | awk '/phys_footprint:/{v=$2; u=$3} END{
    if (u ~ /^K/) v/=1048576; else if (u ~ /^M/) v/=1024; printf "%.1f", v+0}'
}

# Every OMLX_METRICS_INTERVAL seconds, one OMLX_METRICS line from /api/status's cumulative
# counters: completion tokens and avg_generation_tps (= completion tokens / generation seconds),
# so generation seconds = tokens / tps and per-request tok/s = d(tokens) / d(generation seconds).
PEAK_FILE="$OMLX_HOME/.peak-$NAME"; echo 0 >"$PEAK_FILE"
metrics_loop() {
  local interval="${OMLX_METRICS_INTERVAL:-300}" prev="" cur fp
  [[ "$interval" -gt 0 ]] || return 0
  while kill -0 "$SERVER_PID" 2>/dev/null; do
    fp="$(footprint_gb)"
    awk -v a="$fp" -v f="$PEAK_FILE" 'BEGIN{getline p < f; if (a+0 > p+0) {print a > f}}'
    cur="$(date +%s) $(curl -sf "http://127.0.0.1:$PORT/api/status" | "$PY" -c '
import json, sys; d = json.load(sys.stdin); m = d.get("metrics", d)
c = m.get("total_completion_tokens", 0) or 0; t = m.get("avg_generation_tps", 0) or 0
print(c, c / t if t else 0, m.get("total_requests", 0) or 0)' 2>/dev/null || echo "0 0 0")"
    if [[ -n "$prev" ]]; then
      awk -v a="$prev" -v b="$cur" -v fp="$fp" 'BEGIN{split(a,x," "); split(b,y," "); dt=y[1]-x[1]; if (dt<=0) exit;
        dc=y[2]-x[2]; dg=y[3]-x[3];
        printf "OMLX_METRICS gen_tok_s=%.1f gen_tok_s_per_request=%s requests_done=%d footprint_gb=%s\n",
          dc/dt, (dg>0 ? sprintf("%.1f", dc/dg) : "-"), y[4]-x[4], fp}'
    fi
    prev="$cur"
    sleep "$interval"
  done
}
metrics_loop &

export MODEL_BASE_URL="http://127.0.0.1:$PORT/v1" MODEL_ID="$OMLX_REPO" PROVIDER=omlx
status=0
start=$(date +%s)
bash "$REPO_ROOT/scripts/run_benchmark.sh" "$@" || status=$?
echo "OMLX_PEAK footprint_gb=$(cat "$PEAK_FILE") wall_clock_s=$(( $(date +%s) - start ))"
echo "--- oMLX log (tail) ---"
grep -iE "error|fail|out of memory|traceback" "$LOG" | tail -20 || true
grep -iE "mtp|accept" "$LOG" | tail -5 || true
tail -5 "$LOG"
exit "$status"
