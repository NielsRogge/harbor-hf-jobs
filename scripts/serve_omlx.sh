#!/usr/bin/env bash
# Serve an MLX checkpoint (e.g. Jundot's oQh trellis quants) with oMLX on this Apple Silicon Mac,
# then run a benchmark profile against it (MODEL_BASE_URL=http://127.0.0.1:$OMLX_PORT/v1). The Mac counterpart of scripts/serve_llama.sh: Harbor runs here, the model is
# served here, and the sandboxes stay remote as HF Jobs (HFJobsEnvironment), so only the model
# runs on the Mac.
#
# AGENT=terminus-2 (default) runs in the Harbor process and needs nothing more. AGENT=pi (the index's
# agent) runs inside the sandbox and reaches the Mac through a tunnel you start first:
#   1. point an HTTPS tunnel at http://127.0.0.1:$OMLX_GATEWAY_PORT (never at $OMLX_PORT: that would
#      publish oMLX's admin pages);
#   2. set MODEL_RELAY_UPSTREAM to the tunnel's hostname, without https://.
# scripts/model_gateway.py listens on that port and accepts only MODEL_RELAY_TOKEN (made up per run when
# unset). The sandboxes send that key to the tunnel, never the HF token (harbor_hf/model_auth.py).
#
# Setup (once, no admin needed): a Python 3.12 venv in $OMLX_HOME/.venv with the oMLX release
# wheel (0.8.6+: older ones have security holes fixed there; the wheel ships the trellis Metal kernels, a source build needs
# full Xcode), huggingface_hub[cli], and xgrammar + tiktoken, which the Qwen4 repos' tokenizer
# code imports (trust_remote_code). Harbor goes in its own venv first on PATH. Each server log
# line "Chat completion: ... (N tok/s)" is one request's generation speed.
#
#   OMLX_REPO        e.g.Jundot/Qwen4-35B-A3B-oQ4h-mtp (downloaded to $OMLX_HOME/models/<name>)
#   OMLX_REVISION    pin the repo to one commit (default: its head now); recorded with each file's sha256
#                    in results/<job>.json ("model_revision"), as for GGUF runs
#   OMLX_MAX_RESTARTS  restarts after a crash once healthy (default 20, as serve_llama.sh)
#   OMLX_GATEWAY_PORT  default 8100 (in-sandbox agents only)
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
IN_SANDBOX=""
if [[ "${AGENT:-terminus-2}" =~ ^(pi|codex|mini-swe-agent)$ ]]; then
  IN_SANDBOX=1
  : "${MODEL_RELAY_UPSTREAM:?AGENT=$AGENT runs in the sandbox: start a tunnel to 127.0.0.1:${OMLX_GATEWAY_PORT:-8100} and set MODEL_RELAY_UPSTREAM to its hostname}"
fi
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
"$PY" -c "import omlx; print('oMLX', omlx.__version__)
import re, sys
m = re.match(r'(\d+)\.(\d+)\.(\d+)(.*)', omlx.__version__)
v, pre = tuple(map(int, m.groups()[:3])), re.match(r'\.?(a|b|rc|dev)', m[4])
if v < (0, 8, 6) or (v == (0, 8, 6) and pre): sys.exit('oMLX 0.8.6 or later is needed (security fixes)')
from omlx.custom_kernels import native_kernel_status as s; print('kernels', {k: v['available'] for k, v in s().items()})"

OMLX_REVISION="${OMLX_REVISION:-$("$PY" "$REPO_ROOT/scripts/gguf_revision.py" resolve "$OMLX_REPO" || true)}"
# The repos' own code runs (trust_remote_code), so a run needs to know which commit it has.
[[ -n "$OMLX_REVISION" ]] || { echo "Could not resolve $OMLX_REPO's commit; set OMLX_REVISION"; exit 1; }
echo "Downloading $OMLX_REPO at $OMLX_REVISION"
t0=$(date +%s)
"$(dirname "$OMLX_BIN")/hf" download "$OMLX_REPO" --revision "$OMLX_REVISION" --local-dir "$MODELS/$NAME" >/dev/null
echo "Model dir: $MODELS/$NAME ($(du -sh "$MODELS/$NAME" | cut -f1), $(( $(date +%s) - t0 ))s)"

export MODEL_REVISION_FILE="$OMLX_HOME/.revision-$NAME.json"
"$PY" "$REPO_ROOT/scripts/gguf_revision.py" record "$OMLX_REPO" "$OMLX_REVISION" "$MODELS/$NAME" "$MODEL_REVISION_FILE" || true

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
# The server runs model-repo code, so it gets no HF token: not from the environment, nor from the
# default token file (HF_HOME points at an empty directory). Restarted if it dies once it has been
# healthy, as in serve_llama.sh; a crash before that is fatal.
STATE="$(mktemp -d "$OMLX_HOME/.run-XXXXXX")"
mkdir -p "$STATE/hf"
server_pid() { cat "$STATE/pid" 2>/dev/null; }
supervise_server() {
  local restarts=0 rc
  while :; do
    # shellcheck disable=SC2086
    env -u HF_TOKEN -u HUGGING_FACE_HUB_TOKEN -u HUGGINGFACE_HUB_TOKEN -u HF_TOKEN_PATH -u MODEL_RELAY_TOKEN \
      HF_HOME="$STATE/hf" HF_HUB_OFFLINE=1 \
      "$OMLX_BIN" serve --model-dir "$MODELS" --host 127.0.0.1 --port "$PORT" \
      --max-concurrent-requests "$PARALLEL" ${OMLX_ARGS:---memory-guard safe} >>"$LOG" 2>&1 &
    echo $! >"$STATE/pid"
    wait $! && rc=0 || rc=$?
    [[ -f "$STATE/healthy" ]] || return "$rc"
    restarts=$((restarts + 1))
    echo "OMLX_SERVER_RESTART n=$restarts exit=$rc at $(date -u +%FT%TZ)" | tee -a "$LOG"
    [[ "$restarts" -le "${OMLX_MAX_RESTARTS:-20}" ]] || { echo "oMLX: too many restarts"; return "$rc"; }
    sleep 5
  done
}
if curl -s -o /dev/null "http://127.0.0.1:$PORT/"; then echo "Port $PORT is already in use; set OMLX_PORT"; exit 1; fi
: >"$LOG"
supervise_server &
SERVER_PID=$!  # the supervisor
GATEWAY_PID="" METRICS_PID=""
cleanup() {
  kill "$SERVER_PID" $GATEWAY_PID $METRICS_PID 2>/dev/null || true
  kill "$(server_pid)" 2>/dev/null || true
  rm -rf "$STATE"
}
trap cleanup EXIT

echo "Waiting for oMLX (pid $SERVER_PID, $PARALLEL concurrent, $CTX ctx)"
for _ in $(seq 1 120); do
  if curl -sf "http://127.0.0.1:$PORT/health" >/dev/null; then break; fi
  if ! kill -0 "$SERVER_PID" 2>/dev/null; then echo "oMLX exited:"; tail -50 "$LOG"; exit 1; fi
  sleep 5
done
curl -sf "http://127.0.0.1:$PORT/health" >/dev/null || { echo "oMLX not healthy after 10 min"; tail -50 "$LOG"; exit 1; }
touch "$STATE/healthy"
curl -sf "http://127.0.0.1:$PORT/v1/models" | "$PY" -c "import json,sys; print('models:', [m['id'] for m in json.load(sys.stdin)['data']])"

footprint_gb() {  # the oMLX process's physical footprint (unified memory incl. Metal buffers), GB
  footprint -p "$(server_pid)" 2>/dev/null | awk '/phys_footprint:/{v=$2; u=$3} END{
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
    sleep "$interval" >/dev/null 2>&1 &  # in the background, so that cleanup can end this loop at once
    wait $!
  done
}
metrics_loop &
METRICS_PID=$!

# In-sandbox agents: the gateway the tunnel points at, checked through the tunnel before any trial starts.
if [[ -n "$IN_SANDBOX" ]]; then
  export MODEL_RELAY_UPSTREAM
  export MODEL_RELAY_TOKEN="${MODEL_RELAY_TOKEN:-$("$PY" -c 'import secrets; print(secrets.token_urlsafe(32))')}"
  "$PY" "$REPO_ROOT/scripts/model_gateway.py" "${OMLX_GATEWAY_PORT:-8100}" "$PORT" &
  GATEWAY_PID=$!
  ok=""
  for _ in $(seq 1 12); do
    # The key goes in through a file descriptor, so that it is not in the process list.
    if curl -sf -m 20 -H @<(printf 'Authorization: Bearer %s' "$MODEL_RELAY_TOKEN") \
         "https://$MODEL_RELAY_UPSTREAM/v1/models" >/dev/null; then ok=1; break; fi
    kill -0 "$GATEWAY_PID" 2>/dev/null || { echo "Gateway exited (port ${OMLX_GATEWAY_PORT:-8100} in use?)"; exit 1; }
    sleep 5
  done
  [[ -n "$ok" ]] || { echo "https://$MODEL_RELAY_UPSTREAM does not reach the gateway"; exit 1; }
  code="$(curl -s -m 20 -o /dev/null -w '%{http_code}' "https://$MODEL_RELAY_UPSTREAM/v1/models" || true)"
  [[ "$code" == 401 ]] || { echo "The tunnel answers $code without the key, not 401: is it pointed at oMLX itself?"; exit 1; }
  echo "Tunnel OK: $MODEL_RELAY_UPSTREAM"
fi

export MODEL_BASE_URL="http://127.0.0.1:$PORT/v1" MODEL_ID="$OMLX_REPO" PROVIDER=omlx
status=0
start=$(date +%s)
bash "$REPO_ROOT/scripts/run_benchmark.sh" "$@" || status=$?
echo "OMLX_PEAK footprint_gb=$(cat "$PEAK_FILE") wall_clock_s=$(( $(date +%s) - start ))"
echo "--- oMLX log (tail) ---"
grep -c "OMLX_SERVER_RESTART" "$LOG" | sed 's/^/oMLX restarts: /' || true
grep -iE "error|fail|out of memory|traceback" "$LOG" | tail -20 || true
grep -iE "mtp|accept" "$LOG" | tail -5 || true
tail -5 "$LOG"
exit "$status"
