#!/usr/bin/env bash
# Serve an EXL3 quant with ExLlamaV3 behind TabbyAPI on this machine's GPU(s), then run a benchmark
# profile against it (MODEL_BASE_URL=http://127.0.0.1:8080/v1, terminus-2). What
# scripts/launch_job.sh runs when EXL3_MODEL is set: the orchestrator job then uses a GPU flavor
# and the python:3.12 image. TabbyAPI, torch (cu128) and the prebuilt exllamav3 wheel go into their
# own venv, so Harbor's install in the system Python is untouched.
#
#   EXL3_MODEL       Hub repo of the EXL3 quant, e.g. Mia-AiLab/Qwen4-35B-A3B-EXL3-v3-24GB
#   EXL3_TEMPLATE    repo:path of a Jinja chat template, copied in as chat_template.jinja when the
#                    quant ships none (default: Qwen/Qwen4-35B-A3B:tokenizer-compat/chat_template.jinja,
#                    the template Qwen4 ships for Jinja-based servers)
#   TABBY_CTX        context per sequence (default 262144)
#   TABBY_PARALLEL   max batch size (default N_CONCURRENT, else 1); KV cache = TABBY_CTX * TABBY_PARALLEL
#   TABBY_CACHE_MODE KV cache precision (default FP16, as llama.cpp's f16 cache)
#   TABBY_DRAFT_MODE speculative decoding: disabled (default) | mtp | ngram
#   TABBY_REF        TabbyAPI commit (default: pinned below)
#   TABBY_VISION     1: load the model's vision tower (TabbyAPI model.vision) for image input, e.g. for HLE-Diamond;
#                    unset for agent benchmarks, whose config.yml stays as it was
#   EXL3_WHEEL       exllamav3 wheel URL (default: the 1.7.4 release wheel pinned below); a row whose quant needs a newer
#                    ExLlamaV3 sets its own release wheel
#   EXL3_WHEEL_SHA256  sha256 of EXL3_WHEEL: when set, the wheel is downloaded and checked before it is installed
#   EXL3_REVISION    commit of EXL3_MODEL to download (default: the repo's default branch)
#   EXL3_SUBDIR      folder of EXL3_MODEL that holds the EXL3 weights, e.g. exllamav3 (default: the repo root): only that
#                    folder is downloaded, and TabbyAPI loads it (model_name <repo name>/<folder>)
#   TABBY_SAMPLING   space-separated key=value sampling defaults that replace the ones below, e.g.
#                    "temperature=1.0 top_p=0.95 top_k=64 min_p=0.0" (keys: temperature top_p top_k min_p
#                    repetition_penalty); a request's own values still win
#   TABBY_PREBENCH_ARGS  run scripts/bench_openai.py with these options (e.g. "--concurrency|1,4") against the server
#                    before the benchmark ("|" separates words), as LLAMA_PREBENCH_ARGS in serve_llama.sh
# Sampling defaults to Qwen's thinking-mode recommendation (the quant's generation_config.json too),
# the same as serve_llama.sh; a request's own values win. LLAMA_BENCH=1 runs LLAMA_BENCH_SCRIPT
# (e.g. scripts/probe_chat.py or scripts/bench_openai.py) with --url instead of a benchmark.
set -euo pipefail
: "${EXL3_MODEL:?Set EXL3_MODEL}"
REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
PARALLEL="${TABBY_PARALLEL:-${N_CONCURRENT:-1}}"
CTX="${TABBY_CTX:-262144}"
TABBY_REF="${TABBY_REF:-9c601088440e225979cc217473a767878beb024b}"
EXL3_WHEEL="${EXL3_WHEEL:-https://github.com/turboderp-org/exllamav3/releases/download/v1.7.4/exllamav3-1.7.4+cu128.torch2.9.0-cp312-cp312-linux_x86_64.whl}"
EXL3_TEMPLATE="${EXL3_TEMPLATE:-Qwen/Qwen4-35B-A3B:tokenizer-compat/chat_template.jinja}"
MODEL_DIR="${MODEL_DIR:-/models}"
NAME="$(basename "$EXL3_MODEL")"
SUBDIR="${EXL3_SUBDIR:-}"
SUBDIR="${SUBDIR#/}"; SUBDIR="${SUBDIR%/}"
[[ "$SUBDIR" != *..* ]] || { echo "EXL3_SUBDIR=$EXL3_SUBDIR: no '..'"; exit 1; }
MODEL_NAME="$NAME${SUBDIR:+/$SUBDIR}"   # TabbyAPI loads model_dir/model_name
WEIGHTS="$MODEL_DIR/$MODEL_NAME"
PORT=8080
TABBY="${TABBY_DIR:-/opt/tabbyAPI}" VENV="${TABBY_VENV:-/opt/tabby-venv}"  # overridable for tests

nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader || true
t0=$(date +%s)
echo "Installing TabbyAPI @ ${TABBY_REF:0:10} with exllamav3 ($(basename "$EXL3_WHEEL"))"
git clone -q https://github.com/theroyallab/tabbyAPI "$TABBY" && git -C "$TABBY" checkout -q "$TABBY_REF"
uv venv -q -p python3.12 "$VENV"
VIRTUAL_ENV="$VENV" uv pip install -q torch==2.9.0 --index-url https://download.pytorch.org/whl/cu128
# The rest of TabbyAPI's dependencies (pyproject's base list), then its Linux cu12 extras.
WHEEL="$EXL3_WHEEL"
if [[ -n "${EXL3_WHEEL_SHA256:-}" ]]; then
  WHEEL="/tmp/$(basename "${EXL3_WHEEL%%\?*}")"
  WHEEL="${WHEEL//%2B/+}"
  curl -fsSL --retry 3 -o "$WHEEL" "$EXL3_WHEEL"
  echo "$EXL3_WHEEL_SHA256  $WHEEL" | sha256sum -c - || { echo "exllamav3 wheel sha256 mismatch"; exit 1; }
fi
VIRTUAL_ENV="$VENV" uv pip install -q torch==2.9.0 "$WHEEL" triton "flash-linear-attention>=0.5.0" \
  --extra-index-url https://download.pytorch.org/whl/cu128 \
  -r <(python3 -c "import tomllib; print('\n'.join(tomllib.load(open('$TABBY/pyproject.toml','rb'))['project']['dependencies']))")
"$VENV/bin/python" -c "import torch, exllamav3, importlib.metadata as m; print('torch', torch.__version__, 'cuda', torch.version.cuda, 'exllamav3', m.version('exllamav3'), torch.cuda.get_device_name(0))"
echo "Installed in $(( $(date +%s) - t0 ))s"

echo "Downloading $EXL3_MODEL${EXL3_REVISION:+ @ ${EXL3_REVISION:0:10}}${SUBDIR:+ ($SUBDIR/ only)}"
t0=$(date +%s)
DL_ARGS=(--local-dir "$MODEL_DIR/$NAME")
[[ -n "${EXL3_REVISION:-}" ]] && DL_ARGS+=(--revision "$EXL3_REVISION")
if [[ -n "$SUBDIR" ]]; then DL_ARGS+=(--include "$SUBDIR/*"); else DL_ARGS+=(--exclude "assets/*"); fi
hf download "$EXL3_MODEL" "${DL_ARGS[@]}" >/dev/null
[[ -e "$WEIGHTS/config.json" ]] || { echo "No config.json in $WEIGHTS"; ls -la "$MODEL_DIR/$NAME"; exit 1; }
if [[ ! -e "$WEIGHTS/chat_template.jinja" ]] && ! grep -q '"chat_template"' "$WEIGHTS/tokenizer_config.json" 2>/dev/null; then
  hf download "${EXL3_TEMPLATE%%:*}" "${EXL3_TEMPLATE#*:}" --local-dir /tmp/template >/dev/null
  cp "/tmp/template/${EXL3_TEMPLATE#*:}" "$WEIGHTS/chat_template.jinja"
  echo "Chat template: $EXL3_TEMPLATE"
fi
echo "Model: $WEIGHTS ($(du -sh "$WEIGHTS" | cut -f1), $(( $(date +%s) - t0 ))s)"
export MODEL_REVISION_FILE=/tmp/model_revision.json
python3 "$REPO_ROOT/scripts/gguf_revision.py" record "$EXL3_MODEL" "${EXL3_REVISION:-}" "$MODEL_DIR/$NAME" "$MODEL_REVISION_FILE" || true

# Sampling defaults (TabbyAPI override_preset, force false): Qwen's thinking-mode recommendation unless TABBY_SAMPLING sets
# other values.
declare -A SAMPLING=([temperature]=1.0 [top_p]=0.95 [top_k]=20 [min_p]=0.0 [repetition_penalty]=1.0)
for kv in ${TABBY_SAMPLING:-}; do
  k="${kv%%=*}" v="${kv#*=}"
  [[ -n "${SAMPLING[$k]+x}" && "$v" =~ ^[0-9]+(\.[0-9]+)?$ ]] || { echo "TABBY_SAMPLING: bad entry $kv"; exit 1; }
  SAMPLING[$k]="$v"
done
echo "Sampling: temperature=${SAMPLING[temperature]} top_p=${SAMPLING[top_p]} top_k=${SAMPLING[top_k]} min_p=${SAMPLING[min_p]} repetition_penalty=${SAMPLING[repetition_penalty]}"

# With SERVE_EXPOSED (set by launch_job.sh for agents that run in the sandboxes, e.g.
# mini-swe-agent), listen on all interfaces so the job's exposed port reaches the server.
HOST=127.0.0.1
if [[ -n "${SERVE_EXPOSED:-}" ]]; then
  : "${HF_JOB_ID:?SERVE_EXPOSED needs HF_JOB_ID (set in every HF job)}"
  HOST=0.0.0.0
  export MODEL_RELAY_UPSTREAM="$HF_JOB_ID--$PORT.hf.jobs"  # the sandboxes' relay reaches the server here
fi
VISION_YAML=""
[[ "${TABBY_VISION:-}" == 1 ]] && VISION_YAML=$'\n  vision: true' && echo "Vision: on (TABBY_VISION=1)"
cat > "$TABBY/config.yml" <<YAML
network:
  host: $HOST
  port: $PORT
  disable_auth: true
  # Set explicitly: TabbyAPI's default ["OAI"] skips its lowercasing validator, so its own check for "oai" fails and
  # /v1/token/encode refuses chat messages, which the reasoning-history preflight sends (2026-12-25: every Pi EXL3 job
  # exited at startup).
  api_servers: ["OAI"]
  enable_metrics: true
  web_ui: false
logging:
  log_prompt: false
  log_requests: false
  log_live_status: false
model:
  model_dir: $MODEL_DIR
  model_name: $MODEL_NAME
  backend: exllamav3
  max_seq_len: $CTX
  cache_size: $((CTX * PARALLEL))
  cache_mode: ${TABBY_CACHE_MODE:-FP16}
  max_batch_size: $PARALLEL
  ngram_ram: true
  reasoning: true${VISION_YAML}
draft_model:
  draft_mode: ${TABBY_DRAFT_MODE:-disabled}
sampling:
  override_preset:
  temperature: {override: ${SAMPLING[temperature]}, force: false}
  top_p: {override: ${SAMPLING[top_p]}, force: false}
  top_k: {override: ${SAMPLING[top_k]}, force: false}
  min_p: {override: ${SAMPLING[min_p]}, force: false}
  repetition_penalty: {override: ${SAMPLING[repetition_penalty]}, force: false}
YAML

LOG=/tmp/tabby-server.log
(cd "$TABBY" && exec "$VENV/bin/python" main.py) >"$LOG" 2>&1 &  # reads ./config.yml
SERVER_PID=$!
trap 'kill "$SERVER_PID" 2>/dev/null || true' EXIT
echo "Waiting for TabbyAPI (pid $SERVER_PID, $PARALLEL x $CTX ctx)"
health() { curl -sf "http://127.0.0.1:$PORT/v1/model" >/dev/null; }
for _ in $(seq 1 540); do
  if health; then break; fi
  if ! kill -0 "$SERVER_PID" 2>/dev/null; then echo "TabbyAPI exited:"; tail -80 "$LOG"; exit 1; fi
  sleep 5
done
health || { echo "TabbyAPI not healthy after 45 min"; tail -80 "$LOG"; exit 1; }
grep -iE "template|loaded|cache|ngram|engram|reasoning|draft|mtp|vram|memory" "$LOG" | head -30 || true
nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader || true

# Same LLAMA_METRICS lines as serve_llama.sh: TabbyAPI's /metrics uses llama.cpp's names under a
# tabbyapi: prefix. Every LLAMA_METRICS_INTERVAL seconds (default 300; 0 = off).
metrics_loop() {
  local interval="${LLAMA_METRICS_INTERVAL:-300}" prev="" cur
  [[ "$interval" -gt 0 ]] || return 0
  while kill -0 "$SERVER_PID" 2>/dev/null; do
    cur="$(date +%s) $(curl -sf "http://127.0.0.1:$PORT/metrics" | awk '
      /^tabbyapi:tokens_predicted_total /{p=$2} /^tabbyapi:prompt_tokens_total /{q=$2}
      /^tabbyapi:requests_processing /{r=$2} /^tabbyapi:tokens_predicted_seconds_total /{g=$2}
      END{printf "%s %s %s %s", p+0, q+0, r+0, g+0}')"
    if [[ -n "$prev" ]]; then
      awk -v a="$prev" -v b="$cur" 'BEGIN{split(a,x," "); split(b,y," "); dt=y[1]-x[1]; if (dt<=0) exit;
        gen=(y[2]-x[2])/dt; pp=(y[3]-x[3])/dt; gs=y[5]-x[5];
        printf "LLAMA_METRICS gen_tok_s=%.1f prompt_tok_s=%.1f in_flight=%d gen_tok_s_per_request=%s\n",
          gen, pp, y[4], (gs>0 ? sprintf("%.1f", (y[2]-x[2])/gs) : "-")}'
    fi
    prev="$cur"
    sleep "$interval"
  done
}
metrics_loop &

if [[ -n "${TABBY_PREBENCH_ARGS:-}" ]]; then
  echo "--- bench_openai.py before the benchmark: $TABBY_PREBENCH_ARGS ---"
  # shellcheck disable=SC2046
  timeout 2h python3 "$REPO_ROOT/scripts/bench_openai.py" --url "http://127.0.0.1:$PORT" \
    $(tr '|' ' ' <<<"$TABBY_PREBENCH_ARGS") || echo "bench_openai.py failed (exit $?); running the benchmark anyway"
  nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader || true
fi

export MODEL_BASE_URL="http://127.0.0.1:$PORT/v1" MODEL_ID="$EXL3_MODEL" PROVIDER=tabbyapi
# HLE-Diamond with images: stop here if the server doesn't read them (TabbyAPI drops images when the model's vision
# tower isn't loaded; scripts/vision_check.py).
if [[ "${BENCHMARK:-}" == hle && -z "${HLE_NO_IMAGES:-}" ]]; then
  python3 "$REPO_ROOT/scripts/vision_check.py" --url "$MODEL_BASE_URL" --model "$EXL3_MODEL" || exit 1
fi
status=0
if [[ "${LLAMA_BENCH:-}" == 1 ]]; then
  # LLAMA_BENCH_SCRIPT may list several scripts (space-separated), run in turn.
  for s in ${LLAMA_BENCH_SCRIPT:-scripts/probe_chat.py scripts/bench_openai.py}; do
    echo "=== $s"
    # shellcheck disable=SC2086
    python3 "$REPO_ROOT/$s" --url "http://127.0.0.1:$PORT" ${LLAMA_BENCH_ARGS:-} || status=$?
  done
else
  bash "$REPO_ROOT/scripts/run_benchmark.sh" "$@" || status=$?
fi
echo "--- TabbyAPI log (tail) ---"
grep -iE "error|traceback|out of memory" "$LOG" | tail -20 || true
tail -5 "$LOG"
exit "$status"
