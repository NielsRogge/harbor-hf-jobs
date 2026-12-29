#!/usr/bin/env bash
# Serve a Hub model with vLLM on this machine's GPU(s), then run a benchmark profile against it
# (MODEL_BASE_URL=http://127.0.0.1:8080/v1, terminus-2). What scripts/launch_job.sh runs when
# VLLM_MODEL is set: the orchestrator job then uses a vLLM image and a GPU flavor, and the model
# never leaves the job. The benchmark runs from the venv at $HARBOR_VENV (set up by launch_job.sh),
# so that Harbor's dependencies don't change the image's vLLM install.
#
#   VLLM_MODEL        Hub repo to serve, e.g. ukisai/Swift-Qwen4-35B-A3B-FP8
#   VLLM_PIP_EXTRA    optional pip package(s) installed into the vLLM image before launch (e.g. subfp4==0.6.0)
#   SUBFP4_E8_KV      optional SubFP4 E8-KV mode (e8_k4v2 or e8_k2v2_qjl); auto-adds HND layout, block-size 128, TRITON_ATTN & sliding_window skip
#   VLLM_MAX_LEN      context length (default 262144)
#   VLLM_MAX_SEQS     concurrent sequences (default N_CONCURRENT, else 16)
#   VLLM_ARGS         extra `vllm serve` flags (default: the Qwen4 reasoning parser and trust-remote-code)
#   VLLM_DOWNLOAD=1   download VLLM_MODEL to a local folder first and serve that path (served under the repo
#                     id): NemoChonk's fork reads the checkpoint's safetensors headers from a local path only
#   VLLM_REVISION     pin VLLM_MODEL to this commit (downloads it to a local folder first, as VLLM_DOWNLOAD=1)
#   VLLM_UNPACK=1     run the repo's own unpack.py on the download and serve its output (packed checkpoints, e.g.
#                     LoyalAI/Loyal-Puli-30B); needs VLLM_REVISION, so the code that runs is a known version
#   VLLM_GIT_REPO     install vLLM from this git repo before serving (a model's own fork, e.g.
#                     https://github.com/mistral/Mistral5-NemoChonk-Preview), at VLLM_GIT_REF (default: its head),
#                     with the precompiled kernels of vLLM commit VLLM_PRECOMPILED_COMMIT (no CUDA build); a ref that is
#                     on no branch (a pull request's head commit) is fetched by name
#   VLLM_PREBENCH_ARGS  run scripts/bench_openai.py with these options (e.g. "--concurrency|1,4") against the server
#                     before the benchmark ("|" separates words), as LLAMA_PREBENCH_ARGS in serve_llama.sh (probes)
# plus everything scripts/run_benchmark.sh takes (BENCHMARK, TASKS, N_ATTEMPTS, ...).
set -euo pipefail
: "${VLLM_MODEL:?Set VLLM_MODEL}"
REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
MAX_LEN="${VLLM_MAX_LEN:-262144}"
MAX_SEQS="${VLLM_MAX_SEQS:-${N_CONCURRENT:-16}}"
ARGS="${VLLM_ARGS:---reasoning-parser qwen4 --trust-remote-code}"
if [[ -n "${VLLM_GIT_REPO:-}" ]]; then
  t0=$(date +%s)
  command -v git >/dev/null || { apt-get update -qq && apt-get install -y -qq git >/dev/null; }
  git clone -q "$VLLM_GIT_REPO" /opt/vllm-src
  # A commit that's on no branch (e.g. a pull request's head) isn't in the clone: fetch it by name.
  [[ -n "${VLLM_GIT_REF:-}" ]] && { git -C /opt/vllm-src checkout -q "$VLLM_GIT_REF" 2>/dev/null ||
    { git -C /opt/vllm-src fetch -q origin "$VLLM_GIT_REF" && git -C /opt/vllm-src checkout -q FETCH_HEAD; }; }
  echo "vLLM from $VLLM_GIT_REPO @ $(git -C /opt/vllm-src rev-parse HEAD)"
  # PIP_BREAK_SYSTEM_PACKAGES: some vLLM images are Ubuntu 24.04 with the system Python (PEP 668)
  ( cd /opt/vllm-src && export PIP_BREAK_SYSTEM_PACKAGES=1 && pip install -q 'setuptools>=78.1.1,<81.0.0' 'setuptools-rust>=1.9.0,<1.14' &&
    export VLLM_USE_PRECOMPILED=1 && { [[ -z "${VLLM_PRECOMPILED_COMMIT:-}" ]] || export VLLM_PRECOMPILED_WHEEL_COMMIT="$VLLM_PRECOMPILED_COMMIT"; } &&
    pip install -q -e . --no-build-isolation )
  echo "vLLM installed in $(( $(date +%s) - t0 ))s"
fi
# Chat template defaults, applied even to a request without them: keep earlier turns' reasoning wherever the template
# can (preserve_thinking and its equivalents, as llama-server's default --reasoning-preserve does; checked before the run
# by harbor_hf/reasoning_history.py), and REASONING_EFFORT. Not with --tokenizer-mode mistral, which has no Jinja
# template (mistral_common writes every turn's reasoning back; the agent sends reasoning_effort per request).
if [[ "$ARGS" != *"--tokenizer-mode mistral"* && "$ARGS" != *"--default-chat-template-kwargs"* ]]; then
  KW='"preserve_thinking":true,"preserve_reasoning":true,"clear_thinking":false,"drop_thinking":false,"truncate_history_thinking":false'
  [[ -n "${REASONING_EFFORT:-}" && "$REASONING_EFFORT" != default ]] && KW="$KW,\"reasoning_effort\":\"$REASONING_EFFORT\""
  ARGS="$ARGS --default-chat-template-kwargs {$KW}"
fi
PORT=8080
# SERVE_EXPOSED=1 (launch_job.sh, in-sandbox agents): listen on all interfaces; the jobs proxy
# publishes the port as https://$HF_JOB_ID--$PORT.hf.jobs behind HF-token auth.
HOST=127.0.0.1
if [[ "${SERVE_EXPOSED:-}" == 1 ]]; then
  : "${HF_JOB_ID:?SERVE_EXPOSED needs HF_JOB_ID (set in every HF job)}"
  HOST=0.0.0.0
  export MODEL_RELAY_UPSTREAM="$HF_JOB_ID--$PORT.hf.jobs"
fi
# These agents (and AutomationBench, SERVE_TOOLS=1) call the model with native tool calls (terminus-2 does not), which
# vLLM refuses ("auto" tool choice requires --enable-auto-tool-choice and --tool-call-parser).
# VLLM_TOOL_PARSER: the model family's parser in vLLM (qwen4 covers Qwen4 and its fine-tunes).
if [[ "${SERVE_EXPOSED:-}" == 1 || "${SERVE_TOOLS:-}" == 1 ]]; then
  ARGS="$ARGS --enable-auto-tool-choice --tool-call-parser ${VLLM_TOOL_PARSER:-qwen4}"
fi
ALIAS="$VLLM_MODEL"
SERVE_PATH="$VLLM_MODEL"
if [[ "${VLLM_DOWNLOAD:-}" == 1 || "${VLLM_UNPACK:-}" == 1 || -n "${VLLM_REVISION:-}" ]]; then
  t0=$(date +%s); SERVE_PATH="/models/${VLLM_MODEL//\//--}"
  python3 -c "import sys; from huggingface_hub import snapshot_download; snapshot_download(sys.argv[1], revision=sys.argv[2] or None, local_dir=sys.argv[3])" \
    "$VLLM_MODEL" "${VLLM_REVISION:-}" "$SERVE_PATH" >/dev/null
  echo "Downloaded $VLLM_MODEL${VLLM_REVISION:+ at $VLLM_REVISION} to $SERVE_PATH ($(du -sh "$SERVE_PATH" | cut -f1), $(( $(date +%s) - t0 ))s)"
fi
if [[ "${VLLM_UNPACK:-}" == 1 ]]; then
  : "${VLLM_REVISION:?VLLM_UNPACK runs code from the repo: pin VLLM_REVISION}"
  t0=$(date +%s); packed="$SERVE_PATH"; SERVE_PATH="$packed-unpacked"
  env -u HF_TOKEN python3 "$packed/unpack.py" "$SERVE_PATH" --device cuda
  echo "Unpacked to $SERVE_PATH ($(du -sh "$SERVE_PATH" | cut -f1), $(( $(date +%s) - t0 ))s)"
fi
# vLLM middleware kept in this repo (scripts/*.py, e.g. --middleware puli_credit.Credit)
if [[ "$ARGS" == *"--middleware"* ]]; then export PYTHONPATH="$REPO_ROOT/scripts${PYTHONPATH:+:$PYTHONPATH}"; fi

nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader || true
if [[ -n "${VLLM_PIP_EXTRA:-}" ]]; then
  # shellcheck disable=SC2086
  PIP_BREAK_SYSTEM_PACKAGES=1 pip install --no-deps -q $VLLM_PIP_EXTRA
fi
if [[ -n "${SUBFP4_E8_KV:-}" ]]; then
  export SUBFP4_E8_KV
  export SUBFP4_E8KV_DTYPE="${SUBFP4_E8KV_DTYPE:-$SUBFP4_E8_KV}"
  export VLLM_KV_CACHE_LAYOUT="${VLLM_KV_CACHE_LAYOUT:-HND}"
  [[ "$ARGS" == *"--kv-cache-dtype"* ]] || ARGS="$ARGS --kv-cache-dtype $SUBFP4_E8_KV"
  [[ "$ARGS" == *"--kv-cache-dtype-skip-layers"* ]] || ARGS="$ARGS --kv-cache-dtype-skip-layers sliding_window"
  [[ "$ARGS" == *"--block-size"* ]] || ARGS="$ARGS --block-size 128"
  [[ "$ARGS" == *"--attention-backend"* ]] || ARGS="$ARGS --attention-backend TRITON_ATTN"
fi
python3 -c "import vllm; print('vllm', vllm.__version__)" || true

LOG=/tmp/vllm-server.log
# shellcheck disable=SC2086
vllm serve "$SERVE_PATH" --host "$HOST" --port "$PORT" --served-model-name "$ALIAS" \
  --max-model-len "$MAX_LEN" --max-num-seqs "$MAX_SEQS" --gpu-memory-utilization 0.92 \
  --enable-prefix-caching $ARGS >"$LOG" 2>&1 &
SERVER_PID=$!
trap 'kill "$SERVER_PID" 2>/dev/null || true' EXIT

health() { python3 -c "import urllib.request,sys; urllib.request.urlopen('http://127.0.0.1:$PORT/health', timeout=5)" 2>/dev/null; }
echo "Waiting for vLLM (pid $SERVER_PID, $MAX_SEQS seqs x $MAX_LEN ctx)"
for _ in $(seq 1 540); do
  if health; then break; fi
  if ! kill -0 "$SERVER_PID" 2>/dev/null; then echo "vLLM exited:"; tail -80 "$LOG"; exit 1; fi
  sleep 5
done
health || { echo "vLLM not healthy after 45 min"; tail -80 "$LOG"; exit 1; }
grep -E "Powered by|Loading weights took|model weights took|KV cache|Maximum concurrency|quantization|version" "$LOG" | head -20 || true

# Every VLLM_METRICS_INTERVAL seconds (default 300; 0 = off): vLLM's own throughput log lines.
( interval="${VLLM_METRICS_INTERVAL:-300}"; [[ "$interval" -gt 0 ]] || exit 0
  while kill -0 "$SERVER_PID" 2>/dev/null; do sleep "$interval"; grep "throughput" "$LOG" | tail -1; done ) &

if [[ -n "${VLLM_PREBENCH_ARGS:-}" ]]; then
  echo "--- bench_openai.py before the benchmark: $VLLM_PREBENCH_ARGS ---"
  # shellcheck disable=SC2046
  timeout 2h python3 "$REPO_ROOT/scripts/bench_openai.py" --model "$ALIAS" --url "http://127.0.0.1:$PORT" \
    $(tr '|' ' ' <<<"$VLLM_PREBENCH_ARGS") || echo "bench_openai.py failed (exit $?); running the benchmark anyway"
fi

export MODEL_BASE_URL="http://127.0.0.1:$PORT/v1" MODEL_ID="$ALIAS" PROVIDER=vllm
export PATH="${HARBOR_VENV:+$HARBOR_VENV/bin:}$PATH"
status=0
bash "$REPO_ROOT/scripts/run_benchmark.sh" "$@" || status=$?
echo "--- vLLM log (tail) ---"
grep -iE "error|out of memory" "$LOG" | tail -20 || true
tail -5 "$LOG"
exit "$status"
