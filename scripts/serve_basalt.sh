#!/usr/bin/env bash
# Serve a .basalt pack with the Basalt engine (github.com/jesdga95/basalt, MIT; a Blackwell-only CUDA 13 engine with its own
# OpenAI-compatible server: chat completions with tool calls, reasoning_content, llama.cpp's /apply-template), then run a
# benchmark profile against it. What scripts/launch_job.sh runs when BASALT_MODEL is set (image: the llama.cpp CUDA image,
# Ubuntu 24.04 with Python: the release archive needs glibc 2.38; its programs link the CUDA runtime statically and load
# cuBLAS 13, installed here from NVIDIA's wheel; the driver must be R580 or newer, RTX PRO 6000 runs 620).
#
#   BASALT_MODEL     Hub repo of the pack (also the served model name)
#   BASALT_FILE      the .basalt file in it
#   BASALT_REVISION  commit of BASALT_MODEL to download (default: main)
#   BASALT_VERSION   release tag of the engine archive basalt-<tag>-linux-x64.tar.gz (default v0.12.0; the card's standard
#                    packs run on v0.11.0+, the *-STQDrafter packs need a source build of main)
#   BASALT_CTX       --max-context per conversation (default 262144)
#   BASALT_PARALLEL  --max-running, conversations decoded at once (default N_CONCURRENT, else 4); the KV pool is held for all
#                    of them (--kv-pool full), so no slot waits for room
#   BASALT_KV        --kv (default int8, the card's recommendation)
#   BASALT_SPEC      --spec, the bundled DFlash 2 drafter's block (default 16, the card's; 0 turns drafting off)
#   BASALT_SAMPLING  default sampling flags (default "--temperature 1.0 --top-p 0.95", as the llama.cpp Muse rows)
#   BASALT_ANSWER_ROOM  --answer-room (default 0: off). v0.12.0's default, auto, keeps max(512, cap / 4) of every thinking
#                    request's max_tokens for the answer and closes the thinking there (the probe logged "thinking budget
#                    24555 tokens, output cap 32768"): a server-side thinking cap that llama.cpp and our other rows don't
#                    have. With 0 and no --reasoning-budget-tokens (unset: no budget) thinking runs to max_tokens. Checked at
#                    start: one short thinking request must not log a "thinking budget" line.
#   BASALT_ARGS      extra `basalt serve` flags
#   BASALT_PREBENCH_ARGS  run scripts/bench_openai.py --chat with these options (e.g. "--concurrency|1,4") before the
#                    benchmark ("|" separates words), as FERMION_PREBENCH_ARGS in serve_fermion.sh
# GPU memory: nvidia-smi is sampled every 10 s for the whole job; the peak is printed (BASALT VRAM peak).
# The server binds 127.0.0.1 with no key; with SERVE_EXPOSED=1 a small TCP forwarder publishes it on 0.0.0.0:8080.
set -euo pipefail
REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
: "${BASALT_MODEL:?BASALT_MODEL is the pack repo}" "${BASALT_FILE:?BASALT_FILE is the .basalt file}"
VERSION="${BASALT_VERSION:-v0.12.0}"
INNER_PORT=8000
PORT=8080
OPT=/opt/basalt

nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader || true
t0=$(date +%s)
mkdir -p "$OPT" /models
python3 - "$VERSION" "$OPT" <<'PY'
import hashlib, sys, tarfile, urllib.request
tag, dest = sys.argv[1], sys.argv[2]
url = f"https://github.com/jesdga95/basalt/releases/download/{tag}/basalt-{tag}-linux-x64.tar.gz"
path = f"/tmp/basalt-{tag}.tar.gz"
urllib.request.urlretrieve(url, path)
print("Basalt archive", url, "sha256", hashlib.sha256(open(path, "rb").read()).hexdigest())
with tarfile.open(path) as t:
    t.extractall(dest, filter="data")
PY
ROOT=$(dirname "$(find "$OPT" -maxdepth 3 -path '*/bin/basalt' -type f | head -1)")/..
ROOT=$(cd "$ROOT" && pwd)
# cuBLAS 13 (libcublas.so.13, libcublasLt.so.13): NVIDIA's wheel of CUDA 13.0 Update 2, the toolkit the release archive
# is built with, on the loader's path
uv venv -q /opt/cuda13 && VIRTUAL_ENV=/opt/cuda13 uv pip install -q "nvidia-cublas==13.1.0.3"
CUBLAS_DIR=$(dirname "$(find /opt/cuda13 -name 'libcublas.so.13*' | head -1)")
export LD_LIBRARY_PATH="$CUBLAS_DIR${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
(cd "$ROOT" && uv sync -q)
"$ROOT/bin/basalt" --version || true
"$ROOT/bin/basalt" doctor 2>&1 | tail -20 || true
python3 - "$BASALT_MODEL" "$BASALT_FILE" "${BASALT_REVISION:-main}" <<'PY'
import sys
from huggingface_hub import HfApi, hf_hub_download
repo, name, rev = sys.argv[1:4]
print("MODEL_REVISION", HfApi().model_info(repo, revision=rev).sha)
print(hf_hub_download(repo, name, revision=rev, local_dir="/models"))
PY
echo "Installed and downloaded in $(( $(date +%s) - t0 ))s"

VRAM_LOG=/tmp/basalt-vram.csv
( set +e; while true; do nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader,nounits 2>/dev/null \
    | sed "s/^/$(date +%s), /" >>"$VRAM_LOG"; sleep 10; done ) &
VRAM_PID=$!
vram_peak() {
  python3 - "$VRAM_LOG" <<'PY' || true
import sys
rows = [[float(x) for x in l.split(",")] for l in open(sys.argv[1]) if l.count(",") == 2]
if rows:
    peak = max(rows, key=lambda r: r[1])
    print(f"BASALT VRAM peak {peak[1] / 1024:.2f} GiB of {peak[2] / 1024:.1f} GiB ({len(rows)} samples)")
PY
}

LOG=/tmp/basalt-server.log
# The task sandboxes reach the server through the job's exposed URL (MODEL_RELAY_UPSTREAM, <job>--8080.hf.jobs). Basalt's
# DNS-rebinding check refuses a Host it does not know ("refused Host ... (--api-key KEY, or --allowed-host)": the first probe,
# 2027-01-02, had every agent request refused and 8/8 at 0), so that one name is allowed.
RELAY_HOST="${HF_JOB_ID:+$HF_JOB_ID--$PORT.hf.jobs}"
# shellcheck disable=SC2086
"$ROOT/bin/basalt" serve "/models/$BASALT_FILE" --alias "$BASALT_MODEL" --host 127.0.0.1 --port "$INNER_PORT" --gpu 0 \
  --kv "${BASALT_KV:-int8}" --max-context "${BASALT_CTX:-262144}" \
  --max-running "${BASALT_PARALLEL:-${N_CONCURRENT:-4}}" --kv-pool full --spec "${BASALT_SPEC:-16}" \
  --answer-room "${BASALT_ANSWER_ROOM:-0}" \
  ${RELAY_HOST:+--allowed-host "$RELAY_HOST"} ${BASALT_SAMPLING:---temperature 1.0 --top-p 0.95} ${BASALT_ARGS:-} >"$LOG" 2>&1 &
SERVER_PID=$!
trap 'kill "$SERVER_PID" "$VRAM_PID" 2>/dev/null || true' EXIT

loaded() {
  python3 - "$INNER_PORT" <<'PY' 2>/dev/null
import json, sys, urllib.request
h = json.load(urllib.request.urlopen(f"http://127.0.0.1:{sys.argv[1]}/health", timeout=10))
sys.exit(0 if h.get("loaded") or h.get("status") == "ok" and h.get("loaded") is None else 1)
PY
}
echo "Waiting for basalt serve (pid $SERVER_PID)"
for _ in $(seq 1 540); do
  if loaded; then break; fi
  if ! kill -0 "$SERVER_PID" 2>/dev/null; then echo "basalt serve exited:"; tail -80 "$LOG"; exit 1; fi
  sleep 5
done
loaded || { echo "basalt serve not loaded after 45 min"; tail -80 "$LOG"; exit 1; }
tail -25 "$LOG"
python3 -c "import urllib.request; print(urllib.request.urlopen('http://127.0.0.1:$INNER_PORT/health', timeout=10).read()[:1500].decode())" || true
python3 -c "import urllib.request; print(urllib.request.urlopen('http://127.0.0.1:$INNER_PORT/props', timeout=10).read()[:1500].decode())" || true
# Thinking-budget preflight: with --answer-room 0 the server sets no thinking budget, so a thinking request logs no
# "[server] thinking budget N tokens, output cap M (answer-room ...)" line (serve/service_core.py answer_budget in v0.12.0).
# One short request at the row's effort; any such line (or a failed request) stops the job before the benchmark.
budget_check() {
  local before; before=$(grep -c "thinking budget" "$LOG" || true)
  python3 - "$INNER_PORT" "$BASALT_MODEL" "${REASONING_EFFORT:-}" <<'PY' || return 1
import json, sys, urllib.request
port, model, effort = sys.argv[1:4]
body = {"model": model, "messages": [{"role": "user", "content": "What is 17 * 23? Think it through."}], "max_tokens": 2048}
if effort:
    body["reasoning_effort"] = effort
req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions", json.dumps(body).encode(),
                             {"Content-Type": "application/json"})
r = json.load(urllib.request.urlopen(req, timeout=600))
m = r["choices"][0]["message"]
print("Thinking-budget preflight request: finish", r["choices"][0].get("finish_reason"), "reasoning chars",
      len(m.get("reasoning_content") or ""), "answer chars", len(m.get("content") or ""))
PY
  sleep 2
  local after; after=$(grep -c "thinking budget" "$LOG" || true)
  if [[ "$after" != "$before" ]]; then grep "thinking budget" "$LOG" | tail -1; return 1; fi
}
if [[ "${BASALT_ANSWER_ROOM:-0}" == 0 ]]; then
  budget_check || { echo "Thinking budget: the server still caps thinking (answer-room ${BASALT_ANSWER_ROOM:-0}); not running the benchmark"; exit 1; }
  echo "Thinking budget: none (answer-room 0, no reasoning-budget-tokens; no budget line for a thinking request)"
fi
vram_peak
if [[ -n "${BASALT_PREBENCH_ARGS:-}" ]]; then
  echo "--- bench_openai.py --chat before the benchmark: $BASALT_PREBENCH_ARGS ---"
  # shellcheck disable=SC2046
  timeout 2h python3 "$REPO_ROOT/scripts/bench_openai.py" --chat --model "$BASALT_MODEL" --url "http://127.0.0.1:$INNER_PORT" \
    $(tr '|' ' ' <<<"$BASALT_PREBENCH_ARGS") || echo "bench_openai.py failed (exit $?); running the benchmark anyway"
  vram_peak
fi

BASE_PORT="$INNER_PORT"
if [[ "${SERVE_EXPOSED:-}" == 1 ]]; then
  : "${HF_JOB_ID:?SERVE_EXPOSED needs HF_JOB_ID (set in every HF job)}"
  export MODEL_RELAY_UPSTREAM="$HF_JOB_ID--$PORT.hf.jobs"
  python3 "$REPO_ROOT/scripts/tcp_forward.py" "$PORT" "$INNER_PORT" &
  BASE_PORT="$PORT"
  echo "Forwarding 0.0.0.0:$PORT -> 127.0.0.1:$INNER_PORT"
fi

# PROVIDER=basalt: the preflights render through its llama.cpp-compatible /apply-template (harbor_hf/reasoning_history.py)
export MODEL_BASE_URL="http://127.0.0.1:$BASE_PORT/v1" MODEL_ID="$BASALT_MODEL" PROVIDER=basalt
status=0
bash "$REPO_ROOT/scripts/run_benchmark.sh" "$@" || status=$?
echo "--- basalt serve log (tail) ---"
grep -iE "error|out of memory|traceback|refused|preempt" "$LOG" | tail -20 || true
tail -5 "$LOG"
python3 -c "import urllib.request; print(urllib.request.urlopen('http://127.0.0.1:$INNER_PORT/metrics', timeout=10).read()[:3000].decode())" || true
vram_peak
exit "$status"
