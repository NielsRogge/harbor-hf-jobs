#!/usr/bin/env bash
# Serve a Pure-Softspace `jolt` model (e.g. merlin-numa/qwen4-35b-a3b-softspace-1t-shadow, compact
# `pbit x Pulsar` H32-E8V-3.25B pack + exact-40L HWM1MLR2 weights) with `jolt` (C11/CUDA + stdlib
# OpenAI-compatible server), then run a benchmark profile against it. What scripts/launch_job.sh runs
# when JOLT_MODEL is set (image: a CUDA devel image with nvcc/gcc/python3; jolt itself uses zero PyTorch).
#
#   JOLT_MODEL     Hub repo of the compact jolt E8V pack + tokenizer + HWM1MLR2 cartridge
#                  (e.g. merlin-numa/qwen4-35b-a3b-softspace-1t-shadow)
#   JOLT_ALIAS     Served model name (default: qwen4-35b-a3b-softspace-1t-shadow)
#   JOLT_REPO      Git URL of the Apache-2.0 jolt engine (default: https://github.com/libdense/qwen4-35b-a3b-softspace-1t.git)
#   JOLT_REF       Pinned jolt commit SHA
#   JOLT_PLE_REPO  Upstream Hub repo providing the 12 untouched Layer-1 PLE shards (default: Qwen/Qwen4-35B-A3B)
#   JOLT_PACK      Filename of the E8V pack inside JOLT_MODEL (default: qwen4_e8v_softspace.bin)
#   JOLT_MLORA     Relative path of the HWM1MLR2 cartridge inside JOLT_MODEL (default: softspace/qwen4_exact40l_r3_075x.mlora.hwm1)
#   JOLT_CTX       Context window per sequence (default: 262144)
#   JOLT_PARALLEL  Concurrent slots / branches (default: N_CONCURRENT, else 4)
#   JOLT_VRAM_MB   Hot expert VRAM cache in MiB (default: auto; 14000 on >=22GB GPUs = 100% of 10,240 E8V experts in VRAM)
#   JOLT_ARGS      Extra flags forwarded to gateway/qwen4_openai_harbor_server.py
#
# Always enables `--strict-openevals` (0 prompt mutation, 0 shadow sandbox, 0 hidden retries, 1 pass/turn).
# With SERVE_EXPOSED=1 (in-sandbox agents such as pi), binds 0.0.0.0:8080 and sets MODEL_RELAY_UPSTREAM.
# LLAMA_BENCH=1 runs LLAMA_BENCH_SCRIPT (e.g. scripts/probe_chat.py or scripts/bench_openai.py) with --url.
set -euo pipefail
: "${JOLT_MODEL:?Set JOLT_MODEL (e.g. merlin-numa/qwen4-35b-a3b-softspace-1t-shadow)}"
REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
ALIAS="${JOLT_ALIAS:-qwen4-35b-a3b-softspace-1t-shadow}"
JOLT_REPO="${JOLT_REPO:-https://github.com/libdense/qwen4-35b-a3b-softspace-1t.git}"
JOLT_REF="${JOLT_REF:-4ddb5a0589a9159419a4f60542563caa669ec8e5}"
PLE_REPO="${JOLT_PLE_REPO:-Qwen/Qwen4-35B-A3B}"
PACK_NAME="${JOLT_PACK:-qwen4_e8v_softspace.bin}"
MLORA_REL="${JOLT_MLORA:-softspace/qwen4_exact40l_r3_075x.mlora.hwm1}"
CTX="${JOLT_CTX:-262144}"
PARALLEL="${JOLT_PARALLEL:-${N_CONCURRENT:-4}}"
PORT=8080
HOST=127.0.0.1

if [[ "${SERVE_EXPOSED:-}" == 1 ]]; then
  : "${HF_JOB_ID:?SERVE_EXPOSED needs HF_JOB_ID (set in every HF job)}"
  HOST=0.0.0.0
  export MODEL_RELAY_UPSTREAM="$HF_JOB_ID--$PORT.hf.jobs"
fi

nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader || true
t0=$(date +%s)

command -v make >/dev/null 2>&1 || (apt-get update -qq >/dev/null && apt-get install -y -qq make >/dev/null)
JOLT_DIR=/tmp/jolt-engine
rm -rf "$JOLT_DIR"
git clone -q "$JOLT_REPO" "$JOLT_DIR"
git -C "$JOLT_DIR" checkout -q "$JOLT_REF"
make -C "$JOLT_DIR" pulsar bin/qwen4_swarm_cuda
echo "Built jolt @ ${JOLT_REF:0:12} in $(( $(date +%s) - t0 ))s"

MODEL_DIR=/tmp/jolt-model
mkdir -p "$MODEL_DIR"
t_dl=$(date +%s)
HF_PY="${HARBOR_VENV:+$HARBOR_VENV/bin/}python3"
"$HF_PY" - "$JOLT_MODEL" "$PLE_REPO" "$MODEL_DIR" <<'PY'
import sys
from huggingface_hub import snapshot_download
jolt_repo, ple_repo, dst = sys.argv[1:4]
snapshot_download(repo_id=jolt_repo, local_dir=dst)
snapshot_download(
    repo_id=ple_repo,
    local_dir=dst,
    allow_patterns=[
        "model.safetensors.index.json",
        "model-0000[1-9]-of-00033.safetensors",
        "model-0001[01]-of-00033.safetensors",
        "model-00033-of-00033.safetensors",
    ],
)
PY
echo "Downloaded jolt E8V pack + 12 PLE shards in $(( $(date +%s) - t_dl ))s"

PACK_FILE="$MODEL_DIR/$PACK_NAME"
MLORA_FILE="$MODEL_DIR/$MLORA_REL"
[[ -f "$PACK_FILE" ]] || { echo "Missing jolt E8V pack: $PACK_FILE"; exit 2; }

GPU_TOTAL_MB="$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits 2>/dev/null | head -n1 | tr -dc '0-9' || echo 8192)"
if [[ -n "${JOLT_VRAM_MB:-}" ]]; then
  VRAM_MB="$JOLT_VRAM_MB"
  CPU_COLD_FLAG="--cpu-cold"
  KV_MULTI_FLAG=()
elif [[ "$GPU_TOTAL_MB" -ge 22000 ]]; then
  # 100% of all 10,240 H32-E8V experts (12.48 GiB) fit directly in VRAM with 0 CPU cold misses
  VRAM_MB=14000
  CPU_COLD_FLAG="--no-cpu-cold"
  KV_MULTI_FLAG=(--kv-q8-multi --coalesce-ms 15)
else
  VRAM_MB=1800
  CPU_COLD_FLAG="--cpu-cold"
  KV_MULTI_FLAG=()
fi

MLORA_ARGS=()
[[ -f "$MLORA_FILE" ]] && MLORA_ARGS=(--mlora "$MLORA_FILE")

LOG=/tmp/jolt-server.log
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-6}"
export OMP_PROC_BIND="${OMP_PROC_BIND:-close}"
export OMP_PLACES="${OMP_PLACES:-cores}"
export OMP_WAIT_POLICY="${OMP_WAIT_POLICY:-PASSIVE}"

# shellcheck disable=SC2086
python3 -B -O "$JOLT_DIR/gateway/qwen4_openai_harbor_server.py" \
  --binary "$JOLT_DIR/bin/qwen4_swarm_cuda" \
  --model-dir "$MODEL_DIR" \
  --pack-file "$PACK_FILE" \
  --expert-e8v \
  --model-id "$ALIAS" \
  --host "$HOST" \
  --port "$PORT" \
  --vram-cache-mb "$VRAM_MB" \
  --branches "$PARALLEL" \
  --max-prefill "$CTX" \
  --max-seq "$CTX" \
  "$CPU_COLD_FLAG" \
  --strict-openevals \
  ${KV_MULTI_FLAG[@]+"${KV_MULTI_FLAG[@]}"} \
  ${MLORA_ARGS[@]+"${MLORA_ARGS[@]}"} \
  ${JOLT_ARGS:-} >"$LOG" 2>&1 &
SERVER_PID=$!
trap 'kill "$SERVER_PID" 2>/dev/null || true' EXIT

health() { python3 -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:$PORT/health', timeout=10)" 2>/dev/null; }
echo "Waiting for jolt server (pid $SERVER_PID, model=$ALIAS, vram=${VRAM_MB}MB)"
for _ in $(seq 1 180); do
  if health; then break; fi
  if ! kill -0 "$SERVER_PID" 2>/dev/null; then echo "jolt server exited:"; tail -80 "$LOG"; exit 1; fi
  sleep 2
done
health || { echo "jolt server not healthy after 360s"; tail -80 "$LOG"; exit 1; }
tail -15 "$LOG"
python3 -c "import urllib.request; print(urllib.request.urlopen('http://127.0.0.1:$PORT/health', timeout=10).read()[:600].decode())" || true

export MODEL_BASE_URL="http://127.0.0.1:$PORT/v1" MODEL_ID="$ALIAS" PROVIDER=jolt
export PATH="${HARBOR_VENV:+$HARBOR_VENV/bin:}$PATH"
if [[ "${LLAMA_BENCH:-0}" == 1 ]]; then
  BENCH_SCRIPT="${LLAMA_BENCH_SCRIPT:-$REPO_ROOT/scripts/probe_chat.py}"
  # shellcheck disable=SC2086
  "$HF_PY" "$BENCH_SCRIPT" --url "http://127.0.0.1:$PORT" ${LLAMA_BENCH_ARGS:-}
  exit $?
fi

status=0
bash "$REPO_ROOT/scripts/run_benchmark.sh" "$@" || status=$?
echo "--- jolt server log (tail) ---"
grep -iE "error|out of memory|traceback|fatal" "$LOG" | tail -20 || true
tail -5 "$LOG"
exit "$status"
