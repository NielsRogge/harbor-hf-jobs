#!/usr/bin/env bash
# Serve a Fermion Research model (e.g. FermionResearch/Neutrino-2, weights in Fermion's own format) with the
# `fermion serve` OpenAI-compatible server from the fermion-research package on PyPI, then run a benchmark profile
# against it. What scripts/launch_job.sh runs when FERMION_MODEL is set (image: a CUDA PyTorch image, default the
# vLLM nightly that runs on RTX PRO 6000; the package needs torch with CUDA and an Ampere or newer GPU).
#
#   FERMION_MODEL    model name for `fermion serve` (default neutrino-2); the server downloads its weights from the
#                    Hub and checks their SHA-256
#   FERMION_REPO     Hub repo of those weights, used as the served model name (default FermionResearch/Neutrino-2)
#   FERMION_VERSION  fermion-research version (default 0.3.37)
#   FERMION_CTX      --ctx (default 131k, the model's full context; Pi compacts at PI_CONTEXT_WINDOW)
#   FERMION_KV       --kv (default fp16: the BF16 cache, as 0.3.16 used; auto may pick the 4-bit Fermion-KV cache)
#   FERMION_PARALLEL --parallel, conversations decoded at once (default N_CONCURRENT, else 4)
#   FERMION_ARGS     extra `fermion serve` flags
#   FERMION_PREBENCH_ARGS  run scripts/bench_openai.py --chat with these options (e.g. "--concurrency|1,4") against
#                    the server before the benchmark ("|" separates words), as LLAMA_PREBENCH_ARGS in serve_llama.sh
#   REASONING_EFFORT also passed as the server's default --effort (Pi sends it per request as well)
#
# Streaming (2026-12-26): 0.3.16 decoded one conversation at a time and sent the SSE headers before a request waited
# for the GPU, then nothing until its turn came: with 4 agents per GPU at effort high a waiting request got no bytes for
# over 5 minutes and Pi (undici) ended it with "Body Timeout Error" (14/18 TB 2.1 trials, 2026-12-24). 0.3.37 decodes
# --parallel conversations at once and writes an SSE `: keep-alive` comment every FERMION_SSE_KEEPALIVE_S (15 s) while
# a streamed request waits or reads its prompt. Two server-side rewrites of tool calls that 0.3.16 did not have are
# turned off so the agent loop sees the model's own output, as for every other row: FERMION_TOOL_ARGS_REPAIR (a call
# missing a required argument is regenerated with the key written in) and FERMION_TOOL_LOOP_CUT (arguments that repeat
# a passage are cut back). Set either to 1 to turn it back on.
# GPU memory: nvidia-smi is sampled every 10 s for the whole job; the peak is printed at the end (FERMION VRAM peak).
#
# `fermion serve` binds 127.0.0.1 without an API key and needs --api-key on any other address. With SERVE_EXPOSED=1
# (in-sandbox agents such as pi) a small TCP forwarder publishes it on 0.0.0.0:8080 for the jobs proxy instead.
# The server's agent-loop "stuck detector" (on by default: it forces a final answer when tool calls repeat) is
# turned off, so the agent harness is the same as for every other row; its tool-request sampling profile stays at
# the default. Requests' max_tokens are clamped to --max-new-ceiling (default 4096): raised to Pi's 32768.
set -euo pipefail
REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
MODEL="${FERMION_MODEL:-neutrino-2}"
ALIAS="${FERMION_REPO:-FermionResearch/Neutrino-2}"
INNER_PORT=8000
PORT=8080

nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader || true
t0=$(date +%s)
PIP_BREAK_SYSTEM_PACKAGES=1 pip install -q "fermion-research==${FERMION_VERSION:-0.3.37}"
python3 -c "import torch, importlib.metadata as m; print('fermion-research', m.version('fermion-research'), 'torch', torch.__version__, 'cuda', torch.version.cuda, torch.cuda.get_device_name(0))"
echo "Installed in $(( $(date +%s) - t0 ))s"
fermion doctor 2>&1 | tail -20 || true

VRAM_LOG=/tmp/fermion-vram.csv
( set +e; while true; do nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader,nounits 2>/dev/null \
    | sed "s/^/$(date +%s), /" >>"$VRAM_LOG"; sleep 10; done ) &
VRAM_PID=$!
vram_peak() {
  python3 - "$VRAM_LOG" <<'PY' || true
import sys
rows = [[float(x) for x in l.split(",")] for l in open(sys.argv[1]) if l.count(",") == 2]
if rows:
    peak = max(rows, key=lambda r: r[1])
    print(f"FERMION VRAM peak {peak[1] / 1024:.2f} GiB of {peak[2] / 1024:.1f} GiB ({len(rows)} samples)")
PY
}

export FERMION_TOOL_ARGS_REPAIR="${FERMION_TOOL_ARGS_REPAIR:-0}" FERMION_TOOL_LOOP_CUT="${FERMION_TOOL_LOOP_CUT:-0}"
export FERMION_SSE_KEEPALIVE_S="${FERMION_SSE_KEEPALIVE_S:-15}"
EFFORT_ARGS=()
[[ -n "${REASONING_EFFORT:-}" && "$REASONING_EFFORT" != default ]] && EFFORT_ARGS=(--effort "$REASONING_EFFORT")
LOG=/tmp/fermion-server.log
# shellcheck disable=SC2086
fermion serve "$MODEL" --host 127.0.0.1 --port "$INNER_PORT" --served-model-name "$ALIAS" \
  --ctx "${FERMION_CTX:-131k}" --kv "${FERMION_KV:-fp16}" --parallel "${FERMION_PARALLEL:-${N_CONCURRENT:-4}}" \
  --max-new-ceiling 32768 --stuck-detector off \
  ${EFFORT_ARGS[@]+"${EFFORT_ARGS[@]}"} ${FERMION_ARGS:-} >"$LOG" 2>&1 &
SERVER_PID=$!
trap 'kill "$SERVER_PID" "$VRAM_PID" 2>/dev/null || true' EXIT

health() { python3 -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:$INNER_PORT/health', timeout=10)" 2>/dev/null; }
echo "Waiting for fermion serve (pid $SERVER_PID)"
for _ in $(seq 1 540); do
  if health; then break; fi
  if ! kill -0 "$SERVER_PID" 2>/dev/null; then echo "fermion serve exited:"; tail -80 "$LOG"; exit 1; fi
  sleep 5
done
health || { echo "fermion serve not healthy after 45 min"; tail -80 "$LOG"; exit 1; }
tail -15 "$LOG"
python3 -c "import urllib.request; print(urllib.request.urlopen('http://127.0.0.1:$INNER_PORT/health', timeout=10).read()[:600].decode())" || true
vram_peak
if [[ -n "${FERMION_PREBENCH_ARGS:-}" ]]; then
  echo "--- bench_openai.py --chat before the benchmark: $FERMION_PREBENCH_ARGS ---"
  # shellcheck disable=SC2046
  timeout 2h python3 "$REPO_ROOT/scripts/bench_openai.py" --chat --model "$ALIAS" --url "http://127.0.0.1:$INNER_PORT" \
    $(tr '|' ' ' <<<"$FERMION_PREBENCH_ARGS") || echo "bench_openai.py failed (exit $?); running the benchmark anyway"
  vram_peak
fi

BASE_PORT="$INNER_PORT"
if [[ "${SERVE_EXPOSED:-}" == 1 ]]; then
  : "${HF_JOB_ID:?SERVE_EXPOSED needs HF_JOB_ID (set in every HF job)}"
  export MODEL_RELAY_UPSTREAM="$HF_JOB_ID--$PORT.hf.jobs"
  python3 - "$PORT" "$INNER_PORT" <<'PY' &
import asyncio, sys
port, inner = int(sys.argv[1]), int(sys.argv[2])
async def pipe(r, w):
    try:
        while (b := await r.read(65536)):
            w.write(b); await w.drain()
    except Exception:
        pass
    finally:
        w.close()
async def handle(cr, cw):
    try:
        ur, uw = await asyncio.open_connection("127.0.0.1", inner)
    except Exception:
        cw.close(); return
    await asyncio.gather(pipe(cr, uw), pipe(ur, cw))
async def main():
    async with await asyncio.start_server(handle, "0.0.0.0", port) as s:
        await s.serve_forever()
asyncio.run(main())
PY
  BASE_PORT="$PORT"
  echo "Forwarding 0.0.0.0:$PORT -> 127.0.0.1:$INNER_PORT"
fi

export MODEL_BASE_URL="http://127.0.0.1:$BASE_PORT/v1" MODEL_ID="$ALIAS" PROVIDER=fermion
export PATH="${HARBOR_VENV:+$HARBOR_VENV/bin:}$PATH"
status=0
bash "$REPO_ROOT/scripts/run_benchmark.sh" "$@" || status=$?
echo "--- fermion serve log (tail) ---"
grep -iE "error|out of memory|traceback" "$LOG" | tail -20 || true
tail -5 "$LOG"
python3 -c "import urllib.request; print(urllib.request.urlopen('http://127.0.0.1:$INNER_PORT/health', timeout=10).read()[:2000].decode())" || true
vram_peak
exit "$status"
