#!/usr/bin/env bash
# Serve a Strata pack (github.com/Niko1221/Strata, MIT; its own engine and OpenAI-compatible server: chat completions with
# tool calls, reasoning_content, reasoning_effort) with the Strata Terminal's `strata launch`, then run a benchmark profile
# against it. What scripts/launch_job.sh runs when STRATA_MODEL is set (image: the llama.cpp CUDA image, Ubuntu 24.04; the
# Terminal bundles its own Python and the engine package its CUDA 13 runtime and cuBLAS; the driver must be 580 or newer).
#
#   STRATA_MODEL     Hub repo of the packs, the row's label (e.g. strata-engine/Qwen4-35B-A3B-Strata); the Terminal
#                    downloads the files itself from its SHA-256-pinned list (strata_control/<family>.py)
#   STRATA_FAMILY    `strata launch --family` (e.g. qwen4-35b-a3b)
#   STRATA_PACK      `strata launch --model` (e.g. Balanced)
#   STRATA_VERSION   release tag of the Terminal and engine (default v0.2.49): install.sh and the engine come from that
#                    release folder (STRATA_FEED), not from "latest"
#   STRATA_CTX       --context per conversation (default 262144)
#   STRATA_PARALLEL  --parallel, conversations decoded at once (default N_CONCURRENT, else 4)
#   STRATA_ARGS      extra `strata launch` flags (e.g. "--kv int8")
#   STRATA_RUN_CONFIG  JSON merged into the run config (strata-<model>.json) after the first start, which is then
#                    restarted (default {"answer_room": false}: Strata otherwise wraps the thinking up once a quarter of
#                    the request's max_tokens is left, which llama.cpp does not; "" keeps the config as set up)
#   STRATA_PREBENCH_ARGS  run scripts/bench_openai.py --chat with these options (e.g. "--concurrency|1,4") first
# GPU memory: nvidia-smi is sampled every 10 s for the whole job; the peak is printed (STRATA VRAM peak).
# The server listens on 127.0.0.1 with no key (--access local --no-api-key); with SERVE_EXPOSED=1 a TCP forwarder
# publishes it on 0.0.0.0:8080.
set -euo pipefail
REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
: "${STRATA_MODEL:?}" "${STRATA_FAMILY:?}" "${STRATA_PACK:?}"
VERSION="${STRATA_VERSION:-v0.2.49}"
INNER_PORT=8000
PORT=8080
DATA=/data/strata
export STRATA_FEED="https://github.com/Niko1221/Strata/releases/download/$VERSION"

nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader || true
free -g | head -2 || true
t0=$(date +%s)
command -v curl >/dev/null || apt-get install -y -qq curl >/dev/null
mkdir -p "$DATA"
curl -fsSL --connect-timeout 15 --max-time 300 "$STRATA_FEED/install.sh" -o /tmp/strata-install.sh
sha256sum /tmp/strata-install.sh
sh /tmp/strata-install.sh
STRATA="$HOME/.local/bin/strata"
"$STRATA" --version || true

# The task sandboxes reach the server through the job's exposed URL (MODEL_RELAY_UPSTREAM, <job>--8080.hf.jobs). Strata's
# DNS-rebinding check refuses a Host it does not know unless it is in allowed_hosts / $STRATA_ALLOWED_HOSTS (the first probe,
# 2027-01-02, had every agent request refused and 8/8 at 0), so that one name is allowed, in both.
RELAY_HOST="${HF_JOB_ID:+$HF_JOB_ID--$PORT.hf.jobs}"
[[ -n "$RELAY_HOST" ]] && export STRATA_ALLOWED_HOSTS="$RELAY_HOST"
LAUNCH=(launch --no-tui --yes --family "$STRATA_FAMILY" --model "$STRATA_PACK" --context "${STRATA_CTX:-262144}"
        --parallel "${STRATA_PARALLEL:-${N_CONCURRENT:-4}}" --access local --port "$INNER_PORT" --no-api-key
        --data-dir "$DATA" --save-preset probe)
# shellcheck disable=SC2206
LAUNCH+=(${STRATA_ARGS:-})
echo "strata ${LAUNCH[*]}"
"$STRATA" "${LAUNCH[@]}"

VRAM_LOG=/tmp/strata-vram.csv
( set +e; while true; do nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader,nounits 2>/dev/null \
    | sed "s/^/$(date +%s), /" >>"$VRAM_LOG"; sleep 10; done ) &
VRAM_PID=$!
trap 'kill "$VRAM_PID" 2>/dev/null || true; "$STRATA" launch --stop --preset probe >/dev/null 2>&1 || true' EXIT
vram_peak() {
  python3 - "$VRAM_LOG" <<'PY' || true
import sys
rows = [[float(x) for x in l.split(",")] for l in open(sys.argv[1]) if l.count(",") == 2]
if rows:
    peak = max(rows, key=lambda r: r[1])
    print(f"STRATA VRAM peak {peak[1] / 1024:.2f} GiB of {peak[2] / 1024:.1f} GiB ({len(rows)} samples)")
PY
}
loaded() {
  python3 - "$INNER_PORT" <<'PY' 2>/dev/null
import json, sys, urllib.request
h = json.load(urllib.request.urlopen(f"http://127.0.0.1:{sys.argv[1]}/health", timeout=10))
sys.exit(0 if h.get("loaded") else 1)
PY
}
wait_loaded() {
  for _ in $(seq 1 540); do loaded && return 0; sleep 5; done
  return 1
}
strata_logs() {
  find "$HOME" "$DATA" -name '*.log' -newer /tmp/strata-install.sh -type f 2>/dev/null | head -5 | while read -r f; do
    echo "--- $f (tail) ---"; grep -iE "error|out of memory|traceback|warn" "$f" | tail -15 || true; tail -8 "$f"; done
}
wait_loaded || { echo "strata server not loaded after 45 min"; strata_logs; exit 1; }

if [[ -n "${STRATA_RUN_CONFIG+x}" ]]; then RUNCFG="$STRATA_RUN_CONFIG"
elif [[ -n "$RELAY_HOST" ]]; then RUNCFG="{\"answer_room\": false, \"allowed_hosts\": [\"$RELAY_HOST\"]}"
else RUNCFG='{"answer_room": false}'; fi
if [[ -n "$RUNCFG" ]]; then
  cfg=$(find "$HOME" "$DATA" -name 'strata-*.json' -type f -newer /tmp/strata-install.sh 2>/dev/null \
        | xargs -r grep -l '"args"' 2>/dev/null | head -1 || true)
  if [[ -n "$cfg" ]]; then
    python3 - "$cfg" "$RUNCFG" <<'PY'
import json, sys
path, extra = sys.argv[1], json.loads(sys.argv[2])
cfg = json.load(open(path))
cfg.update(extra)
json.dump(cfg, open(path, "w"), indent=1)
print("Run config", path, "+", json.dumps(extra))
PY
    "$STRATA" launch --stop --preset probe || true
    sleep 5
    "$STRATA" launch --no-tui --yes --preset probe
    wait_loaded || { echo "strata server not loaded after the restart"; strata_logs; exit 1; }
  else
    echo "WARNING: no run config (strata-*.json) found; STRATA_RUN_CONFIG not applied"
  fi
fi
for p in /health /props /v1/status /slots; do
  python3 -c "import urllib.request; print('$p', urllib.request.urlopen('http://127.0.0.1:$INNER_PORT$p', timeout=10).read()[:1500].decode())" || true
done
SERVED=$(python3 -c "import json, urllib.request; print(json.load(urllib.request.urlopen('http://127.0.0.1:$INNER_PORT/v1/models', timeout=10))['data'][0]['id'])")
echo "Served model name: $SERVED (started in $(( $(date +%s) - t0 ))s)"
vram_peak
if [[ -n "${STRATA_PREBENCH_ARGS:-}" ]]; then
  echo "--- bench_openai.py --chat before the benchmark: $STRATA_PREBENCH_ARGS ---"
  # shellcheck disable=SC2046
  timeout 2h python3 "$REPO_ROOT/scripts/bench_openai.py" --chat --model "$SERVED" --url "http://127.0.0.1:$INNER_PORT" \
    $(tr '|' ' ' <<<"$STRATA_PREBENCH_ARGS") || echo "bench_openai.py failed (exit $?); running the benchmark anyway"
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

# PROVIDER=strata: no prompt-rendering endpoint, so the reasoning-history keep comes from the offline render
# (scripts/check_template.py --row); the effort preflight checks that the server accepts REASONING_EFFORT.
export MODEL_BASE_URL="http://127.0.0.1:$BASE_PORT/v1" MODEL_ID="$SERVED" PROVIDER=strata
status=0
bash "$REPO_ROOT/scripts/run_benchmark.sh" "$@" || status=$?
strata_logs
python3 -c "import urllib.request; print(urllib.request.urlopen('http://127.0.0.1:$INNER_PORT/v1/status', timeout=10).read()[:3000].decode())" || true
vram_peak
exit "$status"
