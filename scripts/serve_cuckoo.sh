#!/usr/bin/env bash
# Serve a Cuckoo Engine (.sph) model with `python3 -m serve_cuckoo` (libsph_shared, statically linked
# CUDA 12.4, zero PyTorch/cuDNN), then run a benchmark profile against it. What scripts/launch_job.sh
# runs when CUCKOO_MODEL is set (image: python:3.12; GPU flavor default: h200, native sm_90 SASS).
#
#   CUCKOO_MODEL            HF repo ID, e.g. Nondual-Observer/Qwen3.5-9B-DOT-Cuckoo
#   CUCKOO_SPH_FILE         Explicit .sph filename in repo (optional; auto-detects non-MTP .sph)
#   CUCKOO_REVISION         HF commit SHA/branch to pin (default: repo HEAD)
#   CUCKOO_RUNTIME_REF      Nondual-Observer/cuckoo-runtime git ref for cuckoo-engine[llm] (pinned SHA)
#   CUCKOO_RUNTIME_VERSION  GitHub release tag for prebuilt libsph_shared.so (default: v3.0.0)
#   CUCKOO_CTX              Context capacity per slot (default: 262144)
#   CUCKOO_KV_CODEC         Live KV-cache codec: turbo (4-bit spherical, default) | q8 | fp16 | fp32
#   CUCKOO_PARALLEL         Independent session/prefix-cache slots (default: N_CONCURRENT, else 4)
#   CUCKOO_LOOP_GUARD       Observer Loop Guard v2: off (default for leaderboard fairness) | dry-run | active
#   CUCKOO_SSE_KEEPALIVE_S  SSE ': keep-alive' interval while queued/prefilling (default: 15; 0 = off)
#   CUCKOO_SAMPLING         Optional sampling CLI overrides (default: model .sph execution passport)
#   CUCKOO_ARGS             Extra flags passed directly to `python3 -m serve_cuckoo`
#   CUCKOO_PREBENCH_ARGS    Run scripts/bench_openai.py --chat with these options ("|" separates words)
#                           against the server before the benchmark
#   CUCKOO_METRICS_INTERVAL Prometheus log interval in seconds (default: 300; 0 = off)
#
# Fairness: CUCKOO_LOOP_GUARD defaults to `off` (matching llama.cpp, vLLM, and serve_fermion.sh
# `--stuck-detector off`) so the agent harness sees raw model output with zero server-side interventions.
# Streaming: SSE `: keep-alive` comments are emitted every CUCKOO_SSE_KEEPALIVE_S (15 s) while requests
# wait in queue or run long prefills so Pi (undici) does not hit its 5-minute idle body timeout.
# GPU memory: nvidia-smi is sampled every 10 s for the whole job; the peak is printed at the end.
set -euo pipefail
: "${CUCKOO_MODEL:?Set CUCKOO_MODEL=<hf_org/repo>}"
REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
PORT=8080
CTX="${CUCKOO_CTX:-262144}"
KV_CODEC="${CUCKOO_KV_CODEC:-turbo}"
PARALLEL="${CUCKOO_PARALLEL:-${N_CONCURRENT:-4}}"
LOOP_GUARD="${CUCKOO_LOOP_GUARD:-off}"
SSE_KEEPALIVE_S="${CUCKOO_SSE_KEEPALIVE_S:-15}"
RUNTIME_REF="${CUCKOO_RUNTIME_REF:-e5d217673447f75c86900759d255ec9d1974d8b7}"
export CUCKOO_RUNTIME_VERSION="${CUCKOO_RUNTIME_VERSION:-v3.0.0}"
MODEL_DIR="${MODEL_DIR:-/tmp/cuckoo-models}"

HOST=127.0.0.1
if [[ "${SERVE_EXPOSED:-}" == 1 ]]; then
  : "${HF_JOB_ID:?SERVE_EXPOSED=1 requires HF_JOB_ID (set in every HF job)}"
  HOST=0.0.0.0
  export MODEL_RELAY_UPSTREAM="${HF_JOB_ID}--${PORT}.hf.jobs"
fi

nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader || true
t0=$(date +%s)
uv pip install --system --break-system-packages -q \
  "cuckoo-engine[llm] @ git+https://github.com/Nondual-Observer/cuckoo-runtime.git@${RUNTIME_REF}"
LIB_PATH="$(python3 -c 'import cuckoo_engine as ce; print(ce.ensure_runtime_library())')"
export CUCKOO_LIB_PATH="$LIB_PATH"
export LD_LIBRARY_PATH="$(dirname "$LIB_PATH")${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
echo "Installed cuckoo-engine@${RUNTIME_REF:0:12} + ${CUCKOO_RUNTIME_VERSION} ($LIB_PATH) in $(( $(date +%s) - t0 ))s"

mkdir -p "$MODEL_DIR"
t1=$(date +%s)
DL_INFO=()
while IFS= read -r line; do
  DL_INFO+=("$line")
done < <(python3 - "$CUCKOO_MODEL" "${CUCKOO_SPH_FILE:-}" "${CUCKOO_REVISION:-}" "$MODEL_DIR" <<'PY'
import hashlib, json, os, sys
from pathlib import Path
from huggingface_hub import HfApi, hf_hub_download

repo, sph_pat, rev, local_dir = sys.argv[1:5]
api = HfApi()
info = api.model_info(repo, revision=rev or None, files_metadata=True)
commit_sha = info.sha or rev or "main"
sibs = [s.rfilename for s in (info.siblings or [])]
sph_cands = [f for f in sorted(sibs) if f.endswith(".sph") and "mtp" not in Path(f).name.lower()]
if sph_pat:
    exact = [f for f in sibs if f == sph_pat or Path(f).name == sph_pat]
    matched = exact if exact else [f for f in sph_cands if sph_pat in f]
else:
    matched = sph_cands
if not matched:
    raise SystemExit(f"No .sph file matching {sph_pat!r} in {repo}")
chosen_sph = matched[0]
sph_path = hf_hub_download(repo_id=repo, filename=chosen_sph, revision=commit_sha, local_dir=local_dir)
tok_path = hf_hub_download(repo_id=repo, filename="tokenizer.json", revision=commit_sha, local_dir=local_dir) if "tokenizer.json" in sibs else ""

h = hashlib.sha256()
with open(sph_path, "rb") as f:
    for chunk in iter(lambda: f.read(1 << 20), b""):
        h.update(chunk)
Path("/tmp/model_revision.json").write_text(json.dumps({
    "repo": repo,
    "revision": commit_sha,
    "files": [{"path": chosen_sph, "size": os.path.getsize(sph_path), "sha256": h.hexdigest()}],
}, indent=2), encoding="utf-8")
print(sph_path)
print(tok_path)
print(commit_sha)
PY
)
MODEL_FILE="${DL_INFO[0]:-}"
TOKENIZER_FILE="${DL_INFO[1]:-}"
RESOLVED_REV="${DL_INFO[2]:-}"
[[ -f "$MODEL_FILE" ]] || { echo "ERROR: Failed to resolve MODEL_FILE" >&2; exit 1; }
export MODEL_REVISION_FILE=/tmp/model_revision.json
echo "Model file: $MODEL_FILE ($(du -h "$MODEL_FILE" | cut -f1), $(( $(date +%s) - t1 ))s, rev=${RESOLVED_REV:-head})"

VRAM_LOG=/tmp/cuckoo-vram.csv
( set +e; while true; do nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader,nounits 2>/dev/null \
    | sed "s/^/$(date +%s), /" >>"$VRAM_LOG"; sleep 10; done ) &
VRAM_PID=$!
vram_peak() {
  [[ -s "$VRAM_LOG" ]] || return 0
  python3 - "$VRAM_LOG" <<'PY' || true
import sys
rows = [[float(x) for x in l.split(",")] for l in open(sys.argv[1]) if l.count(",") == 2]
if rows:
    peak = max(rows, key=lambda r: r[1])
    print(f"CUCKOO VRAM peak {peak[1] / 1024:.2f} GiB of {peak[2] / 1024:.1f} GiB ({len(rows)} samples)")
PY
}

ALIAS="${CUCKOO_ALIAS:-$CUCKOO_MODEL}"
TOK_ARGS=(); [[ -n "$TOKENIZER_FILE" ]] && TOK_ARGS=(--tokenizer "$TOKENIZER_FILE")
LOG=/tmp/cuckoo-server.log
CHILD_PID_FILE=/tmp/cuckoo-server.pid
HEALTHY_MARKER=/tmp/cuckoo-server.healthy

supervise_server() {
  local restarts=0 rc
  while :; do
    # shellcheck disable=SC2086
    python3 -m serve_cuckoo --model "$MODEL_FILE" --lib "$LIB_PATH" "${TOK_ARGS[@]}" \
      --host "$HOST" --port "$PORT" --alias "$ALIAS" --backend cuda \
      --max-seq "$CTX" --parallel "$PARALLEL" --sse-keepalive-s "$SSE_KEEPALIVE_S" \
      --kv-codec "$KV_CODEC" --mtp off --loop-guard "$LOOP_GUARD" \
      ${CUCKOO_SAMPLING:-} ${CUCKOO_ARGS:-} >>"$LOG" 2>&1 &
    echo $! >"$CHILD_PID_FILE"
    wait $! && rc=0 || rc=$?
    [[ -f "$HEALTHY_MARKER" ]] || return "$rc"
    restarts=$((restarts + 1))
    echo "CUCKOO_SERVER_RESTART n=$restarts exit=$rc at $(date -u +%FT%TZ)"
    echo "CUCKOO_SERVER_RESTART n=$restarts exit=$rc" >>"$LOG"
    [[ "$restarts" -le "${CUCKOO_MAX_RESTARTS:-20}" ]] || { echo "cuckoo-server: too many restarts"; return "$rc"; }
    sleep 5
  done
}

rm -f "$HEALTHY_MARKER"
: >"$LOG"
supervise_server &
SERVER_PID=$!
trap 'kill "$(cat "$CHILD_PID_FILE" 2>/dev/null || true)" "$SERVER_PID" "$VRAM_PID" 2>/dev/null || true' EXIT

echo "Waiting for cuckoo-server (pid $SERVER_PID, $PARALLEL x $CTX ctx, kv=$KV_CODEC, loop_guard=$LOOP_GUARD)"
for _ in $(seq 1 360); do
  if curl -sf "http://127.0.0.1:$PORT/health" >/dev/null; then break; fi
  if ! kill -0 "$SERVER_PID" 2>/dev/null; then echo "cuckoo-server exited:"; tail -60 "$LOG"; exit 1; fi
  sleep 2
done
curl -sf "http://127.0.0.1:$PORT/health" >/dev/null || { echo "cuckoo-server not healthy after timeout"; tail -60 "$LOG"; exit 1; }
touch "$HEALTHY_MARKER"
head -20 "$LOG" || true
curl -sf "http://127.0.0.1:$PORT/v1/memory" | python3 -m json.tool || true
vram_peak

if [[ -n "${CUCKOO_PREBENCH_ARGS:-}" ]]; then
  echo "--- bench_openai.py --chat before the benchmark: $CUCKOO_PREBENCH_ARGS ---"
  # shellcheck disable=SC2046
  timeout 2h python3 "$REPO_ROOT/scripts/bench_openai.py" --chat --model "$ALIAS" --url "http://127.0.0.1:$PORT" \
    $(tr '|' ' ' <<<"$CUCKOO_PREBENCH_ARGS") || echo "bench_openai.py failed (exit $?); running the benchmark anyway"
  vram_peak
fi

metrics_loop() {
  local interval="${CUCKOO_METRICS_INTERVAL:-300}" prev="" cur
  [[ "$interval" -gt 0 ]] || return 0
  while kill -0 "$SERVER_PID" 2>/dev/null; do
    cur="$(date +%s) $(curl -sf "http://127.0.0.1:$PORT/metrics" | awk '
      /^cuckoo:tokens_predicted_total /{p=$2} /^cuckoo:prompt_tokens_total /{q=$2}
      /^cuckoo:requests_processing /{r=$2} /^cuckoo:tokens_predicted_seconds_total /{g=$2}
      END{printf "%s %s %s %s", p+0, q+0, r+0, g+0}')"
    if [[ -n "$prev" ]]; then
      awk -v a="$prev" -v b="$cur" 'BEGIN{split(a,x," "); split(b,y," "); dt=y[1]-x[1]; if (dt<=0) exit;
        gen=(y[2]-x[2])/dt; pp=(y[3]-x[3])/dt; gs=y[5]-x[5];
        printf "CUCKOO_METRICS gen_tok_s=%.1f prompt_tok_s=%.1f in_flight=%d gen_tok_s_per_request=%s\n",
          gen, pp, y[4], (gs>0 ? sprintf("%.1f", (y[2]-x[2])/gs) : "-")}'
    fi
    prev="$cur"
    sleep "$interval"
  done
}
metrics_loop &
METRICS_PID=$!

export MODEL_BASE_URL="http://127.0.0.1:$PORT/v1" MODEL_ID="$ALIAS" PROVIDER=cuckoo
export PATH="${HARBOR_VENV:+$HARBOR_VENV/bin:}$PATH"
status=0
bash "$REPO_ROOT/scripts/run_benchmark.sh" "$@" || status=$?
kill "$METRICS_PID" 2>/dev/null || true
echo "--- cuckoo-server log (tail) ---"
grep -c "CUCKOO_SERVER_RESTART" "$LOG" | sed 's/^/cuckoo-server restarts: /' || true
grep -iE "error|fail|out of memory|traceback" "$LOG" | tail -20 || true
tail -5 "$LOG" || true
vram_peak
exit "$status"
