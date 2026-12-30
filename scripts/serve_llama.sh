#!/usr/bin/env bash
# Serve a GGUF quant with llama.cpp's llama-server on this machine's GPU(s), then run a benchmark
# profile against it (MODEL_BASE_URL=http://127.0.0.1:8080/v1, terminus-2). What
# scripts/launch_job.sh runs when GGUF_REPO is set: the orchestrator job then uses a llama.cpp
# CUDA image and a GPU flavor, and the model never leaves the job (sandboxes don't call it;
# terminus-2 runs in the Harbor process).
#
#   GGUF_REPO       e.g. unsloth/Qwen4-35B-A3B-GGUF
#   GGUF_QUANT      the quant's folder (or file infix: -Q8_0.gguf, -Q8_0-00001-of-*, .Q8_0.gguf) in the repo, e.g. UD-IQ1_S, UD-Q4_K_XL, Q8_0
#   GGUF_SUBDIR     take the quant from this folder of the repo instead, e.g. Mainline_Support in
#                   unsloth/Inkling-2-Mini-GGUF (files there end in .gguf_file and are renamed to .gguf)
#   GGUF_NGRAM      a file of the repo to link in as the quant's last shard, e.g.
#                   ngram/Qwen4-35B-A3B-ngram-BF16.gguf in ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF, whose
#                   builds ship only shard 1 of 2 and share one n-gram table as shard 2
#   GGUF_DRAFT      a file of the repo to load as the speculative draft model (-md), e.g.
#                   dspark-DeepSeek-V4.1-Flash-1214-Q8_0.gguf in unsloth/DeepSeek-V4.1-Flash-1214-GGUF; pick the
#                   speculation type in LLAMA_ARGS (e.g. --spec-type draft-dspark --spec-draft-n-max 3)
#   GGUF_DRAFT_REPO the Hub repo GGUF_DRAFT is in, when not GGUF_REPO (taken at its head), e.g.
#                   LiquidAI/LFM3-1.7B-DFlash2-GGUF (with --spec-type draft-dflash2 in LLAMA_ARGS)
#   GGUF_PLE        a file of the repo to pass as --ple (extra shard read lazily from disk), e.g. the shared
#                   DeepSeek-V4.1-Flash-1214-Engram-IQ4_NL.gguf in ISTA-DASLab/DeepSeek-V4.1-Flash-1214-GSQ-RCO-GGUF
#   GGUF_MMPROJ     the repo's vision projector (e.g. mmproj-F16.gguf), loaded with --mmproj for image input
#   GGUF_MMPROJ_REPO, GGUF_MMPROJ_REVISION  take GGUF_MMPROJ from this repo (at this commit) instead, for a quant whose
#                   repo ships none (the same base model's projector, e.g. ggml-org/Muse-Glimmer-1.5-30B-GGUF)
#   GGUF_PLE_REPO   the Hub repo GGUF_PLE is in, when not GGUF_REPO (taken at its head), e.g.
#                   jakeatx/Qwen4-35B-A3B-ATX-Companions-GGUF
#   LLAMA_CTX       context per parallel slot (default 262144)
#   LLAMA_PARALLEL  slots (default N_CONCURRENT, else 1); total context = LLAMA_CTX * slots
#   LLAMA_SAMPLING  sampling flags (default: Qwen's thinking-mode recommendation)
#   LLAMA_ARGS      extra llama-server flags
#   LLAMA_PREBENCH_ARGS  run scripts/bench_llama.py with these options (e.g. "--concurrency 1,4") against the
#                   server before the benchmark, in the same job (a speed probe plus a short agent run); failures
#                   are logged and the benchmark still runs
#   LLAMA_SERVER    llama-server binary (default /app/llama-server, as in the llama.cpp images)
#   LLAMA_BUILD_REPO, LLAMA_BUILD_FILE  a newer llama.cpp build instead of the image's: a .tgz of build/bin
#                   (llama-server and its .so files) in that HF repo, e.g. OpenEvals/llama-cpp-nemochonk-build
#                   for architectures the pinned image lacks
#   LLAMA_CHAT_TEMPLATE  a chat template file (path in this repo) instead of the GGUF's own. Earlier turns' reasoning:
#                   llama-server's default --reasoning-preserve (b13119 and later) passes preserve_thinking=true,
#                   clear_thinking/drop_thinking=false to the template; harbor_hf/run.py checks the result against the
#                   row's REASONING_HISTORY before the run (harbor_hf/reasoning_history.py, scripts/check_template.py)
# plus everything scripts/run_benchmark.sh takes (BENCHMARK, TASKS, N_ATTEMPTS, ...).
set -euo pipefail
: "${GGUF_REPO:?Set GGUF_REPO}" "${GGUF_QUANT:?Set GGUF_QUANT}"
REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
LLAMA_SERVER="${LLAMA_SERVER:-/app/llama-server}"
PARALLEL="${LLAMA_PARALLEL:-${N_CONCURRENT:-1}}"
CTX="${LLAMA_CTX:-262144}"
SAMPLING="${LLAMA_SAMPLING:---temp 1.0 --top-p 0.95 --top-k 20 --min-p 0 --presence-penalty 0 --repeat-penalty 1.0}"
MODEL_DIR="${MODEL_DIR:-/models}"
# The images ship llama-server's shared libraries (libllama*.so, libggml*.so) next to it.
export LD_LIBRARY_PATH="$(dirname "$LLAMA_SERVER")${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
PORT=8080
# SERVE_EXPOSED=1 (launch_job.sh, in-sandbox agents): listen on all interfaces; the jobs proxy
# publishes the port as https://$HF_JOB_ID--$PORT.hf.jobs behind HF-token auth.
HOST=127.0.0.1
if [[ "${SERVE_EXPOSED:-}" == 1 ]]; then
  : "${HF_JOB_ID:?SERVE_EXPOSED needs HF_JOB_ID (set in every HF job)}"
  HOST=0.0.0.0
  export MODEL_RELAY_UPSTREAM="$HF_JOB_ID--$PORT.hf.jobs"
fi

nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader || true
"$LLAMA_SERVER" --version 2>&1 | tail -2 || true

if [[ -n "${LLAMA_BUILD_REPO:-}" ]]; then
  hf download "$LLAMA_BUILD_REPO" "$LLAMA_BUILD_FILE" --local-dir /tmp/llama-build >/dev/null
  mkdir -p /opt/llama-build && tar xzf "/tmp/llama-build/$LLAMA_BUILD_FILE" -C /opt/llama-build
  LLAMA_SERVER=/opt/llama-build/bin/llama-server
  export LD_LIBRARY_PATH="/opt/llama-build/bin${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
  echo "llama.cpp build from $LLAMA_BUILD_REPO/$LLAMA_BUILD_FILE"
  "$LLAMA_SERVER" --version 2>&1 | tail -2 || true
fi
TEMPLATE_ARGS=()
[[ -n "${LLAMA_CHAT_TEMPLATE:-}" ]] && TEMPLATE_ARGS=(--chat-template-file "$REPO_ROOT/$LLAMA_CHAT_TEMPLATE") && echo "Chat template: $LLAMA_CHAT_TEMPLATE"
# Pin the weights: every download below is at one commit of GGUF_REPO (GGUF_REVISION, default: its head now),
# recorded with each file's sha256 in results/<job>.json ("model_revision", via harbor_hf.live).
GGUF_REVISION="${GGUF_REVISION:-$(python3 "$REPO_ROOT/scripts/gguf_revision.py" resolve "$GGUF_REPO" || true)}"
REV_ARGS=(); [[ -n "$GGUF_REVISION" ]] && REV_ARGS=(--revision "$GGUF_REVISION")
echo "Downloading $GGUF_REPO ($GGUF_QUANT) at ${GGUF_REVISION:-default branch}"
t0=$(date +%s)
SEARCH_DIR="$MODEL_DIR"
if [[ -n "${GGUF_SUBDIR:-}" ]]; then
  hf download "$GGUF_REPO" "${REV_ARGS[@]}" --include "$GGUF_SUBDIR/*-$GGUF_QUANT*" \
    --local-dir "$MODEL_DIR" >/dev/null
  SEARCH_DIR="$MODEL_DIR/$GGUF_SUBDIR"
  for f in "$SEARCH_DIR"/*.gguf_file; do [[ -e "$f" ]] && mv "$f" "${f%.gguf_file}.gguf"; done
else
  # One --include per pattern: the image's huggingface_hub 2.4 reads a second value after --include as a positional filename and
  # then ignores --include / --exclude (the same files either way, except --exclude). Not <model>-<quant>-mtp.gguf (prism-ml's
  # Bonsai repos ship the quant again with its MTP head; no row serves a drafter from it), which "*-$GGUF_QUANT-*.gguf" matches.
  hf download "$GGUF_REPO" "${REV_ARGS[@]}" --include "$GGUF_QUANT/*.gguf" --include "*-$GGUF_QUANT.gguf" \
    --include "*-$GGUF_QUANT-*.gguf" --include "*.$GGUF_QUANT.gguf" --exclude "*-mtp.gguf" --local-dir "$MODEL_DIR" >/dev/null
fi
# The first shard of a split GGUF (llama.cpp loads the rest), or the single file. Not a sidecar named like the quant
# (ggml-org's mtp-<model>-MXFP4.gguf MTP draft, which `sort` can put first in some locales; <model>-<quant>-mtp.gguf; mmproj-*).
MODEL_FILE="$(find "$SEARCH_DIR" -name "*$GGUF_QUANT*.gguf" \( -name '*-00001-of-*' -o ! -name '*-of-*' \) \
  ! -name 'mmproj*' ! -name 'mtp-*' ! -name '*-mtp.gguf' ! -path '*/MTP/*' | sort | head -1)"
[[ -n "$MODEL_FILE" ]] || { echo "No GGUF for $GGUF_QUANT in $GGUF_REPO"; exit 1; }
if [[ -n "${GGUF_NGRAM:-}" ]]; then
  hf download "$GGUF_REPO" "${REV_ARGS[@]}" "$GGUF_NGRAM" --local-dir "$MODEL_DIR" >/dev/null
  n="${MODEL_FILE##*-of-}"; n="${n%.gguf}"
  ln -sf "$MODEL_DIR/$GGUF_NGRAM" "${MODEL_FILE%-00001-of-*}-$n-of-$n.gguf"
  echo "Linked $GGUF_NGRAM as shard $n of $n"
fi
DRAFT_ARGS=()
if [[ -n "${GGUF_DRAFT:-}" ]]; then
  if [[ -n "${GGUF_DRAFT_REPO:-}" && "$GGUF_DRAFT_REPO" != "$GGUF_REPO" ]]; then
    hf download "$GGUF_DRAFT_REPO" "$GGUF_DRAFT" --local-dir "$MODEL_DIR/draft" >/dev/null
    DRAFT="$MODEL_DIR/draft/$GGUF_DRAFT"
  else
    hf download "$GGUF_REPO" "${REV_ARGS[@]}" "$GGUF_DRAFT" --local-dir "$MODEL_DIR" >/dev/null
    DRAFT="$MODEL_DIR/$GGUF_DRAFT"
  fi
  [[ "$DRAFT" == *.gguf_file ]] && { mv "$DRAFT" "${DRAFT%_file}"; DRAFT="${DRAFT%_file}"; }
  DRAFT_ARGS=(-md "$DRAFT")
  echo "Draft model: $DRAFT"
fi
if [[ -n "${GGUF_PLE:-}" ]]; then
  if [[ -n "${GGUF_PLE_REPO:-}" && "$GGUF_PLE_REPO" != "$GGUF_REPO" ]]; then
    hf download "$GGUF_PLE_REPO" "$GGUF_PLE" --local-dir "$MODEL_DIR/ple" >/dev/null
    DRAFT_ARGS+=(--ple "$MODEL_DIR/ple/$GGUF_PLE")
  else
    hf download "$GGUF_REPO" "${REV_ARGS[@]}" "$GGUF_PLE" --local-dir "$MODEL_DIR" >/dev/null
    DRAFT_ARGS+=(--ple "$MODEL_DIR/$GGUF_PLE")
  fi
  echo "PLE file: $GGUF_PLE"
fi
if [[ -n "${GGUF_MMPROJ:-}" && -n "${GGUF_MMPROJ_REPO:-}" ]]; then
  hf download "$GGUF_MMPROJ_REPO" ${GGUF_MMPROJ_REVISION:+--revision "$GGUF_MMPROJ_REVISION"} "$GGUF_MMPROJ" \
    --local-dir "$MODEL_DIR/mmproj" >/dev/null
  DRAFT_ARGS+=(--mmproj "$MODEL_DIR/mmproj/$GGUF_MMPROJ")
  echo "Vision projector: $GGUF_MMPROJ from $GGUF_MMPROJ_REPO${GGUF_MMPROJ_REVISION:+ @ ${GGUF_MMPROJ_REVISION:0:10}}"
elif [[ -n "${GGUF_MMPROJ:-}" ]]; then
  hf download "$GGUF_REPO" "${REV_ARGS[@]}" "$GGUF_MMPROJ" --local-dir "$MODEL_DIR" >/dev/null
  DRAFT_ARGS+=(--mmproj "$MODEL_DIR/$GGUF_MMPROJ")
  echo "Vision projector: $GGUF_MMPROJ"
fi
echo "Model file: $MODEL_FILE ($(du -sh "$MODEL_DIR" | cut -f1), $(( $(date +%s) - t0 ))s)"
export MODEL_REVISION_FILE=/tmp/model_revision.json
python3 "$REPO_ROOT/scripts/gguf_revision.py" record "$GGUF_REPO" "$GGUF_REVISION" "$MODEL_DIR" "$MODEL_REVISION_FILE" || true

ALIAS="${GGUF_REPO}-${GGUF_QUANT}"
LOG=/tmp/llama-server.log
# llama-server runs under a small supervisor: if it dies once it has been healthy (a segfault ended
# nemo-tb41-pi-nemo-q4 16 trials in, and every later trial got an instant 500), it is restarted, up
# to LLAMA_MAX_RESTARTS times (default 20). Pi retries a failed request for about 6 minutes
# (harbor_hf/pi_config.py RETRY_*), so in-flight trials resume once the server is back; a trial that
# still hits the gap fails as ModelServerError (harbor_hf/pi_agent.py) rather than scoring 0. A crash
# before the first healthy start is fatal. Each restart puts the server log's last
# LLAMA_CRASH_LOG_LINES lines (default 150) in the job log as LLAMA_CRASH_LOG lines.
CHILD_PID_FILE=/tmp/llama-server.pid
# --- thread stack shim ---
# llama.cpp splits text with std::regex for some tokenizers (DeepSeek's among them), which recurses once per character: one
# unbroken run of ~35,000 letters, spaces or "=" in a request overflows the 10 MB thread stack and kills the server (exit 139),
# again at every retry of that request (2027-01-01, rep3cov3-tb41-pi__dsf-q2kxl-max; ggml-org/llama.cpp#22128). Jobs cannot
# raise `ulimit -s`, so a preloaded constructor gives new threads 512 MB stacks (virtual: only touched pages use memory).
STACK_SHIM=""
if printf '%s\n' '#define _GNU_SOURCE' '#include <pthread.h>' \
  '__attribute__((constructor)) static void big_stacks(void) { pthread_attr_t a; pthread_attr_init(&a);' \
  'pthread_attr_setstacksize(&a, (size_t)512 << 20); pthread_setattr_default_np(&a); pthread_attr_destroy(&a); }' \
  | gcc -shared -fPIC -O2 -x c -o /tmp/thread_stack.so - 2>/dev/null; then
  STACK_SHIM=/tmp/thread_stack.so
else
  echo "WARNING: no thread stack shim (gcc missing?): a very long run of one character can crash llama-server"
fi
# --- end thread stack shim ---
supervise_server() {
  local restarts=0 rc
  while :; do
    # shellcheck disable=SC2086
    LD_PRELOAD="$STACK_SHIM${LD_PRELOAD:+${STACK_SHIM:+:}$LD_PRELOAD}" "$LLAMA_SERVER" -m "$MODEL_FILE" --host "$HOST" --port "$PORT" --alias "$ALIAS" \
      -ngl 999 -np "$PARALLEL" -c $((CTX * PARALLEL)) --jinja --metrics ${DRAFT_ARGS[@]+"${DRAFT_ARGS[@]}"} ${TEMPLATE_ARGS[@]+"${TEMPLATE_ARGS[@]}"} $SAMPLING ${LLAMA_ARGS:-} \
      >>"$LOG" 2>&1 &
    echo $! >"$CHILD_PID_FILE"
    wait $! && rc=0 || rc=$?
    [[ -f /tmp/llama-server.healthy ]] || return "$rc"
    restarts=$((restarts + 1))
    # The server's own log stays in the job (/tmp/llama-server.log): put what it logged just before the crash in the
    # job log, which is kept (slot activity, prompt sizes, checkpoints, any assert), for diagnosis. A SIGSEGV (exit 139)
    # prints nothing itself.
    tail -n "${LLAMA_CRASH_LOG_LINES:-150}" "$LOG" | cut -c1-400 | sed 's/^/LLAMA_CRASH_LOG /' || true
    echo "LLAMA_SERVER_RESTART n=$restarts exit=$rc at $(date -u +%FT%TZ)"
    echo "LLAMA_SERVER_RESTART n=$restarts exit=$rc" >>"$LOG"
    [[ "$restarts" -le "${LLAMA_MAX_RESTARTS:-20}" ]] || { echo "llama-server: too many restarts"; return "$rc"; }
    sleep 5
  done
}
rm -f /tmp/llama-server.healthy
: >"$LOG"
supervise_server &
SERVER_PID=$!
trap 'kill "$SERVER_PID" 2>/dev/null || true; kill "$(cat "$CHILD_PID_FILE" 2>/dev/null)" 2>/dev/null || true' EXIT

echo "Waiting for llama-server (pid $SERVER_PID, $PARALLEL x $CTX ctx)"
for _ in $(seq 1 360); do
  if curl -sf "http://127.0.0.1:$PORT/health" >/dev/null; then break; fi
  if ! kill -0 "$SERVER_PID" 2>/dev/null; then echo "llama-server exited:"; tail -50 "$LOG"; exit 1; fi
  sleep 5
done
curl -sf "http://127.0.0.1:$PORT/health" >/dev/null || { echo "llama-server not healthy after 30 min"; tail -50 "$LOG"; exit 1; }
touch /tmp/llama-server.healthy
# Newer builds (b13464 and later) prefix lines with a timestamp and level and, at their default verbosity, log only
# "loading model", "model loaded" and the slot line at load; with more verbosity (-lv) they add "offloaded",
# "... buffer size = ...", common_fit_params and "graph splits" lines (a high split count means an op fell back to the CPU).
grep -E "model type|model params|file type|n_ctx|loading model|model loaded|build_info|offloaded|buffer size|CUDA0 model buffer|KV buffer|RS buffer|common_fit|fit_params|graph splits|loopres|system_info|USE_GRAPHS|CUDA graph|spec|draft|mtp|MTP" "$LOG" | head -60 || true

# Every LLAMA_METRICS_INTERVAL seconds (default 300; 0 = off), one LLAMA_METRICS line from
# llama-server's /metrics counters over the interval: aggregate generated and prompt tokens/s,
# requests in flight (a snapshot), and generation tok/s per request = generated tokens / time the
# slots spent generating (tokens_predicted_seconds_total). That per-request speed is what to
# compare with API providers' per-request throughput.
metrics_loop() {
  local interval="${LLAMA_METRICS_INTERVAL:-300}" prev="" cur
  [[ "$interval" -gt 0 ]] || return 0
  while kill -0 "$SERVER_PID" 2>/dev/null; do
    cur="$(date +%s) $(curl -sf "http://127.0.0.1:$PORT/metrics" | awk '
      /^llamacpp:tokens_predicted_total /{p=$2} /^llamacpp:prompt_tokens_total /{q=$2}
      /^llamacpp:requests_processing /{r=$2} /^llamacpp:tokens_predicted_seconds_total /{g=$2}
      END{printf "%s %s %s %s", p+0, q+0, r+0, g+0}')"
    if [[ -n "$prev" ]]; then
      awk -v a="$prev" -v b="$cur" 'BEGIN{split(a,x," "); split(b,y," "); dt=y[1]-x[1]; if (dt<=0) exit;
        gen=(y[2]-x[2])/dt; pp=(y[3]-x[3])/dt; gs=y[5]-x[5];
        printf "LLAMA_METRICS gen_tok_s=%.1f prompt_tok_s=%.1f in_flight=%d gen_tok_s_per_request=%s\n",
          gen, pp, y[4], (gs>0 ? sprintf("%.1f", (y[2]-x[2])/gs) : "-")}'
      # Speculative decoding counters, when llama-server exports them (cumulative).
      curl -sf "http://127.0.0.1:$PORT/metrics" | awk '/^llamacpp:[a-z_]*draft[a-z_]* /{s=s sprintf("%s=%s ", substr($1,10), $2)}
        END{if (s != "") print "LLAMA_SPEC " s}' || true
    fi
    prev="$cur"
    sleep "$interval"
  done
}
metrics_loop &

export MODEL_BASE_URL="http://127.0.0.1:$PORT/v1" MODEL_ID="$ALIAS" PROVIDER=llama.cpp
# HLE-Diamond with images: stop here if the server doesn't read them (scripts/vision_check.py).
if [[ "${BENCHMARK:-}" == hle && -z "${HLE_NO_IMAGES:-}" ]]; then
  python3 "$REPO_ROOT/scripts/vision_check.py" --url "$MODEL_BASE_URL" --model "$ALIAS" || exit 1
fi
status=0
if [[ "${LLAMA_BENCH:-}" == 1 ]]; then
  # Speed benchmark instead of an agent benchmark (scripts/bench_llama.py; LLAMA_BENCH_ARGS
  # passes options, e.g. "--concurrency 1,2,4"). LLAMA_BENCH_SCRIPT runs another script with the
  # same --url, e.g. scripts/diag_llama.py.
  # shellcheck disable=SC2086
  python3 "$REPO_ROOT/${LLAMA_BENCH_SCRIPT:-scripts/bench_llama.py}" --url "http://127.0.0.1:$PORT" ${LLAMA_BENCH_ARGS:-} || status=$?
else
  if [[ -n "${LLAMA_PREBENCH_ARGS:-}" ]]; then
    echo "--- bench_llama.py before the benchmark: $LLAMA_PREBENCH_ARGS ---"
    # shellcheck disable=SC2086
    timeout 2h python3 "$REPO_ROOT/scripts/bench_llama.py" --url "http://127.0.0.1:$PORT" $LLAMA_PREBENCH_ARGS \
      || echo "bench_llama.py failed (exit $?); running the benchmark anyway"
  fi
  bash "$REPO_ROOT/scripts/run_benchmark.sh" "$@" || status=$?
fi
echo "--- llama-server log (tail) ---"
grep -c "LLAMA_SERVER_RESTART" "$LOG" | sed 's/^/llama-server restarts: /' || true
grep -iE "error|fail|out of memory" "$LOG" | tail -20 || true
grep -iE "cuda graph|draft acceptance|spec" "$LOG" | sort | uniq -c | sort -rn | head -10 || true
# Replies llama-server could not parse as the model's chat format, with what it logged about them (the raw reply, if any).
echo "llama-server unparsed replies: $(grep -cE "does not match the expected|[Ff]ailed to parse" "$LOG" || true)"
grep -E -B2 -A8 "does not match the expected|[Ff]ailed to parse" "$LOG" | cut -c1-1500 | tail -200 || true
tail -5 "$LOG"
exit "$status"
