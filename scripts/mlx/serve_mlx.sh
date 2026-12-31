#!/usr/bin/env bash
# Serve one MLX row with mlx_lm.server (or oMLX, MLX_ENGINE=omlx) on a shared Apple Silicon Mac. Run ON THE MAC (over SSH; harbor_hf/mlx_run.py
# copies this file there and calls it). Nothing here names a host, user or password: everything comes from the
# environment. See docs/MLX.md.
#
#   serve_mlx.sh start     set up the venv (pinned mlx / mlx-lm), download the model at its pinned revision, check free
#                          memory and disk, start mlx_lm.server on MLX_HOST:MLX_PORT (default 127.0.0.1:18080) in the
#                          background, wait until /health answers. If a server of THIS script is already running with
#                          the same settings, attaches to it (prints ATTACH); with other settings, refuses unless
#                          MLX_REPLACE=1.
#   serve_mlx.sh stop      stop the server (TERM, then KILL after 30 s) and its watchdog
#   serve_mlx.sh status    running or not, settings, health, memory, last log lines
#   serve_mlx.sh logs [N]  last N log lines (default 100)
#   serve_mlx.sh clean     delete downloaded models and venvs not used by a running server (frees disk)
#
# Environment (harbor_hf/mlx.py ServeConfig.remote_env() sets the first six from harbor_hf/models.yaml):
#   MLX_ROW          the models.yaml key (a label only)
#   MLX_MODEL        Hub repo of the MLX weights, e.g. mlx-community/Muse-Glimmer-1.5-30B-MLX-4bit
#   MLX_REVISION     its full commit sha (pinned)
#   MLX_LM_SPEC      pip spec of mlx-lm (default mlx-lm==0.32.2)
#   MLX_VERSION      mlx and mlx-metal version (default 0.32.5)
#   MLX_SERVER_ARGS  extra mlx_lm.server flags, shell-quoted (sampling, --max-tokens, --decode-concurrency,
#                    --prompt-concurrency, --prompt-cache-size, --prompt-cache-bytes, --chat-template-args)
#   MLX_ENGINE       mlx_lm (default) or omlx (github.com/jundot/omlx: the checkpoints only it loads, e.g. oQh). For omlx:
#     OMLX_WHEEL, OMLX_WHEEL_SHA256   release wheel URL (cp312) and its sha256: the wheel ships the Metal kernels
#     OMLX_MODEL_SETTINGS             the model's settings as JSON (alias, sampling, context window, MTP, template kwargs)
#     MLX_SERVER_ARGS                 then holds `omlx serve` flags; MLX_LM_SPEC and MLX_VERSION are not used
#   MLX_PORT         port (default 18080); MLX_HOST 127.0.0.1 (default; reach it through an SSH port forward). A
#                    tailnet address is allowed, 0.0.0.0 / :: are refused.
#   MLX_HOME         work dir (default ~/mlx-evals): venvs/, models/, serve/, logs/, run/
#   MLX_KV_HEADROOM_GB   memory needed on top of the weights for KV caches and activations (default 32)
#   MLX_MIN_FREE_DISK_GB free disk needed before a download (default 20 + the model's size)
#   MLX_IDLE_MINUTES     stop the server when its log has not changed for this long (default 45; 0 = never)
#   MLX_MAX_HOURS        stop it after this many hours whatever happens (default 30; 0 = never)
#   MLX_START_TIMEOUT    seconds to wait for /health (default 1200: loading 30 GB from disk can take minutes)
#   MLX_ALLOW_OTHERS=1   start next to another model server (agreed with its owner); the memory check still applies
#   MLX_FORCE=1          start despite the memory check or another model server on the machine
set -euo pipefail
# A non-interactive SSH command gets only the system PATH on macOS: add where uv and Homebrew's python/git live.
export PATH="$PATH:/opt/homebrew/bin:/usr/local/bin:$HOME/.local/bin:$HOME/.cargo/bin"

MLX_HOME="${MLX_HOME:-$HOME/mlx-evals}"
MLX_PORT="${MLX_PORT:-18080}"
MLX_HOST="${MLX_HOST:-127.0.0.1}"
MLX_VERSION="${MLX_VERSION:-0.32.5}"
MLX_LM_SPEC="${MLX_LM_SPEC:-mlx-lm==0.32.2}"
HUB_VERSION="${HUB_VERSION:-2.4.0}"
MLX_ENGINE="${MLX_ENGINE:-mlx_lm}"
XGRAMMAR_VERSION="${XGRAMMAR_VERSION:-0.2.9}"  # oMLX's own pin; imported by the Qwen4 repos' tokenizer code, not installed by default
RUN_DIR="$MLX_HOME/run"
LOG="$MLX_HOME/logs/server.log"
PIDFILE="$RUN_DIR/server.pid"
WATCHFILE="$RUN_DIR/watchdog.pid"
CONFFILE="$RUN_DIR/server.conf"
OTHER_SERVERS_RE='mlx_lm[. ]server|mlx_vlm[. ]server|omlx|llama-server|/llama (service|serve|server|run)|ollama'

die() { echo "serve_mlx: $*" >&2; exit 1; }

# Available memory in GB from `vm_stat` output on stdin: (free + inactive + speculative + purgeable) pages.
available_gb_from_vm_stat() {
  awk '
    /page size of/ { for (i = 1; i <= NF; i++) if ($i == "of") ps = $(i + 1) }
    /^Pages (free|inactive|speculative|purgeable):/ { gsub(/\./, "", $NF); pages += $NF }
    END { if (!ps) ps = 16384; printf "%.1f\n", pages * ps / 1e9 }'
}

conf() {  # the settings that identify a server: same conf = attach
  printf 'row=%s\nmodel=%s\nrevision=%s\nmlx=%s\nmlx_lm=%s\nhost=%s\nport=%s\nargs=%s\n' \
    "${MLX_ROW:-}" "$MLX_MODEL" "$MLX_REVISION" "$MLX_VERSION" "$MLX_LM_SPEC" "$MLX_HOST" "$MLX_PORT" "${MLX_SERVER_ARGS:-}"
  if [[ "$MLX_ENGINE" == omlx ]]; then
    printf 'engine=omlx\nwheel=%s\nsettings=%s\n' "$OMLX_WHEEL" "$OMLX_MODEL_SETTINGS"
  fi
}

running_pid() {
  [[ -f "$PIDFILE" ]] || return 1
  local pid; pid="$(cat "$PIDFILE")"
  [[ -n "$pid" ]] && kill -0 "$pid" 2>/dev/null && ps -p "$pid" -o command= | grep -qE 'mlx_lm|omlx' || return 1
  echo "$pid"
}

health() { curl -fsS -m 5 "http://$MLX_HOST:$MLX_PORT/health" 2>/dev/null; }

require_mac() {
  [[ "$(uname -s)" == Darwin && "$(uname -m)" == arm64 ]] || die "needs an Apple Silicon Mac (this is $(uname -sm))"
}

venv_dir() {
  local h
  if [[ "$MLX_ENGINE" == omlx ]]; then
    h="$(printf '%s|%s|%s' "$OMLX_WHEEL_SHA256" "$HUB_VERSION" "$XGRAMMAR_VERSION" | shasum -a 256 | cut -c1-12)"
    echo "$MLX_HOME/venvs/omlx-$h"; return
  fi
  h="$(printf '%s|%s|%s' "$MLX_VERSION" "$MLX_LM_SPEC" "$HUB_VERSION" | shasum -a 256 | cut -c1-12)"
  echo "$MLX_HOME/venvs/$h"
}

setup_omlx_venv() {
  local v whl; v="$(venv_dir)"
  if [[ -f "$v/versions.txt" && -x "$v/bin/omlx" && -x "$v/bin/hf" ]]; then echo "$v"; return; fi
  command -v uv >/dev/null || die "the omlx engine needs uv (https://docs.astral.sh/uv/getting-started/installation/)"
  mkdir -p "$MLX_HOME/venvs/wheels"
  whl="$MLX_HOME/venvs/wheels/${OMLX_WHEEL##*/}"
  curl -fsSL -o "$whl" "$OMLX_WHEEL"
  echo "$OMLX_WHEEL_SHA256  $whl" | shasum -a 256 -c - >&2 || die "wrong sha256 for $OMLX_WHEEL"
  uv venv -q --clear --python 3.12 "$v" >&2
  uv pip install -q --python "$v/bin/python" "$whl" "huggingface_hub==$HUB_VERSION" "xgrammar==$XGRAMMAR_VERSION" >&2
  uv pip freeze --python "$v/bin/python" > "$v/versions.txt"
  echo "$v"
}

setup_venv() {
  if [[ "$MLX_ENGINE" == omlx ]]; then setup_omlx_venv; return; fi
  local v; v="$(venv_dir)"
  if [[ -x "$v/bin/mlx_lm.server" && -x "$v/bin/hf" ]]; then echo "$v"; return; fi
  mkdir -p "$MLX_HOME/venvs"
  if command -v uv >/dev/null; then
    uv venv -q --python 3.12 "$v" >&2
    uv pip install -q --python "$v/bin/python" "mlx==$MLX_VERSION" "mlx-metal==$MLX_VERSION" "$MLX_LM_SPEC" \
      "huggingface_hub==$HUB_VERSION" >&2
  else
    local py; py="$(command -v python3 || true)"
    [[ -n "$py" ]] && "$py" -c 'import sys; sys.exit(sys.version_info < (3, 11))' \
      || die "needs uv or python3 >= 3.11 (install uv: https://docs.astral.sh/uv/getting-started/installation/)"
    "$py" -m venv "$v"
    "$v/bin/pip" install -q "mlx==$MLX_VERSION" "mlx-metal==$MLX_VERSION" "$MLX_LM_SPEC" "huggingface_hub==$HUB_VERSION" >&2
  fi
  "$v/bin/python" -m pip freeze 2>/dev/null > "$v/versions.txt" || uv pip freeze --python "$v/bin/python" > "$v/versions.txt"
  echo "$v"
}

model_dir() { echo "$MLX_HOME/models/${MLX_MODEL//\//__}@$MLX_REVISION"; }

download_model() {
  local v="$1" d; d="$(model_dir)"
  if [[ -f "$d/.complete" ]]; then echo "$d"; return; fi
  local size_gb free_gb need
  size_gb="$("$v/bin/python" - "$MLX_MODEL" "$MLX_REVISION" <<'PY'
import sys
from huggingface_hub import HfApi
info = HfApi().model_info(sys.argv[1], revision=sys.argv[2], files_metadata=True)
print(round(sum(s.size or 0 for s in info.siblings) / 1e9, 1))
PY
)"
  free_gb="$(df -k "$MLX_HOME" | awk 'NR == 2 { printf "%.0f", $4 / 1e6 }')"
  need="$(awk -v s="$size_gb" -v m="${MLX_MIN_FREE_DISK_GB:-20}" 'BEGIN { printf "%.0f", s + m }')"
  echo "Model $MLX_MODEL@${MLX_REVISION:0:8}: $size_gb GB; free disk $free_gb GB (need $need)" >&2
  (( free_gb >= need )) || die "not enough free disk in $MLX_HOME ($free_gb GB < $need GB); try: serve_mlx.sh clean"
  mkdir -p "$d"
  HF_HUB_DISABLE_TELEMETRY=1 "$v/bin/hf" download "$MLX_MODEL" --revision "$MLX_REVISION" --local-dir "$d" >&2
  touch "$d/.complete"
  echo "$d"
}

# Other users' model servers: pid, user and program only (their arguments can hold API keys, and this output is logged).
other_servers() {
  local pid
  for pid in $(pgrep -f "$OTHER_SERVERS_RE" 2>/dev/null || true); do
    [[ "$pid" == "$$" ]] || ps -p "$pid" -o pid=,user=,comm= 2>/dev/null || true
  done
}

check_memory() {
  local d="$1" weights avail need total
  weights="$(du -sk "$d" | awk '{ printf "%.1f", $1 * 1024 / 1e9 }')"
  avail="$(vm_stat | available_gb_from_vm_stat)"
  total="$(sysctl -n hw.memsize | awk '{ printf "%.0f", $1 / 1e9 }')"
  need="$(awk -v w="$weights" -v h="${MLX_KV_HEADROOM_GB:-32}" 'BEGIN { printf "%.1f", w + h }')"
  echo "Memory: $total GB unified, $avail GB available; this model needs ~$need GB ($weights GB weights + ${MLX_KV_HEADROOM_GB:-32} GB headroom)"
  if awk -v a="$avail" -v n="$need" 'BEGIN { exit !(a < n) }'; then
    [[ "${MLX_FORCE:-}" == 1 ]] || die "not enough free unified memory ($avail GB < $need GB): someone else may be using the Mac (#big-mac-ultras); MLX_FORCE=1 overrides"
    echo "MLX_FORCE=1: starting anyway"
  fi
  local others
  others="$(other_servers)"
  if [[ -n "$others" ]]; then
    echo "Other model servers on this Mac (pid user program):"; echo "$others"
    [[ "${MLX_FORCE:-}" == 1 || "${MLX_ALLOW_OTHERS:-}" == 1 ]] \
      || die "another model server is running (see above; ask in #big-mac-ultras); MLX_ALLOW_OTHERS=1 starts next to it"
  fi
}

# oMLX reads per-model settings from its base directory, keyed by the model's directory name.
write_omlx_settings() {
  local v="$1" name="$2" base="$MLX_HOME/omlx"
  mkdir -p "$base/hf"
  "$v/bin/python" - "$base/model_settings.json" "$name" "$OMLX_MODEL_SETTINGS" <<'PY'
import json, sys
path, name, settings = sys.argv[1:]
json.dump({"version": 4, "models": {name: json.loads(settings)}}, open(path, "w"), indent=2)
PY
}

start_watchdog() {
  local pid="$1" idle="${MLX_IDLE_MINUTES:-45}" max="${MLX_MAX_HOURS:-30}"
  (
    trap '' HUP
    t0=$(date +%s)
    while kill -0 "$pid" 2>/dev/null; do
      sleep 60
      now=$(date +%s)
      if (( max > 0 && now - t0 > max * 3600 )); then
        echo "$(date -u +%FT%TZ) watchdog: MLX_MAX_HOURS=$max reached, stopping $pid" >> "$LOG"; kill "$pid"; break
      fi
      last=$(stat -f %m "$LOG" 2>/dev/null || echo "$now")
      if (( idle > 0 && now - last > idle * 60 )); then
        echo "$(date -u +%FT%TZ) watchdog: no request for $idle min, stopping $pid" >> "$LOG"; kill "$pid"; break
      fi
    done
    rm -f "$PIDFILE" "$WATCHFILE"
  ) </dev/null >/dev/null 2>&1 &
  echo $! > "$WATCHFILE"
}

cmd_start() {
  require_mac
  : "${MLX_MODEL:?set MLX_MODEL}"; : "${MLX_REVISION:?set MLX_REVISION (a full commit sha)}"
  case "$MLX_ENGINE" in
    mlx_lm) ;;
    omlx) : "${OMLX_WHEEL:?set OMLX_WHEEL}"; : "${OMLX_WHEEL_SHA256:?set OMLX_WHEEL_SHA256}"
          : "${OMLX_MODEL_SETTINGS:?set OMLX_MODEL_SETTINGS}" ;;
    *) die "MLX_ENGINE=$MLX_ENGINE (have: mlx_lm, omlx)" ;;
  esac
  [[ ${#MLX_REVISION} == 40 ]] || die "MLX_REVISION must be a full commit sha"
  case "$MLX_HOST" in 0.0.0.0|::|"") die "MLX_HOST=$MLX_HOST would listen on every interface; use 127.0.0.1 and an SSH port forward";; esac
  mkdir -p "$RUN_DIR" "$MLX_HOME/logs" "$MLX_HOME/serve"
  local pid
  if pid="$(running_pid)"; then
    if [[ "$(conf)" == "$(cat "$CONFFILE" 2>/dev/null)" ]]; then
      echo "ATTACH pid $pid ($MLX_MODEL on $MLX_HOST:$MLX_PORT)"; health && echo; return 0
    fi
    [[ "${MLX_REPLACE:-}" == 1 ]] || die "a server with other settings is running (pid $pid; serve_mlx.sh status); stop it first or set MLX_REPLACE=1"
    cmd_stop
  fi
  local v d name
  v="$(setup_venv)"
  d="$(download_model "$v")"
  check_memory "$d"
  # Served under its repo id: mlx_lm.server loads the model named in each request, and a request naming anything but
  # --model (or "default_model") would make it load that from the Hub. So --model is the repo id, resolved as a local
  # path from serve/ (a symlink to the pinned download), and the server runs offline.
  name="$MLX_MODEL"
  if [[ "$MLX_ENGINE" == omlx ]]; then
    # oMLX serves every model under --model-dir: a directory with this one only, named by its alias (the repo id).
    rm -rf "$MLX_HOME/serve-omlx"; mkdir -p "$MLX_HOME/serve-omlx"
    ln -sfn "$d" "$MLX_HOME/serve-omlx/${name##*/}"
    write_omlx_settings "$v" "${name##*/}"
  else
    mkdir -p "$MLX_HOME/serve/$(dirname "$name")"
    ln -sfn "$d" "$MLX_HOME/serve/$name"
  fi
  eval "set -- ${MLX_SERVER_ARGS:-}"
  {
    echo "=== $(date -u +%FT%TZ) start ${MLX_ROW:-} $MLX_MODEL@$MLX_REVISION on $MLX_HOST:$MLX_PORT"
    echo "venv $(basename "$v"): $(grep -iE '^(mlx|mlx-metal|mlx-lm|mlx_lm|omlx)( ?@|==)' "$v/versions.txt" | tr '\n' ' ')"
    echo "args: $*"
  } >> "$LOG"
  if [[ "$MLX_ENGINE" == omlx ]]; then
    # The checkpoint's own tokenizer code runs in the server, so it gets no HF token: not from the environment, nor from
    # the default token file (HF_HOME is an empty directory). The prefix cache stays in memory (it filled 81 GB of a
    # shared Mac's disk in December).
    (cd "$MLX_HOME/serve-omlx" && exec env -u HF_TOKEN -u HUGGING_FACE_HUB_TOKEN -u HUGGINGFACE_HUB_TOKEN -u HF_TOKEN_PATH \
       HF_HOME="$MLX_HOME/omlx/hf" HF_HUB_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1 OMLX_HOT_CACHE_ONLY=true \
       OMLX_HF_CACHE_ENABLED=false nohup "$v/bin/omlx" serve --base-path "$MLX_HOME/omlx" \
       --model-dir "$MLX_HOME/serve-omlx" --host "$MLX_HOST" --port "$MLX_PORT" "$@" >> "$LOG" 2>&1 </dev/null) &
  else
  (cd "$MLX_HOME/serve" && HF_HUB_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1 exec nohup "$v/bin/mlx_lm.server" \
     --model "$name" --host "$MLX_HOST" --port "$MLX_PORT" "$@" >> "$LOG" 2>&1 </dev/null) &
  fi
  pid=$!
  echo "$pid" > "$PIDFILE"
  conf > "$CONFFILE"
  local t=0 limit="${MLX_START_TIMEOUT:-1200}"
  echo "Waiting for $MLX_ENGINE (pid $pid) on $MLX_HOST:$MLX_PORT"
  until health >/dev/null; do
    kill -0 "$pid" 2>/dev/null || { tail -30 "$LOG" >&2; rm -f "$PIDFILE"; die "$MLX_ENGINE server exited"; }
    (( t >= limit )) && { cmd_stop; die "no /health after ${limit}s"; }
    sleep 5; t=$((t + 5))
  done
  start_watchdog "$pid"
  echo "STARTED pid $pid ($MLX_MODEL on $MLX_HOST:$MLX_PORT, ${t}s)"
}

cmd_stop() {
  local pid
  if [[ -f "$WATCHFILE" ]]; then kill "$(cat "$WATCHFILE")" 2>/dev/null || true; rm -f "$WATCHFILE"; fi
  if pid="$(running_pid)"; then
    kill "$pid"
    for _ in $(seq 1 30); do kill -0 "$pid" 2>/dev/null || break; sleep 1; done
    kill -9 "$pid" 2>/dev/null || true
    echo "=== $(date -u +%FT%TZ) stopped pid $pid" >> "$LOG"
    echo "STOPPED pid $pid"
  else
    echo "not running"
  fi
  rm -f "$PIDFILE"
}

cmd_status() {
  local pid
  if pid="$(running_pid)"; then
    echo "RUNNING pid $pid since $(ps -p "$pid" -o lstart=)"
    cat "$CONFFILE" 2>/dev/null
    echo "health: $(health || echo 'no answer')"
    echo "rss: $(ps -p "$pid" -o rss= | awk '{ printf "%.1f GB", $1 * 1024 / 1e9 }') (MLX buffers are not all in RSS)"
    # Unified memory including Metal buffers, now and at its peak.
    footprint -p "$pid" 2>/dev/null | grep -E 'phys_footprint' || true
  else
    echo "NOT RUNNING"
  fi
  [[ "$(uname -s)" == Darwin ]] && echo "available memory: $(vm_stat | available_gb_from_vm_stat) GB"
  [[ -f "$LOG" ]] && { echo "--- last log lines"; tail -5 "$LOG"; }
  return 0
}

cmd_clean() {
  local keep=""
  running_pid >/dev/null && keep="$(sed -n 's/^model=//p' "$CONFFILE")@$(sed -n 's/^revision=//p' "$CONFFILE")"
  keep="${keep//\//__}"
  for d in "$MLX_HOME"/models/*; do
    [[ -e "$d" ]] || continue
    [[ -n "$keep" && "$(basename "$d")" == "$keep" ]] && { echo "keep $d (in use)"; continue; }
    echo "remove $d ($(du -sh "$d" | cut -f1))"; rm -rf "$d"
  done
  if ! running_pid >/dev/null; then rm -rf "$MLX_HOME/venvs" "$MLX_HOME/serve" "$MLX_HOME/serve-omlx" "$MLX_HOME/omlx"; echo "removed venvs"; fi
  df -h "$MLX_HOME" | tail -1
}

case "${1:-}" in
  start) cmd_start ;;
  stop) cmd_stop ;;
  status) cmd_status ;;
  logs) tail -n "${2:-100}" "$LOG" ;;
  clean) cmd_clean ;;
  available-gb) available_gb_from_vm_stat ;;  # vm_stat output on stdin (tests)
  *) sed -n '2,37p' "$0"; exit 2 ;;
esac
