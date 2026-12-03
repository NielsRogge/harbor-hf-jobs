#!/usr/bin/env bash
# Run a model (via HF Inference Providers) on Physical-Engineering's Last Exam (PLE) with
# Harbor, sandboxed on HF Jobs (default) or Modal (HARBOR_BACKEND=modal).
# Works locally and inside an HF Job (see scripts/launch_job.sh).
#
# Prerequisites:
#   - Access to https://huggingface.co/datasets/google/physical-engineerings-last-exam
#   - HF_TOKEN with: read access to public gated repos, Inference Providers, and job.write
#     on HF_JOBS_NAMESPACE (+ repo write there if TRACES_REPO is set)
#   - git + git-lfs, with git credentials for huggingface.co (Harbor clones the tasks)
#
# Usage: HF_TOKEN=... [env vars] scripts/run_ple.sh
#   TASKS          comma-separated task ids, or "all"   (default: frame-extension-method)
#   MODEL_ID       model repo id                        (default: zai-org/GLM-5.3-Flash)
#   PROVIDER       Inference Provider                   (default: fireworks-ai)
#   N_ATTEMPTS     runs per task                        (default: 1)
#   N_CONCURRENT   trials in parallel                   (default: 4)
#   MAX_TURNS      cap on terminus-2 turns              (default: unset = until timeout)
#   AGENT          terminus-2 | codex                    (default: terminus-2)
#                  codex runs inside the sandbox, as on the PLE leaderboard: codex CODEX_VERSION
#                  (default 0.162.1, the leaderboard's) is preinstalled during sandbox setup, and
#                  it reaches the model only through a loopback relay that holds the token
#                  (see harbor_hf/hf_jobs.py). REASONING_EFFORT default: high (the router's max).
#   HF_BILL_TO     org billed for inference; also the default HF_JOBS_NAMESPACE
#   TRACES_REPO    private dataset to upload traces + run archive to (new files only)
#   JOBS_DIR       where Harbor writes results          (default: ./jobs)
#   HF_JOBS_IMAGE_TEMPLATE  prebuilt image for world tasks (default
#                  cr.hf.co/<ns>/ple-world-{task}:<dataset rev[:7]>)
#   HF_JOBS_SERVICE_PORTS   extra loopback ports for world services (see hf_jobs.py)
#   JUDGE_API_KEY  enables judge-graded tasks; with JUDGE_BASE_URL (default
#                  https://api.anthropic.com/v1) and JUDGE_MODEL (default claude-opus-5-5)
set -euo pipefail

TASKS="${TASKS:-frame-extension-method}"
MODEL_ID="${MODEL_ID:-zai-org/GLM-5.3-Flash}"
PROVIDER="${PROVIDER:-fireworks-ai}"
MODEL="${MODEL_ID}:${PROVIDER}"
N_ATTEMPTS="${N_ATTEMPTS:-1}"
N_CONCURRENT="${N_CONCURRENT:-4}"
JOBS_DIR="${JOBS_DIR:-jobs}"
DATASET_URL="https://huggingface.co/datasets/google/physical-engineerings-last-exam"
BACKEND="${HARBOR_BACKEND:-hf-jobs}"
REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"

: "${HF_TOKEN:?Set HF_TOKEN}"
export HF_TOKEN

# Use an installed harbor (as in the HF Job) or fall back to uvx with this checkout.
if command -v harbor >/dev/null 2>&1 && python3 -c "import harbor_hf" 2>/dev/null; then
  HARBOR=(harbor)
  PY=(python3)
elif [[ "$BACKEND" == "modal" ]]; then
  HARBOR=(uvx --from "harbor[modal]==0.20.0" harbor)
  PY=(uvx --from harbor==0.20.0 --with huggingface_hub==2.4.0 python)
else
  HARBOR=(uvx --from harbor==0.20.0 --with huggingface_hub==2.4.0 harbor)
  PY=(uvx --from harbor==0.20.0 --with huggingface_hub==2.4.0 python)
fi
export PYTHONPATH="${REPO_ROOT}${PYTHONPATH:+:$PYTHONPATH}"

if [[ "$BACKEND" == "modal" ]]; then
  ENV_ARG="modal"
  # The 2023.12 Modal image builder's client deps need gcc on python:3.12 task images.
  export MODAL_IMAGE_BUILDER_VERSION="${MODAL_IMAGE_BUILDER_VERSION:-2025.06}"
else
  ENV_ARG="harbor_hf.hf_jobs:HFJobsEnvironment"
  export HF_JOBS_NAMESPACE="${HF_JOBS_NAMESPACE:-${HF_BILL_TO:-}}"
  # World tasks (multi-stage Dockerfiles) run from images built by scripts/build_world_image.sh.
  _rev="${DATASET_REVISION:-9ca4de831267dd81750f958c6c6c58df6407104b}"
  # The world apps' internal loopback ports, measured with harbor_hf.probe_world: OpenProject
  # puma and Wiki.js node sit in 5007-5015 depending on the task (backfeed: 5008/5013, solar:
  # 5007/5014/5015), plus Postgres 5432, Redis 6379, nginx 8082, php-fpm 9000, Collabora 9980.
  # Not 80: a socat hostname forwarder listens there, and 80 would allow HTTP to any host.
  export HF_JOBS_SERVICE_PORTS="${HF_JOBS_SERVICE_PORTS:-5000-5020,5432,6379,8082,9000,9980}"
  # World images were built from revision e0c21fa; the 12 world tasks are byte-identical in 9ca4de8 (Harbor task digests).
  _tmpl='cr.hf.co/'"${HF_JOBS_NAMESPACE:-huggingface}"'/ple-world-{task}:'"${WORLD_IMAGE_TAG:-e0c21fa}"
  export HF_JOBS_IMAGE_TEMPLATE="${HF_JOBS_IMAGE_TEMPLATE:-$_tmpl}"
fi

AGENT="${AGENT:-terminus-2}"
BILL_HEADER=()
if [[ -n "${HF_BILL_TO:-}" ]]; then BILL_HEADER=(-H "X-HF-Bill-To: $HF_BILL_TO"); fi
if [[ "$AGENT" == "codex" ]]; then
  [[ "$BACKEND" == "hf-jobs" ]] || { echo "AGENT=codex needs the hf-jobs backend (model relay)"; exit 1; }
  AGENT_KWARGS=(--ak "version=${CODEX_VERSION:-0.162.1}" --ak "reasoning_effort=${REASONING_EFFORT:-high}"
                --ak web_search=disabled)
  export HF_JOBS_AGENT_PREINSTALL="codex@${CODEX_VERSION:-0.162.1}"
  export HF_JOBS_MODEL_RELAY="router.huggingface.co|${MODEL}|${HF_BILL_TO:-}"
  RELAY_BASE_URL="http://127.0.0.1:18444/v1"
  [[ -z "${MAX_TURNS:-}" ]] || echo "MAX_TURNS is ignored for codex (no turn cap; 6 h task limit)"
elif [[ "$AGENT" == "terminus-2" ]]; then
  AGENT_KWARGS=(--ak api_base=https://router.huggingface.co/v1)
  if [[ -n "${HF_BILL_TO:-}" ]]; then
    AGENT_KWARGS+=(--ak "llm_kwargs={\"extra_headers\":{\"X-HF-Bill-To\":\"$HF_BILL_TO\"}}")
  fi
  if [[ -n "${MAX_TURNS:-}" ]]; then AGENT_KWARGS+=(--ak "max_turns=$MAX_TURNS"); fi
else
  echo "AGENT must be terminus-2 or codex"; exit 1
fi

TASK_ARGS=()
if [[ "$TASKS" != "all" ]]; then
  IFS=',' read -ra _tasks <<< "$TASKS"
  for t in "${_tasks[@]}"; do TASK_ARGS+=(-i "$t"); done
fi

# Preflight: dataset access and the inference route.
code=$(curl -s -o /dev/null -w "%{http_code}" -H "Authorization: Bearer $HF_TOKEN" \
  "$DATASET_URL/resolve/main/eval.yaml")
[[ "$code" == 200 ]] || { echo "No dataset access (HTTP $code): request access and enable 'Read access to contents of all public gated repos' on the token."; exit 1; }
resp=$(curl -s https://router.huggingface.co/v1/chat/completions \
  -H "Authorization: Bearer $HF_TOKEN" -H "Content-Type: application/json" ${BILL_HEADER[@]+"${BILL_HEADER[@]}"} \
  -d "{\"model\":\"$MODEL\",\"messages\":[{\"role\":\"user\",\"content\":\"ok\"}],\"max_tokens\":5}")
echo "$resp" | grep -q '"choices"' || { echo "Router call failed: $resp"; exit 1; }

if [[ "$AGENT" == "codex" ]]; then
  # codex runs in the sandbox and talks to the relay, which adds the real token.
  export OPENAI_API_KEY=hf-jobs-relay OPENAI_BASE_URL="$RELAY_BASE_URL"
else
  # terminus-2 calls the model from the Harbor process through LiteLLM's OpenAI client.
  export OPENAI_API_KEY="$HF_TOKEN"
fi

# Judge-graded tasks: run from a local copy whose verifiers may reach only the judge's
# host (PLE README's documented route); the task's [verifier.env] picks up JUDGE_*.
DATA_ARGS=(--repo "$DATASET_URL")
if [[ -n "${JUDGE_API_KEY:-}" ]]; then
  [[ "$TASKS" != "all" ]] || { echo "Judge runs need an explicit TASKS list"; exit 1; }
  export JUDGE_API_KEY JUDGE_BASE_URL="${JUDGE_BASE_URL:-https://api.anthropic.com/v1}"
  export JUDGE_MODEL="${JUDGE_MODEL:-claude-opus-5-5}"
  JUDGE_HOST="$(python3 -c "import sys,urllib.parse;print(urllib.parse.urlparse(sys.argv[1]).hostname)" "$JUDGE_BASE_URL")"
  jresp=$(curl -s "${JUDGE_BASE_URL%/}/chat/completions" -H "Authorization: Bearer $JUDGE_API_KEY" \
    -H "Content-Type: application/json" \
    -d "{\"model\":\"$JUDGE_MODEL\",\"messages\":[{\"role\":\"user\",\"content\":\"Reply with: ok\"}],\"max_tokens\":5}")
  echo "$jresp" | grep -q '"choices"' || { echo "Judge preflight failed ($JUDGE_MODEL at $JUDGE_HOST): ${jresp:0:300}"; exit 1; }
  echo "Judge preflight ok: $JUDGE_MODEL at $JUDGE_HOST"
  LOCAL_DATA="${JOBS_DIR}/ple-data"
  "${PY[@]}" -m harbor_hf.judge_tasks --tasks "$TASKS" --judge-host "$JUDGE_HOST" \
    --out "$LOCAL_DATA" --revision "${DATASET_REVISION:-9ca4de831267dd81750f958c6c6c58df6407104b}"
  DATA_ARGS=(-p "$LOCAL_DATA/tasks")
fi

_agent_tag=""; [[ "$AGENT" == "terminus-2" ]] || _agent_tag="-$AGENT"
# The random suffix keeps two runs launched in the same second from sharing a name
# (and colliding on runs/<job>.tar.gz in the traces repo).
JOB_NAME="${JOB_NAME:-ple-$(echo "$MODEL_ID" | tr '/:' '--')${_agent_tag}-$(date -u +%Y%m%d-%H%M%S)-$(od -An -N3 -tx1 /dev/urandom | tr -d ' \n')}"
mkdir -p "$JOBS_DIR"
echo "JOB_NAME=$JOB_NAME"

# Push each trial's trace + results/<job>.json as soon as it finishes.
LIVE_PID=""
if [[ -n "${TRACES_REPO:-}" ]]; then
  "${PY[@]}" -m harbor_hf.live --job-dir "$JOBS_DIR/$JOB_NAME" --repo "$TRACES_REPO" --watch &
  LIVE_PID=$!
fi

set +e
"${HARBOR[@]}" run \
  "${DATA_ARGS[@]}" ${TASK_ARGS[@]+"${TASK_ARGS[@]}"} \
  -e "$ENV_ARG" \
  -a "$AGENT" \
  -m "openai/${MODEL}" \
  "${AGENT_KWARGS[@]}" \
  -k "$N_ATTEMPTS" -n "$N_CONCURRENT" \
  -o "$JOBS_DIR" --job-name "$JOB_NAME" \
  --yes  # non-interactive: confirm tasks reading host env vars (the JUDGE_* settings)
status=$?
set -e

if [[ -n "${TRACES_REPO:-}" ]]; then
  kill "$LIVE_PID" 2>/dev/null || true
  wait "$LIVE_PID" 2>/dev/null || true
  # Final sync (remaining trials + summary), then the full run archive.
  "${PY[@]}" -m harbor_hf.live --job-dir "$JOBS_DIR/$JOB_NAME" --repo "$TRACES_REPO" || status=1
  "${PY[@]}" -m harbor_hf.upload --job-dir "$JOBS_DIR/$JOB_NAME" --repo "$TRACES_REPO" \
    --replace-traces || status=1
fi
exit $status
