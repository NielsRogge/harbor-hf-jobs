#!/usr/bin/env bash
# Launch a benchmark run (MODE=run, default; BENCHMARK=<profile name or YAML path>) or a
# regrade (MODE=regrade RUN=<job>) inside an HF CPU Job, so nothing depends on a laptop.
# The committed code at GIT_REF is shipped to the job as a base64 tar.xz in an env var
# (no GitHub access needed); sandboxes are separate HF Jobs created by harbor_hf.
#
# Usage: [harbor_hf.run env vars, see scripts/run_benchmark.sh] scripts/launch_job.sh
#   MODE           run | regrade (needs RUN, see scripts/regrade_job.sh) | selftest
#                  | lhtb-audit (scan the LHTB leaderboard for answer lookups, scripts/lhtb_audit.sh)
#                  | modal-cost (Modal sandbox cost of RUN="<job>...", harbor_hf/modal_cost.py)
#                  (MODE=lhtb still works: it means MODE=run BENCHMARK=lhtb)
#   BENCHMARK      a profile in harbor_hf/benchmarks/: ple (default) | lhtb | terminal-bench,
#                  or a YAML path (scripts/run_benchmark.sh -> python -m harbor_hf.run)
#   HF_TOKEN       defaults to the locally saved HF token
#   JUDGE_API_KEY  the judge's API key (passed as a job secret); else JUDGE_API_KEY_FILE:
#   JUDGE_API_KEY_FILE  file holding the judge's API key (default
#                  ~/.config/harbor-hf-jobs/judge_api_key); passed as a job secret if present
#   GIT_REF        commit to run (default: HEAD; the working tree must be clean)
#   JOB_FLAVOR     orchestrator flavor (default: cpu-basic)
#   JOB_TIMEOUT    (default: 8h; one trial can take 6h + grading)
#   HF_JOBS_NAMESPACE / HF_BILL_TO   namespace for the orchestrator job (default: HF_BILL_TO)
#   SANDBOX_BACKEND  hf (default: sandboxes are HF Jobs) | modal (Modal sandboxes; the orchestrator
#                  still runs here; MODAL_TOKEN_ID/MODAL_TOKEN_SECRET are passed as job secrets)
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
NAMESPACE="${HF_JOBS_NAMESPACE:-${HF_BILL_TO:-}}"
HF_TOKEN="${HF_TOKEN:-$(cat "${HF_HOME:-$HOME/.cache/huggingface}/token")}"

if [[ -z "${GIT_REF:-}" ]]; then
  if [[ -n "$(git -C "$REPO_ROOT" status --porcelain)" ]]; then
    echo "Uncommitted changes in $REPO_ROOT: commit them (the job runs a commit), or set GIT_REF."
    exit 1
  fi
  GIT_REF="$(git -C "$REPO_ROOT" rev-parse HEAD)"
fi
# Code only, xz-compressed (one argument may not exceed 128 KB; gzip went past it).
CODE_B64="$(git -C "$REPO_ROOT" archive --format=tar "$GIT_REF" -- harbor_hf scripts pyproject.toml README.md | xz -9 | base64 | tr -d '\n')"

ENV_ARGS=(-e "GIT_REF=$GIT_REF" -e "CODE_B64=$CODE_B64")
MODE="${MODE:-run}"
# Every benchmark is a profile in harbor_hf/benchmarks/, run by harbor_hf.run.
BENCHMARK="${BENCHMARK:-ple}"
if [[ "$MODE" == lhtb ]]; then MODE=run; BENCHMARK=lhtb; fi  # old spelling of BENCHMARK=lhtb
case "$MODE" in
  run) ENTRY=scripts/run_benchmark.sh ;;
  regrade) ENTRY=scripts/regrade_job.sh; : "${RUN:?MODE=regrade needs RUN=<job name>}" ;;
  selftest) ENTRY=scripts/selftest.sh ;;
  modal-selftest) ENTRY=scripts/modal_selftest.sh; SANDBOX_BACKEND=modal ;;
  modal-cost) ENTRY=scripts/modal_cost.sh; SANDBOX_BACKEND=modal; : "${RUN:?MODE=modal-cost needs RUN=<job name(s)>}" ;;
  lhtb-audit) ENTRY=scripts/lhtb_audit.sh ;;
  *) echo "MODE must be run, regrade, selftest, lhtb-audit or modal-cost"; exit 1 ;;
esac
ENV_ARGS+=(-e "ENTRY=$ENTRY")
ENV_ARGS+=(-e "BENCHMARK=$BENCHMARK")
for v in TASKS MODEL_ID PROVIDER N_ATTEMPTS N_CONCURRENT MAX_TURNS HF_BILL_TO TRACES_REPO \
         RUN ARCHIVE ERROR_TYPE JUDGE_BASE_URL JUDGE_MODEL DATASET_REVISION WORLD_IMAGE_TAG \
         HF_JOBS_IMAGE_TEMPLATE HF_JOBS_REPLAY_IMAGE_TEMPLATE HF_JOBS_BASE_IMAGES HF_JOBS_SERVICE_PORTS HF_JOBS_FLAVOR \
         AGENT CODEX_VERSION REASONING_EFFORT TB_REVISION BUILD_TIMEOUT_MULTIPLIER JOB_NAME \
         AGENT_TIMEOUT LHTB_CHECKPOINT_INTERVAL_SEC LHTB_DATASET MAX_INPUT_TOKENS PRICE_IN PRICE_OUT \
         HF_JOBS_NETWORK_FALSE HF_JOBS_MAX_PARALLEL_STARTS HF_JOBS_START_ATTEMPTS HF_JOBS_PRIVATE_PULL MODAL_SANDBOX_TIMEOUT_SEC MODAL_SANDBOX_IDLE_TIMEOUT_SEC \
         MAX_TOKENS LHTB_CONTINUATION LB_REPO HF_JOBS_URL_DENYLIST LHTB_URL_FILTER SKIP_UNSUPPORTED \
         HF_RELAY_REASONING_PASSBACK HF_RELAY_TEXT_ONLY SANDBOX_BACKEND MODAL_COST_SINCE MODAL_APP MODAL_PREBUILD MODAL_PREBUILD_CONCURRENCY MODAL_PREBUILD_ONLY \
         LHTB_TASK_IMAGES HF_JOBS_TASK_IMAGE_TEMPLATE HF_JOBS_PREFIX_IMAGE_TEMPLATE; do
  if [[ -n "${!v:-}" ]]; then ENV_ARGS+=(-e "$v=${!v}"); fi
done
if [[ -n "$NAMESPACE" ]]; then ENV_ARGS+=(-e "HF_JOBS_NAMESPACE=$NAMESPACE"); fi

# The token goes through a 0600 file so it never appears in the process list.
secrets_file=$(mktemp)
trap 'rm -f "$secrets_file"' EXIT
chmod 600 "$secrets_file"
printf 'HF_TOKEN=%s\n' "$HF_TOKEN" > "$secrets_file"
JUDGE_KEY_FILE="${JUDGE_API_KEY_FILE:-$HOME/.config/harbor-hf-jobs/judge_api_key}"
if [[ -n "${JUDGE_API_KEY:-}" ]]; then
  printf 'JUDGE_API_KEY=%s\n' "$JUDGE_API_KEY" >> "$secrets_file"
  echo "Judge key: passing JUDGE_API_KEY from the environment as a job secret"
elif [[ -s "$JUDGE_KEY_FILE" ]]; then
  printf 'JUDGE_API_KEY=%s\n' "$(tr -d '[:space:]' < "$JUDGE_KEY_FILE")" >> "$secrets_file"
  echo "Judge key: passing $JUDGE_KEY_FILE as a job secret"
fi

# SANDBOX_BACKEND=modal: Modal credentials go through the same 0600 secrets file.
if [[ "${SANDBOX_BACKEND:-hf}" == modal ]]; then
  : "${MODAL_TOKEN_ID:?SANDBOX_BACKEND=modal needs MODAL_TOKEN_ID}" "${MODAL_TOKEN_SECRET:?and MODAL_TOKEN_SECRET}"
  printf 'MODAL_TOKEN_ID=%s\nMODAL_TOKEN_SECRET=%s\n' "$MODAL_TOKEN_ID" "$MODAL_TOKEN_SECRET" >> "$secrets_file"
  echo "Sandboxes: Modal (credentials passed as job secrets)"
fi

read -r -d '' JOB_SCRIPT <<'EOF' || true
set -euo pipefail
apt-get update -qq >/dev/null && apt-get install -y -qq git-lfs >/dev/null
git lfs install >/dev/null
git config --global credential.helper store
printf 'https://user:%s@huggingface.co\n' "$HF_TOKEN" > ~/.git-credentials
chmod 600 ~/.git-credentials
mkdir -p /app && printf '%s' "$CODE_B64" | base64 -d | tar -xJ -C /app && unset CODE_B64
echo "Running harbor-hf-jobs @ $GIT_REF"
EXTRA=""; [[ "${SANDBOX_BACKEND:-hf}" == modal ]] && EXTRA="[modal]"
cd /app && pip install -q uv && uv pip install --system -q "/app$EXTRA"
JOBS_DIR=/app/jobs exec bash "$ENTRY"
EOF

NS_ARGS=()
if [[ -n "$NAMESPACE" ]]; then NS_ARGS=(--namespace "$NAMESPACE"); fi
hf jobs run --detach \
  --flavor "${JOB_FLAVOR:-cpu-basic}" --timeout "${JOB_TIMEOUT:-8h}" \
  ${NS_ARGS[@]+"${NS_ARGS[@]}"} \
  --label "harbor-orchestrator=$([[ $MODE == lhtb-audit ]] && echo lhtb || echo "$BENCHMARK")" --label "mode=$MODE" --label "git-ref=${GIT_REF:0:12}" \
  --secrets-file "$secrets_file" \
  "${ENV_ARGS[@]}" \
  python:3.12 bash -c "$JOB_SCRIPT"
