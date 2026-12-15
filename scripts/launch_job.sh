#!/usr/bin/env bash
# Launch a benchmark run (MODE=run, default; BENCHMARK=<profile name or YAML path>) or a
# regrade (MODE=regrade RUN=<job>) inside an HF CPU Job, so nothing depends on a laptop.
# The committed code at GIT_REF is shipped to the job as a base64 tar.gz in an env var
# (no GitHub access needed); sandboxes are separate HF Jobs created by harbor_hf.
#
# Usage: [harbor_hf.run env vars, see scripts/run_benchmark.sh] scripts/launch_job.sh
#   MODE           run | regrade (needs RUN, see scripts/regrade_job.sh) | selftest
#                  | lhtb-audit (scan the LHTB leaderboard for answer lookups, scripts/lhtb_audit.sh)
#                  (MODE=lhtb still works: it means MODE=run BENCHMARK=lhtb)
#   BENCHMARK      a profile in harbor_hf/benchmarks/: ple (default) | lhtb | terminal-bench,
#                  or a YAML path (scripts/run_benchmark.sh -> python -m harbor_hf.run)
#   HF_TOKEN       defaults to the locally saved HF token
#   JUDGE_API_KEY_FILE  file holding the judge's API key (default
#                  ~/.config/harbor-hf-jobs/judge_api_key); passed as a job secret if present
#   GIT_REF        commit to run (default: HEAD; the working tree must be clean)
#   SANDBOX        hf-jobs (default) | modal | e2b | daytona (Harbor's own backends); the
#                  provider's credentials (MODAL_TOKEN_ID + MODAL_TOKEN_SECRET, E2B_API_KEY,
#                  DAYTONA_API_KEY) are read from the environment and passed as job secrets
#   JOB_FLAVOR     orchestrator flavor (default: cpu-basic)
#   JOB_TIMEOUT    (default: 8h; one trial can take 6h + grading)
#   HF_JOBS_NAMESPACE / HF_BILL_TO   namespace for the orchestrator job (default: HF_BILL_TO)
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
# Code only, in 100 KB pieces CODE_B64_0, CODE_B64_1, ... in an env file: Jobs refuses an env
# var over 128 KiB (and Linux an argument that long).
CODE_B64="$(git -C "$REPO_ROOT" archive --format=tar.gz "$GIT_REF" -- harbor_hf scripts pyproject.toml README.md | base64 | tr -d '\n')"
code_env_file=$(mktemp); trap 'rm -f "$code_env_file"' EXIT
for ((i = 0; i * 100000 < ${#CODE_B64}; i++)); do
  printf 'CODE_B64_%d=%s\n' "$i" "${CODE_B64:i*100000:100000}" >> "$code_env_file"
done

ENV_ARGS=(-e "GIT_REF=$GIT_REF" --env-file "$code_env_file")
MODE="${MODE:-run}"
# Every benchmark is a profile in harbor_hf/benchmarks/, run by harbor_hf.run.
BENCHMARK="${BENCHMARK:-ple}"
if [[ "$MODE" == lhtb ]]; then MODE=run; BENCHMARK=lhtb; fi  # old spelling of BENCHMARK=lhtb
case "$MODE" in
  run) ENTRY=scripts/run_benchmark.sh ;;
  regrade) ENTRY=scripts/regrade_job.sh; : "${RUN:?MODE=regrade needs RUN=<job name>}" ;;
  selftest) ENTRY=scripts/selftest.sh ;;
  lhtb-audit) ENTRY=scripts/lhtb_audit.sh ;;
  *) echo "MODE must be run, regrade, selftest or lhtb-audit"; exit 1 ;;
esac
ENV_ARGS+=(-e "ENTRY=$ENTRY")
ENV_ARGS+=(-e "BENCHMARK=$BENCHMARK")
for v in TASKS MODEL_ID PROVIDER N_ATTEMPTS N_CONCURRENT MAX_TURNS HF_BILL_TO TRACES_REPO \
         RUN ARCHIVE ERROR_TYPE JUDGE_BASE_URL JUDGE_MODEL DATASET_REVISION WORLD_IMAGE_TAG \
         HF_JOBS_IMAGE_TEMPLATE HF_JOBS_REPLAY_IMAGE_TEMPLATE HF_JOBS_BASE_IMAGES HF_JOBS_SERVICE_PORTS HF_JOBS_FLAVOR \
         AGENT CODEX_VERSION REASONING_EFFORT TB_REVISION BUILD_TIMEOUT_MULTIPLIER JOB_NAME \
         AGENT_TIMEOUT LHTB_CHECKPOINT_INTERVAL_SEC LHTB_DATASET MAX_INPUT_TOKENS PRICE_IN PRICE_OUT \
         HF_JOBS_NETWORK_FALSE HF_JOBS_MAX_PARALLEL_STARTS HF_JOBS_START_ATTEMPTS \
         MAX_TOKENS LHTB_CONTINUATION LB_REPO HF_JOBS_URL_DENYLIST LHTB_URL_FILTER SKIP_UNSUPPORTED \
         HF_RELAY_REASONING_PASSBACK LHTB_TASK_IMAGES HF_JOBS_TASK_IMAGE_TEMPLATE \
         HF_JOBS_PREFIX_IMAGE_TEMPLATE SANDBOX E2B_SANDBOX_TIMEOUT_SEC; do
  if [[ -n "${!v:-}" ]]; then ENV_ARGS+=(-e "$v=${!v}"); fi
done
if [[ -n "$NAMESPACE" ]]; then ENV_ARGS+=(-e "HF_JOBS_NAMESPACE=$NAMESPACE"); fi

# The token goes through a 0600 file so it never appears in the process list.
secrets_file=$(mktemp)
trap 'rm -f "$secrets_file" "$code_env_file"' EXIT
chmod 600 "$secrets_file"
printf 'HF_TOKEN=%s\n' "$HF_TOKEN" > "$secrets_file"
case "${SANDBOX:-hf-jobs}" in
  hf-jobs) PROVIDER_SECRETS=() ;;
  modal) PROVIDER_SECRETS=(MODAL_TOKEN_ID MODAL_TOKEN_SECRET) ;;
  e2b) PROVIDER_SECRETS=(E2B_API_KEY) ;;
  daytona) PROVIDER_SECRETS=(DAYTONA_API_KEY) ;;
  *) echo "SANDBOX must be hf-jobs, modal, e2b or daytona"; exit 1 ;;
esac
for v in ${PROVIDER_SECRETS[@]+"${PROVIDER_SECRETS[@]}"}; do
  : "${!v:?SANDBOX=$SANDBOX needs $v in the environment}"
  printf '%s=%s\n' "$v" "${!v}" >> "$secrets_file"
done
JUDGE_KEY_FILE="${JUDGE_API_KEY_FILE:-$HOME/.config/harbor-hf-jobs/judge_api_key}"
if [[ -s "$JUDGE_KEY_FILE" ]]; then
  printf 'JUDGE_API_KEY=%s\n' "$(tr -d '[:space:]' < "$JUDGE_KEY_FILE")" >> "$secrets_file"
  echo "Judge key: passing $JUDGE_KEY_FILE as a job secret"
fi

read -r -d '' JOB_SCRIPT <<'EOF' || true
set -euo pipefail
apt-get update -qq >/dev/null && apt-get install -y -qq git-lfs >/dev/null
git lfs install >/dev/null
git config --global credential.helper store
printf 'https://user:%s@huggingface.co\n' "$HF_TOKEN" > ~/.git-credentials
chmod 600 ~/.git-credentials
mkdir -p /app && for i in $(seq 0 99); do v=CODE_B64_$i; [[ -n "${!v:-}" ]] || break; printf '%s' "${!v}"; done \
  | base64 -d | tar -xz -C /app
unset $(compgen -v CODE_B64_)
echo "Running harbor-hf-jobs @ $GIT_REF"
cd /app && pip install -q uv && uv pip install --system -q "/app[providers]"
JOBS_DIR=/app/jobs exec bash "$ENTRY"
EOF

NS_ARGS=()
if [[ -n "$NAMESPACE" ]]; then NS_ARGS=(--namespace "$NAMESPACE"); fi
hf jobs run --detach \
  --flavor "${JOB_FLAVOR:-cpu-basic}" --timeout "${JOB_TIMEOUT:-8h}" \
  ${NS_ARGS[@]+"${NS_ARGS[@]}"} \
  --label "harbor-orchestrator=$([[ $MODE == lhtb-audit ]] && echo lhtb || echo "$BENCHMARK")" --label "mode=$MODE" --label "sandbox=${SANDBOX:-hf-jobs}" --label "git-ref=${GIT_REF:0:12}" \
  --secrets-file "$secrets_file" \
  "${ENV_ARGS[@]}" \
  python:3.12 bash -c "$JOB_SCRIPT"
