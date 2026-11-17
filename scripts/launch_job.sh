#!/usr/bin/env bash
# Launch scripts/run_ple.sh inside an HF CPU Job, so nothing depends on a laptop.
# The job clones this repo at GIT_REF, installs it, and runs Harbor; sandboxes are
# separate HF Jobs created by the harbor_hf backend.
#
# Usage: GH_TOKEN=<read-only token for this repo> [run_ple.sh env vars] scripts/launch_job.sh
#   HF_TOKEN       defaults to the locally saved HF token
#   GIT_REF        commit/branch to run (default: current HEAD, which must be pushed)
#   JOB_FLAVOR     orchestrator flavor (default: cpu-basic)
#   JOB_TIMEOUT    (default: 8h; one trial can take 6h + grading)
#   HF_JOBS_NAMESPACE / HF_BILL_TO   namespace for the orchestrator job (default: HF_BILL_TO)
set -euo pipefail

REPO_SLUG="${REPO_SLUG:-NielsRogge/harbor-hf-jobs}"
REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
GIT_REF="${GIT_REF:-$(git -C "$REPO_ROOT" rev-parse HEAD)}"
NAMESPACE="${HF_JOBS_NAMESPACE:-${HF_BILL_TO:-}}"
HF_TOKEN="${HF_TOKEN:-$(cat "${HF_HOME:-$HOME/.cache/huggingface}/token")}"
: "${GH_TOKEN:?Set GH_TOKEN to a read-only token for $REPO_SLUG}"

if ! git -C "$REPO_ROOT" branch -r --contains "$GIT_REF" 2>/dev/null | grep -q .; then
  echo "GIT_REF $GIT_REF is not on any pushed branch; push it first."; exit 1
fi

ENV_ARGS=(-e "GIT_REF=$GIT_REF" -e "REPO_SLUG=$REPO_SLUG")
for v in TASKS MODEL_ID PROVIDER N_ATTEMPTS N_CONCURRENT MAX_TURNS HF_BILL_TO TRACES_REPO; do
  if [[ -n "${!v:-}" ]]; then ENV_ARGS+=(-e "$v=${!v}"); fi
done
[[ -n "$NAMESPACE" ]] && ENV_ARGS+=(-e "HF_JOBS_NAMESPACE=$NAMESPACE")

# Secrets go through a 0600 file so they never appear in the process list.
secrets_file=$(mktemp)
trap 'rm -f "$secrets_file"' EXIT
chmod 600 "$secrets_file"
printf 'HF_TOKEN=%s\nGH_TOKEN=%s\n' "$HF_TOKEN" "$GH_TOKEN" > "$secrets_file"

read -r -d '' JOB_SCRIPT <<'EOF' || true
set -euo pipefail
apt-get update -qq >/dev/null && apt-get install -y -qq git-lfs >/dev/null
git lfs install >/dev/null
git config --global credential.helper store
printf 'https://user:%s@huggingface.co\n' "$HF_TOKEN" > ~/.git-credentials
chmod 600 ~/.git-credentials
git clone -q "https://x-access-token:${GH_TOKEN}@github.com/${REPO_SLUG}.git" /app
cd /app && git checkout -q "$GIT_REF" && unset GH_TOKEN
pip install -q uv && uv pip install --system -q /app
JOBS_DIR=/app/jobs exec bash scripts/run_ple.sh
EOF

NS_ARGS=()
[[ -n "$NAMESPACE" ]] && NS_ARGS=(--namespace "$NAMESPACE")
hf jobs run --detach \
  --flavor "${JOB_FLAVOR:-cpu-basic}" --timeout "${JOB_TIMEOUT:-8h}" \
  ${NS_ARGS[@]+"${NS_ARGS[@]}"} \
  --label harbor-orchestrator=ple \
  --secrets-file "$secrets_file" \
  "${ENV_ARGS[@]}" \
  python:3.12 bash -c "$JOB_SCRIPT"
