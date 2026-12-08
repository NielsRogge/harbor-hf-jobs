#!/usr/bin/env bash
# Prebuild a PLE task's single-stage image (agent environment or verifier) with kaniko in an
# HF Job and push it to a private HF container repo (cr.hf.co), so sandboxes apply its layers
# instead of replaying the Dockerfile (pip/apt installs) at every start.
# See HF_JOBS_REPLAY_IMAGE_TEMPLATE in harbor_hf/hf_jobs.py; world tasks (multi-stage) use
# scripts/build_world_image.sh.
#
# The build context is tasks/<task>/environment (KIND=task) or tasks/<task>/tests
# (KIND=verifier) of the PLE dataset, mounted read-only; the dataset's head must be the
# revision pinned in harbor_hf/benchmarks/ple.yaml. The Dockerfile is the original with only
# its FROM swapped for the digest-pinned base from the profile's HF_JOBS_BASE_IMAGES, so the
# sandbox's start image is exactly the image's base.
#
# Usage: scripts/build_task_image.sh <task_id> <task|verifier>
#   needs HF_TOKEN (push access to cr.hf.co/<image ns>); creates the private Container Images repo
#   <image ns>/ple-<kind>-<task_id> if missing (additive). Tag = first 7 chars of the revision.
#   HF_IMAGE_NAMESPACE namespace for the image repo (default: OpenEvals)
#   HF_JOBS_NAMESPACE  namespace that runs and pays for the build job (default: huggingface)
#   BUILD_FLAVOR       (default: cpu-upgrade)
#   HF_USER            registry username (default: from `hf auth whoami`)
set -euo pipefail
cd "$(dirname "$0")/.."

TASK="${1:?usage: build_task_image.sh <task_id> <task|verifier>}"
KIND="${2:?usage: build_task_image.sh <task_id> <task|verifier>}"
case "$KIND" in task) SUB=environment ;; verifier) SUB=tests ;; *) echo "kind must be task or verifier"; exit 1 ;; esac
NS="${HF_JOBS_NAMESPACE:-huggingface}"
IMAGE_NS="${HF_IMAGE_NAMESPACE:-OpenEvals}"
DATASET=google/physical-engineerings-last-exam
PY="${PYTHON:-python3}"
read -r REV BASES < <("$PY" -c '
import yaml; s = yaml.safe_load(open("harbor_hf/benchmarks/ple.yaml"))
print(s["source"]["revision"], s["sandbox"]["HF_JOBS_BASE_IMAGES"])')
HF_TOKEN="${HF_TOKEN:-$(cat "${HF_HOME:-$HOME/.cache/huggingface}/token")}"
HEAD=$(curl -s -H "Authorization: Bearer $HF_TOKEN" "https://huggingface.co/api/datasets/$DATASET" \
  | "$PY" -c "import json,sys;print(json.load(sys.stdin)['sha'])")
[[ "$HEAD" == "$REV" ]] || { echo "Dataset head $HEAD is not the pinned revision $REV"; exit 1; }
REPO="$IMAGE_NS/ple-$KIND-$TASK"
IMAGE="cr.hf.co/${REPO,,}:${REV:0:7}"
HF_USER="${HF_USER:-$(HF_TOKEN=$HF_TOKEN hf auth whoami 2>/dev/null | sed -nE 's/^user=([^ ]+).*/\1/p')}"
: "${HF_USER:?could not determine HF username; set HF_USER}"

DF=$(curl -sfL -H "Authorization: Bearer $HF_TOKEN" \
  "https://huggingface.co/datasets/$DATASET/resolve/$REV/tasks/$TASK/$SUB/Dockerfile")
[[ $(grep -c '^FROM' <<<"$DF") == 1 ]] || { echo "$TASK/$SUB: not a single-stage Dockerfile"; exit 1; }
grep -q -- "--mount=" <<<"$DF" && { echo "$TASK/$SUB: RUN --mount not supported"; exit 1; }
FROM_REF=$(sed -nE 's/^FROM[[:space:]]+([^[:space:]]+).*/\1/p' <<<"$DF")
PINNED=""
IFS=',' read -ra PAIRS <<<"$BASES"
for p in "${PAIRS[@]}"; do [[ "${p%%=*}" == "$FROM_REF" ]] && PINNED="${p#*=}"; done
[[ -n "$PINNED" ]] || { echo "$TASK/$SUB: no HF_JOBS_BASE_IMAGES entry for $FROM_REF"; exit 1; }
[[ "$PINNED" == *@sha256:* ]] || { echo "base for $FROM_REF must be digest-pinned: $PINNED"; exit 1; }
DF="# harbor-hf-jobs: original PLE Dockerfile ($REV) with FROM $FROM_REF pinned to $PINNED
$(sed -E "s#^FROM[[:space:]]+[^[:space:]]+#FROM $PINNED#" <<<"$DF")"
DF_B64=$(printf '%s' "$DF" | base64 | tr -d '\n')

code=$(curl -s -o /dev/null -w "%{http_code}" -H "Authorization: Bearer $HF_TOKEN" \
  "https://huggingface.co/api/containers/$REPO")
if [[ "$code" == 404 ]]; then
  curl -sf -X POST "https://huggingface.co/api/containers/$REPO" -H "Authorization: Bearer $HF_TOKEN" \
    -H "Content-Type: application/json" -d '{"private": true}' >/dev/null
  echo "Created private container repo $REPO"
fi

secrets=$(mktemp); trap 'rm -f "$secrets"' EXIT; chmod 600 "$secrets"
printf 'HF_TOKEN=%s\n' "$HF_TOKEN" > "$secrets"

echo "Building $IMAGE from $DATASET@${REV:0:7} tasks/$TASK/$SUB (FROM $PINNED)"
hf jobs run --detach --flavor "${BUILD_FLAVOR:-cpu-upgrade}" --timeout "${BUILD_TIMEOUT:-1h}" \
  --namespace "$NS" --name "build-ple-$KIND-$TASK" --label harbor-image-build=ple --label "task=$TASK" --label "kind=$KIND" \
  --secrets-file "$secrets" -e "DF_B64=$DF_B64" -e "HF_USER=$HF_USER" -e "IMAGE=$IMAGE" \
  -e "CTX=/data/tasks/$TASK/$SUB" \
  -v "hf://datasets/$DATASET:/data:ro" \
  gcr.io/kaniko-project/executor:v1.23.2-debug -- /busybox/sh -c '
    set -e
    printf "%s" "$DF_B64" | base64 -d > /tmp/Dockerfile
    mkdir -p /kaniko/.docker
    printf "{\"auths\":{\"cr.hf.co\":{\"auth\":\"%s\"}}}" "$(printf "%s:%s" "$HF_USER" "$HF_TOKEN" | base64 | tr -d "\n")" \
      > /kaniko/.docker/config.json
    unset HF_TOKEN
    exec /kaniko/executor --context "dir://$CTX" --dockerfile /tmp/Dockerfile \
      --destination "$IMAGE" --single-snapshot --snapshot-mode=redo --use-new-run --cache=false \
      --push-retry=3 --verbosity=info'
