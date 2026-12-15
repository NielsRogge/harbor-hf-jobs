#!/usr/bin/env bash
# Build a PLE "world" task image with kaniko in an HF Job and push it to the HF container
# registry (cr.hf.co). World tasks have 14-stage Dockerfiles (FreeCAD, LibreOffice, MySQL,
# PostgreSQL, Nextcloud, OpenProject, Wiki.js, MCP servers) that our Dockerfile replay can't
# run and that the Docker Spaces builder can't fit in memory (OOMKilled at OpenProject's
# asset precompile, also with bigger Space hardware and a Node heap cap).
#
# The build context is the task's environment/ read-only from the PLE dataset mounted at its
# current main commit. The Dockerfile is the original with only the optional
# `--mount=type=secret,id=github_token,required=false` flags removed (kaniko doesn't support
# them; without the secret those steps behave identically).
#
# Usage: scripts/build_world_image.sh <task_id> [tag]
#   needs HF_TOKEN (push access to cr.hf.co/<image ns>) and a private Container Images repo
#   <image ns>/ple-world-<task_id>; created here if missing (additive).
#   HF_IMAGE_NAMESPACE namespace for the image repo (default: OpenEvals)
#   HF_JOBS_NAMESPACE  namespace that runs and pays for the build job (default: huggingface)
#   BUILD_FLAVOR       (default: cpu-performance = 32 vCPU / 256 GB)
#   HF_USER            registry username (default: from `hf auth whoami`)
#   KANIKO_REGISTRY_MIRROR  Docker Hub mirror for base images (default: mirror.gcr.io, which
#                      avoids Docker Hub's anonymous pull limit; kaniko falls back to Docker Hub)
set -euo pipefail

TASK="${1:?usage: build_world_image.sh <task_id> [tag]}"
NS="${HF_JOBS_NAMESPACE:-huggingface}"
IMAGE_NS="${HF_IMAGE_NAMESPACE:-OpenEvals}"
DATASET=google/physical-engineerings-last-exam
HF_TOKEN="${HF_TOKEN:-$(cat "${HF_HOME:-$HOME/.cache/huggingface}/token")}"
SHA=$(curl -s -H "Authorization: Bearer $HF_TOKEN" "https://huggingface.co/api/datasets/$DATASET" \
  | python3 -c "import json,sys;print(json.load(sys.stdin)['sha'])")
TAG="${2:-${SHA:0:7}}"
REPO="$IMAGE_NS/ple-world-$TASK"
IMAGE="cr.hf.co/${REPO,,}:$TAG"
HF_USER="${HF_USER:-$(HF_TOKEN=$HF_TOKEN hf auth whoami 2>/dev/null | sed -nE 's/^user=([^ ]+).*/\1/p')}"
: "${HF_USER:?could not determine HF username; set HF_USER}"

# Private Container Images repo (Container Images must be enabled for the org).
code=$(curl -s -o /dev/null -w "%{http_code}" -H "Authorization: Bearer $HF_TOKEN" \
  "https://huggingface.co/api/containers/$REPO")
if [[ "$code" == 404 ]]; then
  curl -sf -X POST "https://huggingface.co/api/containers/$REPO" -H "Authorization: Bearer $HF_TOKEN" \
    -H "Content-Type: application/json" -d '{"private": true}' >/dev/null
  echo "Created private container repo $REPO"
fi

# Original Dockerfile at the dataset commit, minus the optional secret mounts.
DF=$(curl -sfL -H "Authorization: Bearer $HF_TOKEN" \
  "https://huggingface.co/datasets/$DATASET/resolve/$SHA/tasks/$TASK/environment/Dockerfile")
DF="# harbor-hf-jobs: original PLE Dockerfile ($SHA) without optional secret-mount flags (kaniko)
${DF//RUN --mount=type=secret,id=github_token,required=false /RUN }"
grep -q -- "--mount=type" <<<"$(sed 1d <<<"$DF")" && { echo "Unexpected --mount left in Dockerfile"; exit 1; }
# Kaniko runs RUN steps in the Job's own filesystem, where HF Jobs mounts
# /tmp/termination-log; the world install scripts' `rm -rf ... /tmp/* ...` cleanup then fails
# on that busy mount. After each `COPY tools...`, make those cleanups skip it (the file is
# not part of the image either way).
TMP_PATCH='RUN grep -rlE "rm -rf .* /tmp/\*" /app/tools 2>/dev/null | xargs -r sed -i -E "s# /tmp/\*( |$)# \$(find /tmp -mindepth 1 -maxdepth 1 ! -name termination-log)\1#g" || true'
DF=$(TMP_PATCH="$TMP_PATCH" awk '{print} /^COPY tools/ {print ENVIRON["TMP_PATCH"]}' <<<"$DF")
DF_B64=$(printf '%s' "$DF" | base64 | tr -d '\n')

secrets=$(mktemp); trap 'rm -f "$secrets"' EXIT; chmod 600 "$secrets"
printf 'HF_TOKEN=%s\n' "$HF_TOKEN" > "$secrets"

echo "Building $IMAGE from $DATASET@${SHA:0:7} tasks/$TASK/environment"
hf jobs run --detach --flavor "${BUILD_FLAVOR:-cpu-performance}" --timeout "${BUILD_TIMEOUT:-3h}" \
  --namespace "$NS" --label harbor-image-build=ple --label "task=$TASK" \
  --secrets-file "$secrets" -e "DF_B64=$DF_B64" -e "HF_USER=$HF_USER" -e "IMAGE=$IMAGE" -e "TASK=$TASK" -e "MIRROR=${KANIKO_REGISTRY_MIRROR:-mirror.gcr.io}" \
  -v "hf://datasets/$DATASET:/data:ro" \
  gcr.io/kaniko-project/executor:v1.23.2-debug -- /busybox/sh -c '
    set -e
    printf "%s" "$DF_B64" | base64 -d > /tmp/Dockerfile
    mkdir -p /kaniko/.docker
    printf "{\"auths\":{\"cr.hf.co\":{\"auth\":\"%s\"}}}" "$(printf "%s:%s" "$HF_USER" "$HF_TOKEN" | base64 | tr -d "\n")" \
      > /kaniko/.docker/config.json
    unset HF_TOKEN
    exec /kaniko/executor --context "dir:///data/tasks/$TASK/environment" --dockerfile /tmp/Dockerfile \
      --destination "$IMAGE" --single-snapshot --snapshot-mode=redo --use-new-run --cache=false \
      --push-retry=3 --verbosity=info ${MIRROR:+--registry-mirror=$MIRROR}'
