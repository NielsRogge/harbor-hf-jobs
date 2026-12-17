#!/usr/bin/env bash
# Build a Terminal-Bench-Science image whose Dockerfile is multi-stage (our Dockerfile replay
# runs single-stage Dockerfiles only) with kaniko in an HF Job, and push it to a private
# Container Images repo on cr.hf.co (OpenEvals org). The sandbox then runs it via HF_JOBS_IMAGE_TEMPLATE
# (see harbor_hf/benchmarks/terminal_bench_science.yaml).
#
# The build context is the task's environment/ (agent image) or tests/ (separate verifier
# image), read-only from the dataset mounted at the pinned revision; the Dockerfile is the
# original, unmodified. Docker Hub bases come through mirror.gcr.io (anonymous Docker Hub pulls
# from HF Jobs hit the rate limit).
#
# Usage: scripts/build_tbs_image.sh <task_id> <environment|tests>
#   needs HF_TOKEN (push access to cr.hf.co/<ns>, read access to the gated dataset)
#   HF_IMAGE_NAMESPACE namespace for the private image repo (default: OpenEvals)
#   HF_JOBS_NAMESPACE  namespace that runs and pays for the build job (default: huggingface)
#   TBS_REVISION       dataset revision (default: v0.1.0); also the image tag
#   BUILD_FLAVOR       (default: cpu-performance = 32 vCPU / 256 GB)
#   HF_USER            registry username (default: from `hf auth whoami`)
set -euo pipefail

TASK="${1:?usage: build_tbs_image.sh <task_id> <environment|tests>}"
ENV_DIR="${2:?usage: build_tbs_image.sh <task_id> <environment|tests>}"
[[ "$ENV_DIR" == environment || "$ENV_DIR" == tests ]] || { echo "env must be environment or tests"; exit 1; }
NS="${HF_JOBS_NAMESPACE:-huggingface}"
# Image references must be lowercase: cr.hf.co serves the OpenEvals org as cr.hf.co/openevals/...
IMAGE_NS="${HF_IMAGE_NAMESPACE:-OpenEvals}"
DATASET=harborframework/terminal-bench-science
REV="${TBS_REVISION:-v0.1.0}"
HF_TOKEN="${HF_TOKEN:-$(cat "${HF_HOME:-$HOME/.cache/huggingface}/token")}"
HF_USER="${HF_USER:-$(HF_TOKEN=$HF_TOKEN hf auth whoami 2>/dev/null | sed -nE 's/^user=([^ ]+).*/\1/p')}"
: "${HF_USER:?could not determine HF username; set HF_USER}"

# Tasks are nested (tasks/<domain>/<field>/<task>); find this one at the revision.
TASK_PATH=$(HF_TOKEN=$HF_TOKEN python3 - "$DATASET" "$REV" "$TASK" <<'EOF'
import sys
from huggingface_hub import HfApi
repo, rev, task = sys.argv[1:]
hits = [f.path.rsplit("/", 1)[0] for f in HfApi().list_repo_tree(repo, repo_type="dataset", revision=rev,
        path_in_repo="tasks", recursive=True) if f.path.endswith(f"/{task}/task.toml")]
if len(hits) != 1:
    sys.exit(f"task {task}: {len(hits)} matches at {rev}")
print(hits[0])
EOF
)
REPO="$IMAGE_NS/tbs-$TASK-$ENV_DIR"
IMAGE="cr.hf.co/$(tr '[:upper:]' '[:lower:]' <<<"$REPO"):$REV"

code=$(curl -s -o /dev/null -w "%{http_code}" -H "Authorization: Bearer $HF_TOKEN" \
  "https://huggingface.co/api/containers/$REPO")
if [[ "$code" == 404 ]]; then
  curl -sf -X POST "https://huggingface.co/api/containers/$REPO" -H "Authorization: Bearer $HF_TOKEN" \
    -H "Content-Type: application/json" -d '{"private": true}' >/dev/null
  echo "Created private container repo $REPO"
fi

secrets=$(mktemp); trap 'rm -f "$secrets"' EXIT; chmod 600 "$secrets"
printf 'HF_TOKEN=%s\n' "$HF_TOKEN" > "$secrets"

echo "Building $IMAGE from $DATASET@$REV $TASK_PATH/$ENV_DIR"
hf jobs run --detach --flavor "${BUILD_FLAVOR:-cpu-performance}" --timeout "${BUILD_TIMEOUT:-3h}" \
  --namespace "$NS" --label harbor-image-build=tbs --label "task=$TASK" \
  --secrets-file "$secrets" -e "HF_USER=$HF_USER" -e "IMAGE=$IMAGE" -e "CTX=/data/$TASK_PATH/$ENV_DIR" \
  -v "hf://datasets/$DATASET@$REV:/data:ro" \
  gcr.io/kaniko-project/executor:v1.23.2-debug -- /busybox/sh -c '
    set -e
    sha256sum "$CTX/Dockerfile"
    mkdir -p /kaniko/.docker
    printf "{\"auths\":{\"cr.hf.co\":{\"auth\":\"%s\"}}}" "$(printf "%s:%s" "$HF_USER" "$HF_TOKEN" | base64 | tr -d "\n")" \
      > /kaniko/.docker/config.json
    unset HF_TOKEN
    exec /kaniko/executor --context "dir://$CTX" --dockerfile "$CTX/Dockerfile" \
      --destination "$IMAGE" --single-snapshot --snapshot-mode=redo --use-new-run --cache=false \
      --registry-mirror=mirror.gcr.io --push-retry=3 --verbosity=info'
