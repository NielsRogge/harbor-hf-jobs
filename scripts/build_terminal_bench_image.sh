#!/usr/bin/env bash
# Build a Terminal-Bench task image with kaniko in an HF Job and push it to a private HF
# container repo (cr.hf.co), for the Dockerfiles our replay can't run: multi-stage builds
# (data-anonymization, mp-checkpoint-consolidation, risk-scorer-replay) and RUN heredocs
# (vpp-loss-divergence). harbor_hf/benchmarks/terminal_bench.yaml points
# HF_JOBS_IMAGE_TEMPLATE at the result; the sandbox applies its build layers on the public
# base image (harbor_hf/registry.py), since Jobs can't pull private images.
#
# The build context is the task's environment/ (kind "task") or tests/ (kind "verifier"),
# read-only from the dataset mounted at main; the Dockerfile is the one at the revision, with
# quoted RUN heredocs rewritten for kaniko (harbor_hf.dockerfile.inline_heredocs). The build refuses to run unless that task's
# tree at main is the same as at the requested revision. Images are private: the tasks carry
# the "never in training corpora" canary.
#
# Usage: scripts/build_terminal_bench_image.sh <task_id> [task|verifier] [revision]
#   revision           dataset tag (default: v4.1.0); also the image tag
#   HF_TOKEN           push access to cr.hf.co/<image ns>; the repo
#                      <image ns>/tb-<kind>-<task_id> is created (private) if missing
#   HF_IMAGE_NAMESPACE namespace for the image repo (default: OpenEvals)
#   HF_JOBS_NAMESPACE  namespace that runs and pays for the build job (default: huggingface)
#   BUILD_FLAVOR       (default: cpu-upgrade = 8 vCPU / 32 GB)
#   HF_USER            registry username (default: from `hf auth whoami`)
set -euo pipefail

TASK="${1:?usage: build_terminal_bench_image.sh <task_id> [task|verifier] [revision]}"
KIND="${2:-task}"
REV="${3:-v4.1.0}"
case "$KIND" in task) SUBDIR=environment ;; verifier) SUBDIR=tests ;; *) echo "kind: task|verifier"; exit 1 ;; esac
NS="${HF_JOBS_NAMESPACE:-huggingface}"
IMAGE_NS="${HF_IMAGE_NAMESPACE:-OpenEvals}"
DATASET=harborframework/terminal-bench
HF_TOKEN="${HF_TOKEN:-$(cat "${HF_HOME:-$HOME/.cache/huggingface}/token")}"
REPO="$IMAGE_NS/tb-$KIND-$TASK"
IMAGE="cr.hf.co/${REPO,,}:$REV"
HF_USER="${HF_USER:-$(HF_TOKEN=$HF_TOKEN hf auth whoami 2>/dev/null | sed -nE 's/^user=([^ ]+).*/\1/p')}"
: "${HF_USER:?could not determine HF username; set HF_USER}"

tree_oid() {
  curl -sf -H "Authorization: Bearer $HF_TOKEN" \
    "https://huggingface.co/api/datasets/$DATASET/tree/$1/tasks" \
    | python3 -c "import json,sys;print(next(e['oid'] for e in json.load(sys.stdin) if e['path']=='tasks/$TASK'))"
}
[[ "$(tree_oid "$REV")" == "$(tree_oid main)" ]] \
  || { echo "tasks/$TASK differs between $REV and main: the mounted context would not be $REV"; exit 1; }

code=$(curl -s -o /dev/null -w "%{http_code}" -H "Authorization: Bearer $HF_TOKEN" \
  "https://huggingface.co/api/containers/$REPO")
if [[ "$code" == 404 ]]; then
  curl -sf -X POST "https://huggingface.co/api/containers/$REPO" -H "Authorization: Bearer $HF_TOKEN" \
    -H "Content-Type: application/json" -d '{"private": true}' >/dev/null
  echo "Created private container repo $REPO"
fi

# The task's Dockerfile at $REV with quoted RUN heredocs rewritten (kaniko drops heredoc bodies:
# `RUN python - <<'EOF'` ran with empty stdin); see harbor_hf.dockerfile.inline_heredocs.
REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
DF_B64=$(curl -sfL -H "Authorization: Bearer $HF_TOKEN" \
    "https://huggingface.co/datasets/$DATASET/resolve/$REV/tasks/$TASK/$SUBDIR/Dockerfile" \
  | PYTHONPATH="$REPO_ROOT" python3 -c "import sys; from harbor_hf.dockerfile import inline_heredocs; sys.stdout.write(inline_heredocs(sys.stdin.read()))" \
  | base64 | tr -d '\n')
[[ -n "$DF_B64" ]] || { echo "could not fetch or rewrite the Dockerfile"; exit 1; }

secrets=$(mktemp); trap 'rm -f "$secrets"' EXIT; chmod 600 "$secrets"
printf 'HF_TOKEN=%s\n' "$HF_TOKEN" > "$secrets"

echo "Building $IMAGE from $DATASET@$REV tasks/$TASK/$SUBDIR"
hf jobs run --detach --flavor "${BUILD_FLAVOR:-cpu-upgrade}" --timeout "${BUILD_TIMEOUT:-2h}" \
  --namespace "$NS" --label harbor-image-build=terminal-bench --label "task=$TASK" --label "kind=$KIND" \
  --secrets-file "$secrets" -e "HF_USER=$HF_USER" -e "IMAGE=$IMAGE" -e "CONTEXT=/data/tasks/$TASK/$SUBDIR" \
  -e "DF_B64=$DF_B64" \
  -v "hf://datasets/$DATASET:/data:ro" \
  gcr.io/kaniko-project/executor:v1.23.2-debug -- /busybox/sh -c '
    set -e
    printf "%s" "$DF_B64" | base64 -d > /tmp/Dockerfile
    mkdir -p /kaniko/.docker
    printf "{\"auths\":{\"cr.hf.co\":{\"auth\":\"%s\"}}}" "$(printf "%s:%s" "$HF_USER" "$HF_TOKEN" | base64 | tr -d "\n")" \
      > /kaniko/.docker/config.json
    unset HF_TOKEN
    # The mounted dataset files belong to uid 65534, and kaniko COPY keeps the source owner
    # (docker build makes them root): build from a root-owned copy under /kaniko (not in the image).
    cp -r "$CONTEXT" /kaniko/ctx && chown -R 0:0 /kaniko/ctx
    exec /kaniko/executor --context dir:///kaniko/ctx --dockerfile /tmp/Dockerfile \
      --destination "$IMAGE" --single-snapshot --snapshot-mode=redo --use-new-run --cache=false \
      --registry-mirror=mirror.gcr.io --push-retry=3 --verbosity=info'
