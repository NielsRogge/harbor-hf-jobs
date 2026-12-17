#!/usr/bin/env bash
# Build the prebuilt "prefix" images that HF_JOBS_PREFIX_IMAGE_TEMPLATE starts replayed
# Dockerfiles from (see harbor_hf/dockerfile.py): the instructions before the first COPY/ADD,
# tagged <task_lower>-prefix-<hash of those instructions>. The prefix and its hash come from the
# harbor_hf/dockerfile.py of this checkout, so the tags match what sandboxes of this checkout
# look up. Rebuild after a parser change (the hash moves) or a Dockerfile change. Old tags are
# left alone (code with the old parser keeps using them).
#
# Each image is built with kaniko in its own CPU HF Job from the prefix text alone (empty build
# context: a prefix has no COPY/ADD, so no task or test files go into it).
#
# Usage: scripts/build_prefix_images.sh TASK_DIR [TASK_DIR ...]
#   TASK_DIR           a downloaded task (e.g. `harbor download silrlab/long-horizon-terminal-bench-2.0`)
#   SUB                Dockerfile directory: tests (separate verifiers, default) or environment
#   IMAGE_REPO         default: cr.hf.co/openevals/lhtb-task-images-public (LHTB's, harbor_hf/benchmarks/lhtb.py)
#   HF_JOBS_NAMESPACE  namespace that runs and pays for the build jobs (default: huggingface)
#   BUILD_FLAVOR       (default: cpu-upgrade)
#   HF_USER            registry username (default: from `hf auth whoami`)
#   DRY_RUN=1          print the images and prefixes, launch nothing
set -euo pipefail
cd "$(dirname "$0")/.."
[[ $# -gt 0 ]] || { echo "usage: build_prefix_images.sh TASK_DIR [TASK_DIR ...]"; exit 1; }
SUB="${SUB:-tests}"
NS="${HF_JOBS_NAMESPACE:-huggingface}"
IMAGE_REPO="${IMAGE_REPO:-cr.hf.co/openevals/lhtb-task-images-public}"
[[ "${IMAGE_REPO,,}" == cr.hf.co/openevals/* ]] || { echo "IMAGE_REPO must be under cr.hf.co/openevals/ (AGENTS.md)"; exit 1; }
PY="${PYTHON:-python3}"
HF_TOKEN="${HF_TOKEN:-$(cat "${HF_HOME:-$HOME/.cache/huggingface}/token")}"
if [[ "${DRY_RUN:-}" != 1 ]]; then
  HF_USER="${HF_USER:-$(HF_TOKEN=$HF_TOKEN hf auth whoami 2>/dev/null | sed -nE 's/^user=([^ ]+).*/\1/p')}"
  : "${HF_USER:?could not determine HF username; set HF_USER}"
  secrets=$(mktemp); trap 'rm -f "$secrets"' EXIT; chmod 600 "$secrets"
  printf 'HF_TOKEN=%s\n' "$HF_TOKEN" > "$secrets"
fi

for dir in "$@"; do
  task=$(basename "$dir")
  # tag and prefix Dockerfile text, from the same code the sandbox backend uses
  out=$(PYTHONPATH=. "$PY" -c '
import sys
from pathlib import Path
from harbor_hf.dockerfile import _parse_dockerfile, prefix_hash, prefix_text, split_prefix
df = Path(sys.argv[1]) / sys.argv[2] / "Dockerfile"
sp = split_prefix(_parse_dockerfile(df.read_text())) if df.exists() else None
if sp:
    print(prefix_hash(sp[0])); print(prefix_text(sp[0]), end="")
' "$dir" "$SUB")
  if [[ -z "$out" ]]; then echo "$task/$SUB: no prefix (no Dockerfile, multi-stage, or no RUN before the first COPY/ADD); skipped"; continue; fi
  hash=$(head -1 <<<"$out"); DF=$(tail -n +2 <<<"$out")
  if grep -qiE '^(COPY|ADD)\b' <<<"$DF"; then echo "$task: prefix has COPY/ADD; refusing"; exit 1; fi
  IMAGE="$IMAGE_REPO:${task,,}-prefix-$hash"
  echo "== $IMAGE"; sed 's/^/   /' <<<"$DF"
  [[ "${DRY_RUN:-}" == 1 ]] && continue
  DF_B64=$(printf '%s\n' "$DF" | base64 | tr -d '\n')
  hf jobs run --detach --flavor "${BUILD_FLAVOR:-cpu-upgrade}" --timeout "${BUILD_TIMEOUT:-1h}" \
    --namespace "$NS" --name "build-prefix-${task,,}" --label harbor-image-build=prefix --label "task=$task" --label "hash=$hash" \
    --secrets-file "$secrets" -e "DF_B64=$DF_B64" -e "HF_USER=$HF_USER" -e "IMAGE=$IMAGE" \
    gcr.io/kaniko-project/executor:v1.23.2-debug -- /busybox/sh -c '
      set -e
      mkdir -p /tmp/ctx && printf "%s" "$DF_B64" | base64 -d > /tmp/ctx/Dockerfile
      mkdir -p /kaniko/.docker
      printf "{\"auths\":{\"cr.hf.co\":{\"auth\":\"%s\"}}}" "$(printf "%s:%s" "$HF_USER" "$HF_TOKEN" | base64 | tr -d "\n")" \
        > /kaniko/.docker/config.json
      unset HF_TOKEN
      exec /kaniko/executor --context dir:///tmp/ctx --dockerfile /tmp/ctx/Dockerfile \
        --destination "$IMAGE" --single-snapshot --snapshot-mode=redo --use-new-run --cache=false \
        --push-retry=3 --verbosity=info'
done
