#!/usr/bin/env bash
# Publish a copy of a base image whose default user is root, to the public HF container repo
# OpenEvals/harbor-base-root, with crane in an HF Job. Only the image config changes
# (User=root); the layers are the original's, byte for byte.
#
# Why: an HF sandbox runs as its image's default user and can't become root, so a Dockerfile
# that starts `FROM <non-root base>` + `USER root` (Terminal-Bench's freecad-* tasks, on
# mambaorg/micromamba) can't be replayed. With HF_JOBS_BASE_IMAGES mapping the base to this
# copy, the sandbox starts as root and the Dockerfile replays as it would under docker build.
# The copy holds no task content, so it can be public (Jobs can't pull private images).
#
# Usage: scripts/root_base_image.sh <docker hub ref@sha256:...> <tag>
#   e.g. scripts/root_base_image.sh mambaorg/micromamba:1.5@sha256:e379... micromamba-1.5
#   prints the pushed digest; put "<ref>=cr.hf.co/openevals/harbor-base-root@<digest>" in
#   the profile's HF_JOBS_BASE_IMAGES.
set -euo pipefail
SRC="${1:?usage: root_base_image.sh <ref@digest> <tag>}"
TAG="${2:?usage: root_base_image.sh <ref@digest> <tag>}"
NS="${HF_JOBS_NAMESPACE:-huggingface}"
IMAGE_NS="${HF_IMAGE_NAMESPACE:-OpenEvals}"
REPO="$IMAGE_NS/harbor-base-root"
DEST="cr.hf.co/${REPO,,}:$TAG"
HF_TOKEN="${HF_TOKEN:-$(cat "${HF_HOME:-$HOME/.cache/huggingface}/token")}"
HF_USER="${HF_USER:-$(HF_TOKEN=$HF_TOKEN hf auth whoami 2>/dev/null | sed -nE 's/^user=([^ ]+).*/\1/p')}"
: "${HF_USER:?could not determine HF username; set HF_USER}"
NAME="${SRC%%[:@]*}"; [[ "$NAME" == */* ]] || NAME="library/$NAME"
DIGEST="${SRC#*@}"

code=$(curl -s -o /dev/null -w "%{http_code}" -H "Authorization: Bearer $HF_TOKEN" \
  "https://huggingface.co/api/containers/$REPO")
if [[ "$code" == 404 ]]; then
  curl -sf -X POST "https://huggingface.co/api/containers/$REPO" -H "Authorization: Bearer $HF_TOKEN" \
    -H "Content-Type: application/json" -d '{"private": false}' >/dev/null
  echo "Created public container repo $REPO"
fi

secrets=$(mktemp); trap 'rm -f "$secrets"' EXIT; chmod 600 "$secrets"
printf 'HF_TOKEN=%s\n' "$HF_TOKEN" > "$secrets"
hf jobs run --detach --flavor cpu-basic --timeout 30m --namespace "$NS" --name "harbor-base-root-${TAG//./-}" \
  --label harbor-image-build=base-root --secrets-file "$secrets" \
  -e "HF_USER=$HF_USER" -e "SRC_NAME=$NAME" -e "DIGEST=$DIGEST" -e "DEST=$DEST" \
  gcr.io/go-containerregistry/crane:debug -- /busybox/sh -c '
    set -e
    printf "%s" "$HF_TOKEN" | crane auth login cr.hf.co -u "$HF_USER" --password-stdin
    unset HF_TOKEN
    crane mutate --platform linux/amd64 --user root "mirror.gcr.io/$SRC_NAME@$DIGEST" -t "$DEST" \
      || crane mutate --platform linux/amd64 --user root "index.docker.io/$SRC_NAME@$DIGEST" -t "$DEST"
    echo "PUSHED $DEST @ $(crane digest "$DEST")"
    crane config "$DEST"'
