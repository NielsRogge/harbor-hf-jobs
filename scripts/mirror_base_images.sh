#!/usr/bin/env bash
# Copy the PLE base images (digest-pinned linux/amd64 manifests; read from mirror.gcr.io,
# Google's Docker Hub mirror, falling back to Docker Hub, which rate-limits Jobs egress) into the public
# HF container repo OpenEvals/harbor-base-python with crane in an HF Job. crane copies the
# manifest bytes unchanged, so cr.hf.co/huggingface/harbor-base-python@<digest> is the same
# image as python@<digest>, and the prebuilt task images (built on those digests) apply on it
# exactly. Point HF_JOBS_BASE_IMAGES (harbor_hf/benchmarks/ple.yaml) at the mirror afterwards.
#
# Usage: scripts/mirror_base_images.sh   (needs HF_TOKEN with push access to the repo;
#   the repo itself must exist and be public: Jobs can't pull private images)
set -euo pipefail
NS="${HF_JOBS_NAMESPACE:-huggingface}"
IMAGE_NS="${HF_IMAGE_NAMESPACE:-OpenEvals}"
MIRROR="cr.hf.co/${IMAGE_NS,,}/harbor-base-python"  # registry references are lowercase
HF_TOKEN="${HF_TOKEN:-$(cat "${HF_HOME:-$HOME/.cache/huggingface}/token")}"
HF_USER="${HF_USER:-$(HF_TOKEN=$HF_TOKEN hf auth whoami 2>/dev/null | sed -nE 's/^user=([^ ]+).*/\1/p')}"
: "${HF_USER:?could not determine HF username; set HF_USER}"
# space-separated tag=digest (Job env values keep one line); digest = linux/amd64 manifest of the Docker Hub image (resolved 2026-12-07)
COPIES="3.11-slim=sha256:807598ca5fc229ee3c3df79960185d05138befcd43ebc337d0a0ac3d19612285 3.12-slim=sha256:4a68d3169325c47e1bafbb86425220f03fbdff6f079a419e8d39407183288217 3.13-slim-trixie=sha256:e123d49d13f666b842ae2b925bf30703910481c67c89edc0a6b42e09d2b2168d 3.11-slim-d1e9ca7c=sha256:d1053354624536b044162aaab1e418bd000ea35184fb1ae098ab3166b1072e72"

secrets=$(mktemp); trap 'rm -f "$secrets"' EXIT; chmod 600 "$secrets"
printf 'HF_TOKEN=%s\n' "$HF_TOKEN" > "$secrets"
hf jobs run --detach --flavor cpu-basic --timeout 30m --namespace "$NS" --name mirror-harbor-base-python \
  --label harbor-image-build=base-mirror --secrets-file "$secrets" \
  -e "HF_USER=$HF_USER" -e "MIRROR=$MIRROR" -e "COPIES=$COPIES" \
  gcr.io/go-containerregistry/crane:debug -- /busybox/sh -c '
    set -e
    printf "%s" "$HF_TOKEN" | crane auth login cr.hf.co -u "$HF_USER" --password-stdin
    unset HF_TOKEN
    for c in $COPIES; do
      tag=${c%%=*}; digest=${c#*=}
      crane copy "mirror.gcr.io/library/python@$digest" "$MIRROR:$tag" \
        || crane copy "index.docker.io/library/python@$digest" "$MIRROR:$tag"
      got=$(crane digest "$MIRROR:$tag")
      [ "$got" = "$digest" ] || { echo "digest mismatch for $tag: $got"; exit 1; }
      echo "MIRRORED $MIRROR:$tag @ $got"
    done'
