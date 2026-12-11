#!/usr/bin/env bash
# Copy container images between cr.hf.co namespaces with crane in an HF Job (e.g. from
# huggingface to OpenEvals). crane copies manifests and layers unchanged, so each copy has the
# source's digest (checked). Additive: the source repos are left as they are. The target repos
# must exist (create them with the right visibility first: images with task data stay private).
#
# Usage: scripts/copy_images.sh <src_ns> <dst_ns> <repo:tag> [<repo:tag> ...]
#   needs HF_TOKEN with read access to <src_ns> and write access to <dst_ns>
#   HF_JOBS_NAMESPACE  namespace that runs and pays for the job (default: huggingface)
set -euo pipefail
# Image references must be lowercase: cr.hf.co serves the OpenEvals org as cr.hf.co/openevals/...
SRC="$(tr '[:upper:]' '[:lower:]' <<<"${1:?usage: copy_images.sh <src_ns> <dst_ns> <repo:tag>...}")"
DST="$(tr '[:upper:]' '[:lower:]' <<<"${2:?}")"; shift 2
[[ $# -gt 0 ]] || { echo "no images given"; exit 1; }
NS="${HF_JOBS_NAMESPACE:-huggingface}"
HF_TOKEN="${HF_TOKEN:-$(cat "${HF_HOME:-$HOME/.cache/huggingface}/token")}"
HF_USER="${HF_USER:-$(HF_TOKEN=$HF_TOKEN hf auth whoami 2>/dev/null | sed -nE 's/^user=([^ ]+).*/\1/p')}"
: "${HF_USER:?could not determine HF username; set HF_USER}"

secrets=$(mktemp); trap 'rm -f "$secrets"' EXIT; chmod 600 "$secrets"
printf 'HF_TOKEN=%s\n' "$HF_TOKEN" > "$secrets"
hf jobs run --detach --flavor cpu-upgrade --timeout 2h --namespace "$NS" --name "copy-images-$SRC-to-$DST" \
  --label harbor-image-build=copy --secrets-file "$secrets" \
  -e "HF_USER=$HF_USER" -e "SRC=$SRC" -e "DST=$DST" -e "IMAGES=$*" \
  gcr.io/go-containerregistry/crane:debug -- /busybox/sh -c '
    set -e
    printf "%s" "$HF_TOKEN" | crane auth login cr.hf.co -u "$HF_USER" --password-stdin
    unset HF_TOKEN
    fail=0
    for img in $IMAGES; do
      want=$(crane digest "cr.hf.co/$SRC/$img")
      if crane copy "cr.hf.co/$SRC/$img" "cr.hf.co/$DST/$img" && [ "$(crane digest "cr.hf.co/$DST/$img")" = "$want" ]; then
        echo "COPIED $img @ $want"
      else
        echo "FAILED $img"; fail=1
      fi
    done
    exit $fail'
