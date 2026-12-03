#!/usr/bin/env bash
# Scan every submission in the LHTB leaderboard dataset for benchmark-answer lookups
# (harbor_hf/lhtb_contamination.py). Meant to run inside an HF Job: MODE=lhtb-audit scripts/launch_job.sh.
# Downloads only scores.json, result.json and agent logs (no terminal recordings, ~2 GB), and
# uploads the report to $TRACES_REPO under audits/ (new files only).
set -euo pipefail
LB_REPO="${LB_REPO:-IntelligenceLab/LHTB-leaderboard}"
TRACES_REPO="${TRACES_REPO:-huggingface/lhtb-harbor-traces}"
OUT="audits/lhtb-leaderboard-contamination-$(date -u +%Y%m%d-%H%M%S)"
DATA=/app/jobs/lb
mkdir -p "$DATA" /app/jobs/out
REV=$(python3 -c "from huggingface_hub import HfApi; print(HfApi().dataset_info('$LB_REPO').sha)")
echo "Downloading $LB_REPO @ $REV"
hf download "$LB_REPO" --repo-type dataset --revision "$REV" --local-dir "$DATA" \
  --include "*scores.json" "*result.json" "*/agent/*" --exclude "*.cast" "*.pane" >/dev/null
echo "Trials with agent logs: $(find "$DATA" -name result.json | wc -l)"
python3 -m harbor_hf.lhtb_contamination "$DATA/submissions" \
  --json /app/jobs/out/report.json --md /app/jobs/out/report.md
echo "$LB_REPO@$REV" > /app/jobs/out/source.txt
hf upload "$TRACES_REPO" /app/jobs/out "$OUT" --repo-type dataset \
  --commit-message "LHTB leaderboard contamination scan ($LB_REPO@${REV:0:7})"
echo "Report: $TRACES_REPO/$OUT"
