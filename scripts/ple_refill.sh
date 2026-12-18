#!/usr/bin/env bash
# Launch queued scripts/ple_quants.sh runs as H200s free up, never going above H200_CAP GPUs across
# every running or scheduled job in the namespace, other sessions' included (AGENTS.md). `hf jobs ps`
# lists only 100 jobs by default, so --limit 0: sandbox jobs would otherwise hide the GPU ones. Each label in QUEUE_FILE (one per line,
# in launch order) is launched once; launched labels are appended to "$QUEUE_FILE.done".
#   QUEUE_FILE=queue.txt scripts/ple_refill.sh        # one pass: launch what fits now
# Needs the same env as scripts/ple_quants.sh. GPUs per run: 2 (split runs), 1 for kind "one"; with
# a single GPU free, the next split run goes out as one job (GPU_JOBS=1, all 29 tasks).
set -euo pipefail
cd "$(dirname "$0")/.."
: "${QUEUE_FILE:?}" "${HF_JOBS_NAMESPACE:?}"
CAP="${H200_CAP:-50}"
touch "$QUEUE_FILE.done"
used() {
  hf jobs ps --namespace "$HF_JOBS_NAMESPACE" --limit 0 --format json | python3 -c '
import json, sys
d = json.load(sys.stdin)
print(sum((int(j["flavor"].split("x")[1]) if "x" in j["flavor"] else 1) for j in d
          if str(j.get("status")).upper() in ("RUNNING", "SCHEDULING") and j.get("flavor", "").startswith("h200")))'
}
while read -r label; do
  [[ -z "$label" ]] && continue
  grep -qx "$label" "$QUEUE_FILE.done" && continue
  kind=$(grep -oE "\"$label\\|[a-z-]+\\|" scripts/ple_quants.sh | cut -d'|' -f2)
  [[ -n "$kind" ]] || { echo "unknown label $label"; continue; }
  need=2; [[ "$kind" == one ]] && need=1
  u=$(used)
  gj=2
  if (( u + need > CAP )); then
    # One GPU left: run a split run as a single job (all 29 tasks) rather than leave it idle.
    if (( need == 2 && u + 1 <= CAP )); then gj=1; else
      echo "REFILL wait: $u/$CAP H200 in use, next $label needs $need"; break; fi
  fi
  echo "REFILL launching $label ($u/$CAP in use, GPU_JOBS=$gj)"
  GPU_JOBS=$gj scripts/ple_quants.sh "$label" 2>&1 | awk -v l="$label" '/^==/{p=$4} /huggingface\//{if(!s[$0]++) print "REFILL", l, p, $0}'
  echo "$label" >> "$QUEUE_FILE.done"
done < "$QUEUE_FILE"
