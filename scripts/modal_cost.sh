#!/usr/bin/env bash
# MODE=modal-cost RUN="<job name> [<job name>...]" scripts/launch_job.sh: Modal sandbox cost per run.
set -euo pipefail
: "${RUN:?RUN=<job name(s)>}"
exec python3 -m harbor_hf.modal_cost $RUN ${MODAL_COST_SINCE:+--since "$MODAL_COST_SINCE"}
