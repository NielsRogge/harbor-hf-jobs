#!/usr/bin/env bash
# MODE=modal-selftest [TASKS=<one task>] scripts/launch_job.sh: harbor_hf.modal_selftest in a Job.
set -euo pipefail
TASK="${TASKS:-frame-extension-method}"
python3 -c "
from huggingface_hub import snapshot_download
from harbor_hf import benchmark
p = benchmark.load('ple')
snapshot_download(p.source['repo'], repo_type='dataset', revision=p.revision, local_dir='/app/jobs/sel',
                  allow_patterns=['tasks/$TASK/**'])"
exec python3 -m harbor_hf.modal_selftest /app/jobs/sel/tasks "$TASK"
