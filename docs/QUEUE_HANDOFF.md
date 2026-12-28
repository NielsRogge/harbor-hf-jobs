# Consolidating HF Jobs GPU queues

The scheduler runs on CPU. Evaluation jobs are independent and continue running when a scheduler stops.
The monitor reads the full queue from `QUEUE_B64`. Each evaluation retains its original queue label,
job name, tasks, private trace destination, hardware and code revision.

## Handoff

1. List live controllers with `hf jobs ps --namespace huggingface --limit 0` and check their
   `gpu-queue-controller=1` labels. Only the CPU controllers belong in the handoff.
2. Run `python scripts/consolidate_queue.py stage ID1 ID2 ID3` from the committed checkout.
   Pass every active source ID in order of precedence within each priority class.
   The script checks IDs, labels, caps, unique run names and queue keys. It prints the
   standby ID, entry count and digest. The new job retrieves the original worker
   archives from HF Jobs metadata to stay within the request size limit.
3. Check `hf jobs logs huggingface/STANDBY_ID` for `READY` with that count and digest.
   Until retirement, the monitor can list both manifests. The standby only runs a dry cycle.
   If verification fails leave the sources running and retire only the failed standby.
4. Record live worker IDs. Recheck that the standby and the original controllers are
   the only controllers active. Cancel **only** the original CPU scheduler IDs with
   `hf jobs cancel huggingface/SOURCE_ID`. Never cancel workers or sandboxes.
5. The replacement waits for terminal source states, reads capacity cancellations from
   their logs and refreshes benchmark histories. Confirm one controller, unchanged running
   worker IDs (allow natural completions), no duplicate live keys, and an accounting total
   of live + pending + ended equal to the original count. Jobs launched during the standby
   interval count through their existing queue labels.

The scheduler checks all running and scheduling jobs for capacity, including unrelated
jobs and multi-GPU flavors, but not jobs labelled `project=farm`. It gives priority work first choice and defers low-scoring rows.
There is no atomic GPU reservation against unrelated submitters. Never run another manual
dispatcher alongside it.

## Automatic reruns of crashed tasks

Off by default; docs/infra_failures_grading.md has the rules. The setting belongs to the controller, so it changes only at a
handoff:

1. Preview, launching nothing: `python scripts/gpu_queue.py reruns CONTROLLER_ID` (or suite names) lists the rerun jobs
   that would start now and the jobs held for a person.
2. Do the handoff above with `AUTO_RERUN=1 python scripts/consolidate_queue.py stage ID1 ID2 ID3`, from a commit that has
   `scripts/auto_rerun.py`. The dry cycle before `READY` counts reruns too, so its totals can exceed the entry count.
   `AUTO_RERUN=1 python scripts/gpu_queue.py submit SUITE...` works the same way.
3. To turn it off, hand off again without `AUTO_RERUN`. Running rerun jobs finish; no new ones start.

Paid API rows and rows off or held (OFF_KEYS, PRUNED_1228_ROWS, TIED_1228_ROWS, RQ_1228, breadchonk, HOLD_ROWS) are never rerun; stage and submit
send that list as `AUTO_RERUN_SKIP`. A rerun job's queue label is the original's plus `-auto<n>`. It is not in `QUEUE_B64`, so it is extra to the manifest's count.
With `recover`, pass `AUTO_RERUN=1` again.

## Recovery

Record the **original** IDs in the standby's `SOURCES` field. Keep those source jobs and
their logs available. After a timeout (72 hours) or failure, verify no controller remains
active, then use `python scripts/consolidate_queue.py recover ID1 ID2 ID3` with those same
original IDs. Check the original digest and counts. Recovery uses the same queue keys and
reconciles attempts from HF Jobs. It requires the source metadata and logs to remain readable.
A combined job has no single worker archive and cannot itself replace the original IDs.
