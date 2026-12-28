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

## Live controls for new controller jobs

The four-source consolidated controller (see PLAN.md) is staged with this repository's
`scripts/consolidate_queue.py` from a checkout at the merged revision, so its
`CONTROLLER_FILES` carry `gpu_queue.py`, `consolidate_queue.py` and `live_queue.py`, and its
env carries `QUEUE_CONTROL_VERSION=1`. CPU API specs (cpu-basic, cpu-upgrade) are accepted in
the merge, and Puli side controllers (`queue-suites` puli-*) do not count as controllers.
Merging code leaves running controllers and workers unchanged. At the next planned
controller start, use a fresh build for submit or the existing staged handoff procedure.
A standby checks the manifest in its dry run and never acknowledges a revision.
Keep the original worker jobs running during handoff.

The private dataset `OpenEvals/eval-queue-control` must contain a valid `stop.json`.
Use `python scripts/stop_list.py show` to check it. Only for a new dataset, use
`python scripts/stop_list.py init` to seed an empty file. Restore a lost list from
dataset history. A missing, malformed or unreadable list pauses new launches until
the controller can read it. Existing workers continue.
While paused, the controller logs `PAUSED: stop list unreadable since <UTC time>: <error>`
every cycle (and `PAUSED: live queue file ...` for an unusable `queues/<channel>.json`).
Verify 1.3 warns when a pause has lasted more than 10 minutes, or when the controller
has not logged `QUEUE_ACK <job> <revision>` for the dataset's current revision.

### Stop or release work

```bash
python scripts/stop_list.py add --row ROW --reason "requested pause"
python scripts/stop_list.py wait --timeout 180
python scripts/stop_list.py cancel --row ROW --dry-run
python scripts/stop_list.py remove --row ROW
```

Adding an entry suppresses launches, retries and automatic reruns. Cancellation is a
separate, explicit operation. A real cancel waits for the sole active controller to
log the current revision, then rechecks ownership and revision before cancelling
each worker. Older controllers cannot acknowledge and the command will time out.
The log acknowledgement means the controller has loaded the revision. An earlier
submission may still be propagating through Jobs. Recheck with the dry run.
Keep permanent drops in the suite definitions at the next rebuild.

### Priorities and new jobs

The mutable file is `queues/<channel>.json` at the same dataset revision as the
stop list. By default the channel is the controller job ID and the controller exits
when the queue drains. For a persistent queue, set a unique `QUEUE_CHANNEL` before
submit or stage. This keeps the CPU controller polling while idle until its job
timeout. Reuse the same channel, public key and original worker revisions for recovery.
A fresh channel starts without additions or priority overrides. Stop entries apply
across channels. The external monitor (OpenEvals/eval-jobs-monitor) still reads the embedded QUEUE_B64
manifest: it does not show stop entries, priority overrides or additions. Use the
repository verification checks (`python -m scripts.verify`) to include live changes.

```bash
python scripts/queue_control.py priority CONTROLLER_ID SUITE__KEY high
python scripts/stop_list.py wait
```

Use `normal` to demote or `reset` to restore the spec's priority. Priority changes
preserve deferred status and GPU limits. They never preempt running work.

**Status (2026-12-28): signed additions are OFF.** No signing key is provisioned: there is
no durable, private place for one yet (operator sessions are ephemeral), so controllers
are staged without `QUEUE_PUBLIC_KEY` and reject every `add` entry. Until a key has a
durable home, ADD work through a rebuild and a staged handoff. Priority changes need no
key and work now; stop entries need no key either.

To enable additions later, provision an Ed25519 signing key outside the checkout. For
example, run the following once on a trusted operator machine with OpenSSL 3.

```bash
umask 077
openssl genpkey -algorithm ED25519 -out "$HOME/queue-signing.pem"
export QUEUE_PUBLIC_KEY=$(openssl pkey -in "$HOME/queue-signing.pem" -pubout -outform DER | tail -c 32 | od -An -tx1 | tr -d ' \n')
```

Pass only the 64-character hex public key through `QUEUE_PUBLIC_KEY` at submit or stage.
Keep the private key local. Signing authorizes a worker command that will receive
HF_TOKEN. Inspect the spec and only sign trusted builds from reviewed code.

```bash
python scripts/gpu_queue.py build SUITE ROW
python scripts/queue_control.py append CONTROLLER_ID queue/SUITE.json \
  --key SUITE__KEY --signing-key "$HOME/queue-signing.pem"
python scripts/stop_list.py wait
```

Repeat `--key` to add several jobs atomically. Build at a GIT_REF present in the
controller's base manifest. The controller supplies the pinned archive, checks
the channel-bound signature and rejects duplicate keys, result names, invalid
hardware and unsupported destinations. Additions support capped GPUs and cpu-basic
provider jobs. Check provider budgets and concurrency before signing an API job.
The helper rejects specs marked off and does not release held API rows. A new code revision requires a handoff.
Use stop entries to withdraw work. Avoid editing the manifest by hand.
Both commands use parent-commit checks to preserve concurrent edits.

The default cycle sleeps 60 seconds after each pass (the consolidated controller is
staged with CYCLE=60). The controller rechecks controls before dispatch if the read is
at least 30 seconds old. These intervals
exclude API and planning time. Active GPU usage is checked every cycle and before
GPU launches. History is reconciled on startup, changes to the key set, uncertain
submissions and every 15 minutes. A disappearing active job is inspected by ID.
