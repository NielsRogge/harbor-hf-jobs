---
name: verify
description: "Read-only check that every GPU in our caps is busy with no idle eval jobs, that every running or queued eval is worth running by our rules, and that each job's setup (engine build, interleaved thinking, env, code) is right; use it before and after any queue change, on a schedule overnight, and before publishing to the Space."
user-invocable: true
---

# verify

Everything here only reads: it never cancels, launches, swaps a controller, uploads or publishes. When a check fails,
report it and decide the fix separately (AGENTS.md and PLAN.md say which fixes need the user). The rules, with their
PLAN.md sources, are in `.claude/skills/verify/RULES.md`; their constants are in `scripts/verify/rules.py`.

1. Set up, from the repo root (never print the token):
   ```
   git fetch -q origin
   export HF_TOKEN=$(python -c "from huggingface_hub import get_token; print(get_token())")
   ```
   Run Python from an env with `huggingface_hub` >= 1.0 and `pyyaml`. Prefix commands with `env -u TRACES_REPO` if the
   shell exports an old one.

2. Run all checks (about 6 min: it reads every running eval's log and probes each model server's `/metrics` or `/health`):
   ```
   python -m scripts.verify --json /tmp/verify.json
   ```
   Sections: **1 GPUs busy** (1.1 caps exactly full, 1.2 flavors, 1.3 one consolidated controller with its 4 sources (+ at most one diagnostic pb-* dry source), its QUEUE_ACK and no long PAUSED,
   1.4 queue depth >= 8 h, 1.5 idle jobs, 1.6 24 h timeouts have a fix, 1.7 orphaned sandboxes, 1.8 busy-slot share and
   fermion `/health`); **2 Worth running** (2.1 low-score rules, 2.2 repeats/AutomationBench only for the live top 30,
   2.3 TB 4.1 only at TB 2.1 >= 20%, 2.4 OFF_KEYS, the stop list and licence holds, 2.5 Pi for AutomationBench and N_CONCURRENT,
   2.6 tok/s per request, 2.7 GPU-hours per row, 2.8 queue order); **3 Setup** (3.1 reasoning-history preflight keep,
   3.2 engine/build per row, 3.3 sampling, 3.4 env, TRACES_REPO private, GIT_REF pushed, 3.5 code markers at each
   GIT_REF, 3.6 archive budget, 3.7 log health, 3.10 reasoning effort at the model's top level). Exit status 1 means at
   least one FAIL.
   Quick pass without logs or probes: `python -m scripts.verify --no-logs --no-probe --only gpus,worth`.

3. For each WARN/FAIL, look before you act:
   - 1.5 IDLE: read the job's log tail (`hf jobs logs <id> --namespace huggingface | tail -50`) and confirm the rule
     (dead server, or 0 busy for 45+ min with every trial past its agent limit + 30 min, or all done and not uploading).
     A finished job retrying its upload is never idle.
   - 1.4 short queue: queue an approved filler (listed in the output) right away; don't ask.
   - 2.1 / 2.2 / 2.4 FAIL on a pending spec: defer or drop it in `scripts/queue_suites.py` before it launches.
   - To take work off NOW (no rebuild, no swap), use the stop list: the controller re-reads it every cycle (~1 min) and
     never launches or relaunches a matching spec:
     ```
     python scripts/stop_list.py add --row X --reason "user 12-28 HH:MM: ..."   # or --key <suite>__<key>, --suite, --prefix
     python scripts/stop_list.py wait                  # returns once the controller logged QUEUE_ACK for this revision
     python scripts/stop_list.py cancel --row X        # then cancel its running jobs (--dry-run first; lists sandboxes)
     python scripts/stop_list.py show | remove --row X
     python scripts/queue_control.py priority <CONTROLLER_ID> <suite>__<key> high|normal|reset   # no key needed
     ```
     If the list is unreadable the controller launches nothing and logs `PAUSED: ...` every cycle; 1.3 WARNs after
     10 min, or when no `QUEUE_ACK` matches the dataset's current revision. Signed additions are off (no signing key yet).
     It lives in the private dataset OpenEvals/eval-queue-control (stop.json). Rebuilds are only needed to ADD work. At the
     next rebuild, fold every entry into OFF_KEYS / OFF_QUEUE in `scripts/queue_suites.py` and remove it from the stop list.
     Verify reads it too: stopped pending specs count as OFF (2.2, 2.8 ignore them), and 2.4 FAILs a running job launched
     after its entry was added.
   - 3.2 / 3.5 FAIL: the job runs the wrong build or code; a relaunch is a decision for the caller.

4. New engine or model row, before queueing it:
   ```
   python scripts/check_template.py --row <row-key>
   ```
   It must exit 0. Then the probe from RULES.md (8 TB 2.1 tasks, tok/s at 1 and 4 in flight).

5. Loops of identical tool calls, when 3.7 or a score looks off (download the trial traces from the private traces
   dataset first, read-only):
   ```
   python -m scripts.verify.loopscan DIR/*.jsonl
   ```
   Read a suspiciously high score's traces by hand too: a passing run should show real work, not a leaked answer.

6. Before any Space publish, with the files about to go up in DIR and the live sha they were built on in
   `DIR/PARENT_COMMIT`:
   ```
   python -m scripts.verify --only setup --publish-dir DIR
   NODE_PATH=$(npm root -g) node scripts/verify/page_check.js https://openevals-local-llm-leaderboard.static.hf.space/ '<regex of the new models>' /tmp/shots
   ```
   The first runs `scripts/space_memory_check.py`, checks GigaChat's hand-set unscored_tasks and that cost/token fields
   were merged, not dropped. The second hovers each new model's chart marks in light, dark and iPhone views and checks
   that "Download image" PNGs carry no description text. Run it again after the upload, against the live page.

7. Report: list each command you ran and what it showed; give PASS/WARN/FAIL per check id with the evidence line(s)
   for anything not PASS; if a command did not run, give its error. Never put AutomationBench scores in the report
   (they stay private until the user says so).
