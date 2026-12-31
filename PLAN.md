# Plan: a Local AI Intelligence Index

Goal: an intelligence index for **local models** (GGUF, EXL3, FP8/FP4 quants served without an API), published on the
[Local LLM Leaderboard](https://huggingface.co/spaces/OpenEvals/local-llm-leaderboard). Evals run on HF Jobs and are
monitored on [eval-jobs-monitor](https://huggingface.co/spaces/OpenEvals/eval-jobs-monitor).

- **Rules** (what is shown, hidden, ranked, queued; index definitions; licences; caps): [docs/LEADERBOARD_RULES.md](docs/LEADERBOARD_RULES.md).
  Change them only with the user's approval, in the same PR as the code.
- **History**: all notes up to 2026-12-31 ~17:00 UTC are in [docs/plan_archive/](docs/plan_archive/), verbatim:
  [part 1](docs/plan_archive/PLAN_2026-12_part1.md) (up to 2026-12-28 ~13:00 UTC),
  [part 2](docs/plan_archive/PLAN_2026-12_part2.md) (to 2026-12-30 ~05:30 UTC) and
  [part 3](docs/plan_archive/PLAN_2026-12_part3.md) (to 2026-12-31 ~17:00 UTC, with the old, longer "Current state").
  Code comments that cite "PLAN.md <date>" point there.

## How to write here

This file holds only what git, the PRs and the Space's own history don't tell a new session (user, 2026-12-31).

- **Current state**: overwrite it, never append. Replace the old controller, swap script or data version; don't keep the lineage.
- **Notes**: add a dated note (`### YYYY-MM-DD HH:MM UTC <title>`, a few lines, newest last) only for
  - a decision by the user (what, when, in their words), or
  - an action outside the repo that a later session must know about and can't see elsewhere (e.g. a job launched by hand, a
    source kept alive on purpose, a probe result a later choice depends on).
- **Not here**: code changes (the PR and commit message), routine Space publishes (the Space's commit message: what changed, the
  PR, the AutomationBench revision if the index was rebuilt), and scheduled checks that found nothing to act on. No PR just to log one.
- Something left to do goes under "To do" or "Open decisions"; remove it once done.
- When the notes pass ~200 lines, move the older ones verbatim to `docs/plan_archive/`.

## Current state (as of 2026-12-31 ~17:00 UTC)

- **Controller**: **6b3670758ed4b5948fa0f224** (since 2026-12-31 15:10; `scripts/gpu_queue.py`, labels `gpu-queue-controller=1`,
  `queue-suites=consolidated`; 60 s cycle; main's code at d64d2e5). Five sources: the PerceptionBench dry source 6b3615db (first),
  6b2be735 (peg/ac2), the main dry 6b367047, 6b2c399f (ora-puli), 6b2d55f0 (puli15 TB 2.1). Check with
  `hf jobs ps --namespace huggingface --limit 0`.
- **Newest swap script**: `$S/swap_ngq_1231_run.sh` (runs `$S/swap_ngq_1231.sh`, built by `$S/ng1231/mkswap_ngq.py`; S = the
  orchestrator's scratchpad). Build the next swap on copies of it with every check kept
  ([docs/QUEUE_HANDOFF.md](docs/QUEUE_HANDOFF.md)). It pins main's code at d64d2e5; its guard allows only docs, tests and board
  builders past that commit.
- **Live controls** (OpenEvals/eval-queue-control, `scripts/stop_list.py`, rev 8f25284b): four stop entries. "row muse15-nvfp4" and
  "row muse15ac-iq2xxsrm" stay until the peg/ac2 source retires (it still has launchable specs for them). "row nemo-q4-gt-max" and
  "row muse15ora-2p5" are the user's drops of 2026-12-31 and have no pending specs left. Priority overrides:
  `scripts/queue_control.py priority ...`. Signed additions stay off (no signing key): adding work means a rebuild and a swap.
- **Index**: **v0.3 is live** (since 2026-12-31): (DeepSWE + TB 2.1 + AutomationBench) / 3; 27 ranked rows, built at
  AutomationBench revision **2a393049**. Rebuild as in [docs/INDEX_V03_SWITCH.md](docs/INDEX_V03_SWITCH.md), steps 2-6.
- **Publishing the Space**: from the live files at the current head, with `parent_commit`; `scripts/space_memory_check.py` and
  `page_check.js` before and after.
  - A new index.json: pin the AutomationBench revision with `--ab-revision`, restore GigaChat's hand-set `unscored_tasks`, and
    rebuild speed.json from it in the same commit.
  - When the new index promotes an effort twin, re-hide results.json and speed.json with the new index's keys
    (hidden.INDEX_LINKED): `scripts/build_speed_json.py <check>/new/speed.json --index <check>/new/index.json --cache
    <scratchpad>/spd/cache`.
- **Caps**: H200 <= 50 and RTX PRO 6000 <= 15 GPUs, both a ceiling and a target (AGENTS.md).
- **Paused / held**: PLE (user 2026-12-18); AUTO_RERUN off (user's call to turn on); paid API runs need the user's approval and a
  budget.

## To do

- **Next swap** may drop the pb dry source 6b3615db (its three jobs have ended); the checks then expect 4 sources.
- **muse15ora-1p9or** (Ora 1.9bpw-OR): publish once its TB 2.1 has >= 85/88 scored (job 6b3639d4, still running); DeepSWE and
  AutomationBench are complete.
- **MLX rows** (`mlx-muse15-4bit`, `mlx-qwen4-4bit`): experimental, off every board, waiting for the user's speed probe
  ([docs/MLX.md](docs/MLX.md)).

## Who does what

- **The orchestrator session** owns this plan, the queue and controller, every GPU launch, scoring, the index and the Space.
  Helpers it starts work on one concern each, on a `claude/<name>` branch with a PR into `main`.
- **Scheduled checks** (helpers): a full check every 3 hours at :38 (00:38, 03:38, ... UTC) and a verify run in between. Each
  runs the `verify` skill, defers low scores, fixes what it may (fix suites, swaps) and publishes the Space when new data is in
  (from the live files at the current head, with `parent_commit`). They read "Current state", "To do" and the notes first, update
  those sections if something in them changed, and report the rest in chat, not here.
- Other sessions (e.g. Terminal-Bench Science) launch within the same caps; count their GPUs.

## Open decisions waiting for the user

- Decided 2026-12-31 ~08:15 / ~08:20: **index v0.3 launched** (user: "Launch v0.3 now, hide Gemma IQ3_XXS, cancel the job";
  "Hide the old Ora row and drop NemoChonk Q4"). Sabi-Noema Q8_0 stays at 2 AutomationBench attempts until its attempt 3 is
  300/300.
- **Keep-rule flags**: rows the keep rule would drop but kept as exceptions (dsf-q2kxl-max, muse15meta-nvfp4, the three
  qwen4ud35 rows, hy41acu-adq5q4, puli15; note 2026-12-30 ~15:10). Any further drop is the user's call.
- **Qwen4 (API, xhigh) TB 4.1 attempt-1 fix**: 4 trials lost to sandbox OOM (45 scored, 1 still running: best case 46/50 < 48); the
  approved ~$0.30 fix covered 3 tasks; a 4-5 task fix (~$0.50-0.70) needs the orchestrator's OK.
- **AUTO_RERUN** (automatic reruns of crashed tasks, merged off in PR #235): turning it on is the user's call.
- **AutomationBench pass rates**: stay out of git and logs until the user says otherwise.
- Decided 2026-12-30 ~22:15: **TB 4.1 has 3 attempts for every row shown by default** (user: "Yes, queue it all"; rule in
  docs/LEADERBOARD_RULES.md section 1, PR #389). Rows deferred by the low-score rule stay excluded.

## Notes (newest last)

### 2026-12-31 ~17:10 UTC: PLAN.md is no longer a diary

User, on "why do we write every change to PLAN.md, doesnt the commit history already tell us that?": approved the rules under "How
to write here" and moving the older notes to the archive.
