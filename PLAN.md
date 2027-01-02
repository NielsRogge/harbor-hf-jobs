# Plan: a Local AI Intelligence Index

Goal: an intelligence index for **local models** (GGUF, EXL3, FP8/FP4 quants served without an API), published on the
[Local LLM Leaderboard](https://huggingface.co/spaces/OpenEvals/local-llm-leaderboard). Evals run on HF Jobs and are
monitored on [eval-jobs-monitor](https://huggingface.co/spaces/OpenEvals/eval-jobs-monitor).

- **Rules** (what is shown, hidden, ranked, queued; index definitions; licences; caps): [docs/LEADERBOARD_RULES.md](docs/LEADERBOARD_RULES.md).
  Change them only with the user's approval, in the same PR as the code.
- **History**: all notes up to 2027-01-01 ~03:38 UTC are in [docs/plan_archive/](docs/plan_archive/), verbatim:
  [part 1](docs/plan_archive/PLAN_2026-12_part1.md) (up to 2026-12-28 ~13:00 UTC),
  [part 2](docs/plan_archive/PLAN_2026-12_part2.md) (to 2026-12-30 ~05:30 UTC) and
  [part 3](docs/plan_archive/PLAN_2026-12_part3.md) (to 2027-01-01 ~03:38 UTC, with the old, longer "Current state").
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

## Current state (as of 2027-01-01 ~13:20 UTC)

- **Controller**: **6b37a6aa96fdc27e8a66271e** (since 2027-01-01 13:14; `scripts/gpu_queue.py`, labels `gpu-queue-controller=1`,
  `queue-suites=consolidated`; 60 s cycle; main's code at 9d70c92, the PR #474 merge). Four sources: 6b2be735 (peg/ac2), the main
  dry 6b37a668, 6b2c399f (ora-puli), 6b2d55f0 (puli15 TB 2.1). Check with `hf jobs ps --namespace huggingface --limit 0`.
- **Newest swap script**: the last one recorded here is `$S/swap_kfx_1231_run.sh` (S = the orchestrator's scratchpad). Two swaps
  since (2027-01-01 08:25 and 13:14) did not record theirs: use the one behind 6b37a6aa and **put its name here**. Build the next
  swap on copies of it with every check kept ([docs/QUEUE_HANDOFF.md](docs/QUEUE_HANDOFF.md)).
- **Live controls** (OpenEvals/eval-queue-control, `scripts/stop_list.py`, rev 48c5da64): three stop entries,
  `rep2cov3-tb41-pi__nanb43-bf16v`, `rep3cov3-tb41-pi__dsf-q2kxl-max` (on hold, see To do) and `rep3apiink-tb41-pi__api-inkling`
  (cancelled by the user, not to be relaunched). Priority overrides: `scripts/queue_control.py priority ...`. Signed additions stay off (no
  signing key): adding work means a rebuild and a swap.
- **Index**: **v0.3 is live** (since 2026-12-31): (DeepSWE + TB 2.1 + AutomationBench) / 3; 31 ranked rows, built at
  AutomationBench revision **3bf9d618** (Space 7ccfd0d8). Rebuild as in [docs/INDEX_V03_SWITCH.md](docs/INDEX_V03_SWITCH.md), steps 2-6.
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

- **DeepSeek UD-Q2_K_XL (max) TB 4.1 attempt 3 is on hold** (`rep3cov3-tb41-pi__dsf-q2kxl-max`; notes of 2027-01-01 ~13:42 and
  ~14:05) until the controller runs code with the thread stack shim of `scripts/serve_llama.sh`: then remove the stop entry. Jobs on
  older code can still hit the crash.
- **Stop list**: the entry `rep2cov3-tb41-pi__nanb43-bf16v` is in `OFF_KEYS` and out of the live queue, so it can be removed.
- **Stale result file**: `results/rep3-deepswe-pi-qwen4ud35-iq3s-1.json` lacks vulture-persistent-analysis-cache (0.0 in the run
  archive), which lifts that row's index by about 0.05.

## Who does what

- **The orchestrator session** owns this plan, the queue and controller, every GPU launch, scoring, the index and the Space.
  Helpers it starts work on one concern each, on a `claude/<name>` branch with a PR into `main`.
- **Scheduled checks** (helpers): a full check every 3 hours at :38 (00:38, 03:38, ... UTC) and a verify run in between. Each
  runs the `verify` skill, defers low scores, fixes what it may (fix suites, swaps) and publishes the Space when new data is in
  (from the live files at the current head, with `parent_commit`). They read "Current state", "To do" and the notes first, update
  those sections if something in them changed, and report the rest in chat, not here.
- Other sessions (e.g. Terminal-Bench Science) launch within the same caps; count their GPUs.

## Open decisions waiting for the user

- **MLX on the boards** (`mlx-qwen4-oq4h`, off every board): TB 2.1 is complete; the index also needs its DeepSWE (113 tasks)
  and AutomationBench, each in a Mac booking ([docs/MLX.md](docs/MLX.md)). The keep rule would probably hide the row (35.2 GB,
  against 24.5 GB for the smallest kept Qwen4) unless the user makes an exception.
- Decided 2026-12-31 ~08:15 / ~08:20: **index v0.3 launched** (user: "Launch v0.3 now, hide Gemma IQ3_XXS, cancel the job";
  "Hide the old Ora row and drop NemoChonk Q4"). Sabi-Noema Q8_0 stays at 2 AutomationBench attempts until its attempt 3 is
  300/300.
- **Keep-rule flags**: rows the keep rule would drop but kept as exceptions (dsf-q2kxl-max, muse15meta-nvfp4, the three
  qwen4ud35 rows, hy41acu-adq5q4, puli15; note 2026-12-30 ~15:10). Any further drop is the user's call.
- Decided 2026-12-31 ~22:30 (user: "Keep both keep-rule rows"): **muse15ora-2p5v2 and muse15ac-gsqiq2xxss stay**; neither is
  dropped. Both are in `keep_rule.EXCEPTIONS`.
- Decided 2026-12-31 ~22:30 (user: "stop the Gemma QAT DeepSWE run"): gemma426qat-q4kxl's DeepSWE attempt 1 is stopped (genuine
  model weakness: stale-edit loops; the user waived the small-model exemption for this run). Its TB 2.1, AutomationBench and TB 4.1
  continue; its DeepSWE attempts 2-3 stay deferred.
- **Qwen4 (API, xhigh) TB 4.1 attempt-1 fix**: 4 trials lost to sandbox OOM (45 scored, 1 still running: best case 46/50 < 48); the
  approved ~$0.30 fix covered 3 tasks; a 4-5 task fix (~$0.50-0.70) needs the orchestrator's OK.
- **AUTO_RERUN** (automatic reruns of crashed tasks, merged off in PR #235): turning it on is the user's call.
- **AutomationBench pass rates**: stay out of git and logs until the user says otherwise.
- Decided 2026-12-30 ~22:15: **TB 4.1 has 3 attempts for every row shown by default** (user: "Yes, queue it all"; rule in
  docs/LEADERBOARD_RULES.md section 1, PR #389). Rows deferred by the low-score rule stay excluded.
- Decided 2027-01-01 ~14:05 (user: "Just set a score of 0 for those small models, no point in running them on the entire DeepSWE
  if you think they'll end up with 0"; ~14:10: "Do the same for Bonsai 2.5 if it's at 0%"): **minicpm5-q4km, sparkx26-q4km and
  ling3t-q6k's DeepSWE is stopped and scored 0 for the tasks left** (docs/LEADERBOARD_RULES.md section 8). Their DeepSWE keys
  are on the stop list for good (ACK fdf75d78) and in OFF_KEYS; the running attempt-1 parts were cancelled ~14:20. Bonsai 2.5
  (bonsai25-q20) had 26 of 112 passed, so it continues.
- Decided 2027-01-01 ~16:40 (user: "yes, set Dory 2's DeepSWE to 0 too"): **dory2-4b-bf16-loop4's DeepSWE is stopped and scored 0
  for the tasks left**, as the three rows above (0 of 47 graded passed). Its 12 DeepSWE keys (dory / rep2cov3 / rep3cov3, parts
  1-4) are on the stop list for good (ACK 5dd9e378) and in OFF_KEYS; its 8 running attempt-1 and attempt-2 parts were cancelled
  ~17:25. Its TB 2.1, AutomationBench and TB 4.1 continue.
- Decided 2027-01-01 (user: "keep both NemoChonk rows"): **nemoexl3-2p12 and nemogsq-iq2xxs-max stay**, though tied at almost the
  same size. Both are in `keep_rule.EXCEPTIONS`.
- **Omniscience in the index**: the user may include it ("potentially include it in the index", 2027-01-01 ~11:30); not decided. Its
  runs (om-qwen4, om-index, om-index2) are diagnostic and off every board.

## Notes (newest last)

### 2026-12-31 ~17:10 UTC: PLAN.md is no longer a diary

User, on "why do we write every change to PLAN.md, doesnt the commit history already tell us that?": approved the rules under "How
to write here" and moving the older notes to the archive.

### 2027-01-01 ~11:30 UTC: launch order and Omniscience runs (PR #471)

User: "Cascade 3, Dory 2 and Qwen4 Ora 3.5bpw. Are all higher priority than Ornith 1.5, Bonsai 2.5, MiniCPM5, SparkX 26 and Ling3T."
and "I think we can evaluate all top ranked models on Omniscience and potentially include it in the index."

### 2027-01-01 ~12:15 UTC: paid Inkling API run, TB 4.1 attempt 3 (PR #474)

User: "run Inkling attempt 3 only"; spend cap $60. Launched by hand as a CPU job (6b379d05), not by the controller.
Cancelled ~14:12 (user: "Yes cancel it") under the later-attempt low-score rule: 1 of 29 solved. Don't relaunch it.

### 2027-01-01 ~13:42 UTC: DeepSeek UD-Q2_K_XL TB 4.1 attempt 3 cancelled, crash loop

User: "yes cancel the DeepSeek job if it's still crashing". Job 6b371fd6 (h200x2, llama.cpp b13119) and its 4 sandboxes cancelled at
11 of 50 scored; not to be relaunched until the cause is found.
- llama-server ran ~9.9 h, then segfaulted (exit 139) at 13:33:44, just after a slot finished a 64k-token turn, and 6 more times,
  about once a minute, until 13:39:52. Five of those six came right after the restarted server took its first request (task 0, empty
  slot); the other logged no request. No assert or CUDA error in the log.
- Likely, not proven: one retried request that crashes the server each time (Pi resends for ~6 min). Attempts 1 and 2 of the same row
  and image tag had no restart (33 and 31 scored). Earlier b13119 segfaults (archive part 1, 2026-12-28) recovered after a restart.
- The in-flight conversations were not saved (live sync uploads finished trials only), so they can't be replayed.

### 2027-01-01 ~14:05 UTC: crash reproduced on CPU, llama.cpp tokenizer stack overflow

CPU jobs with the same image (b13119) and this model's tokenizer, made-up text only, no GPU used:
- One unbroken run of letters, spaces, newlines or "=" in a request overflows the 10 MB thread stack (endless `std::regex` recursion,
  exit 139): 30,000 characters pass, 35,000 crash. Digits, base64 and prose up to 1,000,000 pass. Known upstream for another
  tokenizer: ggml-org/llama.cpp#22128.
- A real llama-server set to DeepSeek's pre-tokenizer (`joyai-llm`) dies the same way; with 512 MB thread stacks it takes 1,000,000.
- Not proven for job 6b371fd6 itself: its requests are gone. The longest such run in 75 saved traces of this row is 7,812.

### 2027-01-01 ~14:45 UTC: TB 4.1 board whiskers are run-to-run (user)

User: "yes, switch to run-to-run intervals for TB 4.1". `scripts/build_tb_json.py` now writes v0.3's run-to-run interval
(pooled over TB 4.1 rows with 2+ complete attempts; 1-attempt rows use k = 1, as in the index) and keeps the task-sampling one
in `tb41_task_ci_*`. The page text needs `python3 scripts/space_tb41_run_ci.py patch index.html methodology.html` applied
once at a publish (idempotent). Rule: docs/LEADERBOARD_RULES.md section 1.

### 2027-01-01 ~15:05 UTC: TB 4.1 of the top 10 ahead, Hy4.1 GSQ last (user)

User: "yes, move Hy4.1 GSQ last and reorder TB 4.1". After the live high set, the fixes, the ranked rows' repeats (dsf-iq1s-max,
muse15ora-2p5v2 / -1p9or, nemoexl3-*) and the Qwen4 NVFP4 provisional rerun: TB 4.1 of the 10 best-ranked local rows of the live
index (`queue_suites.TOP10_0101_ROWS`, read 15:10), then the repeats of the lower rows (`LOW_0101_ROWS`), then the other TB 4.1,
then the whole Hy4.1-flash GSQ-RCO tier (new1229, cov3gsq and its TB 4.1). Tiers in `rules.QUEUE_ORDER` and
docs/LEADERBOARD_RULES.md; the swap submits `<suite>@top10` / `@low` / `@gsq` views (`gpu_queue.view_queues`). The top-10 list is
fixed as read; change it only with the user.

### 2027-01-01 ~15:50 UTC: TB 4.1 output cap 128k per call (user)

User: "ok, raise the output cap to 128k" (after 21 of 147 DSF FP8 API "max" trials ended on 4 length-cut replies at 32,768).
Keep the setup simple: Pi, 1x time limits, 50 tasks, same concurrency; only the per-call cap goes to 131,072, for TB 4.1
runs launched from now on (API and local). No reruns of finished runs and no change to DeepSWE, TB 2.1 or AutomationBench
unless the user decides so. Pending TB 4.1 specs pick it up at the next controller swap. Rule: docs/LEADERBOARD_RULES.md section 1.

### 2027-01-01 ~16:15 UTC: TB 4.1 capped-trial reruns at 128k (user)

User: "I would only do capped-run reruns on Terminal-Bench 4.1 (skip GLM-5.4), no need to do it for DeepSWE and Terminal-Bench
2.1". Each TB 4.1 trial of a 32k run that ended on the output cap, for the (attempt, task) the board counts, reruns once at
131,072: DeepSeek-V4.1-Flash FP8 API max (21, paid, $40 cap, CPU jobs launched by hand), Qwen4 UD3.5 IQ2_XS (21),
DeepSeek-V4.1-Flash UD-IQ1_S high (6) and GSQ-RCO IQ1_M high (14). Not GLM-5.4, no other row, no DeepSWE / TB 2.1. Suites
capfix-tb41-a<n> / capfix-tb41-api-a<n> (`scripts/queue_suites.py` CAPFIX_TB41_TASKS); a graded rerun replaces its capped trial
in the same attempt, an ungraded one leaves the original 0. Rule: docs/LEADERBOARD_RULES.md section 1.
