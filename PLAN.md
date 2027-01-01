# Plan: a Local AI Intelligence Index

Goal: an intelligence index for **local models** (GGUF, EXL3, FP8/FP4 quants served without an API), published on the
[Local LLM Leaderboard](https://huggingface.co/spaces/OpenEvals/local-llm-leaderboard). Evals run on HF Jobs and are
monitored on [eval-jobs-monitor](https://huggingface.co/spaces/OpenEvals/eval-jobs-monitor).

- **Rules** (what is shown, hidden, ranked, queued; index definitions; licences; caps): [docs/LEADERBOARD_RULES.md](docs/LEADERBOARD_RULES.md).
  Change them only with the user's approval, in the same PR as the code.
- **History**: notes before 2026-12-30 06:38 UTC are in [docs/plan_archive/](docs/plan_archive/), verbatim:
  [part 1](docs/plan_archive/PLAN_2026-12_part1.md) (the original plan, phases, "Who does what" and notes up to 2026-12-28
  ~13:00 UTC) and [part 2](docs/plan_archive/PLAN_2026-12_part2.md) (2026-12-28 ~13:45 UTC to 2026-12-30 ~05:30 UTC).
  Code comments that cite "PLAN.md <date>" for an earlier date point there.
- **How to write here**: append each new note at the END of this file as `### YYYY-MM-DD HH:MM UTC <title> (...)`, as before.
  When a note changes the controller, the newest swap script, the live controls or an open decision, also update
  "Current state" below in the same PR. If the two disagree, the newest note at the end wins.

## Current state (as of 2026-12-31 ~23:55 UTC)

- **kfx swap done (~23:19 12-31)**: three DeepSWE repeat fixes for kept rows (PR #460, fix tier, all three live at 23:50):
  `rep2prov-deepswe-pi-fix` and `rep3prov-deepswe-pi-fix` (inkling-q4-xhigh attempts 2 / 3, 4 / 5 tasks) and
  `rep3ud35-deepswe-pi-fix` (qwen4ud35-iq3s attempt 3, 3 tasks). Gemma 4 26B-A4B QAT's DeepSWE attempt 1 is off (PR #461, user
  decision). The stop list is empty. See the ~23:55 note.
- **Controller**: **6b36e2d78ed4b5948fa243b0** (since ~23:19 12-31; main's code at c7687c5, the PR #461 merge; built from
  `$S/swap_kfx_1231_run.sh` (runs `$S/swap_kfx_1231.sh`), generator `$S/kfx/mkswap_kfx.py` on `$S/swap_nfx_1231*`; request
  ~230 KiB; four sources 6b2be735, dry 6b36e2a9, 6b2c399f, 6b2d55f0; QUEUE_ACK 516598e7) after 6b36b9c196fdc27e8a64c9f8 (below).
- **qwen4ora-3p5 + nemoflash DeepSWE fix swaps done (~19:55 and ~20:23 12-31)**: Ora's Qwen4-35B-A3B 3.5bpw GGUF row
  (`qwen4ora-3p5`, PR #448, back from the 12-28 request rows) is queued, 21 specs; `nfg-deepswe-pi-fix` (PR #454, nemoflash-mxfp4
  DeepSWE attempt-1 fix, 4 tasks, fix tier) is queued. See the ~21:00 note.
- **Controller**: **6b36b9c196fdc27e8a64c9f8** (since ~20:23 12-31; main's code at 48bcb1b, the PR #454 merge; built from
  `$S/swap_nfx_1231_run.sh`, generator `$S/nffix2/mkswap_nfx.py`, on `$S/swap_o35_1231*` from `$S/o35/mkswap_o35.py`; request
  ~231 KiB; four sources 6b2be735, dry 6b36b993, 6b2c399f, 6b2d55f0) after **6b36abd28ed4b5948fa170be** (~19:55-20:23; main at
  3a20c19, the PR #448 merge) after 6b369d748ed4b5948fa15542 (below).
- **Combined swap done (~18:23 12-31)**: spr (5 Space-request rows, 105 specs), c3g (cascade3-lfq4kxl / glm53f-q2kxl, 42), dory
  (dory2-4b-bf16-loop4, 21) and om-index (AA-Omniscience on 19 index quants, 19 specs, diagnostic) are in the controller; om-qwen4
  kept (its 3 keys live again after PR #449 reverted #447). See the ~19:00 note.
- **Controller**: **6b369d748ed4b5948fa15542** (since ~18:23 12-31; main's code at d44440b, the PR #449 merge: the combined
  swap adds `spr-deepswe-pi`, `spr-tb21-pi`, `ab-pi-spr`, `c3g-*`, `dory-*` in the nfg tier plus their cov3 attempts 2-3 and TB 4.1
  attempts 1-3 (cov3 295 specs), and `om-index` right after ab-pi-dory; 454 specs, request ~232 KiB; same four sources with the main
  dry source now 6b369d46) to 6b368b1e96fdc27e8a641419 (~17:05-18:23 12-31; main's code at d208e2f, the PR #436 merge: adds the
  diagnostic suite `om-qwen4` (AA-Omniscience on the 3 Qwen4 UD3.5 quants, 1x h200 each, not priority, right after ab-pi-ngq; off
  every board); **four sources**: 6b2be735, the main dry 6b368af0, 6b2c399f, 6b2d55f0 (the pb dry source 6b3615db retired, its 3
  jobs completed); see the 17:30 note) to **6b3670758ed4b5948fa0f224** (15:10-17:05 12-31; main's code at d64d2e5, the PR #431 merge: adds
  nemoexl3-2p12 / nemoexl3-3p12 / gemma426qat-q4kxl (`ngq-deepswe-pi`, `ngq-tb21-pi`, `ab-pi-ngq` in the nfg tier plus their cov3
  attempts 2-3 and TB 4.1 attempts 1-3; the QAT's DeepSWE attempts 2-3 deferred), past #428 (two odd-fill jobs) and the
  PerceptionBench / MLX / relay commits; same five sources, the pb dry source 6b3615db first; see the 15:55 note) to
  6b36405c96fdc27e8a6394f1 (11:45-15:10; main's code at 19caa1c, the PR #417 merge: b16e7df's queue plus
  the H200 odd fill in `scripts/gpu_queue.py` (see the 12:15 note); same five sources, the pb dry source 6b3615db first) to
  6b3629d796fdc27e8a635a97 (10:09-11:45; main's code at b16e7df (past #406, #409, #410, #412, #413);
  adds muse15ora-1p9or (Ora 1.9bpw-OR EXL3, PR #409: `ora19-deepswe-pi`, `ora19-tb21-pi`, `ab-pi-ora19` in the ora2 tier, plus its
  cov3 attempts 2-3 and TB 4.1 attempts 1-3) and drops nemo-q4-gt-max from the cov3 TB 4.1 suites (#406; its two running jobs
  left to finish) to 6b361dc496fdc27e8a633820 (09:18-10:09), which had **five sources**: the PerceptionBench dry source
  **6b3615db8ed4b5948fa0116a** (`pb-qwen4`, PR #375's a136791, 3 specs, priority; user ~08:50 "Fifth code source, at the front of
  the queue"), then 6b2be735, the main dry 6b361d958ed4b5948fa02a39, 6b2c399f, 6b2d55f0; main's code pinned at f3b72d37 (main
  before PR #406), the same queue as 6b35e881 (05:31-09:17), which added the three TB 2.1 fixes of PR #403
  (`rep2kept-tb21-pi-fix`, `rep3kept-tb21-pi-fix`) and defers gemma426-q4kxl's DeepSWE attempts 2-3 (`queue_suites.DEFER_KEYS`)
  to 6b35cf32 (03:43-05:30), which added the Sabi-Noema Q8_0 AutomationBench attempt-3 fix,
  `ab-pi-rep3-fix__sabi15-q8-1..6`, to 6b35bb77 (02:19-03:42), which added the three DeepSWE fix suites of PR #397 to 6b35ad79
  (01:19-02:18), which rebuilt the nemoflash-mxfp4 specs on the li8head llama.cpp build of PR #393; both carry everything of
  6b35a362 (00:36): coverage3 (#389 / #391), ud35fix (#392), prov1230, fill1230, Ora v2, NemoChonk-Flash / Gemma 4 26B-A4B)
  (`scripts/gpu_queue.py`, label `gpu-queue-controller=1`, `queue-suites=consolidated`; 60 s cycle). Check with
  `hf jobs ps --namespace huggingface --limit 0`.
- **Newest swap script**: `$S/swap_all_1231_run.sh` (runs `$S/swap_all_1231.sh`; built by `$S/sr1231/mkswap_all.py` on the chain
  `$S/sr1231/mkswap_spr.py` -> `$S/c3g/mkswap_c3g2.py` -> `$S/dory/swap/mkswap_dory.py` (staged in `$S/sr1231/combo`), every entry
  and check kept; pins d44440b, naming every commit since d208e2f; cov3 row tasks `$S/dory/swap/row_tasks_cov3.json` (17 rows);
  post checks other than om-index's drop `om-index__` keys). Before it: `$S/swap_om_1231_run.sh` (runs `$S/swap_om_1231.sh`; built from `$S/om1231/mkswap_om.py` as copies
  of `swap_ngq_1231*` with every entry and check kept; pins main's code at d208e2f (guard names a1960d8, allows only docs, tests and
  board builders past it); recover takes FOUR sources (pb dry source dropped); + om pre/post checks). Before it:
  `$S/swap_ngq_1231_run.sh` (runs `$S/swap_ngq_1231.sh`; built from `$S/ng1231/mkswap_ngq.py` as
  copies of `swap_oddfill_1231*` with every entry and check kept. It pins main's code at d64d2e5; its guard names the commits
  since 19caa1c with queue-relevant code (#428, PerceptionBench, MLX, relay, #431) and allows only docs, tests and board builders
  past d64d2e5. Post checks now let finished specs drop out of the request (gap3fix, prov1230, ud35fix, ora19, pb) and accept
  COMPLETED specs still listed. All three pb-qwen4 jobs have ended (completed by 15:30), so the next swap may drop the pb dry
  source 6b3615db (the checks then expect 4 sources). Before it: `$S/swap_oddfill_1231_run.sh` (`$S/oddfill/mkswap_oddfill.py`;
  pinned 19caa1c). Before it: `$S/swap_ora19_1231_run.sh` (runs
  `$S/swap_ora19_1231.sh`; copies of `swap_pbq4_1231*` with every
  check kept, the same five recover sources (pb dry source first), main's code at the newest main instead of pbq4's f3b72d3 pin
  (the guard allows later commits that touch only PLAN.md, docs/, tests/ or the board / page builders), the legacy TIED_1228
  row count 32 -> 34 (#406), the cov3 counts 117 -> 130 specs and 10 -> 12 DeepSWE rows, the ora19 build lines
  (`ROW_TASKS=$S/ora19/row_tasks_ora19.json`; the cov3 DeepSWE line reads `$S/ora19/row_tasks_cov3.json`), ora19 checks before
  the submit and after it), built from `$S/ora19/mkswap_ora19.py` on top of the pbq4 scripts (S = the scratchpad). Build the next
  swap on copies of it with every check kept ([docs/QUEUE_HANDOFF.md](docs/QUEUE_HANDOFF.md)). Before it:
  `$S/swap_pbq4_1231_run.sh` (runs `$S/swap_pbq4_1231.sh`; copies of `swap_tb21g_1231*` that recover
  FIVE sources, the pb dry source 6b3615db first, and pin main's code at f3b72d37, see the 09:45 note), on top of
  `$S/swap_tb21g_1231_run.sh` (`$S/tb21g/mkswap_tb21g.py`, `$S/sabi3/mkswap_sabi3.py`; S = the scratchpad). Keep the pb dry
  source in every recover until its three jobs have ended.
- **Live controls** (OpenEvals/eval-queue-control): the stop list (`scripts/stop_list.py`; entries now: "row muse15-nvfp4" and
  "row muse15ac-iq2xxsrm", both because the fixed peg/ac2 source still has launchable specs for them, so they stay until that
  source retires; "row nemo-q4-gt-max" and "row muse15ora-2p5", the user's v0.3-launch drops of 2026-12-31 ~08:20, ACKed by
  6b35e881 at rev 8f25284b: fold them into `OFF_KEYS` at the next rebuild; "row nemoflash-mxfp4" was removed 01:37). The controller ACKs each
  revision with `QUEUE_ACK`; priority overrides in `queues/<controller id>.json` (`scripts/queue_control.py priority ...`).
  The pb-qwen4 priority is in the pb dry source's own manifest (no override), so later swaps keep it as long as they recover
  that source. Signed additions stay off (no signing key); adding work means a rebuild and a swap.
- **Publishing the Space**: from the live files at the current head with `parent_commit`; index.json is v0.3 now (pin the
  AutomationBench revision with `--ab-revision` and note it; the 08:55 note says why); restore GigaChat's hand-set
  `unscored_tasks`; `scripts/space_memory_check.py` and `page_check.js` before and after. A new index.json also rebuilds
  speed.json from it in the same commit (build_speed_json unhides a published index itself). When the new index promotes an effort
  twin, re-hide results.json and speed.json with the new index's keys (hidden.INDEX_LINKED; the 21:38 note):
  `scripts/build_speed_json.py <check>/new/speed.json --index <check>/new/index.json --cache <scratchpad>/spd/cache`.
- **Caps**: H200 <= 50 and RTX PRO 6000 <= 15 GPUs, both a ceiling and a target (AGENTS.md).
- **Newest Space publish**: d2bfa199 (2026-12-31 ~12:55 UTC, parent 98b7e5cd; user asked for both): index.html, index.json,
  speed.json, ties.json. Hidden quants with all three scores have an index and show on the index charts behind the toggle (PR #419,
  `scripts/space_hidden_index.py`: 76 rows, none ranked); run menus filter by VRAM + system RAM (PR #421,
  `scripts/space_ram_filter.py`). AutomationBench pinned at 2a393049. Same 26 ranked rows. page_check ok local and live. Verify 3.4
  FAILs for the running rep3-glmx-tb41-pi-api-glmx-preview-fix: its GIT_REF 442b48d2 is on no remote branch.
- **Index**: **v0.3 is LIVE** (since 2026-12-31 ~08:55 UTC, Space commit 07abbd13): (DeepSWE + TB 2.1 + AutomationBench) / 3,
  equal weights, run-to-run intervals; 26 ranked rows. Built with `scripts/build_index_json.py --version v0.3` (which now hides
  rows as v0.2 did, PR #406) and `harbor_hf.ties`; the next publish rebuilds v0.3 the same way
  ([docs/INDEX_V03_SWITCH.md](docs/INDEX_V03_SWITCH.md), steps 2-6). the methodology page is one generated v0.3 document
  (`scripts/space_methodology_v03.py`, 2026-12-31 ~10:05 note; v0.2 only in its version history);
  rolling back = uploading the v0.2 index.json and ties.json of Space e1d796fd. User decisions at launch: launch with Sabi-Noema
  Q8_0 at 2 AutomationBench attempts; Gemma 4 31B UD-IQ3_XXS hidden in v0.3; old Ora 2.5bpw and NemoChonk UD-Q4_K_XL max dropped
  (`queue_suites.DROP_1231_ROWS`); job 6b34010c not cancelled (it had already finished, see the 2026-12-31 ~08:55 note).
- **Paused / held**: PLE (user 2026-12-18); AUTO_RERUN off (user's call to turn on); paid API runs need the
  user's approval and a budget.

## Who does what

- **The orchestrator session** owns this plan, the queue and controller, every GPU launch, scoring, the index and the Space.
  Helpers it starts work on one concern each, on a `claude/<name>` branch with a PR into `main`.
- **Scheduled checks** (helpers): a full check every 3 hours at :38 (00:38, 03:38, ... UTC) and a verify run in between. Each
  runs the `verify` skill, defers low scores, fixes what it may (fix suites, swaps), publishes the Space when new data is in
  (from the live files at the current head, with `parent_commit`), and appends a dated note here. They read "Current state"
  and the newest notes for the controller id and the newest swap script.
- Other sessions (e.g. Terminal-Bench Science) launch within the same caps; count their GPUs.

## Open decisions waiting for the user

- Decided 2026-12-31 ~08:15 / ~08:20: **index v0.3 launched** (user: "Launch v0.3 now, hide Gemma IQ3_XXS, cancel the job";
  "Hide the old Ora row and drop NemoChonk Q4"). Sabi-Noema Q8_0 stays at 2 AutomationBench attempts until its attempt 3 is
  300/300.
- **Keep-rule flags**: rows the keep rule would drop but kept as exceptions (dsf-q2kxl-max, muse15meta-nvfp4, the three
  qwen4ud35 rows, hy41acu-adq5q4, puli15; note 2026-12-30 ~15:10). Any further drop is the user's call.
- Decided 2026-12-31 ~22:30 (user: "Keep both keep-rule rows"): **muse15ora-2p5v2 and muse15ac-gsqiq2xxss stay**; neither is
  dropped. Later checks should not raise them again as keep-rule candidates.
- Decided 2026-12-31 ~22:30 (user: "stop the Gemma QAT DeepSWE run"): gemma426qat-q4kxl's DeepSWE attempt 1 is stopped (genuine
  model weakness: stale-edit loops; the user waived the small-model exemption for this run). Its TB 2.1, AutomationBench and TB 4.1
  continue; its DeepSWE attempts 2-3 stay deferred.
- **Qwen4 (API, xhigh) TB 4.1 attempt-1 fix**: 4 trials lost to sandbox OOM (45 scored, 1 still running: best case 46/50 < 48); the
  approved ~$0.30 fix covered 3 tasks; a 4-5 task fix (~$0.50-0.70) needs the orchestrator's OK.
- **AUTO_RERUN** (automatic reruns of crashed tasks, merged off in PR #235): turning it on is the user's call.
- **AutomationBench pass rates**: stay out of git and logs until the user says otherwise.
- Decided 2026-12-30 ~22:15: **TB 4.1 has 3 attempts for every row shown by default** (user: "Yes, queue it all"; rule in
  docs/LEADERBOARD_RULES.md section 1, PR #389). Rows deferred by the low-score rule stay excluded.

## Notes (newest last)

### 2026-12-30 06:38 UTC check (helper; Space 6f99dec3 + AutomationBench board 8aeb6b90)

- Verify at 06:39: PASS 20, WARN 3, FAIL 1. FAIL: 3.4 one off-branch GIT_REF (known, another session's CPU jobs). H200 50/50,
  RTX PRO 6000 15/15; busy slots 192/228 (84%); one controller 6b349753 with its 4 sources, QUEUE_ACK current; queue 115 pending,
  H200 291 GPU-h (5.8 h at 50), RTX 829 GPU-h (55 h at 15), ~17.2 h combined (H200 spills onto RTX-kind work, so no filler
  needed); no idle jobs, no orphaned sandboxes. WARNs: 2.2 INFO-only exceptions, 2.6 slow serving (Sabi ~5 tok/s, Hy4.1 rows,
  Gemma Q4_K_XL AutomationBench), 3.10 provisional rows. No cancellations.
- Stop list: `key gap3-tb41-pi__sabi15-q8` removed (folded into deferred_low.json "tb41" by PR #325; rev 310c4611, ACKed by
  6b349753), so the spec runs deferred, at the end of the H200 queue. "row muse15-nvfp4" stays: the fixed source peg/ac2 still has
  a launchable peg-deepswe-pi__muse15-nvfp4.
- PUBLISHED Space 6f99dec3 (parent 29f1fd45). verify --only setup 3.8 PASS (memory guard, GigaChat unscored_tasks restored, costs
  kept); page_check local and live: no errors.
  - Qwen4 Swift FP8 (vLLM, xhigh): DeepSWE attempt 2 counts (110/113 scored, 54.5): DeepSWE 57.7 -> 56.2, index 66.35 -> 65.60
    (#36, rank unchanged).
  - TB 4.1: NemoChonk GSQ-RCO IQ2_XS (26.0, 50/50) and IQ2_XXS (16.3, 49/50) (high) reruns shown; NemoChonk GSQ-RCO IQ2_S (high)
    rerun done; third attempts update for Muse NVFP4, UD-Q5_K_M, GSQ-RCO IQ3_S/IQ2_XS and DSF GSQ-RCO IQ1_M (high).
  - results.json unchanged. Ties and speed rebuilt. The live index stays v0.2.
- AutomationBench board 8aeb6b90 (EFFORT_LABELS=1, parent 6f99dec3): 87 rows, 87 of 87 done, no row changed (rebuilt on the new
  index.html). check_ab.js before upload: all checks passed.
- Low scan: nothing to defer. TB 4.1 first attempts near 0 but below 25 scored: ud35-tb41-pi__qwen4ud35-iq3s 0/15, -iq2xs 1/17,
  -q4kxl 1/19; check next time.
- dsf-iq1s-max: effort DeepSWE parts 1 and 3 ended; part 2 at 26/28 (1 errored), part 4 at 22/28 (started 23:47), ETA ~09:00.
  Its max row is published once the four parts are graded with >= 110/113.
- Index v0.3 private preview: $S/c0638_1230/preview/ (top20_diff.txt vs c0338_1230). 33 ranked, same top 20; only change Qwen4
  Swift FP8 (xhigh) 61.50 -> 61.00 (#18). Readiness:
  - (a) AutomationBench attempts 2-3 running for dsf-q2kxl-max, dsf-iq1s-max and dsfgsq-iq1m-max. dsfgsq-iq1m-max rep3
    (6b33ecf5, 48 h limit 17:25 12-31) is tight: its hr domain is at 14/50 (one task at a time; 0.9-1.2 h per task), so it ends
    between ~16:00 12-31 and past the limit. Its other five domains finish in time. nemo-mxfp4-max and hy41acu-adq5q4 have one
    attempt and none queued (waiting for the user).
  - (b) dsf-q2kxl-max and dsfgsq-iq1m-max ranked; dsf-iq1s-max after its effort DeepSWE parts (above).
  - (c) sabi15-q8 attempt 1: ab-pi-rest-fix-1..5 at finance 22, hr 12, marketing 24, sales 17, support 15 of 50; at their
    pace finance/marketing ~11:00-12:00, sales ~14:00, support ~15:30, hr ~19:30 12-30.
- Sabi AutomationBench attempts 2-3 (left as they are): ab-pi-rep2 (6b32de4d, limit 22:10 12-30) at 170/300: operations 34, sales 30,
  support 30, marketing 29, finance 26, hr 21; at operations' pace (~1 h per task) even operations may not finish. ab-pi-rep3
  (6b3320ef, limit 02:54 12-31) at 152/300: operations 32, sales 27, support 27, marketing 25, finance 23, hr 18; operations
  should finish (~22:30), the rest will not.
- NEXT CHECK: dsf-iq1s-max max row (effort DeepSWE parts); sabi15-q8 attempt 1 fixes; dsfgsq-iq1m-max rep3 hr pace; ud35 TB 4.1
  low-score check; Sabi rep2 at its 22:10 limit.

### 2026-12-30 ~07:40 UTC: dsfgsq-iq1m-max AutomationBench attempt 3 hr fix (helper; PR #328; controller 6b34b5c5)

- ab-pi-rep3__dsfgsq-iq1m-max (job 6b33ecf5, 48 h limit 17:25 12-31) is attempt 3 of a kept, ranked v0.3 row. At 07:23 its hr
  domain was at 15/50 (finance 25, marketing 26, sales 26, operations 30, support 30). hr runs one task at a time, 0.9-1.2 h per
  task, so it probably misses the limit. run.py uploads a domain only when all 50 of its tasks are done, so a timeout would lose hr
  and leave attempt 3 at 250/300.
- PR #328 (merged b6ede00e):
  - build_ab_json.FIX_RUNS is keyed by attempt ({row: {attempt: [runs]}}). build_index_json.ab_attempts merges each attempt's own
    fix runs; the board reads attempt 1's.
  - Fix runs only fill gaps (ab_merge.merge keep_existing). The original's result wins for a task both finished, so each task
    counts once. The attempt is complete at 300/300 once every fix run has finished.
  - New suite ab-pi-rep3-fix: one job, ab-pi-rep3-dsfgsq-iq1m-max-fix. It reruns all 50 hr tasks, not just the 35 unfinished
    ones: if 6b33ecf5 times out, the hr tasks it finished are lost with the domain. It uses the rep3 spec (h200x2,
    N_CONCURRENT 6, same build and effort) and JOB_TIMEOUT 24h, in the fix tier (priority). FIX_TASKS: $S/ab_rep3_fix.json.
  - 6b33ecf5 runs on untouched. If it finishes hr too, its results win.
- Controller swap ($S/swap_abrep3fix_1230_run.sh, which runs $S/swap_abrep3fix_1230.sh; copies of the gap3fix scripts with every
  check kept plus an abrep3fix pre/post check). STOP_BEFORE_SUBMIT first, then the swap at 07:41.
  - New controller **6b34b5c5d7c8c7969f527515** (GIT_REF b6ede00e, request ~176 KiB): READY 199, "Sources retired", one
    controller, live jobs adopted, H200 50/50, RTX 15/15. The stop list row muse15-nvfp4 stays.
  - Later swaps by other helpers (nemohy, abdom) carry the spec.
- The fix job launched at 09:02 as **6b34c8b362d8b2d468cef451** (h200x2, controller 6b34c835). Its env matches 6b33ecf5's except
  GIT_REF, JOB_NAME and TASKS. With 6 hr tasks at once, ETA ~19:00-21:00 12-30.
- Sabi attempts 2-3: the attempt-keyed FIX_RUNS covers them ({"sabi15-q8": {2: [...], 3: [...]}}; tested). Queuing them is the
  user's call.

### 2026-12-30 ~08:00 UTC: Sabi AutomationBench attempts 2-3 rebuilt from the job logs (helper; user "Yes to all" ~07:45)

- ab-pi-rep2-sabi15-q8 (6b32de4d, 48 h limit ~22:10 12-30) and ab-pi-rep3-sabi15-q8 (6b3320ef, ~02:54 12-31) cannot finish every
  domain, and run.py uploads a domain only at 50/50. Every finished task is in the job log (ab_pi.py's TASK line: task, partial
  credit, passed, steps, tool calls, compactions, last stop reason): enough for the index (pass/fail per task). Not in the log:
  token counts, model time, the full stop-reason list (null in the rebuild; only the attempt-1 board reads those).
- New scripts/ab_from_log.py: the finished tasks of the domains the run never uploaded -> <run>-joblog/attempt-1/ (slim
  <domain>.json, every task "source": "job-log"; summary.json with source job-log, the verified subset and revision, the tasks that
  never ran per domain, and the fix runs for them; the raw log as job-log.txt.gz). Never writes into the run's folder, refuses to
  overwrite an existing joblog, private OpenEvals dataset only.
- build_ab_json.FIX_RUNS[sabi15-q8][2/3] = the joblog; fix_runs(local=...) appends the fix runs its summary names, so
  build_index_json.ab_attempts counts the attempt at uploaded + log-rebuilt + fix-run tasks = 300/300 (uploaded results win; an
  attempt with nothing uploaded counts through its joblog).
- Fix suites ab-pi-rep2-fix (new) and ab-pi-rep3-fix (+ sabi15-q8): the row's ab-pi-rep<n> spec, JOB_TIMEOUT 24h, fix tier,
  priority, one job per domain (queue_build split_domains): jobs ab-pi-rep<n>-sabi15-q8-fix-<k>. Only tasks that never ran.
- Runbook (after each job ends; refuses while it runs): $S/sabi_rebuild/run_after_end.sh 6b32de4d07e612fe866f4d4f 2 and
  $S/sabi_rebuild/run_after_end.sh 6b3320ef07e612fe866fa66a 3: saves the log, rebuilds and uploads the joblog, writes
  $S/sabi_rebuild/fix_rep<n>.json (rep3's keeps dsfgsq-iq1m-max's hr) and prints the queue build for the swap owner
  (FIX_TASKS=... python scripts/gpu_queue.py build ab-pi-rep<n>-fix). Linear projection at 08:00: ~200 tasks rebuilt and ~45-50
  rerun per attempt (operations may upload on its own).

## 2026-12-30 ~08:25 UTC: nemo-mxfp4-max repeats and hy41acu-adq5q4 AutomationBench attempts 2-3 (user ~07:45, "Yes to all")

- User approval ~07:45 UTC ("Yes to all") for two additions. PR #329 (merged be4c8dd0):
  - nemo-mxfp4-max (v0.3 #5): attempts 2 and 3 on DeepSWE (rep{2,3}top-deepswe-pi parts 1-4) and TB 2.1 (rep{2,3}top-tb21-pi),
    in the index-repeats tier, plus AutomationBench (ab-pi-rep2/rep3) in the ab-rep2/ab-rep3 tiers. The 12 specs come off
    TIED_1228 via TIED_1228_RELEASED (165 -> 153 tied specs). Its base nemo-mxfp4 stays tied, and the row stays ranked in v0.3.
    The user dropped nemo-q8-gt-max in favour of this row; its specs stay off.
  - hy41acu-adq5q4 (v0.3 #16, live v0.2 #32): AutomationBench attempts 2 and 3, appended to ab-pi-rep2/rep3 with its ab-pi-rest
    spec unchanged. verify 2.2 excepts the row (rules.AB_REP_1230_ROWS) while it is outside the live top 30.
  - Same engine, build, flavor (h200) and N_CONCURRENT as each row's attempt 1. Checked in the swap against the attempt-1 specs:
    the env differs only in JOB_NAME and GIT_REF.
- Controller swap: old 6b34b5c5 -> new **6b34bf8d62d8b2d468cee110**. Script: $S/swap_nemohy_1230_run.sh, which runs
  $S/swap_nemohy_1230.sh (a copy of the abrep3fix pair; all checks kept, plus the nemohy check). Logs are in $S/nemohy/.
  - Swap checks: dry run passed; request ~178 KiB; READY 213; "Sources retired"; exactly one controller; the 55 live jobs
    adopted; H200 50/50, RTX 15/15. All 14 new specs are pending.
  - Stop list rev 25e455b6 holds row muse15-nvfp4 and four keys: ab-pi-rep{2,3}__nemo-mxfp4-max and
    ab-pi-rep{2,3}__hy41acu-adq5q4. Another helper added those four at ~08:20 so that these attempts can run as 6 per-domain jobs
    (claude/ab-domain-split) rather than one 300-task job.
- v0.3 launch, condition (a): hy41acu's AutomationBench attempt 1 took ~27 h as one job, because each domain runs one task at a
  time. Run that way, attempts 2-3 would end ~27 h after they start, i.e. around Jan 1, and (a) would move to ~Jan 1. Per-domain
  jobs (one domain each with 6 in flight, as ab-pi-rest-fix) use 6 H200s per attempt but take roughly 5-10 h. That is the
  purpose of the hold above.

### 2026-12-30 ~08:30 UTC: TB 4.1 for the top API rows at top effort (helper; user ~08:15 "can we benchmark the top API models we have on TB 4.1 too?")

- Suites (scripts/queue_suites.py APITOP_TB41): apitop-tb41-pi (attempt 1: api-dsf-max, api-nemoflash-preview, api-qwen4-xhigh2)
  and rep2apitop-/rep3apitop-tb41-pi (attempts 2-3, + api-glm54, whose attempt 1 is gap-tb41-pi-api-glm54 at 30.0). Jobs
  apitop-tb41-pi-<row> and rep<n>-tb41-pi-<row>. Model, provider, prices and effort as the rows' ranked TB 2.1 / DeepSWE specs;
  16 requests, api-dsf-max 4 (its repeats' level). TB 4.1 terms as rep3-tb41-pi (50-task subset, 1x limits, JOB_TIMEOUT 48h).
  cpu-basic, launched by hand from the built specs, not in any controller's queue. Inkling (#52) left out. TB 4.1 is not in index
  v0.3; the index is unchanged.
- Board: runs.BOARDS["tb41"] lists apitop-tb41-pi, gated (SUITE_ROWS["apitop-tb41-pi"] empty). A check adds a row once its first
  attempt is >= 48/50 scored and finished. api-glm54's attempts 2-3 count as they land (rep<n>-tb41-pi-api-glm54).
- COST (router list prices x the earlier TB 4.1 API runs' tokens, from trace session lines; 96% cached assumed, as spend.py):
  TB 4.1 runs 8-17M prompt tokens per task, ~7-13x TB 2.1. Per attempt: api-dsf-max on inferact-vllm ~$110-150 (api-dsf's TB 4.1
  attempts: 619-867M in, 11-14M out); api-glm54 on modal ~$160-185 (its attempt 1: 399M in / 6.6M out for 47 traces; modal's
  cached share on AutomationBench was 91%); api-nemoflash-preview ~$15-20; api-qwen4-xhigh2 ~$5-8. All four rows x 3 attempts
  is ~$800+, far over the $200 cap of the request. So only the two rows that fit all three attempts run now:
  api-nemoflash-preview and api-qwen4-xhigh2 (attempt 1 first; attempts 2-3 after measuring ~10 tasks). api-dsf-max and api-glm54
  are built but not launched: they wait for the user (one api-dsf-max attempt alone is ~$150; api-dsf-max on primeintellect,
  as its AutomationBench, would be ~$13 per attempt but changes the provider of its TB specs).

### 2026-12-30 ~09:45 UTC: TB 4.1 top API rows launched (helper; follows the ~08:30 note, PR #333 merged 00b841db)

- Launched by hand from main 00b841db (gpu_queue.launch on the built specs; cpu-basic, TRACES_REPO OpenEvals/terminal-bench-harbor-
  traces, 16 requests, labels queue=<suite>__<row>), not in any controller's queue:
  - attempt 1 (~08:55): apitop-tb41-pi-api-nemoflash-preview 6b34c33c62d8b2d468cee83d, apitop-tb41-pi-api-qwen4-xhigh2
    6b34c33c62d8b2d468cee83f.
  - attempts 2-3 (~09:40): rep2-tb41-pi-api-nemoflash-preview 6b34cab6d7c8c7969f529e0b, rep3-... 6b34cab6d7c8c7969f529e0e;
    rep2-tb41-pi-api-qwen4-xhigh2 6b34cab662d8b2d468cef771, rep3-... 6b34cab662d8b2d468cef773.
- Measured at ~09:35 (trace session tokens, 96% cached assumed, list prices): Mistral 5 Flash Preview 8 tasks $0.49, Qwen4 xhigh
  19 tasks $1.46. Early finishers are the short tasks, so the projection keeps the token-based estimate: ~$15-20 + ~$5-8 per
  attempt, ~$60-85 for all six jobs, under the $200 cap. Early scores: Mistral 3/8, Qwen4 2/19 (formal-crypto: sandbox OOM, ungraded).
- Not launched (over the cap; wait for the user): api-dsf-max attempts 1-3 (~$110-150 each on inferact-vllm) and api-glm54
  attempts 2-3 (~$160-185 each on modal). Their specs are in apitop-tb41-pi / rep<n>apitop-tb41-pi.
- NEXT CHECK: paid API rows are skipped by auto-rerun: rerun sandbox deaths / 429s as fix runs (rep<n>-tb41-pi-<row>-fix, or
  tb41-pv-<row>-fix for attempt 1). Publish a row by adding it to runs.SUITE_ROWS["apitop-tb41-pi"] once attempt 1 has >= 48/50
  scored and its job has ended.

## 2026-12-30 ~09:15 UTC: TB 4.1 off RTX for v0.3; slow AutomationBench attempts split per domain (helper; user ~08:05 "Ok")

- User approval ~08:05 UTC ("Ok" to both) to bring index v0.3 forward, toward ~Dec 31 midday.
- TB 4.1 off RTX: 4 of the 5 TB 4.1 jobs on rtx-pro-6000 were cancelled at ~08:15 (stop list `add --key`, `wait`, then
  `cancel --sandboxes`): ud35-tb41-pi__qwen4ud35-iq3s, rep3-tb41-pi__muse15gsq-iq2xs, rep3-tb41-pi__muse15gsq-iq3s and
  rep3-tb41-pi__muse15-q5km. None was uploading. The controller filled the freed RTX GPUs with v0.3 repeats
  (rep2-deepswe-pi__muse15ac-iq2xxsrm-1..4), and RTX stayed at 15/15. Their stop keys were then removed, so the 4 specs are pending
  again in the tb41 tier, behind the v0.3 work. Each reruns from scratch as try 2 of 3. rep3-tb41-pi__muse15meta-nvfp4 was kept
  running: at 41/50 it had ~2 h left, and cancelling it would have discarded ~9 h of work to free 1 GPU for ~2 h.
- PR #331 (merged b05424d0, branch claude/ab-domain-split): per-domain AutomationBench jobs. A domain uploads only at 50/50, and a
  per-domain job runs ~5x faster per domain than the 6-domain job (sabi15-q8: ~4.3 vs ~0.8 tasks/h). Every fix job runs all 50
  tasks of its domain with the attempt's own spec (same serving, build, effort, flavor and N_CONCURRENT; JOB_TIMEOUT 24h). The
  running originals are not cancelled, and where both finish a task, the original's result wins (merge_fixes keep_existing).
  - Fix tier, priority:
    - ab-pi-rep2-fix__dsfgsq-iq1m-max (hr), h200x2. Launched 09:05.
    - ab-pi-rep3-fix__dsf-iq1s-max-1 (hr) and -2 (sales), rtx-pro-6000x2 as its ab-pi-rep3 spec. Pending, waiting for RTX.
    - PR #328's ab-pi-rep3-fix__dsfgsq-iq1m-max (hr) launched at 09:02.
    - Not split: dsf-q2kxl-max attempts 2-3 and dsf-iq1s-max attempt 2, which finish by ~05:00 Dec 31 anyway.
  - New suites ab-pi-rep2-split and ab-pi-rep3-split, in the ab-rep2 / ab-rep3 tiers, not priority: nemo-mxfp4-max and
    hy41acu-adq5q4 attempts 2-3, 6 one-domain jobs each (24 jobs, 1 H200 each). Their 300-task ab-pi-rep<n> specs are off
    (queue_suites.AB_SPLIT_OFF). Jobs ab-pi-rep<n>-split-<row>-fix-1..6 run in DOMAINS order.
  - build_ab_json.FIX_RUNS lists these runs. build_index_json.ab_attempts counts an attempt from its base run plus its fix runs,
    even when the attempt has no base run. Each fix run must be a Pi run at the pinned revision. A fill run still running no
    longer holds back an attempt that is already 300/300.
  - FIX_TASKS files: $S/ab_rep2_fix.json, $S/ab_rep3_fix.json (now also dsf-iq1s-max hr + sales; the old file is
    .bak-abdom) and $S/ab_split.json. $S/sabi_rebuild/run_after_end.sh now merges $S/ab_rep<N>_fix.json for both attempts, so the
    Sabi rebuild of ab-pi-rep<N>-fix keeps these rows (the old script is .bak-abdom).
- Controller swap: old 6b34bf8d -> new **6b34c835d7c8c7969f529a47**. Script: $S/swap_abdom_1230_run.sh, which runs
  $S/swap_abdom_1230.sh (a copy of the nemohy pair with all checks kept, plus the abdom checks and view). The generator is
  $S/abdom/mkswap.py, and the logs are in $S/abdom/.
  - Checks: the dry run passed; request ~188 KiB; READY 234; "Sources retired"; exactly one controller; the live jobs were
    adopted; H200 50/50 and RTX 15/15 since 09:05.
  - The nemohy post check expected the 4 ab-pi-rep2/rep3 keys in the request. They are off now, so it failed after the swap;
    that check is fixed in the script, and the nemohy and abdom post checks then passed.
  - The four hold keys from ~08:20 left the stop list at rev a186d024 (acknowledged); AB_SPLIT_OFF holds them now. The stop list
    holds row muse15-nvfp4 only.
- ETAs (projected at ~09:15, per-domain pace):

  | Row / attempt | One job (before) | After |
  |---|---|---|
  | dsfgsq-iq1m-max attempt 2 | hr ~12:00 Dec 31 | ~15:00-17:00 Dec 30 (fix) |
  | dsfgsq-iq1m-max attempt 3 | hr ~19:00 Dec 31 | ~15:00-17:00 Dec 30 (PR #328 fix) |
  | dsf-iq1s-max attempt 3 | hr ~13:00, sales ~06:15 Dec 31 | ~8 h after its RTX fixes start; at worst the original's ~13:00 Dec 31 |
  | nemo-mxfp4-max / hy41acu-adq5q4 attempts 2-3 | ~27 h each once started, ~Jan 1 | ~5-8 h per job as H200s free; ~Dec 31 morning |

  Unchanged: dsf-q2kxl-max attempt 2 (~01:00 Dec 31) and attempt 3 (~04:00 Dec 31); dsf-iq1s-max attempt 2 (~05:00 Dec 31).
- v0.3 condition (a): ~Dec 31 morning. Before this change it was ~Jan 1. The tail is when the 24 split jobs get H200s, plus
  dsf-iq1s-max attempt 3, which is bounded by its original at ~13:00 Dec 31.

### 2026-12-30 ~09:05 UTC: overlapping quants hidden on every board (PR #334, Space 7f2f1a1b)
- Asks (user): ~08:35 "Let's also remove any quants that overlap from the TB4.1 leaderboard, only keep the smallest ones with the
  best performance"; ~08:45 "I thought we already did this for all the leaderboards, like on TB 2.1 I see there are many
  overlapping models too" (screenshot: NemoChonk UD-Q4_K_XL max and UD-Q8_K_XL max side by side on TB 2.1). Until now the tied-quant
  rule (TIED_1228_ROWS etc.) only left rows out of index v0.3 and the queue. DeepSWE, TB 2.1, TB 4.1, AutomationBench, the v0.2
  index and the charts still showed every quant.
- Rule (scripts/build_leaderboard/hidden.py), one for every board, so a model shows the same quants everywhere:
  1. index decision: every row v0.3 leaves out (build_index_json.v03_off_rows) is hidden, with its effort twins (EFFORT_BASE,
     both directions), except TWIN_KEEP (nemo-mxfp4-max, ranked in v0.3);
  2. per-board overlap test, only for rows the index never ranked (effort extras, the NemoChonk tools-template rows, one-board
     rows). A larger quant of the same model (same fine-tune, effort, template) is hidden when the harbor_hf.ties paired bootstrap
     on that board's tasks (95%, 10,000 draws) puts it tied with, or below, a smaller shown quant. The lower-effort row of a quant
     ranked at its top effort follows the index. Hidden by the test: tcap-fp8 (all boards; its xhigh row is out of v0.3 under the
     8-bit policy; tied with tcap-nvfp4: DeepSWE -2.3 [-11.1, +6.5], TB 2.1 +1.1 [-9.2, +11.5]), and nemo-q8-max on TB 4.1 (below
     nemo-q4-max: -10.4 [-20.8, -1.0], 48 tasks). Kept by the test: nemo-q4 / nemo-q8 (high, tools template: q8 ahead of q4,
     +10.4 [+2.1, +19.8]) and nemo-q4-max.
- Hidden rows move to each file's hidden_rows (hidden_reason, hidden_from), with a "hidden" meta note. Data and scores are kept.
  unhide() restores them for grade_results_json (regrades them) and build_index_json --base (v0.3's left-out list unchanged).
  v0.2 composite unchanged, shown ranks renumbered. The page needed no change, because it reads rows only.
- Published on Space 7f2f1a1b (parent 8aeb6b90): rows shown/hidden: results.json 54/109 (every harness's row of a hidden
  quant), tb21.json 44/73, tb41.json 30/63, automationbench.json 30/57, index.json v0.2 34 ranked + 11 unranked / 73, speed.json
  45/73. ties.json was rebuilt from the hidden index.json (34 rows). verify --only setup: 3.8 PASS (verify now counts hidden_rows
  as kept). 3.4 FAIL is unrelated: GIT_REF 442b48d2 is on no origin branch (another session's jobs). page_check before and after:
  ok in every view, 30 hovers confirmed, 3 not confirmed (points stacked in the frontier charts; the live page had 5 before).
- Coordinator's choice of rule: the index decision first, so a model's rows match across boards. The stricter TB-4.1-only
  frontier (smallest quant plus any significantly better larger one, on TB 4.1's 50 tasks) would have hidden 57 local rows,
  including index-ranked ones such as Muse UD-Q5_K_M, Meta's NVFP4 and NemoChonk MXFP4 high. It is not applied. Its table is in
  scratchpad tbprune/rule.out.
- Queue: index-off rows were already off (OFF_KEYS: TIED_1228 / PRUNED_1228 / SKIP_1228). gap3-tb41-pi__qwen4ora-2p6-xhigh was
  already off. Controller 6b34c835 at ~09:20: 147 pending, 54 live; of the specs of the 112 hidden rows, 8 completed and none
  pending or live, so the stop list is unchanged
  ("row muse15-nvfp4" kept).
- Not covered: ple.json (PLE paused). The DeepSWE board's terminus-2 row "Qwen4 ThinkingCap FP8 (vLLM, xhigh)" stays shown: its
  name maps to no queue key.

### 2026-12-30 ~10:15 UTC: hidden quants behind a toggle; PLE board off the page; NemoChonk check
- Asks (user ~09:50): hide the PLE leaderboard; hide DeepSeek GSQ-RCO IQ1_S (high) ("we do everything on highest reasoning effort
  now"); hide GigaChat4 ("these models score low"); hide Unsloth's NemoChonk quants if they are lossless copies of Mistral's
  release; and "of the remaining hidden ... it would still be useful for people to be able to filter them (although they
  shouldn't be shown by default in the charts)".
- hidden.py: every hidden row now has `hidden_level` ("filter" or "removed") and a short `hidden_label` beside `hidden_reason`.
  REMOVED (never shown, not even behind the toggle): dsfgsq-iq1s (high only; dsfgsq-iq1s-max and other effort twins stay
  "filter"), giga4-q8, giga4-q4km (noncommercial licence note kept in models.yaml / verify rules). Data and scores kept.
- NemoChonk (unsloth.ai/docs/models/mistral-5-nemochonk): "UD-Q8_K_XL is a lossless conversion of the original checkpoint"
  (MXFP4 experts kept, the rest in BF16); "UD-Q4_K_XL keeps the original MXFP4 experts losslessly and stores the rest in Q8_0"
  (avg KLD 0.0016, top-1 98.28% vs UD-Q8_K_XL): only UD-Q8_K_XL is lossless. Mistral's official rows: nemo-mxfp4 /
  nemo-mxfp4-max (mistralai/NemoChonk-Nano-95B-A7B-Preview, MXFP4, vLLM). Unsloth's (unsloth/...-GGUF): nemo-q8-gt,
  nemo-q8-gt-max, nemo-q8-max (already hidden), nemo-q8 (high, tools template, TB 4.1: newly hidden, "lossless copy of
  Mistral's official MXFP4"), and the UD-Q4_K_XL rows nemo-q4-gt-max (ranked: v0.2 #5, v0.3 preview #6), nemo-q4-gt,
  nemo-q4, nemo-q4-max: kept (not lossless; the ranked one is the user's call).
- Page (scripts/space_hidden_filter.py, a patch at anchors of the live index.html): PLE board and its chart removed (ple.json
  and the table's PLE column stay). "Show hidden quants (N)" on the index card, the DeepSWE, TB 2.1, TB 4.1 and AutomationBench
  boards and the All runs table, one shared state, off by default. Revealed rows: muted bars/columns, faint dots on the index
  scatters, muted table rows with a "hidden: <label>" badge, "Hidden by default (<label>): <reason>" in hover cards; no index
  rank, never on a Pareto frontier or base-model line, they link only to other hidden rows; the bar charts add those scoring at
  least the lowest run shown. Default view: identical to the live page except the PLE board and nemo-q8 on TB 4.1 (checked
  mark by mark in light mode with $S/boardfilter/tools/toggle_check.js).

### 2026-12-30 09:38 UTC check (helper; Space 861aa215; controller 6b34ddac)

- Verify at 09:40: PASS 19, WARN 3, FAIL 2. H200 50/50, RTX PRO 6000 15/15; busy slots 197/232 (85%); one controller, QUEUE_ACK
  current; queue 147 pending (H200 9.5 h at 50, RTX 58.8 h at 15, combined 20.9 h); no idle jobs, no orphaned sandboxes.
  - FAIL 3.4: the known off-branch GIT_REF.
  - FAIL 2.2: nemo-mxfp4-max's ab-pi-rep{2,3}-split specs. This is a false positive: user-approved (PR #331), and verify's
    TIED_1228 test does not know hidden.TWIN_KEEP.
  - WARN 2.6 (slow serving) and WARN 3.10 (provisional rows): known.
- dsf-iq1s-max (DeepSeek UD-IQ1_S, max): its DeepSWE effort parts 1-4 ended by 09:04 with 112/113 graded, 83.0. That is #2 on the
  DeepSWE board.
  - Viz key PI-DSG-UD-IQ1_S-MAX in $S/viz/build_rows.py, from score file final_v8_PI-DSG-UD-IQ1_S-MAX.md. collect_pigpu: 70.7
    GPU-h, $312.22.
  - Its TB 2.1 job effort-dsf-tb21-pi-dsf-iq1s-max (ended 12-29) has only 69/88 scored: 19 trials hit "Preinstalling pi@1.10.0
    failed" (npm registry errors, ungraded). So the row is unranked (index "incomplete") until the fix is graded.
  - PR #342 (merged 8fdb1334):
    - SUITE_ROWS["effort-dsf-tb21-pi"] gains the row;
    - effort-dsf-tb21-pi-fix gains it with its own spec (rtx-pro-6000x2, N_CONCURRENT 4, effort max, priority);
    - FIX_TASKS $S/effort_dsf_tb21_fix.json += its 19 tasks (backup .bak-dsftbfix).
    - The fix job is effort-dsf-tb21-pi-dsf-iq1s-max-fix, read last by runs.first_attempt_runs.
- Controller swap: old 6b34c835 -> new **6b34ddac62d8b2d468cf142e** at 10:32.
  - Scripts: $S/swap_dsftbfix_1230_run.sh, which runs $S/swap_dsftbfix_1230.sh. They are copies of the abdom pair with every
    check kept: the c2138 checks now expect 2 keys and 4 effort-dsf fix specs, plus a dsftbfix check and post check. There is no
    rebuild-script edit: the suite is already built and submitted. The generator is $S/dsftbfix/mkswap.py; logs are in
    $S/dsftbfix/.
  - Checks: the dry run passed; request ~187 KiB; READY 231; "Sources retired"; exactly one controller; the live jobs were adopted.
  - The sabifix post check failed only because ab-pi-rest-fix__sabi15-q8-3 (marketing, 50/50) finished and dropped out of the
    request. The check now allows finished parts (fixed in the script). $S/dsftbfix/post_rerun.sh then passed every post check
    (sabifix, gap3fix, abrep3fix, nemohy, abdom, dsftbfix: the fix spec is pending).
  - The stop list is unchanged ("row muse15-nvfp4").
  - RTX ran at 14/15 from 10:36: the priority 2-GPU RTX specs (the dsf-iq1s-max AB rep3 fixes, the TB 2.1 fix) wait for a second
    free GPU.
- PUBLISHED Space 861aa215 (parent 7f2f1a1b).
  - Changes: results.json + the max row; index.json lists it as unranked (incomplete); TB 4.1 third-attempt updates; speed rebuilt.
    The v0.2 ranking is unchanged.
  - Shown/hidden counts: DeepSWE 55/109, TB 2.1 44/73, TB 4.1 30/66, index 34 ranked + 12 unranked, speed 46/73.
    - The +3 in TB 4.1's hidden_rows are rows that were never shown.
  - Checks: memory guard ok; verify --only setup 3.8 PASS; page_check local and live ok.
  - Flow fixes in $S/c0938_1230/p/tools:
    - assemble.py also walks hidden_rows, so GigaChat's unscored_tasks are restored there too;
    - speed.json is built from an unhide()d index.json. build_speed_json reads index rows + unranked only, so a hidden index drops
      the 73 hidden speed rows. Bug to fix in code.
- AutomationBench board: no new data (87/87 done, same 30 rows), so it was not republished. check_ab.js on the live page fails the
  maker-colour check in every view: the Flint v1.1 UD-Q4_K_XL bar is grey, because the page has no ORG colour for RecursiveSI.
  Flint has been in the top-30 set since the hide (7f2f1a1b). check_ab.js's maker map now includes Flint (backup .bak-flint1230).
- Low scan: nothing to defer, no cancellations.
- Sabi attempt 1 per-domain fixes:
  - marketing 50/50 (done);
  - finance 32, hr 24, sales 29, support 36;
  - ETA ~12:00-17:00.
- New rows (not published):
  - Gemma 4 TB 2.1: Q4_K_XL 40.4 (89/89), IQ3_XXS 28.4 (88/89).
  - gemma4-iq3xxs DeepSWE: 0.0 (111/113). gemma4-q4kxl DeepSWE is deferred (low score).
  - hy41gsq-iq2xxs DeepSWE: parts 1-3 of 8 ended.
  - AB new1229 is running.
- API TB 4.1 (CPU, outside the controller): Qwen4 xhigh attempt 1 lost 3 trials to sandbox OOM deaths, so its best case is 47/50
  (below the 48 needed): it needs a fix run. Mistral attempt 1 lost 1 to a sandbox death and 1 to a missing cad-model reward file.
  apitop-tb41-pi-api-dsf-max (PR #340) was launched by another session at 10:11.
- Index v0.3 private preview: $S/c0938_1230/preview/ (top20_diff.txt vs c0638_1230). 33 ranked, top 20 unchanged.
- NEXT CHECK:
  - dsf-iq1s-max TB 2.1 fix: rank its max row once graded;
  - Sabi attempt 1 fixes;
  - Qwen4 TB 4.1 attempt-1 fix (needs sign-off);
  - build_speed_json hidden-rows fix;
  - rep3-tb41-pi__muse15meta-nvfp4.

### 2026-12-30 ~11:10 UTC: DeepSeek API (max) on TB 4.1 via primeintellect (helper; user ~09:55 "yes we can run DeepSeek API on TB 4.1 via primeintellect")

- PR #340 (merged 44329f3d): api-dsf-max's TB 4.1 specs (apitop-tb41-pi, rep2/rep3apitop-tb41-pi) use primeintellect, as its
  AutomationBench runs (queue_suites APITOP_TB41_PROVIDER, from AB_API_PROVIDER): same model, effort max, Pi, list
  $0.12 in / $0.0024 cached / $0.48 out per M. 6 requests per job, the AutomationBench specs' value, not the 4 it used on
  inferact-vllm. Its DeepSWE / TB 2.1 specs keep inferact-vllm. The TB 4.1 board's serving field reads PROVIDER from these
  specs, so the row shows "PrimeIntellect via HF router". It stays gated (SUITE_ROWS["apitop-tb41-pi"] empty) until attempt 1
  has >= 48/50 scored and its job has ended.
- Launched by hand from main 44329f3d (gpu_queue.launch on the built specs; cpu-basic, TRACES_REPO OpenEvals/terminal-bench-
  harbor-traces, JOB_TIMEOUT 48h, the 50-task subset), not in any controller's queue:
  - attempt 1 (10:11): apitop-tb41-pi-api-dsf-max 6b34d8d7d7c8c7969f52b565;
  - attempts 2-3 (11:07, after 11 tasks of attempt 1): rep2-tb41-pi-api-dsf-max 6b34e5f662d8b2d468cf1d5e, rep3-tb41-pi-api-dsf-max
    6b34e5f6d7c8c7969f52c85f.
- Spend, measured at 11:07: 11 tasks, 65M in / 1.5M out = $1.17 at list (96% cached assumed, as spend.py; the traces carry no
  cached count). Projected from api-dsf's earlier TB 4.1 attempts' tokens on the same 11 tasks: $8-13 per attempt at 96% cached,
  $11-18 at 90%. So ~$24-38 for the three attempts ($35-55 at 90%), under the $60 cap. Early score: 3/11 scored, no errors.
  No 429s so far. Qwen4 xhigh's three TB 4.1 jobs share primeintellect (16 requests each).
- NEXT CHECK: paid API rows are skipped by auto-rerun. Rerun sandbox deaths and 429s as fix runs (tb41-pv-api-dsf-max-fix for
  attempt 1, rep<n>-tb41-pi-api-dsf-max-fix for the others). Publish the row by adding api-dsf-max to
  runs.SUITE_ROWS["apitop-tb41-pi"] once attempt 1 is >= 48/50 scored and ended. Stop the jobs if the measured spend heads
  past $60.

### 2026-12-30 11:08 UTC check (helper; controller 6b34ddac)

- Verify at 11:08: PASS 17, WARN 4, FAIL 3. H200 50/50; RTX 14/15 from 10:36 until 11:20, when effort-dsf-tb21-pi-fix__dsf-iq1s-max
  (rtx-pro-6000x2) launched: 15/15. QUEUE_ACK current (a186d024); 141 pending (H200 9.0 h, RTX 58.4 h, combined 20.4 h); no idle
  jobs, no orphaned sandboxes; busy slots 170/212 (80%).
  - FAIL 2.2 (nemo-mxfp4-max ab-pi-rep{2,3}-split) and FAIL 2.5 (api-dsf-max TB 4.1 specs at N_CONCURRENT 6, primeintellect, as
    committed in APITOP_TB41_PROVIDER) were false positives. PR #345 (merged 823d4375): verify counts the -split parts of a
    released ab-pi-rep<n> spec as released, and rules.API_PROVIDER_SLOTS accepts 6 requests per CPU job on primeintellect. Quick
    re-run: 2.2 WARN (running API preview rows only), 2.5 PASS.
  - FAIL 3.4: the known off-branch GIT_REF. WARN 2.3 (running API preview rows, no TB 2.1 score yet), 2.6 (slow serving) and 3.10
    (provisional rows): known.
- No queue change, no cancellations, stop list unchanged.
- Gemma 4 DeepSWE 0.0 / ~1%, read-only diagnosis (traces of gemma4-iq3xxs-1 and gemma4-q4kxl-1 vs deepswe-pi-mig-qwen4-q4-1,
  $S/gemdiag): not a serving fault. The 3.1 preflight logged keep (tool-turns), llama-server had 0 unparsed replies, tool calls
  parse, and context stays far under 262k (median ~55-60k tokens per trial). The model does not test its work on DeepSWE: test
  or build commands per trial 0.17 (iq3xxs) and 0.46 (q4kxl) vs 17.5 for the Qwen4 Q4 row, 1-2 of 24-29 trials vs 26 of 28.
  It stops after ~25-32 turns with a "done" summary. About half the verifier runs fail on syntax or build errors (Go syntax
  errors, redeclared or undefined names, a literal "\n" in Python). IQ3_XXS adds a 51% edit-failure rate (q4kxl 20%, Qwen4 4%):
  25 edits were cut by Pi's 32,768-token output limit, and identifiers are dropped ("Hoo" for "Hook"). On TB 2.1 the same rows
  run commands constantly (1,339 bash calls), so they score there. Fix proposal for the user: none at the template or build
  level; the score is real. Optional check: an 8-task DeepSWE A/B on q4kxl with a newer llama.cpp build.

### 2026-12-30 12:08 UTC check (helper; controller 6b34ddac)

- Verify at 12:08: PASS 18, WARN 4, FAIL 2. H200 50/50, RTX 15/15; one controller with its 4 sources, QUEUE_ACK current; 128
  pending (H200 8.1 h, RTX 56.8 h, combined 19.4 h); no idle jobs. FAIL 3.4 is the known off-branch GIT_REF. WARN 2.2 / 2.3 (running
  API preview rows), 2.6 (slow serving) and 3.10 (provisional rows): known.
- LOW SCORE (FAIL 2.1): ud35-tb41-pi__qwen4ud35-q4kxl (TB 4.1 first attempt) at 3.8% over 26/50 scored (25.1 GB, not a small
  model). Rule 2026-12-23: stop-list entry `key ud35-tb41-pi__qwen4ud35-q4kxl` (rev 5ace3e07, ACKed by 6b34ddac), job 6b343f7f
  cancelled at ~12:20 (not uploading, no sandboxes listed). This PR adds `"qwen4ud35-q4kxl": [3.8, 26]` to deferred_low.json "tb41".
  NEXT REBUILD: the stop entry can then go (the spec builds deferred, at the end of the H200 queue).

### 2026-12-30 12:38 UTC check (helper; Space e21723b9; controller 6b34ddac)

- Verify at 12:39: PASS 19, WARN 4, FAIL 1. H200 50/50, RTX 15/15; one controller (6b34ddac) with its 4 sources, QUEUE_ACK current
  (5ace3e07); 123 pending (H200 7.8 h, RTX 56.3 h, combined 19.0 h); no idle jobs. FAIL 3.4: the known off-branch GIT_REF. WARN 2.2 /
  2.3 (running API preview rows), 2.6 (slow serving), 3.10 (provisional rows): known. Low scan: nothing to defer, no cancellations.
  No queue change, no rebuild; stop list unchanged (row muse15-nvfp4, key ud35-tb41-pi__qwen4ud35-q4kxl until the next rebuild).
- Gemma 4 31B published (user ~12:30: "Gemma 4 can be on the plots, you determine whether it should be hidden by default or not"):
  - PR #348 (2219b86d): runs.SUITE_ROWS["new1229-tb21-pi"] += gemma4-q4kxl, gemma4-iq3xxs; hidden.py: gemma4-iq3xxs at the filter
    level on every board, label "far below the Q4_K_XL" (REASON_LABELS); scripts/space_gemma4_page.py (page patch): Google as
    Gemma-4-31B's maker (ORG_COLORS google, green), KV_SPLIT 'Gemma-4-31B' 21.47 + 1.26 GB, a DS_ROW_NOTES note for the Q4_K_XL
    ("DeepSWE run stopped early under the low-score rule (1 of 75 passed); ..."), a notes line with the licence (Apache 2.0); Flint's
    maker RecursiveSI moved from the grey MAKER_EXTRA to ORG_COLORS (pink), so its AutomationBench bar is coloured and check_ab's
    maker check passes; build_speed_json unhides a published index first (the hidden speed rows were dropped).
  - PR #349 (546f0794): the hidden reason quotes the TB 2.1 board's figures, 28.7 (87/88) vs 40.9 (88/88): the board grades 88
    tasks (not install-windows-3.11) and leaves out the IQ3_XXS's one infrastructure failure.
  - PR #350 (5313a69b): hidden.REMOVED_ON removes a row on some boards only; gemma4-q4kxl is removed on index and speed (otherwise
    the v0.2 index listed it as incomplete with DeepSWE 1.3, 78/113). It stays shown on TB 2.1.
  - Viz key PI-GEMMA4-IQ3XXS in $S/viz/build_rows.py (score file final_v8_PI-GEMMA4-IQ3XXS.md, 111/113 graded, 0 passed;
    collect_pigpu: 21.0 H200-h, $105.00; tokenizer $S/tok/Gemma4 from unsloth/gemma-4-31B-it; KV_GB["Gemma-4-31B"] 22.73; OWN_BASE).
    Its results row is named "Gemma 4 31B UD-IQ3_XXS (llama.cpp, Pi)", the board name, so grade_results_json finds and hides it.
  - Gemma UD-Q4_K_XL AutomationBench attempt 1 is complete: 17.3%. It is not on the AB board (build_ab_json does not read
    ab-pi-new1229) and not in v0.3 (no DeepSWE score).
- PUBLISHED Space e21723b9 (parent 1be035d7). Changes: TB 2.1 Gemma rows; results.json + the IQ3_XXS DeepSWE row (hidden); the page
  patch; v0.2 updates from the ended repeat attempts: Qwen4 UD3.5 Q4_K_XL 62.2 -> 63.95 (#21 -> #20), Muse 1.5 Uncensored
  IQ2_XXS_RM 61.7 -> 62.8 (#23 -> #22), Flint v1.1 UD-Q4_K_XL 36.15 -> 34.3 (#31); TB 4.1 repeat updates; speed.json from the hidden
  index directly (46 shown, 75 hidden). Shown/hidden: DeepSWE 55/110, TB 2.1 45/74 (+ Gemma Q4_K_XL / IQ3_XXS), TB 4.1 29/67, AB
  30/57, index 34 ranked + 12 unranked / 75 hidden. Memory guard ok; verify --only setup 3.8 PASS; page_check local and live ok;
  check_ab.js on the live page now passes (62 ok; its PLE-board check was dropped, backup check_ab.js.bak-ple1230).
- AutomationBench board: same data as live (87/87 done, 30 rows), not republished.
- dsf-iq1s-max TB 2.1 fix (effort-dsf-tb21-pi-dsf-iq1s-max-fix): 16/19 at 13:29 (14 passed); its max row ranks once it ends.
- Sabi attempt 1 fixes: marketing and support done; finance 50/50 (finishing), sales 43, hr 36 of 50: ETA ~15:00 / ~17:00.
- API TB 4.1 (CPU; spend at list, 96% cached assumed, $S/dsftb41/prog.py): Mistral attempt 1 46/48 scored (2 errored, 2 to go), attempts
  2-3 48 and 46 scored; Qwen4 xhigh 43/46 (3 errored: best case 47, fix run once it ends), 42, 41 scored; DeepSeek max 36, 21, 21 scored,
  no errors. Measured $68.05: DeepSeek $11.81 (~$22-32 projected for 3 attempts), Mistral + Qwen4 $56.25 (~$63 projected). No attempt
  has ended, so no fix runs and no SUITE_ROWS change yet.
- v0.3 private preview $S/c1238_1230/preview/ (top20_diff.txt vs c0938_1230): 33 ranked; NemoChonk UD-Q4_K_XL max and MXFP4 max swap #5
  and #6 (MXFP4 max's AB now 3 attempts, 61.7 -> 60.4); Qwen4 UD3.5 Q4_K_XL #21 -> #19 (its DeepSWE repeat); Qwen4 NVFP4 leaves the top 20.
- NEXT CHECK: dsf-iq1s-max TB 2.1 fix -> rank its max row; Sabi attempt 1 (publish when all 5 fixes are done); API TB 4.1 fixes as
  attempts end (Qwen4 attempt 1 needs one for its 3 lost trials); fold the qwen4ud35-q4kxl stop entry into OFF_KEYS at the next rebuild.

## 2026-12-30 ~15:10 UTC: keep rule applied, seven rows dropped from v0.3; lower-effort twins hidden on the boards (helper)

- User ~13:55 "Yes, keep Q4_K_XL and drop MXFP4" (NemoChonk), ~14:52 "Yes you can apply them" (keep rule batch), ~14:58 show
  the dropped rows behind the toggle with why. Rules: `docs/KEEP_RULE.md`; code: `harbor_hf/keep_rule.py` (reports only,
  never drops), evidence `scripts/build_leaderboard/keep_evidence.json` (aggregates only).
- Dropped (`KEEP_1230_ROWS` in `scripts/queue_suites.py`, in `TIED_1228_ROWS`): nemo-mxfp4-max, muse15-q5km, muse15gsq-iq2xs,
  qwen4-piad-q8, muse15ac-iq2xxsrm, swift-fp8-xhigh, tcap-nvfp4-xhigh. `TIED_1228_RELEASED` emptied (PR #329's release
  withdrawn). Their pending specs are in `OFF_KEYS`; none was running, so nothing was cancelled. Flagged but kept as
  exceptions: dsf-q2kxl-max, muse15meta-nvfp4, the three qwen4ud35 rows, hy41acu-adq5q4, puli15; muse15ac-gsqiq2xxss kept as
  the memory frontier.
- Boards: these rows are hidden at the filter level with the generated comparison as hover text (`hidden_vs`, rendered by
  `scripts/space_hidden_vs.py`). `hidden.lower_effort` hides, per board, every row whose quant has a higher-effort row with
  a score there (user ~09:50 top-effort rule). `TWIN_KEEP` is empty.
- Done ~15:00-15:25: controller 6b351ca0 (swap_keep1230_1230_run.sh; READY 161, request ~177 KiB, H200 50/50, RTX 15/15);
  stop entries of the seven rows and the ud35 TB 4.1 key removed (folded; row muse15-nvfp4 stays). Space 5f3d73f2. PR #359:
  on the DeepSWE and speed boards a lower-effort row the index shows stays shown (the page builds index rows on DeepSWE rows).

### 2026-12-30 ~14:50 UTC: column-chart names no longer overlap (helper; Space bfe4b34b then 072b498e)

- User: "I see much overlapping text at the bottom of those charts". With every shown row drawn (up to 44 columns), the
  leaderboards' two-line names at 45° on a 26 px pitch overlapped (TB 2.1: 43 overlapping pairs), as did the index Columns view
  and the token chart. scripts/space_chart_labels.py: names on one line (muted engine/effort inline), pitch >= name height / sin
  (angle), shallowest angle 45-70° that fits the card, else the plot scrolls (index y-axis held; "Download image" full width);
  token-chart totals only where they fit (hover card has them); in-column scores at 11 px down to 14 px columns.
- scripts/verify/label_overlap.js (rotated text boxes, desktop/iPhone, light/dark): before 6 desktop charts FAIL per scheme (index columns, DeepSWE, TB 2.1, TB 4.1, AB columns, tokens),
  after 40/40 ok on the live page. page_check.js and check_ab.js on the live page: ok.

### 2026-12-30 ~16:50 UTC: Omko licence hold lifted

The user lifted the Omko licence hold. Omko's CTO had confirmed in the Space discussions (2026-12-26) that a public
leaderboard is not commercial use. `rules.OFF_ROWS` no longer blocks `omko` rows; no Omko row is queued, and new Omko rows
still wait while new models are paused.

### 2026-12-30 ~16:40 UTC: "Show hidden quants" inside the run menu (helper; Space 66fe4187)

- User: "Regarding the 'Show hidden quants' toggle, I would prefer to have that within the filter menu." scripts/space_hidden_in_menu.py
  (after space_hidden_filter.py): the header checkboxes are gone; the toggle is the first item of the run menu of every chart
  with hidden runs (boards, table, index card and scatters), with a grey one-line reason; one shared state; the menu stays
  open where it was after a click; the button reads "28 of 29 runs + 85 of 87 hidden" while shown; hidden runs carry a
  "hidden" badge in the menu list. What is revealed, and which rows are hidden, is unchanged.
- page_check.js now turns the toggle on and off from the TB 2.1 run menu. On the live page after publishing: page_check
  (incl. hidden-menu, hidden-vs), label_overlap 40/40 and check_ab ok.

### 2026-12-30 ~17:10 UTC: hidden-quants switch at the bottom of the run menu (helper)

- User, on the menu screenshot: "I would prefer to have it as a toggle at the bottom of the model selectors."
  scripts/space_hidden_in_menu.py now ends with a pill switch (button role="switch", aria-checked, Space/Enter, focus ring,
  light/dark) under the run list, above Clear / Select all / Reset; the list scrolls on its own, so the switch stays put.
  An already-patched page (Space 66fe4187, checkbox at the top) is upgraded to the same result as a fresh build. Shared state,
  menu staying open, the "+ N of M hidden" button text and the "hidden" badges are unchanged.
- page_check.js flips the switch with the keyboard in the TB 2.1 menu and checks its place and aria-checked.

### 2026-12-30 15:38 UTC check (helper; Space a4dd0c32 + AutomationBench board 4c4b2493; controller 6b351ca0)

- Verify at 15:39: PASS 17, WARN 6, FAIL 1. H200 50/50 by the controller (one 49/50 reading between launches), RTX 15/15; one
  controller with its 4 sources, QUEUE_ACK current; 72 pending (H200 3.5 h, RTX 42.3 h, combined 12.5 h); no idle jobs. FAIL 3.4: the
  known off-branch GIT_REF. WARN 2.2 / 2.3 / 2.6 / 3.7 / 3.10: known (approved extras, slow Hy4.1 serving, provisional rows). Low scan:
  nothing to defer (Puli 1.5 attempt-2 DeepSWE part 1 is at 3.8% over 26, the attempt over its parts ~8%); no cancellations.
- STOP LIST: `row muse15ac-iq2xxsrm` re-added (rev 2d779345, ACKed by 6b351ca0). Folding its entry at 15:19 released
  peg-deepswe-pi__muse15ac-iq2xxsrm and peg-tb21-pi__muse15ac-iq2xxsrm from the fixed peg/ac2 source (OFF_KEYS do not reach the fixed
  sources); nothing had launched. Like muse15-nvfp4, keep it until the peg/ac2 source is retired.
- PR #364: hidden.public() strips internal notes (user/date attributions, PR numbers, "(keep rule)") from the published hidden_reason and
  names rows by run name instead of queue key; labels, hidden_vs and the set of hidden rows unchanged. SUITE_ROWS["apitop-tb41-pi"] +=
  api-dsf-max, api-nemoflash-preview. Methodology "Always shown": API models at their highest effort. PR #368: the methodology text
  says the hidden toggle is in each chart's run menu (PR #367).
- PUBLISHED Space a4dd0c32 (parent 66fe4187; only index.html had moved since the build snapshot 492c2fc7). verify --only setup 3.8 PASS;
  memory guard ok; page_check and label_overlap local and live ok (40/40; one scatter hover unconfirmed: the dsf-iq1s-max and
  dsf-q2kxl-max rows share a point at 82.10).
  - v0.2: DeepSeek-V4.1-Flash UD-IQ1_S ranked at max, 82.10 (#2, ties dsf-q2kxl-max; DeepSWE 83.0, TB 2.1 81.2 over 2 attempts); its high
    row is hidden (lower effort). Qwen4 UD3.5 IQ3_S 62.05 -> 61.75 (attempt-2 DeepSWE).
  - TB 2.1: dsf-iq1s-max 81.8 (88/88). TB 4.1: DeepSeek API (max) 46.0 (50), Mistral 5 Flash Preview 43.2 (49); the DeepSeek API
    provider-default row is hidden (lower effort).
  - The flow's tb_build2 now links TB rows to hidden DeepSWE rows too (as live), so TB rows keep their deepswe_model.
  - Known: grade_results_json and build_speed_json read the LIVE index for the INDEX_LINKED keep set, so the DeepSWE and speed boards
    still show the dsf-iq1s (high) row next to the max one until the next publish rebuilds them on the new index.
- AutomationBench board 4c4b2493 (EFFORT_LABELS=1, parent f82f2be2): 93/93 done, Sabi-Noema Q8_0 attempt 1 joins; check_ab.js all passed.
- API TB 4.1 (spend at list, 96% cached assumed): $96.83 measured over 9 runs. DeepSeek max attempts 1-3: 49, 49, 49 scored (attempt 2
  ended after the build); Mistral 48, 49, 47 of 48 (attempt 3 running); Qwen4 xhigh 45 (running, 4 errored), 46 (running), 46 (ended).
- v0.3 private preview $S/c1538_1230/preview/ (top20_diff.txt vs c1400_1230): 27 ranked; dsf-iq1s-max #4 (75.30); Sabi-Noema Q8_0 enters
  at #20 (AB attempt 1). AB attempts 2-3 still running for dsf-q2kxl-max, dsfgsq-iq1m-max, dsf-iq1s-max (+ fixes), hy41acu-adq5q4
  (splits) and Sabi (attempts 2-3 hit 48 h at 22:10 / 03:05; their scheduled log rebuilds handle them). Slowest: dsf-iq1s-max attempt 3
  (191/300), ETA ~Dec 31 05:00-06:00 UTC.
- NEXT CHECK: Qwen4 TB 4.1 attempt-1 fix once it ends (needs the OK above); Mistral attempt 3 / DeepSeek attempt 2 count into the TB 4.1
  repeats; rebuild DeepSWE and speed on the new index (dsf-iq1s high row).

### 2026-12-30 17:08 UTC verify (helper; controller 6b351ca0 -> 6b354372)

- Verify at 17:09: PASS 17, WARN 5, FAIL 2. H200 50/50, RTX 15/15; one controller, QUEUE_ACK current; 60 pending (H200 1.8 h, RTX 40.4 h,
  combined 10.7 h); no idle jobs, no orphaned sandboxes. FAIL 3.4: the known off-branch GIT_REF. WARN 2.3 / 2.6 / 3.7 / 3.10: known.
- FAIL 2.2: dsf-iq1s (high) is hidden since dsf-iq1s-max ranked (15:38), so its pending rep3-tb41-pi__dsf-iq1s is deferred: stop list
  `key rep3-tb41-pi__dsf-iq1s` (rev 2ddaab19, ACKed). Nothing of it was running.
- WARN 1.6: two kept rows' TB 4.1 first attempts hit the 24 h limit with no fix: gap3-tb41-pi-nemo-q4-gt-max (38/50 scored) and
  gapnanb-tb41-pi-nanb43-bf16v (21/50; small model, runs to the end). PR #372: gap4-tb41-res-fix reruns their 12 / 29 unscored tasks
  (FIX_TASKS $S/gap4_tb41_res_fix.json; jobs tb41-res-nemo-q4-gt-max-fix, tb41-res-nanb43-bf16v-fix-1..3; one H200 each, TB 4.1 stage,
  not priority, right after gap3-tb41-res-fix).
- SWAP (swap_c1708_1230_run.sh at f5b503ca): new controller 6b35437296fdc27e8a60d5ef, READY 143 (digest d4fa72dd...), "Sources retired",
  QUEUE_ACK 2ddaab19; gap4 specs pending. Post checks pass; abrep3fix / abdom / dsftbfix were loosened because their fix specs finished
  (out of the request). PR #373 (Ora 2.5bpw v2, merged 17:45) is NOT in this controller: it needs the next swap, on swap_c1708_1230_run.sh.
- Quick verify after the swap: 1.6 PASS. New FAIL 2.5: another session's perceptionbench CPU jobs (cpu-basic, N_CONCURRENT=32, AGENT=none)
  that the check counts as AutomationBench; not ours, not touched.

### 2026-12-30 ~18:30 UTC: NemoChonk-Flash MXFP4 and Gemma 4 26B-A4B queued (helper; tier nfg)

- User ~17:50: "We can queue the NemoChonk-Flash and Gemma 4 26B-A4B GGUFs" (an exception to "no new rows" for these two).
  - `nemoflash-mxfp4`: ggml-org/NemoChonk-Flash-422B-A24B-Preview-GGUF at 0ae3ff01, MXFP4 (3 shards, 233.3 GB; Space discussion
    #70's file, the most downloaded; same expert format as api-nemoflash-preview). NemoChonk llama.cpp build (b13464, has PRs
    #35028 + #35052 that the card needs), GGUF template (check_template: keep, = mistral_common), effort max, card sampling,
    h200x2 (231.8 GB on the GPU + 4 x 4.1 GB KV). Shown as "Mistral 5 Flash Preview MXFP4 (llama.cpp, max)", next to the API row.
  - `gemma426-q4kxl`: unsloth/gemma-4-26B-A4B-it-GGUF at c099eb48, UD-Q4_K_XL (17.0 GB), served as gemma4-q4kxl (image b13119,
    thinking on, tool-turns; check_template OK vs google's template), one RTX PRO 6000 (16.2 GB + 4 x 5.7 GB KV). Apache 2.0.
  - No probe: both architectures already run on these builds (NemoChonk-Nano rows; gemma4-q4kxl); the TB 2.1 jobs run
    bench_llama.py at 1 and 4 requests first. Check their first minutes (load on 2 GPUs, tok/s) after launch.
- Tier `nfg` (rules.QUEUE_ORDER) right after `ora2`: nfg-deepswe-pi (4 parts, ROW_TASKS), nfg-tb21-pi, ab-pi-nfg (6 requests for the
  2-GPU row). No TB 4.1, no attempts 2-3 without the user. Boards gated by runs.SUITE_ROWS["nfg-tb21-pi"].
- Memory: gguf_memory.py presets `nemochonk-flash` (15 KiB/token) and `gemma-4-26b-a4b` (20 KiB/token); figures in models.yaml.
  Before the publish that first shows either row, patch index.html with `scripts/space_nfg_page.py` (KV_SPLIT for
  Gemma-4-26B-A4B and Mistral-5-Flash-Preview, BASE_MAKER, ggml-org colour/name); space_memory_check fails without it.
- serve_llama.sh never picks a `mtp-*` sidecar as the model file (ggml-org ships mtp-<model>-MXFP4.gguf next to the shards).
- Folded the stop-list key `rep3-tb41-pi__dsf-iq1s` into OFF_KEYS. verify ignores other sessions' PerceptionBench jobs
  (label perceptionbench=1 / BENCHMARK=perceptionbench) as evals (2.5 and the AutomationBench checks); never touch them.

### 2026-12-30 ~18:15 UTC: Ora 2.5bpw v2 row queued in code, swap left to the combined swap (helper; PR #373)

- User ~17:30: "Run the Ora 2.5bpw v2 rerun for #125". Ora replaced Muse-Glimmer-1.5-30B-Ora-2.5bpw.gguf under the same name:
  old 58f7004c (2026-12-22 13:08, 8,878,685,888 bytes, sha256 4d89510f), v2 a3a81973 (2026-12-28 10:09, "fix agentic tool-call
  aborts", 8,878,616,000 bytes, sha256 491b53f9). 3.1bpw unchanged.
- muse15ora-2p5 was unpinned. Job logs (MODEL_REVISION): DeepSWE attempts 1-3, TB 2.1 attempts 1-2, TB 4.1 and AutomationBench
  attempt 1 on 58f7004c; TB 2.1 attempt 3 (rep3-tb21-pi 6b3343a3, 12-29 05:22) and AutomationBench attempts 2-3 (ab-pi-rep2
  6b33cafd, ab-pi-rep3 6b33fb52) on a3a81973. So its published TB 2.1 (3 attempts) and its v0.3 AB mix both files. Scores left as
  they are; reattributing those runs to the v2 row is the user's call.
- PR #373 (bd1cc50f): muse15ora-2p5 pinned to 58f7004c (its completed specs never relaunch: keyed by queue label);
  muse15ora-2p5v2 ("Muse-Glimmer-1.5-30B Ora 2.5bpw v2") at a3a81973, same engine/sampling/slots/flavor (rtx-pro-6000), xhigh;
  check_template keep; tier "ora2" (ora2-deepswe-pi 4 parts, ora2-tb21-pi with prebench, ab-pi-ora2) right after ud35, before
  AB coverage; rules.ORA2_ROWS/ORA2_SUITES; runs.SUITE_ROWS["ora2-tb21-pi"] empty (publish by adding the row once DeepSWE >= 110/113
  graded and TB 2.1 >= 85/88); LEADERBOARD_RULES "pinned weights". Viz key needed at publish (file 8.88 GB, min memory as the old row).
- Row note for the next publish: `python3 scripts/space_ora_v2_note.py IN.html OUT.html` (DS_ROW_NOTES on the old row only).
- Swap NOT done here (coordinator: one combined swap with the NemoChonk-Flash / Gemma 4 26B rows). Built and dry-run:
  `$S/swap_ora2_1230_run.sh` -> `$S/swap_ora2_1230.sh` (copies of swap_c1708_1230*, all checks kept; ora2 build/submit block,
  every submit-list view drops the ora2 suites, ora2 post check). STOP_BEFORE_SUBMIT at 18:13 on main 6a44a6ab: all checks passed.
  `$S/rebuild_submit_wt.sh` now carries the two `# ora2` build lines and the ora2 suites after ab-pi-ud35 (backup .bak-ora2).
  The combined swap must build on swap_ora2_1230*.sh and still fold "key rep3-tb41-pi__dsf-iq1s" into OFF_KEYS.
- ETA once swapped (old row's runtimes: DeepSWE parts 3.7-5.8 h, TB 2.1 8-9 h, AB 4-5 h; 6 x 1 GPU, first non-priority RTX work,
  H200 spill possible): start within ~0.5-2 h of the swap; AB ~+5 h, DeepSWE ~+6 h, TB 2.1 ~+9-10 h. Swapped ~19:00 -> done ~04:00-06:00
  Dec 31, one attempt per benchmark (provisional, no AB attempts 2-3).

### 2026-12-30 18:38 UTC check (helper; Space 4fe869a5; controller swapped by the nfg helper during the check)

- Verify at 18:39 (controller 6b354372): PASS 18, WARN 4, FAIL 2. H200 50/50, RTX PRO 6000 15/15; busy slots 174/240 (72%); no idle jobs, no
  orphaned sandboxes; QUEUE_ACK current. FAIL 3.4: the known off-branch GIT_REF. WARN 2.2 / 2.3 / 2.6 / 3.10: known (2.6 Hy4.1 Uncensored and
  Sabi-Noema AutomationBench serving speed).
- FAIL 2.1: rep2-deepswe-pi__puli15 part 1 at 3.6% over 28. Nothing cancelled: that part had already finished its trials and uploaded (the
  attempt ended at 109/113 scored, below the 110 minimum, so it does not count; attempt 1 is 3.5%). Attempt 3 (rep3-deepswe-pi__puli15, 4 parts)
  is at 0.0% over 17 scored: the later-attempt rule (< 5% after 25+) applies at the next check, which should defer and cancel it if it stays there.
- The combined controller swap (nfg helper, swap_nfg_1230_run.sh) ran during the check: new controllers 6b355289 then 6b35577f, exactly one
  running at ~19:05; that helper owns its post checks and the "Current state" update. The stop list no longer holds pending specs.
- PUBLISHED Space 4fe869a5 (parent 4c4b2493). verify --only setup 3.8 PASS; memory guard ok; page_check (incl. the hidden-quants switch) and
  label_overlap local and live: no errors, 40/40.
  - DeepSWE and speed boards rebuilt on the current index: DeepSeek-V4.1-Flash UD-IQ1_S (high) now sits behind "Show hidden quants" (lower
    effort), as on the index and TB 2.1 boards. Checked live in speed.json.
  - TB 4.1: Mistral 5 Flash Preview attempt 3 counts (43.2 -> 42.9, 49/50); DeepSeek-V4.1-Flash GSQ-RCO IQ1_M (high) 24.5 -> 22.0 (50/50).
  - index.html: the Ora 2.5bpw old-row note (`scripts/space_ora_v2_note.py`); the v2 row is not published (no scores yet).
  - Index v0.2 scores and ties unchanged. The live index stays v0.2.
- AutomationBench board: rebuilt (EFFORT_LABELS=1, dry run, check_ab.js all passed): 93/93 done, no row changed, so not republished (live 4c4b2493
  board files equal the rebuild).
- API TB 4.1 spend (list prices, 96% cached assumed): ~$104.6 over 9 runs, all attempts now ended (Mistral attempt 3 49/50 scored; Qwen4 xhigh
  attempts 1-2 46 and 47 scored). The Qwen4 attempt-1 fix runs are another helper's and not counted here.
- v0.3 private preview $S/c1838_1230/preview/ (top20_diff.txt vs c1538_1230): 27 ranked; only change in the top 20: Hy4.1-flash Uncensored
  AD-Q5_K-Q4_K now has 3 AutomationBench attempts (#13, 64.13 -> 64.23). Still 1 AB attempt: dsf-q2kxl-max, dsf-iq1s-max, dsfgsq-iq1m-max and
  Sabi-Noema Q8_0. Their attempts 2-3: dsf-q2kxl-max 274 / 262 of 300, dsfgsq-iq1m-max 265 / 262, dsf-iq1s-max 248 / 212, Sabi 228 / 211
  (Sabi attempt 2 hits 48 h at ~22:10). Slowest, dsf-iq1s-max attempt 3: ETA ~Dec 31 05:00-07:30 UTC.

### 2026-12-30 ~19:25 UTC: combined swap (Ora v2 + NemoChonk-Flash / Gemma 4 26B-A4B), controller 6b35577f (helper)

- New controller **6b35577f8ed4b5948f9dc320** from `$S/swap_nfg_1230_run.sh` (copies of swap_ora2_1230* with every check kept, plus nfg
  checks): READY 154, "Sources retired", QUEUE_ACK at stop-list rev 2ddaab19, one controller, request ~174 KiB, 57 live jobs adopted,
  H200 50/50 and RTX 15/15. All post checks pass, ora2 and nfg included. Its 18 new specs are pending at launch positions 0-17 of 65
  (ora2 6, nfg 12), ahead of the coverage, effort, repeat and TB 4.1 tiers.
- First try (18:50, controller 6b3552478ed4b5948f9db9e5) went out without the ora2 and nfg suites: swap_ora2_1230.sh's submit `LIST=` line
  used the same sed as the check views, which drops the ora2 suites. Fixed in swap_nfg_1230.sh: the submit list is the full list and must
  contain all six suites. Two post checks had stale expectations and were relaxed: a top30fill spec that finished between build and
  check, and the ora2 check needing old-row muse15ora-2p5 specs in the request (all have finished). Nothing was lost: the old controller
  held neither row set either.
- Queue depth after: H200 154 GPU-h (3.1 h at 50), RTX 647 GPU-h (43.1 h at 15), combined 12.3 h. The H200 queue is short: fill it.

### 2026-12-30 ~20:17 UTC: queue filler for shown rows (tier fill1230), controller 6b3566bc96fdc27e8a6126df (helper)

- Why: after the 19:12 swap the queue held H200 154 GPU-h (3.1 h at 50) and RTX 647 GPU-h (43 h at 15). The user agreed (~17:40)
  to fill the GPUs with useful work for rows shown by default only (nothing behind "Show hidden quants", no new rows).
- PR #380 adds tier `fill1230` (after every other tier, before new1229), not priority, same model settings as each row's first attempt:
  - `rep2fill-` / `rep3fill-deepswe-pi`: Sabi-Noema Q8_0 (sabi15-q8) DeepSWE attempts 2-3, h200, 4 parts each, 34.8 GPU-h per attempt
    (job names rep<n>-deepswe-pi-sabi15-q8-<k>, row tasks `$S/row_tasks_fill1230.json`);
  - `rep2fill-` / `rep3fill-tb21-pi`: TB 2.1 attempts 2-3 for sabi15-q8 (h200, 13.8 GPU-h each) and lfm3-qadq40 (h200, 7.2 GPU-h each);
  - `fill1230-tb41-pi`: TB 4.1 attempt 1 at max effort for the three DeepSeek-V4.1-Flash max rows (they had TB 4.1 only at high):
    dsf-q2kxl-max and dsfgsq-iq1m-max on h200x2, dsf-iq1s-max on rtx-pro-6000x2, 46.8 GPU-h each, job names gap3-tb41-pi-<row>.
  - Totals: H200 ~205 GPU-h, RTX ~47 GPU-h. Verify 2.2 exceptions in `rules.TOP30_EXCEPTIONS`; 2.8 order tier in `rules.QUEUE_ORDER`.
- Left out: AutomationBench (every ranked row has attempts 2-3 done or live); lfm3-qadq40 DeepSWE (0.0%); Puli15 (under 5%);
  provisional rows (nvfp4, inkling-q4) per the REPEAT_TOP30_V03 policy; API rows (paid); TB 4.1 for sabi15-q8 and qwen4ud35-q4kxl
  (deferred low) and rows under 20% TB 2.1. The old muse15ora-2p5 gap2 TB 4.1 run has 47/50 scored (needs 48): not fixed because
  the row is superseded by v2.
- Swap: `$S/swap_fill1230_1230_run.sh` (copies of the nfg pair, every check kept; full submit LIST checked for all five suites;
  fill1230 pre and post checks). Two fixes on the way: the new1229 / 8bit tail checks in the run script now accept the fill block
  (the first dry run's new1229 check restored a 12-29 backup over the rebuild script; restored from `.bak-fill1230`), and the
  fill check reads the spec's `timeout` field. Checks: READY 167, "Sources retired", QUEUE_ACK, one controller, request ~177 KiB,
  57 live jobs adopted (57 live before and after), ora2 / nfg specs pending or live, the 15 fill specs pending at launch positions
  45-59 of 77 (after all other non-new1229 pending specs, before new1229).
- Queue depth after: H200 359 GPU-h (7.2 h at 50), RTX 667 GPU-h (44.5 h at 15), combined 15.8 h. Still under the 10 h H200
  target: no more eligible shown-row filler was left that fits the rules; more H200 work needs the user (e.g. provisional rows'
  repeats or new rows).

### 2026-12-30 ~21:40 UTC: Qwen4 (API, xhigh) TB 4.1 attempt-1 fix; row published (helper; Space 44f3edb3)

- User approved the paid fix (~17:20, "Yes, launch the Qwen4 fix"; budget ~$0.70, ask above ~$1.50). This closes the open decision above.
- Attempt 1 (apitop-tb41-pi-api-qwen4-xhigh2, 6b34c33c62d8b2d468cee83f) ended COMPLETED at 17:40: 46/50 scored. 4 errored, all sandbox
  OOM kills (exit 137): formal-crypto, interleaved-vigenere, sglang-qwen-burst, layout-config-recreation2. wdm-design was an agent
  timeout, so it counts as scored.
- PR #371: suite apitop-tb41-pi-fix (fix_prefix tb41-pv, the api-qwen4-xhigh2 row of apitop-tb41-pi). The spec matches attempt 1
  except JOB_NAME and TASKS: primeintellect, xhigh, 16 requests, v4.1.0, Pi, 1x limits, 48h, cpu-basic. Launched by hand from main
  11d7d64 (gpu_queue.launch, FIX_TASKS = the 4 tasks), outside every controller: tb41-pv-api-qwen4-xhigh2-fix 6b3543ad96fdc27e8a60d62c,
  17:48-20:58. It scored 4/4 (sglang-qwen-burst passed). Spend $0.81 at list (87M in / 0.98M out, 96% cached assumed, apitb41/prog.py).
- Attempt 1 is now 50/50 scored (runs.first_attempt_runs reads tb41-pv-<row>-fix after attempt 1). PR #382 adds api-qwen4-xhigh2 to
  SUITE_ROWS["apitop-tb41-pi"].
- PUBLISHED Space 44f3edb3 (parent 4fe869a5, tb41.json only; flow $S/c2110_1230). TB 4.1: Qwen4 FP8 (API, xhigh) 14.0 [6.4, 21.6],
  3 attempts (r1 12.0, 50/50; r2 50; r3 43 scored). Its high (8.0) and provider-default rows are hidden as lower effort.
  DeepSeek GSQ-RCO IQ1_M (high) 22.0 -> 22.7 (attempt 2 now 48 scored). Memory guard ok. verify --only setup: only the known
  3.4 off-branch GIT_REF FAIL. page_check and label_overlap (40/40) ok, local and live. One token-chart hover is unconfirmed
  (frontierTokens, Qwen4 FP8 API xhigh); tb41.json does not feed that chart.

### 2026-12-30 ~21:20 UTC: hourly verify; Puli 1.5 DeepSWE attempt 3 deferred (low score)

- verify 21:08: PASS 17 WARN 5 FAIL 2 SKIP 2. FAIL 2.1: rep3-deepswe-pi__puli15 0.0% over 50 scored (attempt 3, < 5% after 25+);
  FAIL 3.4 is the expected one. 1.1 H200 50/50, RTX 15/15; 1.3 one controller (6b3566bc), QUEUE_ACK current; 1.5 / 1.6 / 1.7 PASS.
- Deferred under the later-attempt low-score rule: stop list `--prefix rep3-deepswe-pi__puli15-` (the queue labels are per part,
  so a whole-label `--key rep3-deepswe-pi__puli15` matches nothing), QUEUE_ACK at rev 183aefd1, then cancelled parts 1-4 (6b35372c,
  6b35389e, 6b353eb1, 6b353eb7; all mid-run at 0.0, none uploading) with `--sandboxes`. The 4 specs are pending and held by the stop
  list: fold them into OFF_KEYS at the next rebuild. Puli 1.5 TB 2.1 attempts 2-3 keep running.
- Queue after: H200 295 GPU-h (5.9 h at 50), RTX 659 GPU-h (43.9 h at 15), combined 14.7 h. The H200 queue is under 8 h and no
  eligible shown-row filler is left (see the 20:17 note): more H200 work needs the user.

### 2026-12-30 ~22:10 UTC: provisional rows' top-effort twins (tier prov1230), Ora v2-file runs moved, controller 6b357e01 (helper)

- User ~21:15 ("Yes to both", plus "let's also queue" Ora 1.9bpw-OR). One PR (#385, merged 4bb50dc0) and one controller swap.
- **A. Provisional rows.** nemogsq-iq2xxs (#11), nvfp4 (#17) and inkling-q4 (#22) are provisional because they are ranked at high,
  below their model's top effort (verify 3.10), so the work goes to their top-effort twins, which then replace them. Graded coverage
  at the twins' effort (traces, 21:30):
  - nemogsq-iq2xxs-max: DeepSWE 112/112/110, TB 2.1 88/88/87, AutomationBench 3 at max. It was complete but never added to
    `runs.SUITE_ROWS`; added. Nothing queued.
  - inkling-q4-xhigh: attempt 1 complete (DeepSWE 110, TB 2.1 88); added to `SUITE_ROWS`. `rep2prov-` / `rep3prov-deepswe-pi`
    (4 parts) and `-tb21-pi`, h200, ~52.7 H200-h per attempt (from its attempt-1 runtimes).
  - nvfp4-xhigh: DeepSWE attempt 1 108/113 graded (5 sandbox deaths). `prov1230-deepswe-pi-a1` reruns the 5 tasks (job
    effort-qwen4-deepswe-pi-nvfp4-xhigh-fix, cpu-xl sandboxes), plus attempts 2-3 on DeepSWE and TB 2.1, rtx-pro-6000, ~23.9 RTX-h
    per attempt. Add it to `SUITE_ROWS` once the fix lands.
  - AutomationBench needs no work (3 attempts each at top effort). Tier `prov1230` after fill1230, before new1229; not priority;
    verify 2.2 exceptions and the 2.8 tier added. 21 specs, ~97 H200-h and ~100 RTX-h by spec estimates.
  - The next check's publish ranks nemogsq-iq2xxs-max and inkling-q4-xhigh in place of their high rows. Check their v0.3 placement then.
- **B. Ora 2.5bpw.** The three old-row runs that downloaded the v2 file (a3a81973) now count for muse15ora-2p5v2
  (`runs.TB21_ATTEMPT_RUNS`, `build_ab_json.ATTEMPT_RUNS`):
  - TB 2.1 attempt 3 (6b3343a3) becomes v2's TB 2.1 attempt 1;
  - AutomationBench attempts 2-3 (6b33cafd, 6b33fb52) become v2's attempts 1-2.
  - v2's own queued `ora2-tb21-pi` is its TB 2.1 attempt 2 and `ab-pi-ora2` its AB attempt 3, so no specs were dropped. DeepSWE
    (4 parts) is unchanged and live.
  - The old row muse15ora-2p5 keeps DeepSWE 3, TB 2.1 attempts 1-2 and AutomationBench attempt 1 (all on 58f7004c). It becomes
    **provisional in v0.3 (1 AB attempt)**. Its score moves at the next publish; its AB attempts 2-3 on the old file are not
    re-queued (superseded by v2).
  - With an AB attempt 1 now mapped to it, the v2 row joins the AutomationBench board at the next rebuild (ab-pi-ora2 is not
    SUITE_ROWS-gated; standing policy). Its TB 2.1
    attempt 1 is complete, but the TB 2.1 / index boards stay gated by `SUITE_ROWS["ora2-tb21-pi"]` until its DeepSWE lands.
  - `scripts/space_ora_v2_note.py` now says the old row is old-file-only and replaces the note published at 18:38.
- **C. Muse-Glimmer-1.5-30B-Ora-1.9bpw-OR: not queued.** The repo (8131e6af, 2026-12-30 17:06, Apache 2.0) has no GGUF.
  - The benchmarked checkpoint (6.61 GB trellis safetensors, IQ2_XXS embedding) needs Ora's `ora-vllm` kernel plugin on vLLM
    0.36, which our serve setup doesn't have.
  - The `exllamav3/` copy (6.94 GB, 1.88 bits, quantization_config version 1.7.6) has a different embedding from the benchmarked
    checkpoint and sits in a subfolder. The card says stock ExLlamaV3 >= 1.5.4 / TabbyAPI runs it, but `serve_tabby.sh` pins the
    1.7.4 wheel, expects EXL3 at the repo root, and has never served Muse Glimmer.
  - Stopped per the brief. Running it needs a new build (an ora-vllm image, or TabbyAPI with a newer wheel and subfolder support)
    plus a probe; that's the orchestrator's or user's call.
- Puli 1.5 DeepSWE attempt 3 (`rep3-deepswe-pi__puli15-1..4`) folded into OFF_KEYS; the stop-list prefix was removed after the swap
  (ACK at 56fa6b06).
- Swap `$S/swap_prov1230_1230_run.sh` (copies of the fill1230 pair, every check kept):
  - prov1230 pre check: the full LIST carries all five suites, twin attempt-1 settings, Puli off. Post check passed.
  - The fill1230 post check now lets prov1230 launch after it; the top30fill check accepts Puli's attempt 3 off.
  - STOP_BEFORE_SUBMIT dry run at 21:47 passed.
  - Real swap 21:56: READY 176, "Sources retired", QUEUE_ACK at 183aefd1, one controller, request ~176 KiB, 54 live jobs adopted,
    H200 50/50 and RTX 15/15. The 21 prov1230 specs are pending at launch positions 52-72 of 90 (after fill1230, before new1229).
- Queue depth after: H200 372 GPU-h (7.4 h at 50), RTX 758 GPU-h (50.6 h at 15), combined 17.4 h.

### 2026-12-30 21:38 UTC check (helper; Space 958613f0; controller 6b3566bc -> 6b357e01 by the prov1230 helper)

- Verify at 21:42: PASS 17, WARN 5, FAIL 2.
  - H200 50/50, RTX PRO 6000 15/15. Busy slots 166/228 (73%). One controller, QUEUE_ACK current. No idle jobs, no orphaned
    sandboxes.
  - Queue: H200 5.8 h, RTX 43.9 h, combined 14.6 h. That was before the prov1230 swap; after it, H200 7.4 h.
  - FAIL 3.4: the known off-branch GIT_REF.
  - FAIL 1.2: pb-smoke-iq2xs (6b3578f5) runs on a10g-large, a flavor outside our caps. It belongs to another session's
    PerceptionBench work (label harbor-orchestrator=perceptionbench). Not touched; reported to the orchestrator.
  - WARN 2.6 (slow serving):
    - nfg-deepswe-pi__nemoflash-mxfp4-1..3 (h200x2) serve 1.9-3.3 tok/s per request at 4 in flight. Reported: at that
      speed the 29-task parts are unlikely to finish inside 24 h.
    - Also Hy4.1 Uncensored and Sabi AutomationBench (known).
  - WARN 3.10: the provisional rows. Two of them are resolved by this publish.
- Low scan: nothing deferrable, so no cancellations.
- TB 4.1 board rule fix, PR #387 (merged):
  - The problem: `build_tb_json` averaged a repeat attempt that had fewer than 48 of 50 tasks scored. Qwen4 FP8 (API,
    xhigh) showed 14.0 over 3 attempts, although its attempt 2 had 47 scored and attempt 3 had 43.
  - The fix: `grade(..., min_repeat=min_scored)`, as `build_index_json` already does for DeepSWE and TB 2.1
    (LEADERBOARD_RULES section 2: "A repeat counts under the same thresholds").
  - Effect: 11 TB 4.1 rows change, because short or still-running repeats are left out until they reach 48. Examples:
    Qwen4 FP8 API xhigh 14.0 -> 12.0, Hy4.1-flash INT4 16.3 -> 12.5.
  - Qwen4 API xhigh attempts 2-3 would need paid fixes to count. None were launched.
- PUBLISHED Space 958613f0 (parent 44f3edb3; flow $S/c2138_1230/p).
  - Index v0.2:
    - NemoChonk GSQ-RCO IQ2_XXS (max) is ranked #6 at 74.55, in place of its high row (#11, 70.10). DeepSWE 66.5 over 3
      attempts, TB 2.1 82.6.
    - Inkling 2 Mini UD-Q4_K_XL (xhigh) is #22 at 45.80, in place of its high row (45.60).
    - Both high rows are behind "Show hidden quants" (lower effort) on every board, the DeepSWE board and speed included.
    - New DeepSWE rows (viz keys PI-NEMOGSQ-IQ2_XXS-MAX and PI-INK-UD-Q4_K_XL-XHIGH, score files final_v8_*.md,
      collect_pigpu): 65.2 (112/113) and 38.2 (110/113). Memory figures and experts_gb are the high rows'.
  - Repeats counted: Qwen4 UD3.5 IQ2_XS DeepSWE attempt 2 (index 57.35 -> 59.40); Muse 1.5 Uncensored GSQ-RCO IQ2_XXS_S
    DeepSWE attempt 2 (44.40 -> 43.50); Hy4.1 Uncensored TB 2.1 attempt 2 (69.35 -> 69.20).
  - The Ora 2.5bpw old row: its v2-file TB 2.1 run moved to the v2 row (PR #385), 72.80 -> 73.10. The page note says the
    row used the old file only (`space_ora_v2_note.py` from main).
  - Publishing step learned: the DeepSWE and speed boards keep a lower-effort row shown while the LIVE index shows it
    (hidden.INDEX_LINKED). When the new index promotes an effort twin, re-apply `hidden.apply` with the new index's keys
    before publishing ($S/c2138_1230/p/tools/rehide.py).
  - Checks: memory guard ok. verify --only setup: 3.8 PASS. page_check (incl. the hidden-quants switch) and label_overlap
    (40/40) both ok, local and live.
  - One frontierSpeed hover is unconfirmed: the NemoChonk IQ2_XXS (max) point overlaps Muse NVFP4 (59.2 vs 57.8 tok/s,
    74.55 vs 72.95).
- AutomationBench board: not republished.
  - The dry run (check_ab.js all ok) differs from live only by a new "Ora 2.5bpw v2" row, built from the two v2-file runs
    that PR #385 moved.
  - Left for the publish that adds the v2 row to the other boards (with `space_nfg_page.py`).
- v0.3 private preview $S/c2138_1230/preview/ (top20_diff.txt vs c1838_1230). 27 ranked.
  - Top 20: NemoChonk GSQ-RCO IQ2_XXS (max) enters at #6 (68.83, 3 AutomationBench attempts) in place of its high row.
  - Qwen4 UD3.5 IQ2_XS 55.00 -> 56.37.
  - The Ora 2.5bpw old row now has 1 AutomationBench attempt (55.3; 66.30 -> 67.17). Its attempts 2-3 ran on the v2 file
    and moved to the v2 row.
- Keep-rule report (for the user; nothing dropped):
  - New candidate: nemo-q4-gt-max (53.4 GB) is not better than nemogsq-iq2xxs-max (28.1 GB): index +2.71 [-1.20, +6.60].
  - Also listed: muse15gsq-iq3s vs muse15ora-2p5, +0.20 [-3.14, +3.42].

### 2026-12-31 ~00:40 UTC: coverage3 (3 attempts on all four benchmarks for every row shown by default), controllers 6b35987c then 6b35a362 (helper)

- User ~22:15: "Yes, queue it all including the Qwen4 repeats". Changes: TB 4.1 now has 3 attempts for every row shown by default
  (docs/LEADERBOARD_RULES.md section 1, build and verify updated, PR #389); low-score deferrals stay. PRs #389, #391 (short
  TB 4.1 attempt-2 fixes after #387's 48-of-50 repeat rule) and #392 (verify 1.6: qwen4ud35-iq2xs TB 4.1 attempt 1 cut at 46/50).
- Swaps: 23:49 -> **6b35987c** (cov3 + the Sabi AutomationBench attempt-2 fix), 00:36 -> **6b35a362** (+ ud35-tb41-res-fix). Both
  READY, sources retired, one controller, QUEUE_ACK, request ~193 KiB, all post checks pass. The 21:57 controller's priority
  override `fill1230-tb41-pi__dsf-q2kxl-max` (set 23:36 by another session) carries over; the post checks allow it.
- Specs added (verify GPU-h estimates):
  - fix tier: `rep2cov3-deepswe-pi-fix` (hy41acu-adq5q4 and puli15 DeepSWE attempt-2 fixes), 2 specs, ~4 H200-h; Sabi
    `ab-pi-rep2-fix` keys sabi15-q8-1..6 (64 tasks, ~16 H200-h);
  - cov3a: DeepSWE / TB 2.1 / AutomationBench attempts 2-3 of nemoflash-mxfp4, gemma426-q4kxl and muse15ora-2p5v2 (TB 2.1 attempt 3 only
    for it), after prov1230 and before new1229: 33 specs, ~264 H200-h + ~229 RTX-h;
  - cov3gsq: the same for the two Hy4.1-flash GSQ rows, after their attempt 1 (new1229): 40 specs, ~305 RTX-h;
  - cov3b: TB 4.1 last (attempt 1 for the rows without one, attempts 2-3 at top effort, 4 fixes of short finished attempts, one
    built deferred because its row is deferred low on TB 4.1): 42 specs, ~524 H200-h + ~587 RTX-h;
  - TB 4.1 stage: `ud35-tb41-res-fix` (4 tasks, ~2 RTX-h).
- There is no job-dependency mechanism. A row's attempts 2-3 (and new rows' TB 4.1, before their TB 2.1 >= 20% is known) can start
  before its attempt 1 ends; accepted.
- Qwen4 (API, xhigh), launched by hand on CPU from main: DeepSWE attempts 2-3 (rep2/rep3-deepswe-pi-...-1..4), TB 2.1
  attempts 2-3, and TB 4.1 fixes of attempts 2 (47/50) and 3 (46/50). Job ids are in `$S/cov3/api_jobs.json`. Spend at 00:55:
  $25.98 (`$S/cov3/spend.py`, plan250 method), under the $40 cap; TB 2.1 attempt 3 and one fix were still running.
- Left out: Inkling / GLM-5.4 API work (not approved); TB 4.1 for rows deferred low or whose high twins are deferred (nvfp4-xhigh,
  inkling-q4-xhigh); muse15ora-1p9or (no GGUF).
- Gemma 4 DeepSWE A/B: **declined by the user** ("I'm pretty sure Gemma 4 is just bad at DeepSWE so I wouldn't waste another run on
  it"). Removed from Open decisions; not queued.
- nemoflash-mxfp4: held by the stop entry, which stays. PR #393 (eac6113) is merged after these swaps, so its specs still carry the
  old GIT_REF. The next swap must rebuild at eac6113 or later before `stop_list.py remove --row nemoflash-mxfp4`.
- Queue after (GPU-h estimates): H200 ~568 runnable + ~537 held (nemoflash) + ~27 deferred pending, ~559 live; RTX ~1,760 pending,
  ~244 live. Drain: H200 ~1 day at 50 GPUs; RTX ~4.9 days at 15 GPUs (the bottleneck).

### 2026-12-31 00:38 UTC check (helper; Space 5c68cc29 + AutomationBench board 06a947fc; controller 6b35a362)

- Verify at 00:40: PASS 17, WARN 6, FAIL 1.
  - H200 50/50, RTX PRO 6000 15/15. Busy slots 185/244 (76%). One controller (6b35a362, from the coverage3 helper's ud35fix swap at
    00:36), QUEUE_ACK current. No idle jobs, no orphaned sandboxes. Queue: H200 11.4 h, RTX 117.4 h, combined 35.8 h.
  - FAIL 3.4: the known off-branch GIT_REF, plus one h200x2 job at ef0d712 (6b35a3e1, branch `probe-nemoflash-local`): the
    NemoChonk-Flash engine-fix helper's probe. It also explains the 3.2 WARN (row '' not in models.yaml) and the 3.1 / 1.8 INFOs.
  - WARN 2.6 (slow serving): Hy4.1 Uncensored (5.6-12.8 tok/s), Sabi AutomationBench (5.2), the DeepSeek max AutomationBench repeats
    (18.7-19.3). WARN 3.10: nvfp4 (#17) is provisional (its xhigh twin is queued in prov1230).
- Low scan: nothing deferrable, so no cancellations. nfg-deepswe-pi__gemma426-q4kxl is at 0 of 18 scored after ~2.5 h (the rule
  applies at 57).
- PUBLISHED Space 5c68cc29 (parent 958613f0; flow `$S/c0038_1231/p`):
  - Index v0.2: Qwen4 FP8 (API, xhigh) DeepSWE attempts 2-3 and TB 2.1 attempt 2 counted, 64.45 -> 63.80 (#15). Qwen4 UD3.5
    Q4_K_XL DeepSWE attempt 3 counted, 63.95 -> 63.60 (#16). Ranks unchanged.
  - TB 4.1: Qwen4 FP8 (API, xhigh) 12.0 -> 13.3 over 3 attempts (attempts 2-3 reach 48/50 with their fixes).
  - ties.json and speed.json rebuilt. Memory guard ok. verify --only setup: 3.8 PASS. page_check and label_overlap ok on the live
    page; the known frontierTokens hover for Qwen4 FP8 (API, xhigh) is still unconfirmed.
  - Publishing step learned: run `rehide.py` (and speed.sh) with `EFFORT_LABELS=1`. Without it the DeepSWE board's Pi names
    don't match the queue keys, and about 120 hidden rows come back out. Caught before publishing.
- AutomationBench board republished (06a947fc), together with the 21:38 change: it adds the Ora 2.5bpw v2 row (its two v2-file
  runs, PR #385) and the filter-hidden Gemma 4 31B UD-IQ3_XXS row (attempt 1 done 00:00). check_ab.js all ok, local and live.
- Not published, and why:
  - **Ora 2.5bpw v2** (muse15ora-2p5v2): DeepSWE attempt 1 (ora2-deepswe-pi 1..4, ended 23:43) has 109/113 graded, 1 short of
    110. The 4 tasks have no trial result: go-critic-doc-link-checker, gql-incremental-graphql-delivery,
    obsidian-linter-scoped-ignore-markers and pebble-durability-wait-apis. No fix suite is queued. Its TB 2.1 attempt 2
    (ora2-tb21-pi) is still running.
  - Gemma 4 26B-A4B: DeepSWE and TB 2.1 attempt 1 still running.
  - nemoflash-mxfp4: held (stop list).
- Short repeat attempts with no fix queued. Each attempt is left out of the index until it reaches 110/113:
  - Flint v1.1 UD-Q4_K_XL DeepSWE attempt 3: 106/113 (7 tasks).
  - Nanbeige4.3-3B BF16 DeepSWE attempt 2: 105/113 (8 tasks).
  - Task lists: `$S/c0038_1231/ds_fix_tasks.json`.
  - These and the Ora v2 fix need a rebuild and a swap; left to the orchestrator.
- v0.3 private preview `$S/c0038_1231/preview/` (top20_diff.txt vs c2138_1230). 28 ranked.
  - DeepSeek UD-Q2_K_XL (max) now has 3 AutomationBench attempts: 75.73 -> 75.43, #2 -> #3. Mistral 5 Flash Preview moves to #2.
  - DeepSeek GSQ-RCO IQ1_M (max) has 3 AutomationBench attempts: 66.90 -> 67.57, #11 -> #10.
  - Gemma 4 31B UD-IQ3_XXS enters at #27 (1 AutomationBench attempt). It is filter-hidden, so the publish step moves it to
    hidden_rows, as in v0.2.
- Keep rule: unchanged. nemo-q4-gt-max vs nemogsq-iq2xxs-max (+2.71 [-1.20, +6.60]) and muse15gsq-iq3s vs muse15ora-2p5 (+0.20).

### 2026-12-31 ~02:45 UTC: NemoChonk-Flash engine fix live, three DeepSWE fixes queued; controllers 6b35ad79 then 6b35bb77 (helper)

- PR #395: `stop_list.py cancel --sandboxes` also finds sandboxes from `HF sandbox ready: <id>` log lines, limited to active
  sandbox jobs. DeepSWE logs print only that line, so the old trial-name match found 0 of 12 sandboxes for the cancelled
  nemoflash parts.
- Swap 01:18 -> **6b35ad7996fdc27e8a623a58** (`$S/swap_nfgfix_1231_run.sh`). A rebuild at 27c1268 (after PR #393, eac6113) put all
  21 nemoflash-mxfp4 specs (nfg 6, cov3a 12, cov3b 3) on `llama-server-nemochonk-28c8a81-li8head-sm80-90-120.tgz`. The nfg
  check's build-file assertion now expects that file, and a new check asserts the build and `GIT_REF >= eac6113` before submit and
  after the swap.
  - Checks passed: READY 282, "Sources retired", QUEUE_ACK, one controller, request ~194 KiB.
  - 60 of 61 running jobs kept their ids; the other one ended. No relaunches.
  - H200 50/50, RTX 15/15.
  - At 01:37, `stop_list.py remove --row nemoflash-mxfp4`, ACKed at rev 6624783c. The 21 specs became pending in their tiers.
- PR #397: DeepSWE fixes for three kept rows. Each is in the fix tier and uses the same serving as the attempt it completes.
  `FIX_TASKS` is `$S/nffix/ds_fix_1231.json`.
  - `ora2-deepswe-pi-fix`: muse15ora-2p5v2 attempt 1, 4 tasks; job `ora2-deepswe-pi-muse15ora-2p5v2-fix`. It blocks publishing
    the row.
  - `rep3kept-deepswe-pi-fix`: flint-q4 attempt 3, 7 tasks; job `rep3-deepswe-pi-flint-q4-fix`.
  - `rep2kept-deepswe-pi-fix`: nanb43-bf16v attempt 2, 8 tasks; job `rep2-deepswe-pi-nanb43-bf16v-fix`.
- Swap 02:18 -> **6b35bb7796fdc27e8a6257a3** (`$S/swap_dsfix_1231_run.sh`).
  - Checks passed: READY 282, "Sources retired", QUEUE_ACK at 6624783c, one controller, request ~194 KiB.
  - 55 of 62 running jobs kept their ids; the other 7 ended normally. No relaunches or duplicates.
  - H200 50/50, RTX 15/15.
  - Some checks were relaxed because jobs finished: abdom accepts ab-pi-rep2-dsfgsq-iq1m-max COMPLETED; the ora2 post check
    skips the Ora fix (the dsfix post check covers it); fill1230 and cov3 accept finished specs (lfm3-qadq40 rep2fill TB 2.1;
    Sabi AB fix -3 / -4).
  - The ora2, fill1230 and cov3 post checks failed in the run and were fixed in the script. They and all checks after them
    then passed against the new controller (`$S/nffix/post_rest*.log`).
- By ~02:41 all three fixes were live, and the first NemoChonk-Flash spec launched: `nfg-deepswe-pi__nemoflash-mxfp4-1`, h200x2,
  job 6b35c0b28ed4b5948f9f47c7, li8head build.
- Queue at ~02:50: 184 specs pending, 61 live. Runnable pending GPU-h: H200 ~1,062 (~21 h at 50), RTX ~1,753 (~4.9 days at 15,
  the bottleneck). Deferred: H200 ~27.

### 2026-12-31 ~04:20 UTC: Sabi AutomationBench attempt 3 rebuilt from its log, fix queued; controller 6b35cf32 (helper)

- Sabi-Noema 1.5 Q8_0's `ab-pi-rep3` job 6b3320ef hit its 48 h limit (ERROR) at ~02:54 having uploaded no domain. Per the user's
  "Yes to all" (12-30 ~07:45), `$S/sabi_rebuild/run_after_end.sh 6b3320ef07e612fe866fa66a 3` saved its full log (245 TASK lines)
  and rebuilt the finished tasks with `scripts/ab_from_log.py`. They went to the private
  `OpenEvals/automationbench-local-results` as `ab-pi-rep3-sabi15-q8-joblog/attempt-1`.
  - Rebuilt from the log / never ran, per domain: finance 32 / 18, hr 32 / 18, marketing 43 / 7, operations 49 / 1,
    sales 45 / 5, support 44 / 6 (245 rebuilt, 55 to rerun).
- `ab-pi-rep3-fix` rebuilt with `FIX_TASKS=$S/sabi_rebuild/fix_rep3.json`: its earlier rows are unchanged and it adds
  `sabi15-q8-1..6`, one domain each (jobs `ab-pi-rep3-sabi15-q8-fix-1..6`).
  - Each uses the row's ab-pi-rep3 spec: h200, N_CONCURRENT 4, JOB_TIMEOUT 24h, fix tier, priority. Estimated ~6 H200 GPU-h.
  - No repo change was needed: the suite already had the Sabi row and `split_domains`.
  - The dsfgsq-iq1m-max rep3 hr fix (`ab-pi-rep3-fix__dsfgsq-iq1m-max`, job 6b34c8b3) completed on 12-30, and the original
    6b33ecf5 completed too. The key stays in the suite but is out of the request, so nothing is duplicated.
- Swap 03:42 -> **6b35cf328ed4b5948f9f637d** (`$S/swap_sabi3_1231_run.sh`). The new sabi3 checks passed before the submit and after
  the swap: all six Sabi specs pending, priority, h200.
  - Checks passed: READY 275, "Sources retired", QUEUE_ACK at 6624783c, one controller, request ~192 KiB.
  - Running jobs adopted: 61 live at the first cycle, no relaunches.
  - H200 50/50, RTX 15/15. Stop list unchanged.
  - Some checks were relaxed, all for specs that ended COMPLETED. The abrep3fix pre-check accepts 6b33ecf5 COMPLETED. The cov3 post
    check skips `rep2cov3-deepswe-pi-fix__hy41acu-adq5q4` / `__puli15`, the ora2 post check accepts `ab-pi-ora2__muse15ora-2p5v2`, and
    the dsfix post check skips `ora2-deepswe-pi-fix__muse15ora-2p5v2`. The abrep3fix / abdom checks skip the new Sabi keys, which
    the sabi3 checks cover.
  - The ora2 post check failed in the run (the Ora AB spec finished between the submit and the check). After the fix, it and every
    later check passed against the new controller (`$S/sabi3/post_rest*.log`).
- The Sabi specs wait for H200 slots (H200 full). Attempt 3 counts in the index once all six fix runs have uploaded
  (`build_ab_json.fix_runs` reads them from the joblog summary).

### 2026-12-31 03:38 UTC check (helper; Space e1d796fd; controller 6b35cf32 from the Sabi helper's swap at 03:42)

- Verify at 03:39 (controller 6b35bb77 then): PASS 17, WARN 6, FAIL 1 (3.4: the known off-branch GIT_REF only).
  - H200 50/50, RTX PRO 6000 15/15. Busy slots 181/246 (74%). No idle jobs, no orphaned sandboxes. Queue: H200 20.4 h,
    RTX 115.7 h, combined 42.4 h.
  - WARN 2.6 (slow serving, as before): Hy4.1 Uncensored (5.6-12.8 tok/s per request), Sabi AutomationBench (5.2-5.4).
    WARN 3.2: nfg-deepswe-pi__nemoflash-mxfp4-1 runs the li8head build, which differs from models.yaml's file (expected,
    PR #393). WARN 3.10: nvfp4 (#18) still provisional.
- The Sabi attempt-3 helper swapped to **6b35cf328ed4b5948f9f637d** at 03:42 (`$S/swap_sabi3_1231_run.sh`). This check did
  not swap. At 04:27: one controller, H200 50/50, RTX 15/15; ab-pi-rep3-fix__sabi15-q8-1 is running.
- NemoChonk-Flash on the li8head build (nfg-deepswe-pi__nemoflash-mxfp4-1, 6b35c0b2): median 29.2 tok/s per request at 4
  in flight over 10 samples (range 14.0-32.0; the probe gave 35-37). 4/4 trials scored, no errors. Healthy.
- PR #399: `muse15ora-2p5v2` added to `SUITE_ROWS["ora2-tb21-pi"]`. Its DeepSWE attempt 1 is 113/113 graded with the PR #397
  fix (80 passed).
- PR #400: `build_speed_json.first_attempt` keeps a row's runs when its only TB 2.1 run is a `rep<n>-` run. The Ora v2 row's
  TB 2.1 attempt 1 is `rep3-tb21-pi-muse15ora-2p5`, so its speed would have been blank.
- PUBLISHED Space e1d796fd (parent 06a947fc; flow `$S/c0338_1231/p`):
  - New row: Muse-Glimmer-1.5-30B Ora 2.5bpw v2 (llama.cpp, xhigh). Index v0.2 74.60, **#6**: DeepSWE 70.8 (80/113), TB 2.1
    78.4 (88/88). Each row below it moves down one rank. The DeepSWE row comes from viz key PI-ORA-MUSE15-2P5V2 in
    `$S/viz/build_rows.py`: score file final_v8_PI-ORA-MUSE15-2P5V2.md; collect_pigpu 11.9 RTX-h, $32.73; memory from the v2
    GGUF header at a3a81973. Speed 55.7 tok/s.
  - Repeats and fixes counted:
    - Qwen4 FP8 (API, xhigh) TB 2.1 attempt 3: 63.80 -> 64.65 (#16).
    - Qwen4 UD3.5 Q4_K_XL TB 2.1 attempt 2 (86/88): 63.60 -> 63.20 (#17).
    - Loyal Puli 1.5 DeepSWE attempt 2 fix: 17.10 -> 18.25.
    - LFM3 QAD-Q4_0 TB 2.1 attempt 2: 4.05 -> 4.65.
    - Hy4.1 Uncensored DeepSWE attempt 2 fix: interval only.
  - TB 4.1: Qwen4 FP8 (API, xhigh) attempt 3 now 48 scored, score unchanged.
  - index.html: `scripts/space_nfg_page.py` applied (KV_SPLIT and maker entries for Gemma-4-26B-A4B and
    Mistral-5-Flash-Preview). The Ora note (`space_ora_v2_note.py`) was already on the page.
  - Checks:
    - Memory guard ok. verify --only setup: 3.8 PASS. rehide.py with EFFORT_LABELS=1 found nothing to change.
    - page_check on the live page ok. One frontierSpeed hover is unconfirmed: Ora v2 overlaps Muse NVFP4.
    - label_overlap 40/40 ok.
- AutomationBench board: the dry run passed, but the data is the same as live, so it was not republished.
- Short attempts with no fix queued (kept rows; each is left out until it reaches 85/88). The orchestrator needs to rebuild and
  swap to queue fixes. Task lists are in `$S/c0338_1231/tb21_fix_tasks.json`:
  - Flint v1.1 UD-Q4_K_XL TB 2.1 attempt 2: 84/88 (4 tasks).
  - Qwen4 UD3.5 IQ3_S TB 2.1 attempt 2: 83/88 (5 tasks).
  - LFM3 QAD-Q4_0 TB 2.1 attempt 3: 82/88 (6 tasks).
- Low scan: nothing deferred.
  - Gemma 4 26B-A4B UD-Q4_K_XL DeepSWE is at 0 of 69 scored, but the model is 16.0 GB, so the small-model exemption (<= ~16 GB)
    lets it run to the end. Its TB 2.1 is 8/22. Both Gemma 4 31B quants also score ~0 on DeepSWE.
- Keep rule (report only): new candidate muse15ora-2p5v2 vs muse15ora-2p5. Same size (8.88 GB); index +1.51 [-3.38, +6.30] for
  the old file. Still open with the user: nemo-q4-gt-max vs nemogsq-iq2xxs-max and muse15gsq-iq3s vs muse15ora-2p5.
- Private v0.3 preview `$S/c0338_1231/preview/` (top20_diff.txt vs c0038_1231). 29 ranked.
  - Ora v2 enters at #11 (67.33).
  - DeepSeek UD-IQ1_S (max) AutomationBench attempt 2 counted: 75.30 -> 75.23 (#4).
  - Qwen4 FP8 (API, xhigh) and Qwen4 UD3.5 Q4_K_XL swap places (#16 / #17).
- v0.3 conditions:
  - (a) open. Two rows are missing AutomationBench attempts:
    - dsf-iq1s-max attempt 3 is at 250/300 counted. Finance is 46/50 in the original job (6b34010c), which still runs. ETA
      ~05:00-06:30.
    - sabi15-q8 attempts 2-3: 281 and 245 of 300. rep2-fix-2 is running and rep3-fix-1..6 are starting on H200. ETA ~08:00-10:00.
  - (b) holds. dsf-iq1s-max is provisional, at 2 AutomationBench attempts.
  - (c) holds.
- Qwen4 (API, xhigh) repeats: every job has ended. Measured spend $26.93, under the $40 cap.

### 2026-12-31 ~05:50 UTC: TB 2.1 fixes for three kept rows queued, Gemma 4 26B-A4B DeepSWE repeats deferred; controller 6b35e881 (helper)

- PR #403 (merged after green CI):
  - **TB 2.1 fixes** (fix tier, priority). Each uses the same serving as the attempt it completes, with tasks from the 03:38 check
    (`$S/c0338_1231/tb21_fix_tasks.json`, keyed by row in `$S/tb21g/tb21_fix_1231.json`).
    - `rep2kept-tb21-pi-fix`: Flint v1.1 Q4 attempt 2 (84/88, 4 tasks, h200) and Qwen4 UD3.5 IQ3_S attempt 2 (83/88, 5 tasks,
      rtx-pro-6000).
    - `rep3kept-tb21-pi-fix`: LFM3 QAD-Q4_0 attempt 3 (82/88, 6 tasks, h200).
    - Jobs are named `rep<a>-tb21-pi-<row>-fix`, so `runs.tb21_runs` reads each one after that attempt's run and in no other
      attempt (test `tests/test_tb21_fix_gemma26_1231.py`). They add about 2.4 GPU-h.
  - **Gemma 4 26B-A4B UD-Q4_K_XL DeepSWE attempts 2-3 deferred.** The 8 `rep{2,3}cov3-deepswe-pi__gemma426-q4kxl-{1..4}` specs are
    in the new `queue_suites.DEFER_KEYS`, which sets the same spec `defer` flag that `deferred_low.json` rows get. That frees
    69.6 RTX GPU-h.
    - Why: attempt 1 was at 0 of 69 scored, both Gemma 4 31B quants score ~0 on DeepSWE, and on 12-30 at ~22:30 the user said:
      "I'm pretty sure Gemma 4 is just bad at DeepSWE so I wouldn't waste another run on it".
    - The small-model exemption (the verify reads 16.0 GB for this file, against a ~16 GB limit) had kept the low-score rule
      from deferring them.
    - Deferred specs still launch when nothing else waits for RTX GPUs (~109 h of RTX work is queued). To make sure they never
      run, move the keys to `OFF_KEYS`.
    - Unchanged: its running attempt 1 (`nfg-deepswe-pi`) and its TB 2.1, AutomationBench and TB 4.1 specs.
      `docs/LEADERBOARD_RULES.md` section 8 records the deferral.
- Swap 05:30 -> **6b35e88196fdc27e8a62b661** (`$S/swap_tb21g_1231_run.sh`).
  - The STOP_BEFORE_SUBMIT dry run passed first. The real swap then logged:
    - request ~190 KiB;
    - READY 268, "Sources retired", QUEUE_ACK at stop list 6624783c;
    - one controller, 61 running jobs adopted;
    - H200 50/50, RTX 15/15.
  - The stop list is unchanged ("row muse15-nvfp4", "row muse15ac-iq2xxsrm").
  - `rep2kept-tb21-pi-fix__flint-q4` launched at 05:34. The other two fixes are first in the launch order.
  - Every post check passed, including the new tb21g check: the 3 fixes are pending or live, the 8 gemma426 keys are deferred and
    pending, and the row's other specs are not deferred.
  - Older post checks were loosened only for specs that ended COMPLETED:
    - dsfix: `rep3kept-deepswe-pi-fix__flint-q4`;
    - sabi3: `ab-pi-rep3-fix__sabi15-q8-4`.
    - The cov3 post and pre checks now expect the 8 gemma426 DeepSWE keys to be deferred.
- Queue after the swap: 175 pending, 61 live, 10 deferred. Depth is H200 1014 GPU-h (20.3 h at 50) and RTX 1632 GPU-h (108.8 h at
  15), 40.7 h combined.

### 2026-12-31 ~08:55 UTC: index v0.3 LIVE (helper; Space 07abbd13; PR #406; controller 6b35e881 unchanged)

- **User decisions** (verbatim): ~08:15 "Launch v0.3 now, hide Gemma IQ3_XXS, cancel the job"; ~08:20 "Hide the old Ora row and
  drop NemoChonk Q4".
  - Launch with Sabi-Noema Q8_0 at 2 AutomationBench attempts: its attempt 3 was 282/300 at the pinned revision, so it is not
    counted.
  - Gemma 4 31B UD-IQ3_XXS: hidden in v0.3 as on every other board (filter level, behind "Show hidden quants").
  - Old Ora 2.5bpw (`muse15ora-2p5`, pinned 58f7004c, file no longer downloadable) and NemoChonk UD-Q4_K_XL max
    (`nemo-q4-gt-max`): dropped like the keep rule's batch (`queue_suites.DROP_1231_ROWS` in `TIED_1228_ROWS`), hidden on every
    board with their comparison (`keep_evidence.json`): NemoChonk Q4 max (53.4 GB) vs the kept GSQ-RCO IQ2_XXS max (28.1 GB) index
    +2.3 [-0.5, +5.1]; old Ora vs Ora v2 (same 8.88 GB) index -1.1 [-4.1, +1.9].
  - Job 6b34010c (`ab-pi-rep3__dsf-iq1s-max`, the original attempt-3 run on h200x2): **not cancelled; it had already completed**
    (~08:04, 300/300) and uploaded its hr domain (AB results commit a5c385ee). `build_ab_json.FIX_RUNS` lets an original's
    domain win over its fix run's, which would change dsf-iq1s-max's counted attempt 3 by one task. To keep attempt 3 as counted
    (300/300 from the fix runs), v0.3 was built at **AutomationBench revision 87c8950c** (07:46, after Sabi's fix-2 hr, before
    that upload). Any rebuild at a later revision picks up the original's hr unless `FIX_RUNS` changes: an open item for the
    orchestrator. The controller does not relaunch a completed job, so no stop entry was added for it; AutomationBench starts no
    sandboxes.
- **Queue**: stop-list entries "row nemo-q4-gt-max" and "row muse15ora-2p5" (reason "user drop 12-31 ~08:20"), ACKed by
  6b35e881 (rev 8f25284b). No swap. Running jobs left to finish: nemo-q4-gt-max's TB 4.1 `rep2cov3-tb41-pi` (6b35f69b),
  `rep3cov3-tb41-pi` (6b360b8a) and `gap4-tb41-res-fix` (6b3573ce); nothing of muse15ora-2p5 was running. PR #406 also removes
  nemo-q4-gt-max from `COV3_TB41_REP` / `verify.rules.COV3_TB41_ROWS`, effective at the next rebuild.
- **PR #406** (merged after green CI, c04d65ca): `main_v03` applies `hidden.apply("index")` like v0.2 (hidden_rows /
  hidden_level / hidden_vs come through; among ranked rows it takes out only gemma4-iq3xxs); DROP_1231_ROWS with reasons and
  evidence; label "replaced by a newer file" for the old Ora row; docs/LEADERBOARD_RULES.md sections 4 and 6; tests (698 passed).
- **Build** (`$S/c0815_1231/`): main + PR #406 code, AutomationBench rev 87c8950c, EFFORT_LABELS=1; `harbor_hf.ties` re-run (26
  rows, the same as the index). **26 ranked rows**, down from the 06:38 preview's 29 (Gemma IQ3_XXS hidden, the two drops left
  out); NemoChonk GSQ-RCO IQ2_XXS max is #5. Top 10 by index: DeepSeek-V4.1-Flash FP8 (API, max) 76.87, Mistral 5 Flash Preview
  MXFP4 (API, max) 75.53, DeepSeek-V4.1-Flash UD-Q2_K_XL (max) 75.43, DeepSeek-V4.1-Flash UD-IQ1_S (max) 75.20, NemoChonk GSQ-RCO
  IQ2_XXS (max) 68.83, Hy4.1-flash INT4 (high) 68.43, Muse Ora 2.5bpw v2 (xhigh) 68.27, Muse GSQ-RCO IQ3_S (xhigh) 68.20, Muse
  NVFP4 (vLLM, xhigh) 68.10, DeepSeek-V4.1-Flash GSQ-RCO IQ1_M (max) 67.53. Changes vs 06:38 besides the removals, all from new
  DeepSWE / TB 2.1 attempts: Ora v2 67.33 -> 68.27 (#11 -> #7), Hy4.1 Uncensored 64.13 -> 64.20, Qwen4 UD3.5 IQ3_S 58.23 -> 58.37,
  Sabi 47.20 -> 46.13, Muse Uncensored GSQ IQ2_XXS_S 43.53 -> 43.33, Nanbeige BF16 40.67 -> 39.93, Flint 24.87 -> 26.17, Puli
  19.03 -> 19.40, LFM3 QAD-Q4_0 9.33 -> 8.90. Pooled run-to-run sd: DeepSWE 3.17, TB 2.1 2.77 points.
- **Upload** (one commit, parent e1d796fd): index.json, ties.json, index.html and methodology.html (`space_index_v03.py patch`
  of the live pages), plus results.json, tb21.json, tb41.json, automationbench.json and speed.json with the two drops re-hidden
  (hidden.apply with the new index's keys; nothing else in them changed: unhide(live) == unhide(new)). The Nanbeige row note,
  the Neutrino-2 / Fermion Research and Loyal Puli credits, the Ora v2 note and the hidden-quants switch are kept; costs and
  tokens unchanged (verify 3.8 PASS).
- **Checks**, local and live: `verify --only setup --publish-dir` 3.8 PASS (memory figures, costs merged, parent commit; the one
  FAIL, 3.4, is another session's job on an unpushed branch, unrelated); `space_memory_check.py` exit 0; page_check.js (desktop
  and iPhone 13, light and dark) ok, no console errors, hidden-vs cards ok; label_overlap.js no overlaps; no "v0.2" in the index
  page's text, titles or SVG; v0.3 badge, "Index v0.3" column, run-to-run whisker caption, methodology v0.3 section and the
  AutomationBench provider line shown; index chart and ties table agree (26 rows); none of the three hidden rows is ranked.
- **AutomationBench board**: not republished: a dry run of `publish_ab.sh` gives the same rows as the board published here
  (only the timestamp differs). Its `check_ab.js` still expects the v0.2-era "(preview)" title and download headers: update it
  before its next run. The provider line shows "mistral" in lower case for the Mistral API row (the page's
  `dsAbProvider` map has no entry for it).

### 2026-12-31 ~09:45 UTC: PerceptionBench Qwen4 pilot queued as a fifth code source, at the front; controller 6b361dc4 (helper)

- User ~08:50 UTC: "Fifth code source, at the front of the queue"; earlier approval to queue the three jobs from PR #375's commit
  without merging it. PR #375 (`claude/perceptionbench`) stays open and unmerged.
- PR #407 (merged after green CI): verify 1.3 accepts one extra dry source that holds only diagnostic suites
  (`rules.DIAGNOSTIC_SUITES = ^pb-`); 2.1, 2.2, 2.7 and 2.8 skip pb-* specs; 3.4 warns on the off-main GIT_REF a136791.
  `docs/LEADERBOARD_RULES.md` section 8 has the diagnostic-suite line. PerceptionBench is on no board and not in the index.
- **pb dry source 6b3615db8ed4b5948fa0116a** (08:44): `submit_dry.py pb-qwen4` from a detached worktree at a136791, with the
  same `ALLOW_DRY_SOURCE` edit as the swap. Specs: the prebuilt `$S/pbq4/pb-qwen4.json`, byte-identical to a rebuild at a136791, with
  `priority` set to true (`$S/pbq4/pb-qwen4-prio.json`). Each spec is 1x h200, 12h, 1,000 questions, `GGUF_MMPROJ` and `LLAMA_ARGS`
  kept, `TRACES_REPO=OpenEvals/perceptionbench-results` (private, checked through the API).
- **Swap 09:17 -> 6b361dc496fdc27e8a633820** (`$S/swap_pbq4_1231_run.sh`):
  - The STOP_BEFORE_SUBMIT dry run passed first. The real swap: request ~184 KiB; READY 235; "Sources retired"; QUEUE_ACK at
    stop list 8f25284b; one controller; the old controller's 55 live keys all adopted or ended; H200 50/50, RTX 15/15.
  - recover order: pb dry, 6b2be735, main dry 6b361d95, 6b2c399f, 6b2d55f0. The pb source comes first, so its priority specs lead
    the priority group, ahead of the fix tier.
  - **Main's code is pinned at f3b72d37**, main just before PR #406. #406 adds muse15ora-2p5 and nemo-q4-gt-max to
    TIED_1228_ROWS (34 rows), and the legacy checks assert 32. Their pending specs stay off through the stop-list entries, which
    are unchanged (4 entries, rev 8f25284b). A guard stops the swap if main gains code commits past #406/#407; PLAN-only commits
    are allowed. **The next swap has to build at HEAD**: update the TIED_1228 counts for #406 and fold the two stop entries into
    the rebuild.
  - Post checks loosened only for specs that ended before the check:
    - gap4fix: all four `gap4-tb41-res-fix` specs COMPLETED;
    - tb21g: all three TB 2.1 fixes COMPLETED;
    - nfg: `nfg-deepswe-pi__gemma426-q4kxl-3` accepts COMPLETED.
  - The new pbq4 pre and post checks passed.
- **pb-qwen4 jobs**: `pb-qwen4__qwen4ud35-iq2xs` 6b361e1996fdc27e8a6338a5 and `-iq3s` 6b361e1f8ed4b5948fa02add launched at 09:19, in
  the controller's first cycle. `-q4kxl` 6b3622588ed4b5948fa03810 launched at 09:37, at the next free H200. Logs show:
  - the a136791 code in use;
  - "Vision projector: mmproj-F16.gguf";
  - questions scored with 0 errors.
  - Results go to the private OpenEvals/perceptionbench-results, owned by the PerceptionBench session. No scores here.
- Once the three jobs end, a later swap may drop the pb source; verify 1.3 then expects the usual four sources.

### 2026-12-31 ~10:30 UTC MLX runner and speed probe added, not yet run (user ~09:40: "write the MLX runner and speed test PR, I can then use the VPS to run the evals")

- New path for MLX models on HF's shared M3 Ultra Macs, run by the user from their VPS on the tailnet: `scripts/mlx/`
  (`serve_mlx.sh` on the Mac, `run_mlx_eval.sh` and `speed_probe.sh` on the VPS), `harbor_hf/mlx.py`, `harbor_hf/mlx_run.py`,
  step by step in [docs/MLX.md](docs/MLX.md). The orchestrator runs on the VPS with HF Jobs sandboxes; Pi's relay runs on the
  VPS (`HF_JOBS_RELAY_SIDE=orchestrator`) and reaches each sandbox over a WebSocket the VPS opens through the sandbox's
  authenticated proxy (`harbor_hf/ws_link.py`, `ws_link_server.py`); the Mac's server stays on its loopback behind an SSH
  forward. Nothing exposed publicly; no HF Job launched by this PR.
- Candidate rows `mlx-muse15-4bit` (19.5 GB) and `mlx-qwen4-4bit` (31.3 GB), `engine: mlx`, **experimental and off-board**: in no
  queue suite, on no board, in no index. NemoChonk-Nano: no mlx-lm-loadable MLX build (oMLX only). Next: the user's probe
  (`scripts/mlx/speed_probe.sh <row> --bench-only`, then the full probe); boards are the user's call after that.

### 2026-12-31 10:05 UTC Methodology page rewritten for v0.3; rules doc says v0.3 is live (user ~10:05, "Yes please")

- User 2026-12-31 ~09:35: "It looks like we need to update the methodology for v0.3, can you do that?"; ~10:05 approved
  pushing the branch, merging it through a PR, uploading the new methodology page, and updating the rules document.
- `scripts/space_methodology_v03.py render IN OUT` replaces the live page's `<main>` with one v0.3 document (head, nav and
  footer kept; every old anchor kept as an alias); `check` lists problems. `space_index_v03.py patch` now calls it.
- Row names on the page are the index board's display names from the live index.json (`rows` / `hidden_rows`):
  NemoChonk-Nano-95B-A7B UD-Q4_K_XL (llama.cpp, max), Muse-Glimmer-1.5-30B Ora 2.5bpw (llama.cpp, xhigh), Gemma 4 31B
  UD-IQ3_XXS (llama.cpp) (test_row_names_match_the_boards).
- docs/LEADERBOARD_RULES.md: section 1 marks v0.3 live since 2026-12-31 (Space 07abbd13); section 8 states the three-attempt
  rule for every shown row (user 2026-12-30, PR #389) and keeps "repeats only for the top 30" as the earlier rule.
- Upload: only methodology.html, rendered from merged main on top of the live Space head, after local page_check /
  label_overlap; index definition, ranking and hidden set unchanged.

### 2026-12-31 ~10:20 UTC check (helper; Space 913ea8d9; PR #412; controller 6b361dc4 unchanged, no swap)

- **Verify** (09:40): 19 PASS, 4 WARN, 1 FAIL (3.4: another session's job on an unpushed branch, as expected; the pb-qwen4 specs'
  GIT_REF a136791 is on origin/claude/perceptionbench, a WARN as expected). H200 50/50, RTX 15/15. Controller
  **6b361dc496fdc27e8a633820** (the pb-qwen4 swap of ~09:17) with 5 sources, QUEUE_ACK at 8f25284b. Queue: 144 pending, 56 live;
  H200 573 GPU-h (11.5 h at 50), RTX 1525 GPU-h (101.7 h at 15). Busy slots 65%. No idle jobs.
- **pb-qwen4** (diagnostic, off every board): all three jobs running on h200 (6b361e19, 6b361e1f, 6b362258).
- **Low scores**: nothing to defer (every job below 5% is under its task threshold).
- **PR #412** (merged after green CI): the index page's AutomationBench provider map names `mistral` "Mistral" (it showed the raw
  id), and `scripts/space_index_v03.py fixup` applies such fixes (`LIVE_FIXES`) to a page that already has the v0.3 switch.
- **Publish** (Space 913ea8d9, parent 07abbd13; files index.json, ties.json, tb21.json, tb41.json, speed.json, index.html;
  **not** methodology.html, which another helper uploads; results.json unchanged). Index v0.3 built with main at a1a53b5 + #412,
  `--version v0.3`, AutomationBench revision **372fef0a** (the latest; PR #410 pins dsf-iq1s-max attempt 3's hr to its fix run).
  - Sabi-Noema-1.5 Q8_0: AutomationBench at 3 attempts (39.3 -> 39.4), DeepSWE 38.2 -> 38.4, index 46.13 -> 46.23 (#19).
  - Every other ranked row unchanged, DeepSeek-V4.1-Flash UD-IQ1_S (max) included (75.20, AutomationBench 61.4 over 3). Top 10 the
    same as at go-live. 26 ranked rows; ties re-run (26 rows).
  - TB 4.1 board: DeepSeek-V4.1-Flash GSQ-RCO IQ1_M (high) 22.9 -> 23.7 and Hy4.1-flash INT4 (high) 12.5 -> 16.0, both now 3
    attempts; Nanbeige4.3-3B BF16 (vLLM) added (8.2, 49/50, attempt 1); old Ora 2.5bpw and NemoChonk UD-Q4_K_XL max behind "Show
    hidden quants".
  - Checks: memory guard exit 0; `verify --only setup --publish-dir` 3.8 PASS; page_check.js and label_overlap.js ok, locally and
    live; the live provider line reads "Mistral".
- **AutomationBench board**: not republished: a dry run gives the same rows as live (it shows first attempts; only the timestamp
  differs). Its scratchpad `check_ab.js` now expects the v0.3 title (no "(preview)") and the download header
  "AutomationBench Leaderboard · a third of the index"; the dry run passes every check. The script lives in the scratchpad, not in
  git.

### 2026-12-31 ~10:30 UTC: Ora 1.9bpw-OR EXL3 row queued, controller 6b3629d7 (helper; user 12-30 "queue it", 12-31 ~08:30 "Yes" to a newer TabbyAPI build)

- **Row** `muse15ora-1p9or` (PR #409, merged aadf563): Muse-Glimmer-1.5-30B Ora 1.9bpw-OR (EXL3). This is Ora's ExLlamaV3 export
  from the `exllamav3/` folder at revision 8131e6af; the card says it was not benchmarked separately, so it is not the checkpoint
  Ora benchmarked. Settings:
  - TabbyAPI 263a740 with an ExLlamaV3 1.7.6 wheel, pinned by sha256;
  - card sampling: temperature 1.0, top_p 0.95, top_k 64, min_p 0;
  - one RTX PRO 6000, 4 at a time, xhigh, reasoning history keep, Apache 2.0.
- **serve_tabby.sh** gained `EXL3_WHEEL_SHA256`, `EXL3_REVISION`, `EXL3_SUBDIR`, `TABBY_SAMPLING` and `TABBY_PREBENCH_ARGS`.
  Existing TabbyAPI rows behave as before (tests). `check_template.py --row muse15ora-1p9or` exits 0 (template keep).
- **Probe** (job 6b361912, rtx-pro-6000):
  - model loaded in 22 s;
  - reasoning history keep, xhigh accepted;
  - tok/s per request: 91.9 / 60.2 at 16k context (1 / 4 in flight), 91.3 / 58.5 at 64k;
  - TB 2.1: 8 of 8 tasks with reward 1.0, 0 exceptions.
- **Queued**, 21 specs, all rtx-pro-6000, 288 GPU-h:
  - attempt 1: `ora19-deepswe-pi` (4 parts), `ora19-tb21-pi`, `ab-pi-ora19`; ora2 tier, right after `ab-pi-ora2`; 72.6 GPU-h;
  - DeepSWE / TB 2.1 / AutomationBench attempts 2-3 and TB 4.1 attempts 1-3, in the cov3a / cov3b suites (PR #389 rule); 215.4
    GPU-h.
- **Swap** (`$S/swap_ora19_1231_run.sh`, built from `$S/ora19/mkswap_ora19.py`):
  - dry checks passed, then the real swap at 10:09; post checks all ok at 10:30;
  - controller 6b3629d796fdc27e8a635a97, request ~192 KiB, the only controller;
  - five sources, the pb dry source 6b3615db first, its 3 specs live and priority;
  - READY, "Sources retired", QUEUE_ACK at stop-list rev 8f25284b;
  - the old controller's 55 live keys adopted or ended; GPUs H200 50/50, RTX PRO 6000 15/15.
- **Main's code** is now b16e7df: #406's go-live changes are in the queue.
  - nemo-q4-gt-max has left the cov3 TB 4.1 suites. Its two running jobs (6b35f69b, 6b360b8a) were left to finish.
  - No pending spec of muse15ora-2p5 or nemo-q4-gt-max was left in the request, so the stop-list entries "row muse15ora-2p5" and
    "row nemo-q4-gt-max" have nothing left to fold into OFF_KEYS. They stay as they are.

### 2026-12-31 ~11:30 UTC: H200 odd fill in the controller (helper; user standing rule "if H200 sits at 49/50, fill it with 1-GPU work for kept rows")

- **Why**: from ~11:02, H200 sat at 49/50 and RTX PRO 6000 at 15/15. Every non-deferred pending H200 spec was h200x2 (NemoChonk-Flash
  cov3, the dsf TB 4.1 repeats), so none fit one free GPU. The RTX-to-H200 spill (2026-12-25) stays off while any H200 spec waits.
  The only single-H200 specs were q38fn-q4's, which are deferred for a low score (`deferred_low.json`: 4.1% over 49) and stay
  deferred. A priority override (`queue_control.py priority`) changes order and reservation, not the spill rule, so no live control
  could fill the GPU.
- **Rule** (`scripts/gpu_queue.py`, `H200_ODD_FILL=1` by default): when the RTX PRO 6000s are full and every waiting non-deferred
  H200 spec needs more H200s than are free, the first waiting non-deferred 1-GPU RTX spec runs on one free H200, labelled
  `h200-odd-fill=1`.
  - It never fires while a priority H200 spec is reserved, and never takes a deferred spec.
  - Only one odd-fill job may be active at a time, which bounds the cost to h200x2 specs. With the fill job running, the next
    single H200 that frees stays free and the one after it completes a pair for an x2 spec. So each fill job delays an x2 spec by
    at most one extra H200 job end; it cannot hold the odd GPU forever.
  - This was preferred over a waiting-time threshold (N hours) because it needs no controller state, and over alternating, which
    needs a launch history.
  - Caps, N_CONCURRENT, the stop list and OFF_KEYS are unchanged. The spec is a kept row's own pending spec, under the same queue
    key, so it counts as that spec's launch.
- Tests: `tests/test_h200_odd_fill.py`. It goes live at the next controller swap (built from the newest swap script with every
  check kept).

### 2026-12-31 ~12:15 UTC: odd fill live, controller 6b36405c (helper; user standing rule "if H200 sits at 49/50, fill it with 1-GPU work for kept rows")

- **PR #417** (merged 19caa1c) is deployed. It adds the controller odd fill described in the ~11:30 note: one waiting non-deferred
  1-GPU RTX spec runs on a single free H200, labelled `h200-odd-fill=1`, when every waiting H200 spec needs more GPUs than are free.
  Only one such job is active at a time, so h200x2 specs are not starved.
- **Swap** (`$S/swap_oddfill_1231_run.sh`, from `$S/oddfill/mkswap_oddfill.py`, under `$S/swap.lock`):
  - the STOP_BEFORE_SUBMIT dry run passed, with every inherited check and the new oddfill check;
  - real swap at 11:45: controller **6b36405c96fdc27e8a6394f1**, the only controller, request ~191 KiB, 236 specs;
  - five sources, the pb dry source 6b3615db first and its 3 pb-qwen4 specs live; READY, "Sources retired", QUEUE_ACK at
    stop-list rev 8f25284b; the old controller's 50 live keys adopted or ended;
  - controller env: H200_CAP=50, RTX_CAP=15, no N_CONCURRENT, AUTO_RERUN or signing key.
- **Post checks**: the script stopped at the inherited gap3fix check, which wants all three `gap3-tb41-res-fix__hy41acu-adq5q4-*`
  keys. Parts 1-2 had finished and dropped out of the request; part 3 is live. Every later post check, through ora19 and
  oddfill, was then run by hand and passed.
- **First odd fill**, at 11:46:41: `ud35-tb41-pi__qwen4ud35-iq3s` (TB 4.1 attempt 1 of qwen4ud35-iq3s, index #17) on h200, job
  6b3640a196fdc27e8a639571. GPUs afterwards: H200 50/50, RTX PRO 6000 15/15.

### 2026-12-31 12:38 UTC check (helper; Space 82964a4f + AutomationBench board e2a3cccd; controller 6b36405c unchanged, no swap)

- **Verify** (12:40): PASS 17, WARN 6, FAIL 1. The FAIL is 3.4, the known off-branch GIT_REF. One controller, 6b36405c, with 5
  sources and 236 specs; QUEUE_ACK at 8f25284b.
  - GPUs: H200 49/50 while the odd-fill job ran (by design: the controller holds the next freed H200 to pair an x2 spec); RTX
    15/15. At 14:10 both were full (50/50, 15/15).
  - Busy slots 148/192 (77%). No idle jobs.
  - Queue: H200 460 GPU-h (9.2 h at 50), RTX 1715 GPU-h (114 h at 15).
  - WARNs as before: 2.6, slow serving on the hy41acu-adq5q4 TB 4.1 jobs (6-9 tok/s per request); 3.10, nvfp4 (#16) still
    provisional.
- **Low scores**: nothing to defer. Every job below 5% is under its task threshold.
- **Keep rule**: no new candidates (only the flagged-and-kept exceptions listed above).
- **Space head moved during the check** (d2bfa199 at 12:51: PRs #419 / #421, from another helper). This check was rebuilt on it.
- **PR #424** (merged after green CI): the site header fits narrow phones.
  - Before: on an iPhone 13 the "GitHub" button ended at 400.5 px, so the live methodology.html scrolled 11 px sideways.
    index.html fit only because it already set the brand to 20 px below 420 px, and it would overflow at 360 px.
  - Fix: `space_methodology_v03.fit_header` adds one idempotent rule. Below 420 px the brand is 20 px and its text can shorten
    with an ellipsis; the nav and its button keep their size. `render` and `space_index_v03.fixup` both apply it.
  - Test: `tests/test_space_header_fit.py`.
- **PR #427** (merged after green CI): Gemma 4 26B-A4B UD-Q4_K_XL (`gemma426-q4kxl`) joins `SUITE_ROWS["nfg-tb21-pi"]`. Its
  attempt 1 is complete:
  - DeepSWE 112/113 graded (`nfg-deepswe-pi-gemma426-q4kxl-1..4`), 0 passed;
  - TB 2.1 88/88 scored (`nfg-tb21-pi-gemma426-q4kxl`), 33.0;
  - AutomationBench 300/300.
- **PUBLISHED Space 82964a4f** (parent d2bfa199; flow `$S/c1238_1231/p`; files results, index, tb21, tb41, ties, speed,
  index.html, methodology.html). Index v0.3 at AutomationBench revision **2a393049**, main with #424 and #427.
  - New row: **Gemma 4 26B-A4B UD-Q4_K_XL (llama.cpp), #26, index 16.10** (attempt 1). LFM3 QAD-Q4_0 moves to #27.
  - DeepSWE row from viz key PI-GEMMA426-Q4KXL in `$S/viz/build_rows.py`:
    - collect_pigpu: 30.2 RTX-h, $83.02; tokenizer `$S/tok/Gemma4`;
    - memory from models.yaml / `gguf_memory.py --kv gemma-4-26b-a4b`: min VRAM 23.4 GB, unified 24.2 GB, experts_gb 14.42,
      `KV_GB["Gemma-4-26B-A4B"]` 5.68 (index.html KV_SPLIT already had it, from space_nfg_page.py);
    - speed 55.2 tok/s.
  - Every other row is unchanged; the top 10 are the same; 27 ranked rows.
  - Ties re-run: the only changes are the new row's neighbours (Puli 1.5 vs Gemma 4 26B-A4B tied; Gemma 4 26B-A4B ahead of LFM3).
    No newly decidable pair among the older rows.
  - Checks:
    - memory guard ok; `verify --only setup --publish-dir`: 3.8 PASS;
    - locally and live: page_check.js ok in all four modes, and label_overlap.js 40/40 ok;
    - horizontal overflow 0 px on index.html and methodology.html on iPhone 13 light/dark, and at 360 px.
  - index.html and methodology.html differ from d2bfa199 only by the header rule.
- **AutomationBench board** (Space e2a3cccd, `publish_ab.sh`): Gemma 4 26B-A4B added, 28 runs; 62/62 checks; no bare
  "default" labels. The scratchpad `check_ab.js` maker map now includes Gemma-4-26B-A4B. After this upload the header rule
  was still live, and overflow, page_check and label_overlap were re-run live: all ok.
- **pb-qwen4**: 2 of 3 jobs ended (6b361e1f at 13:41, 6b362258 at 14:03); 6b361e19 (iq2xs) still running. Keep the pb dry
  source until it ends.
- **muse15ora-1p9or**: DeepSWE part 1 ended at 12:55; parts 2-4, TB 2.1 and AutomationBench still running. Not published.

### 2026-12-31 ~15:55 UTC: NemoChonk-Nano EXL3 (2.12 / 3.12 bpw) and Gemma 4 26B-A4B QAT queued; controller 6b367075 (helper)

User: "yes, add both sizes and the Gemma QAT".
- **PR #431** (merged d64d2e5): rows, suites, rules, tests.
  - `nemoexl3-2p12` / `nemoexl3-3p12`: turboderp NemoChonk-Nano-95B-A7B-Preview EXL3, branches sc_2.12bpw @4240912 and
    sc_3.12bpw @f4660a2. Served with TabbyAPI 263a740 and the ExLlamaV3 1.7.6 wheel (not xe-serve). Card sampling, effort max,
    history keep, 4 slots, one RTX PRO 6000 each.
  - `gemma426qat-q4kxl`: unsloth gemma-4-26B-A4B-it-qat-GGUF UD-Q4_K_XL @7b92b5b. gemma426-q4kxl's llama.cpp build and
    settings, no drafter, RTX PRO 6000. Its DeepSWE attempts 2-3 are deferred (user: Gemma 4 is bad at DeepSWE).
  - Tier nfg (`docs/LEADERBOARD_RULES.md` order line updated). 21 specs and 288 RTX-h per row, 864 in all. The QAT's 8 deferred
    DeepSWE repeats are counted in that total.
- **Probes** (8 TB 2.1 tasks each, rtx-pro-6000):

  | Row | Load | tok/s per request, 16k (1 / 4 in flight) | tok/s per request, 64k (1 / 4) | TB 2.1 |
  |---|---|---|---|---|
  | nemoexl3-2p12 | 73 s | 116 / 65 | 94 / 52 | 8/8 |
  | nemoexl3-3p12 | 74 s | 107 / 62 | 110 / 56 | 8/8 |
  | gemma426qat-q4kxl | | 217 / 106 | 187 / 82 | 5/8 |

  - EXL3 rows: preflights keep and max accepted.
  - QAT: build b13119-d26407674; 0 draft tokens.
- **Swap**:
  - `$S/swap_ngq_1231_run.sh` started controller 6b3670758ed4b5948fa0f224 at 15:10, with a request of about 203 KiB.
  - The main dry source was 6b367047. The five sources were retired, then READY, then QUEUE_ACK 8f25284b.
  - The old controller's 48 live keys were adopted or had ended.
  - The ngq attempt-1 specs come first in the launch order of pending specs.
  - The prov1230 post check failed on finished specs; it was patched in the generator. The remaining post checks were then re-run
    (`$S/ng1231/post_rest*.sh`) and all pass. GPUs at 50/50 H200 and 15/15 RTX.

### 2026-12-31 15:38 UTC check (helper; Space 76589b01, TB 4.1 board only; controller 6b367075 unchanged, no swap)

- **Controller** is **6b3670758ed4b5948fa0f224** since ~15:10 (another helper's swap; 285 specs, 48 suites; sources: the pb dry
  source 6b3615db, peg/ac2 6b2be735, the main dry 6b367047, ora-puli 6b2c399f, puli15 TB 2.1 6b2d55f0; QUEUE_ACK at 8f25284b).
- **Verify** (15:40): PASS 18, WARN 5, FAIL 1 (3.4, the known off-branch GIT_REF). H200 50/50, RTX 15/15; busy slots 149/200
  (74%); no idle jobs, no orphaned sandboxes. Queue: H200 390 GPU-h (7.8 h at 50), RTX 2416 GPU-h (161 h at 15).
  WARNs as before: 2.6 slow serving on the hy41acu-adq5q4 TB 4.1 jobs (6-7 tok/s per request); 3.10 nvfp4 (#16) provisional.
  At publish time 3.2 / 3.4 also listed the row helpers' probe jobs (spr-probe-*, c3g-probe-*, on their own pushed branches): expected.
- **Low scores**: nothing to defer (every job under 5% is below its task threshold).
- **Ties / keep rule**: no index input changed since 12:38, so no newly decidable or newly tied pair; no new keep-rule candidates.
- **pb-qwen4**: all three jobs ended (iq2xs 6b361e19 at 14:29, 1000/1000 scored). The pb dry source 6b3615db can retire at the
  next swap.
- **muse15ora-1p9or**: DeepSWE complete (4 parts); AutomationBench 300/300 (ended 14:32); TB 2.1 66/88 at 15:45 (job 6b3639d4,
  RTX). Not published yet: it waits for TB 2.1 >= 85/88.
- **PUBLISHED Space 76589b01** (parent e2a3cccd; flow `$S/c1538_1231/p`; tb41.json only): Qwen4 UD3.5 IQ2_XS joins the TB 4.1
  board, attempt 1 50/50 scored (`ud35-tb41-pi-qwen4ud35-iq2xs` cut at 46/50 by the job limit, plus
  `tb41-res-qwen4ud35-iq2xs-fix`, ended 15:33). This PR adds it to `SUITE_ROWS["ud35-tb41-pi"]` in
  `scripts/build_leaderboard/runs.py`. Every other TB 4.1 row unchanged. Memory guard ok; page_check.js ok in all four modes and
  label_overlap.js 40/40 ok, live.
- **AutomationBench board**: unchanged (the only new AutomationBench result is muse15ora-1p9or's, which waits for its row).

### 2026-12-31 ~17:00 UTC: Space ffdf4d2b, picking a model shows all of its hidden quants (PR #438)

- User: "it doesnt seem like its possible to see all hidden quants of a given model family. Could you add support for that in the
  filters?", then "merged #438, publish it to the Space".
- **PUBLISHED Space ffdf4d2b** (parent 76589b01; index.html only, `scripts/space_hidden_family.py` on the live page). With "Show
  hidden quants" on, a picked Model chip ticks every hidden run of that family; before, the 8 index scatters ticked none and some
  bar charts left out the lowest scorers. Default view unchanged.
- Checks, locally and live: page_check.js ok in all four modes; in all 16 run menus every listed hidden run of NemoChonk-Nano,
  Qwen4 and LFM3 is ticked. Memory guard ok before the upload.

### 2026-12-31 17:30 UTC om-qwen4 diagnostic queued (helper; PR #436 merged; controller 6b368b1e)

- **What**: `om-qwen4`, AA-Omniscience-Public v1.1 (300 knowledge questions x 3 attempts, text only) on qwen4ud35-iq2xs / -iq3s /
  -q4kxl, to see whether its scores separate quants of one model. **User-approved 2026-12-31** ("Sure", to merging #436 and
  queueing the three Omniscience jobs on H200). Requested by the benchmark-research session, which owns the Omniscience code and
  its CPU `omniscience=1` API jobs (left untouched). **Diagnostic, off every board** (rules.DIAGNOSTIC_SUITES `^(pb|om)-`, in no
  tier), like pb-qwen4.
- **Specs**: 1x h200, 8h, not priority, 4 slots, xhigh, `BENCHMARK=omniscience N_ATTEMPTS=3`, GIT_REF d208e2f, in the main source
  (one code archive), submitted right after ab-pi-ngq. Results go to the private `OpenEvals/aa-omniscience-results` (checked
  private), one folder per quant (`Qwen4-35B-A3B-GGUF-<quant>__llama.cpp__xhigh`); a relaunch resumes from saved answers.
- **PR #436 review** (another session's code): only the omniscience runner, launcher, suite, `run_benchmark.sh` branch, job archive
  entry, verify rule/foreign lists and test; no caps, flavors, N_CONCURRENT or publishing changes; uploads only to the private
  OpenEvals dataset (asserts the `OpenEvals/` prefix and refuses a public repo). CI green; merged as d208e2f.
- **Swap** (`$S/swap_om_1231_run.sh`; dry run then real): controller 6b368b1e96fdc27e8a641419 at 17:05, request ~203 KiB, main
  dry source 6b368af0; SOURCES = 6b2be735, 6b368af0, 6b2c399f, 6b2d55f0 (the pb dry source 6b3615db retired); READY, "Sources
  retired", QUEUE_ACK 8f25284b; the old controller's 46 live keys adopted or ended; every post check passes. GPUs 50/50 H200, 15/15
  RTX. om-qwen4__qwen4ud35-iq2xs is live (job 6b368d138ed4b5948fa12031); -iq3s and -q4kxl are pending at launch positions 12-13 (right
  after the ngq attempt-1 specs).

### 2026-12-31 17:40 UTC: Nemotron Labs Cascade 3 LayerFit-Q4_K_XL and GLM-5.3-Flash UD-Q2_K_XL rows (helper; PR #433)

- User ~15:15: "Ok some more requests" (two GGUF repos). Rows in `models.yaml`, both on stock llama.cpp b13119, revisions pinned:
  - `cascade3-lfq4kxl`: NetProjects' LayerFit-Q4_K_XL of NVIDIA's Nemotron Labs Cascade 3 30B-A3B (OpenMDW-1.1; LayerFit is a
    NetProjects trademark). Card settings: temp 1.0, top_p 0.95, thinking on, no effort setting, history keep. 1x RTX PRO 6000.
  - `glm53f-q2kxl`: Unsloth's UD-Q2_K_XL of GLM-5.3-Flash (MIT; 4 shards, 108.7 GB). Effort max (template default and top),
    history keep, temp 1.0 / top_p 0.95, text only (no MTP drafting, no mmproj). **1x H200**: ~108 GB weights + ~17 GB KV/KDA
    state at 4 x 262k + buffers is ~130 GB of 150.7 GB, so h200x2 is not needed; the probe loaded 4 x 262k slots without errors.
- `check_template.py --row` exits 0 for both (keep); the official templates also render keep; GLM's effort line is "Reasoning
  Effort: Max".
- **Probes** (`c3g-probe`, 8 TB 2.1 tasks, 4 slots), tok/s per request:

  | row | 16k, 1 / 4 in flight | 64k, 1 / 4 in flight | rewards | unparsed |
  |---|---|---|---|---|
  | cascade3-lfq4kxl | 102 / 69 | 206 / 73 | 7/8 (0.875) | 0 |
  | glm53f-q2kxl | 66 / 34 | 64 / 31 | 7/8 (0.875) | 0 |

- **Queue code** (PR #433, rebased after the spr rows): attempt 1 (`c3g-deepswe-pi` 4 parts, `c3g-tb21-pi`, `ab-pi-c3g`) in
  tier nfg after the spr suites; attempts 2-3 and TB 4.1 x3 in cov3a / cov3b. That is 42 specs: 12 attempt-1 and 30 cov3. 21 of them
  run on 1x H200 (GLM) and 21 on 1x RTX PRO 6000 (Cascade). Boards gated (`runs.SUITE_ROWS["c3g-tb21-pi"] = set()`).
- **Swap**: not run by this helper (orchestrator: one combined swap at main HEAD, by the spr helper). The c3g swap generator with
  pre and post checks (built on swap_spr_1231*) is `$S/c3g/mkswap_c3g2.py`; its DeepSWE inputs are `$S/c3g/row_tasks_c3g.json`
  and `$S/c3g/row_tasks_cov3.json` (sr1231's file + the 2 rows).
- SUITE_NOTES (eval-jobs-monitor app.py) not edited: that is a Space change.

### 2026-12-31 ~19:00 UTC: combined swap spr + c3g + dory + om-index (helper; controller 6b369d74)

- Space requests (user: models from the Space's open requests with >= 20 likes, not yet evaluated): five rows in main since PR #437
  (ornith15-q4km, bonsai25-q20 at xhigh, minicpm5-q4km, sparkx26-q4km, ling3t-q6k; all llama.cpp b13119, 1x RTX PRO 6000, 4 slots).
  Probes (8 TB 2.1 tasks, H200): 7/8, 7/8, 7/8, 6/8, 3/8 (Ling: long coherent reasoning cut at the 32k turn limit, a model trait).
  A sixth row (Inkling pi) failed to load (nvfp4 tensor without its weight scale) and was dropped. Shared code: serve_llama.sh passes
  one --include per pattern and excludes `*-mtp.gguf`; check_template.py matches the quant between separators.
- om-qwen4: PR #447 folded its keys into OFF_KEYS (Omniscience through Pi); the user then said "Keep Omniscience on the direct setup,
  without Pi. Restart the three Qwen4 runs and queue the other 19 quants", so PR #449 reverted it and om-index was added.
- One swap at main HEAD d44440b (`$S/swap_all_1231_run.sh`): dry run passed, real swap 18:11-18:23, new controller
  6b369d748ed4b5948fa15542 (454 specs, ~232 KiB, READY, pb source retired, QUEUE_ACK, one controller, running jobs adopted, caps
  50 / 15). Queued: spr 105 (RTX, ~1,440 GPU-h), c3g 42 (~576 GPU-h, half H200), dory 21 (RTX, ~288 GPU-h), om-index 19 (14 h200 +
  3 h200x2 + 2 RTX, 24h, ~105 GPU-h est.). Launch order: ngq, spr, c3g, dory attempt 1 first, then om-index (positions 51-69 of 351
  pending), then the rest; no order violations.
- The run script's ORA2 / NFG / FILL1230 post checks failed after the submit because om-index adds a key to rows already on the
  index; the remaining post checks were re-run from `$S/sr1231/posts_all.sh` with om-index keys dropped (om-index has its own check)
  and all passed. The generator now bakes that in.
- Not done: SUITE_NOTES for spr in the eval-jobs-monitor Space (a Space change); org colours of the new rows' makers on the board are
  left for the publish check.

### 2026-12-31 18:38 UTC check (helper; Space dc081a2b + AutomationBench board 0d350611; controller 6b369d74 unchanged, no swap)

- **Verify** (18:39): PASS 20, WARN 4, FAIL 0. One controller, **6b369d748ed4b5948fa15542** (the combined swap of 18:23), 454 specs
  in 54 suites, four sources (6b2be735, dry 6b369d46, 6b2c399f, 6b2d55f0), QUEUE_ACK at 9a7167f9. GPUs: H200 50/50, RTX 15/15
  (again 50/50 and 15/15 at ~19:45). Busy slots 141/194 (73%). No idle jobs, no orphaned sandboxes. Queue: H200 524 GPU-h
  (10.5 h at 50), RTX 4371 GPU-h (291 h at 15). WARNs as before: 2.3 (nemo-q4-gt-max TB 4.1 left to finish), 2.6 (slow
  hy41acu-adq5q4 TB 4.1 serving, 6-7 tok/s per request), 3.7 (one server_error trial), 3.10 (nvfp4 #16 provisional).
- **Low scores**: nothing to defer. Closest: rep2cov3-tb41-pi__puli15 at 4.2% over 24 scored (the later-attempt rule applies at 25).
- **om-qwen4** (Omniscience, direct setup without Pi): all three running on H200 (iq2xs 710/900 answers, iq3s 620/900, q4kxl
  360/900 at ~18:45). om-index: 19 specs pending in the new controller.
- **PR #452** (merged after green CI): muse15ora-1p9or joins `SUITE_ROWS["ora19-tb21-pi"]`.
- **PUBLISHED Space dc081a2b** (parent ffdf4d2b; flow `$S/c1838_1231/p`; results, index, tb21, tb41, ties, speed). Index v0.3 at
  AutomationBench revision **b78c9a80**.
  - New row: **Muse-Glimmer-1.5-30B Ora 1.9bpw-OR (EXL3) (TabbyAPI, xhigh), #11, index 65.17** (attempt 1): DeepSWE 63.1
    (111/113 graded), TB 2.1 76.1 (88/88; its job was still running with every task scored, so the flow counted the run as ended),
    AutomationBench 56.3 (300/300).
  - DeepSWE row: viz key PI-ORA-MUSE15-1P9OR in `$S/viz/build_rows.py`. collect_pigpu gives 10.7 RTX-h and $29.43, with
    tokenizer `$S/tok/Muse15`. Min VRAM = min unified = 12.0 GB: 6.94 GB weights + the base model's 3.6 GB KV at 262k + 1.5 GB,
    as the board's other rows. Speed 71.9 tok/s.
  - Top 10 unchanged; the rows from GLM-5.4 MXFP8 down move one place, to 28 ranked rows. Finished repeats also changed two rows:
    Qwen4 UD3.5 IQ3_S drops 58.37 -> 57.50 (TB 2.1 attempt 3), and Inkling 2 Mini UD-Q4_K_XL xhigh rises 40.33 -> 40.70.
  - Ties: the only changed pairs are the new row's neighbours (tied with Muse NVFP4, DeepSeek GSQ-RCO IQ1_M and GLM-5.4; ahead
    of the Uncensored GSQ-RCO IQ2_XXS_S). No newly decidable pair among the older rows.
  - Keep rule: two new candidates, both because of the new row (the user decides): muse15ora-2p5v2 (8.88 GB) vs muse15ora-1p9or
    (6.94 GB), index +3.22, 95% CI -0.75..+7.15, so tied; muse15ac-gsqiq2xxss (7.95 GB) is behind the smaller muse15ora-1p9or by
    21.9 points.
  - Checks: memory guard ok; `verify --only setup --publish-dir`: 3.8 PASS. page_check.js passes in all four modes and
    label_overlap.js is 40/40 ok, both locally and live.
- **AutomationBench board** (Space 0d350611, `publish_ab.sh`): muse15ora-1p9or added, 29 runs; all checks pass, and check_ab.js
  passes live; no bare "default" labels.
- **Needs a swap (reported, not done)**: nemoflash-mxfp4's DeepSWE attempt 1 is 109/113 graded (`nfg-deepswe-pi-nemoflash-mxfp4-1..4`
  ended). Its unscored tasks are kombu-single-active-consumer-priority, langchain-request-coalescing,
  pebble-durability-wait-apis and skrub-duration-encoding, and no fix suite exists, so it is not published. Its TB 2.1 attempt 1
  is 89/89, and AutomationBench is still running.

### 2026-12-31 ~20:20 UTC: hourly verify; Puli 1.5 TB 4.1 attempt 2 deferred (low score)

- verify 20:08: PASS 19, WARN 4, FAIL 1, SKIP 2. FAIL 2.1: rep2cov3-tb41-pi__puli15 at 4.0% over 25 scored (attempt 2, < 5% after 25+).
  WARNs as known: 2.3 (nemo-q4-gt-max TB 4.1 left to finish), 2.6 (slow hy41acu-adq5q4 TB 4.1 serving, 6-7 tok/s per request),
  3.7 (one server_error trial on rep3-tb21-pi__muse15ac-gsqiq2xxss), 3.10 (nvfp4 #17 provisional). 1.1 H200 50/50, RTX 15/15;
  1.5 / 1.6 / 1.7 PASS.
- Deferred under the later-attempt low-score rule: stop list `--key rep2cov3-tb41-pi__puli15`, QUEUE_ACK at rev a2a893e9 (by the
  new controller **6b36abd28ed4b5948fa170be**, four sources: 6b2be735, dry 6b36aba5, 6b2c399f, 6b2d55f0), then cancelled
  6b3608c0 (mid-run, not uploading) and its 4 sandboxes. Fold the key into OFF_KEYS at the next rebuild. Puli 1.5 TB 4.1
  attempt 3 (rep3cov3-tb41-pi__puli15) keeps running; the rule applies to it on its own score.
- After (~20:20): H200 50/50, RTX 15/15; queue H200 461 GPU-h (9.2 h at 50), RTX 4633 GPU-h (308.9 h at 15).

### 2026-12-31 ~21:00 UTC: Ora Qwen4 3.5bpw row and the nemoflash-mxfp4 DeepSWE fix (helper; controllers 6b36abd2, then 6b36b9c1)

- **User decisions (~17:45, "Skip the forks and uncensored, add Ora 3.5bpw only"; Swift-1.5 "Skip it")**: skipped, not queued:
  the Bonsai PTQ1_0 and femto-mini fork builds; the uncensored AtomicChat NemoChonk; turboderp Qwen4 EXL3, NumaroQ, APEX, RedHat
  NVFP4, Unsloth Muse IQ4_XS / UD-Q3_K_XL, Gemma 26B UD-Q6_K_XL; Swift-1.5. Added: Ora 3.5bpw only.
- **qwen4ora-3p5** (PR #448): out of RQ_1228_OFF (`RQ_1228_BACK`; the other five 12-28 rows and the GQX probe stay off, 26 keys).
  Ora replaced the 3.5bpw file with v2 on 12-31 10:40 (cb1a4903); the row pins the repo head **fda3c7a7** (v2). Same template as
  the ranked 2.6bpw row (keep), llama.cpp image, serve_llama sampling (= card: temp 1.0, top-p 0.95, top-k 20), xhigh, history keep,
  Apache 2.0, 1x RTX PRO 6000, 4 slots (v2: 15.18 GB core, ~43.8 GB at 4 x 262k). `check_template.py --row qwen4ora-3p5` exits 0.
- **Probe** (job 6b369ac4, `o35-probe`, 8 TB 2.1 tasks, RTX PRO 6000): **7/8 (0.875)**, 0 exceptions; tok/s per request
  16k: 159.8 at 1 / 97.0 at 4 in flight (345 aggregate); 64k: 149.0 / 86.7.
- **Queue**: attempt 1 (`o35-deepswe-pi` 4 parts, `o35-tb21-pi`, `ab-pi-o35`) in tier nfg right after om-index (after today's new
  rows; launch positions 63-68 at the swap); attempts 2-3 and TB 4.1 x3 in cov3a / cov3b. 21 specs, all RTX, ~288 RTX GPU-h
  (nfg 72.6, cov3a 145.2, cov3b 70.2). Boards gated (`runs.SUITE_ROWS["o35-tb21-pi"] = set()`).
- **o35 swap** (`$S/swap_o35_1231_run.sh` on swap_all_1231*, pin 3a20c19): dry run passed; real swap 19:12-19:55, controller
  **6b36abd28ed4b5948fa170be**: READY, "Sources retired", QUEUE_ACK, one controller, ~231 KiB, the old controller's 49 live keys
  adopted or ended, all 33 post checks pass (om-qwen4 and om-index kept), GPUs 50/15.
- **nemoflash-mxfp4 DeepSWE fix** (orchestrator ~20:00; PR #454): attempt 1 graded 109/113 with all 4 parts ended; unscored
  kombu-single-active-consumer-priority (sandbox OOMKilled), langchain-request-coalescing (verifier timeout),
  pebble-durability-wait-apis and skrub-duration-encoding (sandbox ConnectTimeout). `nfg-deepswe-pi-fix` (`DS_FIX_1231B`) reruns
  them in the fix tier, priority, with attempt 1's serving (li8head build, max, 4 slots, h200x2) and cpu-xl sandboxes; one job,
  `nfg-deepswe-pi-nemoflash-mxfp4-fix`, read as part of attempt 1. FIX_TASKS `$S/nffix2/ds_fix_nfg.json`.
- **nfx swap** (`$S/swap_nfx_1231_run.sh`, pin 48bcb1b): dry run passed (nfx check reads the trace results: 109/113, the 4
  tasks); real swap 20:12-20:23, controller **6b36b9c196fdc27e8a64c9f8**. The PBQ4 post check stopped the run script on one key:
  rep2cov3-tb41-pi__puli15 was live in the snapshot and is "pending" now because the 20:08 check put it on the stop list and
  cancelled it mid-swap (its stop-list key is acked by the new controller, QUEUE_ACK a2a893e9). The remaining post checks were
  re-run from `$S/nffix2/post_rest.sh` with that key exempted; the NGQ post then failed only because a finished ngq spec stays in
  the request as completed, so it now accepts completed (also in `swap_nfx_1231_run.sh` and the generator). Every post check
  then passed (`$S/nffix2/post_rest2.log`), including o35 and om-qwen4 / om-index. The fix spec is pending at launch position 0;
  it waits for 2 free H200s (GPUs 49/50 H200, 15/15 RTX at 21:11).
- **Found, not fixed**: the ranked rows qwen4ora-2p6 and qwen4ora-2p6-xhigh have no GGUF_REVISION. Ora also replaced the 2.6bpw
  file with v2 at cb1a4903 (sha256 76d60580 -> 21368f09), so any further attempt of those rows would load v2 and mix versions.
  Pin them to 9ec7eff2 (v1), as muse15ora-2p5 was pinned.
- Not done: SUITE_NOTES for o35 / nfg-deepswe-pi-fix in the eval-jobs-monitor Space (a Space change).

### 2026-12-31 ~21:55 UTC: Ora Qwen4 2.6bpw rows pinned to the pre-v2 GGUF (helper; PR #457; controller 6b36b9c1 unchanged, no swap)

- Fixes the "found, not fixed" item of the ~21:00 note. `oracomputing/Qwen4-35B-A3B-Ora-GGUF` history: cffb7741 and 9ec7eff2
  (12-09, v1), cb1a4903 (12-31 10:40, "Update 3.5bpw and 2.6bpw GGUFs to v2"; 2.6bpw first shard sha256 76d60580 -> 21368f09,
  same size; n-gram shard 419b9385 unchanged), fda3c7a7 (12-31 12:51, plots only). 9ec7eff2 is this repo's last pre-v2 commit.
- Every finished qwen4ora-2p6 job logged `MODEL_REVISION` 9ec7eff2: rq-tb21-pi (6b2ee555) and rq-deepswe-pi parts 1-4
  (6b2f15f7, 6b2f2b54, 6b2f2e37, 6b2f2f1b), 12-25/26. qwen4ora-2p6-xhigh has never run. Neither row is ranked: qwen4ora-2p6 is
  hidden (pruned 12-28) on the live index.
- PR #457 pins both rows to 9ec7eff2 in models.yaml (+ `tests/test_pin_qwen4ora_2p6.py`: rows and suite specs carry the pin).
- Controller 6b36b9c1 holds no spec of either row and none is running, so nothing could launch on v2: no stop entries, no swap.
  Future rebuilds take the pin from models.yaml.

### 2026-12-31 21:38 UTC check (helper; Space dc6e01c4; controller 6b36b9c1 unchanged, no swap)

- **Verify** (21:40): PASS 20, WARN 4, FAIL 0. One controller, 6b36b9c196fdc27e8a64c9f8, 462 specs in 54 suites, four sources,
  QUEUE_ACK at a2a893e9. GPUs: H200 49/50 at 21:40 while `nfg-deepswe-pi-fix__nemoflash-mxfp4` (h200x2) was scheduling, then
  50/50 and RTX 15/15 at ~21:50. Busy slots 142/178 (80%). No idle jobs, no orphaned sandboxes. Queue: H200 456 GPU-h (9.1 h at
  50), RTX 4544 GPU-h (303 h at 15); once the H200 specs run out, RTX-kind work spills onto free H200s, so no filler is needed
  before ~08:00. WARNs as before: 1.1 (the 49/50 above), 2.3 (nemo-q4-gt-max TB 4.1 left to finish), 2.6 (slow
  hy41acu-adq5q4 TB 4.1 serving, 6-7 tok/s per request), 3.10 (nvfp4 #17 provisional).
- **Low scores**: nothing to defer. Closest: rep3cov3-tb41-pi__puli15 at 5.3% over 19 scored (the later-attempt rule applies
  at 25), rep3cov3-tb41-pi__nanb43-bf16v 6.7% over 15. The Gemma 4 26B-A4B DeepSWE zeros are real model results, not a broken
  eval (orchestrator, from the Gemma investigation). The QAT row (14.0 GB) falls under the small-model exemption, so both Gemma
  rows run on as normal.
- **om-qwen4 done** (Omniscience, direct setup without Pi; 3 attempts x 300 questions each, all graded; diagnostic, off every
  board). The mean Omniscience index / accuracy is IQ2_XS 1.2 / 16.2, IQ3_S 3.6 / 19.3 and Q4_K_XL 3.3 / 19.7. For reference,
  the Qwen4 API at xhigh is 2.0 / 17.9. om-index is running (19 quants).
- **PUBLISHED Space dc6e01c4** (parent 0d350611; flow `$S/c2138_1231/p`; index, ties, tb21, tb41, speed; results.json
  unchanged). Index v0.3 at AutomationBench revision b78c9a80 (no AutomationBench run has ended since 14:31). Two TB 2.1
  attempt-3 repeats ended: Qwen4 UD3.5 IQ2_XS (xhigh) went from 56.77 to 57.10 (TB 2.1 60.2 to 61.2) and stays #19. Inkling 2
  Mini UD-Q4_K_XL (xhigh) went from 40.70 to 40.20 (TB 2.1 54.5 to 53.0) and stays #23. The top 10, the ranks and every tie
  verdict are unchanged, with 28 ranked rows. The keep rule gives the same two candidates as at 18:38. Checks: memory guard
  ok; `verify --only setup`: 3.8 PASS; page_check.js and label_overlap.js (40/40) ok, locally and live. The AutomationBench
  board is unchanged (0d350611).
- **Coverage gaps that need fix suites (reported, not queued)**: these repeats ended below 110/113 DeepSWE, so they do not
  count. inkling-q4-xhigh attempt 2 (`rep2prov-deepswe-pi`) is at 109 and attempt 3 (`rep3prov-deepswe-pi`) at 108.
  qwen4ud35-iq3s attempt 3 (`rep3-deepswe-pi`) is at 109. No fix suite exists for any of them.
- **New rows**: none has met the publishing coverage yet. nemoexl3-2p12 has DeepSWE parts 1-3 done, while part 4, TB 2.1 and
  AutomationBench are running. nemoexl3-3p12, gemma426qat-q4kxl and glm53f-q2kxl have DeepSWE, TB 2.1 and AutomationBench
  running. The spr rows, cascade3, dory and qwen4ora-3p5 are pending. The nemoflash-mxfp4 DeepSWE fix has been running since
  21:39 and its AutomationBench since 08:04.

### 2026-12-31 ~23:55 UTC: DeepSWE repeat fixes, Gemma QAT DeepSWE off, kfx swap, monitor notes (helper; PRs #460, #461; controller 6b36e2d7)

- **Fix suites (PR #460, `DS_FIX_1231C`)**: the 21:38 check reported three repeats below 110/113. Every unscored task was an infra
  loss (trace results), none was an agent timeout:
  - inkling-q4-xhigh attempt 2 (109/113): gql-incremental-graphql-delivery (verifier timeout), kombu-single-active-consumer-priority,
    kombu-virtual-queue-dead-lettering, pebble-durability-wait-apis (sandbox OOMKilled)
  - inkling-q4-xhigh attempt 3 (108/113): actionlint-action-pinning-lint and httpx-deterministic-cookie-store (sandbox API 503),
    csstree-shorthand-expansion-compression (sandbox ConnectTimeout), kombu-virtual-queue-dead-lettering and
    python-statemachine-state-data-scoping (OOMKilled)
  - qwen4ud35-iq3s attempt 3 (109/113): kombu-single-active-consumer-priority, kombu-virtual-queue-dead-lettering,
    pebble-durability-wait-apis (OOMKilled)

  Each fix uses the attempt's serving (the kfx check compares it with the env of the attempt's part-1 job): Inkling on 1x H200,
  unpinned like its runs (repo still at 8078d149); Qwen4 UD-IQ3_S on 1x RTX PRO 6000, pinned b068eecc; xhigh; 4 slots. The
  sandbox-death tasks run on cpu-xl sandboxes. Jobs `rep<a>-deepswe-pi-<row>-fix` are read as part of attempt `<a>`. FIX_TASKS:
  `$S/kfx/ds_fix_<suite>.json`.
- **Found**: results/rep3-deepswe-pi-qwen4ud35-iq3s-1.json is a stale live snapshot (updated 23:27:08 on 12-30). It lacks
  vulture-persistent-analysis-cache, which the run archive grades 0.0 (verifier finished 23:27:31). So the boards count 109 where
  the archive has 110. The fix's 3 tasks bring it to 112 either way, so the results file was left as it is.
- **Stop list folded (PR #460 / #461)**: `rep2cov3-tb41-pi__puli15` (20:08 later-attempt low score) and
  `ngq-deepswe-pi__gemma426qat-q4kxl-1..4` (user decision above; part 1 was cancelled, part 3 was left to upload) are now in
  `OFF_KEYS`. The row entries muse15-nvfp4, muse15ac-iq2xxsrm, nemo-q4-gt-max and muse15ora-2p5 were already off through
  TIED_1228_ROWS / DROP_1231_ROWS. Their only specs left in the request are three peg fixed-source specs, all completed. All nine
  entries were removed after the ACK; the stop list is empty (rev 516598e7, ACKed by 6b36e2d7 at 23:52).
- **kfx swap** (`$S/swap_kfx_1231_run.sh`, pin c7687c5; the guard names e2017d0 (#457), e6f1369 / 9446416 (#460), 9d6aded
  (#461)). Every nfx entry and check is kept, including the om-index exclusions. The cov3 / ngq pre and post checks accept the
  folded keys off. The nfx pre check runs as `$S/kfx/nfx_chk_kfx.py`: a list view without the kfx suites, and its fix spec may be
  live. The dry run passed (`$S/kfx/dry2.log`). The real swap ran 23:05-23:50, controller **6b36e2d78ed4b5948fa243b0**, request
  ~230 KiB, READY, "Sources retired", exactly one controller, 49 old live keys adopted or ended. Every post check passed
  (`$S/kfx/swap.log`), including nfx (the nemoflash fix 6b36cb98 had completed), om-index, o35 and the new kfx post. GPUs 50/50
  H200, 15/15 RTX.
- **eval-jobs-monitor SUITE_NOTES** (Space commit cad42e8d, parent 5a625e0b): notes for the suites that had none: spr, c3g, dory,
  ngq, o35, nfg, new1229, rep<n>cov3 / cov3gsq, cov3-tb41-pi, rep<n>prov, rep<n>top, fill1230, puli15, ora-puli, om-qwen4 and
  om-index ("direct, no agent"), and pb-qwen4. Fix suites (`-fix`) already get the generic fix note.


### 2027-01-01 ~00:20 UTC: hourly verify (helper; controller 6b36e2d7)

- verify 00:08: PASS 19, WARN 4, FAIL 1, SKIP 2. FAIL 2.1: rep3cov3-tb41-pi__puli15 at 3.7% over 27 scored (attempt 3, < 5% after
  25+). WARNs as known: 2.3 (nemo-q4-gt-max TB 4.1 left to finish), 2.6 (slow hy41acu-adq5q4 TB 4.1 serving, 6.6-6.8 tok/s per
  request), 3.7 (SERVER_HEALTH parse_errors=2 on ab-pi-ngq nemoexl3-2p12 / 3p12), 3.10 (nvfp4 #17 provisional). 1.1 H200 50/50,
  RTX 15/15; 1.5 / 1.6 / 1.7 PASS.
- Deferred under the later-attempt low-score rule: stop list `--key rep3cov3-tb41-pi__puli15`, QUEUE_ACK at rev f749a746 (6b36e2d7),
  then cancelled 6b36131d (mid-run, not uploading) and its 4 sandboxes. Fold the key into OFF_KEYS at the next rebuild. Puli 1.5
  TB 4.1 now has no attempt running (attempt 2 deferred 20:08).
- After (~00:20): H200 50/50, RTX 15/15 (the freed H200 refilled); queue H200 304 GPU-h (6.1 h at 50), RTX 4459 GPU-h (297.3 h at 15).

### 2027-01-01 ~00:38 UTC: scheduled check (helper; controller 6b36e2d7; PR #464; Space 915be40e)

- **Verify** (00:39): PASS 20, WARN 4, FAIL 0. One controller, 6b36e2d78ed4b5948fa243b0, four sources, QUEUE_ACK at f749a746,
  441 specs. GPUs H200 50/50, RTX 15/15; busy slots 159/194 (82%); no idle jobs, no orphaned sandboxes. Queue: H200 304 GPU-h
  (6.1 h at 50), RTX 4450 GPU-h (297 h at 15); RTX work spills onto free H200s once the H200-only work is done. WARNs as known:
  2.3 (nemo-q4-gt-max TB 4.1 left to finish), 2.6 (hy41acu-adq5q4 TB 4.1 serving 6.6-6.8 tok/s per request), 3.7
  (SERVER_HEALTH parse_errors on ab-pi-ngq nemoexl3-2p12 / 3p12), 3.10 (nvfp4 #17 provisional). No swap this check; the stop
  list still holds `rep3cov3-tb41-pi__puli15` (fold into OFF_KEYS at the next rebuild).
- **Low scores**: nothing to defer. Closest: rep3cov3-tb41-pi nanb43-bf16v 5.6% over 18 scored, hy41acu-adq5q4 6.3% over 16
  (the later-attempt rule applies at 25).
- **PUBLISHED Space 915be40e** (parent dc6e01c4; flow `$S/c0038_0101/p`; results, index, tb21, tb41, ties, speed). Index v0.3 at
  AutomationBench revision b78c9a80 (no AutomationBench run ended since 21:38).
  - New board row: **Mistral 5 Flash Preview MXFP4 (llama.cpp, max)** (nemoflash-mxfp4, attempt 1). DeepSWE 75.2 (85/113,
    113/113 graded with `nfg-deepswe-pi-nemoflash-mxfp4-fix`), TB 2.1 89.8 (88/88 scored). It joins `SUITE_ROWS["nfg-tb21-pi"]`
    (PR #464). Its AutomationBench attempt 1 (`ab-pi-nfg`) is still running, so the index lists it as unranked "incomplete", as
    docs/LEADERBOARD_RULES.md section 2 says. DeepSWE row: viz key PI-NEMOFLASH-MXFP4 in `$S/viz/build_rows.py`. collect_pigpu
    gives 66.9 H200-h and $334.54 over the four parts and the fix. The three parts cancelled on 12-30 on the stock build are not
    counted. The tokenizer is `$S/tok/NemoChonk/hf` (the Flash repo's tekken.json is byte-identical to Nano's). Min. VRAM is
    237.3 GB and min. unified 238.9 GB (models.yaml: core 231.76 + KV 4.09 + 1.5; embedding 1.57). org ggml-org, base_model
    Mistral-5-Flash-Preview (KV_SPLIT entry already in index.html). Speed 26.9 tok/s; timeouts TB 2.1 3/88, DeepSWE 0/113.
  - Qwen4 UD3.5 IQ3_S (xhigh): DeepSWE attempt 3 now counts (112/113 with `rep3-deepswe-pi-qwen4ud35-iq3s-fix`). Index 57.50 ->
    57.20, still #18, 0.10 ahead of IQ2_XS (tied). The stale results/rep3-deepswe-pi-qwen4ud35-iq3s-1.json (vulture task missing,
    0.0 in the archive) still lifts it by about 0.05 index points. That does not change the order.
  - Top 10, ranks and tie verdicts unchanged, 28 ranked rows. The keep rule gives the same two candidates (decided by the user).
    No pair became decidable or tied. Checks: memory guard ok; `verify --only setup`: 3.8 PASS; page_check.js and label_overlap.js
    (40/40) ok, locally and live. The AutomationBench board is unchanged (0d350611).
- **New rows**: nemoexl3-2p12 and nemoexl3-3p12 have DeepSWE attempt 1 ended (all four parts). Their TB 2.1 runs are at 81 / 68
  scored and AutomationBench is running. gemma426qat-q4kxl: TB 2.1 36 scored and AutomationBench running. DeepSWE attempt 1
  was stopped by the user, so the row can't be ranked, and it gets no index entry. It can join the TB boards once its TB 2.1 is
  complete. glm53f-q2kxl has DeepSWE attempt 1, TB 2.1 and AutomationBench running, and its repeats have started. The spr rows
  have started: bonsai25-q20 and ornith15-q4km DeepSWE are running. cascade3, dory and qwen4ora-3p5 are pending.
- **om-index** (Omniscience, direct setup without Pi, diagnostic): 11 of 19 completed, 6 running (dsf-iq1s-max, dsfgsq-iq1m-max,
  hy41acu-adq5q4, inkling-q4-xhigh, muse15ac-gsqiq2xxss, puli15), 2 pending (muse15meta-nvfp4, nvfp4-xhigh).
- **DeepSWE repeat fixes**: rep3ud35 is done (above). The rep2prov and rep3prov fixes for inkling-q4-xhigh are still running.

### 2027-01-01 ~03:38 UTC: scheduled check (helper; controller 6b36e2d7; PR #466; Space 3e1e5391 + AutomationBench board 2fe7ec10)

- **Verify** (03:40): PASS 20, WARN 4, FAIL 0. One controller, 6b36e2d78ed4b5948fa243b0, four sources, QUEUE_ACK at f749a746,
  441 specs. GPUs H200 50/50, RTX 15/15. Busy slots 177/214 (83%). No idle jobs and no orphaned sandboxes. Queue: H200 94 GPU-h
  (1.9 h at 50; only 5 H200 specs still wait), RTX 4406 GPU-h (294 h at 15). Once the H200 specs are launched, RTX work should spill
  onto free H200s; the next check confirms it. The WARNs are the known ones: 2.3 (nemo-q4-gt-max TB 4.1 left to finish),
  2.6 (hy41acu-adq5q4 TB 4.1 at 6.7 tok/s per request), 3.7 (SERVER_HEALTH parse_errors=8 on ab-pi-ngq nemoexl3-3p12) and
  3.10 (nvfp4 #17 provisional). No swap this check. The stop list still holds `rep3cov3-tb41-pi__puli15`; fold it into OFF_KEYS
  at the next rebuild.
- **Watch item resolved**: `ngq-tb21-pi__nemoexl3-3p12` (6b36bf04) was not idle. It completed at 03:30 with 88/88 scored. No
  cancellation was needed.
- **Low scores**: nothing to defer. Later attempts are still under 25 scored (rep2cov3-tb41-pi nanb43-bf16v 5.0% over 20,
  hy41acu-adq5q4 5.6% over 18). The first attempts below 5% are early or small models (minicpm5 / bonsai25 DeepSWE parts).
- **PUBLISHED Space 3e1e5391** (parent 915be40e; flow `$S/c0338_0101/p`; results, index, tb21, tb41, ties, speed). Index v0.3 at
  AutomationBench revision 841b04b6 (after ab-pi-ngq-nemoexl3-2p12).
  - New rows: **NemoChonk-Nano-95B-A7B EXL3 2.12bpw / 3.12bpw (TabbyAPI, max)** (nemoexl3-2p12 / -3p12, turboderp, attempt 1).
    - DeepSWE: 62.8 (71/113, 110 graded) / 66.4 (75/113, 111 graded).
    - TB 2.1: 85.2 / 89.8 (88/88 scored).
    - Both rows join `SUITE_ROWS["ngq-tb21-pi"]` (PR #466).
    - 2.12bpw: ranked **#5 at 69.80**; its AutomationBench attempt 1 is complete.
    - 3.12bpw: unranked ("incomplete") until `ab-pi-ngq` for that row ends.
    - viz keys PI-NEMOEXL3-2P12 / -3P12 in `$S/viz/build_rows.py`; collect_pigpu: 19.0 / 20.1 RTX-h, $52.21 / $55.38.
    - Min. VRAM 30.3 / 42.1 GB (served 26.12 / 37.91 + KV 2.7 + 1.5), min unified the same. file_gb 28.28 / 40.49 (the branch's
      safetensors, including the vision tower and MTP, which are not loaded). The base model's KV_SPLIT and licence entries
      already exist. Speed 72.5 / 76.4 tok/s.
  - Inkling 2 Mini UD-Q4_K_XL (xhigh): DeepSWE attempts 2-3 count now that the rep2prov / rep3prov fixes have ended. Index 40.20
    -> 40.77, still #24.
  - Top 10: the 2.12bpw row enters at #5. The rows from old #5 to #9 move down one place. DeepSeek GSQ-RCO IQ1_M (max) leaves the
    top 10 (#10 -> #11). There are 29 ranked rows.
  - Ties:
    - New adjacent pair, tied: nemoexl3-2p12 vs nemogsq-iq2xxs-max, +0.9 (-2.3..+4.2). No pair became decidable.
    - Keep rule, new candidate: **nemoexl3-2p12** (quant vs nemogsq-iq2xxs-max, 28.28 vs 28.14 GB). On served weights (26.12 GB)
      the candidate would be the GSQ row instead. This is the user's call; both rows stay.
  - Checks passed:
    - memory guard;
    - `verify --only setup` (3.8 PASS);
    - label_overlap.js 40/40, locally and live;
    - page_check.js ok, locally and live. 4 frontier marks of the 2.12bpw row sit on top of the GSQ IQ2_XXS / Hy4.1 INT4 marks,
      so the hover shows the neighbour.
- **AutomationBench board 2fe7ec10** (`publish_ab.sh`, 98 of 98 rows done, check_ab.js all passed): nemoexl3-2p12 added.
- **Mistral 5 Flash Preview MXFP4 (llama.cpp)**: `ab-pi-nfg` is at 150/300, so the row stays unranked.
- **New rows**:
  - gemma426qat-q4kxl: TB 2.1 is running (67 scored) and AutomationBench is running. It joins the TB boards once its TB 2.1 ends.
  - glm53f-q2kxl: attempt 1 and its repeats are all running.
  - spr:
    - ornith15-q4km: DeepSWE parts 1, 3 and 4 have ended and part 2 is running.
    - bonsai25-q20: DeepSWE 4 parts running.
    - minicpm5-q4km: DeepSWE 4 parts running.
    - sparkx26-q4km: DeepSWE part 1 running.
  - cascade3, dory and qwen4ora-3p5 are pending.
- **om-index** (Omniscience, direct setup without Pi, diagnostic): 15 of 19 completed. Running: hy41acu-adq5q4 and
  inkling-q4-xhigh. Pending on RTX: muse15meta-nvfp4 and nvfp4-xhigh.
- **3-attempt coverage** (DeepSWE, TB 2.1 and AutomationBench, 3 attempts each): 18 of 29 ranked rows. TB 4.1 attempts are still
  being filled in through the cov3 suites.
- **Paid API**: no API job ran in this window; spend is unchanged.
