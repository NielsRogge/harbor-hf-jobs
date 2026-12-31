# Leaderboard rules

The rules in force today for the [Local LLM Leaderboard](https://huggingface.co/spaces/OpenEvals/local-llm-leaderboard):
what is shown, hidden, ranked and queued. History and evidence stay where they were decided: PLAN.md (recent notes),
[docs/plan_archive/](plan_archive/) (older notes) and the pull requests named below. The design and evidence behind the
index are in [intelligence_index.md](intelligence_index.md).

These rules change only with the user's approval. Change this file in the same PR as the code, and log the decision in
PLAN.md. The constants live in code: `scripts/verify/rules.py` (with `.claude/skills/verify/RULES.md`),
`scripts/build_leaderboard/hidden.py`, `scripts/queue_suites.py` and `scripts/build_index_json.py`.

## 1. Index

| Version | Index = | Status |
|---|---|---|
| **v0.2** (live) | (DeepSWE-113 + Terminal-Bench 2.1) / 2, both with Pi | on the Space since 2026-12-28 |
| **v0.3** | (DeepSWE-113 + Terminal-Bench 2.1 + AutomationBench-300) / 3, equal weights, all with Pi | ready behind a switch; goes live once, around 2026-12-31, only after the user confirms |

- v0.3 bars show **run-to-run** 95% intervals on the fixed tasks; the task-sampling intervals stay in the hover card
  (user 2026-12-29 ~21:20, PR #313). Go-live steps: [INDEX_V03_SWITCH.md](INDEX_V03_SWITCH.md).
- v0.3 launches when (a) every ranked row has its AutomationBench attempts (up to 3), (b) the DeepSeek-V4.1-Flash max
  rows are ranked (dsf-q2kxl-max, dsfgsq-iq1m-max, dsf-iq1s-max), and (c) Sabi-Noema Q8_0's AutomationBench attempt 1 is
  complete (PLAN.md readiness lists; user approved bringing it forward to ~Dec 31, 2026-12-30 ~08:05).
- **PLE** is in no index, and its board is off the page (user 2026-12-30 ~09:50; `ple.json` stays on the Space). PLE runs
  are paused (user 2026-12-18 ~18:10).
- **Terminal-Bench 4.1** is a separate board (50-task subset), not in the index. It runs only for rows with
  TB 2.1 >= 20% (2026-12-25 20:10). Every row shown by default gets **3 attempts** at its top effort (user 2026-12-30
  ~22:15, "Yes, queue it all"; until then 2 attempts), like DeepSWE, TB 2.1 and AutomationBench; rows deferred by the
  low-score rule (section 8) stay excluded.
- API rows are references: ranked and drawn grey, never a GPU run, never dropped by the keep rule (a lower-effort API row
  is hidden like any other, section 3).

## 2. Inclusion: charts and index

User, 2026-12-30 ~13:45 UTC: "we should always add them to the individual charts once evals are in, and to the index once
all benchmarks that the index requires are in" (PR #352).

- **Charts**: a row that is not hidden is drawn on a benchmark's board and charts as soon as it has a complete score there.
  The page has no top-30 cutoff.
- **Index**: a row is ranked only once every benchmark the published index needs is complete (v0.2: DeepSWE + TB 2.1;
  v0.3: + AutomationBench attempt 1). Until then `build_index_json` lists it as unranked "incomplete", which the page does
  not draw.
- **Complete** means: DeepSWE >= 110 of 113 tasks graded, TB 2.1 >= 85 of 88 (install-windows-3.11 is left out for
  everyone), AutomationBench 300 of 300, TB 4.1 >= 48 of 50 on the first attempt. A repeat counts under the same thresholds.
- **Attempts**: up to 3 per benchmark; a task's score is its mean over the attempts that graded it. The benchmark boards
  show attempt 1; the index uses every complete attempt.

## 3. Reasoning effort

Every model is ranked at the highest reasoning effort its developer officially supports, every quant of a model at the
same level (user 2026-12-27 ~20:45; `rules.TOP_EFFORT` = `harbor_hf/reasoning_effort.py` LEVELS): Qwen4 and fine-tunes,
Inkling 2 Mini, Muse Glimmer 1.5 and Qwen3.8 at xhigh; NemoChonk, DeepSeek-V4.1-Flash and GLM-5.4 at max; Hy4.1 at high;
Gemma 4 with thinking on (no levels). Each row's name says its level.

- A lower-effort row is provisional until its top-effort twin lands; the twin is then ranked.
- **Lower effort on the boards** (`hidden.lower_effort`, user ~09:50 "we do everything on highest reasoning effort now"): on
  each board, a row is hidden at the filter level, label "lower effort (ranked at <effort>)", when the same quant at a higher
  effort has a score on that board. API and local rows alike. Until the top-effort row has a score on a board, the
  lower-effort row stays shown there; on the DeepSWE and speed boards it also stays while the index still shows it (PR #359).
- Every job with `REASONING_EFFORT` runs the effort preflight in FAIL mode.

## 4. Which quants are kept, which are hidden

User, 2026-12-30 ~14:00 ("Update the rules of what to keep vs what to hide based on this", after "keep Q4_K_XL and drop
MXFP4" for NemoChonk), ~14:52 ("Yes you can apply them") and ~14:58 (show the dropped rows behind the toggle, "so that
people know they aren't significantly better and sometimes a lot worse"). Code: `harbor_hf/keep_rule.py` (`EXCEPTIONS`,
`FINETUNES`, `SAME_SIZE`); this section is its spec (it replaced docs/KEEP_RULE.md).

1. **Same weights family**: rows are grouped by base model, whoever made the quant (official release, Unsloth, AtomicChat,
   ISTA-DASLab, ...) and whatever the engine, and compared at their ranked effort.
2. **A smaller quant that ties or beats a larger one wins.** Ties are the paired task bootstrap of `harbor_hf/ties.py`
   (same draws for both rows, 95% interval of larger minus smaller, over the index and each benchmark): the larger quant is
   a candidate when a smaller kept quant is tied with it or better on the index and not significantly worse on any
   benchmark. Size is weights GB.
3. **Within 5% of size** the quants count as the same size: prefer more completed attempts, then llama.cpp, then the
   official release (the module applies the first two).
4. **A larger quant is kept only if significantly better** than every smaller kept quant of its family (a fixed point over
   the kept set: only a kept row can make another a candidate).
5. **Fine-tunes** (Uncensored, ThinkingCap, Swift, pi-adapted, ...) are their own group, and a fine-tune row is also a
   candidate when it is **no better than a kept quant of its base model** that is no larger (within 5%). A fine-tune row
   smaller than every kept base quant stays, as a memory-frontier point.
6. **Exceptions**, never candidates (flagged instead): API rows; user-requested rows (Meta's Muse NVFP4, Unsloth Dynamic v3.5
   Qwen4, Hy4.1-flash Uncensored, Loyal Puli 1.5, Nanbeige BF16, Gemma 4, Hy4.1 GSQ; `keep_rule.EXCEPTIONS`); the
   DeepSeek-V4.1-Flash max rows of launch condition (b).
7. **Dropping a row is the user's decision.** The module and the checks only report candidates (or a batch the user has
   approved). An approved drop goes into `queue_suites.TIED_1228_ROWS` + `TIED_REASON`, its pending specs onto the stop
   list, then `OFF_KEYS` at the next swap. First batch (2026-12-30, `KEEP_1230_ROWS`): NemoChonk MXFP4 max, Muse UD-Q5_K_M,
   Muse GSQ-RCO IQ2_XS, Qwen4 pi-adapted Q8_0, Muse Uncensored IQ2_XXS_RM, Qwen4 Swift FP8 and ThinkingCap NVFP4. Second
   batch (user 2026-12-31 ~08:20, at the v0.3 launch, "Hide the old Ora row and drop NemoChonk Q4"; `DROP_1231_ROWS`): Muse
   Ora 2.5bpw (the old file, pinned 58f7004c, replaced by Ora 2.5bpw v2 of the same size) and NemoChonk UD-Q4_K_XL max
   (53.4 GB, tied with the kept GSQ-RCO IQ2_XXS max, 28.1 GB).

Candidates and the evidence for the boards:

    python -m harbor_hf.keep_rule INDEX.json OUTCOMES.json RESULTS.json [--out CANDIDATES.json] \
        --evidence-out scripts/build_leaderboard/keep_evidence.json

INDEX.json and OUTCOMES.json come from `build_index_json.py --version v0.3 --outcomes` (OUTCOMES stays private); RESULTS.json
is the Space's results.json (weights sizes). The evidence file holds aggregates only: the smaller row, both sizes, the index
difference and its interval, and the benchmarks where the row was significantly worse. `hidden.py` turns it into the hidden
row's `hidden_reason` and `hidden_vs`, and `scripts/space_hidden_vs.py` renders it in the hover card and the table badge,
generated, never hand-written, e.g. "Not better than Muse-Glimmer-1.5-30B NVFP4 (vLLM, xhigh) (17.4 GB vs 19.2 GB): index
+0.9 points [95% CI -1.6, +3.4]; significantly worse on AutomationBench" (or "Worse than ..." when significantly below);
`page_check.js` checks it.

The same decision applies on every board (DeepSWE, TB 2.1, TB 4.1, AutomationBench, index, speed), so a model shows the same
quants everywhere (PR #334); dropped rows stay behind the toggle with their comparison. Lower-effort twins are hidden per
board (section 3). Older decisions that still stand: lossless copies of an official release are hidden (Unsloth's NemoChonk
UD-Q8_K_XL, Unsloth's Muse NVFP4 GGUF); Gemma 4 UD-IQ3_XXS is hidden as far below its UD-Q4_K_XL (PR #348), in index
v0.3 too (user 2026-12-31 ~08:15, "hide Gemma IQ3_XXS"): the v0.3 build applies the same `hidden.apply("index", ...)` as
v0.2, so its hidden rows leave the ranking for `hidden_rows`.

## 5. Hidden levels

`scripts/build_leaderboard/hidden.py` moves hidden rows to each file's `hidden_rows` with `hidden_reason`, `hidden_label`,
`hidden_level` and `hidden_from`. Data and scores are kept; `unhide()` restores them for scripts that read a published file.

- **filter**: off the default view of every table and chart. The page's "Show hidden quants" toggle shows them muted, with
  a short label ("tied with a smaller quant", "worse than a smaller quant", "lower effort", "8-bit not better than 4-bit",
  ...) and the full reason in the hover card (keep-rule rows: the generated comparison, `hidden_vs`).
  They never get an index rank and are never on a frontier or base-model line (user 2026-12-30 ~09:50).
- **removed**: never on the page, not even behind the toggle: GigaChat4 (both rows; low scores, noncommercial) and
  DeepSeek-V4.1-Flash GSQ-RCO IQ1_S at high effort (its max twin stays at "filter"). `REMOVED_ON` removes a row from some
  files only (Gemma 4 UD-Q4_K_XL is off the index and speed files: no full DeepSWE score).

## 6. Pruned, tied, skipped and dropped sets

`scripts/queue_suites.py`; v0.3 leaves them out (`build_index_json.v03_off_rows`) and every board hides them.

| Set | What it means | Source |
|---|---|---|
| `PRUNED_1228_ROWS` | outside the top 30, more than 5 index points from the memory, time and cost frontiers, not its model's best row | 2026-12-28 ~13:45, PR #227 |
| `TIED_1228_ROWS` | tied with or no better than a smaller kept quant of its family; also the user drops since (8-bit policy, lossless duplicates, the keep rule's batches `KEEP_1230_ROWS` and `DROP_1231_ROWS`, `TIED_REASON`) | PRs #238, #240, #245, #311 |
| `SKIP_1228_ROWS` | skipped by the user (Magnitude's Muse IQ2_XXS) | PR #245 |
| `DROP_1228_ROWS` | fine-tunes no better than their base model's quants | PR #256 |

All four mean the same in practice: **no new work** (their pending specs are in `OFF_KEYS`; running jobs finish) and **scores
kept** (the data stays in the Space files under `hidden_rows`). Emptying a tuple brings its rows back.

## 7. No new 8-bit quants

User 2026-12-29 ~20:40 (PR #311): no 8-bit quant (GGUF Q8_*, FP8, INT8) beat its 4-bit-or-lower sibling meaningfully, so no
new 8-bit local row is added or queued (`queue_suites.NO_NEW_8BIT`; `tests/test_8bit_policy.py`). The 8-bit rows that
existed then are grandfathered (`EIGHTBIT_ROWS_1229`); API rows are exempt. ThinkingCap NVFP4 replaced ThinkingCap FP8 in
v0.3 and LFM3 Q8_0 left it. A fine-tune whose only row is 8-bit keeps it (Qwen4 Swift FP8, pi-adapted Q8_0, Sabi-Noema Q8_0).

## 8. Queue

- **Low scores** (2026-12-23 15:00 / 16:10, 2026-12-24 09:10): defer a first attempt under 5% once >= 50% of the
  benchmark's tasks are scored, except small models (weights <= ~16 GB), which run to the end; defer a 2nd or 3rd attempt
  under 5% after 25+ scored tasks. Record it in `harbor_hf/benchmarks/deferred_low.json`. Finished work is kept.
  Deferrals the user asked for by name are in `queue_suites.DEFER_KEYS`, with the reason: Gemma 4 26B-A4B UD-Q4_K_XL's
  DeepSWE attempts 2-3 (user 2026-12-30 ~22:30: "I'm pretty sure Gemma 4 is just bad at DeepSWE so I wouldn't waste another
  run on it"; its attempt 1 was at 0 of 69 scored and the small-model exemption had kept the rule from deferring it).
- **Repeats only for the top 30** of the index (2026-12-25 20:40; the v0.3 preview's top 30 since PR #318). A row that
  fell to #31-35 after its repeats were queued keeps them (they decide whether it belongs); at #36 or lower its pending
  repeats are deferred (2026-12-27 12:04). User-approved exceptions are in `rules.TOP30_EXCEPTIONS`.
- **Order** (`rules.QUEUE_ORDER`, PR #296): fix suites (not TB 4.1) > Unsloth v3.5 Qwen4 first attempts > Ora 2.5bpw v2
  (`ora2`, user 2026-12-30 ~17:30; then in the same tier the Ora 1.9bpw-OR EXL3 first attempts, `ora19-*`, user 2026-12-30,
  TabbyAPI build approved 2026-12-31 ~08:30; its attempts 2-3 and TB 4.1 are in `cov3a` / `cov3b`) > NemoChonk-Flash MXFP4 and Gemma 4 26B-A4B first attempts (`nfg`, user 2026-12-30 ~17:50)
  > AutomationBench coverage at top effort > AutomationBench attempts 2 and 3 > effort reruns > DeepSWE + TB 2.1 repeats > all TB 4.1 >
  requests (rq-*) > the 2026-12-30 queue filler for rows shown by default (`fill1230`, user ~17:40: DeepSWE / TB 2.1
  attempts 2-3 and TB 4.1 attempt 1 of ranked rows that lacked them) > the top-effort twins of the provisional ranked rows
  (`prov1230`, user 2026-12-30 ~21:15: nvfp4-xhigh's DeepSWE attempt-1 fix, DeepSWE / TB 2.1 attempts 2-3 of nvfp4-xhigh and
  inkling-q4-xhigh) > DeepSWE / TB 2.1 / AutomationBench attempts 2-3 of the rows added 2026-12-30 (`cov3a`, user 2026-12-30
  ~22:15: three attempts on all four benchmarks for every row shown by default) > the rows added 2026-12-29 (new1229) > the
  same attempts 2-3 of the Hy4.1-flash GSQ-RCO rows (`cov3gsq`, after their attempt 1) > TB 4.1 attempts 1-3 for every row
  shown by default (`cov3b`). Deferred specs launch last.
- **Diagnostic suites** (`rules.DIAGNOSTIC_SUITES`, `pb-*`): runs no board or index reads, outside the order above. The
  PerceptionBench pilot on the three Qwen4 UD3.5 quants (`pb-qwen4`, 1,000 questions, h200, results in the private
  `OpenEvals/perceptionbench-results`) launches first, at the next free H200s (user 2026-12-31 ~08:50 UTC: "Fifth code
  source, at the front of the queue"). It runs PR #375's code from its own dry source, the one extra controller source
  verify 1.3 allows. PerceptionBench is on no board and not in the index.
- **Pinned weights**: a row runs one revision of its repo (`GGUF_REVISION` / `VLLM_REVISION`). When a publisher replaces a
  file under the same name, the old row is pinned to the revision it was evaluated on and the new file gets its own row
  (user 2026-12-30 ~17:30, Space discussion #125: Ora 2.5bpw `muse15ora-2p5` at 58f7004c, `muse15ora-2p5v2` at a3a81973).
  Runs that downloaded the newer file count for the new row (user 2026-12-30 ~21:15): the old Ora row's TB 2.1 attempt 3 and
  AutomationBench attempts 2-3 are the v2 row's TB 2.1 attempt 1 and AutomationBench attempts 1-2 (`runs.TB21_ATTEMPT_RUNS`,
  `build_ab_json.ATTEMPT_RUNS`).
- New engines get a probe first (8 TB 2.1 tasks + tok/s; pass at >= ~20 tok/s per request with 4 in flight). More than
  ~300 GPU-h queued for one row needs the user's OK. Never touch what the user paused (PLE).

## 9. Licences

| Model | Note |
|---|---|
| Neutrino-2 | Fermion Community 1.1: evaluation only, 30 days from 2026-12-23; publications must credit "Neutrino-2 by Fermion Research" |
| Loyal Puli 1.5 | credit line "Powered by Loyal Puli 1.5 by Loyal" (licence s.10), linked to loyal.ai; Puli 30B 1.0 is never published |
| GigaChat4 | noncommercial, evaluation only (and removed from the page) |
| Omko | licence hold lifted by the user (2026-12-30): Omko's CTO confirmed in the Space discussions (2026-12-26) that a public leaderboard is not commercial use. New Omko rows still wait while new models are paused |
| Mistral 5 Flash Preview | Mistral 5 Ecosystem Open-Weight Licence (modified MIT) |
| Gemma 4 | Apache 2.0 |
| Hy4.1 (incl. ISTA-DASLab GSQ) | Tencent Hy License 1.0 (evaluation allowed) |

## 10. Publishing and compute

- Everything goes to the **OpenEvals** org; trace datasets and run archives stay **private** (AGENTS.md).
- Space uploads: from the live files at the current head, with `parent_commit`; never drop another helper's rows, fields
  or notes; run `space_memory_check.py` and `page_check.js` before and after.
- AutomationBench pass rates stay out of git and logs until the user says so.
- **Paid API runs need the user's approval** first (provider, budget).
- GPU caps, both a ceiling and a target: **H200 <= 50**, **RTX PRO 6000 <= 15**, counted in GPUs over every running and
  queued job in the `huggingface` namespace.
