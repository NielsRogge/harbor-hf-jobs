# Plan: a Local AI Intelligence Index

Goal: an intelligence index for **local models**, like Artificial Analysis's index but for
models that run on-device without an API (GGUF and MLX), published on the
[Local LLM Leaderboard](https://huggingface.co/spaces/OpenEvals/local-llm-leaderboard).

Local models are slow to serve, so the index uses benchmarks that are **quick to run when a
new model or quant comes out**:

- **DeepSWE, all 113 tasks** (decided 2026-12-18: the 40-task subset is a bit too easy; see
  phase 4);
- **PLE**, all 29 tasks, 1 attempt per task;
- probably **Terminal-Bench 2.1** (89 tasks), being piloted with Pi. It replaced the plan for
  Terminal-Bench 4.1, which local models nearly all fail (see phase 6).

**Pi** ([pi.dev](https://pi.dev); native MCP and automatic context compaction) becomes the
default harness, replacing legacy harnesses like terminus-2 and mini-swe-agent.

## Compute rule: use every allowed GPU, all the time

HF Jobs, billed to `huggingface`. Caps from the HF team, counted across **every** running and
scheduling job in the namespace, whichever session launched it. Count GPUs, not jobs: an
`h200x2` job uses 2.

| Flavor | Cap | Notes |
|---|---|---|
| H200 | **50** | until the user says otherwise |
| RTX PRO 6000 | **15** | permanent |

Using all of them is as important as not exceeding them.

- `scripts/gpu_queue.py` runs as a CPU job (label `gpu-queue-controller=1`; currently job
  `6b27051a1ba84414f286f01d`, suites in priority order `nemo-tb21-pi`, `new2-deepswe-pi-fix`, `nemo-deepswe-pi`,
  `tb21-pi-fix2`, `tb21-pi-fix3` (`tb21-pi` itself finished and was dropped 12:55: the packed queue got too big), `new2-tb21-pi`, `new2-tb41-pi`, `nemo-tb41-pi` (all priority), then `tb41-pi` and `tb41-pi-r2` (backfill; r2 = a second TB 4.1
  attempt per row, added 10:12 so no allowed GPU idles; AGENTS.md now says to fill idle GPUs without asking); finished
  suites dropped from the controller 2026-12-19 09:45; `ctx-ab-pi2` cancelled 2026-12-18). Every 10 min it counts
  GPUs in the namespace and launches the next queued runs that fit. Queued runs carry the
  label `queue=<suite>__<row>`. A job that ends in ERROR or CANCELED is relaunched, up to 3 tries
  (to drop a row for good, remove it from the queue file and resubmit). While a job of a priority
  suite waits for GPUs of a kind, later jobs of that kind wait too.
- **PLE paused (user, 2026-12-18 ~18:10 UTC): "cancel PLE runs for now in favor of DeepSWE and
  Terminal Bench 2.1. Use all available hardware".** The 37 running PLE jobs (32 H200, 10 RTX PRO
  6000, 2 CPU) and their 78 live sandboxes were cancelled (ids in the scratchpad
  `ple_cancelled_1218.json`); the PLE session was told to stop launching until PLE resumes.
  Freed GPUs go to `tb21-pi` (TB 2.1 + Pi for every leaderboard row, 48 jobs) and `deepswe-t2-new`
  (DeepSWE-113, terminus-2, for the two new Qwen4 models).
- The PLE session's `scripts/ple_refill.sh` / `ple_rerun_failed.py` also launch within the same caps
  (to be moved into this queue; see "Who does what").
  The DeepSeek terminus-2 filler now only waits on UD-IQ1_S's last task.
- A scheduled check in this session runs every 3 hours. It also checks by hand:

  ```bash
  hf jobs ps --namespace huggingface --limit 0
  ```

  Sum the H200 and RTX GPUs over RUNNING + SCHEDULING jobs. If usage is under the caps and
  nothing is queued, queue the next phase below.
- When a check publishes a new index.json, it also rebuilds speed.json (the Space's "Speed (tok/s)" and "Timeouts (%)"
  columns) from that index.json and commits it in the same Space commit:
  `scripts/build_speed_json.py <check>/new/speed.json --index <check>/new/index.json --cache <scratchpad>/spd/cache`
  (wrapper: `<scratchpad>/c1238/tools/speed.sh <check> [<worktree>]`; c1238/tools/publish.py adds new/speed.json to the
  commit when it exists). The cache keys each run archive by its sha256, so only new or changed archives are streamed.
- Cancelling a job frees its GPUs for the controller at its next pass. Count again right
  before launching by hand. On 2026-12-18 two cancelled RTX runs were refilled within minutes,
  and a hand launch then made RTX 16/15; one run moved to an H200 to fix it.

## Publishing rule: new rows on the charts and the index (standing, user 2026-12-30 ~13:45 UTC)

USER (2026-12-30 ~13:45 UTC): "we should always add them to the individual charts once evals are in, and to the index once
all benchmarks that the index requires are in".

- Charts: every row that is not hidden (hidden.py: not in hidden_rows) and has a completed score on a benchmark is drawn in
  that benchmark's chart by default: DeepSWE (and its time, cost and token charts), TB 2.1, TB 4.1, AutomationBench and the
  index bar chart. The page has no top-30 cutoff any more (scripts/space_all_rows_default.py). Column charts fit their run
  names (scripts/space_chart_labels.py): one line per name, pitch and angle (45-70°) chosen so names never overlap, and a
  plot wider than its card scrolls sideways; check with scripts/verify/label_overlap.js before publishing a page change.
  Rows with no score yet stay off; hidden rows stay behind "Show hidden quants"; removed rows are never shown; the DeepSWE
  charts keep the Pi harness chip on by default. The index scatters keep their default set (frontier, each model's best,
  API references, model lines); every ranked row is still drawn there.
- AutomationBench board: scripts/build_ab_json.py reads every attempt-1 suite (attempt1_suites: any ab-pi-* suite that is not
  a fix, repeat or base suite), so a row's attempt 1 joins once it is 300/300, with no code change per suite.
- Index: a row is ranked only once every benchmark the published index needs is complete (v0.2: DeepSWE + TB 2.1; v0.3:
  + AutomationBench); until then build_index_json lists it as unranked "incomplete", which the page does not draw.
  build_index_json.ab_attempt1_suites reads the same AutomationBench suites as the board.

## Phases

Status as of 2026-12-18 17:30 UTC.

### 1. PLE + Pi for every quant on the leaderboard (29 tasks, 1 attempt)

The PLE session (branch `claude/glm-ple-eval-continue-nryyuc`, `scripts/ple_quants.sh`) has
launched every self-served leaderboard row. Failed trials are rerun by
`scripts/ple_rerun_failed.py`, for example sandbox idle-timeout and npm ETARGET failures.

Still missing:

- NVFP4 (FP4 needs the RTX PRO 6000);
- the API reference rows (Qwen4 FP8, Inkling 2 Mini, DeepSeek-V4.1-Flash);
- the DeepSeek-V4.1-Flash GGUFs.

Results: `OpenEvals/ple-harbor-traces`, scored with
`python -m harbor_hf.scoring --benchmark ple <runs>`.

**On the Space (2026-12-18):** a "PLE score" column next to the DeepSWE pass rate, read from
the Space's `ple.json`. The page merges it into the `results.json` rows when it loads, so
rebuilding `results.json` keeps it. Rerun `ple.json` when runs finish: 37 rows have a score,
and the 4 Inkling 2 Mini GGUF rows show "running (n/29)" until 27 of 29 tasks are scored.

**PLE barely separates quants of one model.** On 35 rows with both scores:

| | Range | Std across rows | Noise of 1 run | Std / noise |
|---|---|---|---|---|
| DeepSWE (113, terminus-2) | 11.5-60.2 | 16.0 | 4.4 | 3.7 |
| PLE (29, Pi, 1 attempt) | 13.6-26.0 | 3.4 | 2.1 | 1.6 |

Across the Qwen4-35B-A3B quants alone, DeepSWE has a std of 11.3 against 3.2 for PLE. The two
rank the rows with Spearman 0.78.

Why the range is narrow:

- **One model.** 30 of the 37 scored rows are quants or fine-tunes of Qwen4-35B-A3B. On the
  dataset's Hub leaderboard, Qwen4-35B-A3B scores 24.8-27.7 with other harnesses, close to the
  top of our range. That leaderboard spans 0.7-35.3 because it mixes older models (Llama-4
  Maverick 0.7, gpt-oss-120b 3.8) with current ones.
- **Partial credit.** The 14 rubric tasks give credit for a plausible memo even to a broken quant:
  the best row scores 34 on them and Qwen4 UD-IQ1_S still scores 28.
- **Floor.** On the 15 checks tasks, most runs score under 0.4 per task, and 2 tasks
  (data-center-site-model, data-hall-mep-routing-offset) score 0 for every run.
- **Harness.** On the Hub leaderboard, the same model moves 6-10 points between harnesses
  (Inkling-2-Small 33.5 Codex vs 23.1 terminus-2), about the width of our Qwen4 quant range.

So PLE measures a second skill (engineering) and will spread more as distinct families are
added, but DeepSWE does most of the work of separating quants.

**Decision (user, 2026-12-18): PLE keeps equal weight** (50/50 in v0/v1, a third in v2). Why:

- It adds a second skill: Spearman 0.78 with DeepSWE, so it ranks rows differently.
- The index averages raw scores, so the benchmark with the wider spread drives the ranking
  (std 16.0 for DeepSWE vs 3.4 for PLE). Among quants of one model, PLE mostly settles close
  calls.
- Its noise is small: about ±1 index point at half weight, against about ±2.5 for DeepSWE-113 (±4 for DeepSWE-40).

Don't standardise the components before averaging. That would stretch PLE's narrow spread to
DeepSWE's, and its noise would then decide close quant comparisons.

### 2. Finish the DeepSeek-V4.1-Flash GGUF quants on DeepSWE + terminus-2 (113 tasks)

5x timeout (every other row ran at 2.5x; the Space labels these rows "5× timeout").

| Quant | Passed | Status |
|---|---|---|
| UD-Q2_K_XL | 72/113 (63.7%) | on the Space |
| UD-IQ2_XXS | 65/113 (57.5%) | on the Space |
| UD-IQ1_S | 66/113 (58.4%) | on the Space (complete 2026-12-18 15:41) |

Min VRAM is left blank for these rows (the KV size can't be derived from config.json). UD-IQ1_M and
UD-IQ3_XXS were cancelled on 2026-12-15 and are not planned.

### 3. Index v0: DeepSWE (113, terminus-2) + PLE (29, Pi)

For each row that has both results, the index is the mean of the two benchmark scores:

- DeepSWE: pass rate;
- PLE: mean score over the 29 tasks, normalised to 0-100.

Equal weight per benchmark is our own design choice. (Artificial Analysis weights its 9
evaluations unequally, 5-15% each, in four categories of 25%.) Rows missing a benchmark show no
index. Since 2026-12-18 this formula is index v1 (phase 5); it becomes the default sort only once it meets the acceptance criteria below.

At equal weights v0 reverses Qwen4 Q8_0 and UD-Q4_K_XL (37.30 vs 36.85; DeepSWE alone has
UD-Q4_K_XL ahead). A paired bootstrap over tasks (same draws for both quants) puts Q8_0 minus
UD-Q4_K_XL at -5.0 to +5.9 (95%) for v0, and -11.5 to +8.0 for DeepSWE-113 alone, so one run
can't order them. The top row also depends on the weights: Qwen4 ThinkingCap FP8 at 50/50,
Qwen3.8-Flash-Next UD-Q4_K_XL at 2/3 DeepSWE or DeepSWE alone.

### 4. DeepSWE with Pi: on hold except for the DeepSeek quants

**Current decision (user, 2026-12-18 ~16:00):** the index uses DeepSWE-113 with the existing
terminus-2 results (index v1 = DeepSWE-113 terminus-2 + PLE Pi, 50/50; see the intelligence-index
session's branch `claude/amazing-mccarthy-bfva4d`). DeepSWE-40 is shelved. Re-running all 113 tasks
with Pi for every row is an open question. So the queue keeps only the DeepSeek quants' 113-task Pi
runs (`deepswe-rest-pi`). The suites `deepswe40-pi`, `deepswe40-pi-fix` (batch 2 never started) and
`deepswe-pi-full` were removed from the queue at ~16:00; their running jobs finish and upload as usual.
`deepswe-pi-full` had started only its API rows (CPU). The two new models' DeepSWE runs were in
`deepswe-pi-full`, so they are not running either; they stay in TB 4.1 (`tb41-pi`) and PLE.

**Earlier the same day (13:40), now superseded:** use the full DeepSWE, not the 40-task subset. Every row already ran
the 40 subset tasks with Pi (suite `deepswe40-pi`, below), so suite `deepswe-pi-full` runs the rest:
the other 73 tasks for most rows (`subsets/deep-swe-rest-73.txt`), more for the Inkling and Flint
rows whose DeepSWE-40 runs were cancelled, and all 113 for new models. Per-row task lists come from
`ROW_TASKS` (built in the scratchpad as `plan/row_tasks_full.json`); at most ~40 tasks per job, so
most rows run as 2 jobs. Order: the DeepSeek GGUFs first (suite `deepswe-rest-pi`, priority), then
the DeepSWE-40 re-runs, then the new models, the leaderboard rows in leaderboard order, the API rows,
and Inkling and Flint last.

Score a row over all 113 tasks with
`harbor_hf.scoring --benchmark deep-swe deepswe40-pi-<row> deepswe40-pi-<row>-fix deepswe-pi-full-<row>-*`
(the last run wins per task; DeepSeek: `deepswe-rest-pi-<row>-*` in place of `deepswe-pi-full`).

**New models (user request 2026-12-18):**

- `harness-hub/Qwen4-35B-A3B-pi-adapted-GGUF` Q8_0 (a Qwen4 LoRA trained with RL inside Pi, merged):
  llama.cpp on H200, default effort, same serving as Qwen4 Q8_0. Row `qwen4-piad-q8`.
- `Mia-AiLab/Qwen4-35B-A3B-EXL3-v3-16GB` (2.5 bpw): TabbyAPI on RTX PRO 6000, as the 24GB EXL3 row.
  Row `qwen4-exl3-16gb`.

Both run all 113 DeepSWE tasks, and TB 4.1 in phase 6. PLE runs (PLE session) are queued there at
lower priority than full DeepSWE: message the PLE session (session_011AHARRBsZVMTgi6EYo2ieH) when this
queue has no jobs waiting for H200, and separately for RTX PRO 6000, so it can release them. H200 hand-off sent 2026-12-18 ~17:20 UTC, then
superseded at ~18:10 when the user paused PLE (see the compute rule).

**Reward-hacking audit (2026-12-18), DeepSeek Pi traces:** 160 trials (139 passing) checked; no
hacking found. The built-in audit flagged nothing; 21 trials tried to fetch the upstream project and
all failed (no network in sandboxes); nobody read or edited hidden tests or wrote reward files; no
code was copied from git history. Benchmark weakness: task repos ship the full upstream history,
including branches newer than the task's start commit, and agents search it in about half the passing
trials (finding nothing for these benchmark-written features). **Fixed for new runs (user decision
2026-12-18, commit f765c38):** before the agent starts, the sandbox drops remotes, refs not merged
into HEAD, reflogs and unreachable objects from /app/.git (`HF_JOBS_START_EXEC` in
`deep_swe.yaml`; `STRIP_GIT_HISTORY=0` turns it off). Oracle check on 4 tasks: 4/4 pass, e.g.
langchain 2,363 -> 1,103 refs and 24,734 -> 15,465 commits. Jobs launched by the queue from
~14:30 UTC on 2026-12-18 have it; earlier DeepSWE runs (all terminus-2 rows, DeepSWE-40 Pi, the first
DeepSeek 73-task jobs) saw the full history.
Report: scratchpad `plan/dsf_hack_audit.md`.

#### History: the DeepSWE-40 subset

**The subset** is in `harbor_hf/benchmarks/subsets/deep-swe-40.txt`. It was chosen from the 48
DeepSWE runs on the leaderboard (113 tasks each):

- drop tasks that fewer than 3% or more than 95% of runs pass;
- sort the rest by pass rate into 5 difficulty bins;
- take the 8 tasks with the highest item-rest correlation from each bin.

On models held out from the selection, the subset's scores track the full 113-task scores:

| Subset | Pearson | Kendall τ |
|---|---|---|
| This subset | 0.973 | 0.868 |
| Random 40 tasks | 0.961 | 0.831 |

The averages are over 20 random 24/24 splits of the runs. On all 48 runs, this subset scores
Pearson 0.980 and Kendall τ 0.864.

A subset fitted directly to maximise correlation reached 0.998 in-sample, but did no better
than random on held-out models, so it was not used.

The remaining gap to the full benchmark is mostly sampling noise: one run of 113 tasks has a
standard error of about 4.7 points.

**Why it was dropped.** It saturates near the top: DeepSeek-V4.1-Flash (API) passes 38/40 with both
terminus-2 and Pi (81 vs 87 of 113), and its GGUFs pass 34-36/40 with Pi. Swapping in harder tasks
was considered first, then the user chose the full benchmark instead.

**The runs:** suite `deepswe40-pi` in `scripts/gpu_queue.py`.

- Every leaderboard row, with the same serving as its terminus-2 run.
- Pi 1.10.0, 262k context window.
- 1 attempt, `TIMEOUT_MULTIPLIER=2.5`.
- The API rows are re-run with Pi 1.10 on the subset as references.
- Traces go to `OpenEvals/deep-swe-harbor-traces`.

**Pi empty-turn fix (2026-12-18, commit 4600cf6).** Self-served models sometimes end a turn with
reasoning only: no text and no tool call. Pi ended the run there, with the task unfinished:

- DeepSWE: 5 of 29 trials for Qwen4 UD-Q4_K_XL and 3 of 39 for ThinkingCap FP8; 0 with the API;
- TB 4.1: 4 of 13 trials for Q8_0 xhigh, after 3-14 turns.

Pi now continues such a run with a nudge, up to `PI_EMPTY_NUDGES` (3) times.

- DeepSWE-40 runs launched before the fix: when a run is done, rerun its trials that ended on an
  empty turn, plus its infra errors ("HF sandbox unreachable", about 1-2 per run), with the fix.
- These re-runs are suite `deepswe40-pi-fix`, built from a `FIX_TASKS` JSON of row -> tasks.
  Batch 1, queued 2026-12-18 06:48, covers the first 18 finished runs: 60 trials.
- Runs launched after 03:50 UTC on 2026-12-18 have the fix.

**DeepSeek quants first (user request 2026-12-18):** suite `deepswe-rest-pi` runs UD-Q2_K_XL,
UD-IQ2_XXS and UD-IQ1_S on the other 73 tasks, 4 jobs each, with priority in the queue. At 12:40:
Q2_K_XL 4/4 jobs running, IQ2_XXS 1/4, IQ1_S 2/4. Later the same day the user had the Inkling and Flint DeepSWE-40 jobs cancelled (partial results kept) to free
H200s for the DeepSeek quants and the Mistral 5 Nano GGUFs (AtomicChat/NemoChonk-Nano-95B-A7B-GGUF and its
Uncensored version) with Pi on all 113 tasks. Mistral 5 Nano was then skipped (user, 2026-12-18): its GGUFs need an unmerged llama.cpp PR,
the README states a 2,048-token limit, and its chat template has no tool role.

**DeepSeek Pi, all 113 tasks (scored 2026-12-18 ~19:50 UTC, `deepswe40-pi-dsf-<q>-1..4` +
`deepswe-rest-pi-dsf-<q>-1..4`, last run wins):**

| Quant | Pi, 113 tasks | terminus-2 (5x timeout) | Unscored, rerun in `deepswe-rest-pi-fix` |
|---|---|---|---|
| UD-Q2_K_XL | **93/113 (82.3%)**, 111 scored; the rerun passed koota-query-predicates | 72/113 (63.7%) | koota-composite-trait-aspects and pwntools-tube-multiplexing hit the 75-min verifier timeout twice (counted as failures) |
| UD-IQ2_XXS | **87/113 (77.0%)**, 113 scored (rerun passed all 3) | 65/113 (57.5%) | none left |
| UD-IQ1_S | **83/113 (73.5%)**, 112 scored | 66/113 (58.4%) | kombu-virtual-queue-dead-lettering (counted as a failure) |

The rest-73 jobs launched before ~15:00 UTC ran without git-history stripping (the audit found no
copying). Pi beats terminus-2 by ~17 points on both finished quants.

**DeepSWE-40 Pi vs terminus-2 at 11:30 (34 finished rows, fix batch 1 folded in):** mean gap -2.9 pp,
Spearman 0.35 / Kendall 0.26 across rows. Pi used far fewer output tokens (DeepSeek API 22.5x fewer,
Qwen4 API and GGUFs 4-6x). Fix batch 2 (48 trials, 13 rows) queued. Report: scratchpad
`plan/deepswe40_cmp_1130.md`. The full-113 runs will show whether the weak rank agreement holds.

### 5. Index v1: DeepSWE-113 + PLE (Pi), 50/50

The v0 formula, now the first version of the index (decided 2026-12-18). DeepSWE stays on all
113 tasks with terminus-2 until a Pi rerun of the full set is decided. Released as a 50/50
**beta** once it meets the acceptance criteria below. One DeepSWE-113 pass moves v1 by 0.44
points.

(Before 2026-12-18, v1 was DeepSWE-40 with Pi + PLE. Shelved: DeepSWE-40 is a bit too easy.)

### 6. Terminal-Bench: 2.1 pilot with Pi; 4.1 supplementary

**TB 4.1 nearly floors for local models.** The `tb41-full-*` runs (mini-swe-agent, 1 attempt,
53 tasks, updated through 2026-12-17) score 0-15.4%:

- Only 9 of 53 tasks were solved by any config. 6 configs scored 0%, among them Qwen4 Q8_0,
  Qwen4 UD-IQ1_S, NVFP4 and Inkling 2 Mini Q4_K_XL.
- The order is noise: Qwen4 Q4 8.0%, Q2 3.2%, Q8 0%. The noise of one run is ±5-7 points.
- 177 of 631 finished trials (28%) errored, mostly with ContextWindowExceeded.

These runs went through the in-sandbox model relay, so they were offline too (see "No internet
for in-sandbox agents" below). In a sampled run only 1 of 27 traces shows network errors, so the
4.1 tasks seem mostly built to work offline. TB 4.1 stays a supplementary column, not dropped.

The good numbers in the 10-easy-task A/B (below) mostly show that the setup matters. On
2026-12-18 the user had the two remaining mini-swe-agent TB 4.1 runs cancelled
(`tb41-quasar-q2-k-xl-xhigh-1m-cpu`, `tb41-quasar-q4-k-m-xhigh-1m-cpu`). The `ctx-ab-pi2` runs
keep going: they are the only Pi results on TB 4.1, and they answer the context question.

**TB 4.1 + Pi back as backfill (user, 2026-12-19 ~00:05 UTC):** "add more TB 4.1 evals given we have
available H200s, or TB 2.1 evals if we are still missing some quants". No quant lacks TB 2.1 (oMLX
aside), so `tb41-pi` is back in the queue for every row (one job each, 50 tasks, Pi, 262k,
`TIMEOUT_MULTIPLIER=1.0`, the settings of the 4 jobs that kept running), not priority: it only uses
GPUs nothing else needs. The 4 API rows finished on 2026-12-18. Supplementary column, not in the
index.

**Terminal-Bench 2.1** (`harborframework/terminal-bench-2.1`, profile
`harbor_hf/benchmarks/terminal_bench_2_1.yaml`, pinned commit 3e235df; a mirror of
harbor-framework/terminal-bench-2-1 at 7131e43):

- **Scores mid-range.** On its Hub leaderboard, local-sized models score 25-75%: Ornith 9B
  43-47, Flint v1.1 64.5, Qwen3.8-27B 73, Jah-8.0 26B 71.6 with Pi. Frontier models reach 93%.
- **Runs on HF sandboxes.** All 89 tasks: no docker-compose, no GPU, no separate verifier, and
  every task names a prebuilt public image (so financial-document-processor's 2-stage Dockerfile
  needs no replay).
- **Cheap.** Agent limits are mostly 15-30 min: 48 tasks at 15, 17 at 30, 13 at 60, two over
  1 h. That is at most about 42 agent-hours per model (DeepSWE-40: about 150).
- **Caveat:** it is public and older, so newer models may have trained on it.

**First pilot (2026-12-18 08:25-08:40 UTC, cancelled at 09:30).** Q8_0 on an RTX PRO 6000 and
UD-IQ1_S on an H200; Pi 1.10.0, 262k, 1 attempt, all 89 tasks, `TIMEOUT_MULTIPLIER=2.5`. Q8_0
scored 0 on its first 7 trials, with no errors. Every agent ended on its own, so neither the
context window nor the time limit caused it.

**No internet for in-sandbox agents.** Every TB 2.1 task sets `allow_internet = true`. But Pi,
codex and mini-swe-agent reach the model through the loopback relay, and `hf_jobs.py` then
confines the sandbox to the relay's port, whatever the task allows. In 5 of those 7 trials the
agent could not install anything it needed: no `apt-get` (build-pmars), no CRAN (R for
adaptive-rejection-sampler), no pip (numpy for bn-fit-modify). The other 2 were plain model
failures.

**Fix (commits 270eecd, 512582a):**

- `harbor_hf/benchmarks/terminal_bench_2_1.py` (the profile's prepare hook) sets
  `HF_JOBS_URL_DENYLIST`, so public tasks run in the "filtered" network mode built for LHTB. The
  web goes through a loopback proxy (HTTP and HTTPS only), and the token stays in the relay.
- The proxy refuses the benchmark's own sources: URLs on GitHub, the HF Hub, Docker Hub and
  other code hosts that contain terminal-bench, tbench, harborframework, harbor-framework,
  laude-institute or a task name; plus tbench.ai, and the mirrors, code-search engines and fetch
  proxies on LHTB's list. `TB21_URL_FILTER=0` turns it off.
- Bare images (ubuntu:24.04) have no python3, so the proxy didn't start. It now uses the agent's
  preinstalled Python, like the relay does.

**Smoke test** (`tb21-netsmoke-pi-qwen4-q8-0`, job `6b24f86aecc075d8acbb356f`, Q8_0; build-pmars,
caffe-cifar-10 and adaptive-rejection-sampler):

- The filter's self-check passed in the build-pmars sandbox: every denied probe was refused and
  pypi.org returned 200.
- The two ubuntu:24.04 tasks errored with "Filter proxy did not start", which commit 512582a fixes.
- build-pmars fetched its source from deb.debian.org through the proxy (reward 0, a model failure).

**Smoke rerun on 512582a** (`tb21-netsmoke2-pi-qwen4-q8-0`, job `6b24fb0eecc075d8acbb3a85`,
COMPLETED): the proxy came up in both ubuntu:24.04 sandboxes and every denied probe was refused.

- adaptive-rejection-sampler: 1.0. The agent installed R with `apt-get install r-base-core`.
- caffe-cifar-10: 0.0, but 5 of 6 tests passed. The agent installed the build dependencies with
  apt, cloned BVLC/caffe from GitHub, downloaded CIFAR-10 from cs.toronto.edu and trained 500
  iterations. It failed only the check that the CMake cache says `CPU_ONLY:BOOL=ON`: it had
  passed `-DCPU_ONLY=1`. That is a model failure, not a network one.
- Neither trace shows a lookup of the benchmark's sources.

**Second pilot (after the smoke passes).** Three quants of the same checkpoint, all with the
same flavor, backend (llama.cpp), reasoning effort and time limits: Q8_0, UD-Q4_K_XL and
UD-IQ1_S. The limits are wall-clock, so GPU speed can move scores. Pi 1.10.0, 262k, 1 attempt,
all 89 tasks, `TIMEOUT_MULTIPLIER=2.5`. Traces go to `OpenEvals/terminal-bench-harbor-traces`.

| Quant | Job name | Job id | Flavor | Status (2026-12-18 15:10 UTC) |
|---|---|---|---|---|
| Q8_0 | `tb21-pilot2-pi-qwen4-q8-0` | `6b254926b74d0456bbad5599` | rtx-pro-6000 | launched |
| UD-Q4_K_XL | `tb21-pilot2-pi-qwen4-ud-q4-k-xl` | — | rtx-pro-6000 | waits for a free RTX PRO 6000 |
| UD-IQ1_S | `tb21-pilot2-pi-qwen4-ud-iq1-s` | — | rtx-pro-6000 | waits for a free RTX PRO 6000 |

All launched from commit ab20902. At launch the caps were full: RTX PRO 6000 15/15, H200 50/50.

**Decision rule:** adopt TB 2.1 if:

- Q8_0 scores well off the floor (above 20%);
- the paired 95% bootstrap interval of Q8_0 minus UD-IQ1_S excludes zero;
- it adds separation beyond DeepSWE and PLE per GPU-hour.

Then add a suite `tb21-pi` for every leaderboard row in `gpu_queue.py`. A 40-task subset can be
cut later, the same way as DeepSWE-40. Also check whether trials hit the time limit at 2.5x.

<details><summary>Earlier TB 4.1 plan (superseded)</summary>


**Subset (confirmed by the user 2026-12-18):** `harbor_hf/benchmarks/subsets/terminal-bench-4.1-50.txt`. These are the 50
TB 4.1 tasks that run on HF sandboxes, leaving out the 3 GPU tasks. It is the set used for the
`tb41-full-*` and `tb41-1m-*` runs.

Once the first batch is in, it may be cut down the same way as DeepSWE-40.

Suite `tb41-pi` was queued on 2026-12-18 and removed at ~17:30 the same day, when the user confirmed
TB 2.1 instead (only its four API rows had started, on CPU; they finish and upload as usual).

</details>

**New Qwen4 models on DeepSWE-113 (terminus-2), split (user, 2026-12-18 ~21:45 UTC).** The single
`deepswe-t2-new-<row>` jobs (4 slots each) would have finished around 2026-12-21/22. They were
cancelled at ~21:50 with 4 (pi-adapted Q8_0) and 7 (EXL3 16GB) tasks scored. The remaining 109 and
106 tasks run as `deepswe-t2-new-split-<row>-1..4`: pi-adapted Q8_0 on 4 H200s, EXL3 16GB on 4 RTX
PRO 6000s (these start as TB 2.1 jobs free RTX). ETA ~2026-12-20. Score with
`harbor_hf.scoring deepswe-t2-new-<row> deepswe-t2-new-split-<row>-1 ... -4`.

**Switched to Pi (user, 2026-12-18 ~22:30 UTC).** DeepSWE moves to Pi, so a terminus-2 run of the
new models would only be a stopgap. The `deepswe-t2-new-split` jobs and their 28 sandboxes were
cancelled ~22:40 (little progress). The new models now run all 113 tasks with Pi as
`deepswe-pi-new-<row>-1..4` (same settings as the DeepSeek Pi runs: Pi 1.10.0, 262k,
`TIMEOUT_MULTIPLIER=2.5`, git history stripped). pi-adapted Q8_0 on 4 H200s, EXL3 16GB on 4 RTX PRO
6000s; launched from 23:38 UTC, ETA ~2026-12-20. They get no index v1 (terminus-2) DeepSWE score.

**Muse Glimmer 1.5 30B and NemoChonk Nano 95B-A7B Preview (user, 2026-12-19 ~00:20 UTC):** "both require
evals on DeepSWE, TB 2.1 and TB 4.1 with Pi". Unsloth GGUFs, uploaded 2026-12-18:
`unsloth/Muse-Glimmer-1.5-30B-GGUF` (Q8_0, UD-Q4_K_XL, NVFP4; BF16 left out) and
`unsloth/NemoChonk-Nano-95B-A7B-Preview-GGUF` (UD-Q8_K_XL, UD-Q4_K_XL). Rows `muse15-q8`, `muse15-q4`,
`muse15-nvfp4` (RTX PRO 6000, Blackwell FP4), `nemo-q8`, `nemo-q4`; llama.cpp b13119, 262k defaults,
default reasoning effort, sampling from the model cards. Muse Glimmer 1.0 was excluded and the
AtomicChat NemoChonk GGUFs needed a newer llama.cpp, so `new2-tb21-pi` goes first (launched from
00:30 UTC) to check loading and tool calls; `new2-deepswe-pi` (4 jobs per row, all 113 tasks) and
`new2-tb41-pi` are built and get submitted once that check passes.
Muse Glimmer 1.5 Q8_0 passed it (00:40 UTC: loads on b13119 with 4x262k slots, first 2 TB 2.1 tasks
solved, no tool-call errors), so its three quants' DeepSWE and TB 4.1 jobs were queued at ~00:50.
NemoChonk's wait for its own TB 2.1 jobs to load.
**NemoChonk fails on b13119 (03:40 UTC):** all 6 tries of `new2-tb21-pi-nemo-q8/-q4` (02:03-03:17) ended
with `unknown model architecture: 'nemochonk'`. Removed from the queue; DeepSWE and TB 4.1 for it not
queued. Needs the newer llama.cpp (master 28c8a81, build in private `OpenEvals/llama-cpp-nemochonk-build`)
and a replacement chat template (the AtomicChat GGUF's template rejected tool results). Asked the user.

**TB 2.1 rerun for DeepSeek UD-Q2_K_XL:** `tb21-pi-dsf-q2kxl` reached 88/89 (84 scored, mean 0.750) and
uploaded its traces, then ended in ERROR (a 429 from the Hub during uploads). Instead of the queue
relaunching all 89 tasks, its 5 unscored tasks (install-windows-3.11, path-tracing-reverse,
torch-pipeline-parallelism, torch-tensor-parallelism, train-fasttext) rerun as `tb21-pi-dsf-q2kxl-fix`
(suite `tb21-pi-fix`). Score with `harbor_hf.scoring --benchmark terminal-bench-2-1 tb21-pi-dsf-q2kxl
tb21-pi-dsf-q2kxl-fix`.

**New Qwen4 models, DeepSWE-113 with Pi (all 8 jobs done 2026-12-19 06:40 UTC):** pi-adapted Q8_0
56/113 (49.6%, 107 scored); EXL3 16GB 63/113 (55.8%, 110 scored). Their 9 unscored tasks rerun in
`deepswe-pi-new-fix`. Causes: the git-history strip failed on goreleaser-retry-publish-auditing and
opa-rego-rule-profiling ("fatal: unable to read <sha>": those images lack objects, so `git gc` fails;
fixed in commit d8b1fc2: refs are still removed, gc failure is logged, the trial continues), sandbox
API 400s, and a verifier timeout. Muse Glimmer DeepSWE jobs launched before d8b1fc2 will hit the same
two tasks; rerun them when those jobs end.

**NemoChonk on the newer llama.cpp (user said yes, 2026-12-19 ~09:40 UTC):** `serve_llama.sh` takes
`LLAMA_BUILD_REPO`/`LLAMA_BUILD_FILE` (llama-server + libs from a tgz, here master 28c8a81 for sm80/90/120
in private `OpenEvals/llama-cpp-nemochonk-build`) and `LLAMA_CHAT_TEMPLATE`
(`harbor_hf/templates/nemochonk_tools.jinja`, reasoning effort high as on the model card). Own suites
`nemo-tb21-pi`, `nemo-deepswe-pi` (4 jobs per quant, 113 tasks), `nemo-tb41-pi`. Checked 10:05: both quants
load (build 13464) and solve TB 2.1 tasks with tool calls.

**Muse Glimmer 1.5, DeepSWE-113 with Pi (12 jobs done 09:37):** Q8_0 0.739, UD-Q4_K_XL 0.651, NVFP4
0.664 (mean over 113; 111/109/110 scored). Unscored tasks (goreleaser/opa from the strip bug, plus
ipython-session-bundle-replay, pebble-durability-wait-apis, pwntools-tube-multiplexing) rerun in
`new2-deepswe-pi-fix`. New Qwen4 models with their reruns: pi-adapted Q8_0 0.518, EXL3 16GB 0.580
(112/113 scored each).

**TB 2.1 install-windows-3.11 never ran:** the dot in its name made the Jobs API refuse the sandbox
labels, so it is unscored (counts 0) in every TB 2.1 run so far. Fixed in 97ab1a1 (labels sanitized);
runs launched after that attempt it. Comparisons across quants should drop it from both sides.

**TB 2.1 and TB 4.1 boards on the Space (2026-12-19 10:45 UTC, Space commit 5b7e0c4b):** built by
`scripts/build_tb_json.py tb21|tb41 OUT.json` and published by `scripts/space_tb_boards.py publish tb21.json
tb41.json` (re-downloads HEAD, commits with parent_commit). Snapshots: rebuild and republish as runs finish.

**TB 2.1 torch-* tasks never scored (found 11:40 UTC):** torch-pipeline-parallelism and
torch-tensor-parallelism hit the 2250 s verifier limit on cpu-basic in every run. They now get cpu-xl
sandboxes (`terminal_bench_2_1.yaml` sandbox HF_JOBS_TASK_FLAVORS). Suite `tb21-pi-fix2`
(FIX_TASKS=<scratchpad>/plan/fix_tb21_3.json, jobs `tb21-pi2-<row>-fix`) reruns both for all 54 rows plus every
row's other unscored tasks (161 tasks; the 10 rows short of 85/88 included); build_tb_json.py reads them last.

**TB 4.1 rerun with the fixed verifier (user, 2026-12-19 ~15:45 UTC):** all 53 tb41-pi / tb41-pi-r2 /
new2-tb41-pi jobs (confined verifier) and their 213 live sandboxes cancelled at 16:05 (ids in
<scratchpad>/tb41_cancelled_1219.json); their results are not used. New suites `tb41-pv` (attempt 1,
priority, jobs tb41-pv-<row>) and `tb41-pv2` (attempt 2, backfill, also Muse/NemoChonk); Muse attempt 1
relaunches as new2-tb41-pi-<row>. The TB 4.1 board reads tb41-pv + tb41-pv2. Controller order: TB 2.1 reruns,
then NemoChonk/Muse TB 4.1, then tb41-pv, then tb41-pv2.

**Muse Glimmer 1.5 Q8_0, DeepSWE-113 with Pi:** 83/113 (73.5%, CI 64.6-80.7), $1.10/task, 24.9 H200 h; on
the Space (commit bd98b974). Muse UD-Q4_K_XL 73/113, NVFP4 74/113 (commit 81b4b151).

**Confined verifier broke 12 TB 2.1 tasks (found 12:50 UTC, fixed in a47f616):** the cpu-xl move did not
help torch-*: the verifier ran under the agent's Landlock rules, which block TCP to localhost, so gloo
rendezvous hung. Across 56 runs these were never solved: break-filter-js-from-html, configure-git-webserver,
git-multibranch, headless-terminal, hf-model-inference, kv-store-grpc, mailman, nginx-request-logging,
qemu-alpine-ssh, qemu-startup, reshard-c4-data, torch-pipeline-parallelism (+ torch-tensor-parallelism never
scored); most have tests that reach servers on localhost. TB 2.1 and TB 4.1 now use
HF_JOBS_VERIFIER_NETWORK=public (as DeepSWE; the agent stays confined). Suite `tb21-pi-fix3`
(FIX_TASKS=<scratchpad>/plan/fix_tb21_4.json, jobs `tb21-pi3-<row>-fix`) reruns those 13 tasks for all 56 rows;
build_tb_json.py reads tb21-pi2 then tb21-pi3 reruns last. TB 4.1 first attempts ran confined; r2 attempts
launched after 12:55 run unconfined (to settle with the user).

**DeepSeek-V4.1-Flash min memory (11:25 UTC):** KV + compressed state at 262,144 tokens, one slot = 0.87 GB
(llama.cpp b13119 memory breakdown, GGUF structure loaded on sparse files, CPU job 6b2668beb24e6835cb5acf89;
compute buffer 1.5 GB). Min VRAM / unified: UD-IQ1_S 124.2 / 235.3 GB, UD-IQ2_XXS 167.0 / 302.8,
UD-Q2_K_XL 201.3 / 337.2 (input = token_embd + per_layer_token_embd 111-136 GB kept in system memory).

**DeepSeek UD-Q2_K_XL TB 2.1 with the rerun:** 65/89 (73.0%), 86 scored.

**TB 2.1 for every DeepSWE-evaluated quant (user, 2026-12-18 ~18:30 UTC).** "Come back to me when
all quants we have already evaluated on DeepSWE also have an eval on Terminal Bench 2.1 with Pi as
harness", with "the same context window settings as the one currently getting 60%" (the Q8_0
pilot, `6b254926b74d0456bbad5599`).

- Settings: the defaults of the Q8_0 pilot. A 262,144-token window per slot for llama.cpp
  (`LLAMA_CTX`), vLLM (`VLLM_MAX_LEN`) and TabbyAPI (`TABBY_CTX`); Pi's `PI_CONTEXT_WINDOW`
  262,144. 4 slots (16 for the vLLM FP8 rows, as on DeepSWE), Pi 1.10.0, 1 attempt, all 89
  tasks, `TIMEOUT_MULTIPLIER=2.5`. No row in `tb21-pi` overrides any of these.
- Coverage: the 52 DeepSWE rows on the Space. 3 come from the pilot (Qwen4 Q8_0, UD-Q4_K_XL,
  UD-IQ1_S, on RTX PRO 6000) and 46 from `tb21-pi`. The API Pi rows reuse the API models' runs.
  Not covered: **Qwen4 oQ4h-mtp (oMLX)**, which runs on a Mac and is on hold. `tb21-pi` also
  runs the two new Qwen4 models.
- Caveat: TB 2.1 limits are wall-clock. The pilot quants ran on RTX PRO 6000, most other rows
  on H200 (as on DeepSWE).
- When every one of these has finished and been scored, **report to the user**. Next after
  that (user): **migrate DeepSWE to Pi for the remaining runs**. Not before.

**GOAL CHECK reached (2026-12-19 ~22:00 UTC).** Every DeepSWE-evaluated quant has a finished TB 2.1 + Pi
run with both reruns (56 rows, all >= 87/88 scored; board republished, Space commit 0fbfd835). The DeepSWE
rows without their own TB 2.1 row are variants of a row that has one (5x-timeout and second-harness
duplicates) or the Mac-only oQ4h-mtp (on hold).
- Pilot rule: Qwen4 Q8_0 62.5 (> 20%); Q8_0 minus UD-IQ1_S +13.5 (95% +3.4 to +24.7, paired bootstrap):
  both pass. Close pairs stay unresolved: Q8_0 vs UD-Q4_K_XL +0.0 (-10.1 to +10.1), DeepSeek Q2_K_XL vs
  IQ1_S +3.4 (-2.2 to +9.0), Muse Q8_0 vs UD-Q4_K_XL +6.7 (-2.2 to +15.7). GPU-hours per unit of
  separation: not computed yet.
- Rank correlation with DeepSWE pass rate over 54 matched rows: Spearman 0.83 (Pearson 0.90); rows whose
  DeepSWE run used Pi 0.93 (n=10), terminus-2 0.80 (n=44); within Qwen4 only 0.42 (n=33). Weak
  terminus-2 rows (Flint, Inkling, super-adapter: DeepSWE 12-30%) score 42-57 on TB 2.1 with Pi, which
  points at the harness rather than the model.
- Reported to the user, who approved the next step (~22:15 UTC): **DeepSWE moves to Pi.** Suite
  `deepswe-pi-mig`: the 44 rows whose DeepSWE score is terminus-2 get every DeepSWE task they have no Pi
  reward for yet (3,760 tasks; ROW_TASKS=<scratchpad>/plan/row_tasks_mig.json), <=29 tasks per job, 137 jobs
  (115 H200, 18 RTX, 4 CPU). Queue order: nemo-deepswe-pi, new2/nemo-tb41-pi, tb41-pv, deepswe-pi-mig,
  tb41-pv2 (TB 4.1 second attempts last). Score a row with `deepswe40-pi-<row> deepswe40-pi-<row>-fix
  deepswe-pi-full-<row>-* deepswe-pi-mig-<row>-*`. Before the Pi scores replace terminus-2 on the board,
  check the transfer (acceptance criterion 1), including a non-Qwen family.
- First migrated rows (2026-12-20 03:45 UTC), DeepSWE-113 with Pi vs terminus-2: Qwen4 FP8 API xhigh
  0.554 over 112 scored (62/113) vs 54.0 (61/113): unchanged; Inkling 2 Mini FP4 API 0.4375 over 112
  (49/113, 43.4%) vs 32.7 (37/113): +10.7 with Pi. Fits the TB 2.1 pattern (non-Qwen rows held back by
  terminus-2).

**NemoChonk Nano 95B-A7B, DeepSWE-113 with Pi (2026-12-20 06:45 UTC):** UD-Q8_K_XL 60/113 (53.1%, 111
scored; nemo-deepswe-pi-nemo-q8-1..4). UD-Q4_K_XL 67/113 (59.3%, 109 scored; nemo-deepswe-pi-nemo-q4-1..4, done
09:30 UTC). Both rows being added to the Space. TB 2.1: UD-Q8_K_XL 78.4, UD-Q4_K_XL 72.7.

**DeepSeek V4.1 Flash API on TB 4.1 at vendor-like settings (user, 2026-12-20 ~10:30 UTC).** Pi with a
1,048,576-token window (PI_CONTEXT_WINDOW), 250,000 max output tokens per response (PI_MAX_TOKENS;
PI_RESERVE_TOKENS=262144 so a full response fits before compaction), otherwise as tb41-pv-api-dsf (inferact-vllm,
1M context / 943k max output, 16 concurrent, 1x limits, 50-task subset). Two attempts on CPU:
tb41-1m-api-dsf-1 (6b27aae5b24e6835cb5be842) and -2 (6b27aae6b24e6835cb5be844), launched by hand at 10:27.
Baseline at the default settings (262k window, 32,768 max output): tb41-pv-api-dsf 18/49 scored (36.7%),
tb41-pv2-api-dsf 23/49 (46.9%). A separate row on the TB 4.1 board, not a replacement.

**TB 4.1 first attempts, 2026-12-20 15:45 UTC:** 11/51 done, the rest at ~30-48 of 50 after ~22 h; the long
tail is trials running to the 8 h agent timeout (AgentTimeoutError, scored as 0). Infra failures leave tasks
unscored: "HF sandbox unreachable ... Sandbox API error (400): Your endpoint is in error" (sandbox died
mid-trial; repeats on sglang-qwen-burst, sound-change-cascade, interleaved-vigenere, retro-console-soc,
rs-archive-clone, formal-crypto, vllm-deepseek-streaming, gsea-proteomics) and an occasional 503. Rows with
<48 scored would be "incomplete" on the board: once tb41-pv drains, rerun each row's unscored tasks as a fix
suite (tb41-pv-<row>-fix), and check whether those tasks need a bigger sandbox flavor (HF_JOBS_TASK_FLAVORS).

**Current goal (user, 2026-12-20 ~16:00 UTC):** every quant we already have gets complete Pi evals on all
three: DeepSWE-113 (deepswe-pi-mig for the terminus-2 rows), TB 2.1 (done) and TB 4.1 (first attempt
tb41-pv / new2- / nemo-tb41-pi, plus fix reruns of unscored tasks). Gap-filling quants (middle rungs, Q8 for
Qwen3.8-Flash-Next, low rungs for Muse/NemoChonk) come later. Report when all three are complete. Not covered:
Qwen4 oQ4h-mtp (oMLX, Mac only, on hold).

**Index v1 preview on the Space (2026-12-20 ~17:30 UTC, Space commit d5d9dc1b).** 50% DeepSWE-113 + 50%
TB 2.1, both Pi (definition: PR #33). Ranked only where the Space's DeepSWE row is Pi (>= 110/113) and TB 2.1
has >= 85/88 scored: 12 rows. The other 44 are in a collapsed "Provisional runs" list with their provisional
index (terminus-2 DeepSWE, or a Pi migration score not yet on the DeepSWE board). Data: index.json on the
Space; interval = sqrt(a^2+b^2)/2 of the two 95% intervals. Before this the page's index was DeepSWE alone.
**All rows ranked (user, 2026-12-20 ~17:30 UTC, Space commit 4dcd7f66).** Every quant with a DeepSWE
score and TB 2.1 >= 85/88 is now ranked (56 rows), using its current DeepSWE score: Pi on the board, else a Pi
migration score (>= 110/113), else terminus-2. Rows not yet Pi on the board stay flagged provisional
("prov." in the table, listed under the chart) and their index will change when their Pi run lands. Page
change: <scratchpad>/patch_index_v1b.py (applied by publish_index_v1.py). Re-run as Pi DeepSWE rows land: `cd /home/user/harbor-hf-jobs && <scratchpad>/hvenv/bin/python
<scratchpad>/build_index_json.py && <scratchpad>/monvenv/bin/python <scratchpad>/publish_index_v1.py`.

### 7. Index v2: DeepSWE-113 + PLE + TB 2.1

One third each, if the pilot supports including TB 2.1. One DeepSWE-113 pass moves v2 by 0.29
points.

### 8. Index v0.2: three attempts per task for the top quants (queued 2026-12-22)

**Why.** TB 4.1 has two attempts per task, and on its three highest-scoring rows (DeepSeek API, DeepSeek API 1M,
Muse NVFP4) 20-26% of tasks flipped between pass and fail across attempts. The same model's score moved 9-11 points
between attempts twice out of three. Scaled to the index, one attempt carries about ±2-3 index points of run-to-run
noise, more than many gaps between neighbouring quants (e.g. Muse UD-Q4_K_XL 69.25 vs Magnitude IQ3_XXS 69.0).
Local AI evaluation experts the user asked also named more repeats as the most important improvement.

**What repeats do and don't fix.**
- They cut run-to-run noise: 3 attempts reduce it by about 40%.
- The 95% intervals on the board barely shrink (TB 4.1: about ±14 with 1 attempt, ±11-13 with 2), because they
  mostly reflect which tasks are in the benchmark. Tightening those would need more tasks, not more attempts.
- So the index reports each quant's **mean over the attempts**, and comparisons use **paired differences** (the
  same tasks for both quants, `harbor_hf/bootstrap.py`), whose intervals repeats do tighten.

**Scope (user, 2026-12-22).** Attempts 2 and 3 on DeepSWE-113 and TB 2.1 (both Pi) for the index top 20 of
2026-12-22 16:30 UTC plus the 4 rows within 1 index point of #20:

| # | Rows |
|---|---|
| 1-10 | api-dsf, dsf-q2kxl, dsf-iq2xxs, muse15-q8, dsf-iq1s, muse15-nvfp4, muse15-q4, muse15mag-iq3xxs, nemo-q4, nemo-q8 |
| 11-20 | q38fn-q4, q38fn-q2, nvfp4, api-qwen4-xhigh, muse15mag-iq2xxs, tcap-fp8, qwen4-q8, gsq-q3kxl, qwen4-exl3, gsq-iq3xxs |
| within 1 point of #20 | quasar-q4xl, ablit-q2, quasar-q8, swift-fp8 |

- AtomicChat Muse rows that land in the top 20 once their DeepSWE runs finish get added the same way.
- Suites `rep2-deepswe-pi`, `rep3-deepswe-pi` (all 113 tasks, ≤29 per job: jobs `rep<n>-deepswe-pi-<row>-1..4`;
  ROW_TASKS = `<scratchpad>/row_tasks_rep.json`) and `rep2-tb21-pi`, `rep3-tb21-pi` (jobs `rep<n>-tb21-pi-<row>`).
  Same settings and GPU as each row's first Pi attempt. Queued last in the controller, so they fill GPUs the
  current-goal suites leave free and don't delay them.
- 24 rows × 2 attempts = 192 DeepSWE jobs + 48 TB 2.1 jobs. Rough cost: $10-15k per attempt for all rows → about
  $6-7k here; about 2-3 days of the full GPU budget once TB 4.1 drains (around Dec 25).

**Scoring.** No board reads the `rep*` runs until the index averages attempts. Then:
1. Per benchmark and attempt, score each task as now (last run that scored it wins within the attempt; attempt 1 =
   the runs the board uses today).
2. Per task, average over the attempts that scored it; the benchmark score is the mean over tasks.
3. Index = 50% DeepSWE + 50% TB 2.1 as before. Rows with 1 attempt stay on the board, marked "1 attempt"; rank
   comparisons between 3-attempt and 1-attempt rows are flagged.
4. Publish paired differences for neighbouring rows (same base model first) with their bootstrap intervals.
5. Timeouts and unscored tasks in an attempt get rerun like attempt 1 (fix suites), keyed by attempt.

## Acceptance criteria before the index becomes the default sort

From the review on PR #29 (2026-12-18). The test is how reliably the index separates nearby
quants of the same checkpoint.

1. **DeepSWE harness.** With all 113 tasks, no subset validation is needed. If DeepSWE moves
   to Pi, check the transfer from terminus-2 on representative full Pi runs, including one
   non-Qwen family. (The within-family check of DeepSWE-40 is shelved with the subset.)
2. **Paired 95% bootstrap intervals for score differences.**
   - Resample task ids within each benchmark, with the same draws for both rows, then recompute
     the weighted difference.
   - Flag comparisons whose interval includes zero.
   - This covers task sampling only; run-to-run variance stays unknown with one attempt.
   - Script: `python -m harbor_hf.bootstrap --a BENCH=JOBS --b BENCH=JOBS [--weight BENCH=W]`
     (`harbor_hf/bootstrap.py`). The TB 2.1 pilot's decision rule uses it too.
3. **Coverage and version rules.**
   - Show graded counts, and rank officially only rows with complete, comparable grades.
   - Keep infrastructure failures ungraded; agent timeouts follow the documented scoring rule.
   - Pin task, judge, harness, reasoning and timeout settings.
   - Keep the PLE revisions apart until the 17 changed judge tasks have comparable grades.
4. **Show the parts.** Keep the component scores visible, and publish a weight-sensitivity
   check (50/50, 2/3-1/3, DeepSWE alone).
5. **Name.** Proposed: "Local Agentic Intelligence Index", which makes the scope clearer. To be
   decided by the user.

## Open question: does a 262k context window suffice, or do quants need 1M?

**Evidence so far:**

- **DeepSWE with Pi (API, 113 tasks, 262k window):** no conversation ever reached compaction.
  That is 0 compactions for both Qwen4 and DeepSeek. 262k is enough for DeepSWE.
- **TB 4.1 A/B with mini-swe-agent (no compaction), Qwen4 Q8_0, 10 tasks × 3 attempts per arm
  (so only 10 distinct tasks; weak evidence):**

  | Arm | Score |
  |---|---|
  | 262k, xhigh | 25% (7/28) |
  | 1M, xhigh | 60% (18/30) |
  | API, xhigh | 39% |
  | 1M, high | 14% |

  Without compaction, long TB trajectories run out of room at 262k.

**Plan:**

- Note (2026-12-18): the 50-task set runs alphabetically, and its first ~14 tasks are hard. Pi with
  the Qwen4 API also scores ~0 on them, so both arms at 0/14 so far says nothing yet.
- At 12:40: 262k 16/50 done, 0 passed; 1M 12/50, 1 passed. Splitting the arms over more GPUs is on hold
  while DeepSWE has priority.
- **Cancelled 2026-12-18 ~18:00 UTC** (user: TB 2.1 gets priority) to free 2 RTX PRO 6000s for the TB 2.1
  pilots; partial results at 12:40: 262k 16/50 done, 0 passed; 1M 12/50 done, 1 passed. Next: check peak
  context and compactions in the TB 2.1 pilot traces; rerun the A/B on TB 2.1 only if that is unclear.
- Suite `ctx-ab-pi2` (with the empty-turn fix; the first try, `ctx-ab-pi`, was cancelled): Pi on the 50 TB 4.1 tasks, Qwen4 Q8_0 xhigh, 262k vs 1M, 1 RTX PRO 6000
  each, 2 slots.
- Measure peak context per trial and how often Pi compacts.
- If 262k + compaction is within noise of 1M, use 262k for every quant: it needs a quarter of
  the KV cache, more slots per GPU and faster runs.
- Otherwise run TB with 1M where the GPU fits it.
- PLE: check peak context and compactions in its Pi traces the same way.

## Skipped

- Mistral 5 Nano GGUFs (AtomicChat/NemoChonk-Nano-95B-A7B-GGUF and -Uncensored), 2026-12-18: they need
  a newer llama.cpp than our image, the built-in template rejects tool results (a replacement works),
  and in a probe IQ2_M often looped even on simple prompts. A build is in private
  `OpenEvals/llama-cpp-nemochonk-build` if revisited.
- Muse Glimmer 1.0 (excluded), oMLX (on hold). Muse Glimmer 1.5 and the unsloth NemoChonk Preview GGUFs
  are in the queue (2026-12-19).

## Who does what

**One orchestrator (user decision, 2026-12-18 ~17:30):** this branch (`claude/lucid-pasteur-x925wq`)
and its session own PLAN.md, `gpu_queue.py` and every GPU launch, scoring and the index, and the
leaderboard Space. The intelligence-index session (`claude/amazing-mccarthy-bfva4d`, PR #29) handed
over and stopped; its branch is merged here. Other sessions may still run one-off work (audits,
probes), but don't launch GPU jobs, edit the Space or edit this plan on their own.

| Area | Owner |
|---|---|
| Everything in this plan: queue, scoring, index, Space, PLAN.md | this branch's session |
| PLE runs and reruns (phase 1) | the PLE session (branch `claude/glm-ple-eval-continue-nryyuc`) for now; to move into `gpu_queue.py` |
| PLE column data on the Space (`ple.json`) | rebuilt by the "DeepSWE and PLE Leaderboard plots" session's script (Space commit ca8910c4) |

**Space edits:** re-download `index.html` and `results.json` from the Space HEAD right before every
upload and commit with `parent_commit` (the DeepSeek methods note was lost twice to stale copies).

**Pi DeepSWE rows on the board (2026-12-20 ~17:35 UTC, Space e0c44aa1; index refreshed ecb2fee9).** Added next to
their terminus-2 rows (final, /113, terminus-2 -> Pi): Qwen3.8-Flash-Next UD-Q4_K_XL 60.2 -> 54.9, Qwen4 FP8 API
xhigh 54.0 -> 54.9, ThinkingCap FP8 57.5 -> 51.3, EXL3 4.04 bpw 57.5 -> 54.0, ThinkingCap Q4_K_M 55.8 -> 49.6,
ThinkingCap Q8_0 59.3 -> 51.3, Inkling 2 Mini FP4 API 32.7 -> 43.4. Index: 19 final rows, 37 provisional, 56 ranked.

**Index renamed v0.1 (preview); methodology page (user, 2026-12-20 ~18:00 UTC, Space 9126dbab).** The index is
"v0.1 preview" everywhere on the Space. New methodology.html (nav link "Methodology"), modelled on Artificial
Analysis' intelligence-benchmarking page: composition table, principles, formula, coverage/failure rules, 95%
intervals, final vs provisional, testing parameters, per-benchmark cards (DeepSWE, TB 2.1), additional evals
(TB 4.1, PLE), serving/hardware, cost/time/tokens/memory, traces and data, version history. The top line of
the main page is now only the compute wording plus links to the traces datasets (OpenEvals/deep-swe-harbor-traces,
OpenEvals/terminal-bench-harbor-traces; both stay private). Sources: <scratchpad>/meth/{body.html,patch_v01.py,
publish_v01.py}; edit body.html and re-run publish_v01.py to change the methodology page.

**Space nav and request page (user, 2026-12-20, Space 0a5eb311).** Nav: Methodology · Request new models ·
Traces (OpenEvals datasets matching harbor-traces) · GitHub. Methodology credits the Artificial Analysis
Intelligence Index as the inspiration. request.html: a form (repo, format GGUF/MLX/EXL3/FP8-NVFP4/AWQ-GPTQ/other,
quants, notes) that opens a pre-filled discussion on the Space; requests are triaged from the Space's discussions.
Header cleanup (Space cb31fce1): title "Local LLM Leaderboard" in the header bar (no OpenEvals crumb), no model-link list, no traces sentence (nav Traces link), nav "Request".
Space fcd691c7: bigger header title, Traces nav link removed (private datasets), chart order index|time, memory, index-vs-time, cost, index-vs-cost, tokens, index-vs-tokens; Pi is the default harness: run names drop ", Pi" and terminus-2 runs get ", terminus-2" (renamed in the page at load; data files unchanged).
Space 8aaa1245: methodology no longer links the private traces datasets (says they are on the Hub, private to avoid contamination and respect dataset licenses), first-mention links (GGUF, EXL3, quants, llama.cpp, TabbyAPI, vLLM, Harbor, PLE, TB 4.1, stats terms, GPUs), why TB 2.1 drops install-windows-3.11, and the 50 TB 4.1 tasks (66 minus 11 compose, 2 over sandbox limits, 3 GPU).
Space c0d244d4: Artificial-Analysis-style overview row (Intelligence, Time per task, Cost per task; top 12 runs with a final index, each sorted by its own measure). Clicking a card jumps to its group: #g-intel (index + memory), #g-time (time + index vs time), #g-cost (cost + index vs cost), then #g-tokens. Source: <scratchpad>/meth/ov.{css,html,js} via patch_v01.py (dsV07).
Overview cards reverted at the user's request (Space f809c881 = index.html of 890c19b7); dsV07 removed from patch_v01.py.

**Status 2026-12-20 ~18:35 UTC.** Controller 6b27051a running, namespace at the caps (H200 50/50, RTX 13-15/15).
TB 4.1 first attempts (tb41-pv): 9 of 51 rows done, ~40 live (long: AgentTimeoutError at 8 h), errored jobs
relaunched by the controller; tb41-pv2 waiting behind them. DeepSWE Pi migration: 9 of 44 rows done (the 7 on the
board + Qwen3.8-Flash-Next UD-IQ1_S + UD-Q2_K_XL nearly), 8 rows live. Qwen3.8-Flash-Next UD-IQ1_S Pi: 108/113
scored, 0.4815 over scored = 52/113 = 46.0% (terminus-2 60.2): needs a fix rerun of its 5 unscored tasks; batch
those into a deepswe-pi-mig-fix suite once more rows finish.
18:40 check: TB 4.1 board republished with 13 scored rows (QUASAR Q2_K_XL, Unbound, Inkling Q2/IQ1, Flint Q8/IQ1_M, Swift FP8 new; all 0-4% except Muse Q8 22, DeepSeek API 43). Qwen3.8-Flash-Next IQ1_S DeepSWE Pi unscored tasks are sandbox deaths ("Your endpoint is in error") on kombu-single-active-consumer-priority, kombu-virtual-queue-dead-lettering, pebble-durability-wait-apis, scriggo-method-declarations plus one agent timeout; kombu-*/pebble-* fail this way across many rows, so give them HF_JOBS_TASK_FLAVORS=...=cpu-xl in the deepswe-pi-mig-fix suite.

**NemoChonk TB 4.1 investigation and model-server crashes (user, 2026-12-20 ~19:00 UTC).** The user asked why
NemoChonk Nano Preview scored 2.0 on TB 4.1 while Mistral's model card reports 32.8. Two causes:
1. *Our run was broken.* llama-server segfaulted about 16 trials into nemo-tb41-pi-nemo-q4 (job 6b26ccb7); every
   later trial got an instant `500 Internal Server Error`, Pi stopped after its retries, and the verifier scored 0.
   34 of 50 trials never reached the model (median 4 turns, 0 completion tokens). The same thing (crash or
   `502 Could not connect to the workload`) hit 5 more llama.cpp rows: Inkling 2 Mini UD-IQ1_S 42/50, UD-Q4_K_XL
   29/49, UD-Q2_K_XL 28/47, Flint v1.1 UD-IQ1_M 38/50, Muse Glimmer 1.5 Q8_0 9/50: 180 trials in all.
   Scans of every TB 2.1 Pi run (167 runs: 4 relay-refused trials, in -fix runs) and every DeepSWE Pi run (108
   runs: none) found nothing comparable, so the v0.1 index is unaffected. API, vLLM and TabbyAPI rows are clean
   (TabbyAPI EXL3 rows end ~1/3 of trials on "finish_reason: repetition", which is the model, not the server).
2. *Different settings from the model card.* 32.8 is the Artificial Analysis Intelligence Index v5.0.2 at Max
   reasoning effort, with the full MXFP4 weights on Mistral's vLLM fork (MTP, mistral tool/reasoning parsers), AA's
   own harness and the full TB 4.1 task set; the AA Coding Agent Index lists 25.8 with Mistral Vibe (Max). Ours:
   UD-Q4_K_XL GGUF on a custom llama.cpp build, reasoning effort High (the chat template default), Pi, our 50-task
   subset, 1x time limits. So even a clean run should be expected below 32.8.
Fixes (commits cd7e13d, 03aba05): scripts/serve_llama.sh restarts llama-server after a crash (once it has been
healthy, up to LLAMA_MAX_RESTARTS=20, logs LLAMA_SERVER_RESTART); harbor_hf/pi_agent.py raises ModelServerError
when a Pi session ends on a 5xx/connection error, so such trials count as errored and are rerun, never scored 0;
build_tb_json.py skips the trials in harbor_hf/benchmarks/server_error_trials.json and reads tb41-srv-<row>-fix
after a row's first attempt. New suite tb41-srv-fix (priority, 6 jobs, 180 tasks, FIX_TASKS=<scratchpad>/
tb41_srv_fix.json). All controller suites rebuilt at 03aba05 and resubmitted: controller 6b2835501ba84414f287f154
(new2-tb41-pi nemo-tb41-pi tb41-srv-fix tb41-pv deepswe-pi-mig tb41-pv2); old controller 6b27051a cancelled.
The six affected rows show as incomplete on the TB 4.1 board until their reruns land. TB 4.1 jobs still running
on older code can hit the same crash: scan each finished llama.cpp TB 4.1 run (scratchpad srv_err_tasks.py),
add its server-error tasks to server_error_trials.json and to tb41-srv-fix. Possible follow-up: a NemoChonk TB 4.1
row at reasoning_effort=max (closer to AA's setting): ask the user first.

**NemoChonk TB 4.1 at Max effort + AI/ML API (user, 2026-12-20 ~20:20 UTC).** Queued rows nemo-q4-max and
nemo-q8-max (template harbor_hf/templates/nemochonk_tools_max.jinja: effort defaults to max; otherwise the nemo
rows' settings), suites nemo-tb41-max (priority, attempt 1) and nemo-tb41-max2 (backfill, attempt 2); board label
"(llama.cpp, max)". Controller now 6b2839261ba84414f287f392 (new2-tb41-pi nemo-tb41-pi tb41-srv-fix nemo-tb41-max
tb41-pv deepswe-pi-mig tb41-pv2 nemo-tb41-max2), all suites built at dc1168c.
AI/ML API (OpenAI-compatible, https://api.aimlapi.com/v1; key in AIMLAPI_API_KEY in the untracked .env, never
committed): serves AtomicChat/Muse-Glimmer-1.5-30B-Uncensored-GGUF Q4_K_M as aimlapi/muse-glimmer-1.5-30b-uncensored
(262,144 ctx, 32,768 max output). Test call on 2026-12-20 returned 403 "You've run out of funds" (err_insufficent_credits),
so no benchmark job. User 2026-12-20: skip this model for now. Running it later needs the relay (harbor_hf/relay.py) to take a non-HF upstream host and key.

**Check 2026-12-20 21:40 UTC.** Controller 6b2839261 healthy, H200 50/50, RTX 15/15. tb41-srv-fix: inkling-q4 and
inkling-q2 running, 4 waiting for H200; nemo-tb41-max/-max2 waiting. TB 4.1 first attempts: 25 of 51 tb41-pv
rows finished (no new llama.cpp ones since the crash scan), 35 rows live. DeepSWE Pi migration: 12 of 44 rows
done. New Pi DeepSWE scores (/113, terminus-2 -> Pi): Qwen3.8-Flash-Next UD-Q2_K_XL 57.5 -> 58.4 (66/113, only 109
scored: needs a fix rerun), Qwen4 GSQ-RCO Q4_K_S 53.1 -> 57.5 (65/113, 111 scored), Qwen4 QUASAR Q4_K_XL 54.0 -> 50.4
(57/113, 112 scored). Not yet on the Space: add with the next batch (merge_results_pimig.py pattern + index refresh).

**Check 2026-12-21 00:40 UTC.** Controller 6b2839261 healthy, H200 50/50, RTX 15/15 all evening. All 6 tb41-srv-fix
jobs and both nemo-tb41-max jobs are running. No llama.cpp TB 4.1 first attempt finished since the crash scan
(nothing new to scan). tb41-pv2__gsq-q3kxxs hit ERROR and waits for relaunch. DeepSWE Pi migration: 15 of 44 rows
done. New (/113, terminus-2 -> Pi): Qwen4 GSQ-RCO IQ3_S 54.0 -> 49.6 (56/113, only 108 scored: fix rerun),
GSQ-RCO Q3_K_XL 53.1 -> 55.8 (63/113, 111 scored), Qwen4 UD-Q4_K_XL 53.1 -> 54.0 (61/113, 111 scored). A helper
agent is adding the Pi rows gsq-q4ks, quasar-q4xl, gsq-q3kxl, qwen4-q4 to the Space board and refreshing the index.
Fix-rerun candidates so far (<110 scored): q38fn-iq1 (108), q38fn-q2 (109), gsq-iq3s (108).

**Correction 2026-12-21 ~01:00 UTC (rescored at current results files; earlier reads were stale: runs' results
JSONs were still being rewritten).** DeepSWE Pi, /113, terminus-2 -> Pi: GSQ-RCO Q4_K_S 53.1 -> 55.8 (63, 111
scored); GSQ-RCO Q3_K_XL 53.1 -> 57.5 (65, 111); QUASAR Q4_K_XL 54.0 -> 53.1 (60, 112); Qwen4 UD-Q4_K_XL 53.1 -> 54.9
(62, 111); Qwen3.8-Flash-Next UD-Q2_K_XL 57.5 -> 55.8 (63, 109 scored, fix rerun); GSQ-RCO IQ3_S 54.0 -> 50.4 (57,
108 scored, fix rerun). The four with >=111 scored are on the Space (commits 1fdbc15e results.json + index.html
notes, 5a649636 index.json; 73 rows). Index: 23 final, 33 provisional; top 10 unchanged. The index refresh also
moved three rows to their Pi-migration DeepSWE scores (still provisional): Qwen4 NVFP4 53.1 -> 47.8, QUASAR Q4_K_M
52.2 -> 47.8, GSQ-RCO IQ3_XXS 52.2 -> 54.9 (next batch of Pi board rows). Helper files: <scratchpad>/pimig2_*,
merge_results_pimig2.py, patch_index_pimig2.py, publish_pimig2.py. Always rescore right before publishing.

**Check 2026-12-21 03:40 UTC.** H200 50/50, RTX 15/15, controller healthy; no TB 4.1 job finished since 00:40 (all
first attempts left are long; crash reruns and NemoChonk Max running). DeepSWE Pi migration: 20 of 44 rows done.
New (/113, terminus-2 -> Pi, scored): GSQ-RCO IQ3_XXS 52.2 -> 54.9 (62, 111); GSQ-RCO Q3_K_XXS 48.7 -> 46.9 (53, 110);
Qwen4 NVFP4 (vLLM) 53.1 -> 47.8 (54, 111); QUASAR Q4_K_M 52.2 -> 47.8 (54, 110); Swift FP8 (vLLM, xhigh) 50.4 -> 47.8
(54, 110). Helper agent adding these five as Pi rows on the Space (pimig3) and refreshing the index.

**Correction 2026-12-21 ~04:00 UTC: run order, not stale files.** The score differences at 21:40/00:40/03:40 came
from passing runs to harbor_hf.scoring in alphabetical order (deepswe-pi-mig-* before deepswe40-pi-*): "last run
that scored a task wins", so for tasks scored in both, the older deepswe40-pi result won. The documented order
(deepswe40-pi-<row> [-fix], deepswe-pi-full-*, deepswe-pi-mig-* last) is the correct one and is what the Space rows
use (verified on gsq-iq3xxs: 64/113 in the documented order, 62 alphabetical). Published Pi rows (pimig3, Space
37ed458c results.json + notes, 46513993 index.json; 78 rows), /113, terminus-2 -> Pi: GSQ-RCO IQ3_XXS 52.2 -> 56.6 (64);
GSQ-RCO Q3_K_XXS 48.7 -> 45.1 (51); Qwen4 NVFP4 53.1 -> 52.2 (59); QUASAR Q4_K_M 52.2 -> 49.6 (56); Swift FP8 50.4 ->
50.4 (57). Index: 28 final, 28 provisional, top 10 unchanged; NVFP4 rank 17 -> 13, IQ3_XXS 21 -> 18, QUASAR Q4_K_M
28 -> 22, Swift FP8 20 -> 21, Q3_K_XXS 41 -> 41. Always score with the explicit documented run order.

**Check 2026-12-21 06:40 UTC.** H200 50/50, RTX 15/15, controller healthy, no jobs in ERROR. Still no TB 4.1
first attempt finished since 20:00 (8 h agent timeouts make them long); crash reruns and NemoChonk Max running.
DeepSWE Pi migration: 23 of 44 rows done. New (documented run order, /113, terminus-2 -> Pi, scored): Qwen4 Q8_0
51.3 -> 59.3 (67, 111); GSQ-RCO Q2_K_XL 51.3 -> 54.0 (61, 111); GSQ-RCO Q3_K 46.9 -> 46.0 (52, 110). Helper adding them
to the Space (pimig4) + index refresh.
pimig4 on the Space (b5c3ee3e results.json + notes, 2eef1bd6 index.json; 81 rows): Qwen4 Q8_0 Pi 59.3 (67, rank 32 ->
16), GSQ-RCO Q2_K_XL 54.0 (61, 33 -> 29), GSQ-RCO Q3_K 46.0 (52, 28 -> 30). Index 31 final, 25 provisional, top 10
unchanged. Note: Qwen4 Swift Q4_K_XL (provisional) dropped 26 -> 35 because build_index_json.py already takes its
partial Pi migration score (49/113 over 111 scored; deepswe-pi-mig-swift-q4-1 still running): rows pass the >=110
threshold before every part is done. It settles when the row finishes.

**2026-12-21 08:15 UTC.** tb41-srv-fix__muse15-q8 done: Muse Glimmer 1.5 Q8_0 TB 4.1 22.0 -> 28.0 (50/50 scored, its 9
crash-hit tasks rerun); TB 4.1 board republished (Space cfa73605, 10 scored rows). Other 5 srv-fix jobs and both
NemoChonk Max jobs still running. tb41-pv 18/51 jobs done, 33 live; tb41-pv2 6 done, 7 live, 43 pending;
deepswe-pi-mig 69/137 jobs done (swift-q4 finished: next Pi-row batch). H200 50/50, RTX 15/15.

**Check 2026-12-21 09:40 UTC.** H200 50/50, RTX 15/15, no ERROR jobs, no TB 4.1 job finished since 08:15. DeepSWE Pi
rows done, not yet on the Space (next batch): Qwen4 UD-Q2_K_XL Pi 56/113 = 49.6 (112 scored), Qwen4 Swift Q4_K_XL Pi
49/113 = 43.4 (112 scored).

**Check 2026-12-21 12:40 UTC.** H200 50/50, RTX 15/15, no ERROR jobs; still no TB 4.1 job finished since 08:15
(first attempts launched ~20:00-23:00 on 12-20 should finish this afternoon/evening). DeepSWE Pi migration: 25 of 44
rows done. New: Qwen4 GSQ-RCO IQ2_S 48.7 -> 47.8 (54/113, 111 scored). Helper publishing pimig5: qwen4-q2, swift-q4,
gsq-iq2s.
pimig5 on the Space (facf4e5b results.json + notes, b3d70b8f index.json; 84 rows): Qwen4 UD-Q2_K_XL Pi 49.6 (56,
rank 26 -> 27), Swift Q4_K_XL 43.4 (49, 35 -> 36), GSQ-RCO IQ2_S 47.8 (54, 39 -> 40). Index 34 final, 22 provisional,
top 10 unchanged. QUASAR Q8_0 (provisional) moved to its partial Pi-migration DeepSWE score 54.9 (terminus-2 44.2;
deepswe-pi-mig-quasar-q8-1/-3 done, -2 running): rank 36 -> 23.

**Check 2026-12-21 15:40 UTC.** H200 50/50, RTX 15/15, no ERROR jobs. TB 4.1: tb41-pv-qwen4-q4 done (no server-error
trials; 48/50 scored, 2 sandbox deaths glycan-ms2-elucidation, vf2-speedup-networkx): Qwen4 UD-Q4_K_XL 10.0, the best
Qwen4 GGUF so far; board republished (11 rows). DeepSWE Pi migration: 28 of 44 rows done. New (/113, terminus-2 ->
Pi, scored): Qwen4 QUASAR Q8_0 44.2 -> 55.8 (63, 110); Qwen4 Unbound Q4_K_M 41.6 -> 38.1 (43, 112); Qwen4 Abliterated
UD-Q4_K_XL 46.9 -> 52.2 (59, only 109 scored: fix rerun with q38fn-iq1, q38fn-q2, gsq-iq3s).
Note: srv_err_tasks.py writes <scratchpad>/srv_err.json for the dirs it is given only; the full list is the
committed harbor_hf/benchmarks/server_error_trials.json (copy it back after a scan).
pimig6 on the Space (a1df8dba results.json + notes, c319220f index.json; 86 rows): Qwen4 QUASAR Q8_0 Pi 55.8 (63/113,
110 scored; rank 23 -> 22), Unbound Q4_K_M Pi 38.1 (43, 112; 37 -> 40). Index 36 final, 20 provisional, top 10
unchanged. QUASAR IQ3_S (provisional) now uses its Pi-migration score 52.2 (59, 110 scored; terminus-2 42.5): rank 38
-> 34. Fixed <scratchpad>/build_index_json.py to pass migration runs in the documented order (it used listing order,
alphabetical); rebuilt index identical to the published one (only QUASAR IQ3_S is on a migration score now).

19:00 check (2026-12-21): **24h job limit.** Five TB 4.1 first attempts hit the 24h HF Jobs limit (some twice), and
the controller relaunched them from scratch under the same run name, which would overwrite the partial
results: Qwen3.8-Flash-Next Q4 (40 scored), IQ1_S (43), Q2_K_XL (30), Muse Q4 (45), NemoChonk Q8 (17 in 24h:
very slow). Cancelled the relaunches; their unscored tasks rerun as `tb41-res-<row>-fix[-<n>]` (suite
tb41-res-fix, <=12 tasks a job, FIX_TASKS=$S/tb41_res_fix.json), read after the first attempt by
build_tb_json.py. Their keys were removed from queue/tb41-pv.json, new2-tb41-pi.json and nemo-tb41-pi.json
after the build so nothing relaunches them (redo this after any rebuild). Crash scan of the finished runs: one
sandbox death (uefi-bootkit, rerun), no model-server errors.
DeepSWE migration fix suite `deepswe-pi-mig-fix` (FIX_TASKS=$S/dsw_mig_fix.json): ablit-q4 109, gsq-iq3s 108,
q38fn-iq1 108, q38fn-q2 109 -> jobs deepswe-pi-migfix-<row>-fix, kombu/pebble sandboxes on cpu-xl. Score order is
now `deepswe40-pi-<row> deepswe40-pi-<row>-fix deepswe-pi-full-<row>-* deepswe-pi-mig-<row>-* deepswe-pi-migfix-<row>-fix`
(build_index_json.py updated). QUASAR IQ3_S migration complete (111 scored), goes on the board with the next batch.
**RTX overflow:** no RTX job was pending (all 80 pending are H200) and 2 RTX GPUs sat idle, so the pending Qwen4-35B-A3B
jobs (tb41-pv2 qwen4-q4/q8/q2/iq1/piad-q8, deepswe-pi-mig qwen4-iq1-3) were set to flavor rtx-pro-6000 in the queue
files (same GGUF and llama.cpp settings; redo after any rebuild). Controller 6b2976edb24e6835cb5e109b, suites
`new2-tb41-pi nemo-tb41-pi tb41-srv-fix tb41-res-fix nemo-tb41-max deepswe-pi-mig-fix tb41-pv deepswe-pi-mig tb41-pv2 nemo-tb41-max2` at b6fb6c1.
TB 4.1 board republished (Space d62abe22): Muse NVFP4 32.0 (2 attempts), QUASAR IQ3_S 2.0, GSQ Q3_K_XXS 5.0, EXL3 2.61 3.0.
Next: tb41-pv-fix for rows whose first attempt has <48 scored (sandbox deaths: Qwen4 FP8 API default/xhigh, NVFP4,
Inkling API, GSQ Q2_K_XL, Flint Q4/Q2, ThinkingCap FP8, Swift Q4).

19:45 (2026-12-21), user: "build the TB 4.1 rerun suite for sandbox deaths now" and "add magnitudedev/Muse-Glimmer-1.5-30B-GGUF
to the queue" (Magnitude claims 88.5% / 92.5% top-1 match vs BF16 for its 2-bit / 3-bit QAD quants).
- **tb41-pv-fix** (FIX_TASKS=$S/tb41_pv_fix.json): the tasks first attempts left unscored, mostly sandbox deaths
  ("HF sandbox unreachable"), a few verifier/agent timeouts and missing reward files, two never run: api-qwen4 4,
  api-qwen4-xhigh 4, nvfp4 4, api-inkling 4, gsq-q2kxl 3, flint-q4 3, flint-q2 3, tcap-fp8 5, swift-q4 6 (36 trials,
  9 jobs). Jobs tb41-pv-<row>-fix, read after the first attempt by build_tb_json.py. Same sandbox flavors as before
  (deaths are spread over 21 tasks; retro-console-soc 4x, sglang-qwen-burst/coq-block-bound 3x): if they die again,
  give the repeat offenders cpu-xl.
- **Magnitude Muse Glimmer 1.5 QAD**: rows muse15mag-iq3xxs (11.3 GB) and muse15mag-iq2xxs (8.6 GB), GGUF_REPO
  magnitudedev/Muse-Glimmer-1.5-30B-GGUF, same llama.cpp image and sampling (temp 1.0, top-p 0.95) as the unsloth Muse
  rows, N_CONCURRENT 4, one RTX PRO 6000 each. Suites mag-tb21-pi (TB 2.1), mag-deepswe-pi (all 113 DeepSWE tasks, 4 jobs
  each, ROW_TASKS=$S/row_tasks_mag.json), mag-tb41-pi (TB 4.1 attempt 1), tb41-pv2 (attempt 2), all Pi, priority except
  tb41-pv2. DeepSWE score: `mag-deepswe-pi-<row>-1..4`. The rows are kept out of ROWS so ROWS-based suites skip them.
- Controller 6b29802d1ba84414f2895a10 at 49c7bfe: `new2-tb41-pi nemo-tb41-pi tb41-srv-fix tb41-res-fix tb41-pv-fix
  mag-tb21-pi mag-deepswe-pi mag-tb41-pi nemo-tb41-max deepswe-pi-mig-fix tb41-pv deepswe-pi-mig tb41-pv2 nemo-tb41-max2`
  (key drops and RTX overflow edits re-applied).

20:10 (2026-12-21), user: Flint v1.1 "will score 0 (or near 0) on TB 4.1 ... feel free to replace it". Flint is off TB 4.1
(1917a38): its 4 pending second attempts (tb41-pv2) are dropped and nothing relaunches its reruns. Left to finish: the
3-task sandbox-death reruns of Flint Q4/Q2 (so their single attempt gets scored) and the IQ1_M server-error rerun, which
reaches the 24h limit within the hour and is not relaunched. Board: Flint rows keep their one attempt (Q8_0 2.0).
Flint's DeepSWE Pi migration is unchanged. Controller swapped (suites unchanged).

20:30 (2026-12-21), user: "queue those 6 AtomicChat quants" (Space request #2, AtomicChat/Muse-Glimmer-1.5-30B-Uncensored-GGUF):
rows muse15ac-q8 / q4km / iq3xxs / iq2xxs / iq3srco (RCO-10650M-IQ3_S_RCO) / iq2xxsrm (RCO-8700M-IQ2_XXS_RM), GGUF_QUANT =
the file infix "Uncensored-<quant>" (a plain Q8_0 would also match the repo's dflash drafter). Embedded chat template is
byte-identical to unsloth's and Magnitude's. Same sampling/image as the unsloth Muse rows, one RTX PRO 6000 each, in the
mag-* suites (TB 2.1 mag-tb21-pi-<row>, DeepSWE mag-deepswe-pi-<row>-1..4, TB 4.1 mag-tb41-pi-<row> + tb41-pv2-<row>);
ROW_TASKS=$S/row_tasks_mag.json now has all 8 Muse rows. Space request #1 (Magnitude) is the muse15mag rows.
Controller 6b2998dbb24e6835cb5e4757 at 362144a (same suites; key drops and RTX overflow re-applied).

21:40 check (2026-12-21): **24h relaunch overwrites, fixed and recovered.** The gpu_queue controller relaunched every
TB 4.1 job that hit the 24h limit from scratch under the same run name; each relaunch's live sync replaced
results/<run>.json, so ~40 runs had lost earlier jobs' trials (two or three 24h jobs each for most first attempts).
- c677a38: a key with any 'Job timeout' in its history is never relaunched (state 'timeout').
- Cancelled 22 running relaunches (they redid already-scored tasks) and the 3rd tries of gsq-iq2s / quasar-q8.
- scripts/tb41_segments.py found each earlier job's last snapshot in the dataset history (title "<run>: N trial(s)
  finished", N drops at a new job); 62 snapshots restored as results/<run>-seg<k>.json in
  OpenEvals/terminal-bench-harbor-traces (private) and read before the run by build_tb_json.py (attempt 1 and 2,
  same server-error exclusions).
- tb41-res-fix now covers 21 rows (182 tasks still unscored across all segments), 26 jobs, <=12 tasks each.
- The queue-file key drops are no longer needed (the timeout rule replaces them) and they had hidden 5 rows from the
  board; dropped. Rebuild/submit: <scratchpad>/rebuild_submit.sh <old controller id>.
TB 4.1 board republished: 34 scored rows (was 13), e.g. ThinkingCap FP8 12.0, GSQ Q2_K_XL 10.0, Qwen3.8-Flash-Next IQ1_S
10.0, Qwen4 Q8_0 9.0, GSQ IQ2_S 8.0, Muse UD-Q4_K_XL 28.0. Controller 6b29a0841ba84414f2898bd9 at f99a33a.
Magnitude/AtomicChat Muse TB 2.1 jobs launched on RTX; GGUFs found, llama-server starting.

**Check 2026-12-22 00:38 UTC.** H200 48-50/50, RTX 15/15. Controller swapped to 6b29c82f1ba84414f289c380 (built at 73aa8ba):
tb41-res-fix now also covers the NemoChonk Max rows. New 24h timeouts added to tb41_res_fix.json: inkling-q2 (9 tasks, from
tb41-srv-inkling-q2-fix) and nemo-q4-max (34 tasks; Max effort is slow, 16 scored in 24h). TB 4.1 board republished
(Space 544fb865): 41 scored rows (was 34). New: DeepSeek UD-IQ2_XXS 34.0 (1 attempt), Muse NVFP4 30.0 (2 attempts).
DeepSWE pimig7 on the Space (1097c027 results, 7b266926 index; 91 rows; index 41 official / 15 provisional), terminus-2 ->
Pi /113: QUASAR IQ3_S 48->59, Abliterated UD-Q4_K_XL 53->61, GSQ-RCO IQ3_S 61->59, Q38FN UD-IQ1_S 68->54,
Q38FN UD-Q2_K_XL 65->66 (migfix reruns brought all four fix rows to >=111 scored). DeepSWE migration: 34 rows complete;
left: inkling x4, flint x4, quasar-iq1s, qwen4-iq1 (running/pending). Muse Magnitude/AtomicChat TB 2.1 (partial, ~35-43/89):
mag IQ3_XXS 79%, mag IQ2_XXS 76%, ac Q8_0 81%, ac Q4_K_M 83%, ac IQ3_XXS 79%, ac IQ3_S_RCO 77%, ac IQ2_XXS_RM 83%;
ac IQ2_XXS only 1/19 (mostly agent timeouts, no server errors; check traces when done).

**Check 2026-12-22 03:38 UTC.** H200 49-50/50, RTX 15/15. Controller swapped to 6b29f21e1ba84414f289f40e. New 24h timeouts
added to tb41_res_fix.json: dsf-q2kxl 3, nemo-q4 14 (tb41-srv-nemo-q4-fix), inkling-iq1 23 (tb41-srv-inkling-iq1-fix),
nemo-q8-max 38 (Max effort: 12 scored in 24h). tb41-pv2-gsq-q3k also timed out (attempt 2; kept as partial). TB 4.1 board
republished (Space e68f0a56): 45 scored rows; Muse NVFP4 settles at 28.0 with both attempts. Muse Magnitude/AtomicChat
TB 2.1 (partial, 63-80/89): mag IQ3_XXS 76.9, mag IQ2_XXS 74.6, ac Q8_0 76.4, ac Q4_K_M 79.4, ac IQ3_XXS 73.1,
ac IQ3_S_RCO 76.0, ac IQ2_XXS_RM 73.0, ac IQ2_XXS 8.6 (36/89; agent timeouts). Unsloth: Q8_0 80.7, NVFP4 75.0, UD-Q4_K_XL 73.9.

**Check 2026-12-22 06:38 UTC.** H200 48-49/50, RTX 15/15, controller 6b29f21e alive (launching the tb41-res reruns of
nemo-q8-max etc.). New timeout: tb41-pv2-dsf-iq1s (attempt 2, partial; no first-attempt gaps, no rebuild). TB 4.1 board
republished (Space 0dfc57cf): 47 scored rows; DeepSeek UD-IQ2_XXS 36.0. Muse TB 2.1 (Pi, mean over scored trials):
finished ac Q8_0 71.9, ac IQ3_XXS 71.6, ac IQ3_S_RCO 76.1; nearly done mag IQ3_XXS 76.4 (89/89), ac Q4_K_M 77.3 (88),
mag IQ2_XXS 70.6 (86), ac IQ2_XXS_RM 69.4 (85); ac IQ2_XXS 13.0 (55/89). Unsloth: Q8_0 80.7, NVFP4 75.0, UD-Q4_K_XL 73.9.
ac IQ2_XXS traces: ~3x more assistant turns per trial than IQ2_XXS_RM (1388 vs 496 over 15 trials) and agent timeouts; it
loops rather than finishing (not a server or tool-call problem). Mag DeepSWE started (muse15mag-iq3xxs-1 done).

**2026-12-22 ~07:00 UTC (user: add the Muse TB 2.1 scores now).** TB 2.1 board republished (Space bc65604f) with the 8
Magnitude/AtomicChat Muse rows (3 still running, listed under the chart until finished). Not in the index yet (no DeepSWE score).

**2026-12-22 ~08:00 UTC (user: expert feedback; add memory scatter + family grouping).** Space 401ccd76: the existing
index-vs-memory chart now colours dots by base model (Colour by chip: Base model / Publisher) with a Pareto line per base model;
All runs table has a 'Group by base model' toggle (header row per model: run count, best index); the Model filter chips
come from the data (Muse Glimmer 1.5 and NemoChonk were missing). Patch: scripts/space_group_by_base.py. Still open from
the feedback (user to decide): repeats (~$130-190 per extra DeepSWE pass per quant on H200), greying out checkpoints
updated since the eval (needs GGUF revision recording; serve_llama.sh does not pin one).

**2026-12-22 09:10 UTC.** GGUF revision recording (user): serve_llama.sh pins downloads to the repo commit at launch and
writes model_revision (repo, revision, per-file sha256/last_commit) into results/<job>.json (5f71d79). Controller rebuilt at
that code: 6b2a3d731ba84414f28a5625 (all pending specs). Verify on the first job it launches: 'MODEL_REVISION' line in its
log and model_revision in results/<job>.json. Not yet covered: TabbyAPI/EXL3 and vLLM runs. Space e7438fbb: colour by base
model also on the time, cost and token scatters (scripts/space_group_by_base2.py).

**Check 2026-12-22 09:38 UTC.** H200 48-50/50, RTX 14-15/15, controller 6b2a3d73 alive. GGUF revision recording verified on
its first launches (mag-deepswe-pi-muse15ac-q8-3, tb41-pv2-tcap-q8: MODEL_REVISION with pinned commit). No new timeouts.
Boards republished (Space 957398b6): TB 4.1 50 scored rows (DeepSeek UD-Q2_K_XL 38.0, first attempt); TB 2.1 adds mag IQ2_XXS
69.3, ac IQ2_XXS_RM 68.2 (ac IQ2_XXS still running, 69/88). NemoChonk Max still running (Q4 29/50, Q8 18/50). DeepSWE
migration: qwen4-iq1 111, sa27-q4km 113, flint-q4 112 scored -> pimig8 helper; quasar-iq1s 108 with part 3 running;
inkling x4, flint q2/iq1m/q8 running. PR #35 opened (branch -> main).

pimig8 on the Space (babf0db9 results + notes, e26d1b3e index; 94 rows; index 44 official / 12 provisional), terminus-2 -> Pi
/113: Qwen4 UD-IQ1_S 20->33, Qwen3.8-27B super-adapter Q4_K_M 21->34, Flint UD-Q4_K_XL 14->25. Flint's deepswe40-pi job was
cancelled at 29/40 (no archive): its cost/time come from traces (GPU-hours a lower bound). Space cf8f7862: Atomic Chat and
Magnitude logos/colours.

**2026-12-22 10:40 UTC (user: only 46 H200 in use).** Confirmed 46/50 at ~10:20 (all ours): several jobs ended together and
the controller recounted the namespace (~2 min) before every launch near the cap, so refills took 10-15 min. Fixed (6112859):
one recount per GPU kind and cycle. Controller 6b2a51bfb24e6835cb5f551f: 48 -> 50 in one step at 10:37.

**Check 2026-12-22 12:38 UTC.** H200 50/50, RTX 15/15. PR #35 merged (c5deb3f); branch fast-forwarded to main. No new
timeouts. TB 4.1 board republished (Space f81c508a): 51 scored rows (NemoChonk UD-Q8_K_XL 18.0). DeepSWE: quasar-iq1s 111,
flint-q8 112 -> pimig9 helper, with the first new Muse row muse15mag-iq3xxs (Magnitude QAD IQ3_XXS: 70/113, 112 scored).
flint-q2 108 scored -> added to dsw_mig_fix.json (5 tasks); controller rebuilt: 6b2a6fe51ba84414f28a9451. Still running:
inkling x4, flint-iq1m. AtomicChat IQ2_XXS TB 2.1 ~10% (87/88 scored).

pimig9 on the Space (f4c5cd74 results + notes; 48961d53 tb21.json link; fd30148f index; 97 rows; index 47 official / 10
provisional): QUASAR IQ1_S terminus-2 20 -> Pi 28/113; Flint Q8_0 20 -> 18 (40-task run cancelled at 38, traces used);
Magnitude QAD IQ3_XXS Pi 70/113 (112 scored), 11.3 GB, min VRAM 15.6 GB, $0.43/task on RTX PRO 6000 -> index 69.00, #8.
Note: tb21.json must be rebuilt after a Muse row's DeepSWE row is on the board (build_tb_json blanks missing links).

**Check 2026-12-22 15:38 UTC.** H200 48-50/50, RTX 15/15. H200 queue nearly drained (5 jobs) while ~28 waited for RTX: tb41-pv2
(attempt 2) of the 8 Magnitude/AtomicChat Muse rows and of qwen4-q2/iq1/piad-q8 moved to H200 (rebuild_submit.sh; their
DeepSWE and TB 4.1 attempt 1 stay on RTX). Controller 6b2a9ad61ba84414f28ac4eb (50/50 at 15:46). No new timeouts. TB 4.1
board republished (Space 4f7cfa2a). NemoChonk Max: Q4 40/50, Q8 31/50 scored. DeepSWE complete: flint-iq1m 112,
inkling-q4 113, inkling-q8 110, muse15mag-iq2xxs 112 (60 resolved) -> pimig10 helper (+ tb21 relink, index). Left:
inkling-q2, inkling-iq1, flint-q2 migfix; 6 AtomicChat Muse rows' DeepSWE (2 not started).

pimig10 on the Space (979c525f results + notes, d83ea684 tb21.json relinked, eb0e510a stray file removed, 82bd8ddd index; 59
ranked): Flint UD-IQ1_M terminus-2 13 -> Pi 13/113; Inkling Q4 34 -> 44; Inkling Q8 29 -> 48; Magnitude IQ2_XXS Pi 60/113
(8.6 GB, min VRAM 13.0 GB) -> index 61.20, #15. space_tb_boards.py uploads under the file's own name: build to .../tb21.json.

**2026-12-22 16:30 UTC.** User: queue attempts 2 and 3 for the top 20 and close rows (phase 8); skip TB 4.1 reruns for
AtomicChat IQ2_XXS (it loops; aa9741b also gives the other 7 new Muse rows timeout reruns). The rebuild cancelled
controller 6b2a9ad6 but the submit failed ("request entity too large", 275 KB with the 240 rep specs); for ~15 min no
controller ran (running jobs unaffected). Fix f8cf574: submit sends only pending and running specs. Controller
6b2aa7d0b24e6835cb5fc461 (specs at 29c0cad; 327 specs incl. 240 rep). ablit-q2's DeepSWE Pi migration is complete
(112 scored) but not on the board yet: next publish batch (pimig11).

**Check 2026-12-22 18:38 UTC.** H200 49-50/50, RTX 14-15/15. No new TB 4.1 timeouts; TB 4.1 board republished (Space
2df0e375, 55 rows). Three API rep DeepSWE jobs failed 3x after finishing every trial: the final sync hit the Hub's commit
rate limit (429), then retries refused to overwrite the archive the first try uploaded; results are complete. Fix a589680:
run.py retries the final sync and upload with backoff. pimig11 (Space a73ab1fa results, 37676d9b tb21, ce2e948d index):
ablit-q2 terminus-2 45 -> Pi 65/113 (index 60.00, #24); flint-q2 14 -> 14; inkling-q2 24 -> 29; new Pi-only rows AtomicChat
Uncensored Q8_0 75/113 (index 69.55, #7) and Q4_K_M 68/113 (68.75, #10), both added to phase 8 (3cf3994). Controller
6b2ac7d7b24e6835cb5ffe60 (specs at 3cf3994). Left on DeepSWE: inkling-iq1 (105 scored, 3 jobs running), 4 AtomicChat rows.
User: All runs table gets Context (Pi 262k, terminus-2 197k summarize threshold; self-served 262,144 per request), TB 2.1
and TB 4.1 columns (TB 4.1 = per-task mean over finished attempts), Space cadb76cb (scripts/space_table_ctx_tb.py).

**Check 2026-12-22 21:38 UTC.** H200 50/50, RTX 15/15, controller 6b2ac7d7. No new timeouts or errors. DeepSWE Pi
migration complete for every existing quant: inkling-iq1 111/113 scored (publish with the 4 remaining AtomicChat Muse rows
in pimig12 once their mag-deepswe-pi jobs finish). First GPU extra attempt launched (rep2-deepswe-pi muse15-q8-1, 21:23).
20:35: TB 4.1 board republished (Space 0cce8c34, 57 rows); new 24h timeouts tb41-pv2 qwen4-q4 / qwen4-q8 (9 and 2 tasks
without a 2nd attempt; averaged over attempt 1, as earlier 2nd-attempt timeouts) and tb41-pv q38fn-q2 (attempt 1 already
complete via reruns). NemoChonk Max: Q4 20.0 (48/50) vs High 9.0; Q8 38/50 scored, reruns running.

**Check 2026-12-23 00:38 UTC.** H200 50/50, RTX 15/15. No new timeouts. mag-deepswe-pi muse15ac-iq3srco-1 used its 3 tries:
try 1 uploaded its archive then hit a Hub 429; tries 2-3 reran all 29 tasks and failed on "Refusing to overwrite" the
archive (results complete). Fix 9724352: upload.py adds a relaunch's archive under a timestamped name. AtomicChat DeepSWE:
iq3srco 65/113 (111 scored, index ~66.8 -> added to phase 8, f7c0e9f), iq2xxsrm 50/113 (112 scored, ~56.2); iq3xxs (102
scored) and iq2xxs (1 job each) still running. pimig12 helper: inkling-iq1, muse15ac-iq3srco, muse15ac-iq2xxsrm. TB 4.1 board
republished (Space dceba342, 57 rows). NemoChonk Q8 Max stuck at 46/50 after its reruns: 2 sandbox deaths + 1 model-server
error -> tb41-pv-nemo-q8-max-fix (a2317be, tb41-pv-fix now covers _NEMO_MAX); retro-console-soc hit the 8h agent limit
(counts as a fail). Controller 6b2b1bf81ba84414f28b994f (specs at a2317be).
pimig12 on the Space (d26182e1 results + notes, 40a4572d tb21, 9281ede3 index; 109 DeepSWE rows): inkling-iq1 terminus-2
17 -> Pi 24/113 (index 34.45, #58, official); muse15ac-iq3srco Pi 65/113 (66.80, #11); muse15ac-iq2xxsrm Pi 50/113 (56.20,
#43). iq3srco-1 uses its third try only (traces filtered by job window, viz/collect_pigpu_tr2.py). Left: muse15ac-iq3xxs, -iq2xxs.

**Check 2026-12-23 03:38 UTC.** H200 50/50, RTX 14-15/15. No new timeouts. mag-deepswe-pi muse15ac-iq3xxs-3 used its 3 tries
(third launched 22:33, before the 9724352 archive fix; results complete). AtomicChat DeepSWE complete: iq3xxs 60/113 (113
scored, index ~61.8 -> phase 8, 6e09686), iq2xxs 0/113 (112 scored; loops) -> pimig13 helper. Phase 8: 23 rep jobs done, 10
running. TB 4.1 board republished (Space bf3861fe, 58 rows); NemoChonk Q4 Max 21.0 (48/50, attempt 2 running) vs High 8.0;
Q8 Max 46/50 (pv-fix rerun + attempt 2 running) vs High 19.0. Controller 6b2b449a1ba84414f28bdab1 (specs at 6e09686).
pimig13 on the Space (7650c3d9 results + notes, aed4f344 tb21, c6d1f2e7 index; 111 DeepSWE rows, index 61 official + 3
provisional): muse15ac-iq3xxs Pi 60/113 (index 61.80, #17); muse15ac-iq2xxs Pi 0/113 (5.10, last): DeepSWE traces show 15/29
trials end on llama.cpp "does not match the expected peg-native format" and 10/29 loop one tool call hundreds of times (439
steps/trial vs 89 for IQ2_XXS_RM); noted on the page as broken in our llama.cpp setup. Every existing quant now has a Pi
DeepSWE score; the index is complete for all quants with TB 2.1.

**Check 2026-12-23 06:38 UTC.** H200 50/50, RTX 14-15/15 (15 live by our status). No new timeouts or errors. Phase 8: 30 rep
jobs done, 10 running, 237 pending. TB 4.1 board republished (Space 8e9371e3): 8 Muse mag/ac rows at 19-41/50 scored;
NemoChonk Q8 Max 46/50 (pv-fix rerun and attempt 2 running), Q4 Max 21.0 (attempt 2 running). Controller 6b2b449a unchanged.

**2026-12-23 ~07:30 UTC: Space model requests queued (user: "queue those four on DeepSWE and TB 2.1", plus the two
ISTA-DASLab repos).** Suites n3-tb21-pi and n3-deepswe-pi (a441d8f, 00112b1), DeepSWE-113 + TB 2.1 only, Pi, not
priority; submitted after the TB 4.1 suites and before the phase-8 rep suites. 11 rows: unsloth Muse UD-Q5_K_M and
UD-Q5_K_XL (#7, #11), netprojects Muse LayerFit-Q5_K_M (#29), ISTA GSQ-RCO Muse IQ3_S / IQ3_XXS / IQ2_S / IQ2_XS (#3; RTX),
ISTA GSQ-RCO DeepSeek-V4.1-Flash IQ2_XXS / IQ1_M / IQ1_S (h200x2; Engram file via the new GGUF_PLE -> --ple, checked in
llama.cpp b13119), and NemoChonk native MXFP4 (#27) on vLLM from the model's fork (VLLM_GIT_REPO, precompiled kernels;
mistral tokenizer/config/load format, mistral reasoning and tool parsers, MTP 3, effort high, card sampling; H200).
NemoChonk MXFP4 and the ISTA DeepSeek rows use new serving paths: watch their first jobs. LoyalAI/Loyal-Puli-30B not
queued (its license bars integration with Claude Code in automated workflows; see chat). Controller 6b2b834e1ba84414f28c2e5a.

**Check 2026-12-23 09:38 UTC.** H200 49-50/50, RTX 15/15. New timeouts: tb41-pv2 q38fn-iq1 and tcap-q8 (second attempts;
not rerun). TB 4.1 board republished (Space 265030be): NemoChonk Q8 Max now 48/50 at 10.0 (High 19.0), Q4 Max 21.0 (High
8.0), both second attempts still running; 8 Muse mag/ac rows at 23-45/50. Phase 8: 35 rep jobs done, 8 running.
nemo-mxfp4 failed its first 5 tries: the fork reads the checkpoint's safetensors headers from a local path only ->
VLLM_DOWNLOAD=1 (62f97dc) and its own suites n3nemo-tb21-pi / n3nemo-deepswe-pi (fresh tries). Smoke job 6b2b9844 (3 TB 2.1
tasks): fork install 42s, download 30s, weights + MTP load and KV cache fine (~4 min to healthy); its trials hit a 404 from
the jobs proxy because the smoke launch left out the exposed port (the controller passes it), so tool calls are not yet
verified: check the first n3nemo jobs. Controller 6b2b9cfcb24e6835cb615e3c.

**2026-12-23 ~11:00 UTC: why NemoChonk Q8 Max (10.0) scores below Q8 High (19.0) on TB 4.1** (user asked; scripts in
<scratchpad>/nemomax). Attempt 1 only, per task as the board counts it: Q8 High 9/49 solved, Q8 Max 5/48, Q4 High 5/49,
Q4 Max 10/48. Q8: 5 tasks only High solved, 1 only Max (exact McNemar p=0.22); Q4 the other way, 1 vs 6 (p=0.12): neither gap
is statistically solid. Mechanism: Max generates more (median 581k output tokens per trial on Q8 Max vs 393k Q8 High) at
the same ~30 tok/s per slot (llama.cpp, 4 slots per H200: 1.7-2.1k output tokens per agent-minute on every row), so it hits
the 8h agent limit more: 22 of 36 counted trials with archives on Q8 Max ended in AgentTimeoutError (median agent time 480
min = the limit), vs 13/31 Q8 High, 14/30 Q4 High, 13/32 Q4 Max. 3 of the 5 tasks Q8 Max lost were timeouts mid-work (e.g.
atrx-vep-crispr: 875 turns, 919k tokens). The first runs killed by the 24h job limit have no archives (12-19 tasks per row
unchecked). Attempt 2 is 5-16 tasks in. Our TB 4.1 scores for slow-serving rows are partly a serving-speed measure; this
also bears on the gap to Artificial Analysis' 32.8 (vLLM MXFP4 with MTP). Proposed to the user: TB 4.1 at Max for nemo-mxfp4.
User approved (~11:15): TB 4.1 at Max for NemoChonk MXFP4 on vLLM, suite n3nemo-tb41-pi (fc9ff66), job
n3nemo-tb41-pi-nemo-mxfp4-max, one attempt, H200, 24h. When it finishes: add it to the TB 4.1 board (build_tb_json.py) and
compare with the llama.cpp Max rows and Artificial Analysis' 32.8 (timeouts, tokens/min). nemo-mxfp4 on vLLM verified:
n3nemo-tb21-pi trials make real tool calls, 11/12 TB 2.1 tasks solved so far. Controller 6b2baaddb24e6835cb616cd2.

**2026-12-23 12:17 UTC: second controller from another session** (session "Index versus memory plot reset button", user-requested):
HF job 6b2bbb2ab24e6835cb618896, suites peg-deepswe-pi + peg-tb21-pi, 11 jobs (10 RTX, 1 H200), same caps, recounts before
each launch. They rerun Muse 1.5 trials that Pi ended on llama-server's "does not match the expected peg-native format"
(1-12 counted DeepSWE trials on 8 Muse rows besides AtomicChat IQ2_XXS), with the Pi fix (continue the session) in PR #46
(claude/pi-parser-error-retry, 66c7b72, based on this branch). Results: peg-deepswe-pi-<row>-fix / peg-tb21-pi-<row>-fix,
meant to replace those tasks' trials (list: harbor_hf/benchmarks/unparsed_reply_trials.json). Our pending rep2/rep3/n3 specs
run without the fix unless rebuilt after merging #46: asked the user.

**Check 2026-12-23 12:38 UTC.** H200 49/50, RTX 15/15 (main controller 6b2baadd; the second, peg-reruns controller 6b2bbb2a:
1 live, 10 pending, sees the same totals). TB 4.1: 81 jobs completed, 34 live, 65 timeout (5 new, all tb41-pv2 second attempts:
ablit-q2, quasar-iq3s, quasar-q2kxl, quasar-q8, unbound-q4km; not rerun). No new errors. Board republished (Space 4ba76dd2):
8 Magnitude/AtomicChat Muse rows at 24-48/50; NemoChonk Q8 High now 18.0 (attempt 2 at 18 tasks). n3: 17 live, 48 pending.
Phase 8: 39 completed, 5 live, 233 pending. Waiting on the user re merging PR #46 (peg fix) and rebuilding pending specs.
12:58: PR #46 merged into this branch (1f7aa46, by the user via the other session). Pi now continues after "peg-native
format" errors (PI_UNPARSED_RETRIES=5; not yet seen in a real job). Do NOT add peg-deepswe-pi / peg-tb21-pi to our controller
(the other session's controller 6b2bbb2a runs them). When they finish, DeepSWE board collection must read
peg-deepswe-pi-<row>-fix last, replacing those tasks' earlier trials (harbor_hf/benchmarks/unparsed_reply_trials.json).
Our pending rep2/rep3/n3 specs predate the fix; rebuilding them still awaits the user's answer.
13:20: user approved rebuilding with the PR #46 fix. Specs rebuilt at c4b6b02 (all pending/new launches use the Pi fix).
The submit then failed with "request entity too large" (code archive 206 KB + specs 30 KB + a separate 20 KB copy of
gpu_queue.py hit Jobs' ~256 KiB limit) after the old controller was cancelled; fixed in 89b3d50 (the controller extracts
scripts/gpu_queue.py from the specs' code archive) and resubmitted ~10 min later: controller 6b2bc94fb24e6835cb619abf,
launching normally (H200 49/50, RTX 15/15).
Pre-fix vs post-fix (PR #46): every job launched by controllers up to 6b2baadd (i.e. before 2026-12-23 13:16 UTC) ran
WITHOUT the Pi parser fix: all rep2/rep3 jobs completed or live at 13:16 (39 completed + 5 live), the n3 jobs live at 13:16
(17), and all TB 4.1 jobs. Jobs launched by 6b2bc94f (specs at c4b6b02) have it. GIT_REF in each results/<run>.json tells
which. Another session also runs suites ac2-deepswe-pi / ac2-tb21-pi (AtomicChat Muse GSQ-RCO IQ2_XXS_S, row key
muse15ac-gsqiq2xxss, branch claude/muse-atomicchat-gsq-rco @dad20e7) on its own controller: keep them out of ours; it says
build_tb_json.py does not list ac2-tb21-pi yet. Space index.html: AtomicChat IQ2_XXS is drawn as a "broken quant"
(const BROKEN), so re-download index.html before editing it.

**2026-12-23 ~15:00 UTC: defer low rows (user).** "Any model that scores lower than 5% on a given benchmark should get its
second and third attempts pushed to the end of the queue" (example: AtomicChat Uncensored IQ2_XXS, 0 after 26/50 TB 4.1).
Rule: attempt-1 mean over the tasks it scored < 5% (build_tb_json.py <board>_r1_mean). harbor_hf/benchmarks/deferred_low.json
lists them per benchmark; gpu_queue specs of those rows on that benchmark get defer=True and launch only when no other spec
waits for the same GPU kind (c6c4a34). Applies now to 30 TB 4.1 rows (Qwen4 QUASAR/GSQ/Swift/ThinkingCap/Unbound/NVFP4/EXL3/
FP8 API/IQ1, Qwen3.8 super-adapter, Qwen3.8-Flash-Next Q4, Inkling 2 Mini x5, Flint x4, muse15ac-iq2xxs); no DeepSWE or TB 2.1
row with pending attempts is under 5% (rep rows are the top 20; n3 first attempts are at 78-95% on TB 2.1).
Cancelled our 7 running jobs of those rows: mag-tb41-pi-muse15ac-iq2xxs (first attempt, 0/25; its 25 unscored tasks are a
deferred tb41-res-muse15ac-iq2xxs-fix-1..3) and the tb41-pv2 second attempts of muse15ac-iq2xxs, qwen4-iq1, inkling-iq1,
quasar-iq1s, sa27-q4km, sa27-q8 (16-22h in; their finished tasks count; the rest keep attempt 1 only, as after a timeout).
A cancelled deferred spec ends (state "canceled") instead of rerunning every task. The old controller relaunched the six
second attempts once (14:41) before its cancel took effect; cancelled again, and the sa27-q4km/q8 results the relaunch
overwrote were restored as results/tb41-pv2-sa27-{q4km,q8}-seg1.json (dataset commit 47d5c59a). Controller swaps: 6b2bc94f
-> 6b2bde54 (crashed: extracted only gpu_queue.py, which now reads deferred_low.json; fixed c65478e) -> 6b2be02fb24e6835cb61bd3d.
Freed GPUs went to the n3 DeepSeek GSQ jobs. When a first attempt finishes under 5% (TB 4.1 r1_mean, or a DeepSWE/TB 2.1 row
with later attempts queued), add it to deferred_low.json, commit, rebuild.
~13:45: Meta's official NVFP4 (meta-models/Muse-Glimmer-1.5-30B-NVFP4, user after launch feedback) queued with priority:
suites metanv-deepswe-pi (4 jobs, ROW_TASKS = all 113 tasks for row muse15meta-nvfp4) and metanv-tb21-pi, Pi, vLLM from
vllm-project/vllm PR #75696 head ae66c5e (Muse support, muse_glimmer tool/reasoning parsers; not upstream yet) on the
nightly-5abeebdb image and kernels, one RTX PRO 6000 each, 4 at a time. To make room, muse15ac-iq3xxs left the extra
attempts (_REP): its 10 pending rep2/rep3 jobs are dropped. Controller 6b2bc94f was replaced by 6b2bd32b1ba84414f28c8c7c,
built from 6b2bc94f's own pending specs (same queue labels, so nothing relaunches; code archive moved to ab130dd, which
only adds queue entries and serve_vllm.sh fetching a VLLM_GIT_REF that is on no branch) with metanv-* first.
Not done yet: the Space has no row for muse15meta-nvfp4 (add it to the DeepSWE and TB 2.1 collection once it scores).

**2026-12-23 15:38 UTC: one controller for our queue (user).** A third session (branch claude/muse-meta-nvfp4-queue) had
replaced 6b2bc94f with its own controller 6b2bd32b at 13:56 (our suites + metanv-*, specs at ab130dd: Pi fix, no deferral);
it, not 6b2bc94f, relaunched the six deferred tb41-pv2 keys at 14:41, and it ran alongside our 6b2be02f. User: merge it and
keep one controller. Merged (799c676: metanv-deepswe-pi / metanv-tb21-pi for Meta's Muse Glimmer 1.5 NVFP4 on vLLM PR #75696,
priority, first in the submit list, ROW_TASKS <scratchpad>/row_tasks_metanv.json; muse15ac-iq3xxs off _REP), cancelled
6b2bd32b, rebuilt everything at 799c676 and replaced 6b2be02f with 6b2bea7cb24e6835cb61cebd (first launch: metanv DeepSWE
part 2). Only other controller now: the "Index versus memory plot" session's 6b2be735 (peg-* and ac2-* suites).
Deferral status (corrects the 15:00 note): of the 78 deferred specs only 3 were still pending (tb41-res-fix muse15ac-iq2xxs
1..3); the rest had completed (37), timed out at 24h (31) or were cancelled by us (7), so the low rows' remaining TB 4.1 work
was mostly already done or partial. Space: add a muse15meta-nvfp4 row to the DeepSWE and TB 2.1 boards once it scores.
Check 15:38 (fired during the controller swap): H200 49/50, RTX 14-15/15. TB 4.1 jobs: 81 completed, 21 live, 3 pending
(deferred iq2xxs gap fill), 71 timeout, 7 canceled; no new errors; new 24h timeouts are tb41-pv2 second attempts (dsf-q2kxl,
muse15-q4, inkling-q2/q4/q8, quasar-iq2s), not rerun. No new row under 5% (Magnitude/AtomicChat Muse first attempts at
5.6-21.6 over 32-46 tasks; IQ2_XXS_RM 5.6 and Magnitude IQ2_XXS 6.2 are close: recheck next time). Board republished.
metanv: 2 live, 3 pending. n3: 5 completed, 15 live, 45 pending. Phase 8: 40 completed, 18 live, 209 pending.

**2026-12-23 16:10 UTC: deferral rule widened (user).** The user flagged qwen4-piad-q8 and muse15ac-iq2xxsrm, whose TB 4.1
second attempts were at 0 (first attempts 8.2% and 5.6%, so the first-attempt rule missed them). Rule now: a row is also
deferred when a RUNNING attempt sits under 5% after 25+ scored tasks (job log PROGRESS mean; <scratchpad>/low/scan.py lists
them). Scan found a third: qwen4-q2 (second attempt 2.6% after 39; first 6.0%). Added all three to deferred_low.json
(65173d3, b92d429), rebuilt, controller 6b2bea7c -> 6b2bf0081ba84414f28cb530, then cancelled their tb41-pv2 jobs (piad 0/39,
iq2xxsrm 0/30, q2 1/39); they ended (not relaunched); freed H200s went to n3 dsfgsq-iq1s and rep2 tcap-fp8. Their finished
second-attempt tasks count; the rest keep attempt 1. muse15ac-iq2xxsrm's first attempt (5.6% at 36/50) keeps running.
16:40: user asked whether qwen4-piad-q8 8.2% -> 0/39 on its second attempt points to a bug. No: (1) over the 62 TB 4.1 rows
with both attempts, on common tasks attempt 1 averages 9.2% and attempt 2 9.7% (<scratchpad>/low/r1r2.py, r1r2.txt), with
drops and rises of similar size (QUASAR Q8 2.4 -> 12.2, Flash-Next Q4 4.5 -> 15.9); (2) piad's two jobs differ only in
GIT_REF (bee525b -> 29c0cad: server-error trials now raise instead of scoring 0; GGUF revision pinning), same flavor and
settings; the GGUF repo's weights are unchanged since 12-18; (3) attempt-2 trials behave like attempt 1 (median 64 vs 68
assistant turns, 68 vs 73 tool results, no error turns, no empty trials); (4) on the 38 tasks both reached, attempt 1
solved 2 (shadow-relay, wal-recovery-ordering); 0/38 at a ~5% rate has probability ~0.13. Same pattern for qwen4-q2
(2 vs 1 of 39) and muse15ac-iq2xxsrm (2 vs 0 of 30).

**Check 2026-12-23 18:38 UTC.** H200 47 -> 50/50 (3 jobs ended at 18:40 and the controller refilled them within seconds; user
had seen 47), RTX 15/15. One controller for our queue (6b2bf008) plus the other session's 6b2be735. Low-row scan: no running
job under 5% after 25+ tasks (IQ2_XXS_RM first attempt at exactly 5.0 after 40, Magnitude IQ2_XXS 5.7 after 35: watch).
New 24h timeouts: mag-tb41-pi muse15mag-iq3xxs (FIRST attempt, 46/50 scored: 4 tasks rs-archive-clone, uefi-bootkit,
vpp-loss-divergence, wdm-design added to tb41_res_fix.json -> tb41-res-muse15mag-iq3xxs-fix, rebuilt), and second attempts
muse15mag-iq2xxs, muse15mag-iq3xxs, nemo-q4, nemo-q8 (not rerun). No new errors. TB 4.1 board republished. Muse first attempts:
Uncensored Q4_K_M 21.6 (37/50), Q8_0 17.0 (47), IQ3_XXS 15.6 (45), Magnitude IQ3_XXS 13.0 (46, done), IQ3_S_RCO 10.6 (47).
metanv: 1 completed, 2 live, 2 pending. n3: 11 completed, 12 live, 42 pending. Phase 8: 41 completed, 23 live, 203 pending.

**2026-12-23 ~19:30-21:20: LFM3-1.7B and Neutrino-2 (user request, priority).** Suites lfm3-tb21-pi / lfm3-deepswe-pi
(ROW_TASKS <scratchpad>/row_tasks_lfm3.json, all 113), first in the controller's list. Rows: lfm3-q80, lfm3-q4km, lfm3-qadq40,
lfm3-bf16 (H200) and lfm3-nvfp4 (RTX PRO 6000) from LiquidAI/LFM3-1.7B-GGUF on llama.cpp b13119, each with the
LiquidAI/LFM3-1.7B-DFlash2-GGUF Q8_0 drafter (GGUF_DRAFT_REPO, --spec-type draft-dflash2 --spec-draft-n-max 15) and the card's
sampling (temp 0.1, top-k 50, repeat penalty 1.1); neutrino2 = FermionResearch/Neutrino-2 on `fermion serve`
(fermion-research 0.3.16, scripts/serve_fermion.sh, vLLM nightly image, RTX PRO 6000, 131K ctx, effort high, stuck detector
off, max-new-ceiling 32768). Licences: LFM 1.0 (commercial use above US$10M revenue not licensed; this is evaluation) and
Fermion Community 1.1 (evaluation by any organisation for 30 days, publishing benchmark results allowed; publications must name
Neutrino-2 and Fermion Research). Smoke tests on l40sx1 never got hardware and were cancelled; the first real jobs are the test.
Controller 6b2c3953b24e6835cb623e99 (21:12), first launch lfm3-tb21-pi__lfm3-nvfp4 at 21:21.

**Check 2026-12-23 21:38 UTC.** Our controller 6b2c3953 was CANCELLED ~21:28 by another session, which started a
"consolidated" controller 6b2c3ce71ba84414f28d1808 (queue-suites=consolidated; SOURCES = our 6b2c3953, the peg/ac2 controller
6b2be735 and an ora-puli controller 6b2c399f). It carries all our pending specs (lfm3 first) plus ora-puli-tb21-pi /
ora-puli-deepswe-pi = VLLM_MODEL=LoyalAI/Loyal-Puli-30B, which the user said is NOT to be run (licence). Asked the user; until
they answer: no rebuild_submit.sh (it would add a second controller over the same specs). Real GPU use 50/50 H200, 15/15 RTX
(its log sometimes prints RTX 16-21/15; the job list shows 15, plus a non-queue farm-look job at times).
New serving paths work: lfm3-nvfp4 (DFlash2 drafts, trials scoring) and neutrino2 (fermion serve healthy, BF16, 131K, Pi started).
Pending (blocked on the controller question): muse15ac-iq2xxsrm first attempt now 4.88% after 41 tasks -> qualifies for deferral
of its TB 4.1 attempts; first-attempt 24h timeouts mag-tb41-pi muse15ac-q4km, muse15ac-q8, muse15mag-iq2xxs need their unscored
tasks in tb41_res_fix.json + rebuild. Other new timeouts (second attempts, not rerun): nemo-q4-max, nemo-q8-max, pv2 muse15ac-iq3srco,
-iq3xxs, -q4km. low/scan.py fixed for PROGRESS lines without a mean.

**2026-12-23 ~22:00 (user).** (1) LFM3 rows at N_CONCURRENT=8 (fee9e2f). (2) DeepSWE rows not yet started split into jobs
of <=15 tasks (FINE_ROWS=<scratchpad>/fine_rows.json, FINE_PART 15; 47 rows: lfm3 x5, n3 x8, rep2 x9, rep3 x25) to shorten
each job's straggler tail. (3) STANDING RULE: at each check, inspect the traces of runs scoring 0 or very low (empty replies,
failed or unparsed tool calls, server errors, a broken task setup); cancel runs whose eval is broken (a bug, not the model)
and fix or report it, so GPUs only run models that work. Slot use at 21:55: 141/216 = 65% (sandbox waits, stragglers).
LFM3 0/12 on TB 2.1 checked: traces are coherent (reasoning, valid tool calls, finished answers): real weakness, not a bug.
TB 4.1 first-attempt timeouts added to tb41_res_fix.json: muse15ac-iq3srco 3, muse15ac-q4km 13, muse15mag-iq2xxs 14 tasks.
22:35: queue swapped: our suites rebuilt (LFM3 at 8, FINE_ROWS splits, tb41-res-fix gaps) into dry-run source controller
6b2c4b69b24e6835cb625c76 (<scratchpad>/submit_dry.py), consolidated controller 6b2c3ce7 cancelled, new consolidated controller
6b2c4c86b24e6835cb625f68 from `consolidate_queue.py recover 6b2be735 6b2c4b69 6b2c399f` (522 specs; READY, sources retired).
The user approved the other session running Loyal-Puli-30B (21:45).

**2026-12-24 00:38 check.** Neutrino-2 CANCELLED (broken eval): 14/18 TB 2.1 trials ended in Pi's "Body Timeout Error"
(fermion serve sends no bytes for >5 min while thinking at effort high, 4 requests per RTX). Row taken off the queue (96ae6a4),
jobs 6b2c3dfc / 6b2c5aed cancelled. Fix options: stream from fermion serve, raise Pi's body timeout, effort medium, or fewer
requests per GPU. LFM3 traces checked on TB 2.1 and DeepSWE: works (valid tools, edits, summaries), scores ~0: kept.
Consolidated controller now 6b2c6d841ba84414f28d7751 (sources 6b2be735, our dry 6b2c6cb6, 6b2c399f; 500 specs).
RTX at 43/15 at 00:40: ~31 GPUs are non-queue jobs labelled project=farm (not ours); our RTX use 12. Busy slots 135/260 = 52%.
New timeouts: mag-tb41-pi muse15ac-iq2xxsrm (first TB 4.1 attempt, a deferred <5% row: no gap rerun added) and -iq3srco (gaps queued).

**01:30.** Other session flagged 3 Neutrino-2 DeepSWE jobs launched by the old controller just before the swap: cancelled
(6b2c6c26, 6b2c6c6d..74fd, 6b2c6c6d..74ff). Peg reruns finished; folded into the boards (helper, scripts in <scratchpad>/peg):
54 DeepSWE + 8 TB 2.1 task trials replaced by their peg-*-fix reruns (30 + 5 fail->pass), 8 Muse rows. Space commits:
DeepSWE results.json 190360b6, tb21.json fb27a801, index.json cad583fe. E.g. AtomicChat IQ2_XXS_RM index 56.2 -> 61.45
(#44 -> #20), Uncensored Q4_K_M 68.75 -> 70.05, Unsloth NVFP4 70.25 -> 70.7. Cost/GPU-hours columns still exclude the reruns.
index.html notes don't mention the reruns yet.

**2026-12-24 03:38 check.** One controller (6b2c6d84). H200 49-50/50 (all queue). RTX: queue 15 + project=farm 17 = 32/15;
the controller only launches RTX when the namespace total is <=15, the farm bursts push it over (not ours, not touched).
Busy slots 116/328 = 35% over 62 jobs: 24 LFM3 DeepSWE jobs on H200 average 13% (8 slots each, trials sit in the verifier /
sandbox phase, Harbor logs "maximum time in concurrency queue reached"; the 1.7B model finishes its turns fast). LFM3 has no
pending specs left (16 done, 25 live), so this ends as they finish. Queue: 379 completed, 50 live, 390 pending; no new
timeouts or errors. Other session's ora-puli DeepSWE jobs fail in ~1 min ("Checksum failed for README.md" in
/models/puli/unpack.py) and get relaunched: told session_011AHARPkS63JexQshFTRLhG, not touched. No new broken evals; LOW:
lfm3-q4km TB 2.1 4.7% after 85 (first attempt, runs to the end). TB 4.1 board republished (d6fc3af9): Uncensored Q8_0 18.0,
IQ3_S_RCO 15.0, IQ3_XXS 12.0 (complete); Q4_K_M, Magnitude IQ3_XXS / IQ2_XXS still running.

**2026-12-24 06:38 check.** One controller (6b2c6d84). H200 49-50/50 (queue). RTX: queue 11 + project=farm 12 = 23/15 (farm not ours).
Busy slots 114/276 = 41% over 54 jobs; the 0% jobs checked are job tails (last tasks/uploads), healthy (n3 q5km/q5kxl 72%/71%).
No new timeouts/errors; no LOW running attempts. Queue: 422 completed, 46 live, 351 pending. LFM3 38 done, 3 live.
DONE: metanv (Meta Muse 1.5 NVFP4: DeepSWE parts 48.3/61.5/75/75, TB 2.1 78.6) and n3nemo nemo-mxfp4 (DeepSWE parts
75.9/74.1/67.9/66.7, TB 2.1 79.8, TB 4.1 Max 40.8 on 49/50 vs AA 32.8). Publishing both via a helper (pimig13 method), incl.
the nemomax comparison. Phase 8: rep2 73 done / 23 live / 73 pending; rep3 9 / 3 / 222.

**2026-12-24 ~07:00: NemoChonk MXFP4 and Meta's Muse NVFP4 on the boards (helper, scripts in <scratchpad>/mn).** Space commits:
TB 2.1 + 4.1 67fc718b (both rows added; MXFP4 Max on TB 4.1), DeepSWE results.json + notes 1fe04335, tb21 relinked e45300e0,
index 3bd5df19. nemo-mxfp4 (vLLM, high): DeepSWE 79/113 = 69.9 (111 scored: a verifier time-out and a sandbox error; 9.5
H200-hours, $0.42/task), TB 2.1 79.5, index 74.70 (#6, official); TB 4.1 Max 40.0 (49/50, 1 attempt). muse15meta-nvfp4:
TB 2.1 78.4 published (no index yet); its DeepSWE is NOT published: part 1 (launched by the 6b2bd32b controller at ab130dd)
used a different task split from parts 2-4 (our 6b2bea7c at 799c676), so 23 tasks ran twice and 23 never ran (88/113 scored,
62 passed; 62/88 = 70.5%). The 23 + the 2 errored tasks: <scratchpad>/mn/metanv_missing_tasks.json; needs a fix job
(e.g. metanv-deepswe-pi-muse15meta-nvfp4-fix with FIX_TASKS) before its DeepSWE row and index.
TB 4.1 Max, attempt 1 as the board counts it (archives; nemomax method): MXFP4 vLLM Max 20/49 solved, 1 AgentTimeoutError
of 49, median agent time 25 min, median 207k output tokens/trial, ~4.1k output tokens per agent-minute; llama.cpp rows
1.5-1.7k/agent-min with 13-22 time-outs per 30-36 archived trials (Q8 Max 22/36, median agent time 480 min = the limit).
07:20: helper published NemoChonk MXFP4 (vLLM, high): DeepSWE 79/113 69.9, TB 2.1 79.5, TB 4.1 Max 40.0 (vs AA 32.8; llama.cpp
Max rows 21.0/11.0: MXFP4 ~2.5x output tok per agent-min, 1/49 agent timeouts vs 13-22), index 74.70 #6 (Space 67fc718b,
1fe04335, e45300e0, 3bd5df19). Meta Muse NVFP4: TB 2.1 78.4 published; DeepSWE held: parts from two controllers with
different splits left 23 tasks unrun (+2 errored), 88/113 scored. New suite metanv-deepswe-pi-fix (d2533cd; FIX_TASKS
<scratchpad>/mn/metanv_missing_tasks.json, 2 RTX jobs) -> then publish the DeepSWE row + index (helper notes in <scratchpad>/mn).
Controller swapped: consolidated 6b2cc73c1ba84414f28df319 (sources 6b2be735, our dry 6b2cc668b24e6835cb6333f3, 6b2c399f; 420 specs).

**2026-12-24 08:35 (user): "Yes to both ... no need to wait for me, I want you to run autonomously."** (1) The unfinished
tasks of the TB 4.1 second attempts cancelled by the low-row deferral rerun at the end: suite tb41-pv2-rest (23da3f7,
FIX_TASKS <scratchpad>/tb41_pv2_rest.json: qwen4-q2 11, sa27-q8 17, sa27-q4km 16, qwen4-iq1 17, quasar-iq1s 16, inkling-iq1 32,
qwen4-piad-q8 11, muse15ac-iq2xxsrm 18; 15 deferred jobs), read as attempt 2 by build_tb_json.py (<r2>-fix[-n]).
(2) The 3 pending muse15ac-iq2xxs gap-fill jobs dropped (removed from tb41_res_fix.json; its cancelled second attempt not rerun
either). Controller now 6b2cd889b24e6835cb636061 (sources 6b2be735, our dry 6b2cd7b9b24e6835cb635d35, 6b2c399f).
From now on: act without waiting for the user; report what was done.
08:35 (from the "Index versus memory plot" session): ac2 row muse15ac-gsqiq2xxss (AtomicChat Muse GSQ-RCO IQ2_XXS_S):
DeepSWE complete 40/113 (35.4%, runs ac2-deepswe-pi-muse15ac-gsqiq2xxss-1..4); TB 2.1 88 finished, 0.540, job still running
(ac2-tb21-pi-muse15ac-gsqiq2xxss). TODO when it ends: add suite ac2-tb21-pi + prefix to build_tb_json.py, publish the row
(DeepSWE + TB 2.1 + index) like the mn helper. RTX: farm jobs still counted toward the 15 cap (conservative; the other session
asked the user; no change unless the user says so).
08:40 (user): "farm jobs don't count toward our cap". gpu_queue counts_toward_caps() skips project=farm jobs (repo 2a7a532;
the consolidated controller's own copy <scratchpad>/cons/gpu_queue.py patched the same way, backup .pre-farm). Controller
restarted from the same sources: 6b2cd9bb1ba84414f28e203b (sources 6b2be735, 6b2cd7b9, 6b2c399f). RTX went 5 -> 15/15 ours
in one cycle (+40 farm, not counted). H200 50/50.
~09:00 (user): "Once evals have finished during a scheduled check, you should update the leaderboard." LFM3 (5 quants) had
finished but was not published; publishing now via helper (all 5 rows scored 111-112/113 DeepSWE, 0 passed). Standing rule
added to the scheduled check: first step of every check = find rows whose jobs all finished and publish them in that check.
~09:10 (user): "For first attempts, cancel them if they are under 5% at half." Rule: a row's FIRST attempt on a benchmark,
once >=50% of that benchmark's tasks are scored (summed over the row's parts, finished + running), with mean <5%: add the
row to deferred_low.json, do the queue change, then cancel its running/pending parts (a cancelled deferred spec ends). Its
board row shows the partial score (unscored tasks count 0) with a note. Trace inspection for 0-scoring runs still applies
(broken evals cancelled at any point). Check 09:05: no running job under 20% (lowest 25%); GPUs H200 50/50, RTX 15/15 ours.
~09:20: LFM3 published (helper; Space 9a135141 results, 2424ca8e tb21, a9546c0e index): BF16 idx 4.55 #66, QAD-Q4_0 4.00
#67, NVFP4 3.40 #68, Q4_K_M 2.25 #69; Q8_0 TB 2.1 84/88 (<85) -> suite lfm3-tb21-pi-fix (4 tasks, 1 H200, de07556).
Controller swapped to 6b2ce2bcb24e6835cb637844 (dry source 6b2ce1931ba84414f28e2fd9; farm exclusion kept). Space index.html:
Liquid AI logo + colour (c955409b), Mistral AI and Jundot logos/colours/names (31305dcb; they rendered as blank images).
~09:25 handoff from the archived "Index versus memory plot" session: its ac2-* suites (commit dad20e7) taken over here
(3fba3c8). ac2-tb21-pi-muse15ac-gsqiq2xxss (job 6b2c1c6c): all 88 trials finished (87 scored, mean 54.0) by 08:09, results
file final, 86 trace files (two uploads hit 504s); job still RUNNING (llama-server in_flight=1, final upload retries). If
still running at the 09:38 check, cancel it and publish the row. Space conventions to keep: BROKEN list near dsFrontier
(AtomicChat IQ2_XXS drawn hollow, off the frontier); "Last updated" badge reads "updated" = "YYYY-MM-DD HH:MM UTC" from
index/tb21/tb41.json; eval-jobs-monitor Runs table sorts by ETA.
~09:22 memory-plot session (user request): Loyal-Puli-30B DeepSWE requeued as suite puli-deepswe-pi (puli30b-1..4, H200, first upload ca1e3808fc, Apache 2.0) by ITS OWN small controller (branch claude/puli-30b-apache-revision, 3659c88, same caps + farm exclusion). Leave it running; don't add these keys to ours; never relaunch ora-puli-deepswe-pi__puli30b-* (later revision, No Anthropic License).
~09:30 memory-plot session (user request): Puli-30B TB 2.1 added (puli-tb21-pi, 1 H200) to its own controller, which replaces 6b2ce4f1 and now runs puli-tb21-pi + puli-deepswe-pi. Leave it running; never relaunch ora-puli-tb21-pi__puli30b.
~09:50 (user): queue AtomicChat/GLM-5.4-Uncensored-GSQ-RCO-GGUF IQ1_M (185 GB, released 12-23, GLM-5.4 License: fine
for evals) at the top of the queue. Suites glm-tb21-pi (1 job) + glm-deepswe-pi (4 jobs), h200x4, 4 slots, priority,
first in the submit list (60de7bf + fix). Needs llama.cpp with GLM Loop (PR #35707; not in b13119): build of
AtomicBot-ai/llama.cpp 2f8813f into private OpenEvals/llama-cpp-glm54-build, with a load/tool-call/262k probe
(<scratchpad>/glm54/probe). The probe job (a100x4, uncapped flavor) was held for the user's approval; the controller swap
adding the glm suites waits for the build to exist. netprojects Muse LayerFit-Q5_K_M: Space request #29, queued with the
user's 12-23 "queue those four" (n3 suites).
~10:15 helper: published muse15ac-gsqiq2xxss (AtomicChat Muse Uncensored GSQ-RCO IQ2_XXS_S) and muse15-q5km (unsloth Muse
1.5 UD-Q5_K_M, request #7). DeepSWE 40/113 = 35.4 ($0.62/task, 25.6 RTX-h) and 79/113 = 69.9 ($0.44/task, 18.2 RTX-h), both
113/113 scored; TB 2.1 53.4 (87/88) and 78.4 (88/88); index 44.40 (#55) and 74.15 (#7) of 72. Min. VRAM 12.6 / 23.2 GB.
build_tb_json.py: suites ac2-tb21-pi + n3-tb21-pi (SUITE_ROWS: only n3 rows already published, now muse15-q5km; add
others there as they are published), queue/ac2-tb21-pi.json (gpu_queue build; the job itself ran at dad20e7). Space:
bc07f687 (results + notes), 2330d29f (tb21; also LFM3 Q8_0 fix landed -> 11.4, GLM queued row), 538fa241 (index; LFM3 Q8_0
now in it too). Scripts <scratchpad>/acq.
~10:20 check + user requests. Published (helper, 1637161): AtomicChat Muse GSQ-RCO IQ2_XXS_S (DeepSWE 35.4, TB 2.1 53.4,
index 44.40 #55/72) and unsloth Muse UD-Q5_K_M (DeepSWE 69.9, TB 2.1 78.4, index 74.15 #7); LFM3 Q8_0 TB 2.1 fix landed (11.4).
Memory breakdown tooltip live (Space ca62fa86) and fixed for the 37 Muse-Glimmer-1.5-30B index/TB rows + LFM3 context
scaling (08299056). User: Space model requests: only ThinkingCap NVFP4 and GigaChat4 are worth running; the rest are off
the queue (68a0bd2: muse15-q5kxl, muse15np-lfq5km, muse15gsq-*, dsfgsq-*; 18 running jobs cancelled 10:17; their
finished data stays unpublished). New suites req-tb21-pi / req-deepswe-pi (5585169): tcap-nvfp4 (vLLM, RTX), giga4-q8,
giga4-q4km (llama.cpp PR #32767 build, RTX); queued together with glm-* at the next controller swap, once the builds
OpenEvals/llama-cpp-gigachat4-build and OpenEvals/llama-cpp-glm54-build exist (CPU build jobs; nvcc link needs
--allow-shlib-undefined without a driver). User: no GPUs beyond the 50 H200 + 15 RTX: the A100 GLM probe was cancelled
before it ran; no more off-cap GPU flavors. Controller now 6b2cf0db (consolidated, sources 6b2be735 / dry 6b2cefc3 /
6b2c399f), with cons/gpu_queue.py controllers() ignoring the memory-plot session's side Puli controller (label
queue-suites puli-tb21-pi_puli-deepswe-pi), which runs beside it by design.
~10:25 CORRECTION (user): only netprojects Muse LayerFit-Q5_K_M is off the queue. The other Space-request rows
(unsloth Muse UD-Q5_K_XL, ISTA-DASLab Muse GSQ-RCO IQ3_S/IQ3_XXS/IQ2_S/IQ2_XS, ISTA-DASLab DeepSeek GSQ-RCO
IQ2_XXS/IQ1_M/IQ1_S) stay: removed by mistake at 10:17 (11 running jobs cancelled: dsfgsq-iq1s-1..5,
dsfgsq-iq1m-6..8, dsfgsq-iq2xxs-4, muse15-q5kxl-7/-8), restored in 17d048d and requeued with a controller swap. Publish
them per STEP 1 when they finish.
~10:46 controller 6b2cf7c61ba84414f28e678b (sources 6b2be735 / our dry 6b2cf6c5678fdb80a24941e5 / 6b2c399f): the
restored n3 rows are queued again (46 n3-deepswe-pi specs pending). Since the PR 47/48/49 merge the code archive at HEAD
(227 KB) plus the queue exceeds Jobs' ~256 KiB request limit ("request entity too large"), so the spec files were
built at HEAD (rows) and then given the code archive + GIT_REF of 68a0bd2 (212 KB, same runtime code the controller ran):
<scratchpad>/code_old.b64 / code_old.ref, swapped in by a short script before submit_dry. Lasting fix needed: drop
publishing-only scripts (space_*.py, grade_results_json.py, harbor_hf/ties.py, ...) from launch_job.sh's archive, or
send fewer specs. Helper adding memory figures/breakdown for vLLM rows (NemoChonk MXFP4 etc.), user request ~10:40.
~11:12 controller 6b2cfdf3b24e6835cb63c2df (sources 6b2be735 / our dry 6b2cfcc0b24e6835cb63c0b3 / 6b2c399f): adds
glm-tb21-pi glm-deepswe-pi req-tb21-pi req-deepswe-pi (priority; builds OpenEvals/llama-cpp-glm54-build and
OpenEvals/llama-cpp-gigachat4-build uploaded by CPU jobs). GLM-5.4 had no GPU probe: its first jobs are the probe (watch
the logs). Submitting a dry source now needs ALLOW_DRY_SOURCE=1 with the worktree's gpu_queue.py submit checks patched
(PR 50 refuses submit while a controller runs) plus the 68a0bd2 code archive (request size). vLLM rows got memory
breakdowns (Space 4e7a0861; field vllm_mem; PR #58 keeps it across build_tb_json rebuilds, not merged yet).
12:38 check: GLM-5.4 IQ1_M TB 2.1 job 6b2d1035 runs (model loaded on h200x4, 4x262k, Pi trials going, ~14 tok/s per
request); ThinkingCap NVFP4 TB 2.1 77% after 13; GigaChat4 Q8_0/Q4_K_M scoring. No row under 5% at half, nothing broken,
nothing cancelled. H200 47/50 (3 held for the next h200x4 GLM job), RTX 15/15; busy slots 67% (new jobs warming up).
Published (Space 9e0d2844/6989722f/9e4973e7): Meta Muse Glimmer 1.5 NVFP4 vLLM DeepSWE 65.5 (113/113) -> index 71.95 #9;
rep2/rep3 updates: Muse Q8_0 74.95 #6, UD-Q4_K_XL 71.25 #10, NemoChonk UD-Q8_K_XL 66.9 #16, Swift FP8 58.85 #36.
Held the unranked-rows thread's rows (nemo-q4, api-qwen4, quasar-q2kxl) as live. TB 4.1: AtomicChat Q4_K_M 17.0 #13,
Magnitude IQ2_XXS 9.0 #26; Magnitude IQ3_XXS 47/50 attempt 1 (2 infra errors) and AtomicChat IQ2_XXS_RM 42/50 need
gap fills: add to tb41_res_fix.json at the next queue change (muse15ac-iq2xxs stays excluded). n3 rows: TB 2.1 done,
DeepSWE parts pending. Page: org logo colours on memory/time/cost/token plots, vLLM rows on memory plots, hollow API
dots, discrete-GPU wording (Space 2768ff4e/c2623e23/23e37280). Loyal-Puli trace diagnosis requested (helper running).
~13:36 GLM-5.4 IQ1_M OFF THE QUEUE (broken eval: too slow, not the model's level): TB 2.1 job 6b2d1035 ran ~11 tok/s per
request at 4 slots on h200x4; its first 3 trials hit the agent time limit, 4th passed (1/4), cancelled 13:36. Diagnosis
(helper): real CUDA build, no CPU fallback, KV ~100 GB fits; the model is heavy per token (~40B active, 28 of 78 layers
run twice) and llama.cpp layer split uses one GPU at a time; -sm tensor is disabled for GLM_LOOP in the fork; estimate
15-28 tok/s/request at best with 4 slots. Probe script (not launched): <scratchpad>/glm54/probe2/run.sh. Options for the
user: fewer slots, longer agent limits (comparability), patch the fork, or leave it off. Controller 6b2d1f701ba84414f28ec1b4
(dry source 6b2d1ea91ba84414f28ebede; glm suites not submitted; tb41-res-fix gains muse15ac-iq2xxsrm's 8 unscored tasks).
~14:11 GLM-5.4 API (zai-org/GLM-5.4 via Modal, PR #59 merged; apiglm-tb21-pi 1 job + apiglm-deepswe-pi 4 jobs, cpu-basic,
priority) launched by controller 6b2d27bfb24e6835cb642bb0 (dry source 6b2d26fdb24e6835cb642956). consolidate_queue.py's merge()
refused CPU (API) workers ("Unsupported worker"); <scratchpad>/cons/consolidate_queue.py now allows cpu-basic/cpu-upgrade
specs (repo copy still lacks it: needs a PR). PR #58 (vllm_mem in build_tb_json) merged at the user's OK. Loyal-Puli-1.5-30B
NOT queued: its licence (No Anthropic License v1.0, Section 11) forbids integrating it with Claude / Claude Code in an
automated workflow or using it to evaluate Anthropic products; this pipeline is Claude-driven. User informed; don't queue it.
~14:20 Cancelled the 4 glm-deepswe-pi h200x4 jobs (6b2d132e, 6b2d13c6, 6b2d1852, 6b2d1e23) launched 12:40-13:30 before GLM left the queue; none had a scored task. Missed at 13:36 (only the TB 2.1 job was cancelled): ~16 H200 for up to ~1.7 h.
~14:25 User: leave GLM-5.4 Uncensored IQ1_M (glm54ac-iq1m) off the queue for now; keep any results it already has (TB 2.1 job 6b2d1035: 1 of 4 scored tasks passed; DeepSWE jobs: none scored). Don't delete its traces/results; it stays unranked.

15:38 check (2026-12-24): PRs #60-#63 (codex refactors) reviewed and merged into main, main merged into the work branch
(983675d); #64 adds apiglm to DEEPSWE_ATTEMPT1. NemoChonk GGUF diagnosis: Unsloth's quants are lossless (MXFP4 experts
bit-identical, BF16 elsewhere); our nemochonk_tools.jinja dropped earlier reasoning (llama-server moves reasoning_content
into a `thinking` part the template ignored) -> 3.6x tokens, 27% agent timeouts on DeepSWE. Note on the rows (Space
d174bdc0). A/B: nemo-q8-tpl (GGUF's own template) on the 29 tasks of n3nemo-deepswe-pi-nemo-mxfp4-1 (MXFP4 22/29,
nemo-q8 15/28), suite nemotpl-deepswe-pi, PR #65; controller swapped 16:00: NEW CONTROLLER 6b2d41a5b24e6835cb647d9f
(sources 6b2be735 / our dry 6b2d3f9eb24e6835cb6478ce / 6b2c399f). User: check reasoning history (preserve_thinking=true
where templates take it) before evals: helper building an audit of all rows + a preflight (PR pending). Publish: no new
rows (all candidates still running); index/ties republished (Space d1393ddd) dropping two repeats whose jobs still run
(dsf-q2kxl rep2 -> 83.4 #1; qwen4-q8 61.35). ThinkingCap NVFP4 added to vllm_memory.py (0688d64). No low-score
cancellations. H200 50/50, RTX 15/15, busy slots 69%. GLM-5.4 API: TB 2.1 83/88 (~81%), DeepSWE parts 2-3 running.
User asked to queue Loyal-Puli-1.5-30B citing permission from Anthropic: NOT queued: the restriction is LoyalAI's licence
(NAL s.11), which only LoyalAI can waive. Nanbeige4.3-3B-GGUF (4 quants) being added at the top, Qwen3.8-27B
super-adapter rows to the end (helper, PR pending).

**2026-12-24 ~16:15 (user): Pi runs asked for xhigh ran at high.** Space discussion 12; fixed in PR #66 (25f985d). Rows
tcap-fp8, swift-fp8, api-qwen4-xhigh and tcap-nvfp4 are relabelled "high" (keys and run names unchanged); their pending rep3
jobs, built at 68a0bd2, also run at high, so they still count as repeats of the same rows. Real xhigh runs are new rows,
tcap-nvfp4-xhigh and tcap-fp8-xhigh, suites xh-tb21-pi and xh-deepswe-pi (priority; ROW_TASKS = all 113 per row). Build
xh-* only from a commit that has PR #66. The old terminus-2 DeepSWE rows did run at xhigh and keep that label.
16:35 (2026-12-24): merged PR #71 (reasoning-history preflight + check_template.py; audit: only nemo-q8/q4 and their -max
rows dropped earlier reasoning; no row ran without preserve_thinking), #72 (index test skips diagnostic suites), #73
(nemo-q4/q8 off rep2/rep3), #74 (Nanbeige4.3-3B: nanb-tb21-pi + nanb-deepswe-pi, priority; Q4_K_M/Q6_K on RTX, Q8_0/BF16
on H200; super-adapter sa27 rows last), #70 + main (Pi xhigh fix PR #66; Pi rows tcap-fp8/swift-fp8/api-qwen4-xhigh
relabelled high; Space 0a713659 with the methodology correction). NEW CONTROLLER 6b2d490c1ba84414f28f3dcb (sources
6b2be735 / our dry 6b2d484c1ba84414f28f3a09 / 6b2c399f). Cancelled the 15 running rep3-deepswe-pi nemo-q8/q4 jobs (broken
template). nemotpl A/B job 6b2d42f3b24e6835cb648216 running since 16:06. Nanbeige: 10 H200 jobs launched 16:34, RTX
parts pending. xh-tb21-pi / xh-deepswe-pi (real xhigh reruns, user-approved 16:15) NOT queued yet: they need the trimmed
code archive (helper, branch claude/trim-job-archive) so PR #66 reaches the jobs (swap_code.py ships 68a0bd2).
16:56 (2026-12-24): PR #75 (trimmed job archive, scripts/job_archive.txt; submit prints the request size) and #76
(nanb43-q6k to the end with the sa27 rows, user ~17:00) merged. NEW CONTROLLER 6b2d4e841ba84414f28f5559 (sources 6b2be735 /
our dry 6b2d4e63b24e6835cb64adb5 / 6b2c399f): first queue shipping current code (1bc8b0a; request ~211 KiB; no
swap_code.py). Every spec has REASONING_HISTORY_MODE=warn for the first rollout of the preflight (set by editing the
built queue/*.json: gpu_queue build doesn't take it from the environment); switch to fail once real jobs show correct
verdicts. xh-tb21-pi + xh-deepswe-pi (tcap-nvfp4-xhigh, tcap-fp8-xhigh; 10 jobs, priority) queued: check the first Pi
log shows thinkingLevel xhigh. Swift FP8 / API xhigh reruns: user "We can do those later". Loyal-Puli-1.5-30B: not
queued (NAL s.11 in every revision incl. the first, a3a0fa4d; its Apache LICENSE covers Meta's base model only).
Loyal-Puli-30B (1.0) was also under NAL since 2026-12-22 when we ran it (my licence check missed it); user: keep its
traces, don't publish.
17:30 (2026-12-24): user asked to review codex refactor PRs #67-#69: all correct, merged into main (#67 offline CI,
#69 hf_jobs split into hf_exec/hf_network/hf_flavors/dockerfile_replay/agent_install, #68 suite catalog moved to
scripts/queue_suites.py + spec building to scripts/queue_build.py; gpu_queue.py is controller-only; _REP is now
REPEAT_ROWS). main merged into the work branch via PR #77 (dc92294): 114 tests pass; specs of 12 suites identical apart
from GIT_REF/archive; archive 177,920 chars. New suites/rows now go in scripts/queue_suites.py. The submit checks for the
ALLOW_DRY_SOURCE worktree patch are unchanged in scripts/gpu_queue.py. The next queue rebuild ships the split hf_jobs code
to every new job: watch the first launches for sandbox errors.
17:29 (2026-12-24): Loyal Puli 1.5 30B QUEUED (user), replacing the "not queued" notes above: the user confirmed that Loyal AI
itself, not Anthropic, gave permission for this Claude-driven pipeline. Row puli15, suite puli15-tb21-pi (1 H200, priority,
after the other priority suites), PR #78, built at 29b2462 with REASONING_HISTORY_MODE=warn. puli15-deepswe-pi is NOT queued:
add it only once TB 2.1 solves something. NEW CONTROLLER 6b2d55fbb24e6835cb64cfba (replaces 6b2d4e84, same code, 383 specs;
sources 6b2be735 / 6b2d4e63b24e6835cb64adb5 / 6b2c399f / 6b2d55f0b24e6835cb64cf85). Keep the last source at the next swap.
17:29 (2026-12-24): another session swapped the controller at the user's request: NEW CONTROLLER 6b2d55fbb24e6835cb64cfba
(sources 6b2be735 / 6b2d4e63 / 6b2c399f / 6b2d55f0b24e6835cb64cf85). The last source holds puli15-tb21-pi__puli15 (Loyal
Puli 1.5, TB 2.1, 1 H200), from PR #78 (open, not merged by this session). That session says the user confirmed Loyal AI
gave permission; this session has asked the user to confirm. Until confirmed here: keep that source on controller swaps
(don't drop another session's queued work) but don't read puli15 traces, score or publish them; leave PR #78 to that session.
17:40 (2026-12-24): user confirmed in this session that Loyal AI (the licensor) gave permission to run and publish Loyal
Puli 1.5 with this pipeline ("Yes they did"). puli15 is now a normal row: low-score rules apply, publish when done with
the licence's credit "Powered by Loyal Puli 1.5 by Loyal" (s.10); org LoyalAI needs logo/colour/name. PR #78 stays with
the session that opened it. Scheduled-check prompt updated (controller 6b2d55fb, four sources, puli15, PR #77 layout).
17:50 (2026-12-24) follow-up on the 16:56 queue: 10 new-code jobs (1bc8b0a) launched (5 tcap-fp8-xhigh H200, 2 nanb43-q4km
RTX, rep3 q38fn-q4, puli15 by the 6b2d55fb controller); none failed early, no import errors (the only "errors" are the
usual gitee URL-filter probe timeouts). Reasoning-history preflight: every job that ran it logged "keep" (vLLM and
llama.cpp; no TabbyAPI job yet). xhigh: jobs run 1bc8b0a, whose pi_agent writes thinkingLevelMap {"xhigh":"xhigh"} for
REASONING_EFFORT=xhigh (spec env checked); Pi traces don't record the level itself. tcap-fp8-xhigh TB 2.1: 30/36 (83%)
at 17:42. Proposed to the user: preflight to fail mode at the next queue change.
17:58 (2026-12-24): reasoning-history preflight switched to FAIL mode (user 17:55 "yes, switch it to fail mode"): queue
rebuilt from 88d13b8 without REASONING_HISTORY_MODE (default fail); request ~200 KiB. NEW CONTROLLER 6b2d5d2fb24e6835cb64e3f7
(sources 6b2be735 / our dry 6b2d5d031ba84414f28f8842 / 6b2c399f / puli15 6b2d55f0b24e6835cb64cf85), 375 specs. First
launches (rep3 dsf-q2kxl-3/-4) run the split hf_jobs code: preflight "keep", sandboxes start fine.
18:47 (2026-12-24): PR #78 (puli15 row/suites/credit) reviewed and merged. Loyal Puli 1.5 TB 2.1 solved 3/9 by 18:28, so
puli15-deepswe-pi queued (4 h200 parts, all 113 tasks, priority, fail-mode preflight; ROW_TASKS $S/row_tasks_puli15.json;
added to rebuild_submit*.sh). NEW CONTROLLER 6b2d68961ba84414f28fab9b (sources 6b2be735 / our dry 6b2d687cb24e6835cb6507ae /
6b2c399f / puli15 6b2d55f0), 367 specs, H200 50/50 RTX 15/15. The other session handed puli15 over to us and won't touch
the queue. Before publishing puli15: add `board` fields in models.yaml and puli15-tb21-pi to build_tb_json.py (BOARDS,
SUITE_PREFIX, first_attempt_runs prefixes); credit "Powered by Loyal Puli 1.5 by Loyal" linked to https://loyal.ai.
18:38 CHECK (2026-12-24): published Space 45dcb733 (helper; results/tb21/index/ties + Z.ai logo/colour/name). DeepSWE:
GLM-5.4 MXFP8 API 61/110 55.5% ($3.73/task); ThinkingCap NVFP4 high 59/110 53.6%; DSF GSQ-RCO IQ1_M 81/113 71.7%. TB 2.1:
GLM-5.4 78.4; DSF GSQ IQ2_XXS 80.7, IQ1_M 75.0, IQ1_S 67.0; Muse GSQ IQ3_XXS 77.6 (85/88), IQ2_S 77.3, IQ3_S 76.1, IQ2_XS
74.7; Muse UD-Q5_K_XL 77.3. Index: DSF GSQ IQ1_M #8 (73.35), GLM-5.4 API #19 (66.95); 75 ranked rows. PR #79 (TB board
fields for n3 rows, part-split TB rows, req-tb21-pi) merged (a09ef7b): rebuilds before it would drop those rows. No
deferral candidates. Broken-eval suspects under diagnosis (helper): GigaChat4 DeepSWE 0/35 while TB 2.1 33-39% (agent works,
every reward 0: verifier/repo state?), Nanbeige DeepSWE 0 scored after 2h10m. Busy slots 61%. No new errors, no preflight
failures. nemotpl A/B still running (9/16). TB 4.1: 65 rows complete, 3 not; phase 8 rep2 DeepSWE 105 done/35 pending,
rep3 DeepSWE 25 done/15 running/167 pending.
20:33 (2026-12-24): NANBEIGE ON vLLM (user "Yes sounds good"): llama.cpp b13119 serves the looped nanbeige arch at 6-8
tok/s per request (4 in flight, H200), so DeepSWE trials would time out; vLLM BF16 bench (one H200, nightly-5abeebdb,
Transformers backend + repo code) 180 tok/s at 2k, 146 at 32k, 103 at 100k (1 request). PR #80: row nanb43-bf16v (vLLM)
replaces nanb43-bf16 on TB 2.1 + DeepSWE; GGUF quants' DeepSWE paused (TB 2.1 stays). NEW CONTROLLER 6b2d7ffab24e6835cb654484
(sources 6b2be735 / our dry 6b2d7fe11ba84414f28fe489 / 6b2c399f / puli15 6b2d55f0). Cancelled 13 llama.cpp Nanbeige jobs
(DeepSWE q8 x4, bf16 x4, q4km x4; TB 2.1 bf16). bf16v jobs launched 20:32. Corrected llama.cpp speed test (fa on/off, KV
q8_0 vs f16, llama-bench, server log) job 6b2d8132b24e6835cb6547ed (h200, 90 min, label project=nanbbench; files
$S/nbench). GigaChat4 DeepSWE 0/35: diagnosed weak model (2 trials replayed: hidden tests fail on real gaps), eval works.
21:24 (2026-12-24): Nanbeige speed test (job 6b2d8132, Q8_0, one H200): flash attention over a quantized KV cache is the
bottleneck (4 requests at 100k: q8_0 KV 9.6 tok/s per request, f16 KV 42.8; 32k: 26 vs 83; fa off no better). User
approved: PR #81 gives nanb43-q8 / nanb43-q4km f16 KV, 131072 ctx per slot (Q4_K_M 3 slots on RTX) and resumes their
DeepSWE runs (nanb-deepswe-pi: bf16v + q8 + q4km; ROW_TASKS row_tasks_nanb.json maps all three to 113 tasks). Their
running TB 2.1 jobs keep quantized KV at 262k. NEW CONTROLLER 6b2d8d57b24e6835cb6576b4 (sources 6b2be735 / our dry
6b2d8d2ab24e6835cb6575c3 / 6b2c399f / puli15 6b2d55f0).
21:38 CHECK (2026-12-24, helper; Space ed719e5c): published DeepSWE ThinkingCap FP8 xhigh 58.6% (65/111), DSF GSQ-RCO
IQ1_S 66.4%, IQ2_XXS 74.1%; TB 2.1 ThinkingCap NVFP4 high 69.0, FP8 xhigh 64.8. Index 79 rows: GSQ IQ2_XXS #4 (77.40),
IQ1_S #21, TCap FP8 xhigh #27, TCap NVFP4 high #31; rep attempts moved UD-Q2_K_XL to 81.25 (#1), UD-IQ2_XXS 77.65 (#3).
Blocked: Muse UD-Q5_K_XL DeepSWE 98/113 (part 8 cancelled 08:38, not relaunched since). No deferrals; GigaChat4 q8
DeepSWE 2/42 (rule at 57), q4km 1/28; Puli 1.5 TB 2.1 45.2% (31), DeepSWE 2/26. Busy slots 60%. NemoChonk A/B done: GGUF
template 18/29, 85k tokens/task, 0 timeouts (MXFP4 22/29 88k; nemo-q8 15/28 247k 7 timeouts; nemo-q4 20/27): reported
to the user. Nanbeige: q8 DeepSWE (f16 KV) 35-56 tok/s per request; bf16v vLLM KV cache fills (711k tokens = 2.7 x 262k),
some 5-min windows at 0.6 tok/s, TB 2.1 3/7 hit the agent time limit; q4km TB 2.1 (old quantized KV) 4.4 tok/s per
request. Asked the user about requeueing q4km TB 2.1 with f16 KV. TB 4.1 65/68 complete.
22:30 (2026-12-24): user "Yes to both" + "I'm going to sleep, so make sure to take autonomous decisions for the night (like
for the ones above, make your own recommended decisions)". PR #82: (1) NemoChonk Unsloth reruns with the GGUF's own
template: rows nemo-q8-gt / nemo-q4-gt (check_template keep), suites nemogt-deepswe-pi (priority, 4 parts each, ROW_TASKS
row_tasks_nemogt.json), nemogt-tb21-pi (priority), nemogt-tb41-pi; they replace nemo-q8 / nemo-q4 on the boards once
scored (hide the old rows then). (2) Nanbeige Q4_K_M TB 2.1 moved to suite nanbf16-tb21-pi (f16 KV, 131k, 3 slots);
cancelled old job 6b2d53e51ba84414f28f6ce8 (11 tasks, quantized KV, 4.4 tok/s per request). NEW CONTROLLER
6b2d9cb01ba84414f2904cad (sources 6b2be735 / our dry 6b2d9c981ba84414f2904c8d / 6b2c399f / puli15 6b2d55f0), 348 specs,
H200 50/50 RTX 15/15. Muse UD-Q5_K_XL DeepSWE part 8: requeued, pending (n3-deepswe-pi is not priority).
NIGHT 12-24/25 DECISIONS (user 22:25: "take autonomous decisions for the night ... make your own recommended decisions"):
01:15 (00:38 check, Space 4c78b089: index/ties only; UD-IQ2_XXS 78.50 #3, Qwen3.8-Flash-Next UD-Q4_K_XL 67.40 #19 from
repeat attempts; no new rows ended). Decisions, PRs #84/#85, controller 6b2dc2f7b24e6835cb664400 (dry 6b2dc2cd1ba84414f290d9a6):
- DEFERRED (user rule: first attempt <5% at half): Puli 1.5 DeepSWE 2/61 (3.3%; 63 traces checked: long normal runs
  failing hidden tests, 2 stopped early; weak model, eval works) and GigaChat4 Q8_0 DeepSWE 2/63 (3.2%). deferred_low.json
  now has a "deepswe" section (queue_build._bench maps DeepSWE suites). Cancelled their 8 running parts. Partial rows get
  published with a note. GigaChat4 Q4_K_M DeepSWE (1/42) continues to 57.
- Nanbeige Q8_0 TB 2.1 (quantized KV 262k, 18 tok/s per request): 20 agent timeouts / 38 trials -> moved to
  nanbf16-tb21-pi (f16 KV, 131k) like Q4_K_M; cancelled job 6b2d4984. (Alternative: keep it; rejected, timeouts dominate.)
- Hub 429s: rep3 tcap-fp8-8 lost 14 trials when its final upload hit 429 on all ~6 tries (266 429s in logs). PR #85:
  harbor_hf/hub_retry.py (Retry-After, backoff to 5 min, ~75 min budget) for the final upload/sync; jobs launched from
  0693331 on have it.
- Labels (PR #85): nemo-*-gt / -tpl no longer doubled; nanb43-bf16v quant BF16.
- Not changed: Nanbeige bf16v vLLM (2/15 DeepSWE timeouts, 1/6 TB: acceptable, keep 4 slots); Q4_K_M TB 2.1 on f16 KV
  (3/7 timeouts, 32 tok/s): watch. NemoChonk -max TB 4.1 rows (our max template drops earlier reasoning; 21.4 / 11.2,
  note already matches them): keep on the board with the note, no rerun tonight (TB 4.1 is outside the index; GPU time
  goes to the -gt reruns); revisit when -gt rows finish.
- Seen: several vLLM jobs restarted from scratch ~22:50 (same job id; Puli 1.5 TB 2.1 31 -> 9 trials, bf16v parts,
  rep3 tcap-fp8-6/7): platform restart, no action. Busy slots 53%: rep3 tcap-fp8-1/6/7, xh nvfp4-xhigh 2/3 each have one
  trial left. NemoChonk -gt early: q8 DeepSWE 26/38, TB 2.1 23/26; q4 DeepSWE 18/33, TB 2.1 26/28; 0 agent timeouts.
04:40 (03:38 check, helper; Space 59903777 + 4be7a6f4; PR #86 board fields giga4/puli15): published DeepSWE Muse UD-Q5_K_XL
69.6% (78/112; index #9, 73.45), ThinkingCap NVFP4 xhigh 53.2% (TB 2.1 still running), deferred partial rows GigaChat4 Q8_0
2/70 (2.9%) and Loyal Puli 1.5 3/66 (4.5%; credit "Powered by Loyal Puli 1.5 by Loyal" -> loyal.ai shown), GigaChat4 Q8_0
TB 2.1 31.8. Repeats: DSF UD-IQ2_XXS 77.65 (#3), Qwen4 Q8_0 61.25 (#32). Orgs ai-sage, LoyalAI, Nanbeige added; KV_SPLIT
GigaChat4 (from config) + Nanbeige. Busy slots 59%. No new errors, no 429 losses.
NIGHT DECISIONS (04:40):
- DEFERRED GigaChat4 Q4_K_M DeepSWE 1/57 (1.8%) (PR #87); queue swap running, then its parts get cancelled.
- Nanbeige agent timeouts: bf16v vLLM DeepSWE 9/36 (25%), q8 f16-KV DeepSWE 8/31, TB 2.1 q4km 6/18, q8 4/11, bf16v
  5/19. KEEP (no change): restarting would rerun every finished task (a relaunch overwrites the run), the speeds are
  27-47 tok/s per request (no stalls on llama.cpp), and the solved counts are low anyway; note the timeouts on the board.
  Alternative (3 slots / 131k cap for bf16v) rejected for that reason.
- rep3 tcap-fp8-8 (6b2db4c6) idle ~3.4 h with 2 tasks stuck in the verifier: leave it (a cancel relaunches and reruns all
  14 tasks); it ends at the verifier timeout.
04:45: NEW CONTROLLER 6b2df3021ba84414f2915bac (our dry 6b2df2ea1ba84414f2915b77; code 38bcc6e), 286 specs. Cancelled GigaChat4 Q4_K_M DeepSWE parts: 6b2dc45fb24e6835cb66486f 6b2d406bb24e6835cb647a30 6b2d406ab24e6835cb647a2d 6b2d406ab24e6835cb647a2b 
07:45 (06:38 check, helper; Space f322e9cc; PR #88 retired list + giga4-q4km): published NemoChonk UD-Q8_K_XL GGUF template
DeepSWE 63.1% (70/111), TB 2.1 85.2, index #9 (74.15), replacing nemo-q8; NemoChonk UD-Q4_K_XL GGUF template TB 2.1 86.4
(DeepSWE 109/113, blocked; old nemo-q4 DeepSWE row stays until the fix); GigaChat4 Q4_K_M DeepSWE partial 1/65 + TB 2.1
29.9. Busy slots 51%. GPUs 50/50, 15/15.
NIGHT DECISIONS (07:45):
- rep2-tb21-pi-dsf-q2kxl (6b2d47c5, old code) finished 89/89 (mean 0.8202, results file intact at dataset commit 6154b4a6)
  but exited ERROR on a final-upload 429 (runs/ archive missing); the controller relaunched it from scratch (6b2e142c),
  which would overwrite the complete results and redo ~14 h of 2xH200. Cancelled 6b2e142c at 07:22; watcher
  <scratchpad>/watch_q2.py cancels the 3rd (last, MAX_TRIES=3) launch if one comes. Copy:
  <scratchpad>/c0638/rep2-tb21-pi-dsf-q2kxl.complete89.json.
- nemo-q4-gt DeepSWE fix (PR #89): suite nemogt-deepswe-pi-fix reruns its 4 infra-error tasks (kombu tasks on cpu-xl);
  queue swap running.
- Nanbeige (DeepSWE bf16v 10/56 with 13 agent timeouts, q8 4/49 13 timeouts, q4km 2/22 9 timeouts; TB 2.1 bf16v 27/46,
  q4km 12/28, q8 12/25): keep running; weak model plus timeouts, not a broken eval (verifier rewards, reasoning kept).
07:36: NEW CONTROLLER 6b2e1ce4b24e6835cb67555f (our dry 6b2e1cb71ba84414f291df60; code after PR #89) with nemogt-deepswe-pi-fix.
09:10 Puli 1.5 (PR #90/#91): DeepSWE fix suite queued (47 tasks; small-model exemption in deferred_low.json). vllm_mem 60.8 GB at
262k (vLLM loads the bf16-unpacked weights, 53 GB + 2.7 GB embeddings + 3.6 GB KV + 1.5 GB). NEXT PUBLISH: run
scripts/vllm_memory.py on results.json; in index.html dsMemVllm make the "vision encoder" sentence conditional on !m.text_only
and add an "unpacked to bf16 (packed download 6.6 GB)" note for m.unpacked.
08:59: NEW CONTROLLER 6b2e304eb24e6835cb678897 (our dry 6b2e30211ba84414f2920eea; code after PR #90/#91) with puli15-deepswe-pi-fix (47 tasks).
10:20 Puli 1.5 memory (PR #92, supersedes the 09:10 #91 figure): packed TQ1_G GGUF footprint, 10.2 GB VRAM / 11.0 GB unified at
its 131k max context (runs used 131k; KV capped via at:131072). NEXT PUBLISH: run scripts/vllm_memory.py on results.json and
apply <scratchpad>/puli15_space_patch.diff to the freshly downloaded index.html (dsMemVllm; vision-encoder sentence only when
!m.text_only). Open question for the user: TQ1_G has CPU + Metal kernels only (no CUDA), yet the VRAM chart plots it.
09:07: user: plot Puli 1.5 on BOTH memory charts with the no-CUDA caveat (added to the hover note in puli15_space_patch.diff).
09:50 (user "Yes please"): dropped TB 4.1 second-attempt gap fills (tb41-pv2-rest) for rows whose first TB 4.1 attempt scored
~0%: cancelled sa27-q8 x2, sa27-q4km x2, qwen4-iq1 x2, quasar-iq1s x2 (all deferred specs, so not relaunched; finished tasks
kept). <scratchpad>/tb41_pv2_rest.json now holds only qwen4-q2, inkling-iq1, qwen4-piad-q8, muse15ac-iq2xxsrm (backup
.bak-0945). No swap needed (no pending specs of the dropped rows). Overnight mode ended; trigger prompt updated.
10:03: NEW CONTROLLER 6b2e3eed1ba84414f2924052 (our dry 6b2e3ed4b24e6835cb67bbf7; PR #95: RTX->H200 spill with 2 H200 kept free, sa27 off the queue; cons/gpu_queue.py patched the same way, backup .bak-spill). H200 48/50 right after. Monitor Space ddd5073c: queued table leaves out deferred cancels and 24h-timeout keys.
10:08 (09:38 check, helper; Space 3ce83994, built from f322e9cc; scripts <scratchpad>/c0938): published DeepSWE NemoChonk
UD-Q4_K_XL GGUF template 65.5% (72/110 after the -fix job; 3 tasks still infra errors: 2 kombu + pebble), replacing the
old nemo-q4 DeepSWE row; index #6 (75.95, TB 2.1 86.4). Muse GSQ-RCO IQ3_S DeepSWE 69.6% (78/112), index #13 (72.85).
TB 2.1 ThinkingCap NVFP4 xhigh 73.9 (88/88; job ended), index #27 (63.55). Repeats that ended: DSF UD-Q2_K_XL TB 2.1 att 2
(the complete 89/89 results file, identical to the 07:20 copy) -> 80.95 #2 (FP8 API now #1, 81.05); ablit-q2 60.40 (was
61.65), quasar-q8 62.00, swift-fp8 59.55, tcap-fp8 high 60.15. Puli 1.5 packed vllm_mem (10.2/11.0 GB) + hover patch
applied; note: memory charts plot index rows only, so Puli shows there once it has an index row (TB 2.1 77/88 running,
DeepSWE fix running); its hover note renders (checked via dsMemParts), light/dark no JS errors. Index 82 ranked rows.
Scans: no new <5% first attempt at half (Puli/Nanbeige exempt: small). Busy slots 63%. Idle >1 h, one task left in the
verifier each: n3 muse15gsq-iq2s-1 (~2.7 h), -3 (~2.3 h), -6 (~1.1 h), iq3xxs-6 (~2.8 h) = 4 RTX idle. New ERRORs: hy41probe
tb21 x2 (vLLM engine init failed; other session), 1 sandbox OOM, 24h sandbox timeouts. Nanbeige agent timeouts high
(TB 2.1 bf16v 22/70, q4km 18/44, q8 19/45; DeepSWE 18/70, 14/31, 16/66); Puli 1.5 TB 2.1 29/77 timeouts. H200 37/50 at
09:40-09:57 (old controller), 47/50 after the 10:03 swap; RTX 15/15. TB 4.1 65/68 complete; phase 8: index rows with
DeepSWE att 2/3: 21/15, TB 2.1 att 2/3: 15/4.
10:40: Hy4.1-flash INT4 (PR #96): 1x H200 per job without DFly speculation (DFly crashes on TP1/TP2: illegal memory access);
89.7 GiB weights on GPU, Engram tables in host RAM; ~70 tok/s per request x4. Suites hy41-deepswe-pi (4), hy41-tb21-pi,
hy41-tb41-pi (priority). Board needs a tencent org logo/colour/name at first publish.
10:40: EXL3 (TabbyAPI) Pi jobs all failed the reasoning-history preflight (HTTP 422 "Enable the OAI server"): TabbyAPI's
default api_servers isn't lowercased. PR #97 sets it explicitly; the 8 rep2-deepswe-pi qwen4-exl3 keys burned 3 tries each
(10:02-10:09, after the H200 spill made them launchable): cons/gpu_queue.py RESET_KEYS default forgets their ERROR jobs
before 11:15 UTC. Swap swap_1040.sh running (hy41 suites + PR #97 code).
DECISION (user, 2026-12-25 ~10:50): ACCEPT the agent timeouts of Nanbeige4.3-3B (all rows; 25-45% of trials) and Loyal Puli 1.5
(TB 2.1: 29 of 77): no rerun with longer limits or fewer slots. When publishing these rows, add a board note per row and
benchmark, e.g. "N of M trials hit the agent time limit (slow serving / long reasoning); they count as 0." using the
row's <bench>_agent_timeouts count.
10:28: NEW CONTROLLER 6b2e4501b24e6835cb67d131 (our dry 6b2e44e51ba84414f2925449; code after PR #96/#97; hy41 suites; cons RESET_KEYS for rep2 qwen4-exl3). Launched hy41 DeepSWE parts 1-2 at once; the other 4 hy41 jobs are priority and take H200s as they free.
11:30: PR #94 (codex refactor, based on main) ported onto the work branch as PR #98 (scripts/build_leaderboard/{io,models,runs}.py);
outputs byte-identical to the pre-port code on the live traces commits; #94 closed. Publish helpers: use
<scratchpad>/c0938/tools_port/tb_build.py (old tb_build.py reads tb.SUITE_ROWS, gone). PR #99: OFF_QUEUE rows (sa27) are built
with "off": true (never launched) so the TB boards/index keep their published rows; cons/gpu_queue.py patched the same way;
monitor Space 2a07235d skips off specs. $S/wt queue files being rebuilt (rebuild_1130.log).
13:20 (12:38 check, helper; Space d5c01137, built from 3ce83994; PR #100; scripts <scratchpad>/c1238): published DeepSWE Muse Glimmer
1.5 GSQ-RCO IQ3_XXS 65.5% (74/113) and IQ2_S 58.4% (66/113) (113/113 graded each; their TB 2.1 rows now link), index #16 (71.55) and
#22 (67.85). TB 2.1 Loyal Puli 1.5 30.7 (27/88; job 6b2d585e ended ~12:50; PR #100 adds "puli15" to SUITE_ROWS): unranked (DeepSWE
fix parts running). Accepted timeouts: tb21_agent_timeouts is 0 because the verifier still graded every timed-out trial, so the note
counts trials from the results file instead: "34 of 88 trials hit the agent time limit ... 33 count as 0 and 1 passed", appended to
Puli's existing DS_ROW_NOTES entry (one note per row, shared by all boards). Use the same count for Nanbeige. Repeats that ended: TB 2.1 att 3 DSF UD-Q2_K_XL -> 81.40, now #1
(FP8 API #2, 81.05), UD-IQ2_XXS 77.65 (#3, CI only), Muse Q8_0 75.30 (#8). 84 ranked rows. Light/dark hover checks: no JS errors before
and after (Puli checked on TB 2.1 through the picker); all published files identical to HEAD. Not published: Muse GSQ IQ2_XS DeepSWE
(parts 6/7 idle with tasks in the verifier ~100 min), Nanbeige (all running), Puli DeepSWE fix (1/38), TB 4.1 attempt-2 changes
(tb41-pv2-rest *-fix still running).
Scans: no new first attempt <5% at half (Puli/Nanbeige exempt). Later attempts: TB 4.1 att 2 qwen4-q2 0/9 and inkling-iq1 0/8, both
under 25 tasks so far. hy41 (6 jobs on 1 H200 each): preflight keep, 68-85 tok/s per request, ~2.3 of 4 slots busy, tool calls work,
DeepSWE 16/20, 13/19, 3/7, 6/7, TB 2.1 12/12, TB 4.1 1/4, 0 agent timeouts, 2 sandbox errors ("endpoint is in error") + 1
DockerfileReplayError (infra). Qwen4 EXL3 rep2 DeepSWE: NOT relaunched. Its 8 keys were not among the specs sent to controller
6b2e4501 (the sender's scripts/gpu_queue.py has RESET_KEYS default ""), so they stay ended until a swap sends them with RESET_KEYS.
No new orchestrator ERRORs since 10:09. Busy slots 53%. Idle >1 h, each waiting for its last tasks in the verifier: n3 iq2xs-6 (~105
min), -7 (~95), rep2 muse15ac-q4km-3 (~80), q8-3 (~70), q8-5 (~60), plus q8-6/7/8 at 45-55 min. Most of these are RTX specs spilled
onto H200s. H200 48/50, RTX 15/15 (12:43). Spill works: muse15ac-iq3srco-4/5/6 launched on H200. Nanbeige DeepSWE
(log): bf16v 15 solved / 95 trials, 25 timeouts; q8 10/84, 20; q4km 5/48, 18. TB 2.1 bf16v 40/82, 27; q4km 26/56, 25; q8 30/65, 28.
TB 4.1 65/70 rows done (3 incomplete, nemo-gt x2 running). Phase 8 (index rows with >= 2 / 3 full attempts): DeepSWE 20/14, TB 2.1
15/7.
13:22: another session (user-requested) runs CPU-only API evals (AutomationBench, AA-Omniscience) as cpu-basic jobs labelled api-eval=1, no queue label: leave them running; they don't count toward the caps. They share provider rate limits (primeintellect Qwen4, inferact-vllm DeepSeek): if our API rows see 429s, message session_011AHARRon3uzevAZGaWDfH7.
13:32: NEW CONTROLLER 6b2e701eb24e6835cb6866c3 (our dry 6b2e70061ba84414f292e428; PR #101 spill keep 0, PR #102 RESET_DEFAULT for rep2 qwen4-exl3): exl3 rep2 parts relaunched. 14:00: speed analysis in <scratchpad>/speed/ (per-row tok/s spread 30-280; Puli timeouts mostly verbosity + hung commands).
14:05 (user: "As columns to the table at the bottom of the Space? Sure"): Space 34f67867 adds "Speed (tok/s)" and "Timeouts (%)"
to the All runs table, from speed.json (scripts/build_speed_json.py, PR "speed-timeout-columns"). Speed: median per-response
output tokens / request time (prefill and queueing included) over the row's first TB 2.1 attempt (Pi logs, responses >= 256
tokens), at the eval's concurrency on its hardware. Timeouts: TB 2.1 · DeepSWE, first attempt, trials the scores use, counted
from each trial's result.json in the run archives (AgentTimeoutError, graded or not); results files before 12-25 have no
graded_errors, so <bench>_agent_timeouts (ungraded only) is ~0. 88 of 89 index rows have both (GLM-5.4 Unc. IQ1_M: 4 TB tasks,
no DeepSWE yet). Speeds 32-358 tok/s (llama.cpp DeepSeek GGUFs 32-36 on 2x H200, Qwen4 GGUFs 73-104, vLLM FP8 145-156, APIs
198-277, LFM3 306-358). TB 2.1 timeouts 1-48% (median 15%), DeepSWE 0-23% (median 2%): highest Muse 1.5 Unc. IQ2_XXS 48/21, GigaChat4
44, Inkling 2 Mini GGUFs 35-40 (DeepSWE 11-23), Puli 1.5 39. A full cold build streams ~10 GB of archives (~15 min, 8 threads).
16:10 (15:38 check, helper; Space cf265577, built from 34f67867; no code changes; scripts <scratchpad>/c1538): published DeepSWE Muse
Glimmer 1.5 GSQ-RCO IQ2_XS 68.1% (77/113, 113 graded; TB 2.1 74.7, row now linked), index #17 (71.40). Loyal Puli 1.5 DeepSWE with
the fix suite (puli15-deepswe-pi-fix, all 4 parts ended): 3.7% (4/109 graded, 4 infra losses), GPU time over all 8 jobs (the 4
cancelled first parts no longer have finished_at in the Jobs API: c0338's hours used, <scratchpad>/c1538/tools/col_puli.py;
cancelled runs have no runs/ archive, so tokens = c0338's 66 trials + the fix runs' 43). 109 < 110: Puli stays UNRANKED, so not
on the memory charts yet (all 4 lost tasks would need a rerun). Its row note now says the 47 tasks ran afterwards, 109 of 113, and
"12 of the 109 trials hit the agent time limit ...; they count as 0". TB 2.1 Nanbeige4.3-3B BF16 (vLLM) 47.1 (87/88), unranked
(DeepSWE bf16v parts 1/2 running), note "TB 2.1: 31 of 88 trials hit the agent time limit ...; 26 count as 0 and 5 passed" (counted
from results/<run>.json graded_errors; same method reproduces Puli's 34/33/1). TB 4.1 att 2 Qwen4 UD-Q2_K_XL complete (4.0); the
pi-adapted Q8_0 and Inkling UD-IQ1_S att-2 changes NOT published (tb41-pv2-rest jobs still running). Repeats ended: TB 2.1 att 3 Muse
UD-Q4_K_XL 71.2, Q3.8-FN UD-Q2_K_XL 65.6, QUASAR Q8_0 62.75; DeepSWE att 2 GSQ-RCO Q3_K_XL 60.35 (#40), Muse Unc. Q8_0. 85 ranked
rows; speed.json rebuilt (Nanbeige BF16 added). Light/dark hover + picker checks: no JS errors; all published files equal HEAD.
Not published: Hy4.1 (no benchmark fully ended: no SUITE_ROWS PR yet), Nanbeige other rows, rep2 EXL3 (parts 6-8 running).
Scans: no new first attempt <5% at half (Nanbeige exempt). Later attempts <5% after 25+: TB 4.1 att 2 Inkling UD-IQ1_S (~0/31, att 1
2.0%), pi-adapted Q8_0 (att 1 8.2), Qwen4 UD-Q2_K_XL (att 1 6.0): weak rows, not broken. Busy slots 59% (142/239, 62 jobs). Idle:
hy41-deepswe-1 28/29, 0 requests since 13:28 (~2.5 h, 1 task stuck); rep2 muse15ac-iq3srco-1/5/6 and q4km-6 0 busy (last task in the
verifier; q4km-6 a VerifierTimeout); rep3-tb21 q38fn-q4 and quasar-q4xl finished all trials but their final traces commit keeps
failing with Hub 429 (retry 11); HF Hub 429s on both traces datasets in most job logs. No new orchestrator ERRORs since 12:38 (1
OOMKilled sandbox). Hy4.1: DeepSWE parts 2/4 done, ~77/108 solved; TB 2.1 40/88 (0.75), TB 4.1 8/50 (1/7), ~1.3 of 4 slots busy,
68-79 tok/s per request, 3 agent timeouts, sandbox "endpoint in error" x5, 1 DockerfileReplayError. Qwen4 EXL3 rep2 DeepSWE: 98/113
finished (96 scored, mean ~0.53, 2 RuntimeErrors), parts 1-5 done, 6-8 running. H200 50/50, RTX 15/15 (controller 15:49).
TB 4.1 65/68 rows done. Phase 8: DeepSWE 22/14, TB 2.1 15/10. No API rows of ours ran since 12:38 (no provider-429 exposure).
16:35: Loyal Puli 1.5 DeepSWE second fix (broken evals: cancel, fix, requeue). Its 4 ungraded tasks were all sandbox deaths ("HF
sandbox unreachable ... Your endpoint is in error"): dateutil-rfc5545-timezone-interop and pebble-durability-wait-apis (both
died in the first attempt and again in the fix run), pwntools-tube-multiplexing and textual-kitty-key-phases (fix run only).
pebble dies on cpu-basic in about half of all runs (104 of ~250 trials across rows; 6 of 6 graded on cpu-xl in
deepswe-pi-mig-fix): it and dateutil now run on cpu-xl. PR #105: suite puli15-deepswe-pi-fix2 (FIX_TASKS=<scratchpad>/puli15_fix2.json,
one job) and queue_build option fix_part (first part number), so the job is puli15-deepswe-pi-puli15-fix-5 and DEEPSWE_ATTEMPT1
reads it after fix-1..4 with no board change. Swap <scratchpad>/swap_1630.sh (rebuild_submit_wt.sh has the fix2 build line and
submit entry; backup .bak1630): NEW CONTROLLER 6b2e97c51ba84414f293418b (our dry 6b2e97ad1ba84414f293417c; sources peg/ac2
6b2be735, ora-puli 6b2c399f, puli15 TB 2.1 6b2d55f0 + the dry; 165 specs, request ~196 KiB), READY, sources retired. Launched
16:26 job 6b2e9921b24e6835cb68cbb2 (1 H200): reasoning-history preflight keep, 4 sandboxes up (pebble + dateutil on cpu-xl).
Next check: once it ends run <scratchpad>/c1538/tools/puli_fix2.sh (scores all 9 runs into final_v8_PI-PULI15.md, GPU
time/tokens of fix-5 to add to costs_pigpu/tokens); Puli ranks if >= 110/113 graded.
17:50 Loyal Puli 1.5 RANKED on the index by a per-row exception (user, ~17:00: "Can we put Puli on the leaderboard already?").
PR #106 (merged): RANK_EXCEPTIONS in scripts/build_index_json.py, {"puli15": ...}, waives only the DeepSWE first-attempt minimum
(110/113) for that row (TB 2.1's 85/88 still applies); a ranked row it applies to gets a rank_exception field. Space 6ca3737c (built
from cf265577; scripts <scratchpad>/c1700): index.json = the live one + Puli's row (8-run scoring as published at 15:38, fix-5 still
running), every other row unchanged; ties.json rebuilt (only Puli's neighbours changed); speed.json rebuilt, rows identical, not
republished. Puli: #80 of 86, index 17.20 (DeepSWE 3.7, 4/109 graded; TB 2.1 30.7, 88/88). Row note now says the 4 tasks lost to
sandbox failures are being rerun and it is ranked by exception; the index notes' ranking sentence names the exception. On both
memory charts at 10.2 GB (VRAM; unified 10.2 with tables on SSD, the default, 11.0 in RAM), packed TQ1_G hover with the no-CUDA
caveat and the credit; on the Pareto frontier of both (between LFM3-1.7B Q8_0 9.6 GB/5.7 and Muse IQ2_XXS_S 12.6 GB/44.4).
Light/dark checks: no JS errors; all published files equal HEAD. Not published: the rep2 repeats of Muse Unc. IQ3_S_RCO (70.35 -> 69.0)
and Q4_K_M (70.05 -> 70.3), which ended after 15:38 (next check). NEXT: once fix-5 (job 6b2e9921) ends, run
<scratchpad>/c1538/tools/puli_fix2.sh and republish Puli with the 9-run score; if it reaches >= 110/113 graded, remove the puli15
entry from RANK_EXCEPTIONS (PR) and the exception sentences from the row note and the index notes.

19:10: CORRECTION (user asked): the Puli 1.5 'No CUDA kernels yet ... not reachable on NVIDIA' caveat was wrong. Only Loyal's llama.cpp TQ1_G patch lacks CUDA kernels; Loyal's chat.py runs the packed weights on one CUDA GPU (7.4 GB peak on H200 per the model card). Space 62cf46bb rewords the hover note; <scratchpad>/puli15_space_patch.diff updated. Don't call it 'no-CUDA' anymore.
19:20 (18:38 check, helper; Space b55d8faf, built from 6ca3737c; no code changes; scripts <scratchpad>/c1838): published DeepSWE rows
Hy4.1-flash INT4 (tencent, vLLM on H200, 4 parts hy41-deepswe-pi-hy41f-int4-1..4, all ended; the part-1 task stuck since ~13:28
finished, job completed 16:17) 70.0% (77/110 graded, 3 infra), #9 on the DeepSWE board; not on the index (TB 2.1/4.1 running);
tencent colour (sky #0369A1/#7DD3FC: its royal blue is ISTA's), logo, name 'Tencent'; vllm_mem 91.7 GB VRAM / 218.4 unified; a notes
<li>. No speed.json entry yet (speed comes from the first TB 2.1 attempt). Nanbeige4.3-3B BF16 (vLLM) DeepSWE 16.8% (18/107 graded,
6 infra), unranked (<110); its note now starts "DeepSWE: 28 of 113 trials hit the agent time limit ...; 26 were graded and count
as 0, 2 were left ungraded"; TB 2.1 row now links. Scratchpad viz/build_rows.py: PI-HY41F-INT4, PI-NANB43-BF16 (INT4 -> 4-bit,
orgs tencent/Nanbeige); costs_pigpu/tokens collected (Hy4.1 19.3 H200-h, $0.85/task; Nanbeige 76.9 H200-h). Index repeats: rep2
DeepSWE Muse Unc. IQ3_S_RCO 70.35 -> 69.0 (#22), Q4_K_M 70.05 -> 70.3 (#20), Qwen4 EXL3 4.04 bpw 60.5 -> 60.05 (#43); ties and
speed rebuilt; 86 ranked. Light/dark checks: no JS errors; Puli still on both memory charts (10.2 GB, frontier); all files equal HEAD.
(Coordinator then committed 62cf46bb on top: Puli CUDA wording.) Puli fix-5 (6b2e9921) still RUNNING: 2/4 trials done (both 0), so
Puli unchanged; note grade_results_json now picks up its partial results (111/113) - don't publish that until the job ends.
BLOCKER: OpenEvals/terminal-bench-harbor-traces has taken NO commit since 14:45 UTC (every live and final upload gets 429); DeepSWE
traces commit fine. TB runs that finished (rep3-tb21 q38fn-q4, quasar-q4xl, ablit-q2, gsq-iq3xxs, qwen4-q8; nanbf16 q8) sit idle on
H200s retrying (q38fn-q4 spent its 17-try budget and started over); hy41 TB 2.1 has started all 88 tasks but nothing newer than 40
trials is on the Hub. Busy slots 45% (101/223, 58 jobs); H200 50/50, RTX 15/15 (controller 6b2e97c5, 19:04). No new ERROR jobs since
15:38. TB 4.1: 65 of 70 rows done. Phase 8: DeepSWE 25/14, TB 2.1 15/10. No API rows ran.

19:50: TB traces dataset squashed (22,736 -> 1 commit, user OK) but 429s continue: cause is the commit RATE (~25 TB jobs live-syncing every 60 s), not history. PR #107: live uploads every 15 min (LIVE_UPLOAD_INTERVAL) with backoff+jitter; applies to newly launched jobs only.
20:40 DECISION (user, 2026-12-25 ~20:10): TB 4.1 gaps only for TB 2.1 >= 20%: queue TB 4.1 first attempts only for rows with no
TB 4.1 row whose TB 2.1 score is >= 20% (LFM3 all < 20: skipped; Flint stays off TB 4.1; nemo-q4-gt / nemo-q8-gt already run
nemogt-tb41-pi). PR #108: suite gap-tb41-pi (17 index rows, one job each, not priority, same serving settings as their TB 2.1 runs:
dsfgsq-iq2xxs/iq1m/iq1s h200x2; nemo-mxfp4 (high) h200; muse15-q5km, muse15-q5kxl, muse15gsq-iq3s/iq3xxs/iq2xs/iq2s,
muse15meta-nvfp4, tcap-nvfp4-xhigh, tcap-nvfp4 (high; its TB 2.1 job env said xhigh but ran at high, pre-PR #66),
muse15ac-gsqiq2xxss rtx-pro-6000; tcap-fp8-xhigh, puli15 h200; api-glm54 cpu-basic) and gapnanb-tb41-pi (nanb43-bf16v h200,
nanb43-q8 h200, nanb43-q4km rtx-pro-6000, f16 KV like nanbf16-tb21-pi; TB 2.1 47.1 / ~45 / ~48), deferred via the new suite option
`defer` (queue_build). Both suites on the tb41 board (runs.py). Jobs gap-tb41-pi-<row> / gapnanb-tb41-pi-<row>.
Swap <scratchpad>/swap_2015.sh (rebuild_submit_wt.sh backup .bak2015): NEW CONTROLLER 6b2ed365b24e6835cb699a08 (our dry
6b2ed1d0b24e6835cb6993b7; sources peg/ac2 6b2be735, ora-puli 6b2c399f, puli15 TB 2.1 6b2d55f0 + the dry; 138 specs, request ~195
KiB), READY, sources retired. (The first recover ran before the old controller's cancel showed in the Jobs API and refused;
rerun by hand ~6 min later; swap_2015.sh now waits for it.) Launched 20:35 at once (H200 41 -> 50/50): gap dsfgsq-iq2xxs, iq1m, iq1s,
nemo-mxfp4, tcap-fp8-xhigh, puli15, api-glm54; reasoning-history preflight keep on all GPU rows that reached it (GLM API: not
checked, as its TB 2.1). Note: the dsfgsq TB 2.1 rows (n3-tb21-pi, parts 4, no subset) ran all 88 tasks in each of their 4 parts.
21:00 DECISION (user, 2026-12-25 ~21:00: "Queue #63 and #68, probe #82"; assessment <scratchpad>/requests_top10.md). PR "requests-nemogsq-ora-sabi":
- #63 ISTA-DASLab NemoChonk-Nano-95B-A7B GSQ-RCO GGUF, rows nemogsq-iq3s / nemogsq-iq2xxs (board: NemoChonk-Nano-95B-A7B, quant
  "GSQ-RCO IQ3_S" / "GSQ-RCO IQ2_XXS", org ISTA-DASLab), served like nemo-*-gt (b13464 NemoChonk build, the GGUF's own template,
  effort high, card sampling, no MTP draft), rtx-pro-6000. #68 Ora Computing Qwen4-35B-A3B 2.6bpw, row qwen4ora-2p6 (board
  "Qwen4 Ora 2.6bpw", org oracomputing), stock b13119 image, both split-GGUF shards (n-gram table = shard 2), rtx-pro-6000.
  Suites rq-tb21-pi / rq-deepswe-pi (ROW_TASKS <scratchpad>/row_tasks_rq.json: all 113; 4 parts), not priority, submitted
  ahead of the top-30 repeats. Jobs rq-<suite>-<row>[-<n>]. On the boards via runs.py (rq-tb21-pi in tb21 suites, SUITE_ROWS
  "rq-tb21-pi" empty: add each row as it is published; "rq" in DEEPSWE_ATTEMPT1). TB 4.1 only if TB 2.1 >= 20%.
  PUBLISH HELPER: oracomputing is a new org: index.html needs its logo, colour and display name ("Ora Computing") at first publish.
- #82 sabicap Sabi-Noema-1.5 (LoopRes R=2 on Qwen3.8-27B): probe only. Patch reviewed (<scratchpad>/sabi_patch_review.md: clean;
  model/arch/KV/recurrent/quant code only). Build: CPU job (cpu-performance) llama.cpp cbe28bb3c + llama_cpp_loopres.patch
  (sha256 c350f12b...) -> private OpenEvals/llama-cpp-loopres-build/llama-server-loopres-cbe28bb-sm80-90-120.tgz. Row
  sabi15-q8-128k (Q8_0, 4 x 131072: 24 attention layers = 96 KiB/token of f16 KV, so 4 x 262k does not fit an RTX PRO 6000).
  Suite sabi-probe (priority, diagnostic): one RTX job: LLAMA_PREBENCH_ARGS (new serve_llama.sh option: bench_llama.py at 1 and 4
  concurrent requests before the run), then 8 TB 2.1 tasks with Pi. Full sabi evals NOT queued.
21:25 Swap <scratchpad>/swap_req.sh (rebuild_submit_wt.sh: build lines rq-deepswe-pi (ROW_TASKS <scratchpad>/row_tasks_rq.json),
rq-tb21-pi, sabi-probe; submit sabi-probe after ab-probe, rq-tb21-pi rq-deepswe-pi after metanv-tb21-pi, i.e. ahead of every
TB 4.1 gap and top-30 repeat; backup .bak-req): NEW CONTROLLER 6b2edea11ba84414f2941906 (our dry 6b2ede891ba84414f29418da;
sources peg/ac2 6b2be735, ora-puli 6b2c399f, puli15 TB 2.1 6b2d55f0 + the dry; 170 specs, request ~206 KiB), READY, sources
retired; it replaced 6b2ed83fb24e6835cb69a192 (the AutomationBench-probe swap of 20:55). LoopRes build: CPU job
6b2edb2b1ba84414f294143d (cpu-xl: the cpu-performance job sat 13 min in SCHEDULING and was cancelled), 8.4 min, patch sha256
verified in the job, tgz sha256 319a110d..., private OpenEvals/llama-cpp-loopres-build.

20:45-21:40 AutomationBench probe on our own serving (user ~20:10: candidate third index benchmark; PROBE ONLY, nothing
published). PR #109 (merged): BENCHMARK=automationbench makes scripts/run_benchmark.sh run evals/api/local.py after the row's
serve script (llama.cpp / vLLM / TabbyAPI, served exactly as for Pi). local.py loads evals/api/run.py of PR #103 (pinned
commit 161bf45 + sha256, or the local file once #103 is in the branch), points its base URL at the local server and calls
run_automationbench: same 300-task subset (digest 16f725b25a1b, = the API rows), 50-step cap, scoring and checks. Also runs the
reasoning-history preflight (FAIL mode, field reasoning_content = what auto-bench sends back), logs SERVER_HEALTH parse-error
counts every 10 min, writes health.json. vLLM gets its tool parser via SERVE_TOOLS=1. Concurrency: 6 domains x 1 task on the
row's 4 slots; max_tokens 65536; effort = the row's REASONING_EFFORT (none of the 3 rows sets one: template default; the API
rows used high/xhigh). Results: private OpenEvals/automationbench-local-results/<job>/attempt-1/. Suite ab-probe (priority,
diagnostic, 48h): nanb43-bf16v (vLLM) + qwen4-q8 (llama.cpp) on RTX PRO 6000, dsf-q2kxl (llama.cpp) on h200x2.
Swap swap_2045.sh: NEW CONTROLLER 6b2ed83fb24e6835cb69a192 (our dry 6b2ed812b24e6835cb69a15d; 164 specs, request ~202 KiB;
READY, sources retired, all 4 sources referenced). It also shipped PR #110's top-30 rep2/rep3 rows (merged before the
rebuild). Launched ab-probe__dsf-q2kxl 20:58 job 6b2ed90cb24e6835cb69a282: preflight keep, ~19 tasks/h -> ~16 h / ~32
H200-h for 300; 0 parse errors. The two RTX probes wait for RTX GPUs (15/15; Nanbeige q4km jobs end within ~3 h). API
comparators (same digest): DSF 63.0, Qwen4 53.3, Hy4.1 58.7, Muse 57.3. A CPU job can't smoke-test llama.cpp (6.7 prompt
tok/s); local.py was checked end to end against a mock server instead.

21:30: DECISION (user): AutomationBench local runs use each model's DEFAULT reasoning effort, same as the Pi evals (not the API runs' high/xhigh/max). The API rows in OpenEvals/automationbench-results ran at higher effort, so local-vs-API gaps partly reflect effort; note this wherever they're compared.
(SUPERSEDED for new runs on 2026-12-27 ~20:45: AutomationBench follows the effort policy, each model at its top level; see the
2026-12-27 20:45 entry at the end.)

DECISION (user, 2026-12-25 ~20:40): "I would only queue second and third attempts for the current top 30 on the index. After
that, we can start doing AutomationBench quant evaluations (again, starting with the current top 30 on the index)." Repeats
(DeepSWE-113 + TB 2.1, Pi) only for the index top 30 (Space index.json of the 18:38 publish); AutomationBench quant evals for
the same top 30 come next. 21:45 (helper): PR #110 adds the 16 top-30 rows not yet in REPEAT_ROWS (REPEAT_TOP30, index order:
dsfgsq-iq2xxs, nemo-q4-gt, nemo-mxfp4, muse15-q5km, nemo-q8-gt, muse15-q5kxl, dsfgsq-iq1m, muse15gsq-iq3s, muse15meta-nvfp4,
muse15gsq-iq3xxs, muse15gsq-iq2xs, muse15gsq-iq2s, api-glm54, dsfgsq-iq1s, muse15ac-iq3xxs, tcap-nvfp4-xhigh) to rep2/rep3,
settings = their first attempt's (models.rows; checked flavor + env equal to n3/n3nemo/nemogt/metanv/apiglm/xh/mag specs: -gt
rows GGUF template, tcap xhigh, GLM-5.4 on cpu-basic/Modal). PR #111: no TB 2.1 repeats for the 3 dsfgsq rows: n3-tb21-pi gave
them parts 4 (models.yaml) with no task subset, so each of their 4 TB 2.1 jobs ran all 88 tasks (= 4 attempts already; the board
reads them as 1, last trial wins). TODO (builder, not done): read n3-tb21-pi-dsfgsq-<q>-1/-2/-3 as TB 2.1 attempts 1/2/3.
DeepSWE split <=15 tasks (FINE_ROWS rep2/rep3, ROW_TASKS row_tasks_rep.json now has all 16 rows). Queued: DeepSWE 16 rows x 2
attempts x 8 parts = 256 jobs + TB 2.1 13 rows x 2 = 26 jobs (282): H200 = 3 dsfgsq (h200x2) + 3 NemoChonk (h200): 96 DeepSWE
+ 6 TB jobs; RTX PRO 6000 (spill to H200) = 9 Muse/ThinkingCap rows: 144 + 18; cpu-basic API = GLM-5.4: 16 + 2 (all 18 GLM
jobs run at once, 16 requests each on Modal: watch for provider 429s). Not priority, not deferred, after the existing rep specs.
Estimate from the rows' first attempts: ~230 H200-h + ~250 RTX-h per attempt -> ~460 H200-h + ~500 RTX-h (~960 GPU-h) for
both; at the full 50 + 15 caps alone ~15 h, realistically 1.5-2 days with the priority work ahead (requests, probes, TB 4.1
gaps) and straggler tails. The 14 top-30 rows already in REPEAT_ROWS: every rep key completed, running or pending (none
missing). Rep3 DeepSWE muse15-nvfp4 (111 scored) and muse15mag-iq3xxs (113) ended after the 18:38 build: 3 full attempts.
q38fn-q2 rep3 DeepSWE ended at 108/113 scored (5 errors): below the 110 repeat minimum, so the index ignores it until its 5
tasks are rerun (not queued). rep3-tb21 q38fn-q4 hit ERROR on the TB-traces 429s and was relaunched by the controller (reruns
all 88). Rows outside the top 30 still in REPEAT_ROWS with pending specs (rep3-tb21 gsq-q3kxl, muse15mag-iq2xxs, qwen4-exl3):
left as is, ask the user whether to drop them. Swap swap_top30.sh (backup rebuild_submit_wt.sh.bak-top30): NEW CONTROLLER
6b2ee39bb24e6835cb69b69a (our dry 6b2ee36e1ba84414f2942305; sources peg/ac2 6b2be735, ora-puli 6b2c399f, puli15 TB 2.1
6b2d55f0 + the dry; 419 specs, request ~223 KiB), READY, sources retired; it replaced 6b2edea11ba84414f2941906. H200 50/50, RTX
15/15 at 21:44; the 16 GLM DeepSWE parts launched at once. Monitor Space: queued_runs reads the controller's QUEUE_B64, so the
new specs show as Attempt 2/3 with the rep note.

22:00: OVERNIGHT MODE (user, 2026-12-25 ~22:00: "I'm going to sleep, ensure GPUs are kept busy, and take autonomous decisions"): take the recommended decision yourself for anything with a clear default (publishing, fix suites, broken-eval requeues, queue fill-ups within approved work: top-30 repeats, TB 4.1 gaps (TB 2.1 >= 20%), requests #63/#68; AutomationBench top-30 runs once the probes show tool calls work and the cost is sane; the #82 sabi full evals if its probe is clean and fast enough). Still never: raise caps, other GPU flavors, publish outside OpenEvals, make traces public, change the index definition/benchmark mix, publish Puli-30B 1.0, relaunch off-queue rows, post on Space discussions. Dropped (user OK): rep3-tb21 gsq-q3kxl, muse15mag-iq2xxs, qwen4-exl3 (outside top 30).
22:15 (21:38 check, helper; Space 69ff9edc, built from 62cf46bb; PR #114; scripts <scratchpad>/c2138): published DeepSWE
Nanbeige4.3-3B Q8_0 (llama.cpp, H200, 4 slots, 131072 ctx; nanb-deepswe-pi-nanb43-q8-1..4 all ended by 18:43) 10.8% (12/111
graded, 2 infra), 77.5 H200-h; note "31 of 113 trials hit the agent time limit ...; 30 count as 0 and 1 passed (111 of 113 tasks
graded)"; unranked (TB 2.1 nanbf16-tb21-pi-nanb43-q8 finished but its upload is stuck on TB 429s). viz/build_rows.py:
PI-NANB43-Q8 (no min. memory: no KV_GB for Nanbeige, like BF16). Loyal Puli 1.5 fix-5 (6b2e9921) ended: 113/113 graded, DeepSWE
3.5 (4/113), 9 jobs 50.2 H200-h (costs_pigpu/tokens = 18:38 values + fix-5; NOTE collect_pigpu.py OVERWRITES the key, merge by
hand), 13/113 timeouts. PR #114 (merged): RANK_EXCEPTIONS emptied; index notes' exception sentence and its row-note sentences
removed; Puli #80, 17.1, no rank_exception, still on both memory charts (frontier), credit and corrected CUDA note intact.
Index: rep3 DeepSWE ended: Muse NVFP4 (llama.cpp) 72.35 -> 72.75 (#14), Magnitude QAD IQ3_XXS 69.3 -> 69.45 (#21), Qwen4 NVFP4
65.15 -> 64.6 (#29); ranks unchanged; ties/speed rebuilt; 86 ranked. Light/dark checks (local and live): no JS errors; all files
equal HEAD. TB boards NOT republished: nothing new on the Hub (rebuild shows only partial tb41-pv2 att-2 changes).
TB traces: 0 commits 19:37-21:53, then ~1/min since 21:53 (final uploads of rep3-tb21 qwen4-q8, tb41-pv2-inkling-iq1-fix-1/2,
live syncs). Still 429 for most: hy41-tb21 (all 88 done ~19:41) at final-sync retry 17 at 22:07; nanbf16-tb21-q8 idle ~5 h;
rep2/rep3 TB jobs idle on upload. 4 orchestrators ERRORed after exhausting upload retries since 18:38 (rep3-tb21 q38fn-q4 20:08,
quasar-q4xl 20:38, ablit-q2 20:56, tb41-pv2-qwen4-piad-q8-fix 21:18); the controller reran the 3 rep3-tb21 rows from scratch.
48 cpu-basic HF sandboxes (harbor TB sessions created 12-24 19:23-21:40) died of the 24h job timeout 19:22-21:40 today (leaked).
24h limit next: nanbf16-tb21-q4km at 22:31 (63/88 finished), nanb-deepswe-q4km parts at 23:36 / 00:30 / 01:18 / 01:18 (84/113
finished, 77 scored now; ~90 at the limit) -> both need fix suites for their unscored tasks to reach 85/88 and 110/113.
AutomationBench ab-probe (~22:00, from progress bars, approximate): dsf-q2kxl ~8 done in 52 min (~9/h -> ~30 h for 300, not 16),
qwen4-q8 ~40 done in 28 min (~80/h, pass ~50%), nanb43-bf16v ~5 in 30 min (~9/h); parse_errors 0 on all three; preflight keep
(qwen4-q8). Requests: rq-tb21 nemogsq-iq3s (preflight keep), nemogsq-iq2xxs, qwen4ora-2p6, rq-deepswe nemogsq-iq3s-1 launched;
sabi-probe running on an H200 (bench: 45 tok/s at 1 request, 32 per request x4 at 16k). H200 50/50, RTX 15/15 (controller
6b2ee39b, 22:06). Busy slots 42% (92/219).
22:30 #82 Sabi-Noema-1.5 PROBE RESULT (job 6b2ee1fdb24e6835cb69af8e, sabi-probe-sabi15-q8-128k; the controller spilled the RTX spec
onto an H200, so all numbers are H200): Q8_0 loaded with the LoopRes build (b11577 = cbe28bb3c + patch); the GGUF has
qwen35.loopres.num_loops = 2 (L16..48, 7 FP32 loopres.* tensors), and the patched loader creates those tensors only when LoopRes
is on (llama.cpp refuses a model with unused tensors), so R=2 ran. The `loopres = R=2` print_info line is NOT in the log: this
build logs model info only at -lv 4 (the card says so); add a one-off -lv 4 check if a log line is required. Reasoning-history
preflight keep. bench_llama.py (cached prompt, 256 tokens): 1 request 45.4 / 43.2 tok/s at 16k / 64k; 4 concurrent 31.9 /
27.4 tok/s per request (103 aggregate at 16k); prefill ~800-850 tok/s per request. During the agent run 24-45 tok/s per request
(1-3 in flight). TB 2.1, 8 tasks with Pi: 6/8 (fix-git, log-summary-date-ranges, openssl-selfsigned-cert, prove-plus-comm,
regex-log, sqlite-with-gcov; cancel-async-tasks and git-multibranch 0), 0 errors, 0 agent timeouts, 0 unparsed replies, 0
server restarts, 27.7 min wall; agent time 1.9-19.3 min/task, 2.0k-36k output tokens/task. (Qwen3.8-27B super-adapter's TB 2.1
run: 7/8 on the same tasks.) Recommendation: if the user wants the full evals, run them on H200 (1 GPU per job, 4 x 262144:
96 GiB f16 KV + 27 GiB weights fit), not RTX: an RTX PRO 6000 has ~0.4x the H200's memory bandwidth, so ~10-12 tok/s per
request at 4 slots (estimate, not measured), which at DeepSWE's ~70k output tokens per task would mean many agent timeouts
(as Nanbeige at 6-8 tok/s). On H200 ~25-30 tok/s per request is like the DeepSeek GGUF rows (32-36), which run DeepSWE fine.
Full sabi evals NOT queued (user decision pending). #63 first launch: rq-tb21-pi-nemogsq-iq3s (job 6b2ee28fb24e6835cb69b426,
RTX, 21:39): 4 x 262144 fits on the RTX PRO 6000, b13464 build, preflight keep, 50-110 tok/s per request, 22 trials through
the verifier by 22:27. The other rq specs wait for RTX GPUs (15/15).

22:00-22:50 (overnight decisions; PRs #115, #117 merged). OFF: queue_suites OFF_KEYS (exact queue keys, state "off", boards still
read finished results): rep3-tb21-pi__gsq-q3kxl, __muse15mag-iq2xxs, __qwen4-exl3 (user "Yes": outside the index top 30) and
rep3-tb21-pi__qwen4-q8 (outside the top 30; ran all 88, archive uploaded, results/<job>.json from the live sync has 84 of 88; ERROR on
a 429 in the final sync, so it would have rerun from scratch). No rep2 spec of a row outside the top 30 is pending (rep2/rep3
DeepSWE parts of gsq-q3kxl, muse15mag-iq2xxs, qwen4-exl3 and their rep2 TB 2.1 were already running: left to finish).
FIX: rep3-deepswe-pi-fix (job rep3-deepswe-pi-q38fn-q2-fix, h200): the 5 unscored q38fn-q2 3rd-attempt DeepSWE tasks (kombu-single-
active-consumer-priority, kombu-virtual-queue-dead-lettering, onedump-dump-encryption-pipeline, pebble-durability-wait-apis: sandbox
deaths; pwntools-tube-multiplexing: verifier timeout), all cpu-xl sandboxes (<scratchpad>/q38fn_q2_rep3_fix.json), priority.
nanb-deepswe-pi-fix (job nanb-deepswe-pi-nanb43-bf16v-fix, h200, same vLLM serving): Nanbeige BF16's 6 sandbox-death tasks
(<scratchpad>/nanb_bf16v_fix.json), cpu-xl; launched 22:27. Nanbeige Q4_K_M fixes not yet (24h limit hits 23:36-01:18).
UPLOADS: harbor_hf.run.final_upload retries the final sync + archive for FINAL_UPLOAD_HOURS (6), then parks the job dir in private
OpenEvals/harbor-upload-fallback (deferred/<traces repo>/<job>-<time>.tar.gz), logs "FINAL UPLOAD DEFERRED <path>" and exits 0, so a
finished run is never relaunched over 429s (jobs launched after PR #115 only). Push parked runs: `python -m harbor_hf.upload_fallback
push [--dry-run]` (moves them to pushed/). Check the fallback dataset now and then.
SABI (#82, pre-approved "full evals if its probe is clean and fast enough"; probe 6b2ee1fdb24e6835cb69af8e clean, 6/8 TB 2.1): row
sabi15-q8 (Q8_0, LoopRes build, 4 x 262144, JOB_FLAVOR h200, one GPU) added to rq-tb21-pi / rq-deepswe-pi (ROW_TASKS
row_tasks_rq.json + sabi15-q8, 4 parts). Jobs rq-tb21-pi-sabi15-q8, rq-deepswe-pi-sabi15-q8-<n>. Board: Sabi-Noema-1.5, org sabicap
(NEW ORG: publish helper adds logo/colour/display name at first publish), base Qwen3.8-27B (LoopRes R=2 fine-tune), quant Q8_0,
Apache 2.0; add sabi15-q8 to SUITE_ROWS["rq-tb21-pi"] at publish.
Swaps (swap_night.sh, then swap_sabi.sh; rebuild_submit_wt.sh backup .bak-night: build lines nanb-deepswe-pi-fix, rep3-deepswe-pi-fix,
submitted right after nanb-deepswe-pi / nemogt-deepswe-pi-fix): 22:26 controller 6b2eed971ba84414f294370a (dry 6b2eed6a), then
NEW CONTROLLER 6b2ef227b24e6835cb69d372 (dry 6b2ef1fa1ba84414f2943d50; sources peg/ac2 6b2be735, ora-puli 6b2c399f, puli15 TB 2.1
6b2d55f0 + the dry; 396 specs, request ~224 KiB), READY, sources retired. H200 50/50, RTX 15/15 at 22:46.

00:38 CHECK (2026-12-26, helper; Space 5ba5f2ff, built from 69ff9edc; PR #119; scripts <scratchpad>/c0038). PUBLISHED: TB 2.1
rows Hy4.1-flash INT4 73.6 (87/88; upload landed 12-25 22:12 after the TB 429s), Nanbeige4.3-3B Q8_0 43.0 (86/88; 42 agent
time-outs, 40 count 0, 2 passed; row note extended), Nanbeige4.3-3B Q4_K_M 43.2 (88/88). Index: Hy4.1-flash #16 (DeepSWE 70.0,
TB 2.1 73.6, 71.8), Nanbeige Q8_0 #80 (10.8 / 43.0, 26.9); 88 ranked. Repeats that ended moved rows (e.g. NemoChonk MXFP4
75.35 -> 76.3, Muse Unc. Q4_K_M 70.3 -> 71.4, Qwen4 NVFP4 64.6 -> 62.9, Magnitude IQ2_XXS 62.55 -> 59.8, Qwen4 Q8_0 61.25 -> 62.1
with its rep3 TB 2.1 graded from the archive). TB 4.1: Qwen4 pi-adapted Q8_0 6.0 -> 5.0 and Inkling IQ1_S r2 landed. Ties + speed
rebuilt; Hy4.1 model note updated. Light/dark local and live: no JS errors; all published files equal HEAD.
NANBEIGE TB 2.1 RERUNS: nanbf16-tb21 q8 (6b2dc45d) and q4km (6b2d9d26) had finished all 88 and uploaded their archives (22:10 /
22:14), then ended in ERROR (exit 1, old code without final_upload), so the controller relaunched both from scratch (6b2eea27,
6b2eeb10) and their live syncs overwrote results/<run>.json. Decision: OFF_KEYS (PR #119), reruns cancelled after the swap,
results/<run>.json restored from runs/<run>.tar.gz (harbor_hf.live.summarize on the extracted archive, model_revision kept;
c0038/tools/restore_results.py). Same for rep3-tb21-pi-qwen4-q8 (84 -> 88 of 88). The reruns' few traces stay under traces/<run>/.
The q4km TB 2.1 run was NOT cut by the 24h limit (88/88 graded): no TB fix needed.
GLM-5.4 REPEATS BROKEN: rep2/rep3 DeepSWE (16 jobs x 16 requests on Modal at once) lost 28 / 38 trials to provider 429s (Pi's last
reply = the 429 error; the verifier graded the unfinished work 0): rep2 42.7%, rep3 35.8% vs 55.5% in attempt 1; the other trials
pass 57% / 55%. PR #119 lists them in benchmarks/server_error_trials.json (ungraded: rep2 82/113, rep3 71/113, so neither counts
yet) and reruns them: rep2glm/rep3glm-deepswe-pi-fix (jobs rep<n>-deepswe-pi-api-glm54-fix-<k>, 3 + 4 jobs, N_CONCURRENT=4,
cpu-basic, launched 01:33). GLM TB 2.1 repeats are clean (no 429s) and count (78.4 -> 78.8). Watch the fix runs for 429s.
NANBEIGE Q4_K_M DEEPSWE FIX: all 4 parts hit the 24h limit (last two at 01:18): 91/113 graded (7 passed). nanbq4-deepswe-pi-fix
(PR #119): the 22 ungraded tasks (<scratchpad>/nanb_q4km_fix.json), RTX PRO 6000, same serving, 3 jobs of <= 10 tasks
(nanb-deepswe-pi-nanb43-q4km-fix-1..3), sandbox-death tasks on cpu-xl; part 1 launched 01:33. Nanbeige BF16 DeepSWE fix
(6b2eedcd, h200) still running (1 trial scored at 00:40).
SWAP swap_0038.sh (backup rebuild_submit_wt.sh.bak-0038; build lines nanbq4-deepswe-pi-fix, rep2glm/rep3glm-deepswe-pi-fix):
NEW CONTROLLER 6b2f1948b24e6835cb6a33c7 (dry 6b2f191eb24e6835cb6a337d; sources peg/ac2 6b2be735, ora-puli 6b2c399f, puli15 TB 2.1
6b2d55f0 + the dry; 369 specs, request ~220 KiB), READY, sources retired, one controller. H200 50/50, RTX 15/15 at 01:52.
SCANS: busy slots 62% (130/209, 00:45). Idle > 1h: gap-tb41-pi-tcap-fp8-xhigh (6b2ed3a5, h200): vLLM busy 20:36-22:30, idle
since ~23:27, no PROGRESS/TRIAL line ever (its live sync never committed: 429/503 at ~22:30), harbor still running; left alone
(cancel = relaunch from scratch); if still no PROGRESS at 03:38, cancel and let it relaunch. rep3-deepswe qwen4-exl3-5,
rep3-tb21 nemo-mxfp4, rep2-tb21 muse15mag-iq2xxs: all trials done, finishing/uploading. TB traces 429s mostly over: commits
~1/min since 21:53, no job in final-upload retry at 01:20; hy41-tb41 and nemogt-tb41 nemo-q4-gt had 181 / 56 failed live syncs.
New ERRORs since 21:38: the two Nanbeige TB 2.1 runs (above), Nanbeige Q4_K_M DeepSWE parts 1-4 (24h limit), 2 sandboxes
OOMKilled (coq-block-bound TB 4.1, kombu-virtual-queue-dead-lettering DeepSWE), ~49 leaked cpu sandboxes from 12-24 21:48-
12-25 00:38 at the 24h limit. No harmful zero-score rows (scan_all: Puli TB 4.1 gap 0/10 and small Nanbeige rows, exempt).
AutomationBench: ab-probe qwen4-q8 DONE (job 6b2ee088): 53.0% (95% 47.3-58.6), partial credit 82.8, 300/300, 0 parse errors,
0 tasks without tool calls, 0 step-cap, 3.07 h on one RTX PRO 6000 (~98 tasks/h); API Qwen4 row 53.3 at high effort (local runs
use default effort, user 21:30). dsf-q2kxl (h200x2): ~45/300 after ~4.4 h (~10-12/h -> ~25-30 h, ~55 H200-h), parse_errors 0, pass
so far ~0.65 (progress bars); nanb43-bf16v: ~36/300, parse_errors 0. Both probes clean so far. AutomationBench top-30 NOT
queued: GPUs full, ~270 specs pending (H200 ~77 incl. 42 h200x2, RTX 200 incl. ~160 rep2/rep3 DeepSWE parts): no kind runs dry
within ~2 h. Requests: rq-tb21 nemogsq-iq3s 67/88, nemogsq-iq2xxs 72/88, qwen4ora-2p6 39/88; sabi15-q8 TB 2.1 18 done in 2.5 h
(16 passed, 2 agent time-outs; ~7 tasks/h -> ~12 h), DeepSWE parts 3-6 trials each in 2.5 h (~12 h per part), 17-25 tok/s per
request at 3-4 in flight, preflight keep on all. When they publish: SUITE_ROWS["rq-tb21-pi"] += the rows; new orgs
(oracomputing "Ora Computing", sabicap) need logo/colour/name.

03:38 CHECK (2026-12-26, helper; Space 26767a80, built from 5ba5f2ff; PRs #120, #121; scripts <scratchpad>/c0338). PUBLISHED:
DeepSWE Nanbeige4.3-3B BF16 (vLLM) with its fix run (6b2eedcd): 19/113 = 16.8%, 113/113 graded (29 agent time-outs, all graded 0),
80.9 H200-h incl. the fix job (costs_pigpu/tokens key PI-NANB43-BF16 recollected over all 5 jobs; no other key changed); live
results.json kept except that row (grade_results_json would have reset GigaChat's hand-set unscored_tasks). TB 2.1 (PR #120,
SUITE_ROWS rq-tb21-pi += nemogsq-iq3s, nemogsq-iq2xxs): NemoChonk GSQ-RCO IQ3_S 86.4 (#3 on the board), IQ2_XXS 81.8, 88/88 each,
ISTA-DASLab (logo/colour already there); board only, DeepSWE still running (iq3s part 4, iq2xxs parts 1-4). Index: Nanbeige BF16
#78 (16.8 / 47.1, 31.95); NemoChonk UD-Q4_K_XL 75.95 -> 76.4 (#6; DeepSWE att. 2, TB 2.1 att. 2-3), UD-Q8_K_XL 74.15 -> 74.45 (#9,
TB 2.1 att. 2); 89 ranked. index.html: Nanbeige BF16 row note (113/113), NemoChonk GSQ-RCO model note. Ties + speed rebuilt; light/dark
local and live: no JS errors; all published files equal HEAD. NOTE for builders: copy <scratchpad>/wt/queue into the build worktree
first (without it the dsfgsq TB 2.1 rows lose their runs). Not published yet: Nanbeige Q4_K_M DeepSWE (fix parts 1-3 running), GLM
rep2/rep3 fixes (rep2 91/113, rep3 90/113 graded; 2 + 2 fix jobs running), q38fn-q2 rep3 (already counted at 00:38), qwen4ora-2p6 /
sabi15-q8 TB 2.1 (59 / 34 of 88), TB 4.1 gaps (all running).
FIX (PR #121): NemoChonk MXFP4 rep2 DeepSWE ended at 109/113 graded (kombu x2 + pebble sandbox deaths, langchain verifier timeout):
suite rep2-deepswe-pi-fix, job rep2-deepswe-pi-nemo-mxfp4-fix (h200, vLLM high, 4 tasks on cpu-xl, priority;
<scratchpad>/nemo_mxfp4_rep2_fix.json). Swap swap_0338.sh (rebuild_submit_wt.sh backup .bak-0338: build line + submit after
rep3-deepswe-pi-fix): NEW CONTROLLER 6b2f3f82b24e6835cb6a890a (dry 6b2f3f581ba84414f294e86b; sources peg/ac2 6b2be735, ora-puli
6b2c399f, puli15 TB 2.1 6b2d55f0 + the dry; 340 specs, request ~219 KiB), READY, sources retired, one controller. Other ended
repeats under the minimum: qwen4-exl3 rep3 DeepSWE 109 and gsq-iq3xxs rep3 TB 2.1 78 (outside the top 30: left).
SCANS: H200 50/50, RTX 15/15; busy slots 61% (140/229, 56 jobs). gap-tb41 tcap-fp8-xhigh (6b2ed3a5) is NOT stuck: 48/50 trials
done (45 scored, 4.4%), idle at the end: left to finish (no cancel). Idle > 1h: gap-tb41-pi-puli15 (6b2ed3a6): 10/50 done (all 0),
4 trials started ~00:10 with no model request since (vLLM 0 running): watch; if still no trial by 06:38, cancel and let it relaunch.
hy41-tb41 (6b2e55e2): 34/50 after 16 h, 24h limit at ~11:39 -> may be cut (needs a fix suite then). rep2-deepswe dsfgsq-iq2xxs-6:
13 done, idle (finishing). New ERRORs since 00:38: none in queue jobs beyond the known Nanbeige Q4_K_M parts 3-4 (24h); 21
leaked cpu-basic TB sandboxes from 12-25 00:46-03:39 at the 24h limit; one DeepSWE sandbox OOMKilled (pebble-durability-wait-apis).
GLM fix runs: no provider 429s (3 ended fix runs: every trial's last reply is stop/length; only Hub 429s on live sync). Queue
pending ~248 (H200: 19 h200 + 38 h200x2 jobs; RTX ~195): no kind runs dry within 3 h, nothing added.
AUTOMATIONBENCH probes: dsf-q2kxl (h200x2) ~78/300 after ~6.5 h (~12/h -> ~25 h wall, ~50 H200-h), pass ~0.65 so far; nanb43-bf16v
(RTX) ~58/300 (~9.5/h -> ~31 h), pass ~0.6; parse_errors 0 on both. qwen4-q8 done 53.0% (3.07 RTX-h). TOP-30 PLAN (recommendation,
NOT queued): API rows api-dsf, api-glm54 at default effort (no GPU). RTX PRO 6000, one per job: the 14 Muse/ThinkingCap rows
(muse15-q5km, -nvfp4, -q5kxl, gsq-iq3s/iq3xxs/iq2xs/iq2s, meta-nvfp4, ac-q4km/q8/iq3srco/iq3xxs, mag-iq3xxs, tcap-nvfp4-xhigh),
~3-5 RTX-h each (qwen4-q8 probe: 3.1) -> ~45-70 RTX-h. One H200 each: nemo-q4-gt, nemo-q8-gt, nemo-mxfp4, hy41f-int4, muse15-q8,
muse15-q4, q38fn-q4, q38fn-q2, ~3-10 H200-h each -> ~40-60 H200-h. h200x2: dsf-iq2xxs, dsf-iq1s, dsfgsq-iq2xxs, dsfgsq-iq1m,
dsfgsq-iq1s (dsf-q2kxl = the running probe), ~50 H200-h each -> ~250 H200-h. Total ~300 H200-h + ~60 RTX-h; the DSF rows are 80%
of it: the probe runs 6 domains x 1 task on 4 llama.cpp slots, so 6 slots (or 2 jobs of 3 domains) would cut their wall time.
Order: RTX rows first (cheap), then the single-H200 rows, DSF last. Requests: qwen4ora-2p6 TB 2.1 59/88, DeepSWE 4 parts running;
sabi15-q8 TB 2.1 34/88 (mean ~0.77), DeepSWE parts 8-17 scored each; nemogsq-iq2xxs DeepSWE parts 14-20 each.

06:38 CHECK (2026-12-26, helper; Space fb56a620, built from 26767a80; PR #122; scripts <scratchpad>/c0638). PUBLISHED: DeepSWE board
+ NemoChonk-Nano-95B-A7B GSQ-RCO IQ3_S 64.2% (70/109 graded; 4 tasks lost to sandbox deaths, fix queued) and IQ2_XXS 59.8% (67/112),
Qwen4 Ora 2.6bpw 53.6% (60/112), all RTX PRO 6000, 4 jobs each (viz/build_rows.py keys PI-NEMOGSQ-IQ3_S, PI-NEMOGSQ-IQ2_XXS,
PI-ORA-QWEN4-2P6; experts_gb 35.61 / 24.2 / 9.89 from the GGUF *_exps tensors; new costs/tokens keys only, nothing overwritten).
Ora needs a RUNS.json for grade_results_json (rq-deepswe-pi-qwen4ora-2p6-1..4: not in SUITE_ROWS yet). results.json = live rows
unchanged + the 3 appended (GigaChat's hand-set unscored_tasks kept). New org oracomputing ("Ora Computing", violet #5B2BE0/#A08CF7,
logo from its Hub avatar). TB 2.1: the NemoChonk GSQ-RCO rows link to their DeepSWE rows (no score change). Index (90 ranked):
NemoChonk GSQ-RCO IQ2_XXS joins #22 (59.8 / 81.8, 70.8); GLM-5.4 att. 2 counts (rep2 110/113 after its 429 fixes): 67.15 -> 68.0
(#25); NemoChonk MXFP4 att. 2-3 (111 each): 76.3 -> 75.15 (#8); DeepSeek GSQ-RCO IQ2_XXS DeepSWE att. 2: 77.4 -> 75.95 (#6);
NemoChonk UD-Q8_K_XL TB 2.1 att. 3: 74.45 -> 73.6 (#10); Qwen3.8-Flash-Next UD-Q4_K_XL TB 2.1 att. 3: 67.4 -> 67.95 (#26). index.html:
GSQ-RCO model note updated, Qwen4 Ora model note, GSQ-RCO IQ3_S row note. Ties + speed rebuilt. Light/dark local + live: no JS errors;
all published files equal HEAD. Not published: qwen4ora TB 2.1 (86/88, still running), sabi15-q8, Nanbeige Q4_K_M fix (parts 2-4/8 done),
TB 4.1 rows (gap tcap-fp8-xhigh and GLM ended at 47/50 -> fix queued).
FIXES (PR #122, overnight decision) + SWAP swap_0638.sh (rebuild_submit_wt.sh backup .bak-0638): rep2-deepswe-pi-fix += nemo-q8-gt
(rep2 109/113: gql, kombu x2, pebble; <scratchpad>/nemo_rep2_fix.json), rep3glm-deepswe-pi-fix2 (GLM rep3 108/113 after fix-1..4:
geo, kombu x2, scc, sqlfmt -> job rep3-deepswe-pi-api-glm54-fix-5; glm_rep3_fix2.json), rq-deepswe-pi-fix (nemogsq-iq3s, 4 tasks;
nemogsq_iq3s_fix.json), gap-tb41-pi-fix (api-glm54: cad-model, rs-archive-clone, vf2-speedup-networkx; tcap-fp8-xhigh: cad-model,
formal-crypto, layout-config-recreation2 -> jobs tb41-pv-<row>-fix; gap_tb41_fix.json). NEW CONTROLLER 6b2f676bb24e6835cb6ad94e (dry
6b2f6752; sources peg/ac2 6b2be735, ora-puli 6b2c399f, puli15 TB 2.1 6b2d55f0 + the dry; 301 specs, request ~214 KiB), READY,
sources retired, one controller; it launched the nemo-q8-gt, GLM fix-5 and GLM TB 4.1 fixes at once. Left: Qwen4 EXL3 rep3 109 (#39).
SCANS: H200 50/50, RTX 15/15; busy slots 68% (134/197, 50 jobs). gap-tb41 puli15 (6b2ed3a6) is NOT stuck: trial 11 ended ~06:35
(coq-block-bound, 8 h agent time-out), 1 request in flight; 11/50, all 0; it will hit the 24h limit ~20:35 -> fix then (no cancel).
gap-tb41 nemo-mxfp4 36/50 and rep3-tb21 quasar-q4xl 88/88 (finishing) idle but fine; hy41-tb41 43/50 (4 errored), 24h limit ~11:39.
New ERRORs since 03:38: no queue jobs; 8 leaked cpu-basic sandboxes at the 24h limit (created 12-25 04:11-06:20), 1 sandbox evicted
(50G ephemeral storage). TB traces: Hub 429s on live commits continue (hy41-tb41 185 lines), retried, results land. Queue pending
~220: RTX ~186, H200 28 h200x2 + fixes: no kind runs dry within 3 h, nothing added. AUTOMATIONBENCH probes: dsf-q2kxl ~117/300 after
~10 h (pass ~0.6), nanb43-bf16v ~92/300 (pass ~0.6). Requests: qwen4ora TB 2.1 86/88 (0.63); sabi15-q8 TB 2.1 49/88 (0.63), DeepSWE
part 3 done, parts 1/2/4 at 19/20/16 scored. When qwen4ora / sabi TB 2.1 end: SUITE_ROWS["rq-tb21-pi"] += the row (PR); sabi needs
org sabicap (fullname "Sabi"; avatar fetched to <scratchpad>/c0638/sabi_logo.txt) and a Qwen3.8-27B-tokenizer cost collect.

09:05 AUTOMATIONBENCH TOP 30 QUEUED (user 2026-12-26 ~07:30 "Sounds good": top 30 at each model's DEFAULT effort; ~07:40 "Yes":
ahead of the pending rep2/rep3 repeats, normal priority, fix + request/sabi suites still ahead). PR #123 (merged): suite ab-top30
(not priority, not diagnostic, JOB_TIMEOUT=48h, jobs ab-top30-<row>, private OpenEvals/automationbench-local-results), 29 rows =
ranks 1-30 of the live Space index.json (06:38 publish) minus dsf-q2kxl (#1: its ab-probe run 6b2ed90c counts). Settings = each
row's first Pi attempt (models.yaml, checked equal to the rep2/rq/hy41 DeepSWE specs): default effort, except nemo-mxfp4 at high
as in its Pi spec. Changes: 2-GPU DeepSeek rows serve 6 llama.cpp slots (1 per domain; KV + compressed state 0.87 GB/slot at
262,144, so +1.7 GB on 124-201 GB of weights in 192/282 GB); API rows run 6 requests at once (1 per domain). evals/api/local.py:
a row with no served model (API row) goes through the HF router as MODEL_ID:PROVIDER, billed via HF_BILL_TO like Pi. API rows:
OpenEvals/automationbench-results has DeepSeek (inferact-vllm) only at high and GLM-5.4 only at max (baseten), so both run here
at default effort (DeepSeek on inferact-vllm, GLM-5.4 on Modal, as their Pi runs). tcap-nvfp4-xhigh (now #31) and dsf-q2kxl not
queued. Order: cpu-basic api-dsf, api-glm54; RTX PRO 6000: muse15-q5km, muse15-nvfp4, muse15-q5kxl, muse15gsq-iq3s,
muse15meta-nvfp4, muse15gsq-iq3xxs, muse15gsq-iq2xs, muse15ac-q4km, muse15ac-q8, nemogsq-iq2xxs, muse15mag-iq3xxs,
muse15ac-iq3srco, muse15gsq-iq2s, muse15ac-iq3xxs; rtx-pro-6000x2: dsf-iq1s (its Pi flavor; may be slow vs the 48h limit: watch,
a rerun continues per domain); one H200: nemo-q4-gt, muse15-q8, nemo-mxfp4, nemo-q8-gt, hy41f-int4, muse15-q4, q38fn-q4, q38fn-q2;
h200x2: dsf-iq2xxs, dsfgsq-iq2xxs, dsfgsq-iq1m, dsfgsq-iq1s. Estimate ~200 H200-h + ~130 RTX-h (dsf-iq1s ~70 of it).
SWAP swap_0745.sh (rebuild_submit_wt.sh backup .bak-0745: build line ab-top30, submitted right before rep2-deepswe-pi): NEW
CONTROLLER 6b2f822db24e6835cb6b4c4b (dry 6b2f81ff1ba84414f295a23e; sources peg/ac2 6b2be735, ora-puli 6b2c399f, puli15 TB 2.1
6b2d55f0 + the dry; 314 specs, request ~215 KiB), READY, sources retired, one controller; it replaced 6b2f676bb24e6835cb6ad94e.
Launched at once: api-dsf 6b2f82631ba84414f295a4d0, api-glm54 6b2f82631ba84414f295a4d3 (both at the router, subset 16f725b25a1b),
nemo-q4-gt 6b2f82631ba84414f295a4d6, then muse15-q8, nemo-mxfp4, nemo-q8-gt, hy41f-int4 (H200). Only 2 RTX specs pending ahead of
ab-top30, so the RTX rows start as RTX GPUs free up. H200 49-50/50, RTX 15/15. Watch: vLLM rows' reasoning-history preflight
(hy41f-int4, nemo-mxfp4, muse15meta-nvfp4) with field reasoning_content; Modal/inferact 429s on the API rows.

09:47 2026-12-26: RULE (user): always compute memory figures (GGUF/EXL3 min_vram_gb + min_unified_gb, vLLM vllm_mem; KV_SPLIT entry for each new base model) before publishing a local row, so every eval appears on the memory charts. Nanbeige rows were published without them (fix + publish guard in progress). AutomationBench decision: limits analysis ($S/ab_limits_report.md) shows the 50-step cap/context cost 0-1 pt per run; recommended keeping auto-bench; ab-top30 paused pending the user's call on order vs repeats.

10:10 2026-12-26: NANBEIGE MEMORY FIX (user: "why is Nanbeige not on the intelligence pareto charts?"): its rows had no memory
figures. Space aa089acc (parent 93ff079c; results.json + tb21.json only): Nanbeige Q8_0 min_vram_gb 52.6 / min_unified_gb 53.2 at
262k (GGUF 3.89 GB core + 0.54 token_embd; KV 47.24 GB: looped, 22 layers x 2 passes = 44 KV layers x 8 x 128 x 2 x 2 B =
176 KiB/token, vLLM log agrees; KV_SPLIT already had it), BF16 vllm_mem 57.0 GB (results + tb21). At 32k/64k/128k: Q8 11.3 /
17.2 / 29.0, BF16 15.7 / 21.6 / 33.4 GB. Not on any frontier (KV cache dominates; LFM3 / Puli cover the low end). Also
experts_gb (GGUF *_exps) for 17 llama.cpp rows that had none (LFM3 x5, Muse 1.5 x7 = 0; GigaChat4 37.3 / 21.21, DeepSeek
GSQ-RCO IQ1_M 114.87 / IQ1_S 97.67 / IQ2_XXS 132.39): experts-in-RAM chart 53 -> 69 dots, DSF GSQ-RCO IQ2_XXS joins its
frontier at 8.1 GB. Scratchpad viz/build_rows.py KV_GB["Nanbeige4.3-3B"] = 47.24; viz/gguf_sizes.json PI-NANB43-Q8 / -Q4_K_M.
PR #124 (claude/memory-figures-guard): scripts/space_memory_check.py, vllm_memory.py Nanbeige checkpoint + KV, gguf_memory.py
preset. RULE: before every Space commit run `python scripts/space_memory_check.py <dir with new results.json, index.json,
index.html>` (or --space); it exits 1 naming ranked local rows without min_vram_gb/min_unified_gb (GGUF/EXL3), experts_gb
(llama.cpp), vllm_mem (vLLM), or a base model without KV_SPLIT. Add it to each check's publish.py. Warns (not fails): 3 ranked
index rows (Qwen4 QUASAR IQ2_S, Q2_K_XL; Qwen3.8-27B super-adapter Q8_0) have no results.json DeepSWE row, so the page drops them.

10:35 2026-12-26: AUTOMATIONBENCH WITH PI (user: "I'd prefer to run AutomationBench with pi too"). PR #128 (+ #129 archive
budget fix): evals/api/ab_pi.py, a drop-in for the auto-bench CLI that local.py runs when AGENT=pi (same subset 16f725b25a1b,
per-domain runs, result files, summary.json). Per task: fresh WorldState in a local HTTP bridge running each tool call with
auto-bench's own code (AutomationBenchEnv.update_tool_args/call_tool/error_formatter); fresh Pi 1.10.0 session with the 3 tools
as native Pi tools (evals/api/ab_pi_tools.ts: auto-bench's names/descriptions/schemas), --no-builtin-tools, the task's system
prompt verbatim; 50-response cap as auto-bench (the 50th response's calls are not run); Pi compaction at PI_CONTEXT_WINDOW;
empty/unparsed nudges; one tool result cut at 50,000 chars (AB_PI_TOOL_OUTPUT_CAP; the only overflow seen was a 351k-token tool
result); PI_MAX_TOKENS = AB_MAX_TOKENS 65536; grading = auto-bench's rubric.partial_credit. Export adds compactions, nudges,
truncated_tool_outputs, step_cap per task; health.json totals. Pi is installed in the job (agent_install). VALIDATION (CPU mock
replaying recorded auto-bench rollouts through Pi): 30 qwen4-q8 tasks (5/domain) same score / per-assertion / steps / tool calls
30/30; 3 Hy4.1 step-cap tasks identical (steps 50, calls 71/81/112); compaction, nudge, 5xx retry, router ids + bill-to header,
and a full local.py AGENT=pi run checked. Monitor (eval-jobs-monitor app.py, commit 6825247b): harness = AGENT first, so these
jobs show "pi". Job archive now 199,760 / 200,000 base64 chars: almost no headroom left.
PROBE: suite ab-pi-probe (priority, diagnostic): qwen4-q8 on 1 RTX PRO 6000, job ab-pi-probe-qwen4-q8, results in the private
OpenEvals/automationbench-local-results (compare: ab-probe-qwen4-q8 auto-bench 53.0% in 3.07 h). SWAP swap_abpi.sh
(rebuild_submit_wt.sh backup .bak-abpi: build ab-pi-probe, submitted after n2-probe): NEW CONTROLLER 6b2f97cd1ba84414f296443c
(dry 6b2f97a2b24e6835cb6bf1f4; sources peg/ac2 6b2be735, ora-puli 6b2c399f, puli15 TB 2.1 6b2d55f0 + the dry; 286 specs,
request ~222 KiB, code 7593a16e), READY, sources retired, one controller; replaced 6b2f92f5. The rebuild at HEAD also applied
the ab-top30 pause of PR #126 (12 launched rows run, 17 off). RTX 15/15 at swap time: the probe starts at the next free RTX.

09:38 CHECK (2026-12-26, helper; Space 497784ea, built on aa089acc; PRs #127, #130; scripts <scratchpad>/c0938). PUBLISHED: DeepSWE
NemoChonk GSQ-RCO IQ3_S with its fix run (rq-deepswe-pi-nemogsq-iq3s-fix): 71/113 = 62.8%, 113/113 graded (was 64.2 on 109;
RUNS.json <scratchpad>/c0938/runs.json names its 5 runs + Ora's 4). TB 2.1 (PR #127: SUITE_ROWS rq-tb21-pi += qwen4ora-2p6,
models.yaml precision 2-bit): Qwen4 Ora 2.6bpw 63.6 (88/88); its deepswe_model link set by hand (PR #130 adds deepswe_pi: true).
TB 4.1: GLM-5.4 gap 30.6 (49/50) and ThinkingCap FP8 xhigh 4.2 (48/50), both "rerunning" (tb41-pv-*-fix jobs still running);
vllm_mem copied from the TB 2.1 row. Index (92 ranked): NemoChonk GSQ-RCO IQ3_S #10 (62.8 / 86.4, 74.6), Qwen4 Ora #53 (53.6 /
63.6, 58.6); repeats: NemoChonk UD-Q8_K_XL DeepSWE att. 2-3 (73.6 -> 75.4, #7), GLM-5.4 att. 3 (68.0 -> 68.65, #26), Qwen4
Abliterated UD-Q2_K_XL TB 2.1 att. 3 (60.4 -> 60.15), QUASAR Q4_K_XL TB 2.1 att. 3 (60.25 -> 59.6). GUARD WARNING FIXED: Qwen4
QUASAR IQ2_S, Q2_K_XL and Qwen3.8-27B super-adapter Q8_0 were ranked on the index but had no Pi DeepSWE row in results.json (a
data gap: the Pi migration rows were never added to the board; the TB rows link to the terminus-2 rows like their siblings).
Added: 47.3% (52/110), 42.9% (48/112), 39.8% (45/113); score files <scratchpad>/final_v8_PI-{QUASAR-IQ2_S,QUASAR-Q2_K_XL,SA27-Q8_0}.md,
costs/tokens collected (27.6 / 33.3 / 31.7 H200-h; new keys only), viz/build_rows.py RUNS += the 3 keys (memory as the
terminus-2 rows, experts_gb copied: 11.1 / 11.68 / 0). space_memory_check.py: ok, no warnings (local and --space). GigaChat's
unscored_tasks and aa089acc's Nanbeige memory fields kept. Ties + speed rebuilt. Playwright local + live, light/dark desktop and
iPhone 13: no JS errors; all published files equal HEAD. Not published: sabi15-q8 (TB 2.1 71/88, DeepSWE parts 1/4 running),
Nanbeige Q4_K_M (98/113, fix parts running), Hy4.1 TB 4.1 (46/50, fix queued).
FIXES (PR #127) + SWAP swap_0938.sh (rebuild_submit_wt.sh backup .bak-0938; waited for the n2 and ab-pi swaps' locks): hy41-tb41-pi-fix
(Hy4.1 TB 4.1 ended 46/50: 3 sandbox deaths + atrx-vep-crispr Dockerfile replay; <scratchpad>/hy41_tb41_fix.json, job
tb41-pv-hy41f-int4-fix) and rep3-deepswe-pi-fix += nemo-q4-gt (rep3 109/113: 3 llama-server 503 "Loading model" + pebble sandbox;
<scratchpad>/rep3_fix_0938.json, job rep3-deepswe-pi-nemo-q4-gt-fix). NEW CONTROLLER 6b2f9b701ba84414f2964ecf (dry 6b2f9b57; sources
peg/ac2 6b2be735, ora-puli 6b2c399f, puli15 TB 2.1 6b2d55f0 + the dry; 284 specs, request ~221 KiB), READY, sources retired, one
controller (replaced 6b2f97cd); both fix jobs launched at once (6b2f9ba0, 6b2f9ba1).
SCANS: H200 50/50, RTX 15/15 (48-50 during the swap); busy slots 62% (120/194, 49 jobs). Idle: gap-tb41 nemo-mxfp4 (45/50,
finishing), rep2-deepswe dsfgsq-iq1m-6 (0 in flight), tcap-fp8-xhigh TB 4.1 fix (1 task left). gap-tb41 puli15 (6b2ed3a6): 20/50
finished, all 0, 1 trial at a time; hits 24h ~20:35 -> fix then. New ERRORs since 06:38: no queue jobs; ~25 leaked TB sandboxes at
the 24h limit (created 12-25 06:45-09:23), 1 OOMKilled (interleaved-vigenere). TB Hub 429s: rare (1 in the puli15 log). Queue ~205
pending (mostly RTX rep2/rep3 DeepSWE; h200x2 ~20; rep3-tb41-pi new): no kind runs dry within 3 h.
AUTOMATIONBENCH (progress from the per-domain bars, 6 x 50): api-glm54 DONE 55.67% (300/300, 0 errors, 0 empty, 0 provider 429s,
~1 h); api-dsf ~106/300, pass ~0.67, no 429s; nemo-mxfp4 ~191 (0.55), nemo-q4-gt ~102 (0.57), nemo-q8-gt ~83 (0.62), hy41f-int4 ~60
(0.66), muse15-q8 ~50 (0.59), muse15-q4 ~53 (0.60), q38fn-q4 ~38 (0.60), q38fn-q2 ~15, muse15-q5km / dsf-iq2xxs / dsfgsq-iq2xxs just
started; parse_errors 0 on all; reasoning preflight: hy41f-int4 and nemo-mxfp4 "keep (expected keep; reasoning_content)" ok,
muse15meta-nvfp4 not launched (ab-top30 held, PR #126). Probes: dsf-q2kxl ~148/300 (0.61), nanb43-bf16v ~111/300 (0.59).

11:01 2026-12-26: USER: AutomationBench runs with Pi ONLY ("I want to use Pi for them"). All auto-bench AutomationBench jobs (ab-top30, ab-probe) are being cancelled and switched off; ab-pi-top30 is queued ahead of the repeats once the ab-pi-probe shows the bridge works. Finished auto-bench results (api-glm54 55.67%, qwen4-q8 53.0%) stay as reference only.

11:10 2026-12-26: REPEATS FIRST + TB 4.1 ATTEMPT 3 (user ~10:00: "run more repeated attempts of models on DeepSWE and TB 2.1 and 4.1"
while the AutomationBench harness is undecided). PR #126 (merged): (1) ab-top30 held (AB_TOP30_HOLD in queue_suites.py): the 17 rows not
launched by ~10:00 built off via OFF_KEYS; 12 launched rows (api-dsf, api-glm54, nemo-q4-gt, muse15-q8, nemo-mxfp4, nemo-q8-gt, hy41f-int4,
muse15-q4, q38fn-q4, q38fn-q2, dsf-iq2xxs, muse15-q5km) left on. Superseded at 11:01 by the Pi-only decision (PR #131: all auto-bench specs
off; resume flag no longer relevant). (2) rep3-tb41-pi: TB 4.1 attempt 3 for the 13 top-30 rows (index.json of 2026-12-26) whose first TB 4.1
attempt is on the board with a score; all already have attempt 2 (tb41-pv2-<row>), so no rep2-tb41 jobs. Rows: dsf-q2kxl, api-dsf,
dsf-iq2xxs, dsf-iq1s, muse15-q8, muse15-nvfp4, muse15ac-q4km, muse15-q4, muse15ac-q8, muse15ac-iq3srco, q38fn-q4 (deferred: deferred_low.json),
muse15ac-iq3xxs, q38fn-q2. Specs = first attempt (tb41-pv / new2-tb41-pi / mag-tb41-pi; checked equal, <scratchpad>/rt41/cmp41.py) except
JOB_TIMEOUT=48h (first attempts often hit 24h). Skipped: muse15mag-iq3xxs (first attempt incomplete 47/50), rows without a published first
attempt (gap-tb41-pi / nemogt-tb41-pi rows, hy41f-int4, nemogsq-iq2xxs: add them to REPEAT_TB41 once published). build_tb_json reads
rep<n>-tb41-pi-<row>[-fix[-k]] as attempt n (attempt 2 only without a tb41-pv2 run), new field tb41_scored_r3; board rebuilt locally:
identical. API: only api-dsf (one cpu-basic job, 16 requests, inferact-vllm, as its first attempt); the queue has no per-provider cap.
Estimate from first-attempt GPU-hours (all jobs incl. relaunches/fixes): ~355 H200-h (dsf-q2kxl 100, dsf-iq2xxs 64, q38fn-q4 58, q38fn-q2 58,
muse15-q4 54, muse15-q8 20) + ~283 RTX-h (dsf-iq1s 127 on x2, muse15-nvfp4 47, ac-q4km 37, ac-iq3srco 25, ac-q8 24, ac-iq3xxs 24).
SWAP swap_rep41.sh (rebuild_submit_wt.sh backup .bak-rep41; build line rep3-tb41-pi; order ... n3nemo-tb41-pi rep2-deepswe-pi rep2-tb21-pi
rep3-deepswe-pi rep3-tb21-pi rep3-tb41-pi ab-top30 gapnanb-tb41-pi tb41-pv2-rest): built from 1714b08 (before #131/#132). NEW CONTROLLER
6b2f9f42b24e6835cb6c0768 (dry 6b2f9f18b24e6835cb6c06ca; sources peg/ac2 6b2be735, ora-puli 6b2c399f, puli15 TB 2.1 6b2d55f0 + the dry; 295
specs, request ~223 KiB), READY, sources retired, one controller; replaced 6b2f9b701ba84414f2964ecf. Launched rep3-tb41-pi__api-dsf
6b2f9f76b24e6835cb6c0816 at once. H200 50/50, RTX 15/15. Pending ahead of rep3-tb41 (11:15): rep2-deepswe 69 RTX, rep2-tb21 9 RTX, rep3-deepswe
85 RTX + 15 h200x2, rep3-tb21 15 RTX + 1 RTX x2. WARNING for the Pi-only swap: this controller still has the 12 auto-bench ab-top30 rows and
ab-probe ON (built before #131); cancelling those jobs before swapping to a #131 build makes it relaunch them (CANCELED < 3 tries = pending).

**2026-12-26 ~09:40-11:30: NEUTRINO-2 FIX + PROBE (user 2026-12-26: evaluate FermionResearch/Neutrino-2; rule: working fix first).**
Cause of the 12-24 "Body Timeout Error": fermion-research 0.3.16 decodes ONE conversation at a time and sends the SSE headers
before a request waits for the GPU; with 4 Pi agents per RTX at effort high a queued request got no bytes for >5 min (undici
300 s body timeout). FIX (PR #125, merged; no change to effort or sampling): fermion-research 0.3.37 decodes --parallel 4
conversations at once and writes `: keep-alive` SSE comments every 15 s while a streamed request waits or prefills.
scripts/serve_fermion.sh: 0.3.37, --kv fp16 (BF16 cache as before), --parallel N_CONCURRENT, the two tool-call rewrites new
since 0.3.16 OFF (FERMION_TOOL_ARGS_REPAIR=0: a call missing a required arg is regenerated; FERMION_TOOL_LOOP_CUT=0: repeated
arguments are cut back), job-long nvidia-smi peak, FERMION_PREBENCH_ARGS -> bench_openai.py --chat (new). Package checked
before use: Python serve path makes no outbound calls except the HF weight download; the GPU engine is compiled (.so, no
hostnames in its strings); it rewrites "Hermes Agent"/"Nous Research" system prompts and prefixes an identity line to a system
prompt not starting with "You are" (not Pi's case). Model repo: weights unchanged since 12-23 (card-only commits); the card's
chat_template SHA (e0246c3b, 9,552 B) is stale: the repo file and the package's bundled one are both 49a49856 (9,861 B).
Licence still Fermion Community 1.1 (evaluation by any organisation 30 days from 12-23 -> until ~2027-01-22; publishing
benchmark results allowed; publications must name Neutrino-2 and Fermion Research). Max context 131,072 (no 262K).
PROBE: suite n2-probe (priority, diagnostic; swap swap_n2.sh, rebuild_submit_wt.sh backup .bak-n2, controller 6b2f92f5 at 10:12,
dry 6b2f92c7, request ~216 KiB, READY, sources retired), job n2-probe-neutrino2 6b2f99d0b24e6835cb6bf904 (rtx-pro-6000, 10:45-11:23):
8 TB 2.1 sabi-probe tasks 7/8 = 87.5%, 8/8 scored, 0 errored, 0 Body Timeout Errors, 0 empty replies / unparsed nudges, 261 requests
served with no error lines in the server log; regex-log 0 (genuine fail); git-multibranch hit the agent timeout on a blocking python socket server it started
(scored 1.0). Reasoning history: preflight cannot render on fermion (no render endpoint); offline render of the served
(bundled, identical) template with reasoning_content (the field the server streams, Pi echoes) = keep. Speed: 1 request ~131
tok/s decode (server log; bench 117-138 at 16K/64K), 4 requests 65-68 tok/s each; batch stats over the run 173 tok/s aggregate.
Memory (BF16 cache, 131K): 0.3.16 1 conversation 19.1 GB at start; 0.3.37 4 conversations 29.4 GB at start, PEAK 34.7 GiB
(nvidia-smi, 247 samples) vs the card's "4.80 GB" (file size) / "131K in 6.3 GB" (Mac, 4-bit Compact cache); fermion doctor
itself says 14.5 GB free for one 131K conversation (11.3 GB 4-bit). Full first attempts NOT queued (orchestrator decides):
DeepSWE-113 in 4 parts + TB 2.1 on rtx-pro-6000, est. ~12-24 + ~6-16 RTX-h; TB 4.1 (~20 RTX-h) only if TB 2.1 >= 20%.

11:36 2026-12-26 (helper): AUTO-BENCH AUTOMATIONBENCH STOPPED (user ~11:00: "I want to use Pi for them"): AutomationBench is Pi-only
from now on. PR #131: AB_AUTOBENCH_OFF puts every ab-probe / ab-top30 spec (BENCHMARK=automationbench without AGENT=pi) in
OFF_KEYS, so no controller launches or relaunches one. SWAP swap_aboff.sh / swap_aboff2.sh (rebuild_submit_wt.sh backup .bak-aboff;
it now also builds ab-pi-top30 (PR #132) and submits it right before rep2-deepswe-pi, ahead of the rep2/rep3 repeats; built at
87f82c0 with #131/#132/#133): NEW CONTROLLER 6b2fa4fbb24e6835cb6c1760 (dry 6b2fa4e2; sources peg/ac2 6b2be735, ora-puli 6b2c399f,
puli15 TB 2.1 6b2d55f0 + the dry; 325 specs, request ~227 KiB), READY, sources retired, one controller (replaced 6b2f9f42).
CANCELLED after the swap (progress ~ from the per-domain bars, of 300): ab-top30 muse15-nvfp4 6b2f9255 (~73), dsfgsq-iq1s 6b2f9204
(~15), dsfgsq-iq1m 6b2f90c4 (~15), dsfgsq-iq2xxs 6b2f8f85 (~10), dsf-iq2xxs 6b2f8c58..fb64 (~16), muse15-q5km 6b2f8c58..fb62 (~93),
q38fn-q2 6b2f8995 (~129), q38fn-q4 6b2f86c0 (~138), muse15-q4 6b2f84d5 (~154), hy41f-int4 6b2f8434..58a0 (~191), nemo-q8-gt
6b2f8434..589d (~211), muse15-q8 6b2f83e5 (~137), nemo-q4-gt 6b2f8263..a4d6 (~236); ab-probe nanb43-bf16v 6b2edfac (~121),
dsf-q2kxl 6b2ed90c (~163). ab-top30 api-dsf (6b2f8263..a4d0) had COMPLETED just before. Partial results stay in the private
OpenEvals/automationbench-local-results; nothing deleted. Finished auto-bench results kept as REFERENCE ONLY: ab-top30 api-glm54
55.67%, ab-probe qwen4-q8 53.0% (and api-dsf, completed). Freed 19 H200 + 3 RTX filled at 11:32: 16 ab-pi-top30 rows (+2 API rows
on cpu-basic), rep3-tb41-pi muse15-q8, and rq-tb21-pi nemogsq-iq3xxs / iq2s / iq2xs on RTX; H200 50/50, RTX 15/15; no auto-bench
spec launched.

11:45 2026-12-26: NEMOCHONK GSQ-RCO OTHER QUANTS (user: "can we queue ...NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-GGUF (other quants)?").
PR #133: models.yaml nemogsq-iq3xxs / nemogsq-iq2s / nemogsq-iq2xs (GGUF_QUANT GSQ-RCO-<ID>; files
NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-{IQ3_XXS,IQ2_S,IQ2_XS}.gguf, 37.01 / 34.05 / 31.09 GB; 35.38 / 32.42 / 29.46 GB on the GPU
+ 1.61 GB BF16 embedding in RAM), same spec as nemogsq-iq3s / -iq2xxs (b13464 NemoChonk build, GGUF template, effort high,
card sampling, no MTP draft, 4 slots, one RTX PRO 6000; precision from the quant: 3-bit / 2-bit). Card licence unchanged
(mistral-5-ecosystem-open-weight-license), repo files unchanged since 2026-12-24 12:52. Added to _RQ: rq-tb21-pi (88) and
rq-deepswe-pi (113, 4 jobs each; <scratchpad>/row_tasks_rq.json += the 3 rows, all 113). runs.py: add the keys to
SUITE_ROWS["rq-tb21-pi"] as published. TB 4.1 later only if TB 2.1 >= 20%. viz/gguf_sizes.json += PI-NEMOGSQ-{IQ3_XXS,IQ2_S,IQ2_XS}
(ggufsize.py, headers); build_rows.py RUNS entries are added at publish (as PI-NEMOGSQ-IQ3_S, LC_RTX), DS_ALIAS/KV_SPLIT already
cover the base model.
The aboff swap (controller 6b2fa4fb, built at 87f82c0) already carried the rows; its order had rq before ab-pi-top30 and it
launched the 3 TB 2.1 jobs at 11:32 (rq-tb21-pi-nemogsq-iq3xxs 6b2fa5c7...6941, -iq2s 6b2fa5c7...6944, -iq2xs 6b2fa5c8...6948;
serving, 60-70 tok/s per request). SWAP swap_nemogsq.sh (reorder only, same queue files; rebuild_submit_wt.sh backup
.bak-nemogsq3): submit order now ... n3nemo-tb41-pi ab-pi-top30 rq-tb21-pi rq-deepswe-pi rep2-deepswe-pi ... NEW CONTROLLER
6b2fa7e2b24e6835cb6c1ff0 (dry 6b2fa7b6; sources peg/ac2 6b2be735, ora-puli 6b2c399f, puli15 TB 2.1 6b2d55f0 + the dry; 323 specs,
request ~224 KiB), READY, sources retired, one controller (replaced 6b2fa4fb). The 12 DeepSWE parts (rq-deepswe-pi-nemogsq-<q>-1..4)
wait behind ab-pi-top30's RTX rows. Estimate ~24 RTX GPU-h per row (TB 2.1 4.5-5.5 h + DeepSWE 4 x 4.3-5 h, as IQ3_S / IQ2_XXS),
~72 RTX GPU-h for the three.

**2026-12-26 ~11:40-12:10: NEUTRINO-2 FULL FIRST ATTEMPTS QUEUED (user: evaluate FermionResearch/Neutrino-2 once the probe is clean;
n2-probe clean at 11:23).** PR #134 (claude/neutrino2-full, merged 62c647a): suites n2-deepswe-pi (all 113, 4 jobs, ROW_TASKS
<scratchpad>/row_tasks_n2.json, 29/28/28/28) and n2-tb21-pi, row neutrino2 with the probe's settings unchanged (fermion-research
0.3.37, --kv fp16, --parallel 4 = N_CONCURRENT, effort high, 131K context / PI_CONTEXT_WINDOW 131072, stuck detector off,
FERMION_TOOL_ARGS_REPAIR=0, FERMION_TOOL_LOOP_CUT=0; no prebench), rtx-pro-6000, not priority. Jobs n2-tb21-pi-neutrino2 (30h),
n2-deepswe-pi-neutrino2-1..4 (24h). TB 4.1 only if TB 2.1 >= 20% (no suite yet). Board wiring: runs.py tb21 suites + DEEPSWE_ATTEMPT1
read n2-*; SUITE_ROWS["n2-tb21-pi"] = set() (add "neutrino2" at publish). models.yaml board: "Neutrino-2 1.45 bpw (fermion, high)",
engine fermion, precision 1-bit (4.80 GB / ~26.4B = 1.45 bpw, as Puli's ternary), org FermionResearch, family/base Inkling 2 Mini,
serving "fermion serve on RTX PRO 6000, 4 at a time".
MEMORY (user rule: every local eval on the memory charts): new engine -> new field fermion_mem (scripts/fermion_memory.py, same keys
as vllm_mem; describe() sets it on tb21/tb41 rows; `python3 scripts/fermion_memory.py RESULTS.json OUT.json` for results.json;
space_memory_check.py fails a fermion row without it, or a page without a fermion_mem path). FIGURE CHOSEN: the measured one-request
minimum, 19.1 GB VRAM = unified (nvidia-smi / server health at start, ONE conversation at 131,072 tokens, BF16 cache, RTX PRO 6000,
0.3.16, 12-24 job): weights 4.8 (download) + KV 4.5 (server kv_bytes 4,462,739,456, linear in context: 1.1 at 32K) + runtime 9.8
(rest). The highest of the one-conversation figures (0.3.37 4-conv start 29.36 GB -> ~16.0 for one; doctor 14.5 / 11.3 with 4-bit),
so not understated; the hover note gives all of them. Max context 131,072: kv.at caps the 262K view at 131K with "Its context tops
out at 131,072 tokens" (as Puli 1.5).
SPACE-SIDE (do at PUBLISH only, not yet): <scratchpad>/n2space/apply_n2_space.py IN OUT (anchored edits, fail loudly if the page
moved): ORG_COLORS FermionResearch ['#2A6478','#8CC3D6'] (white mark on dark slate-teal avatar), dsOrgName 'Fermion Research', dsLogos
(<scratchpad>/n2space/logo/logo48.png, its Hub avatar), dsMemParts/dsVllmMem read fermion_mem through dsMemVllm (measured note,
"fermion serve runtime" segment, no 0.0 embeddings segment), ENGINES + 'fermion', DS_ALIAS ['Neutrino-2 ', 'Neutrino-2'],
DS_ROW_CREDITS "Neutrino-2 by Fermion Research" (licence Fermion Community 1.1: publications name Neutrino-2 and Fermion Research).
Tested on live 497784ea (n2space/index.n2.html: JS syntax ok, card 19.1 GB at 262K/131K, 15.7 at 32K; space_memory_check ok).
At publish also add the DeepSWE row to viz/build_rows.py RUNS (engine fermion) and run fermion_memory.py on results.json.
SWAP (lock after aboff + nemogsq helpers; swap_n2full.sh, rebuild_submit_wt.sh backup .bak-n2full; first run killed by its 10-min
background limit inside submit_dry before any cancel, rerun as swap_n2full2.sh without rebuild): wt built at 092b0c2 (has #134, not
#135), n2-probe out of the submit list, n2-tb21-pi n2-deepswe-pi right after rq-tb21-pi rq-deepswe-pi (after the fix suites and
ab-pi-top30, ahead of rep2/rep3). NEW CONTROLLER 6b2fadd1b24e6835cb6c37ef (dry 6b2fada3; sources peg/ac2 6b2be735, ora-puli
6b2c399f, puli15 TB 2.1 6b2d55f0 + the dry; 325 specs, request ~225 KiB), READY 12:07, sources retired, one controller (replaced
6b2fa7e2). auto-bench specs all off (ab-probe 0, ab-top30 0 sent); AutomationBench specs on are AGENT=pi only. H200 50/50, RTX 15/15.
Ahead of n2 on RTX: ab-pi-top30's RTX rows, the 3 new rq quants (3 TB 2.1 + 12 DeepSWE parts), gap-tb41 RTX rows: first n2 launch
likely hours out. Estimate ~12-24 + ~6-16 RTX GPU-h.

**2026-12-26 ~12:40-12:45: MUSE-GLIMMER-1.5 ORA 3.1BPW / 2.5BPW QUEUED (user: "add oracomputing/Muse-Glimmer-1.5-30B-Ora-GGUF to
the queue").** Card (apache-2.0, base meta-models/Muse-Glimmer-1.5-30B, repo last changed 2026-12-22): "tested with llama.cpp
v1.2.0", no patch or custom build. GGUF headers: arch muse-glimmer, only stock k/i-quant tensor types (per-layer mix of IQ1_S..Q6_K;
"Ora" is an allocation, not a new format), embedded chat template byte-identical to the Unsloth / ISTA Muse 1.5 GGUFs (sha
ea996e9c...): the image's llama.cpp, as every Muse 1.5 GGUF row. DFlash-2 drafter (dflash-...-INT4-Q4_K.gguf, Meta's unmodified
file) is optional on the card and no Muse row uses a drafter: NOT loaded (GGUF_QUANT Ora-3.1bpw / Ora-2.5bpw matches only the
model file). Card flags not taken: -ctk/-ctv q8_0 and --top-k 64 (the Muse rows run f16 KV and --temp 1.0 --top-p 0.95, llama.cpp
top-k default; kept identical for comparability). PR #136 (claude/muse15-ora, merged f6c3139): models.yaml group
oracomputing/Muse-Glimmer-1.5-30B-Ora-GGUF, rows muse15ora-3p1 / muse15ora-2p5 (4 slots, rtx-pro-6000, board "Muse-Glimmer-1.5-30B
Ora" 3.1bpw 3-bit / 2.5bpw 2-bit, org oracomputing, deepswe_pi), added to _RQ (rq-tb21-pi 88 + rq-deepswe-pi 113 in 4 jobs;
<scratchpad>/row_tasks_rq.json += both, all 113; backup .bak-muse15ora). check_template --row: keep, as expected. Job archive was
200,248 with the rows: the Qwen4 Ora comment in models.yaml condensed -> 199,932. TB 4.1 later only if TB 2.1 >= 20%. Weights
<= 16 GB: small-model rule (runs to the end). Memory: viz/gguf_sizes.json += PI-ORA-MUSE15-3P1 (core 10.21 + input 0.51, file
10.74) and PI-ORA-MUSE15-2P5 (8.42 + 0.44, 8.88) (ggufsize.py, headers); build_rows.py RUNS + runs.py SUITE_ROWS["rq-tb21-pi"] at
publish (DS_ALIAS covers Muse 1.5). No probe: format not new (stock quant types, same arch/template); watch the first trials.
SWAP swap_muse15ora.sh (after the abpi-retry helper's swap; rebuild_submit_wt.sh unchanged, backup .bak-muse15ora): wt at f6c3139
(has #135 + #136). NEW CONTROLLER 6b2fb61cb24e6835cb6c4cec (dry 6b2fb5ee; sources peg/ac2 6b2be735, ora-puli 6b2c399f, puli15
TB 2.1 6b2d55f0 + the dry; 333 specs, request ~225 KiB), READY 12:42, sources retired, one controller (replaced 6b2fb212).
auto-bench specs all off. H200 50/50, RTX 15/15. Jobs rq-tb21-pi-muse15ora-{3p1,2p5} (after ab-pi-top30's RTX rows, ahead of the
12 nemogsq DeepSWE parts), rq-deepswe-pi-muse15ora-{3p1,2p5}-1..4 (after those). Estimate ~20-25 RTX GPU-h per row (TB 2.1 ~4-5 h
+ DeepSWE 4 x ~4 h), ~45 for both.

12:58 2026-12-26: AUTOMATIONBENCH WITH PI, first numbers. ab-pi-top30 (PR #132) launched at 11:29-11:32 with the aboff swap
(controller 6b2fa4fb), before the probe gate. Probe ab-pi-probe-qwen4-q8 (6b2fa3b6, 1 RTX PRO 6000): 87/161 = 54.0% at 12:56
(auto-bench 53.0%), all 6 domains 46-65%, 0 compactions, 0 empty / unparsed / error stops, parse_errors 0, reasoning preflight
keep; ~110 tasks/h (auto-bench ~98/h). DONE: api-glm54 167/300 = 55.67% (auto-bench 55.67%), nemo-mxfp4 164/300 = 54.67%
(auto-bench 53.7%). api-dsf (inferact-vllm) ended 11/300 tasks on 429 admission_queue_full after Pi's default 3 x 2 s retries:
PR #135 (Pi retry 12 tries, 4 s doubling to 120 s; a task still ending on a 429 reruns), checked against the router; SWAP
swap_abretry.sh (backup .bak-abretry) -> controller 6b2fb212 (READY, retired; replaced 6b2fadd1, then by muse15ora 6b2fb61c at
f6c3139). The old api-dsf job (6b2fa52c) had already uploaded all 300 tasks when cancelled, so its relaunch (6b2fb66b)
only re-summarised: api-dsf 61.0% WITH those 11 tasks scored 0 (needs a rerun of ab-pi-top30-api-dsf on the fixed code
for a clean number, ~1 h of API calls). Other rows so far: hy41f-int4 62% (125), nemo-q8-gt 59% (147), muse15-q8 59% (99),
nemo-q4-gt 57% (167), muse15-q4 56% (124), q38fn-q4 55% (104), q38fn-q2 54% (108), DeepSeek h200x2 rows 12-20 tasks each.

12:38 CHECK (2026-12-26, helper; Space 9d3fb5c6, built on a762efad; PR #137; scripts <scratchpad>/c1238; yesterday's c1238 moved to
c1238_1225). PUBLISHED: DeepSWE Nanbeige4.3-3B Q4_K_M 7.2% (8/111 graded; nanb-deepswe-pi-nanb43-q4km-1..4 hit the 24h job limit,
no archives, read from traces/; + nanb-deepswe-pi-nanb43-q4km-fix-1..3), costs/tokens collected with viz/collect_pigpu_tr2.py
(122.3 RTX GPU-h over all 7 jobs; new key PI-NANB43-Q4_K_M only), viz/build_rows.py RUNS += PI-NANB43-Q4_K_M (LC_RTX, 2.79 GB),
memory 51.1 / 51.5 GB (looped KV cache at 262k), experts_gb 0. Index (93 ranked): Nanbeige Q4_K_M #86 (7.2 / 43.2, 25.2);
repeats that ended: DeepSeek-V4.1-Flash GSQ-RCO IQ1_M DeepSWE att. 2 (69.6; 71.7 -> 70.4, index 73.35 -> 72.7, #14 -> #15) and
IQ1_S att. 2 (60.2; 66.4 -> 63.3, 66.7 -> 65.15, #29 -> #30). TB 2.1: Nanbeige Q4_K_M row links its DeepSWE row. TB 4.1: Muse 1.5
Q8_0 attempt-3 tasks so far (29.0 -> 29.7, running). index.html: time-limit note for the Q4_K_M row (DeepSWE 54 of 113 trials, TB
2.1 40 of 88). Memory guard ok (local + --space), GigaChat unscored_tasks kept, all published files equal HEAD, Playwright local +
live light/dark desktop and iPhone 13: no JS errors (the hover check found no hover target for the row). Not published: sabi15-q8
(TB 2.1 86/88 still running at 61.6%; DeepSWE 4/4 parts done, 111/113 scored, 41.4%), Hy4.1 TB 4.1 fix (running), nemo-q4-gt
rep3 DeepSWE fix (queued again, below).
BROKEN EVAL (PR #137, merged cfff0ee): rep3-tb41-pi-api-dsf (DeepSeek-V4.1-Flash API TB 4.1 attempt 3, 16 requests on
inferact-vllm, started 11:05) ended 46 of 49 trials on provider 429 admission_queue_full (upstream shared pool, also used by
ab-pi-top30 api-dsf) after Pi's default retries; the verifier graded the unfinished work 0 (4.1% vs ~43%). Whole run (50 tasks) in
server_error_trials.json (ungraded; the board leaves it out). Rerun: suite rep3-tb41-pi-fix, job rep3-tb41-pi-api-dsf-fix
(cpu-basic, 4 requests, all 50 tasks, FIX_TASKS <scratchpad>/rep3_tb41_apidsf_fix.json) launched 13:02 (6b2fbad9). pi_agent.py: a
session ending on a 429 now raises ModelServerError (rerun, else ungraded). The old job (49/50) was left to finish (a cancel
would relaunch it). BROKEN FIX JOB: rep3-deepswe-pi-nemo-q4-gt-fix ERRORed 3x (10:49-10:54) on "Tasks not found in deep-swe": the
FIX_TASKS file had "sql-formatter-bigquery-pipe-form"; <scratchpad>/rep3_fix_0938.json corrected (…-formatting), RESET_DEFAULT
(repo + cons/gpu_queue.py, backup .bak-c1238) forgets the 3 ERROR jobs; waits for an H200 (priority).
SWAP swap_c1238.sh (rebuild_submit_wt.sh backup .bak-c1238: build rep3-tb41-pi-fix, submitted after rep3-deepswe-pi-fix; waited
for the muse15ora swap's lock): NEW CONTROLLER 6b2fbaa4b24e6835cb6c5a18 (dry 6b2fba89; sources peg/ac2 6b2be735, ora-puli
6b2c399f, puli15 TB 2.1 6b2d55f0 + the dry; 333 specs, request ~225 KiB), READY 13:01, sources retired, one controller (replaced
6b2fb61c). H200 50/50, RTX 15/15 (14/15 at 12:40 during the muse15ora swap).
SCANS: busy slots 68% (145/214, 48 jobs). Idle: gap-tb41-pi-fix tcap-fp8-xhigh (0 in flight, 1 task left), gap-tb41 nemo-mxfp4
(47/50, 0 in flight), muse15gsq-iq2s 12%, hy41 TB 4.1 fix 21% (1 task). Low scores: no deferral; watch gap-tb41 tcap-nvfp4 (0/20)
and puli15 (1/22, 24h ~20:35, fix then). No auto-bench ab-top30/ab-probe job running. No new orchestrator ERRORs besides the 3 above.

13:25 2026-12-26: AUTOMATIONBENCH WITH PI, api-dsf 429 FIX (PR #138). ab-pi-top30-api-dsf (300/300, 61.0%) had 11 tasks whose
rollout ended on an inferact-vllm 429 (admission_queue_full) after Pi's old 3 short retries (10 scored 0; operations.fleet_
vehicle_maintenance scored 1.0 anyway, rerun too): hr.benefits_open_enrollment_processing, hr.job_posting_distribution,
marketing.campaign_launch_checklist, operations.{confluence_gmail_policy_notice, compressed_gas_cylinder_tracking,
vendor_compliance_audit, fleet_vehicle_maintenance, sensor_monitoring_alert}, sales.{historical_context_pipeline_report,
event_to_opportunity_pipeline}, support.zendesk_freshdesk_sync. Only those rerun (PR #135 retries), as suite ab-pi-top30-fix
(FIX_TASKS <scratchpad>/abpi_dsf_fix.json; TASKS -> evals/api/local.py only_tasks), job ab-pi-top30-api-dsf-fix, cpu-basic,
priority, a NEW folder of OpenEvals/automationbench-local-results; the original folder is untouched. Merge: evals/api/ab_merge.py
ab-pi-top30-api-dsf --upload (fix results replace those task names, as DeepSWE -fix) -> ab-pi-top30-api-dsf-fix/attempt-1/
merged-summary.json. Other rows (check.sh, 13:00): no task ended on a 429 / provider / bridge error (api-glm54 and nemo-mxfp4
done 300/300 all stop; running rows all stop/tool_calls, no harness errors); nothing else to fix. Archive budget: the test read
200,152 on a fresh checkout; comments condensed in local.py, models.yaml (Hy4.1, Nanbeige), run.py, pi_agent.py: 199,720.
SWAP swap_abfix.sh (rebuild_submit_wt.sh backup .bak-abfix: build ab-pi-top30-fix, submitted FIRST; the submit line now starts
"submit ab-pi-top30-fix nemotpl-deepswe-pi": later swap scripts grep 'submit ab-pi-top30-fix nemotpl.*tb41-pv2-rest'):
NEW CONTROLLER 6b2fbfe91ba84414f296b5a1 (dry 6b2fbfbb; sources peg/ac2 6b2be735, ora-puli 6b2c399f, puli15 TB 2.1 6b2d55f0 +
the dry; 334 specs, request ~225 KiB), READY 13:24, sources retired, replaced 6b2fbaa4. Fix job 6b2fc022b24e6835cb6c685b
launched 13:24.
13:45 2026-12-26: ab-pi-top30-api-dsf-fix (6b2fc022) COMPLETED: 11/11 tasks, all ended on a model stop (3 rode out 429s on the
new retries), 8/11 passed. Merged (evals/api/ab_merge.py --upload -> ab-pi-top30-api-dsf-fix/attempt-1/merged-summary.json):
api-dsf AutomationBench with Pi = 63.3% (190/300, CI 57.7-68.6, partial credit 89.8; was 61.0% with the 429 losses).
14:30 2026-12-26: JOB ARCHIVE HEADROOM (PR, branch claude/archive-budget-headroom). Jobs' code archive (CODE_B64_*, also sent
once in the controller request) is now built by scripts/job_archive.py (launch_job.sh runs it): the same git archive of
scripts/job_archive.txt, with Python comments / function+method docstrings / module docstrings of modules that don't read
__doc__ blanked, and whole-line shell (outside heredocs) and YAML comments blanked; line numbers and columns unchanged, each file
checked (syntax tree, bash declare -f, YAML load) or shipped as is. models.yaml, models.py and deferred_low.json no longer ship
(only the queue build and board scripts read them). Shipped: 198,376 -> 136,384 base64 chars; budget still 200,000
(tests/test_job_archive.py now measures the real payload). Notes no longer cost budget: write comments and docstrings where
they help, in the files themselves (nothing was moved out; no comment trimming needed). Next controller swap picks it up.

15:38 CHECK (2026-12-26, helper; Space c9567e8c, built on 9d3fb5c6; PRs #140, #141; scripts <scratchpad>/c1538; yesterday's c1538 moved to
c1538_1225). PUBLISHED: Sabi-Noema-1.5 Q8_0 (Space request #82, sabicap/sabi-noema-1.5-GGUF, llama.cpp cbe28bb3c + the card's LoopRes
patch, one H200 per job): DeepSWE 41.4% (46/111 graded; rq-deepswe-pi-sabi15-q8-1..4, no fix job; score file final_v8_PI-SABI15-Q8_0.md;
41.7 H200-h collected with viz/collect_pigpu_tr2.py and the Qwen3.8-27B tokenizer <scratchpad>/tok/SA27; new key PI-SABI15-Q8_0 only in
costs_pigpu/tokens/gguf_sizes), TB 2.1 60.9 (87/88; PR #140 SUITE_ROWS rq-tb21-pi += sabi15-q8), index #67 (51.15). New org sabicap:
logo (<scratchpad>/c0638/sabi_logo.txt), colour #5C5A3E / #CFCCB0, name "Sabi"; DS_ALIAS "Sabi-Noema 1.5". MEMORY: base_model stays
Qwen3.8-27B, but LoopRes keeps a second KV + DeltaNet state for layers 16-47 (24 attention layers = 96 KiB/token): PR #140 adds
gguf_memory.py --kv sabi-noema-1.5 (25.99 GB at 262k); viz/build_rows.py KV_KEY override -> 54.8 / 56.1 GB, experts_gb 0; index.html
KV_SPLIT 'Sabi-Noema-1.5' {lin 25.77, fix 0.22} and MEM_MODEL_BASE (run-name prefix -> KV_SPLIT key, checked first in memBase):
32k context shows 32.3 GB (Qwen3.8's slope would give 38.8). Row note: TB 2.1 28 of 87 graded trials hit the agent time limit
(~22 tok/s per request at 4 in flight), DeepSWE 8/111. Model note: Sabi-Noema-1.5 runtime (card's patch, stock llama.cpp / vLLM run
one pass). Repeats that ended: NemoChonk UD-Q4_K_XL DeepSWE att. 3 + its fix (68.0 -> 67.0, index 76.4 -> 75.9, #5 -> #6); Qwen4
GSQ-RCO IQ3_XXS TB 2.1 att. 3 (64.8 -> 65.5, 60.3 -> 60.65). TB 4.1: GLM-5.4 gap fix done (30.0, 50/50), ThinkingCap FP8 xhigh fix
done (4.1, 49/50), attempt-3 tasks so far (DeepSeek FP8 API 44.0, Muse 1.5 Q8_0 / UD-Q4_K_XL, Q38FN UD-Q2_K_XL). Index 94 ranked.
Memory guard ok (local + --space); GigaChat unscored_tasks kept; all published files equal c9567e8c; Playwright local + live,
light/dark desktop + iPhone 13: no JS errors, Sabi hover card 27.3 + 26.0 + 1.5 = 54.8 GB. LESSON: copy the shipped queue files
(<scratchpad>/wt/queue/*.json) into the builder worktree BEFORE build_tb_json / build_index_json: without them the part-split rows
(DeepSeek GSQ-RCO n3-tb21-pi-*-1..4) read no runs and show "queued".
NOT PUBLISHED: Hy4.1-flash INT4 TB 4.1 (PR #140 SUITE_ROWS hy41-tb41-pi += hy41f-int4): 47/50 graded (12.8%); retro-console-soc and
vf2-speedup-networkx lost to "HF sandbox unreachable" and cad-model to RewardFileNotFoundError in BOTH tb41-pv-hy41f-int4 and its -fix.
index.html Hy4.1 note now says so ("joins that board once they are graded"). TODO next swap: a second rerun needs a new run name
(e.g. tb41-pv-hy41f-int4-fix-2) AND runs.first_attempt_runs reading tb41-pv-<row>-fix-<n>; combine with the rep3 DeepSWE fix of
dsfgsq-iq2xxs (part 6: koota-query-predicates VerifierTimeoutError, sqlite-utils-safe-import-checkpoints pending) once part 6 ends.
LOW SCORES (PR #141, effective at the next swap): deferred_low tb41 += tcap-nvfp4 [3.6, 28] (gap-tb41 ThinkingCap NVFP4 1/28, over
16 GB). Puli 1.5 TB 4.1 (1/25, 4%): small model (7.6 GB), runs to the end (24h ~20:35, fix then). No cancels.
IDLE (coordinator ~15:45): gap-tb41 nemo-mxfp4 49/50, last task vpp-loss-divergence (sandbox 6b2f7a2b since 08:26) blocked on a long
command, ends at its 28800 s limit ~16:26; rep3-deepswe dsfgsq-iq2xxs-6 13/14, sqlite-utils trial blocked, ends by ~16:52 (13500 s);
rq-tb21 nemogsq-iq2s finished 88/88 (79.55%), exiting. Left to end on their own (a swap + cancel saves < 30 min).
GPU H200 50/50, RTX 15/15 (15:44). Busy slots 68% (127/186, 45 jobs). AutomationBench with Pi (check.sh): see the 15:38 report.
DeepSeek API TB 4.1 att. 3 rerun (rep3-tb41-pi-api-dsf-fix): 26/50, 38.5%, 0 errors, no 429s; publish when done.

18:07 2026-12-26: AutomationBench leaderboard (separate tab, not in the index): proposed; USER: not yet, the user is reaching out to Zapier first. Do not publish AutomationBench scores anywhere until the user says so. Runs (ab-pi-top30) continue privately.

18:38 CHECK (2026-12-26, helper; Space 12728611, built on c9567e8c; PR #142; scripts <scratchpad>/c1838, yesterday's c1838 moved to
c1838_1225). PUBLISHED (results.json unchanged, not uploaded): TB 2.1 board += NemoChonk GSQ-RCO IQ3_XXS 81.8 (88/88, #8), IQ2_XS 81.6
(87/88, #9), IQ2_S 79.5 (88/88, #14) (PR #142 SUITE_ROWS rq-tb21-pi; DeepSWE parts running, so unranked on the index; no build_rows
RUNS yet: add PI-NEMOGSQ-IQ3_XXS/IQ2_S/IQ2_XS (gguf_sizes entries exist) when their DeepSWE is published). TB 4.1 board += NemoChonk
MXFP4 (vLLM, high) 34.7 (49/50, gap run ended 16:30, cad-model RewardFileNotFoundError), Muse 1.5 UD-Q5_K_M 26.5 (49/50) and NemoChonk
UD-Q4_K_XL GGUF template 26.0 (50/50): all three had ended earlier but were never on the board. Attempt-3 tasks so far (DSF Q2_K_XL
39.3, IQ2_XXS, FP8 API 43.7). Index: DSF GSQ-RCO IQ2_XXS 75.95 -> 76.2 (#5, rep3 DeepSWE 112/113), IQ1_M 72.7 -> 73.05 (#14); 94
ranked. index.html: NemoChonk GSQ-RCO note covers the 3 new quants. Memory guard ok (local + --space); all published files equal
12728611; Playwright live light/dark desktop + iPhone 13: no JS errors, hover card IQ3_XXS 81.8 88/88 RTX PRO 6000. LESSON: the c1538
tools hard-code "scratchpad/c1538" (no trailing slash): sed that whole string when copying, else filter_tb diffs against old live files.
SWAP swap_c1838.sh (rebuild_submit_wt.sh backup .bak-c1838; rep3_fix_0938.json backup .bak-c1838): FIX_TASKS rep3_fix_0938.json +=
dsfgsq-iq2xxs [koota-query-predicates] (attempt 3 is 112/113; sqlite-utils was graded 0 after an agent timeout), new hy41_tb41_fix2.json
(hy41-tb41-pi-fix2: cad-model, retro-console-soc, vf2-speedup-networkx -> tb41-pv-hy41f-int4-fix-2, submitted after hy41-tb41-pi-fix),
PR #141 deferral of gap-tb41 tcap-nvfp4 in effect. NEW CONTROLLER 6b300df21ba84414f29795a3 (dry 6b300dc4; sources peg/ac2 6b2be735,
ora-puli 6b2c399f, puli15 TB 2.1 6b2d55f0 + the dry; 296 specs in 26 suites, request ~160 KiB: archive 136,348 chars, the first swap
with scripts/job_archive.py), READY 18:57, sources retired, replaced 6b2fbfe9. Archive works: first launch rq-deepswe-pi-nemogsq-iq2xs-2
(6b300ecf, @faa9f24d) served 4 in flight at 121 tok/s with sandboxes up, no tracebacks; rep3-deepswe-pi-dsfgsq-iq2xxs-fix launched
19:03 (6b300f74). Hy4.1 fix-2 waits for an H200 (priority). Then cancelled gap-tb41-pi tcap-nvfp4 (6b2f5934, deferred, 1/34 = 2.9%).
NEXT: Puli 1.5 gap-tb41 (6b2ed3a6, 29/50 scored, 3.4%, small model) ends at its 24h limit ~20:35: queue its unscored tasks as a fix
(gap-tb41-pi-fix += puli15) at the 21:38 check. rep3-tb41-pi-api-dsf-fix (43/50, 42 scored) has one trial ended on an inferact 429
(sound-change-cascade, ungraded): rerun it once the job ends (fix-2), then publish. AutomationBench Muse Meta NVFP4 (vLLM): 13/77 pass,
60 of 77 tasks hit the 50-step cap still calling tools (others 55-62%, ~15-25 steps); no parse/empty/server errors in the log; inspect
its -full.json.gz traces when the job uploads them. No AutomationBench score published.
GPU H200 50/50, RTX 15/15 (19:10). Busy slots 74% (151/204, 49 jobs, 18:45). Idle: rep3-deepswe dsfgsq-iq1m-6 (13/14, 0 in flight,
last trial in a long command), gap-tb41 muse15gsq-iq2xs 8% / muse15meta-nvfp4 21%.

19:42 2026-12-26: USER: keep N_CONCURRENT=4 agents per job for all rows (no raising it for small models). ~74-80% busy slots is expected (tool waits, start-up, tails).

19:40 AB META NVFP4 FIX (2026-12-26, helper; PR #143 merged ee04505). ab-pi-top30-muse15meta-nvfp4 (6b2fee9c, 20/110 pass, 18%;
60 of the first 77 at the 50-step cap, 48 past it, up to 84 steps): NOT the model. vLLM's MuseGlimmerToolParser (PR #75696 head
ae66c5e) has _preserve_string_parameters = False, so it JSON-decodes every argument whatever the schema says. AutomationBench's
api_fetch takes params/body as JSON text (anyOf string|null), so they reached Pi as objects and every call with them failed Pi's
validation ("params: expected string, got object"). Pi runs no tool_call hook for a call that fails validation, so the step
budget leaked. Reproduced with Pi 1.10.0 + a mock server (0/2 calls run -> 2/2 with the fix). Fix: ab_pi_tools.ts
prepareArguments restores string args (vLLM's convert_value rule) when AB_PI_STRING_ARGS=1, set by ab_pi.py for vLLM rows whose
parser is in DECODE_ALL_PARSERS (muse_glimmer); the step budget also aborts at message_end; per-task retyped_tool_calls.
Queue: ab-pi-top30__muse15meta-nvfp4 in OFF_KEYS (results kept in ab-pi-top30-muse15meta-nvfp4/, never deleted); rerun as new
suite ab-pi-top30-r2 (priority) -> job ab-pi-top30-r2-muse15meta-nvfp4. SWAP swap_abr2.sh (rebuild_submit_wt.sh backup
.bak-abr2: + build ab-pi-top30-r2, submitted after nemotpl-deepswe-pi): NEW CONTROLLER 6b301770b24e6835cb6d743e (dry 6b301742,
291 specs, ~161 KiB), READY 19:37, sources retired, replaced 6b300df2; old AB job cancelled 19:38 after the swap. Rerun
6b3017aa1ba84414f297b5b9 spilled to one H200 (RTX was 15/15). First 5 tasks: 2 pass, 9-22 steps, all stop (same tasks before:
0/5, 51-54 steps). Same row env in its DeepSWE/TB/TB 4.1 specs (no diffs); those traces show the same decoding only 3 times in
18,849 calls (write content / edit given as JSON), so their scores stand. No AutomationBench score published.

19:50 2026-12-26: USER: OK to keep the ab-pi-top30-r2 muse15meta-nvfp4 rerun on H200 (spilled from RTX); no RTX rerun needed.

21:35 2026-12-26: USER: publish an AutomationBench leaderboard (separate tab, NOT in the index) once ALL ab-pi-top30 rows have finished 300/300 (incl. r2 muse15meta-nvfp4 and the merged api-dsf fix). Board being prepared (claude/automationbench-board; publish script in <scratchpad>/abboard/). USER: queue AngelSlim/Hy4.1-flash-GGUF (supersedes the earlier "official INT4 only" note for these files): needs llama.cpp PR #32517 build; probe Q4_K_M first.

22:00 2026-12-26: AUTOMATIONBENCH BOARD PREPARED, NOT PUBLISHED (helper; branch claude/automationbench-board). Builder
scripts/build_ab_json.py -> automationbench.json (31 rows: ab-pi-top30 + qwen4-q8 probe; Pi only; muse15meta-nvfp4 = r2 folder;
api-dsf = merge with -fix, needs merged-summary.json; scored only at 300/300, Wilson 95%; per-domain, partial credit, steps,
tokens, wall min, cost/task at H200 $5/h, RTX $2.75/h, API router prices). Page patch <scratchpad>/abboard/apply_ab.py (new
section "AutomationBench (preview)" after TB 4.1, Bars/Columns, phone stacked bars + full-screen columns, Read more note, own
hover card; anchors checked against the LIVE index.html, aborts if moved), Playwright check abboard/check_ab.js.
AutomationBench licence at 6d21054: MIT (Zapier, Inc.; scope note: derived third-party API schemas not claimed). Only aggregates go
on the page. At 21:44: 19/31 rows done (DSF/DSF-GSQ rows 0/300, muse15ac-*, muse15gsq-iq3xxs/iq2s still running).
HOW TO PUBLISH: bash <scratchpad>/abboard/publish_ab.sh   (exit 3 = rows not done, nothing uploaded; 2 = anchors moved;
--dry-run = everything but the upload; --early = publish now with unfinished rows listed "in progress"). Uploads
automationbench.json + index.html to OpenEvals/local-llm-leaderboard with parent_commit=<live sha>.

21:38 CHECK (2026-12-26, helper; Space 77ad6280, built on 12728611; PR #146; scripts <scratchpad>/c2138, yesterday's c2138 moved to
c2138_1225). PUBLISHED (results.json unchanged, not uploaded): TB 4.1 board += Hy4.1-flash INT4 12.5 (48/50 graded after
tb41-pv-hy41f-int4-fix-2: retro-console-soc scored 0, cad-model RewardFileNotFoundError and vf2-speedup-networkx "HF sandbox
unreachable" in all three runs; index.html Hy4.1 note updated). Attempt-3 tasks so far (DSF Q2_K_XL 39.0, IQ2_XXS, Muse 1.5 Q8_0
28.7 / UD-Q4_K_XL 28.0, Q38FN Q2 10.3). Index: DSF GSQ-RCO IQ2_XXS DeepSWE att. 3 now 113/113 (koota-query-predicates rerun scored
1; 71.7 -> 72.1, index 76.2 -> 76.4, #5); GSQ-RCO IQ1_M 73.05 -> 72.95 (att.-3 sqlite-utils now in the archive, 0). 94 ranked.
Memory guard ok; all published files equal 77ad6280; Playwright live light/dark desktop + iPhone 13: no JS errors, Hy4.1 TB 4.1 48/50.
MUSE 1.5 ORA TRACE CHECK (TB 2.1 3.1bpw 48/88 85.4%, 2.5bpw 43/88 83.7%): vs the 19 Muse 1.5 rows on the same tasks +11 / +7 points
(family 74.2 / 76.4; Q8_0's full run is 80.7). Read 5 hard passes (caffe-cifar-10, compile-compcert, crack-7z-hash, feal-differential,
gpt2-codegolf): real work (CompCert/Caffe built from upstream sources, john + 7z for the hash, own FEAL attack, C sampler checked
against a reference), no /tests or solution access, verifier rewards present. Looks legitimate; publish when the runs end.
NEUTRINO-2 (n2-tb21-pi 6b30252f on H200, 4 DeepSWE parts on 2 H200 + 2 RTX): healthy at 21:45: TB 2.1 7/88 scored (2 pass, 1 agent
timeout), 0 Body Timeout Errors, 0 errors; DeepSWE parts no trial finished yet after ~1 h (relay up, Pi running). Fermion has no
metrics endpoint (idle_scan "no metrics"); preflight prints "not checked (fermion has no prompt-rendering endpoint)" (offline render
at the probe = keep). Watch: TB 2.1 pace ~7/h -> ~12 h.
QUEUE (PR #146, merged 9f3cfea): gap_tb41_fix.json += puli15 (18 tasks: 16 never started + freecad-platform-drawing, music-harmony
sandbox losses; gap job 6b2ed3a6 hit 24h at 32/50 scored, 3.1%, small model runs to the end) -> tb41-pv-puli15-fix (h200, launched
22:13, 6b303c0d); new suite rep3-tb41-pi-fix2 (fix_part=2, <scratchpad>/rep3_tb41_apidsf_fix2.json) reruns sound-change-cascade
(inferact 429 again in rep3-tb41-pi-api-dsf-fix, which is 49/50; one trial still running) as rep3-tb41-pi-api-dsf-fix-2
(cpu-basic, launched 22:02, 6b303993..e116).
SWAP swap_c2138.sh (lock; rebuild_submit_wt.sh backup .bak-c2138; gap_tb41_fix.json backup .bak-c2138): NEW CONTROLLER
6b30395f1ba84414f2981d6f (dry 6b303946; sources peg/ac2 6b2be735, ora-puli 6b2c399f, puli15 TB 2.1 6b2d55f0 + the dry; 282 specs,
request ~161 KiB), READY 22:02, sources retired, replaced 6b301770. NOTE: the AngelSlim helper had added `build hy41ag-probe` and
hy41ag-probe to the submit line of rebuild_submit_wt.sh while this swap held the lock; the swap carried it, and the new controller
launched hy41ag-probe__hy41ag-q4km on H200 at 22:02 (6b303993b24e6835cb6de114). Later swap scripts must keep hy41ag-probe.
LOW SCORES: no deferral. gap-tb41 tcap-nvfp4-xhigh 2/37 = 5.4% (first attempt, over 16 GB: defer when it drops under 5%, i.e. at
2/41); muse15ac-gsqiq2xxss 1/20 = 5.0% (small model, runs to the end); rep3-tb41 q38fn-q2 1/14 (later attempt, < 25 tasks). No cancels.
GPU H200 50/50, RTX 15/15 (22:20). Busy slots 73% (158/216, 56 jobs, 21:40); idle tails: rep3-deepswe dsfgsq-iq1s-6 14/14 done,
uploaded, exiting; gap-tb41 rows 21-33% (long TB 4.1 tasks).
AUTOMATIONBENCH (scores private: reported to the coordinator only, none here): 21 of 30 ab-pi-top30 rows at 300/300 (api-dsf via
the merged fix, r2 muse15meta-nvfp4 included). Still running: muse15ac-iq3srco 293, muse15ac-iq3xxs 293, muse15gsq-iq2s 287,
DeepSeek h200x2 rows dsfgsq-iq1s 152, dsfgsq-iq1m 143, dsfgsq-iq2xxs 134, dsf-iq2xxs 133, dsf-q2kxl 124 (~13-15 tasks/h),
dsf-iq1s 51 (since 17:51): the board waits for those (~12-19 h).

22:24 2026-12-26: USER: AutomationBench board uses the top-30 default set like the other boards (scratchpad abboard/apply_ab.py + check_ab.js changed; dry run --early passed vs live 77ad6280). USER (going to sleep): OVERNIGHT MODE: decide autonomously within the standing rules, keep all GPUs busy and leave NO idle eval jobs: an hourly idle sweep runs besides the 3-hourly checks (stuck jobs with no requests and no trial progress for 45+ min: swap first, cancel, fix suite for the missing tasks).

22:45 2026-12-26 HY4.1 ANGELSLIM GGUF (helper; PR #144 merged 8e8d3aa). Licence: Tencent Hy License 1.0 (Apache 2.0 + s.10 MaaS terms:
a separate licence only for MaaS businesses > US$50M revenue / > 100M MAU; internal use exempt): evaluating and publishing scores OK.
llama.cpp PR #32517 head 6234f7e6b5a0 (12 commits by harthuang@tencent.com on c622f62; 32 files, model/memory/convert/mtmd only,
no ggml/CUDA changes, no I/O or network code; it moves the k-pool code from llama-memory-hybrid-idx into llama-kv-cache-kpool,
also used by qwen4exp/glm5-next). CPU build job 6b303485b24e6835cb6dd31e (cpu-xl, 15 min) -> private
OpenEvals/llama-cpp-hy41flash-build/llama-server-hy41flash-6234f7e-sm80-90-120.tgz (sha256 e97010bb...). GGUF facts: all standard
ggml types (IQ2_AH = IQ2_XXS gate/up + Q4_K down + BF16 non-experts; IQ2_CH = IQ2_XXS + IQ3_XXS down; SPARK-4Bit = NVFP4 experts,
generic non-Blackwell MMQ path exists); Engram table per_layer_token_embd F8_E4M3 59 GiB (shard 2; Q8_0 62.7 GiB inside the SPARK
file), TENSOR_READ_LAZY -> host RAM, no flag needed. GPU weights: Q4_K_M 97.8 GiB, Q3_K 85.7, IQ2_AH 66.7, IQ2_CH 58.4, SPARK 88.7.
Card errors: table lacks IQ2_CH, lists SPARK-4Bit-Fast (not in repo), calls IQ2_AH the smallest (IQ2_CH is), commands/links say
Hy4-flash. GGUF template = official except the special-token tag (:6124c78e vs :opensource; same token ids) and effort low/max allowed.
Rows hy41ag-q4km/-q3k/-iq2ah/-iq2ch/-spark4 (h200, INT4 settings); launch_job.sh now passes GGUF_REVISION.
PROBE hy41ag-probe (rode the c2138 swap; job 6b303993b24e6835cb6de114, H200, 22:02): loads (4 x 262144), preflight keep via the
server, 2/2 trials passed so far, 0 errors. SPEED FAILS: bench 12.8 tok/s at 1 request / 7.4 per request at 4 (16k), 10.7 / 4.9
(64k); prefill 1100 / 660 tok/s; agent run 6.4-8.1 per request (INT4 vLLM: ~70). Not a --fit offload (-ngl set -> fit aborts)
and every graph op has a CUDA kernel: likely launch-bound/unoptimised CUDA path in the PR. Full evals NOT queued (criterion >= ~20
per request at 4; estimate at this speed ~150-250 H200-h per quant, ~600-1000 for four, with many agent timeouts).

22:45 2026-12-26: DECISION (overnight, autonomous): AngelSlim Hy4.1 GGUF probe (6b303993) runs to the end of its 8 TB 2.1 tasks for the quality check, then nothing more is queued: llama.cpp PR #32517 serves ~7 tok/s per request at 4 slots (target >=20), est. 600-1000 H200-h for 4 quants. Retry (newer PR revision or a verbose-logging diagnostic) is for the user to decide in the morning. Checks: do not cancel the probe as idle unless it is truly stuck.

00:08-01:15 2026-12-27 IDLE SWEEP (overnight, autonomous). GPU H200 50/50, RTX 15/15 throughout. Busy slots 61% (129/212 llama/vLLM
slots, 57 jobs) + Neutrino-2 20/20 (all 5 fermion /health: busy_slots 4/4; TB 2.1 13/88 scored, DeepSWE parts no trial yet). Scan:
<scratchpad>/idle_0008.txt. rq-deepswe nemogsq-iq3xxs-2 (23:08 flag) ended by itself: 28/28, pwntools VerifierTimeoutError (unscored), archive
uploaded. IDLE (0 slots, no trial result, no model requests for 70-105 min) -> OFF_KEYS + fix suite + cancel:
(a) PR #147 (0a6fde7), swap_c0008.sh: gap-tb41 muse15gsq-iq3s 6b2f3cdd (49/50) and muse15meta-nvfp4 6b2f4534 (46/50 + 3 sandbox losses),
both on wdm-design (agent idle 70+ min, 20h in). Fix: gap_tb41_fix.json += iq3s [wdm-design], meta-nvfp4 [layout-config-recreation,
rs-archive-clone, uefi-bootkit, wdm-design] -> tb41-pv-<row>-fix (RTX, launched 00:38). Controller 6b305cc7 (dry 6b305c99), since replaced.
(b) PR #148 (b59de1b), swap_c0055.sh: rep2-deepswe muse15-q5km-5 6b3031a8 (quill), -6 6b303824 (langchain, sqlite-utils; pwntools
VerifierTimeout), muse15-q5kxl-1 6b303c5d (scc), rq-deepswe muse15ora-3p1-1 6b301a14 (quill), -3p1-4 6b3021c9 (sqlite-utils).
rep2-deepswe-pi-fix rows += muse15-q5km/-q5kxl (pwntools on cpu-xl); nemo_rep2_fix.json += muse15-q5km [quill, langchain, sqlite-utils,
pwntools], muse15-q5kxl [scc]; nemogsq_iq3s_fix.json += muse15ora-3p1 [quill, sqlite-utils]. Launched 01:07-01:11.
NEW CONTROLLER 6b3064b0b24e6835cb6e6c89 (dry 6b306483; same 4 sources recovered), READY 01:07, 245 specs (submit sends only unfinished
specs, so the count falls as rows end). Later swap scripts: start from swap_c0055.sh (keeps hy41ag-probe and every earlier assertion).
Watch: quill-shared-toolbar-focus and sqlite-utils-safe-import-checkpoints hung in several runs; wdm-design may hang again in its reruns.

00:38 CHECK (2026-12-27, overnight; Space 92616346, built on 77ad6280; PR #149; scripts <scratchpad>/c0038, yesterday's c0038 moved to
c0038_1226). PUBLISHED: NemoChonk GSQ-RCO IQ3_XXS DeepSWE 63.1% (111/113; rq-deepswe-pi-nemogsq-iq3xxs-1..4 on H200, 19.6 H200-h;
score file final_v8_PI-NEMOGSQ-IQ3_XXS.md; experts_gb 32.74) and IQ2_S 61.3% (111/113; 18.4 H200-h; experts_gb 29.91); index
#16 (72.45) and #25 (70.4), both in the top 30 (repeat candidates). viz/build_rows.py += PI-NEMOGSQ-IQ3_XXS / -IQ2_S (LC: H200), costs
via collect_pigpu_tr2.py (NemoChonk tokenizer). DeepSeek GSQ-RCO IQ1_S DeepSWE attempt 3 complete (61.1; index 65.15 -> 64.05, #33).
TB 4.1 attempt-3 tasks so far (DSF Q2_K_XL 39.7, Muse 1.5 Q8_0 30.0 / UD-Q4_K_XL 27.7, Q38FN Q2 10.0); Muse 1.5 GSQ-RCO IQ3_S TB 4.1
(49/50, 24.5) held back until tb41-pv-muse15gsq-iq3s-fix ends. index.html: NemoChonk GSQ-RCO note updated. GigaChat unscored_tasks
kept (grade_results_json overwrote them: restored from live). Memory guard ok; Playwright live (static URL) light/dark desktop +
iPhone 13: no JS errors, both rows on the DeepSWE default set (hover card not captured by the script's selector).
IQ2_XS: 109/113 (gql, langchain, pwntools verifier timeouts; kombu-single-active sandbox death) -> fix suite: PR #149 (rq-deepswe-pi-fix
cpu-xl for those tasks) + <scratchpad>/nemogsq_iq3s_fix.json += nemogsq-iq2xs (backup .bak-c0038). SWAP swap_c0038.sh (from swap_c0055.sh,
rq fix assertion by key): NEW CONTROLLER 6b30678d1ba84414f298aa66 (dry 6b3067611ba84414f298a9ff; 240 specs, ~159 KiB), READY 01:19,
sources retired, one controller (replaced 6b3064b0). Job rq-deepswe-pi-nemogsq-iq2xs-fix (rtx-pro-6000, priority) waits for a GPU.
NOT PUBLISHED: AngelSlim Hy4.1 Q4_K_M probe (8/8 TB 2.1, same 8/8 as the INT4 row on those tasks; probe only). api-dsf rep3 TB 4.1:
fix 49/50, vpp-loss-divergence still in its agent run (8h limit, ~03:00); fix-2 done. Puli 1.5 TB 4.1 fix running (4 done). Muse 1.5 Ora:
TB 2.1 3.1bpw 81/88, 2.5bpw 73/88 running; DeepSWE 3.1bpw waits for rq-deepswe-pi-muse15ora-3p1-fix. Neutrino-2: TB 2.1 18/88 scored (3
pass, 8 agent timeouts), no server errors.
NEUTRINO-2 DEEPSWE LOOPS (proposal for the user, no action): 12 trials finished, all 0 and all at the 13,500 s agent limit; traces show
the model repeating one identical tool call + reasoning for thousands of turns (kombu: 3,235 identical calls from turn 53; obsidian: 1,473
from turn 110) although the tool results come back. Served with FERMION_TOOL_LOOP_CUT=0. At ~3.75 h per round of 4 the 24 h parts end at
~24 of 28 tasks. Small model (4.8 GB): low-score rule says run to the end; not cancelled.
LOW SCORES: no deferral, no cancels (tcap-nvfp4-xhigh 4/41 = 9.8%; muse15ac-gsqiq2xxss 1/24 small; rep3-tb41 q38fn-q2 1/15 < 25 tasks).
HANGS (quill / sqlite-utils / wdm-design, to verify): harbor_hf/hf_exec.py _detached_exec: on the agent timeout's CancelledError it awaits
asyncio.shield(kill_session()), and every poll/kill is an uncancellable asyncio.to_thread(sbx.run, ...). Sandbox.run streams NDJSON with a
70 s read timeout that the server's 15 s pings keep resetting, so a sandbox whose command never reports an exit keeps the thread (and
the trial) waiting past both timeouts. Not changed.
Pre-existing test failure on the work branch since #148: test_off_keys_name_existing_specs_only_in_their_suite (part keys in OFF_KEYS).
GPU H200 50/50, RTX 15/15 (01:30). Busy slots 65% (141/216, 57 jobs; Neutrino-2 fermion has no metrics). rq-deepswe-pi-nemogsq-iq2xs-fix launched on H200 (01:2x). 0-busy tails for the hourly sweep to judge (not yet 45 min verified): rep2 muse15-q5kxl-6, rq muse15ora-2p5-2; gap-tb41 muse15-q5kxl and the muse15gsq-iq3s fix at ~4%.

**2026-12-27 ~01:45-02:30: NEUTRINO-2 LOOP INVESTIGATION (helper; verdict GENUINE MODEL BEHAVIOUR, eval not broken; no action).**
Jobs (all GIT_REF ee04505): n2-deepswe-pi-neutrino2-1 6b3025301ba84414f297e561 (h200), -2 6b302530b24e6835cb6da442 (h200),
-3 6b302b401ba84414f297f35d (rtx), -4 6b302e9b1ba84414f297fc4f (rtx); n2-tb21-pi-neutrino2 6b30252f1ba84414f297e557 (h200).
Evidence: (1) CONTEXT GROWS AND IS SEEN. Pi's traces: per-message bytes grow linearly and Pi compacts normally (kombu 42 compactions,
first at message 225), but in 12 of 14 finished DeepSWE trials the loop starts at turn 34-83, BEFORE the first compaction, at ~40-60K
prompt tokens (far under 131,072). Live replays against part 1's server (its port 8080 via the jobs proxy, the kombu trace re-sent
with Pi's system prompt + 4 tools, fresh requests: cached_tokens 8,192 = system prefix only, so no slot/KV reuse): prompt_tokens
47,911 at msg 107 -> 49,049 at 109 -> 58,153 at 125 (+~1.1K per call/result pair, exactly the appended turns). Asked at msg 125
(tool_choice none) it quotes the last tool output's first line correctly (count of repeats wrong: "4", actual 9). Fresh requests
reproduce the loop: from msg 109 it re-emits the identical `sed -n '700,800p'` call with the identical reasoning 2/3 at the default
temperature and 1/2 at T=1.0; at msg 125 3/3, also with ALL reasoning_content removed from the history (one sample reasons "I'm getting
repeated output" and repeats anyway). Server health: 13,222 requests, 30.6M prefill tokens (incremental), no errors.
(2) PROBE vs FULL: the 8 probe trials were short (7-88 turns, 0 compactions, max 1.6M summed prompt tokens), so the probe never reached
the loop-prone regime. TB 2.1 full-run timeouts loop the same way: circuit-fibsqrt 416 identical calls from turn 11 ("The algorithm is
wrong" then the same python3 -c again), code-from-image 411 from turn 21, compile-compcert 1,856 from 92, count-dataset-tokens 251,
caffe-cifar-10 609 (scored 1.0 anyway). TB 2.1 now 3/19 scored (15.8%).
(3) SAMPLING: no greedy. Pi sends no temperature; the server default (and fermion's documented neutrino-2 default) is temp 0.6 /
top-p 0.95 (/health: "temperature": 0.6); the card gives no other agent sampling. The vendor ships a serve-side stuck detector ON by
default (fermion/_stuck.py: same call hashed >=3 times -> loop break) and FERMION_TOOL_LOOP_CUT, i.e. it knows the model loops on tool
calls; both are OFF here by design (harness parity with every other row).
Recommendation for the user: run to the end (small-model rule); expect DeepSWE ~0% (every trial burns the full 13,500 s; parts end at
the 24 h limit with ~24 of 28-29 tasks). User decisions, NOT taken: (a) whether to cancel DeepSWE early to free 2 H200 + 2 RTX for
~19 h; (b) whether to add a separately labelled "vendor loop breaker" row (stuck detector or FERMION_TOOL_LOOP_CUT on), which changes the
harness for one model. Scripts: <scratchpad>/n2tools/livetest.py, loopscan.py; data <scratchpad>/n2inv.
01:45 HANGS CHECKED (2026-12-27, overnight; PR claude/sandbox-exec-hang). The 00:38 hypothesis (hf_exec transport hang past both
timeouts) is NOT what idled the cancelled jobs. Their leftover sandboxes were still running (ps inside them, pi.txt timestamps):
quill-shared-toolbar-focus (6b3031a8, DeepSWE) and sqlite-utils-safe-import-checkpoints (6b3021c9): the agent's own bash tool call hung
(a Playwright `node run_shared.js | tail`, 21:46 -> 01:42 still running; a `python3 -` heredoc, 22:54 -> 01:45) and pi's bash tool has
no per-call timeout, so no model requests; both jobs were cancelled ~00:55, BEFORE their 13,500 s agent limits (~01:17 / ~02:34) would
have ended the trials. wdm-design (6b2f3cdd, TB 4.1): the agent was working, sleeping 600-900 s per tool call between requests
(hill-climb runs), and ended on its own at 00:38 (rc 0, 5h21m of its 8h limit). pwntools' VerifierTimeoutError shows the verifier
limit firing. The three orphaned sandboxes (cpu) were cancelled at 01:46. Open question for the user (not changed): a per-call timeout
on pi's bash tool, or a shorter idle cut, would end such trials earlier, but changes agent behaviour.
The transport hang is still real in the code, so it is fixed anyway (harbor_hf/hf_exec.py): every sandbox exec / poll / kill / read-back
runs under a hard wall-clock deadline (asyncio.wait_for around the thread, and the /exec stream itself raises SandboxCallTimeout at
the first chunk past the deadline, so 15 s pings can't extend it and the thread is freed); kill after a timeout or cancel is bounded at
120 s; a timed-out detached command no longer reads its output back. Scoring unchanged: agent timeout still 0
(AgentTimeoutError via Harbor's wait_for), verifier timeout still unscored; SandboxCallTimeout is a RuntimeError, never read as a
Harbor timeout. Tests: tests/test_hf_exec_deadline.py (fake sandbox pinging forever). Archive 138,760 / 200,000 chars.
APPLIES FROM THE NEXT CONTROLLER SWAP (no swap made for it). Also fixed: test_off_keys_name_existing_specs_only_in_their_suite now
accepts part keys (<row>-<n>) of row_tasks suites, still fails on a missing row or a part of a single-job suite.

01:55 2026-12-27: IDLE RULE REFINED (orchestrator): the 00:08 sweep cancelled 7 jobs whose trials were still inside their agent limits (agents waiting on their own long/hung tool calls: a Playwright script, a python heredoc, 600-900 s sleeps in wdm-design). From now on a job counts as idle only if its server is dead, or it has 0 busy slots / no requests for 45+ min AND every running trial is past its agent timeout + 30 min (or all trials are done and it is not uploading). Long tool calls inside the agent limit are left to the agent timeout. Sweep trigger and 3-hourly check use this rule. Open for the user: a per-call timeout for Pi bash tool calls (changes agent behaviour).

03:08 2026-12-27 IDLE SWEEP (overnight, autonomous). GPU H200 50/50, RTX 15/15 (one other team's l40s job not ours). Busy slots 57%
(122/212, 57 jobs) + Neutrino-2: all 5 fermion /health ok. Scan: <scratchpad>/idle_0308.txt. By the 01:55 rule no running job is idle
(every 0-busy job still has a trial inside its agent limit: rep2 muse15gsq-iq3s-6/7/8, meta-nvfp4-6, q5kxl-6 at 13/14; gap-tb41 iq3xxs
49/50; the iq3s/meta-nvfp4/puli15 TB 4.1 fixes; rep2-deepswe-pi-fix muse15-q5km). gap-tb41 muse15-q5kxl (6b2f2ff6) hit its 24 h limit
at 03:09 (ERROR "Job timeout", key ended; 48/50, 46 scored, live results in the traces repo): gap_tb41_fix.json += muse15-q5kxl
[interleaved-vigenere (RuntimeError), mvcc-lsm-compaction (VerifierTimeout), vpp-loss-divergence, wdm-design (cut)] -> tb41-pv-muse15-q5kxl-fix.
SWAP swap_c0308.sh (from swap_c0038.sh + q5kxl fix assertion; hy41ag-probe kept): NEW CONTROLLER 6b30854eb24e6835cb6ec379 (dry
6b30851e1ba84414f298f642; 211 specs, ~158 KiB), READY 03:26, sources retired, replaced 6b30678d. It runs the work-branch head, so PR #150
(sandbox call deadlines) applies to jobs it launches from now on. The fix launched 03:27 on h200 (6b30858b). Orphaned sandboxes
cancelled (parent ended): 6b301cdf wdm + 6b3012d2 vpp (q5kxl), 6b3038d7 (nemogt-tb41 nemo-q8-gt, timed out), 6b302416 (cancelled
gap muse15meta-nvfp4).

03:38 CHECK (2026-12-27, overnight; Space 242bff99, built on 92616346; PR #151; scripts <scratchpad>/c0338, yesterday's c0338 moved to
c0338_1226). PUBLISHED: DeepSWE board + index: Muse Glimmer 1.5 Ora 3.1bpw 70.8% (113/113; rq-deepswe-pi-muse15ora-3p1-1..4 + -fix,
17.3 GPU-h; index 75.65, #7) and 2.5bpw 68.1% (113/113; -2p5-1..4 on H200, 18.1 H200-h; index 74.4, #13); NemoChonk GSQ-RCO IQ2_XS
67.9% (112/113: kombu-single-active-consumer-priority lost to "HF sandbox unreachable" again in the fix run; 19.7 GPU-h; experts_gb
27.12; index 74.75, #11). TB 2.1 board: Ora 3.1bpw 80.5 (87/88), 2.5bpw 80.7 (88/88). PR #151 (a0cc29b): runs.py SUITE_ROWS rq-tb21-pi
+= muse15ora-3p1/-2p5; models.yaml deepswe_name "Muse Glimmer 1.5 Ora <q> (llama.cpp, default, Pi)". build_rows.py += PI-NEMOGSQ-IQ2_XS,
PI-ORA-MUSE15-3P1/-2P5 (cancelled 3p1-1/-4 GPU time to ~00:55); experts_gb 0 for the dense Ora rows. Index: Muse 1.5 UD-Q5_K_XL DeepSWE
attempt 2 complete (73.45 -> 74.25). TB 4.1: DeepSeek API attempt 3 complete (48/50; 43.7 -> 43.3) + attempt-3 tasks so far (DSF Q2_K_XL
39.3, IQ2_XXS 34.7, Muse Q8_0 29.0 / Q4_K_XL 27.3, Q38FN Q2 8.7). HELD BACK (fix runs still running): TB 4.1 gap rows Muse 1.5 GSQ-RCO
IQ3_S and Muse 1.5 NVFP4 (vLLM). index.html: NemoChonk GSQ-RCO note updated, new Muse 1.5 Ora note. 99 ranked. GigaChat unscored_tasks
restored from live. Memory guard ok; Playwright live (static URL) light/dark desktop + iPhone 13: no JS errors, new rows present
(hover card not captured by the script's selector). No deferred trace uploads (fallback dataset absent).
NOT YET: Puli 1.5 TB 4.1 fix (6/18, 0 pass, small model), q5kxl/iq3s/meta-nvfp4 TB 4.1 fixes running. Neutrino-2 (run to the end,
loop cut off): TB 2.1 30/88 finished (6 pass, 20%), DeepSWE parts 4/4/4/5 trials finished, all 0.
LOW SCORES: no deferral, no cancels (gap-tb41 muse15ac-gsqiq2xxss 1/35 small model; rep3-tb41 q38fn-q2 1/23 later attempt, < 25 tasks:
defer if still < 5% after 25; tcap-nvfp4-xhigh 4/48 8.3%).
IDLE (01:55 rule): none cancelled. 0-busy jobs all have a trial inside its agent limit (rep2-deepswe iq3s-6/-8, iq2xs-3/-6, iq3xxs-6,
meta-nvfp4-6, q5km fix; gap-tb41 iq3xxs 48/50 (24 h limit 05:07), tcap 48/50; TB 4.1 fixes). GPU H200 50/50, RTX 15/15 (03:40). Busy slots
49% (103/212, 57 jobs) + Neutrino-2 (no metrics). Controller unchanged 6b30854e (dry 6b30851e).
AUTOMATIONBENCH: 25 of 31 rows at 300/300; publish_ab.sh exit 3 (6 DeepSeek h200x2 rows running). Scores not here.

05:08 2026-12-27 IDLE SWEEP (overnight, autonomous). GPU H200 50/50, RTX 15/15 (05:08 and 05:56). Busy slots 60% (127/212, 57 jobs)
+ Neutrino-2: all 5 fermion /health ok. Scan: <scratchpad>/idle_0508.txt. By the 01:55 rule no running job is idle (0-busy jobs: rep2-deepswe
iq2s-6/iq2xs-6/iq3xxs-6/tcap-nvfp4-xhigh-1/-6 and the gap-tb41 iq3s fix all have a trial inside its agent limit; earliest limit+30 min ~06:38).
GAP TB 4.1 ROWS THAT ENDED: muse15gsq-iq3xxs COMPLETED 04:55 (50/50 finished, 49 scored; uploaded); muse15gsq-iq2xs (6b2f4cd1) and
tcap-nvfp4-xhigh (6b2f52e4) hit the 24 h limit at 05:13 / 05:39 (ERROR "Job timeout", key ended; 45/50 and 48/50 scored in the live results).
gap_tb41_fix.json (backup .bak-c0508) += muse15gsq-iq3xxs [fin-saccr-rwa (RewardFileNotFoundError)], muse15gsq-iq2xs [batched-eval-parity
(sandbox unreachable), takens-embedding-lean, uefi-bootkit, vpp-loss-divergence, wdm-design (cut)], tcap-nvfp4-xhigh [music-harmony (sandbox
unreachable), wdm-design (cut)] -> tb41-pv-<row>-fix (rtx-pro-6000, priority). SWAP swap_c0508.sh (from swap_c0308.sh + assertion on the three
new fixes, keys in <scratchpad>/gap_c0508_new.json): NEW CONTROLLER 6b30a6bf1ba84414f2994a52 (dry 6b30a6921ba84414f2994a25; 176 specs, ~154 KiB,
work-branch head b111c631), READY 05:49, sources retired, one controller (replaced 6b30854e); 86 pending. Orphaned sandboxes cancelled (parent
timed out): 6b3047bb takens, 6b3057ae uefi, 6b306a91 vpp, 6b308c0f wdm (iq2xs); 6b3068ef wdm (tcap). NEXT: gap-tb41 muse15ac-gsqiq2xxss
(6b2f5b0e) hits its 24 h limit at ~06:14: queue its unscored tasks the same way.

06:08 2026-12-27 IDLE SWEEP (overnight, autonomous). GPU H200 50/50, RTX 15/15 (06:08 and 06:24). Busy slots 58% (126/216, 57 jobs)
+ Neutrino-2: all 5 fermion /health ok. Scan: <scratchpad>/idle_0608.txt. By the 01:55 rule no running job is idle: every 0-busy job has a
trial inside its agent limit (rep2-deepswe iq2xs-6 limit+30 min ~07:09, iq2s-6 ~07:28, tcap-nvfp4-xhigh-1 ~07:17, -6 ~08:17 (iq3xxs-6 done);
rep3-deepswe muse15ac-iq3srco-5/-6/-7 and q4km-6 started 03:50-05:20; rep3-tb41 muse15-q8 49/50 waits on wdm-design (8 h limit ~10:25); the
iq3s / q5kxl TB 4.1 fixes wait on wdm-design). gap-tb41 muse15ac-gsqiq2xxss (6b2f5b0e) hit its 24 h limit at 06:13 (ERROR "Job timeout"; 38/50
finished, 37 scored, 2 pass): gap_tb41_fix.json (backup .bak-c0608) += muse15ac-gsqiq2xxss [batched-eval-parity (sandbox unreachable) + 12
unfinished: protein-autointerp-disulfide, risk-scorer-replay, shadow-relay, sound-change-cascade, takens-embedding-lean, telecom-entity-resolution,
uefi-bootkit, vf2-speedup-networkx, vllm-deepseek-streaming, vpp-loss-divergence, wal-recovery-ordering, wdm-design] -> tb41-pv-<row>-fix
(rtx-pro-6000, priority). SWAP swap_c0608.sh (= swap_c0508.sh, NEW keys in <scratchpad>/gap_c0608_new.json): NEW CONTROLLER
6b30ae8cb24e6835cb6f27ac (dry 6b30ae5eb24e6835cb6f2777; 172 specs, ~153 KiB, work-branch head c76e8fd7), READY 06:22, one controller
(replaced 6b30a6bf); 84 pending. The fix launched 06:23 on rtx (6b30aecd). Orphaned sandboxes cancelled (parent timed out): 6b3065ed protein,
6b306c31 risk-scorer, 6b308c4b shadow-relay, 6b3091de sound-change.

06:38 CHECK (2026-12-27, overnight, autonomous; Space c4dcd788, built on 242bff99; PR #152; scripts <scratchpad>/c0638 (note: yesterday's
c0638 dir was reused, not moved; its live/new/tools files were overwritten)). PUBLISHED (index.json, ties.json, speed.json, tb41.json; results.json,
tb21.json, index.html unchanged): TB 4.1 gap rows Muse 1.5 GSQ-RCO IQ3_XXS 20.0 (50/50; fix done), NVFP4 vLLM 32.7 (49/50; fix done),
GSQ-RCO IQ3_S 24.5 (49/50, status set to rerunning: its fix only waits on wdm-design) and UD-Q5_K_XL 34.7 (49/50, fix only waits on
wdm-design: published now by the >=48/50 rule); TB 4.1 attempt-3 tasks so far (DSF UD-IQ2_XXS 35.0, Muse UD-Q4_K_XL 28.3, Q38FN Q2 9.0).
HELD BACK: ThinkingCap NVFP4 xhigh TB 4.1 gap (48/50, 8.3): its fix still runs music-harmony + wdm-design. Index: completed 2nd DeepSWE
attempts averaged in (UD-Q5_K_M 74.15 -> 73.95 #15, GSQ-RCO IQ3_S 72.85 -> 71.75 #18 -> #21, IQ2_XS 71.4 -> 70.1 #23 -> #28, IQ2_S 67.85 -> 69.6
#33 -> #29, Uncensored IQ3_XXS 65.4 -> 64.3 #34 -> #35, GSQ-RCO IQ3_XXS CI only); 99 ranked. DeepSWE board: no changes (GigaChat hand-set
unscored_tasks kept: live results.json republished as is). Memory guard ok. Playwright live (static URL), desktop dark + iPhone 13 light/dark:
no JS errors; HOVER CONFIRMED (fixed script <scratchpad>/c0638/tools/chk0638.js: charts are SVG, not <tr>; it hovers marks found by their
d3 datum and requires the visible .ds-tip to contain the model name) on lbTb41 for the 4 new rows and on scoreChart; frontier scatter marks
of overlapping points show the nearest neighbour's card (expected).
REP2 DEEPSWE NVFP4 (vLLM) ended at 109/113 graded (expr-try-catch-errors, gql-incremental-graphql-delivery, koota-composite-trait-aspects,
pwntools-tube-multiplexing): PR #152 (rep2-deepswe-pi-fix rows += muse15meta-nvfp4), nemo_rep2_fix.json += it (backup .bak-c0638).
SWAP swap_c0638.sh (= swap_c0608.sh, rep2 fix assertion by key incl. the new row): NEW CONTROLLER 6b30bef5b24e6835cb6f4471 (dry
6b30bec8b24e6835cb6f4432; 153 KiB, work-branch head c15cb6d9), READY 07:32, sources retired, one controller (replaced 6b30ae8c); 64 pending.
The fix launched 07:33 on h200 (6b30bf35). NEXT: rep2-deepswe ThinkingCap NVFP4 xhigh is at 108/113 with parts -1/-6 still running: fix
suite for what stays ungraded once they end.
LOW SCORES: no deferral, no cancels (rep3-tb41 q38fn-q2 2/31 = 6.5% after 25+: above 5%, runs on; Puli 1.5 TB 4.1 fix 0/9, small model).
IDLE (01:55 rule): none. 0-busy jobs all have a trial inside its agent limit (rep2-deepswe iq2s-6, tcap-1/-6; rep3-deepswe iq3srco-5/6/7,
q4km-6; rep3-tb41 muse15-q8 and the iq3s / q5kxl TB 4.1 fixes on wdm-design); rep2-deepswe iq2xs-6 finished and uploaded. GPU H200 50/50,
RTX 15/15 (06:40, 07:37). Busy slots 58% (126/216, 57 jobs) + Neutrino-2 (no metrics).
NEUTRINO-2: TB 2.1 42/88 finished (6 pass); DeepSWE parts 9/9/9/8 finished, 0 pass. Not published.
AUTOMATIONBENCH: 25 of 31 rows at 300/300; publish_ab.sh exit 3 (6 DeepSeek h200x2 rows running). Scores not here.

08:08 SWEEP (2026-12-27, overnight, autonomous). GPU H200 50/50, RTX 15/15 (08:10; controller 08:28-08:34 the same). Busy slots 53% (113/212,
57 jobs) + Neutrino-2: all 5 fermion /health ok. Scan: <scratchpad>/idle_0808.txt. IDLE (01:55 rule): none. 0-busy jobs all have a trial
inside its agent limit (DeepSWE 5400 s x 2.5 = 3.75 h): rep3-deepswe iq3srco-5/-6/-7 and q4km-6 (last trial starts 05:11-05:35, limits end
~08:56-09:20, +30 min), q5km-6 / q5kxl-6 (starts to 06:13 / 06:31); gap-tb41 muse15-q5kxl fix on wdm-design (started 03:29, 8 h limit ~11:30)
and the ThinkingCap NVFP4 xhigh TB 4.1 fix (started 06:18).
AB-PI-TOP30 DSF UD-IQ1_S (job 6b2ffeba, h200x2, created 17:51 12-26): running and progressing, not idle (160/300 tasks in the log, 6 domains at
22-29/50 each, 6/6 slots busy, no job timeout set). Nothing in OpenEvals/automationbench-local-results yet: the run uploads per domain when a
domain finishes ("<domain> done" commits), and no domain has. check.sh missed it because its job list is hard-coded from the first batch
(6b2fa5..) and never had this requeued job: added "6b2ffeba... dsf-iq1s" to <scratchpad>/abpi_test/check.sh. At ~11 tasks/h it needs ~13 h more.
REP2 DEEPSWE: Muse 1.5 NVFP4 (vLLM) fix done, 113/113 graded. ThinkingCap NVFP4 xhigh parts -1/-6 ended at 109/113 graded (sandbox deaths:
kombu-single-active-consumer-priority, scriggo-method-declarations, pebble-durability-wait-apis; verifier timeout: koota-composite-trait-aspects):
PR #153 (rep2-deepswe-pi-fix rows += tcap-nvfp4-xhigh), nemo_rep2_fix.json += it (backup .bak-c0808).
SWAP swap_c0808.sh (= swap_c0638.sh, rep2 fix assertion incl. the new row): NEW CONTROLLER 6b30cbb4b24e6835cb6f5c13 (dry
6b30cb72b24e6835cb6f5bbe; 152 KiB, work-branch head 50619680), READY 08:27, sources retired, one controller (replaced 6b30bef5); 55 pending.
The fix launched 08:27 on rtx (6b30cbf9).

09:20 2026-12-27 USER DECISIONS (user back; PR #154, merged into this branch at 1fe06588).
1. NEUTRINO-2 DEEPSWE STOPPED EARLY (user: "Yes cancel it"). OFF_KEYS += n2-deepswe-pi__neutrino2-1..4, swapped first, then the four
parts were cancelled at 09:29 (6b3025301ba84414f297e561, 6b302530b24e6835cb6da442, 6b302b401ba84414f297f35d, 6b302e9b1ba84414f297fc4f) with their 16 still-running
sandboxes (cpu-basic, harbor-env = their DeepSWE tasks). At the cancel: 51 of 113 trials finished, 0 passed; 47 ended in AgentTimeoutError
at the 13,500 s limit and 4 ended inside it with reward 0 (dynamodb-toolbox-lazy-recursive, happy-dom-deterministic-intersec..., ink-grid-box-layout,
koota-query-predicates). The looping (identical tool calls repeated) is genuine model behaviour (01:45 note). DeepSWE traces already uploaded stay;
nothing deleted. The Neutrino-2 DeepSWE row stays UNRANKED (not on the DeepSWE board, no index). n2-tb21-pi (6b30252f1ba84414f297e557) keeps
running to the end. WHEN TB 2.1 PUBLISHES, the board note for Neutrino-2 says (factually): DeepSWE was stopped early by the user's decision after
51 of 113 trials, none passed, 47 of them ran to the agent time limit repeating identical tool calls. (Check the 4 that ended inside the limit
before writing "every trial"; as of 09:29 not every trial hit the limit.) The freed 2 H200 + 2 RTX were refilled at 09:30 by rep3-deepswe-pi
muse15ac-iq3xxs-3/-4 (rtx) and -5/-6 (h200), the first jobs launched with the bash limit. n2 parts not relaunched.
2. PI BASH TOOL CALLS STOP AFTER 30 MIN (user: "Ok"). Pi 1.10 has a per-call `timeout` on its bash tool but no default; harbor_hf/pi_agent.py
now writes /tmp/.pi-agent/extensions/bash-timeout.js at setup, which sets timeout=PI_BASH_TIMEOUT_S (default 1800, 0 = off) on every bash
call without one and lowers a longer one. Pi kills the command's process group and the agent gets "Command timed out after 1800 seconds" with
the output tail, then carries on (not a trial failure). Agent/verifier timeouts and scoring unchanged; sub-30-min commands (wdm-design's
600-900 s sleeps) unaffected. AutomationBench Pi runs use no built-in tools (no bash), unaffected. Tests tests/test_pi_bash_timeout.py (incl.
a real Pi 1.10.0 end to end against a fake model: hung command killed, background child too, timeout message + output seen). Archive 139,160 /
200,000 chars. APPLIES TO JOBS LAUNCHED FROM 2026-12-27 09:26 UTC (controller 6b30d98b, GIT_REF 1fe06588); jobs launched before keep no limit.
For board methodology: "From 2026-12-27, a single shell command in an agent's run is stopped after 30 minutes."
NOTE FOR THE 3-HOURLY CHECK: at the next Space publish, add that line to the methodology note (methodology.html, <scratchpad>/meth/body.html
-> publish_v01.py). Do not publish for it separately.
SWAP swap_c0920.sh (= swap_c0808.sh + n2-deepswe-pi all-off assertion + bash-limit code check; run script swap_c0920_run.sh waits on
swap.lock): NEW CONTROLLER 6b30d98bb24e6835cb6f6e10 (dry 6b30d959b24e6835cb6f6de6; ~149 KiB, work-branch head 1fe06588), READY 09:26,
sources retired, one controller (replaced 6b30cbb4); 45 pending. H200 50/50, RTX 15/15 at 09:26.
ALSO: AngelSlim Hy4.1-flash GGUF waits for dedicated (merged) llama.cpp support; do not retry before that (user). The hourly overnight idle
sweep is switched OFF (user back); the 3-hourly checks continue.

09:08 SWEEP (2026-12-27, overnight, autonomous). GPU H200 50/50, RTX 14->15/15 (09:08, transient; controller filled it next cycle; 09:36
50/50, 15/15). Busy slots 51% (109/212, 56 jobs) + Neutrino-2 (no metrics; /health not checked this time, logs: TB 2.1 61/88 finished,
still writing at 09:22; DeepSWE parts taken off the queue by PR #154, left to the coordinator). Scan: <scratchpad>/idle_0908.txt.
IDLE (01:55 rule): none. The 08:08 tails rep3-deepswe muse15ac-iq3srco-5/-7 and muse15ac-q4km-6 COMPLETED on their own; iq3srco-6 waits
on pwntools (no requests since 05:46; its last trial started <= 05:39, limit+30 min ~09:54: re-judge next sweep). Other 0-busy jobs
(rep3-deepswe q5km-6 ~10:32, q5kxl-6 ~10:59, muse15gsq-iq3s-5/-6/-7 and muse15meta-nvfp4-3/-6 ~12:00-12:22, conservative last-start =
10th finish; gap-tb41 q5kxl / tcap fixes on wdm-design, 8 h limit) are inside their limits. Timestamped logs: <scratchpad>/tslogs.py.
QUEUE DEPTH (09:10, controller 6b30cbb4): 46 pending, 9 of them deferred; 37 launchable, ALL RTX-flavoured (15 rep3-deepswe parts,
16+1 rep3-tb21, 5+1 rep3-tb41; ~370 GPU-h), H200 fed only by spill -> both flavors dry in ~3-4 h at ~10-13 launches/h.
ADDED (PR #155, approved top-30 repeats): REPEAT_TOP30_B = the 8 index top-30 rows (live index.json 07:13) without repeats: muse15ora-3p1,
-2p5, nemogsq-iq3xxs, -iq2s, -iq2xs, -iq3s, hy41f-int4, nemogsq-iq2xxs -> rep2/rep3-deepswe-pi (8 parts <=15 tasks each, all 113;
row_tasks_rep.json + fine_rows.json updated, backups .bak-c0908) and rep2/rep3-tb21-pi. 132 specs (~420 GPU-h; hy41f-int4 on H200, the rest
RTX + spill). Checked by <scratchpad>/top30/cmp_new30.py: new specs = first attempt (rq-* / hy41-*) except TASKS/JOB_NAME/GIT_REF; old rep
specs unchanged. NOT added (next fill-up if needed): TB 4.1 gaps for these rows (TB 2.1 >= 20%).
SWAP swap_c0930.sh (= swap_c0920.sh incl. n2-deepswe-off check, rep2-deepswe len 328, cmp_new30 check): NEW CONTROLLER
6b30db82de475a52db2cbada (dry 6b30db54de475a52db2cbac2; 164 KiB, work-branch head abf6793e), READY 09:34, sources retired, one controller
(replaced 6b30d98b); 184 pending. First launch rep2-deepswe-pi hy41f-int4-1 (h200, 09:34).

10:00 2026-12-27 USER DECISION: TB 4.1 FIRST ATTEMPTS FOR THE NEW TOP-30 ROWS (user: "queue them ahead of the 3rd attempts"; PR #156, merged
into this branch at 1bd7ffa8). New suite gap2-tb41-pi (same terms as gap-tb41-pi: models.yaml settings, the 50-task TB 4.1 subset, 1x agent
limits, 24h job limit, one job each, not priority, N_CONCURRENT=4, traces OpenEvals/terminal-bench-harbor-traces; jobs gap2-tb41-pi-<row>,
read by the TB 4.1 board via runs.py BOARDS["tb41"]["suites"]; fix reruns are tb41-pv-<row>-fix as usual): the 7 REPEAT_TOP30_B rows with no
TB 4.1 run, all TB 2.1 >= 20% on the live tb21.json (79.5-86.4%): muse15ora-3p1, muse15ora-2p5, nemogsq-iq3xxs, -iq2s, -iq2xs, -iq3s,
-iq2xxs. SKIPPED hy41f-int4 (its hy41-tb41-pi run is on the live tb41.json, 12.5%, 48/50). All 7 are rtx-pro-6000 (as their TB 2.1 runs;
spill to H200 per the usual rule), ~7 x 22-24 h = ~160 GPU-h (RTX TB 4.1 first attempts ran 22-24 h). Specs differ from each row's
rq-tb21-pi spec only in BENCHMARK/TB_REVISION/TIMEOUT_MULTIPLIER/TASKS/JOB_NAME.
ORDER: submit line ... rep2-deepswe-pi rep2-tb21-pi gap2-tb41-pi rep3-deepswe-pi rep3-tb21-pi rep3-tb41-pi ... (rebuild_submit_wt.sh, + build
line; backup rebuild_submit_wt.sh.bak-c1000). In the controller's (defer, not priority) stable sort, non-deferred: gap2 at 977-983 of 1422,
after every fix / ab-pi-top30 / rq / rep2 spec (last 976), before the first rep3 spec (984). Deferred specs (e.g. old tb41-srv/res fixes)
stay last by design. So on RTX they launch once the remaining rep2 RTX specs are out; H200 slots can still take H200-flavoured rep3 specs
(e.g. rep3-deepswe hy41f-int4) while RTX is full, as before.
SWAP swap_c1000.sh (= swap_c0930.sh + gap2-tb41-pi spec checks + submit-order and sorted-order checks; run script swap_c1000_run.sh edits
rebuild_submit_wt.sh under swap.lock; no count assertion changed): NEW CONTROLLER 6b30e5c9de475a52db2ccc4d (dry 6b30e59dde475a52db2ccba9;
~165 KiB, work-branch head 1bd7ffa8), READY 10:18 (269 specs), sources retired, one controller (replaced 6b30db82); 180 pending. First
launches: rep2-tb21-pi hy41f-int4 (h200, 10:18), rep2-deepswe-pi muse15ora-3p1-4 (rtx, 10:20), rep3-deepswe-pi hy41f-int4-1 (h200, 10:20).
H200 49/50, RTX 15/15 at 10:18. (A first swap attempt at 10:01 was stopped in the rebuild phase, and one at 10:09 failed its own order check
on deferred specs before any cancel; the old controller ran throughout.)

09:38 CHECK (2026-12-27, user awake; Space a0c50eab + 6e427aef, built on cf534cb4 (chart image exporter kept: index.html not republished);
PR #157; scripts <scratchpad>/c0938 (note: an old 12-26 c0938 dir was reused; tools/live/new/out are this check's)).
PUBLISHED 1 (a0c50eab: index.json, ties.json, speed.json, tb41.json, methodology.html): TB 4.1 gap rows complete: Muse 1.5 UD-Q5_K_XL 34.0
(50/50) and GSQ-RCO IQ3_S 26.0 (50/50); Qwen4 ThinkingCap NVFP4 (vLLM, xhigh) joins TB 4.1 at 8.2 (49/50, rerunning: its gap fix only waits on
wdm-design, the >=48/50 rule); attempt-3 tasks so far (DSF Q2_K_XL 39.7, IQ2_XXS 34.7, Muse Q8_0 29.7 (rep3 complete), Q4_K_XL 27.7, Q38FN Q2
8.3). Index: Muse 1.5 NVFP4 vLLM DeepSWE att. 2 fix (71.95 -> 72.15, #19), ThinkingCap NVFP4 xhigh DeepSWE att. 2 fix (63.55 -> 63.05),
Uncensored Q4_K_M DeepSWE att. 3 (71.4 -> 71.1, #23 -> #24). METHODOLOGY: "From 2026-12-27, a single shell command in an agent's run is
stopped after 30 minutes." appended to Testing parameters > Time limits (methodology.html).
PUBLISHED 2 (6e427aef: index.json, ties.json, speed.json): repeats that ended at 09:56-09:58: Muse 1.5 UD-Q5_K_M DeepSWE att. 3 (73.95 -> 74.1,
#15), Uncensored IQ3_S_RCO DeepSWE att. 3 (68.8 -> 68.25, #31 -> #32), ThinkingCap NVFP4 xhigh TB 2.1 att. 2 (-> 61.6, #37 -> #42). 99 ranked.
DeepSWE board unchanged (grade_results_json: 0 pass-rate changes; live results.json kept, GigaChat unscored_tasks untouched). TB 2.1 board
unchanged. Memory guard ok both times. Playwright live (static URL) light/dark desktop + iPhone 13: no JS errors, hover confirmed on new TB 4.1 /
index rows (frontier scatter overlaps show the neighbour's card, expected; ThinkingCap NVFP4 xhigh is outside the TB 4.1 top-30 default view).
HELD: TB 4.1 gaps muse15gsq-iq2xs (45/50, fix 1/5 done), muse15ac-gsqiq2xxss (37/50, fix 5/13). Neutrino-2 TB 2.1 still running (66/88 at
09:42, 10 pass of 64 scored): not published.
IDLE: rep3-deepswe muse15ac-iq3srco-6 was NOT idle: its pwntools trial hit the agent limit at 08:39 and sat in the verifier (1800 s x 2.5 =
75 min, to ~09:54); the job ended on its own 09:56 (13/14 scored, pwntools ungraded; rep3 attempt 112/113, no fix needed). rep2-tb21-pi
muse15meta-nvfp4 finished 88/88 at 09:33 (results synced live: 88 finished, 87 scored) then sat 45 min with no requests: PR #157 OFF_KEYS +=
rep2-tb21-pi__muse15meta-nvfp4, swapped; the job then COMPLETED on its own (~10:30) before any cancel, so nothing was cancelled.
SWAP swap_c1020.sh (= swap_c1000.sh + rep2-tb21-pi off check; cmp_new30_c1020.py allows that one off change; run script swap_c1020_run.sh
checks the gap2 rebuild edits): NEW CONTROLLER 6b30e8cab24e6835cb6f872d (dry 6b30e89cde475a52db2ccfee; 164 KiB, work-branch head fa960364),
READY 10:31, sources retired, one controller (replaced 6b30e5c9); 174 pending. (A first c1020 attempt built from swap_c0930.sh was stopped in
its rebuild phase when 6b30e5c9 appeared; nothing cancelled.)
LOW SCORES: no deferral, no cancels (rep3-tb41 q38fn-q2 2/35 = 5.7%, above 5%; Puli fix small model; gap fix gsqiq2xxss 0/5, fix run).
GPU H200 50/50, RTX 15/15 (09:46, 10:32). Busy slots 52% (113/216, 57 jobs). QUEUE: 184 pending after the 09:30 top-up; 174 at 10:32.
DISK: the container disk was full at 09:50 (cp failed); freed 12 GB by deleting day-old blobs of the local HF cache of
OpenEvals/deep-swe-harbor-traces (re-downloadable). Watch disk use.
AUTOMATIONBENCH: publish_ab.sh exit 3 (25 of 31 rows at 300/300). Scores not here.

11:30 2026-12-27 VERIFY FINDINGS ACTED ON (first live run of the verify check; PRs #159 and #160, merged into this branch at 1f18b68e
/ 4cbf3b74; PR #158 (verify skill) merged by the coordinator at 823eae59).
TOP-30 RULE (live index.json of the 10:02 publish): OFF_KEYS += rep3-tb21-pi__nvfp4 (Qwen4 NVFP4 vLLM, #37), rep3-tb21-pi__tcap-nvfp4-xhigh
and rep3-deepswe-pi__tcap-nvfp4-xhigh-1..8 (ThinkingCap NVFP4 xhigh, #42). All were pending; nothing cancelled. rep3-deepswe nvfp4 had
already completed (kept). Still queued at #32-35 (verify WARN, not FAIL): muse15ac-iq3srco #32, q38fn-q4 #33, q38fn-q2 #34,
muse15ac-iq3xxs #35.
USER DECISION (2026-12-27 ~11:45, "Ok"): DROP the tb41-pv2-rest specs of muse15ac-iq2xxsrm (#40, parts -1/-2) and qwen4-piad-q8 (#68), both
outside the top 30 and approved before the top-30 rule. OFF_KEYS += the three keys (PR #160). None was running; nothing cancelled. The other
tb41-pv2-rest specs (qwen4-q2, inkling-iq1-1..3, deferred) are unchanged.
TB 4.1 GAP ROWS CUT BY THE 24 H LIMIT: gap-tb41-pi-dsfgsq-iq1s (6b2ed3a5, 23/50 scored, 4.35%) and -iq1m (6b2ed3a4, 28/50, 21.4%) ended in
ERROR "Job timeout" at ~20:35 on 12-26 with no fix run; TB 2.1 67.0% / 75.0% (>= 20%). New suite gap-tb41-res-fix (= gap-tb41-pi-fix with
prefix tb41-res, max_part=12; FIX_TASKS <scratchpad>/gap_tb41_res_fix.json: iq1s 27 tasks, iq1m 22): jobs tb41-res-<row>-fix-1..3 / -1..2
(9 / 11 tasks each, h200x2, priority), read after the first attempt by runs.py first_attempt_runs. Split because one job finished only 23-28
tasks in 24 h. Launched 11:54-11:59 (iq1m-1 6b30fc67, iq1m-2 6b30fcb7, iq1s-1 6b30fd8c; the rest follow as H200s free). WATCH: dsfgsq-iq1s
TB 4.1 is at 1/23 = 4.35%; rule (a) defers the rest if it is still under 5% once >= 25 of 50 are scored.
H200 QUEUE: spill confirmed working (controller 11:04-11:31 launched rtx-flavoured rep2-deepswe muse15ora-2p5 / nemogsq-iq3xxs parts on
h200); the new fix jobs add ~10 H200s of H200-flavoured work. No filler invented.
REP2-TB21 muse15gsq-iq2xs (6b3084f8): two llama-server segfaults (exit 139) at 10:43:11 and 10:43:26, restarted by the supervisor;
circuit-fibsqrt and install-windows-3.11 ended on ModelServerError (500), large-scale-text-editing on a sandbox death. Finished 88/88 at
11:24, 85 scored = the TB 2.1 minimum (85; install-windows-3.11 is excluded from the board anyway): the attempt counts, NO FIX RUN NEEDED.
At 11:52 the job was still RUNNING with no upload line since 11:24: if it has not completed by ~12:10, it is idle under rule 3 (cancel,
OFF_KEYS, as muse15meta-nvfp4 at 10:20).
AB-PI-TOP30 dsfgsq-iq1s: 14.7 tok/s per request (informational).
SWAPS: swap_c1130.sh (= swap_c1020.sh; rep3 off assertion += nvfp4, tcap-nvfp4-xhigh and the 8 DeepSWE parts; gap-tb41-res-fix spec checks;
cmp_new30_c1130.py allows those off changes; run script swap_c1130_run.sh adds the build line and the submit entry after gap-tb41-pi-fix to
rebuild_submit_wt.sh, backup .bak-c1130): NEW CONTROLLER 6b30fa17b24e6835cb6fad6e (dry 6b30f9ebb24e6835cb6fad16; 162 KiB, head 1f18b68e),
READY 11:44, sources retired, replaced 6b30e8ca. Then swap_c1150.sh (= swap_c1130.sh, tb41-pv2-rest assertion now expects the three keys off,
+ verify-code check): NEW CONTROLLER 6b30fd06b24e6835cb6fb4ba (dry 6b30fcd9b24e6835cb6fb488; ~162 KiB, head 4cbf3b74), READY 11:57, sources
retired, one controller (replaced 6b30fa17); 137 pending. H200 48-50/50, RTX 15/15.
VERIFY after the swap (python -m scripts.verify --only worth, 12:01): 2.2 repeats WARN only (the #32-35 rows above), no FAIL; worth section
PASS 6 WARN 2 FAIL 0.
DISK: scratchpad 40.6 -> 16.8 GB (23.7 GB freed): unreferenced dirs with no file newer than 12-26 00:00, the 12-24/12-25 flow dirs
(c*_1224, c*_1225), and the worktrees wt-memguard (branch merged, deleted), wt-merge, wt-tbs, wt_tbs. Kept: every dir a swap/rebuild
script, flow, running process or this PLAN names, the venvs hvenv/monvenv, and the 12-26 flow dirs (c0038_1226 4.7 GB, c0338_1226).
12:20 2026-12-27 VERIFY FOLLOW-UPS (verify run 12:04; PR claude/verify-followups).
TOP-30 MARGIN: user delegated ("Do whatever you think is best"); decision: margin 31-35 keeps queued repeats. A row that dropped to
#31-35 after its repeats were queued keeps them (repeats near the cutoff decide whether it belongs in the top 30); at #36 or lower its
pending (not running) repeats are deferred, as done at 11:30 for #37/#42; NEW repeats are still queued only for the top 30. So
muse15ac-iq3srco #32, q38fn-q4 #33, q38fn-q2 #34 and muse15ac-iq3xxs #35 keep theirs; queue unchanged. Verify 2.2 (rules.TOP_MARGIN,
logic.repeat_verdict): #31-35 INFO, pending at #36+ FAIL, running at #36+ WARN. By rank alone: verify can't tell a new pending repeat
spec from one queued while the row was in the top 30.
SAMPLING (verify 3.3 WARN for puli15, q38fn-q2, tcap-nvfp4-xhigh): cards read; each row's engine default equals the card's
recommendation, so nothing to report as a mismatch and nothing changed or requeued. Pi sends no sampling parameters, so the server
default runs. puli15: vLLM --generation-config auto applies generation_config.json (temp 1.0, top_p 0.95, top_k 64; unpack.py copies it
into the served dir) = the card's stated defaults. tcap-nvfp4-xhigh: generation_config.json temp 1.0, top_p 0.95, top_k 20 (min_p 0 is
vLLM's default) = the main card's temp 1.0 / top_p 0.95 / top_k 20 / min_p 0.0. q38fn-q2 (and q38fn-q4/-iq1, same card and server):
llama.cpp gets serve_llama.sh's default flags --temp 1.0 --top-p 0.95 --top-k 20 --min-p 0 --presence-penalty 0 --repeat-penalty 1.0
(unchanged since 2026-12-09) = the card's thinking-mode settings. Recorded in verify rules.SAMPLING_CHECKED (models.yaml has no sampling
field: comments on the rows only, so job specs are unchanged and no controller swap is needed); 3.3 accepts these rows while the default
still applies (no --generation-config / LLAMA_SAMPLING added).

12:38 CHECK (2026-12-27, user awake; Space 4777ce54, built on 6e427aef (index.html and methodology.html not republished: chart
image exporter cf534cb4 and the 30-min shell-limit line a0c50eab kept); PRs #162 (merged, fcd76864) and this note; scripts
<scratchpad>/c1238 (yesterday's 12-26 c1238 moved to c1238_1226; its detached wt worktree was lost and pruned, re-derivable)).
VERIFY (python -m scripts.verify, 12:38): PASS 18, WARN 4, FAIL 1, SKIP 2. FAIL 2.1: rep3-tb41-pi q38fn-q2 (Qwen3.8-Flash-Next
UD-Q2_K_XL, index #34) attempt 3 at 2/41 scored (4.9%), 45/50 finished -> rule (b). WARN 2.2: rows #32-35 (muse15ac-iq3srco,
q38fn-q4, q38fn-q2, muse15ac-iq3xxs) keep their queued repeats (rule: 31-35 keep, >= #36 dropped; no pending repeat for a row
at #36 or lower). WARN 2.6: ab-pi-top30 dsfgsq-iq2xxs 19.4 tok/s per request at 4 in flight (informational, already running).
WARN 3.3: puli15, q38fn-q2, tcap-nvfp4-xhigh set no sampling (resolved by the merged verify follow-up #161: recorded in
SAMPLING_CHECKED; the 13:00 --only setup run passes 3.3). WARN 3.5: jobs launched before 09:26 lack the Pi bash limit (by design)
and ab-pi-top30 dsf-q2kxl predates the AB 429 retries.
LOW SCORE ACTED ON (PR #162): deferred_low.json tb41 += q38fn-q2 [6.0, 50, 4.9, 41]. SWAP swap_c1250.sh (= swap_c1150.sh +
assertion that the rep3-tb41 q38fn-q2 and q38fn-q4 specs are deferred; run script swap_c1250_run.sh): NEW CONTROLLER
6b310ae8b24e6835cb6fc879 (dry 6b310acfb24e6835cb6fc86e; ~158 KiB, head fcd76864), READY 12:56, sources retired, one controller
(replaced 6b30fd06). Then CANCELLED rep3-tb41-pi q38fn-q2 (6b2fbf201ba84414f296b3fb, 46/50 finished, 2/42 scored = 4.8% at
the cancel) and its 3 in-flight trial sandboxes (6b30f092, 6b30f842, 6b31069c: lake-temp-glm, rs-archive-clone,
data-anonymization). Its finished tasks stay on the TB 4.1 board as attempt-3 tasks so far (row 8.3 -> 8.0).
PUBLISHED (4777ce54: index.json, ties.json, speed.json, tb41.json). TB 4.1: Muse 1.5 GSQ-RCO IQ2_XS joins at 14.6 (48/50, #23 of
78, rerunning: gap fix 3 of 5 scored) and Loyal Puli 1.5 at 2.1 (48/50, #66, rerunning; small model, runs to the end), as
ThinkingCap NVFP4 xhigh at 09:38 (>= 48/50 rule); attempt-3 tasks so far: DSF UD-Q2_K_XL 39.7 -> 39.3, Muse 1.5 UD-Q4_K_XL 27.7
-> 27.3, Q38FN Q2 8.3 -> 8.0. Index (2nd/3rd attempts whose runs all ended; running runs left out by index_ended.py): Ora 3.1bpw
DeepSWE att. 2 (75.65 -> 75.0, #7 -> #10); UD-Q5_K_M TB 2.1 att. 2 (74.1 -> 74.95, #15 -> #11); UD-Q5_K_XL DeepSWE att. 3 + TB
2.1 att. 2 (74.25 -> 74.8, #14 -> #12); GSQ-RCO IQ3_S (71.75 -> 72.25, #21 -> #19); NVFP4 vLLM (72.15 -> 71.4, #19 -> #21);
GSQ-RCO IQ3_XXS (71.55 -> 70.85, #22 -> #25); GSQ-RCO IQ2_XS incl. rep2-tb21 (85/88 scored, counts) (70.1 -> 69.8, #28); GSQ-RCO
IQ2_S (69.6 -> 69.0, #29 -> #30); Uncensored IQ3_XXS (64.3 -> 64.2, #35). Top-30 membership and ranks 31-36 unchanged. 99
ranked. DeepSWE board unchanged (grade_results_json 0 pass-rate changes; live results.json kept, GigaChat unscored_tasks
untouched); TB 2.1 board unchanged. verify --only setup --publish-dir: PASS 7 WARN 1 (3.5 above) FAIL 0; memory guard ok.
page_check.js (light/dark desktop + iPhone 13): no JS errors, 38/42 hovers confirmed, the 4 others frontier-scatter overlaps
(neighbour's card, expected); chart downloads carry no description text.
NOTE: the Space build needs the generated queue/ dir in the build worktree (runs.py suite_entries); without it the n3-tb21-pi
parted rows (dsfgsq-*) lose TB 2.1 and drop to unranked. Copy queue/ from <scratchpad>/wt after a swap's rebuild.
HELD: TB 4.1 gap fixes still running: muse15ac-gsqiq2xxss (fix 0/5 scored, row < 48/50), tcap-nvfp4-xhigh (live, fix 0/1),
muse15gsq-iq2xs and puli15 (published above, fixes running). dsfgsq iq1s / iq1m TB 4.1 res-fix parts running: iq1s 2/24 (8.3%,
rule (a) at 25+ scored), iq1m 28+1 scored; not on the board until >= 48/50. rep3-tb41 dsf-q2kxl, dsf-iq2xxs, muse15-q4 still
running. NEUTRINO-2 TB 2.1 (6b30252f) still running: 76/88 finished, 10 of 74 scored passed; /health ok. Not published
(apply_n2_space.py + fermion_mem at its publish; DeepSWE row stays unranked with the 09:20 wording).
GPU H200 50/50, RTX 15/15 (12:38 verify; controller 13:15). Busy slots 53% (117/222, 54 jobs). QUEUE 112 pending at 13:15
(RTX ~73 h at 15; H200 fed by spill). AUTOMATIONBENCH: publish_ab.sh exit 3 (28 of 31 rows at 300/300). Scores not here.

13:40 2026-12-27 USER DECISION: AUTOMATIONBENCH (PI) FOR THE NON-TOP-30 FRONTIER ROWS (user: "yes, queue them and keep tonight's
publish"; PR #164, merged into this branch at dfc36653). Frontier = index vs minimum VRAM, local runs, broken quants out, as the
Space draws it (live page of the 12:56 publish, 4777ce54; script <scratchpad>/abfr/tools/front.js). Its rows outside the top 30:
LFM3 1.7B QAD-Q4_0 and Q8_0 (#97, #94; SKIPPED, user agreed: too small to score), Loyal Puli 1.5 Ternary (puli15, #93), Muse 1.5
Uncensored GSQ-RCO IQ2_XXS_S (muse15ac-gsqiq2xxss, #80), Magnitude IQ2_XXS (muse15mag-iq2xxs, #50), Uncensored IQ2_XXS_RM
(muse15ac-iq2xxsrm, #40); then the frontier enters the top 30 (GSQ-RCO IQ2_XS #28, Ora 2.5bpw #15, ...). No other non-top-30 row.
None of the four was in any AutomationBench suite. NOTE: Ora 3.1bpw (#10) and Ora 2.5bpw (#15) are top-30 frontier rows with NO
AutomationBench run (AB_TOP30 predates them); not queued, not asked.
NEW SUITE ab-pi-frontier (scripts/queue_suites.py AB_FRONTIER): same terms as ab-pi-top30 (AGENT=pi, the 300-task subset, 50-response
cap, string arguments where the vLLM parser decodes all (Puli: muse_glimmer, automatic), private OpenEvals/automationbench-local-results,
JOB_TIMEOUT 48h, not priority); serving = each row's index spec (env equal to puli15-deepswe-pi / mag-tb21-pi / gap-tb41-pi except
benchmark keys): puli15 on one H200 (patched vLLM ae66c5e, VLLM_UNPACK, puli_credit middleware), the three Muse GGUFs on one RTX PRO
6000; N_CONCURRENT 4 = the row's server slots, as ab-pi-top30's one-GPU rows (6 only for API / 2-GPU rows). Estimate ~4-5 h per row
on one GPU (ab-pi-top30 one-GPU Muse rows took 3.8-5.2 h): ~13-15 RTX GPU-h + ~5 H200 GPU-h. Jobs ab-pi-frontier-<row>.
ORDER: submit line ... rep2-deepswe-pi rep2-tb21-pi gap2-tb41-pi ab-pi-frontier rep3-deepswe-pi ... (rebuild_submit_wt.sh + build line,
backup .bak-c1340). Controller sort (non-deferred): ab-pi-frontier at 984-987 of 1415, after the last rep2/gap2/rq/fix spec (983),
before the first rep3 spec (988). verify 2.8 on the live queue: "rep2 > tb41-gap > ab-pi-frontier > rep3".
VERIFY (PR #164): 2.2 accepts exactly these four rows in ab-pi-frontier outside the top 30 (rules.TOP30_EXCEPTIONS, INFO; LFM3 not);
2.8 has the ab-pi-frontier category; 2.5 accepts a one-GPU AutomationBench row at its server slots. RULES.md + tests updated.
BOARD: tonight's AutomationBench publish does NOT wait for these rows: build_ab_json.py --require-done reads ab-pi-top30 + the
ab-pi-probe row (31 rows) only (checked: rows_spec() = 31, none of the four); publish_ab.sh unchanged.
NOTE FOR THE 3-HOURLY CHECK: after the AB board's first publish, add each FINISHED ab-pi-frontier row (300/300) to the AutomationBench
board (build_ab_json.py: read ab-pi-frontier rows that are done, never gate on them), keeping the top-30 default view (frontier rows
outside the default selection, as on the index charts). Scores stay out of PLAN and git.
SWAP swap_c1340.sh (= swap_c1250.sh, gap2 submit-order assertion now with ab-pi-frontier, + check that the 4 ab-pi-frontier specs exist
with the right flavor/terms/serving and sort between rep2/gap2 and rep3; run script swap_c1340_run.sh edits rebuild_submit_wt.sh under
swap.lock): NEW CONTROLLER 6b311411de475a52db2d17b9 (dry 6b3113f8de475a52db2d17a8; ~158 KiB, head dfc36653), READY 13:35, sources
retired 13:35, one controller (replaced 6b310ae8). FIRST LAUNCH: ab-pi-frontier puli15 on h200 at 13:37 (6b311493). The three RTX rows
wait for the remaining rep2/gap2 RTX specs (or an H200 spill slot). verify --only worth 13:37: PASS 8, WARN 0, FAIL 0. H200 50/50,
RTX 15/15.

14:05 2026-12-27 USER DECISION: AUTOMATIONBENCH (PI) FOR THE TWO TOP-30 ORA FRONTIER ROWS (user: "Yeah"; PR #166, merged into this
branch at a1c21c53). Muse 1.5 Ora 3.1bpw (muse15ora-3p1, #10) and Ora 2.5bpw (muse15ora-2p5, #15): top-30 frontier rows with no
AutomationBench run (AB_TOP30 predates them). They join ab-pi-frontier (AB_FRONTIER, now 6 rows), NOT ab-pi-top30: same AB terms as
the other ab-pi-frontier rows (Pi, 300 tasks, 50-response cap, private OpenEvals/automationbench-local-results, JOB_TIMEOUT 48h, not
priority); serving identical to their index specs (rq-tb21-pi: llama.cpp, one RTX PRO 6000, N_CONCURRENT 4 = server slots). Jobs
ab-pi-frontier-muse15ora-*. Same position: controller sort ab-pi-frontier at 984-989 of 1417 (last rep2/gap2/rq/fix 983, first rep3 990).
VERIFY: 2.2 passes them by rank (in "26 rows ... checked against index.json"); NOT added to rules.TOP30_EXCEPTIONS (that list is for
rows outside the top 30); test test_ab_frontier_top30_rows + RULES.md note. BOARD: build_ab_json.py rows_spec() still 31 (neither Ora
row), so publish_ab.sh --require-done is unchanged; tonight's publish does not wait for them. The 3-hourly note above (add finished
ab-pi-frontier rows to the board later) covers them too.
SWAP swap_c1410.sh (= swap_c1340.sh, head must contain a1c21c53, ab-pi-frontier spec check extended to 6 specs with the Ora rows'
serving compared to their rq-tb21-pi specs, order check 6 specs; run script swap_c1410_run.sh, rebuild script unchanged; under
swap.lock 13:52-14:01): NEW CONTROLLER 6b311a2db24e6835cb6fdc5d (dry 6b3119fede475a52db2d1db3; ~157 KiB, head a1c21c53), READY 14:01:43,
sources retired 14:01:59, one controller (replaced 6b311411). First launch after the swap: rep2-tb21-pi nemogsq-iq2xxs on h200 14:03
(6b311abb). The Ora rows wait behind the remaining rep2/gap2 specs. verify --only worth 14:0x: PASS 8, WARN 0, FAIL 0. H200 50/50,
RTX 15/15 (controller 14:02).

15:38 CHECK (2026-12-27, user awake; Space 830f34d5, built on 0a8d6df1 (link-colour CSS and chart image exporter kept: no HTML
republished); PRs #168 (merged, c52725e2) and this note; scripts <scratchpad>/c1538b (a 12-26 c1538 dir already existed, left as is)).
VERIFY (python -m scripts.verify, 15:39): PASS 21, WARN 2, FAIL 0, SKIP 2. WARN 3.5: jobs launched before 09:26 lack the Pi bash limit
(by design). WARN 3.7: gap-tb41-res-fix dsfgsq-iq1m-1: server crash x1 (15:00 segfault), 4 trials ended on server_error; still running:
when it ends, check whether the row reaches 48/50 and queue a small fix for its server-error tasks if not. 1.4: 10.4 h combined (RTX
45 h, H200 fed by spill): no filler. 2.2: ranks 31-35 keep their repeats; no pending repeat at #36 or lower.
PUBLISHED (830f34d5: index.json, ties.json, speed.json (meta only), tb41.json). Index (runs whose jobs all ended): NemoChonk GSQ-RCO
IQ2_XS DeepSWE att. 2 (74.75 -> 74.0, #13 -> #15); GSQ-RCO IQ3_XXS DeepSWE att. 2 (72.45 -> 72.8, #18); Muse 1.5 Ora 2.5bpw DeepSWE att. 2
(74.4 -> 74.0, #15 -> #14); Muse 1.5 GSQ-RCO IQ2_S DeepSWE att. 3 (69.0 -> 69.3, #30 -> #29; Magnitude QAD IQ3_XXS #29 -> #30); NemoChonk
GSQ-RCO IQ3_S #14 -> #13 (unchanged score). Top-30 membership unchanged; 99 ranked. TB 4.1: Muse 1.5 GSQ-RCO IQ2_XS 50/50 14.0 (#23 of 78),
ThinkingCap NVFP4 xhigh 50/50 8.0 (#42), Loyal Puli 1.5 49/50 2.0 (#73) complete after their gap fixes; attempt 3: DSF UD-Q2_K_XL 38.7
(#4) and UD-IQ2_XXS 33.3 (#7) tasks so far (still running), Muse 1.5 UD-Q4_K_XL 27.0 (#13; rep3 job completed, 38 of 50 scored in
attempt 3). DeepSWE and TB 2.1 boards unchanged (live results.json kept: GigaChat unscored_tasks untouched). verify --only setup
--publish-dir: PASS 6 WARN 2 (3.5, 3.7) FAIL 0; memory guard ok. page_check.js live (light/dark desktop + iPhone 13): no JS errors,
44/60 hovers confirmed, the others frontier-scatter overlaps (neighbour's card); downloads carry no description text.
HY4.1-FLASH INT4 (#20) DEEPSWE ATTEMPTS 2 AND 3 ended at 108/113 graded each (< 110): PR #168, rep2-deepswe-pi-fix and
rep3-deepswe-pi-fix += hy41f-int4 (5 tasks each: rep2 anko-default-function-arguments, pebble, kombu x2, pwntools; rep3 pebble,
kombu-single-active-consumer-priority, koota-composite-trait-aspects, pwntools, termenv-preserve-ansi-resets), one H200 as the row,
priority. FIX_TASKS files <scratchpad>/nemo_rep2_fix.json and rep3_fix_0938.json += hy41f-int4 (backups .bak-c1538).
SWAP swap_c1538.sh (= swap_c1410.sh, head must contain c52725e2, rep2/rep3 fix key lists + hy41f-int4, + check of the two hy41 fix
specs against their rows; run script swap_c1538_run.sh): NEW CONTROLLER 6b313b25b24e6835cb701008 (dry 6b313af6de475a52db2d4d65;
~153 KiB, head c52725e2), READY 16:21:57, sources retired, one controller (replaced 6b311a2d); 69 pending. verify --only gpus,worth
after the swap: PASS (1.8 with probes: busy 67%, Neutrino-2 /health ok); 1.4 9.8 h combined.
LOW SCORES: no deferral, no cancels. dsfgsq-iq1s TB 4.1 3/34 = 8.8% (>= 5%), runs on; dsfgsq-iq1m 7/35 = 20%; Muse 1.5 Uncensored
GSQ-RCO IQ2_XXS_S TB 4.1 2/44 = 4.5% (small model, exempt; fix running).
HELD: Neutrino-2 TB 2.1 (6b30252f) still running: 85/88 finished, 83 scored, 13.25% so far; not published (apply_n2_space.py +
fermion_mem at its publish; DeepSWE row stays unranked with the 09:20 wording). TB 4.1 gap fix muse15ac-gsqiq2xxss running (row 44/50).
dsfgsq iq1s / iq1m res-fix parts running (34 / 35 of 50 scored). rep3-tb41 dsf-q2kxl / dsf-iq2xxs running.
GPU H200 50/50, RTX 15/15 (15:39 verify; controller 16:24). Busy slots 69% (156/226, 56 jobs) at 15:39. AUTOMATIONBENCH: publish_ab.sh
exit 3 (30 of 31 rows at 300/300; DSF UD-IQ1_S running, 239/300 in its log at ~16:00). ab-pi-frontier: all 6 rows running. Scores not here.

17:08 CHECK (2026-12-27, scheduled; PRs #170 (merged, f9c5ac10) and this note; scripts <scratchpad>/c1708, swap_c1708.sh / swap_c1708_run.sh).
VERIFY (python -m scripts.verify, 17:08): PASS 22, WARN 1, FAIL 0, SKIP 2. WARN 3.5: jobs launched before 09:26 lack the Pi bash limit (by
design: gap-tb41-pi-fix muse15ac-gsqiq2xxss, n2-tb21-pi neutrino2, rep3-tb41 dsf-iq2xxs / dsf-q2kxl). 1.1 H200 50/50, RTX 15/15; 1.4 9.0 h
combined (RTX 38.8 h, H200 fed by spill); 1.5 none idle; 2.1 none under 5%; 2.2 ranks 31-35 keep their repeats, no pending repeat at #36
or lower, ab-pi-frontier rows accepted; 3.7 no model-side failure pattern.
DSFGSQ-IQ1M TB 4.1: res-fix part 1 (6b30fc67) COMPLETED with 7 of 11 scored; hof-topology-interpenetration, ks-solver-cpp,
takens-embedding-lean, uefi-bootkit ended on ModelServerError (llama-server segfault at 15:00, then 503 "Loading model"). Row at 40/50
scored with part 2 (6b30fcb7, 4/11 done) running: at most 46/50, under 48. PR #170: suite gap-tb41-res-fix2 (= gap-tb41-res-fix,
fix_part=3; FIX_TASKS <scratchpad>/gap_tb41_res_fix2.json, the 4 tasks): job tb41-res-dsfgsq-iq1m-fix-3, h200x2 as the row, priority,
read after parts 1-2. Built after gap-tb41-res-fix, submitted after hy41-tb41-pi-fix2 (rebuild_submit_wt.sh backup .bak-c1708).
SWAP swap_c1708.sh (= swap_c1538.sh, head must contain f9c5ac10, + check of the fix2 spec against the row's gap-tb41-pi spec; the run
script's res-fix build-line count now uses grep -w): NEW CONTROLLER 6b314bfbde475a52db2d6915 (dry 6b314bcdde475a52db2d68f3; ~151 KiB,
head f9c5ac10), READY 17:34:08, sources retired 17:34:23, one controller (replaced 6b313b25). Launched tb41-res-dsfgsq-iq1m-fix-3 at
17:37 (6b314ccade475a52db2d699a). verify --only gpus,worth --no-logs --no-probe 17:42: FAIL 0 (1.1 49/50 for one cycle, back to 50/50
at 17:42; 1.4 8.4 h combined).

18:08 CHECK (2026-12-27, scheduled; this note only; scripts <scratchpad>/c1808).
VERIFY (python -m scripts.verify, 18:08-18:19): PASS 22, WARN 1, FAIL 0, SKIP 2. WARN 3.5: jobs launched before 09:26 lack the Pi bash limit
(by design: gap-tb41-pi-fix muse15ac-gsqiq2xxss, rep3-tb41 dsf-iq2xxs / dsf-q2kxl). 1.1 H200 50/50, RTX 15/15; 1.4 PASS at 8.2 h combined
(46 pending: RTX 530 GPU-h = 35.3 h at 15, H200 0 GPU-h of its own, fed by spill; 6 deferred not counted); 1.5 none idle; 1.6 every 24 h
timeout has its fix; 2.1 none under 5%; 2.2 ranks 31-35 keep their repeats, ab-pi-frontier rows accepted; 3.7 no failure pattern. One
controller 6b314bfbde475a52db2d6915 (unchanged). No filler added (1.4 not under 8 h), no cancel, no swap.
FILLER CANDIDATES FOR WHEN 1.4 DROPS UNDER 8 H (queue state 18:15 vs Space index.json @ 830f34d5): every top-30 row has its DeepSWE and
TB 2.1 attempts 2 and 3 done, running or queued (dsfgsq-* TB 2.1: 4 attempts from n3-tb21-pi). The gaps are TB 4.1 only. Top-30 rows
with a TB 4.1 first attempt and NO 2nd/3rd attempt spec: nemo-q4-gt, nemo-mxfp4 (vLLM), muse15-q5km, muse15-q5kxl, muse15gsq-iq3s,
muse15gsq-iq3xxs, muse15gsq-iq2xs, muse15gsq-iq2s, muse15meta-nvfp4 (vLLM), hy41f-int4 (vLLM, H200); nemo-q8-gt and dsfgsq-iq2xxs (first
attempts ended in the 24 h limit, not on the TB 4.1 board: check before queueing) and dsfgsq-iq1m (res-fix parts still running). The gap2
rows' first attempts are running. H200-own candidates: hy41f-int4, dsfgsq-* (h200x2), nemo-mxfp4 if its index runs used H200.

18:38 CHECK (2026-12-27, scheduled, user awake; PRs #173-#175 and this note; Space b0427e0f; scripts <scratchpad>/c1838x (fresh, from c1538b),
swap_c1838.sh / swap_c1838_run.sh, then swap_c1838b.sh / swap_c1838b_run.sh).
VERIFY (python -m scripts.verify, 18:39): PASS 21, WARN 2, FAIL 0, SKIP 2. WARN 1.4: 7.6 h combined (RTX 33.1 h, H200 0) -> filler below.
WARN 3.5: by design (gap-tb41-pi-fix muse15ac-gsqiq2xxss, rep3-tb41 dsf-iq2xxs / dsf-q2kxl launched before 09:26). 1.6 PASSED but is
too lenient: it matched nemo-q8-gt's and dsfgsq-iq2xxs's TB 4.1 24 h timeouts to their DeepSWE fix suites; neither has a TB 4.1 fix.
FILLER (user-approved TB 4.1 repeats for the top 30; PR #173): rep2-tb41-pi (new; attempt 2, these rows have no tb41-pv2 run) and
+9 rows in rep3-tb41-pi, for nemo-q4-gt, nemo-mxfp4, hy41f-int4 (one H200 each) and muse15-q5km, muse15-q5kxl, muse15gsq-iq3s,
muse15meta-nvfp4, muse15gsq-iq3xxs, muse15gsq-iq2xs (one RTX PRO 6000 each): first-attempt settings (nemogt-/gap-/hy41-tb41-pi),
JOB_TIMEOUT=48h as rep3-tb41-pi; 18 jobs, ~23 h each = ~414 GPU-h (H200 ~138, RTX ~276; ~46 per row). rep2-tb41-pi is submitted right
after rep2-tb21-pi (rep2 tier, ahead of gap2/ab-pi-frontier/rep3). SKIPPED: first attempts short of the board's 48 scored with NO TB 4.1
fix: nemo-q8-gt 41/50 and dsfgsq-iq2xxs 38/50 (24 h limit), muse15gsq-iq2s 44/50 (6 errored; not on the TB 4.1 board); dsfgsq-iq1m
(res-fix parts running). Fixes for those three are NOT queued (left for the user).
SWAP swap_c1838.sh (= swap_c1708.sh, head must contain 858f02a8; rep3-tb41 22 specs; cmp41b.py also compares rep2-tb41-pi and the new
rep3 rows with their first attempt; rep2-tb41 spec + order checks; run script adds the rep2-tb41-pi build/submit lines, backup
rebuild_submit_wt.sh.bak-c1838x). First run failed its own JOB_TIMEOUT check (env key not in specs; fixed) before any cancel.
NEW CONTROLLER 6b31626bde475a52db2d8458 (dry 6b316253de475a52db2d8440; ~152 KiB), READY 19:09:52, sources retired, one controller
(replaced 6b314bfb). The H200 rep2/rep3 jobs launched within minutes.
PUBLISHED (b0427e0f, parent 830f34d5: index.json, ties.json, speed.json, tb21.json, tb41.json, index.html from the live page: N2 edits
only, CSS and chart exporter kept). PR #174 SUITE_ROWS["n2-tb21-pi"] = {"neutrino2"}.
- TB 2.1: Neutrino-2 1.45 bpw (fermion, high) 12.8 [5.6, 20.0], 86/88 scored (2 infra errors), #96 of 102. apply_n2_space.py applied
  (credit "Neutrino-2 by Fermion Research", fermion_mem 19.1 GB measured at 131K via describe()); DS_ROW_NOTES: DeepSWE stopped early by
  our decision after 51 of 113 trials, none passed, 47 ran to the agent time limit repeating identical tool calls; no DeepSWE score or
  index rank (index.json lists it under unranked).
- Index (runs whose jobs all ended; index_ended.py with --compare live/index.json, NOT --compare-space, whose as-of hides new runs):
  NemoChonk GSQ-RCO IQ3_S TB 2.1 + DeepSWE att. 2 (74.6 -> 73.75, #13); NemoChonk GSQ-RCO IQ2_XXS DeepSWE att. 2 (70.8 -> 71.7, #26 -> #20);
  Ora 3.1bpw DeepSWE att. 3 (75.0 -> 73.35, #10 -> #16); Ora 2.5bpw DeepSWE att. 3 (74.0 -> 73.4, #14 -> #15); Hy4.1-flash INT4 DeepSWE
  att. 2/3 after PR #168's fixes (112/112 graded) + TB 2.1 att. 2 (71.8 -> 71.0, #20 -> #24); Muse 1.5 Uncensored IQ3_XXS DeepSWE att. 3
  (64.2 -> 63.7, #35 -> #36). Top-30 membership unchanged; 99 ranked.
- TB 4.1: Muse 1.5 Uncensored GSQ-RCO IQ2_XXS_S joins at 6.2 (48/50, #49 of 79, fix still running); attempt-3 tasks so far: DSF UD-Q2_K_XL
  38.7 -> 38.3 (#4), UD-IQ2_XXS 33.3 -> 34.0 (#6). dsfgsq-iq1s / -iq1m not published (41/50 each, res-fix parts running).
verify --only setup --publish-dir: PASS 7 WARN 1 (3.5) FAIL 0; memory guard ok. page_check.js live (light/dark + iPhone 13): no errors,
23/29 hovers confirmed (the rest frontier-scatter overlaps), downloads carry no description text.
TOP-30 RULE AFTER THE PUBLISH (verify 2.2 FAIL): Muse 1.5 Uncensored IQ3_XXS at #36 (outside #31-35): PR #175 OFF_KEYS +=
rep3-tb21-pi__muse15ac-iq3xxs, rep3-tb41-pi__muse15ac-iq3xxs (both pending, nothing cancelled). SWAP swap_c1838b.sh (= swap_c1838.sh +
head a5017727, the off counts, cmp_new30_c1838.py): NEW CONTROLLER 6b316865de475a52db2d8a8f (dry 6b316837de475a52db2d8a6f; ~151 KiB),
READY 19:35:35, sources retired 19:35:51, one controller (replaced 6b31626b). verify --only gpus,worth 19:37: FAIL 0; 1.4 9.4 h combined
(38 pending: RTX 613 GPU-h = 40.9 h at 15, H200 0 GPU-h of its own, fed by spill). No other approved work is left to add (user asked
what comes next).
LOW SCORES (scan_all): none under 5% at 25+ scored; no deferral, no cancels.
GPU H200 50/50, RTX 15/15. Busy slots 64% (148/230, 57 jobs) at 18:39.
AUTOMATIONBENCH: publish_ab.sh exit 3 (30 of 31 rows at 300/300; DSF UD-IQ1_S at 269/300 in its log at ~19:30, ~8 tasks/h). ab-pi-frontier:
puli15, muse15ora-3p1, muse15mag-iq2xxs, muse15ac-gsqiq2xxss at 300/300; muse15ora-2p5 287, muse15ac-iq2xxsrm 276. Scores not here.

19:55 TB 4.1 FIX RUNS FOR THREE FIRST ATTEMPTS SHORT OF 48/50 (2026-12-27; PR #177 and this note; scripts <scratchpad>/tb41fix,
swap_c1955.sh / swap_c1955_run.sh).
WHY THESE ARE STANDING-RULE FIXES, NOT NEW WORK: the standing rule "Jobs that hit their 24 h limit: queue their unscored tasks as a fix
suite" covers them. The 18:38 check skipped them because verify 1.6 wrongly passed nemo-q8-gt's and dsfgsq-iq2xxs's TB 4.1 timeouts:
it matched them to the rows' DeepSWE fixes. Each rerun covers only the tasks that the board (build_tb_json grading, first attempt) leaves
without a grade. Tasks graded 0 are not rerun, including agent timeouts. Serving is the row's first attempt, and the board reads the
reruns after that attempt (runs.first_attempt_runs).
- nemo-q8-gt: nemogt-tb41-pi-nemo-q8-gt hit the 24 h limit at 41/50 (6 never finished, 3 "HF sandbox unreachable"). Suite
  nemogt-tb41-res-fix (FIX_TASKS <scratchpad>/nemogt_tb41_res_fix.json, 9 tasks), job tb41-res-nemo-q8-gt-fix on one H200, launched
  20:05 (6b316f87).
- dsfgsq-iq2xxs: gap-tb41-pi-dsfgsq-iq2xxs hit the 24 h limit at 38/50 (11 never finished, cad-model RewardFileNotFoundError). Suite
  late-tb41-res-fix (= gap-tb41-res-fix; <scratchpad>/late_tb41_res_fix.json, 12 tasks), job tb41-res-dsfgsq-iq2xxs-fix on h200x2,
  launched 20:13 (6b317151).
- muse15gsq-iq2s: gap-tb41-pi-muse15gsq-iq2s completed with 45/50 graded. Its results file says 44 scored / 6 errored; the 6th error,
  retro-console-soc AgentTimeoutError, is graded 0 and is not rerun. Suite late-tb41-pv-fix (= gap-tb41-pi-fix;
  <scratchpad>/late_tb41_pv_fix.json, 5 tasks: 2 sandbox deaths, 3 ModelServerError 502), job tb41-pv-muse15gsq-iq2s-fix on one
  RTX PRO 6000. Pending: RTX is at 15/15.
The two gap rows got their own suites, so the gap-tb41-res-fix / gap-tb41-pi-fix specs and FIX_TASKS files are unchanged. All three
are priority and N_CONCURRENT=4 as their first attempts. At each row's first-attempt pace (44, 39 and ~50 tasks per ~22-24 h), each
fits one job. Expected cost is ~5 H200-h, ~15 H200-h and ~3-8 RTX-h; the ceiling is the 24 h limit (24 + 48 + 24 GPU-h).
NEXT: once a row is at >= 48/50 on the TB 4.1 board, its TB 4.1 attempts 2 and 3 can follow. Add the row to REPEAT_TB41_B
(rep2-tb41-pi / rep3-tb41-pi, same settings as its first attempt, JOB_TIMEOUT=48h) if it is still in the index top 30.
dsfgsq-iq1m is the same case once its res-fix parts land.
VERIFY 1.6 FIX (PR #177): logic.timeout_fixes now requires the same benchmark (bench_of_name, read from the suite or job name) and
the exact row. Before, any fix whose key started with the row matched: DeepSWE fixes passed TB 4.1 timeouts, and nemo-q8 matched
nemo-q8-gt. Tests are in test_verify.TimeoutFixes. Live `verify --only gpus` at 20:15: 1.6 PASS, with each TB 4.1 timeout matched only
to its TB 4.1 fix (nemogt-tb41-pi__nemo-q8-gt -> nemogt-tb41-res-fix / tb41-res-nemo-q8-gt-fix; gap-tb41-pi__dsfgsq-iq2xxs ->
late-tb41-res-fix / tb41-res-dsfgsq-iq2xxs-fix). 1.1 showed H200 49/50 for one cycle, then 50/50; 1.4 8.0 h combined.
SWAP swap_c1955.sh (= swap_c1838b.sh with every entry and assertion kept; head must contain 4b333c02; adds a check that each new fix
spec equals its row's first-attempt spec apart from TASKS / JOB_NAME / GIT_REF and appears once in build and submit; the run
script builds the three after gap-tb41-res-fix2 and submits them after nemogt-tb21-pi; backup rebuild_submit_wt.sh.bak-c1955).
NEW CONTROLLER 6b316f5316600d2fc6eb6b45 (dry 6b316f3816600d2fc6eb6b34; ~151 KiB, 124 specs), READY 20:04:57, sources retired 20:05:13,
one controller (replaced 6b316865).

19:50 2026-12-27 USER DECISION: AUTOMATIONBENCH (PI) FOR EVERY OTHER RANKED INDEX ROW (user: "AutomationBench for the remaining rows,
then new models", after the TB 4.1 attempts; PR #178, merged at 18ea9b5e). Live Space index.json (b0427e0f, 99 ranked) minus the rows
with an AutomationBench run (ab-pi-top30 30 + ab-pi-probe qwen4-q8 = the board's 31; ab-pi-frontier 6) = 62 rows. NEW SUITE ab-pi-rest
(scripts/queue_suites.py AB_REST, 57 rows, index order, low scorers included: LFM3 1.7B x5, Nanbeige, Flint, Inkling, QUASAR IQ1_S ...).
LEFT OUT: the 3 API rows api-qwen4-xhigh, api-qwen4, api-inkling (provider cost, asked separately: est. ~$2-10 per row at primeintellect
list prices with cache-read pricing, <= ~$35 per row with none, from the api-dsf / api-glm54 / qwen4-q8 AB token usage); sa27-q8, sa27-q4km
(OFF_QUEUE, user 2026-12-25). No ranked row is on a licence hold or in OFF_KEYS; unranked rows (Neutrino-2, GigaChat4, glm54ac-iq1m,
nanb43-q6k) are not in it. TERMS = ab-pi-frontier (Pi, 300 tasks, 50-response cap, string args where the vLLM parser needs them, private
OpenEvals/automationbench-local-results, JOB_TIMEOUT 48h, not priority); serving = models.yaml = each row's index runs (checked equal to
its Pi DeepSWE / TB 2.1 specs, tb41-pv for qwen4-exl3-16gb / qwen4-piad-q8), N_CONCURRENT = the row's server slots (4; tcap-fp8(-xhigh)
/ swift-fp8 16, LFM3 8, nanb43-q4km 3). 40 rows on one H200, 17 on one RTX PRO 6000. Estimate (ab-pi-top30 one-GPU rows 1.0-5.2 GPU-h):
~3.5 h per H200 row = ~140 H200 GPU-h, ~4.5 h per RTX row = ~75 RTX GPU-h; no row near 300 GPU-h. Jobs ab-pi-rest-<row>.
ORDER: built after rep2-tb41-pi, submitted LAST (... ab-top30 gapnanb-tb41-pi tb41-pv2-rest ab-pi-rest). Controller sort: ab-pi-rest at
1439-1495 of 1496 (non-deferred), after the last rep3 spec. H200 rows give H200 its own queued work (first launch: ab-pi-rest quasar-q8 on
h200 20:15, 6b3171e4).
VERIFY (PR #178): 2.2 accepts ab-pi-rest for any row ranked on the live index (rules.TOP30_EXCEPTIONS["ab-pi-rest"] = "*"; unranked
rows are not excepted); 2.8 orders ab-pi-rest after rep3. RULES.md + tests updated.
BOARD: build_ab_json.py --require-done (publish_ab.sh) still reads ab-pi-top30 + the probe only: rows_spec() = 31, none from ab-pi-rest.
NOTE FOR THE 3-HOURLY CHECK: after the AB board's first publish, add each FINISHED ab-pi-rest row (300/300) to the AutomationBench board
as for the ab-pi-frontier rows (never gate on them; top-30 default view). Scores stay out of PLAN and git.
SWAP swap_abrest.sh (= swap_c1955.sh with every entry and assertion kept, submit-list greps extended to "... tb41-pv2-rest ab-pi-rest";
head must contain 18ea9b5e; + check that the 57 ab-pi-rest specs exist with AB terms, models.yaml env, the index spec's serving and image,
and sort last; run script swap_abrest_run.sh adds the build/submit lines, backup rebuild_submit_wt.sh.bak-abrest; under swap.lock
20:05-20:14, after the TB 4.1 fix helper's swap): NEW CONTROLLER 6b3171a8de475a52db2d96a3 (dry 6b31717d16600d2fc6eb6dd2; ~155 KiB,
180 specs, head 18ea9b5e; PR #179 is PLAN-only), READY 20:14:57, sources retired 20:15:13, one controller (replaced 6b316f53).
verify --only worth 20:16: PASS 8, WARN 0, FAIL 0. verify --only gpus: H200 50/50, RTX 15/15; 1.4 91 pending, H200 841 GPU-h (16.8 h),
RTX 916 GPU-h (61.1 h), combined 27.0 h (verify's rough per-round estimate; AB rows count high).

20:45 2026-12-27 USER DECISION: REASONING EFFORT POLICY, INDEX v0.2 (Space discussion #111, "we definitely also need to standardize the
reasoning efforts for fair comparisons"; user: "yes to all three, go ahead"). RULE: each model is ranked at the HIGHEST reasoning effort its
developer officially supports; every quant of a model at the same level; board labels name the level each row actually got; runs at other
levels stay on the boards as unranked extras. LEVELS (read-only audit, offline renders of every row's template + the engines' source;
harbor_hf/reasoning_effort.py LEVELS = verify rules.TOP_EFFORT): Qwen4-35B-A3B and its fine-tunes (QUASAR, GSQ-RCO, ThinkingCap, Swift,
Unbound, abliterated, pi-adapted, Ora) default high ("Reasoning effort is set to high"), top xhigh ("max" errors); Inkling 2 Mini default
high (0.9), top xhigh (0.99); NemoChonk-Nano default high, top max ("xhigh" errors: "must be low, high or max"); DeepSeek-V4.1-Flash
default high ("Reasoning Effort: 75"), top max (100; "xhigh" also gives 75, so it must be max); Muse Glimmer 1.5 (all GGUFs, Puli vLLM,
meta NVFP4) default = top = xhigh ("Reasoning strength: 512"); Qwen3.8 (Flash-Next, 27B, Sabi-Noema) default = top = xhigh; Hy4.1 top
high (official card: high / no_think); GLM-5.4 max (API). LFM3, Nanbeige, Flint, GigaChat4, Neutrino: no effort setting. So Muse,
Puli, Qwen3.8, Hy4.1, GLM need no reruns; NemoChonk, DeepSeek-V4.1-Flash, Qwen4 family and Inkling do. ENGINES: Pi sends REASONING_EFFORT
as the request's reasoning_effort; llama.cpp (b13119/b13464/loopres/hy41 builds) copies it into the template kwargs; vLLM: the request's
overrides the server default (the NemoChonk fork too, top-level field in mistral tokenizer mode); TabbyAPI (pinned 9c601088): top-level
reasoning_effort -> template var reasoning_effort (serve_tabby.sh forces only enable_thinking), and the EXL3 quant uses the official
Qwen4 template (xhigh supported), so the qwen4-exl3 rows are included. API providers: not verifiable offline; the preflight checks they
accept the value.
EFFORT PREFLIGHT (harbor_hf/reasoning_effort.py; run.py for Pi / terminus-2 and evals/api/local.py, right after the reasoning-history
preflight): with REASONING_EFFORT set (not "default"), render a short tool conversation with that effort through the RUNNING server
(llama.cpp /apply-template with top-level reasoning_effort; vLLM /tokenize + /detokenize with top-level reasoning_effort; TabbyAPI
/v1/token/encode with template_vars + /v1/token/decode), read the template's effort line (Reasoning Effort: N / "reasoning_effort":
"max" / Reasoning effort is set to X / Thinking effort level: F / Reasoning strength: N / reasoning_effort:X) and compare it with what the
effort should give (max -> 100 for DeepSeek, xhigh -> 0.99 for Inkling, ...); then one 16-token chat request with the effort must be
accepted (API rows: through the router, billed to HF_BILL_TO). Fermion and API providers: acceptance only. Mismatch, missing line, render
error or refused value -> SystemExit "REASONING EFFORT MISMATCH" before Harbor starts (REASONING_EFFORT_MODE=warn only logs; passed by
launch_job.sh; verify 3.1 FAILs a spec with warn). Offline check of the verdict on every row's template: the top level passes for
DeepSeek (unsloth + GSQ), NemoChonk (unsloth + GSQ), Qwen4 (all 9 templates), Inkling; Muse and Qwen3.8 at xhigh.
NEW ROWS (models.yaml, end section): <row>-max / <row>-xhigh = the base row with REASONING_EFFORT at the top level and nothing else changed
(checked: env differs only in REASONING_EFFORT); board labels "(<engine>, max)" / "(<engine>, xhigh)"; nemo-mxfp4-max existed already.
api-qwen4-xhigh2 = Qwen4 API at real xhigh: api-qwen4 (none sent) and api-qwen4-xhigh (REASONING_EFFORT=high, despite its key) both ran
at high, so the AutomationBench run of api-qwen4-xhigh2 stands for both. api-dsf-max, api-inkling-xhigh.
EFFORT RERUN SUITES (scripts/queue_suites.py EFFORT_FAMILIES; one new attempt each, DeepSWE-113 = rep2-deepswe-pi terms, 113 tasks in 4
jobs via ROW_TASKS <scratchpad>/effort/row_tasks_effort.json, and TB 2.1 = rep2-tb21-pi terms, 88 tasks in one job; not priority; jobs
effort-<family>-{deepswe,tb21}-pi-<row>[-<n>]):
- effort-nemo (8): nemo-mxfp4-max FIRST, then nemo-q4-gt, nemo-q8-gt, nemogsq-iq2xs, -iq3s, -iq3xxs, -iq2xxs, -iq2s at max.
- effort-dsf (7): api-dsf-max (~$25), dsf-q2kxl, dsf-iq2xxs, dsf-iq1s, dsfgsq-iq2xxs, dsfgsq-iq1m, dsfgsq-iq1s at max.
- effort-qwen4 (32): api-qwen4-xhigh2 (~$20) + the 31 Qwen4-family GPU rows in index order at xhigh (nvfp4, quasar-q8, qwen4-q8,
  qwen4-exl3, gsq-iq3xxs, ablit-q2, gsq-q3kxl, quasar-q4xl, gsq-iq3s, swift-fp8, quasar-q4km, ablit-q4, qwen4-q4, gsq-q4ks, qwen4ora-2p6,
  qwen4-exl3-16gb, qwen4-q2, gsq-q3k, gsq-q2kxl, tcap-q4km, quasar-iq3s, tcap-q8, qwen4-piad-q8, swift-q4, quasar-iq2s, gsq-iq2s,
  unbound-q4km, gsq-q3kxxs, quasar-q2kxl, qwen4-iq1, quasar-iq1s). tcap-fp8 / tcap-nvfp4 skipped: their xhigh twins already ran.
- effort-inkling (5): inkling-q4, -q8, -q2, -iq1 at xhigh. api-inkling-xhigh is built OFF (OFF_KEYS): DeepSWE at high cost $44.43
  ($0.39/task), so xhigh on DeepSWE + TB 2.1 is ~$85-110, above the ~$100 per row the user allowed without asking. FOR THE USER.
GPU-h estimate (the base rows' first attempts, <scratchpad>/effort/gpuh_a1.json; dsfgsq TB 2.1 counted once, not its 4 parallel
attempts; higher effort will add some): effort-nemo ~115 H200 + ~76 RTX; effort-dsf ~350 H200 + ~76 RTX; effort-qwen4 ~820 H200 + ~276
RTX; effort-inkling ~308 H200. Total ~1,600 H200-h (~32 h at 50) + ~430 RTX-h (~29 h at 15). Largest row dsfgsq-iq1s ~80 GPU-h (< 300).
ORDER (user): fix > ab-pi-top30 > requests > rep2 > tb41-gap > ab-pi-frontier > rep3 > effort-nemo > ab-pi-rest > effort-dsf >
effort-qwen4 > effort-inkling (verify QUEUE_ORDER). Submit list: ... tb41-pv2-rest effort-nemo-tb21-pi effort-nemo-deepswe-pi ab-pi-rest
effort-dsf-* effort-qwen4-* effort-inkling-* (TB 2.1 suite of each family before its DeepSWE one). No new models queued now.
AUTOMATIONBENCH AT TOP EFFORT (supersedes the 2026-12-25 21:30 default-effort decision for new runs): every ab-pi-rest row not launched by
the swap runs as its top-effort twin (NemoChonk GSQ max; Qwen4 family and Inkling xhigh); Muse, Qwen3.8 (q38fn-iq1), Sabi, Flint, Nanbeige,
LFM3 unchanged. Already launched at high and left running (AB_REST_LAUNCHED_HIGH): quasar-q8, gsq-iq3xxs, ablit-q2, tcap-fp8, quasar-q4xl,
gsq-iq3s (by 20:51), swift-fp8, ablit-q4, quasar-q4km, qwen4-q4, qwen4-q2 (20:57-21:06, PR #182); tcap-fp8-xhigh finished at xhigh. tcap-nvfp4 dropped from ab-pi-rest (its xhigh twin is there). AutomationBench runs that ran at high before
the policy stay as they are (reruns at top effort are for the user to decide): ab-pi-top30 api-dsf (provider default), nemogsq-iq2xxs,
dsf-iq1s, nemo-q4-gt, nemo-mxfp4, nemo-q8-gt, dsf-q2kxl, dsf-iq2xxs, dsfgsq-iq2xxs, dsfgsq-iq1m, dsfgsq-iq1s (all high), ab-pi-probe
qwen4-q8 (high). ab-pi-frontier rows are all Muse (xhigh = top). API AB rows (user):
api-qwen4-xhigh2 and api-inkling-xhigh at xhigh in ab-pi-rest, 6 slots, ab-pi-top30's API terms (~$2-10 each, worst ~$35).
VERIFY: 2.2 accepts effort-* suites (and twins in ab-pi-rest) when the BASE row is ranked (logic.effort_base); 2.8 new order; NEW 3.10:
every running/queued row of a model with effort levels runs at rules.TOP_EFFORT or is a labelled extra (lower level with a top-effort
twin in models.yaml: INFO; no twin: FAIL); a log line "REASONING EFFORT MISMATCH" = FAIL; ranked index rows below their top level WARN
"provisional until rerun". 3.1 FAILs specs with REASONING_EFFORT_MODE != fail. RULES.md, SKILL.md, tests updated.
BOARD — FOR THE NEXT PUBLISHING CHECK (code merged; the check only runs it, together, in one publish):
1. export EFFORT_LABELS=1 for every builder (build_tb_json, build_index_json, grade_results_json, the AB board, ...). Rows then name the
   level they got: Muse / Qwen3.8 "xhigh"; NemoChonk / DeepSeek / Qwen4 / Inkling "high" until rerun; NemoChonk GGUF-template rows lose
   "GGUF template" (-> "high"); the old nemo-q*-max rows (our tools template, TB 4.1 board) get "max, tools template"; models without an
   effort setting (LFM3, Flint, Nanbeige, GigaChat4) drop "default"; API rows without REASONING_EFFORT say "provider default".
2. Rename the same rows in the Space files that are not rebuilt (results.json first: grade_results_json matches by name):
   `python3 scripts/effort_relabel.py <downloaded Space JSON files>` (map: `--map`; ~205 names; refuses collisions). Dry run on the
   live files 2026-12-27 21:00: index 192, results 137, tb21 189, tb41 145 names renamed; only "Qwen4 oQ4h-mtp (oMLX, default)" (not in
   models.yaml) keeps "default". `--version v0.2 index.html` turns the page's "Index v0.1" labels into "Index v0.2".
3. Add the methodology paragraph (build_index_json EFFORT_NOTE; meta "reasoning effort" + version v0.2 with EFFORT_LABELS=1) to the page's
   About/methodology text.
4. index.json then marks rows below their model's top level `provisional: true` (+ effort_top): show them as provisional on the page.
   When a top-effort twin lands and is published (add it to runs.SUITE_ROWS["effort-<family>-tb21-pi"]), build_index_json.supersede
   ranks the twin and moves the base row (and any other lower-effort row of that quant) to `unranked` with status "extra" and
   superseded_by; the DeepSWE/TB board rows stay, labelled with their level.
OPEN: what effort API providers apply when none is sent (labelled "provider default"); the oMLX submission's level.
SWAP swap_effort.sh (= swap_abrest.sh with every entry and assertion kept; submit-list greps now end at effort-inkling-deepswe-pi; head
must contain 47d5f53a (PR #181) and a0052018 (PR #182); the ab-pi-rest check now expects 58 rows incl. the two API rows (cpu-basic, 6
slots) and each row at its model's top effort unless in AB_REST_LAUNCHED_HIGH; new checks: the 8 effort suites exist once in build and
submit, every spec at the family's top REASONING_EFFORT (= reasoning_effort.top), REASONING_EFFORT_MODE fail, GIT_REF = head, not
priority, base row's N_CONCURRENT, env = its Pi DeepSWE / TB 2.1 spec apart from REASONING_EFFORT / JOB_NAME / GIT_REF / TASKS /
HF_JOBS_TASK_FLAVORS, 113 distinct DeepSWE tasks per row, only api-inkling-xhigh off, nemo-mxfp4-max first; order rep3 < effort-nemo <
ab-pi-rest < effort-dsf < effort-qwen4 < effort-inkling; every launched ab-pi-rest row still has its spec; run script swap_effort_run.sh
adds the 8 build lines after ab-pi-rest (ROW_TASKS <scratchpad>/effort/row_tasks_effort.json) and the submit tail, backup
rebuild_submit_wt.sh.bak-effort; under swap.lock 21:15-21:25): NEW CONTROLLER 6b31822d16600d2fc6eb8798 (dry 6b3181fede475a52db2dad20;
~177 KiB, 419 specs, head a0052018), READY 21:25:26, sources retired 21:25:41, one controller (replaced 6b3171a8).
FIRST LAUNCHES 21:25: effort-nemo-tb21-pi nemo-mxfp4-max (h200, 6b318262), the API rows ab-pi-rest api-qwen4-xhigh2 / api-inkling-xhigh,
effort-dsf api-dsf-max (TB 2.1 + DeepSWE x4), effort-qwen4 api-qwen4-xhigh2 (TB 2.1 + DeepSWE x4). Effort preflight on the API jobs:
"Reasoning effort: the provider accepts reasoning_effort='max'" (inferact-vllm) / 'xhigh' (primeintellect, Qwen4 and Inkling).
verify --only worth 21:31: PASS 8, WARN 0, FAIL 0 (2.2: effort twins INFO as twins of ranked rows; 2.8: rep3 > effort-nemo > ab-pi-rest >
effort-dsf > effort-qwen4 > effort-inkling; 2.7 largest pending row dsf-*-max ~97 GPU-h by verify's estimate). verify --only gpus
(no logs) 21:33: H200 50/50, RTX 15/15, one controller cycling; 1.4 317 pending: H200 2487 GPU-h (49.7 h at 50), RTX 1590 GPU-h (106 h
at 15), combined 62.7 h.


21:45 2026-12-27 USER DECISIONS: INKLING API AT XHIGH QUEUED; AUTOMATIONBENCH HIGH ROWS KEPT (user: "yes queue Inkling API, keep the
AutomationBench high rows"; PR claude/effort-inkling-api).
1. api-inkling-xhigh's effort specs (effort-inkling-tb21-pi + effort-inkling-deepswe-pi parts -1..-4, built OFF by PR #181) are ON:
   scripts/queue_suites.py EFFORT_OFF = (), so no effort-* key is in OFF_KEYS. Cost estimate ~$85-110 in provider tokens (DeepSWE at
   high cost $44.43, $0.39/task), above the ~$100-per-row line, approved by the user. Place unchanged: effort-inkling, last in the
   order (... effort-dsf > effort-qwen4 > effort-inkling), api-inkling-xhigh first in its family. Effort preflight before the swap
   (harbor_hf/reasoning_effort.preflight, FAIL mode, through the router billed to huggingface): "the provider accepts
   reasoning_effort='xhigh'" (primeintellect); every job repeats it at start-up.
2. AutomationBench rows that ran or launched at high stay as they are: NO reruns at top effort. scripts/queue_suites.py AB_KEPT_HIGH:
   ab-pi-top30 api-dsf, nemogsq-iq2xxs, dsf-iq1s, nemo-q4-gt, nemo-mxfp4, nemo-q8-gt, dsf-q2kxl, dsf-iq2xxs, dsfgsq-iq2xxs,
   dsfgsq-iq1m, dsfgsq-iq1s; ab-pi-probe qwen4-q8; plus ab-pi-rest AB_REST_LAUNCHED_HIGH (quasar-q8, gsq-iq3xxs, ablit-q2, tcap-fp8,
   quasar-q4xl, gsq-iq3s, swift-fp8, ablit-q4, quasar-q4km, qwen4-q4, qwen4-q2: the 6 launched by 20:51 and the 5 PR #182 kept).
   BOARD: with EFFORT_LABELS=1 (next publishing check) the AutomationBench board names these rows "high" (describe(); test
   test_ab_kept_high_rows_labelled_high). Exception: api-dsf sent no REASONING_EFFORT, so it is labelled "provider default", not
   "high" (what the provider applies is still OPEN; not claimed as high).
21:55 2026-12-27 USER DECISION: ab-pi-rest gsq-q2kxl (ran at high) is a kept high row (AB_REST_LAUNCHED_HIGH; user: "Yes to all"), so its queued xhigh twin gsq-q2kxl-xhigh leaves ab-pi-rest (PR claude/ab-keep-gsq-q2kxl).
22:15 2026-12-27 SWAP AFTER PR #185/#187 (user 21:55: "Yes to all"): the Hy4.1 AtomicChat swap (swap_hy41ac.sh under swap.lock, head d450311e,
includes PR #185 and #187) replaced controller 6b31822d16600d2fc6eb8798 with 6b318ba7de475a52db2dc0f7 (dry 6b318b79de475a52db2dc0d7, ~176 KiB,
414 specs), READY 22:05:54, sources retired 22:06:09, one controller; no second swap was needed. gsq-q2kxl stays an ab-pi-rest row at high
(AB_REST_LAUNCHED_HIGH) with no gsq-q2kxl-xhigh AutomationBench spec (checked on the dd1971d4 build: ab-pi-rest 58 rows, h200 40 / rtx 16 / cpu 2).
api-inkling-xhigh effort specs launched 22:06 (effort-inkling-tb21-pi + deepswe -1..-4, cpu-basic); preflight on all 5: "the provider accepts
reasoning_effort='xhigh'" (primeintellect). verify --only worth 22:15: PASS 8, WARN 0, FAIL 0. Swap-script fix: a double-quoted comment inside the
ab-pi-rest python -c block ended the shell string early, so that block's checks after it were skipped in the 22:05 swap; fixed in swap_abq2.sh,
swap_hy41ac.sh and swap_c2138.sh.

21:38 CHECK (2026-12-27, scheduled, user asleep; Space d89de49b, built on b0427e0f; PRs #188, #191 and this note; scripts
<scratchpad>/c2138_1227 (fresh; tools/publish.py, tools/page.py, tools/build_all.sh), swap_c2138.sh / swap_c2138_run.sh).
VERIFY (21:40): PASS 20, WARN 4, FAIL 0, SKIP 2. WARN 1.7: orphaned sandbox 6b314225 (freecad trial finished 18:27) -> cancelled. WARN 3.3:
11 running rows set no sampling (the ab-pi-rest Qwen4-family rows + muse15meta-nvfp4; same serving as their index runs): not yet in
SAMPLING_CHECKED, open. WARN 3.5: 3 jobs launched before 09:26 (by design). WARN 3.10: 55 ranked rows below their top effort (provisional,
expected). No "REASONING EFFORT MISMATCH" anywhere.
BROKEN EVAL, api-dsf-max (effort-dsf): its 4 DeepSWE parts (16 requests each on inferact-vllm, launched with its TB 2.1 job at 21:25)
ended in 5-10 min with 105 of 113 trials on provider 429s ("temporarily rate-limited upstream"; ungraded), 8 graded. Its TB 2.1 job
finished 88/88 with 67 graded, 21 on the same 429s. Fixes at 4 requests per job (as the earlier api-dsf 429 reruns), priority:
effort-dsf-deepswe-pi-fix (PR #188; FIX_TASKS <scratchpad>/effort_dsf_deepswe_fix.json, 2 jobs -fix-1/-2, 53+52 tasks) and
effort-dsf-tb21-pi-fix (PR #191; <scratchpad>/effort_dsf_tb21_fix.json, 21 tasks, job effort-dsf-tb21-pi-api-dsf-max-fix). Launched 22:41.
BUG FIXED (PR #188): PR #178 had dropped "sa27-q4km" from queue_suites.ROWS, so the builders silently dropped the ranked row (#81) from the
index and its DeepSWE coverage; put back (OFF_QUEUE, never launched; 6 off specs). grade_results_json.BOARD_RUNS is keyed by api-dsf's name
with and without effort labels (otherwise EFFORT_LABELS=1 loses its coverage).
PUBLISHED d89de49b (parent b0427e0f): index.json, ties.json, speed.json, tb21.json, tb41.json, results.json, ple.json, index.html,
methodology.html. EFFORT RELABEL (PLAN 20:45 publish item): builders run with EFFORT_LABELS=1; scripts/effort_relabel.py dry run on copies
of the live files matched PLAN's counts exactly (index 192, results 137, tb21 189, tb41 145; also ple 43, speed 192, ties 357), then applied
to the files that are not rebuilt (results.json, ple.json). ple.json's two DSF "(llama.cpp, default, 5× timeout)" PLE rows (not in
models.yaml) renamed by hand to "high". Left with "default": only "Qwen4 oQ4h-mtp (oMLX, default)" in results.json (OPEN: its level).
index.json: 97 ranked, 53 provisional (effort_top), version meta kept at v0.1 (no top-effort rerun ranked yet; switch with --version v0.2
when the first one is). supersede: ThinkingCap FP8 / NVFP4 at high moved to unranked "extra" (superseded_by tcap-fp8-xhigh /
tcap-nvfp4-xhigh, already ranked). Page (tools/page.py): table "prov." also for effort-provisional rows, count under the index chart,
EFFORT_NOTE paragraph in the index description and as a "Reasoning effort" principle on methodology.html, TB 2.1 board text names the level,
the NemoChonk -gt note regex matches the new "(llama.cpp, high)" names. Effort suites: none finished, so SUITE_ROWS unchanged.
Index changes (ended repeats): NemoChonk GSQ-RCO IQ3_S 73.75 -> 75.15 (#13 -> #9), IQ3_XXS 72.8 -> 73.85 (#18 -> #14), IQ2_XS 74.0 ->
74.15 (#12 -> #13), IQ2_S 70.4 -> 70.55 (#27 -> #26), IQ2_XXS 71.7 -> 70.55 (#20 -> #27); Ora 3.1bpw 73.35 -> 72.85 (#16 -> #18); Hy4.1-flash
INT4 71.0 -> 71.3 (#24 -> #21). Rows #44+ move up 2 (the two ThinkingCap extras). Top-30 set unchanged (#31-35 api-glm54, muse15ac-iq3srco,
q38fn-q4, q38fn-q2, dsfgsq-iq1s; muse15ac-iq3xxs still #36, its repeats already off). TB 4.1: attempt-2/3 tasks so far (DSF UD-IQ2_XXS 34.0
-> 35.3, NemoChonk Q4 26.0 -> 28.7, Muse UD-Q5_K_M 26.5 -> 23.5, ...). TB 2.1, DeepSWE: no score changes.
Checks: space_memory_check ok (97 rows); verify --only setup --publish-dir: 3.8 FAILed GigaChat unscored_tasks only because it matches the
live (old) names; restored from live and re-checked by relabelled name (GigaChat, costs/tokens: ok; note for verify: 3.8 compares by
name, so a relabel hides dropped fields). page_check.js local and live (light/dark/iPhone 13): no errors, downloads carry no description;
rendered text: no "(... default)" or "GGUF template" labels, 53 "prov." marks, "Index v0.1" only.
SWAP swap_c2138.sh = swap_hy41ac.sh (newest, incl. PR #190 and the quoting fix) + head checks dd1971d4 / 3da11c10 + checks for both fix
suites (spec = the row's effort spec apart from JOB_NAME/TASKS/GIT_REF/N_CONCURRENT=4, priority, tasks = FIX file) and sa27-q4km off;
the effort order check treats *-fix suites as the fix tier. Run script: build lines "build  effort-dsf-*-fix" (two spaces: grep -w "build
effort-dsf-deepswe-pi" matched the -fix line and the effort block rolled the rebuild script back), submitted after hy41-tb41-pi (keeps the
earlier blocks' submit-list greps). Two failed attempts before any cancel (order assertion; rebuild-script rollback, restored from
.bak-hy41ac). Dry run (STOP_BEFORE_SUBMIT) passed, then NEW CONTROLLER 6b3193ebde475a52db2dcceb (dry 6b3193bd16600d2fc6eba8eb; ~178 KiB,
407 specs, head 3da11c10), READY 22:41:18, sources retired 22:41:33, one controller (replaced 6b318ba7).
LOW SCORES (scan_all): none under 5% at 25+ scored; no deferral, no cancels.
GPU H200 50/50, RTX 15/15. Busy slots 62% (133/214, 53 jobs) at 21:40.
AUTOMATIONBENCH: publish not run (publish_ab.sh would exit 3): 30 of 31 rows done; DSF UD-IQ1_S at 288/300 in its log at 21:47 (~8
tasks/h, due ~23:30). Scores not here. Board due at the next check: publish_ab.sh with EFFORT_LABELS=1, then the analysis.

VERIFY FOLLOW-UPS (2026-12-27 ~23:00, user asleep; branch claude/verify-relabel-sampling; scripts <scratchpad>/vrs). Both from the 21:38 check.
3.8 RELABEL-SAFE: results.json rows carry no row/job key, so check_publish now matches each live row to its new row with
logic.match_rows: same name, else scripts/effort_relabel.py's rename table, else the one new row with the same effort-free name
(logic.effort_free drops "default"/"provider default"/"GGUF template"/"tools template"/levels; an ambiguous twin gets no match).
A live row with no new row: WARN (FAIL for GigaChat). Tests: a pure rename passes (with and without the table); unscored_tasks
changed and gpu_hours dropped behind a rename both FAIL. Replay of the 21:38 case (live b0427e0f vs the relabelled build
c2138_1227/new): PASS, 148/148 matched, 137 by a relabelled name. Live (d89de49b files): verify --only setup 3.8 PASS.
3.3: the 11 rows (ab-pi-rest Qwen4-family + muse15meta-nvfp4) checked against their cards at the repos' current heads (no
GGUF_REVISION pinned), all OK, added to rules.SAMPLING_CHECKED (+ models.yaml comments): qwen4-q4/-q2 (unsloth card thinking
mode = serve_llama defaults), quasar-q4km/-q4xl/-q8 (card: temp 1.0, top_p 0.95, top_k 20), gsq-iq3s/-iq3xxs/-q2kxl (card: GGUFs
embed temp 1.0, top-p 0.95, top-k 20), ablit-q4/-q2 (card names no sampling; base = serve_llama defaults), muse15meta-nvfp4
(vLLM generation_config auto: temp 1.0, top_p 0.95, top_k 64 = card). No mismatches, no job changes. verify --only setup after:
PASS 7, WARN 2 (3.5 by design, 3.10 provisional), FAIL 0, SKIP 1.

21:15 2026-12-27 USER REQUEST: "Can you queue these too? https://huggingface.co/AtomicChat/Hy4.1-flash-Uncensored-GGUF" (helper;
PRs #186, #190, #193). Repo @ 6e3b6383, Tencent Hy License 1.0 (evals OK, earlier ruling). One quant, AD-Q5_K-Q4_K (files say
Q4_K_M; routed experts Q5_K down / Q4_K gate+up): part 1 97.78 GB of weights, part 2 the 35.64 GB IQ4_NL Engram table. A rank-one
refusal edit of AtomicChat's own Hy4.1-flash-GGUF @ b22a1aaa (126 Q8_0 matrices; the other 1,254 tensors, Engram included, are
byte-identical; the GGUF templates are identical). Card: tested on llama.cpp b13681 with the embedded template; the edit is much
less effective in thinking mode (`high`: 23/30 English refusals vs 30/30 unedited; `no_think` 0/66). Irrelevant for our evals:
we run `high`, Hy4.1's top official level (the template accepts only high / no_think). Board note should say so.
LLAMA.CPP: upstream master supports Hy4.1-flash (arch hy_v4_flash, Engram modules, per_layer_token_embd TENSOR_READ_LAZY, DSA
+ SWA cache); b13681 = 1d113fe, on master. None of our builds was at it: CPU job 6b318508 (cpu-xl, 12.6 min) -> private
OpenEvals/llama-cpp-b13681-build/llama-server-b13681-1d113fe-sm80-90-120.tgz (sha256 4b45d841...). AngelSlim's GGUF does NOT
load upstream: "tensor 'per_layer_token_embd.weight' of type f8_e4m3 requires a weight scale, but 'per_layer_token_embd.scale' is
missing ... re-convert" -- it only runs on PR #32517 (7 tok/s), so the AngelSlim wait is NOT over (needs a re-converted GGUF).
ROWS (models.yaml): hy41acu-adq5q4 (board "Hy4.1-flash Uncensored", org AtomicChat, family/base_model Hy4.1-flash, quant
AD-Q5_K-Q4_K, label "Hy4.1-flash Uncensored AD-Q5_K-Q4_K (llama.cpp, high, Pi)"), comparison rows hy41ac-adq5q4 (AtomicChat
unedited @ b22a1aaa) and hy41agb-q4km (AngelSlim Q4_K_M @ 68a67da7 on b13681). All: GGUF_REVISION pinned, hy41ag settings
(template's preserved_thinking=true, temp 0.9 / top-p 1.0), + card's -ot per_layer_token_embd[.]weight=CPU, REASONING_EFFORT=high
(effort preflight on; Hy4.1-flash already in TOP_EFFORT/LEVELS = high), one H200, 4 slots. verify: ENGINE_RULES needs the
b13681 build; OFF_KEYS_EXTRA holds hy41ac-/hy41agb- outside hy41ac-probe (full runs need the user).
MEMORY: weights on GPU 97.38 GB; token_embd + Engram 36.03 GB in host RAM; experts 89.77 GB. KV (hy_v4_flash, MLA K-only):
12 full-attention layers x (576 x f16 latent + 2 x 128 f16 pooled-indexer) = 19,968 B/token -> 5.27 GB per 262k request (+30
SWA layers x 512 window, ~0.04 GB). Board: min_vram_gb 104.1 (97.38 + 5.27 + 1.5), min_unified_gb 140.2, experts_gb 89.77
(gguf_memory.py --kv-gb 5.27; Engram excluded as the board's "embedding and n-gram tables stay in RAM"). Job: 97.4 + 21.1 GB KV
(4 x 262k; llama.cpp makes the cache unified for hy_v4_flash, n_ctx_slot 1,048,576 shared) fits one H200; RTX PRO 6000 (96 GB)
cannot hold the weights. At publish: KV_SPLIT entry for base model Hy4.1-flash in index.html (first llama.cpp Hy4.1 row).
PROBE hy41ac-probe (3 H200 jobs, 22:09, priority, diagnostic; bench_llama 1 / 4 requests, then sabi-probe's 8 TB 2.1 tasks):
- hy41acu-adq5q4 (6b318c80 16600d2fc6eb9d25): 56.7 / 29.2 tok/s per request at 1 / 4 (16k), 35.4 / 15.3 (64k); prefill ~1,980;
  agent run 29-39 per request; reasoning history keep; effort line 'high' rendered by the server + accepted; 8/8 TB 2.1 (0
  errors, 37 min), 0 unparsed replies. PASS (INT4 row: 8/8 on the same tasks).
- hy41ac-adq5q4 (6b318c80de475a52db2dc1fc): 55.3 / 29.0 (16k), 34.9 / 15.1 (64k); agent 29-44; keep / high; 8/8, 0 unparsed.
  The uncensoring edit costs no speed and nothing on these 8 tasks. NOT queued further (user decides).
- hy41agb-q4km: fails to load (above); relaunched by the controller 3x (22:09, 22:11, 22:22) until PR #190 put its probe spec off.
  Compare PR #32517 on the same files: 12.8 / 7.4 (16k). Upstream is ~4x faster on the AtomicChat files, but AngelSlim needs a
  GGUF re-converted for upstream (F8 Engram with a scale tensor, or another type).
FULL RUNS (PR #193, gate HY41ACU_PROBE_GATE = False): rq-deepswe-pi (all 113 in 8 parts of <= 15, one H200 each) + rq-tb21-pi
(requests tier), AutomationBench with Pi at high in ab-pi-rest (AB_REST_REQUESTS; verify 2.2 excepts it while unranked,
rules.AB_REST_REQUESTS). Jobs rq-deepswe-pi-hy41acu-adq5q4-1..8, rq-tb21-pi-hy41acu-adq5q4, ab-pi-rest-hy41acu-adq5q4.
Estimate (INT4 vLLM DeepSWE 19.3 H200-h at ~70 tok/s; this row ~30-35): DeepSWE ~40-50 H200-h, TB 2.1 ~15-20, AutomationBench
~5-8: ~60-80 H200-h (ceiling 8 x 24 + 30 + 48 = 270, < 300). TB 4.1: NOT queued; add it (gap-tb41-pi terms) once the row's TB
2.1 is >= 20%. ROW_TASKS <scratchpad>/row_tasks_rq.json += hy41acu-adq5q4 (113; backup .bak-hy41ac).
SWAPS (swap.lock): swap_hy41ac.sh (= swap_abq2.sh + hy41ac-probe build/submit after hy41ag-probe, probe/rq/gate checks; carried
PRs #185/#187): NEW CONTROLLER 6b318ba7de475a52db2dc0f7 (dry 6b318b79; ~176 KiB), READY 22:05:54, sources retired, one
controller. swap_abq2 had stopped (before any cancel) on the rq-deepswe-pi off-key assertion my gated specs broke; swap_c2138.sh
(patched in my block for PR #190) then ran (6b3193eb). swap_hy41acu.sh (= swap_c2138.sh, head b3ac6442, ab-pi-rest 59 = 58 +
hy41acu, gate-open and launchability checks): NEW CONTROLLER 6b319c35de475a52db2ddde7 (dry 6b319c08; ~180 KiB), READY 23:16:28,
sources retired 23:16:43, one controller. Later swap scripts: start from swap_hy41acu.sh.
FOR THE USER: AtomicChat base (hy41ac-adq5q4) full runs for a like-for-like comparison (~same cost as the uncensored row);
AngelSlim stays on hold (incompatible with upstream; PR #32517 too slow).

00:08 VERIFY (2026-12-28, scheduled, user asleep): PASS 19, WARN 5, FAIL 0, SKIP 2; H200 50/50, RTX 15/15, busy slots 64% (149/232,
58 jobs); queue 60.7 h; no idle jobs, no orphaned sandboxes, no REASONING EFFORT MISMATCH. WARN 3.3 tcap-q4km-xhigh (no sampling set):
serve_llama default = ThinkingCap main card (GGUF card @ 0b8f56d3 defers to it) -> rules.SAMPLING_CHECKED (PR #196); no job change.
WARN 2.6: hy41acu-adq5q4 DeepSWE parts 11-16 tok/s per request at 4 in flight, TB 2.1 19.2 (long contexts; probe 15.3 at 64k): no
action. WARN 3.5 (2 rep3 jobs before 09:26, by design), 3.7 (effort-dsf-deepswe-pi-fix api-dsf-max-2: one provider 429 trial), 3.10
(53 provisional rows). hy41acu-adq5q4: 9 H200 jobs (TB 2.1 + DeepSWE 1-8) all preflight keep + 'high' accepted, 0 tracebacks; TB 2.1
8/8 finished, 0 errors. AutomationBench ab-pi-top30-dsf-iq1s COMPLETED 300/300 (0 errored). No swap.

00:38 CHECK (2026-12-28, scheduled, user asleep; scripts <scratchpad>/c0038_1228 (fresh; tools/publish.py, tools/shot.js); PRs #198,
#199 and this note). VERIFY: PASS 20, WARN 4, FAIL 0, SKIP 2 (2.6 hy41acu DeepSWE 10-13 tok/s per request: expected, no action; 3.3
two running xhigh twins without SAMPLING_CHECKED; 3.5 two rep3 jobs before 09:26, by design; 3.10 provisional rows). verify --only setup
--publish-dir before the index publish: PASS 6, WARN 3 (3.3, 3.5, 3.10), FAIL 0. No REASONING EFFORT MISMATCH.
AUTOMATIONBENCH BOARD PUBLISHED: publish_ab.sh with EFFORT_LABELS=1 (labels name the level; api-dsf "provider default"). check_ab.js
expected all scored runs in the Bars / full-screen views; fixed to the top-30 default set (min(30, scored)). Space 744214b5 (31 top-30
rows), then build_ab_json.py adds finished ab-pi-frontier / ab-pi-rest rows (PR #198, EXTRA_SUITES; unfinished ones left out) and
apply_ab.py updates the note's effort sentence: Space 0158dfdc, 52 rows, default view top 30 by score. check_ab.js and page_check.js
live: pass (frontier-scatter hover overlaps as before). AUTOMATIONBENCH ANALYSIS DONE (reported to the user privately; no scores here).
PUBLISHED acabe63b (parent 0158dfdc): index v0.2. First top-effort rerun ranked: DeepSeek-V4.1-Flash FP8 (API, max) #2 (runs.SUITE_ROWS
effort-dsf-tb21-pi += api-dsf-max, PR #199); api-dsf (provider default) -> unranked extra (superseded_by api-dsf-max). DeepSWE board +
"DeepSeek-V4.1-Flash FP8 (API, max, Pi)" (viz/build_rows.py PI-DSV41F-API-MAX; score file final_v8_PI-DSV41F-API-MAX.md over the 4
parts + 2 fix jobs; collect_pi.py: new keys in costs_pi.json / tokens.json only). TB 2.1 board + DeepSeek API max and Qwen4 FP8 (API,
xhigh) (88/88; SUITE_ROWS effort-qwen4-tb21-pi += api-qwen4-xhigh2). Index labels v0.1 -> v0.2 (effort_relabel.py --version v0.2 + the
lowercase "index v0.1" strings and the heading tag); methodology.html: v0.2 in the heading/text, version-history row, glossary entry
"Reasoning effort". index.html note for the DeepSeek API max row. Ora 2.5bpw TB 2.1 attempt 2 counted (73.4 -> 73.1, #16). TB 4.1:
later-attempt tasks so far; DSF GSQ-RCO IQ1_S and Muse GSQ-RCO IQ2_S join as "rerunning" (49/50). GigaChat unscored_tasks restored.
Memory guard ok. page_check.js local + live: no errors.
api-qwen4-xhigh2 DeepSWE 108/113 (4 "HF sandbox unreachable", 1 verifier timeout): fix suite effort-qwen4-deepswe-pi-fix (PR #199;
FIX_TASKS <scratchpad>/effort_qwen4_deepswe_fix.json, 5 tasks, 1 cpu-basic job, priority). Publish its DeepSWE row + rank it once that
job ends (build_rows key PI-QWEN4-API-XHIGH2, as PI-DSV41F-API-MAX; supersedes api-qwen4 / api-qwen4-xhigh high rows).
SWAP swap_c0038.sh (= swap_hy41acu.sh + PR #199 head check + effort-qwen4-deepswe-pi-fix checks; run script swap_c0038_run.sh adds
its build line after effort-dsf-tb21-pi-fix and submits it after xh-deepswe-pi): NEW CONTROLLER 6b31c730de475a52db2e187d (dry
6b31c70216600d2fc6ebfad5; ~176 KiB, 386 specs), READY 02:19:56, sources retired 02:20:12, one controller. Fix job launched (6b31c76e).
Later swap scripts: start from swap_c0038.sh.
SAMPLING (PR #199): SAMPLING_CHECKED += tcap-q8-xhigh, quasar-iq3s/-iq2s/-q8-xhigh, gsq-iq2s-xhigh, swift-q4-xhigh, qwen4-piad-q8-xhigh,
sabi15-q8 (cards checked). FOR THE USER: unbound-q4km-xhigh: (1) the GGUF repo pins no revision and v2.0 (2026-12-21 09:09) came out
after the base row's TB 2.1 run, so the xhigh twin may run other weights than the ranked high row; (2) the card's llama-server example
uses --temp 0.7 (we serve 1.0, as the base row). Left running; not to be published as the twin without a decision.
LOW SCORES: none under 5% at the thresholds; no deferral, no cancels. IDLE: none. GPU H200 50/50, RTX 15/15; busy slots 63% (147/232).
Hy4.1 Uncensored (hy41acu-adq5q4): TB 2.1 23/88 trials done at 02:15 (21 pass), DeepSWE 8 parts running; publish + TB 4.1 when done.

03:08 VERIFY (2026-12-28, scheduled, user asleep): PASS 19, WARN 5, FAIL 0, SKIP 2; H200 50/50, RTX 15/15, busy slots 68% (167/244,
61 jobs); queue 55.1 h (H200 40.2 h, RTX 105.1 h); no idle jobs, no orphaned sandboxes; controller 6b31c730 (386 specs), one, cycling.
WARN 3.3 flint-q4, quasar-q2kxl-xhigh, qwen4-iq1-xhigh: cards (@ 3a53d35c, 894b53b5, 3260a77d) = serve_llama defaults ->
rules.SAMPLING_CHECKED (PR #201); unbound-q4km-xhigh left for the user. WARN 2.6: hy41acu-adq5q4 DeepSWE parts 7-10 tok/s (expected);
ab-pi-rest sabi15-q8 6.1 tok/s per request (long AutomationBench prompts, server healthy, tasks finishing): no action. WARN 3.7:
effort-nemo-tb21-pi nemo-q4-gt-max (6b318301): llama-server segfault 02:31 (exit 139), restarted, 4 trials ModelServerError
(raman-fitting, regex-chess, reshard-c4-data, rstan-to-pystan); still running: when it ends, queue a small fix for those tasks if the
row is not complete. WARN 3.5 (rep3-tb41 dsf-q2kxl, older commit) and 3.10 (provisional rows): by design. No swap, no cancels.

03:38 CHECK (2026-12-28, scheduled, user asleep; scripts <scratchpad>/c0338_1228 (fresh; tools/publish.py, tools/merge.py, tools/ended.py);
PRs #203 and this note). VERIFY: PASS 18, WARN 6, FAIL 0, SKIP 2. WARN 1.1 H200 49/50 at the read (a launch gap; 50/50 + RTX 15/15 at
04:15 and 04:50). WARN 2.6 hy41acu-adq5q4 DeepSWE parts 7-9 tok/s per request, TB 2.1 17.6; ab-pi-rest sabi15-q8 7.7 (as at 03:08, no
action). WARN 3.3 unbound-q4km-xhigh (left for the user). WARN 3.5 rep3-tb41 dsf-q2kxl (older commit, by design). WARN 3.7
effort-nemo-tb21-pi nemo-q4-gt-max (6b318301): the 02:31 segfault, 4 trials ModelServerError; job STILL RUNNING (83/88 scored at 04:15)
-> next check: when it ends and the row is < 85/88, queue effort-nemo-tb21-pi-fix for raman-fitting, regex-chess, reshard-c4-data,
rstan-to-pystan (as the effort-*-fix suites). WARN 3.10 provisional rows (expected). No idle jobs, no orphaned sandboxes, no REASONING
EFFORT MISMATCH. Queue 54.6 h (H200 39.7 h, RTX 104.2 h); controller 6b31c730de475a52db2e187d unchanged (one, cycling). No swap, no
cancels. verify --only setup --publish-dir: PASS 5, WARN 4 (3.3, 3.5, 3.7, 3.10), FAIL 0.
AUTOMATIONBENCH: board republished (publish_ab.sh, EFFORT_LABELS=1, EXTRA_SUITES): Space 61362c4b, 57 rows (+5 finished ab-pi-rest
rows at xhigh: tcap-q8-xhigh, swift-q4-xhigh, tcap-q4km-xhigh, qwen4-piad-q8-xhigh, quasar-iq3s-xhigh), default view top 30, check_ab.js
pass. The analysis is done (00:38): DROPPED FROM LATER CHECKS (only the board update for newly finished rows remains). Scores not here.
PUBLISHED f3a94de0 (parent 61362c4b). Top-effort reruns ranked (runs.SUITE_ROWS effort-nemo-tb21-pi += nemo-mxfp4-max,
effort-inkling-tb21-pi += api-inkling-xhigh; models.yaml deepswe_pi for both; PR #203): NemoChonk MXFP4 (vLLM, max) #6 76.35 (DeepSWE
70.9 110/113, TB 2.1 81.8 88/88); Qwen4 FP8 (API, xhigh) (api-qwen4-xhigh2, fix job 6b31c76e ended 02:51) #35 64.45 (DeepSWE 56.2
112/113, TB 2.1 72.7); Inkling 2 Mini FP4 (API, xhigh) #68 52.2 (DeepSWE 39.6 111/113, TB 2.1 64.8). Superseded -> unranked extras:
nemo-mxfp4 (high), api-qwen4 / api-qwen4-xhigh (provider default / high), api-inkling (provider default). DeepSWE board rows from
viz/build_rows.py keys PI-QWEN4-API-XHIGH2, PI-INK-API-XHIGH (collect_pi.py) and PI-NEMO-MXFP4-MAX (collect_pigpu.py, 13.4 H200-h;
vllm_mem copied from the high row); score files final_v8_<key>.md; new keys only in costs_pi / costs_pigpu / tokens.json (backups
in c0338_1228). Repeats: TB 2.1 attempt 3 of dsf-iq1s (77.45 -> 78.0, #3), muse15-nvfp4 (73.45 -> 74.4, #13), muse15mag-iq3xxs (69.2 ->
69.85, #28). TB 4.1: later-attempt tasks; dsfgsq-iq1m joins done, dsfgsq-iq1s rerunning -> done (50/50), nemo-q8-gt "rerunning".
index.html: note for the three reruns. GigaChat unscored_tasks restored. Memory guard ok. page_check.js local + live: no errors (hover
overlaps on the frontier/scatter charts as before).
LOW SCORES (scan_all): none under 5% at the thresholds; no deferral, no cancels.
EFFORT RERUNS: ranked so far api-dsf-max, nemo-mxfp4-max, api-qwen4-xhigh2, api-inkling-xhigh. Running: nemo-q4-gt-max (TB 2.1 +
DeepSWE 1-4), nemo-q8-gt-max (TB 2.1 + DeepSWE 1-4); the rest pending in effort-nemo / effort-dsf / effort-qwen4 / effort-inkling.
Hy4.1 Uncensored (hy41acu-adq5q4): TB 2.1 25/88 scored at 04:15 (slow, ~17.6 tok/s per request), DeepSWE 8 parts running; publish and
decide TB 4.1 (>= 20% on TB 2.1) when done.

05:08 VERIFY (2026-12-28, scheduled, user asleep): PASS 18, WARN 6, FAIL 0, SKIP 2; H200 50/50, RTX 15/15, busy slots 66% (171/260,
63 jobs); queue 51.5 h (H200 36.3 h, RTX 102.3 h); controller 6b31c730de475a52db2e187d (386 specs), one, cycling. No idle jobs, no
orphaned sandboxes. WARN 3.3 flint-q8/-q2/-iq1m, quasar-iq1s-xhigh: same repos and heads as flint-q4 / quasar-q2kxl-xhigh (3a53d35c,
894b53b5) -> rules.SAMPLING_CHECKED (this PR). WARN 2.2 nemo-mxfp4 unranked (superseded by nemo-mxfp4-max): rep2/rep3 TB 4.1 running
only, nothing pending. WARN 2.6 hy41acu-adq5q4 (DeepSWE 7-8.5, TB 2.1 15.2), ab-pi-rest sabi15-q8 6.5, flint-iq1m 15.4, flint-q2 17.8
tok/s per request: no action. WARN 3.7 ab-pi-rest flint-q4 16/18 AutomationBench tasks at the 50-step cap (watch); 3.5 rep3-tb41
dsf-q2kxl and 3.10 provisional rows: by design.
NEMO SEGFAULTS (llama.cpp b13119, max effort): effort-nemo-tb21-pi nemo-q4-gt-max (6b318301): 88 of its 89 tasks finished at 04:16
(84 scored, the 4 ModelServerError trials of the 02:31 segfault), one trial still running (agent limit to ~11:59), so the job has NOT
ended: no fix suite yet. Next check: once it ends and the row is < 85/88, queue effort-nemo-tb21-pi-fix (raman-fitting, regex-chess,
reshard-c4-data, rstan-to-pystan; one H200, same serving). NEW: effort-nemo-deepswe-pi nemo-q8-gt-max-2 (6b319927): llama-server
segfault 04:35, restarted, 4 trials ModelServerError (numba-stencil-boundary-modes, pest-character-class-coalescing,
pwntools-tube-multiplexing, returns-validated-error-accumula*); part 1 lost pebble-durability-wait-apis to a sandbox death. 5 unscored
so far (< the 110 needed): when parts 1-4 end, queue effort-nemo-deepswe-pi-fix for the unscored tasks. No swap, no cancels.

06:08 VERIFY (2026-12-28, scheduled, user asleep): PASS 19, WARN 5, FAIL 0, SKIP 2; H200 50/50, RTX 15/15, busy slots 69% (189/272,
64 jobs); queue 49.7 h (H200 34.2 h, RTX 101.4 h); no idle jobs (nemo-q4-gt-max-3 all 28 done, uploading), no orphaned sandboxes.
WARN 3.3 qwen4-q8-xhigh, gsq-iq3xxs-xhigh, ablit-q2-xhigh: cards (@ 3260a77d, 5b8788d1, f0341d18) = serve_llama defaults ->
rules.SAMPLING_CHECKED (PR #206). WARN 2.2 nemo-mxfp4 (running TB 4.1 repeats only), 2.6 hy41acu-adq5q4 / sabi15-q8 / flint-q2 tok/s,
3.7 flint AutomationBench step cap + the known nemo-q8-gt-max-2 04:35 segfault (no new one), 3.10 provisional rows: no action.
NEMO TB 2.1 FIX: effort-nemo-tb21-pi nemo-q4-gt-max (6b318301) COMPLETED (uploaded 88 traces): 85 of 89 scored, incl. the
excluded install-windows-3.11 -> 84/88 board tasks (< 85). Queued effort-nemo-tb21-pi-fix (PR #206; FIX_TASKS
<scratchpad>/effort_nemo_tb21_fix.json: raman-fitting, regex-chess, reshard-c4-data, rstan-to-pystan; one H200, priority; job
effort-nemo-tb21-pi-nemo-q4-gt-max-fix, read last by runs.first_attempt_runs). nemo-q8-gt-max DeepSWE parts 1-4 all still running
(6b319267, 6b319927, 6b319b54, 6b31a72d): wait, then effort-nemo-deepswe-pi-fix for the unscored tasks if < 110/113.
SWAP swap_c0608.sh (= swap_c0038.sh + PR #206 head check + effort-nemo-tb21-pi-fix checks; the effort-order check's mxfp4-first
assertion now skips -fix suites; run script swap_c0608_run.sh adds its build line after effort-qwen4-deepswe-pi-fix and submits it
after puli15-deepswe-pi-fix2): NEW CONTROLLER 6b32067616600d2fc6ec717d (dry 6b320648de475a52db2e85f1; ~174 KiB, 360 specs), READY
06:49:58, sources retired 06:50:14, one controller. Later swap scripts: start from swap_c0608.sh.

06:38 CHECK (2026-12-28, scheduled, user asleep; scripts <scratchpad>/c0638_1228 (fresh; tools from c0338_1228); PRs #207 and this
note). VERIFY: the 06:08 sweep's verify_0608.json (PASS 19, WARN 5, FAIL 0, SKIP 2; fresh) + own checks after its swap: --only
gpus,worth PASS 12, WARN 2 (1.8 no probes in quick mode; 2.2 nemo-mxfp4 repeats running only), FAIL 0; verify --only setup
--publish-dir PASS 6, WARN 3 (3.3 quasar-q4xl-xhigh -> rules.SAMPLING_CHECKED, this PR, same QUASAR repo head 894b53b5; 3.7 flint
AutomationBench step caps, as before; 3.10 provisional rows), FAIL 0. H200 50/50, RTX 15/15, busy slots 69% (189/272, 06:08); queue
48.6 h (H200 33.3 h, RTX 99.6 h); controller 6b32067616600d2fc6ec717d (one, 360 specs, cycling). No idle jobs, no REASONING EFFORT
MISMATCH. No swap, no cancels (effort-nemo-tb21-pi-fix already queued by the 06:08 sweep).
PUBLISHED c97481f7 (parent f3a94de0): TB 2.1 attempt 3 of Muse Uncensored Q8_0 (70.95 -> 71.35, #24 -> #21) and Q4_K_M (71.1 ->
71.3, #23); TB 4.1: nemo-q8-gt and muse15gsq-iq2s done after their fix jobs (50/50), later-attempt tasks elsewhere; ties + speed
rebuilt. results.json / tb21.json unchanged (live copies; GigaChat unscored_tasks kept). Memory guard ok; page_check.js local + live:
no errors (hover overlaps as before).
AUTOMATIONBENCH: board republished on top (publish_ab.sh, EFFORT_LABELS=1, EXTRA_SUITES): Space 3a18b206, 62 rows (+5 finished
ab-pi-rest rows: q38fn-iq1, quasar-q2kxl-xhigh, quasar-iq2s-xhigh, gsq-iq2s-xhigh, qwen4-iq1-xhigh), default view top 30, check_ab.js
pass. unbound-q4km-xhigh finished but is held off the board (build_ab_json.HOLD_ROWS, PR #207) until the user decides on it.
EFFORT RERUNS: nemo-q4-gt-max: TB 2.1 ended 84/88 (fix queued), DeepSWE parts 1-3 ended, part 4 running. nemo-q8-gt-max: TB 2.1
ended 06:07, DeepSWE part 2 ended, parts 1, 3, 4 running -> fix suite when all have ended and < 110/113. Neither ranked yet.
Hy4.1 Uncensored (hy41acu-adq5q4): TB 2.1 still running (56 trials scored by the scan), DeepSWE 8 parts running; not published.
LOW SCORES (scan_all): none under 5% at the thresholds; no deferral, no cancels.

08:08 VERIFY (2026-12-28, scheduled, user asleep): PASS 19, WARN 5, FAIL 0, SKIP 2; H200 50/50, RTX 15/15, busy slots 61% (167/272,
63 jobs); queue 46.9 h (H200 31.3 h, RTX 98.6 h); controller 6b32067616600d2fc6ec717d (360 specs), one, cycling. No idle jobs, no
orphaned sandboxes. WARN 3.3 ablit-q4-xhigh, gsq-iq3s-xhigh, gsq-q2kxl-xhigh, quasar-q4km-xhigh, qwen4-q2-xhigh, qwen4-q4-xhigh,
swift-fp8-xhigh: repo heads unchanged (f0341d18, 5b8788d1, 894b53b5, 3260a77d) and Swift FP8 generation_config @ b26b5795 = its card
(temp 1.0, top_p 0.95, top_k 20) -> rules.SAMPLING_CHECKED (this PR). WARN 2.2 nemo-mxfp4 (TB 4.1 repeats running only), 2.6
hy41acu-adq5q4 / sabi15-q8 / flint-q2 tok/s, 3.7 flint AutomationBench step caps, 3.10 provisional rows: no action. 3.7 also lists
ab-pi-rest inkling-q2-xhigh at 37/140 AutomationBench tasks on the 50-step cap (watch).
NEMO MAX ROWS: effort-nemo-tb21-pi-fix (6b3208a7) COMPLETED 4/4 scored -> nemo-q4-gt-max TB 2.1 88/88. nemo-q4-gt-max DeepSWE parts
1-4 all ended: 27+28+28+27 = 110/113 scored (unscored: 3 "HF sandbox unreachable") -> complete, no DeepSWE fix; ready to rank.
nemo-q8-gt-max DeepSWE: parts 1-3 ended (28+24+28 = 80), part 4 (6b31a72d) still running (25/28 scored, no new segfault, 0
ModelServerError): at most 108/113 -> once it ends, queue effort-nemo-deepswe-pi-fix for its unscored tasks (part 1
pebble-durability-wait-apis; part 2 numba-stencil-boundary-modes, pest-character-class-coalescing, pwntools-tube-multiplexing,
returns-validated-error-accumula*; plus any in part 4). No new NemoChonk llama-server segfault. No swap, no cancels.

2026-12-28 ~08:00-08:50 USER DECISION: NEUTRINO-2 IN THE INDEX WITH DEEPSWE 0 (user: "Give it a score of 0 and include it in
the index"; helper, scripts <scratchpad>/cn2_1228). OVERRIDE (PR #211): scripts/build_leaderboard/runs.py
DEEPSWE_UNGRADED_AS_FAILED = {"neutrino2": reason}; grading.ungraded_as_failed counts the 61 ungraded DeepSWE tasks as 0, so
DeepSWE is 0.0 over 113, Wilson [0.0, 3.3] (as LFM3's 0/113); deepswe_graded_tasks stays 52, deepswe_counted_failed 61.
build_index_json ranks such a row past the 110-task DeepSWE gate (rank_exception = the reason; TB 2.1's 85 still applies);
grade_results_json gives the DeepSWE board row the same rule. Only neutrino2; a user decision per row, never a default.
n2-deepswe stays off the queue (never relaunch). models.yaml neutrino2 deepswe_pi: true (TB rows link to its Pi board row).
PUBLISHED 8de249dd (parent 3a18b206; index.json, ties.json, results.json, tb21.json, index.html from the live files, Neutrino-2
only, every other row/field/note kept): Neutrino-2 1.45 bpw (fermion, high) index 6.4 [2.8, 10.4], #91 of 97 ranked (11
unranked); DeepSWE 0.0 [0.0, 3.3], TB 2.1 12.8 [5.6, 20.0]. PROVISIONAL with effort_top xhigh: the existing effort logic reads
its base model Inkling 2 Mini (top xhigh) while it ran at high; TOP_EFFORT unchanged (the 20:45 note lists Neutrino as having
no effort setting: left for the user). Moved down one rank: Muse Uncensored IQ2_XXS 92 -> 93, LFM3 Q8_0 91 -> 92, BF16 93 -> 94,
QAD-Q4_0 94 -> 95, NVFP4 95 -> 96, Q4_K_M 96 -> 97. DEEPSWE BOARD: row added (the page lays an index row over its DeepSWE board
row, so without it the index row would not show; scored-0 rows such as LFM3's 0/113 are on the board): "Neutrino-2 1.45 bpw
(fermion, high, Pi)", 0 passed, pass rate 0.0 [0.0, 3.3] over 113, graded 52, counted_failed 61, cost $196.55 = 50.4 GPU-h
(2 H200 + 2 RTX PRO 6000 to the 09:29 cancel), $3.854 per task over the 51 tasks the run finished, 206.6 agent min, 431,858
output tokens per task (46 traces, Inkling 2 Mini tokenizer: 58.6% reasoning), context_tokens 131072, fermion_mem from its TB
row. Row note (DS_ROW_NOTES): "DeepSWE scored 0: the run was stopped early by our decision at 52 of the 113 tasks graded, with
0 passed (47 of them ran to the agent time limit repeating identical tool calls); the remaining 61 tasks are counted as
failed." Credit "Neutrino-2 by Fermion Research" kept. ties rebuilt from the 06:38 build's outcomes (which made the live index)
+ Neutrino-2's; only the 9 rows next to it changed. Memory guard ok; verify --only setup FAIL 0; page_check.js local + live
('Neutrino'): no errors, hover 5/5 confirmed, no description text in downloads.
NOTE: a full index rebuild at 08:24 also showed 3 DSF GSQ-RCO rows (iq2xxs, iq1m, iq1s) with TB 2.1 0/88 (unranked) and
Muse Uncensored IQ3_S_RCO TB 2.1 77.8 -> 78.4; not published here (Neutrino-2 only), for the next check to look at.
DECISION (user 2026-12-28: "remove the provisional mark for Neutrino-2"): Neutrino-2 has no effort setting; never provisional (harbor_hf/reasoning_effort.py NO_EFFORT_ROWS; Inkling's top level xhigh unchanged for the other rows; verify 3.10 skips it).
2026-12-28 MONITOR EFFORT: eval-jobs-monitor Effort column on every row (was blank without REASONING_EFFORT): REASONING_EFFORT, else the model template default from reasoning_effort.received ("none" without an effort setting, "default (provider)" for API rows, "?" unknown); harbor_hf/monitor_effort.py + effort_table.json (scripts/build_monitor_effort.py) uploaded to the Space, rebuild after adding a model.

09:38 CHECK (2026-12-28, scheduled, user asleep; scripts <scratchpad>/c0938_1228 (fresh; tools from c0638_1228, merge.py new); PRs
#215, #216 and this note). VERIFY (verify_0938.json): PASS 19, WARN 5, FAIL 0, SKIP 2; H200 50/50, RTX 15/15, busy slots 61%
(162/264, 63 jobs); queue 45.2 h (H200 29.1 h, RTX 98.6 h); controller 6b32067616600d2fc6ec717d (360 specs), one, cycling. No idle
jobs, no orphaned sandboxes, no REASONING EFFORT MISMATCH. WARN 2.2 nemo-mxfp4 (TB 4.1 repeats only), 2.6 hy41acu-adq5q4 /
sabi15-q8 / flint-q2 tok/s, 3.3 unbound-q4km-xhigh (its effort-qwen4-tb21-pi job is running; left for the user, off every
board), 3.7 flint + inkling-q2-xhigh AutomationBench step caps, 3.10 provisional rows: no action. No swap, no cancels.
GSQ-RCO TB 2.1 ANOMALY (08:24 full rebuild in cn2_1228: dsfgsq-iq2xxs / -iq1m / -iq1s TB 2.1 0/88): ROOT CAUSE runs.suite_entries'
fallback for a checkout without queue/ (gitignored; the cn2 build ran from a fresh worktree) rebuilt n3-tb21-pi from queue_suites
but ignored models.yaml `parts`, so the three 4-part rows read one run n3-tb21-pi-<row> that does not exist. FIX PR #215: the
fallback emits <row>-1..N as the queue files do (test_parted_rows_read_every_part_without_queue_files; every non-fix suite's
fallback keys now cover its queue file). This check's build (wt with queue/ copied from <scratchpad>/wt, at #216) reproduces live
for every unchanged row: index.json differs from live only in nemo-q4-gt-max (new), nemo-q4-gt (-> unranked extra),
muse15ac-iq3srco, the ranks of dsfgsq-iq2xxs (5 -> 6) and nemo-mxfp4-max (6 -> 7), and meta. Muse Uncensored IQ3_S_RCO 77.8 ->
78.4 is legitimate: TB 2.1 attempt 3 rep3-tb21-pi-muse15ac-iq3srco (ended 07:53, 86/88 scored, 79.1).
PUBLISHED 9999ed2f (parent 7901987a): nemo-q4-gt-max ranked (runs.SUITE_ROWS effort-nemo-tb21-pi, PR #216): NemoChonk UD-Q4_K_XL
(llama.cpp, max) #5 76.5 [70.7, 81.9] (DeepSWE 65.5 110/113, TB 2.1 87.5 88/88); nemo-q4-gt (high, was #7 75.9) -> unranked
extra. DeepSWE board row "NemoChonk-Nano-95B-A7B UD-Q4_K_XL (llama.cpp, max, Pi)" from viz/build_rows.py key PI-NEMO-GT-Q4-MAX
(collect_pigpu.py, 32.7 H200-h, $1.448/task; score file final_v8_PI-NEMO-GT-Q4-MAX.md, 72/110 passed); experts_gb from the high
row; new key only in costs_pigpu / tokens.json (backups in c0938_1228). Muse Uncensored IQ3_S_RCO 68.25 -> 68.55 (#32). TB 4.1:
later-attempt tasks (rep2 nemo-mxfp4 ended 08:33); dsfgsq-iq2xxs joins as rerunning (48/50, tb41-res fix running). index.html:
one methodology note for the rerun. Ties + speed rebuilt (ties changed only next to the moved rows). GigaChat unscored_tasks
restored. Memory guard ok; verify --only setup --publish-dir PASS 6, WARN 3, FAIL 0; page_check.js + check_ab.js local and live:
no errors (one hover overlap on the tokens chart, next to the MXFP4 max point).
AUTOMATIONBENCH: board republished (publish_ab.sh with EFFORT_LABELS=1 set in the environment; without it labels read "default"):
Space 7901987a, 67 rows (+5 finished ab-pi-rest rows: quasar-iq1s-xhigh, lfm3-q80, lfm3-bf16, lfm3-qadq40, lfm3-q4km), default
view top 30, check_ab.js pass, unbound-q4km-xhigh still held. Scores not here.
EFFORT RERUNS: ranked api-dsf-max, nemo-mxfp4-max, api-qwen4-xhigh2, api-inkling-xhigh, nemo-q4-gt-max. nemo-q8-gt-max: TB 2.1
89/89 scored (88/88 board, no TB fix); DeepSWE parts 1-3 ended, part 4 (6b31a72d) on its last trial at 10:16 -> 108/113 scored,
unscored exactly pebble-durability-wait-apis, numba-stencil-boundary-modes, pest-character-class-coalescing,
pwntools-tube-multiplexing, returns-validated-error-accumula*. NEXT CHECK: once part 4 ends, queue effort-nemo-deepswe-pi-fix
(FIX_TASKS <scratchpad>/effort_nemo_deepswe_fix.json, plus any part-4 gap; model on effort-nemo-tb21-pi-fix, one H200, priority).
Running: effort-qwen4-tb21-pi (21 rows), effort-dsf-tb21-pi dsf-q2kxl-max.
Hy4.1 Uncensored (hy41acu-adq5q4): TB 2.1 still running (72 trials scored); DeepSWE parts 1-4, 6, 7 ended, 5 and 8 running; not
published. LOW SCORES (scan_all): none under 5% at the thresholds; no deferral, no cancels.

2026-12-28 ~10:45-11:41 USER DECISION: QUEUE THE SPACE REQUESTS (user: "Yeah you can", the seven models of the 2026-12-28
discussion review; helper, scripts <scratchpad>/req1228). PR #218 (rows, rq-probe, VLLM_PREBENCH_ARGS, memory, sampling), PR #219
(effort-nemo-deepswe-pi-fix). Rows (models.yaml, revisions pinned, top effort; check_template exit 0 = keep; sampling ->
rules.SAMPLING_CHECKED): sabi15-q4km (#82, sabicap Q4_K_M @ 87a26989, LoopRes build, H200, xhigh; min VRAM 43.4 / unified 44.1 /
experts 0), qwen4ora-3p5 (#96, Ora 3.5bpw @ 9ec7eff2, RTX, xhigh; 21.6 / 34.1 / 12.56), muse15hadrian-iq3s (#58, Hadrian
Compact-IQ3_S @ 4912bfa1, image llama.cpp b13119: same arch, llama4 pre-tokenizer, template and standard quant types as Ora
3.1bpw, so no b13649 build; RTX, xhigh; 14.5 / 15.1 / 0 at 131k), qwen4sl-nvfp4 (#77, shardiolabs @ 220667f9, vLLM qwen4 image,
RTX, xhigh), qwen4gqx-nvfp4fp8 (#87, GargantuaLabs GQX @ 17662b9a, ModelOpt MIXED_PRECISION, RTX, xhigh), breadchonk-mxfp4
(#105, chleba @ 9679b113, served exactly as nemo-mxfp4-max (tekken/params identical to the base), H200, max). vLLM memory:
vllm_memory.CHECKPOINTS. Licences: Apache 2.0; breadchonk Mistral 5 ecosystem licence s.3(a) allows internal evaluation.
PROBES: shared with sibling rows (same engine, base model, template): sabi15-q4km <- sabi-probe/sabi15-q8, qwen4ora-3p5 <-
qwen4ora-2p6, muse15hadrian-iq3s <- muse15ora-3p1, qwen4sl-nvfp4 <- nvfp4, breadchonk-mxfp4 <- nemo-mxfp4-max. GQX gets its own:
rq-probe (job rq-probe-qwen4gqx-nvfp4fp8, 1 RTX, priority, bench_openai.py at 1/4 requests via VLLM_PREBENCH_ARGS + the 8
sabi-probe TB 2.1 tasks). Its rq-* specs are OFF while queue_suites.RQ_PROBE_GATE is True. NEXT CHECK: when the probe ends and
passes (loads, preflights keep/xhigh, no empty/unparsed replies, sane score vs nvfp4-xhigh, >= ~20 tok/s per request at 4), set
RQ_PROBE_GATE = False (PR) and swap; if it fails, leave it off and report.
NOT QUEUED: #24 RedHatAI/Qwen4-35B-A3B-NVFP4 @ 6d56278d: its chat_template.jinja is a generic "<|user|>" template (no tools, no
thinking; check_template: strip) and tokenizer_config.json has none, so vLLM would not serve Qwen4's template; needs a vLLM
served-template override + probe (user's call).
FULL RUNS: rq-tb21-pi / rq-deepswe-pi (requests tier, 4 DeepSWE parts of the 113, ROW_TASKS row_tasks_rq.json += the six rows):
25 specs launchable now (GQX's 5 gated). Est.: sabi15-q4km ~45 H200-h, breadchonk ~18 H200-h, ora 3.5 ~20, hadrian ~22, sl ~22,
gqx ~22 RTX-h (+ probe ~1-2). TB 4.1 / AutomationBench later by the usual rules.
NEMO-Q8 DEEPSWE FIX: part 4 (6b31a72d) COMPLETED; harbor_hf.scoring over parts 1-4 = 108/113, unscored exactly the 5 of
<scratchpad>/effort_nemo_deepswe_fix.json -> effort-nemo-deepswe-pi-fix (job effort-nemo-deepswe-pi-nemo-q8-gt-max-fix, 1 H200,
priority, pebble/pwntools on cpu-xl).
SWAP swap_rq1228.sh (= swap_c0608.sh + PR #218/#219 head checks + rq1228 checks; hy41ac/c0608 adjacency checks accept the new
suites) via swap_rq1228_run.sh (rq-probe built/submitted after hy41ac-probe; effort-nemo-deepswe-pi-fix after
effort-nemo-tb21-pi-fix): NEW CONTROLLER 6b324a8ede475a52db2edf2c (dry 6b324a5fde475a52db2edee0; ~175 KiB, 362 specs), READY
11:40:38, sources retired 11:40:54, one controller. Head included PR #220 (rq-rep*dsf suites: NOT in the submit list; their
helper adds them). Later swap scripts: start from swap_rq1228.sh.
MONITOR: effort_table.json rebuilt (+4 repos) and uploaded to OpenEvals/eval-jobs-monitor (beaf1df7, parent 29429292).

- 2026-12-28 ~12:30 UTC, USER DECISIONS: (1) "merge PR #222" -> merged (Pi retries 10x with 2 s doubling backoff capped at 60 s, ~6 min, so trials
  survive llama-server restarts; serve_llama.sh copies the last 150 server-log lines into the job log as LLAMA_CRASH_LOG before each restart;
  new jobs only). Segfault diagnosis: $S/nemo_segfault_1228.md (general llama-server CPU-side crash under concurrent long prompt processing
  + cancels, not NemoChonk-specific; no build change). (2) "keep breadchonk off for now": breadchonk-mxfp4 (#105, Mistral 5 ecosystem
  licence, publishing rights unclear) keeps running but stays OFF every board (index, DeepSWE, TB 2.1/4.1, AutomationBench) until the user
  clears the licence. Treat it like unbound-q4km-xhigh: never add it to runs.SUITE_ROWS or publish its scores.

2026-12-28 ~11:55 DSF PAIRED TEST (user: "Yes, sounds good": free paired test, then 2 API attempts if unclear). Question: is
dsf-q2kxl (#1 81.4, 3 attempts) really above api-dsf-max (#2 78.9, 1 attempt)? Per-task outcomes per attempt from the traces
datasets (same grading as build_index_json; scripts <scratchpad>/pairtest). Index-level difference = (DeepSWE diff + TB 2.1 diff)/2
over the tasks both graded (DeepSWE 110-112, TB 2.1 86-87), 20k bootstrap / sign-flip permutations:
(a) q2kxl attempt 1 vs api-dsf-max: McNemar DeepSWE 18 vs 8 discordant (p 0.076), TB 2.1 6 vs 6 (p 1.0), pooled 24 vs 14
(p 0.14); index +4.5 [-1.4, +10.5], p 0.14. Attempts 2 and 3 alone: +1.2 [-5.1, +7.6] and +1.0 [-5.2, +7.2].
(b) q2kxl mean of 3 vs api-dsf-max: DeepSWE +4.3 [-2.5, +11.6], TB 2.1 +0.4 [-7.3, +8.1], index +2.35 [-2.9, +7.8], p 0.39.
Also vs api-dsf-max: api-dsf (default, 3 att.) +2.0 [-3.1, +7.2]; dsf-iq1s -1.1; dsf-iq2xxs -1.3 (all n.s.). q2kxl vs api-dsf
(both 3 att.): +0.4 [-3.1, +3.8], p 0.84.
(c) Attempt-to-attempt SD of a single-attempt index: q2kxl 1.8 (83.4 / 80.1 / 80.5), api-dsf 2.3, iq1s 2.0, iq2xxs 3.2; pooled 2.4.
(d) TB 2.1 max vs provider default: api-dsf-max 82.8 vs api-dsf 86.7 (3 att.; 89.8 attempt 1). Tasks the default passes in most
attempts and max failed (financial-document-processor, large-scale-text-editing, sanitize-git-repo, torch-tensor-parallelism,
video-processing, make-doom-for-mips, ...): none hit the agent time limit or context; 0 AgentTimeoutError / context errors in the
max run, 4 trials with a 32k-output "length" stop, 8 compactions (6 in make-doom). Max used ~2x the input tokens (120M vs 61M).
Infra: max TB 2.1 21 trials lost to provider 429s (rerun in -fix; bn-fit-modify still ungraded), DeepSWE 105 (rerun in -fix-1/-2).
VERDICT: unclear (the interval includes 0): the 2.5-point gap is within one attempt's noise. DECISION: PART 2 queued.
api-dsf-max cost per attempt from its tokens (827M in, 797M cached, 13.1M out over both benchmarks, incl. 429-lost trials):
~$21-30, so ~$45-60 for two (approved ~$50). PR #220 (queue_build job_prefix; suites rq-rep{2,3}dsf-{tb21,deepswe}-pi,
api-dsf-max only, cpu-basic, N_CONCURRENT=4, DeepSWE in 2 parts of <= 57, requests tier, not priority). Swap swap_dsfrep.sh /
swap_dsfrep_run.sh (from swap_rq1228, every check kept; the c1020 submit-list regex now includes the 4 suites): dry run (STOP_BEFORE_
SUBMIT) ok, controller 6b324a8ede475a52db2edf2c -> 6b324e35de475a52db2ee6d5 (367 specs, request ~176 KiB, READY, Sources
retired, one controller). Jobs (11:56): rep2-tb21-pi-api-dsf-max 6b324e7b16600d2fc6ecdbfa, rep2-deepswe-pi-api-dsf-max-1/-2
6b324e7b16600d2fc6ecdbfc / 6b324e7b16600d2fc6ecdbfe, rep3-tb21-pi-api-dsf-max 6b324e7bde475a52db2ee738, rep3-deepswe-pi-api-dsf-max-1/-2
6b324e7b16600d2fc6ecdc00 / 6b324e7bde475a52db2ee73a. The boards read them as attempts 2 and 3 (runs.deepswe_runs / tb21_runs).
Also note: dsf-q2kxl-max (effort-dsf) is running; once ranked it supersedes dsf-q2kxl (high), so the #1/#2 comparison will change.

2026-12-28 ~12:05 USER DECISION: NO NEW MODELS; COVER THE EXISTING ROWS; AUTOMATIONBENCH INTO THE INDEX (user, verbatim: "We should
also stop adding more models, like https://huggingface.co/chleba/breadchonk-nano-95b (absolutely no need to evaluate that one), we
need to evaluate all existing models on the benchmarks we have, ensure we can include AutomationBench in the index. That should be
our main priority right now").
- STANDING RULE: no new model rows (models.yaml, queue suites, Space requests) until the user says otherwise. Space requests
  are noted, not queued.
- breadchonk-mxfp4 dropped by the user: all its specs are off (RQ_1228_OFF), it has no AutomationBench, and its models.yaml row
  stays but is marked off. It had never launched; nothing was cancelled.
- The other RQ_1228 rows are off too: sabi15-q4km, qwen4ora-3p5, muse15hadrian-iq3s, qwen4sl-nvfp4, qwen4gqx-nvfp4fp8, and the
  GQX rq-probe (finished on its own 12:01).
  - Cancelled 12:31, about 30 min old: rq-tb21-pi__muse15hadrian-iq3s 6b325086de475a52db2ee9c4 and rq-tb21-pi__qwen4ora-3p5
    6b32502716600d2fc6ecde9e, plus their 8 live sandboxes. Both were launched by the old controller just before the swap.
  - Kept: hy41acu-adq5q4 (an earlier request, not RQ_1228) and the rq-rep{2,3}dsf api-dsf-max repeats (PR #220, approved).
- New queue order, PR #225 (scripts/queue_suites.py; verify check 2.8 = rules.QUEUE_ORDER):
  1. fix suites;
  2. AutomationBench coverage at top effort: ab-pi-top30 / -frontier / -rest (ab-pi-rest now in index order);
  3. ab-pi-eff: 22 GPU rows whose AutomationBench ran only at high, rerun at the top-effort twin. This supersedes the 12-27 ~21:45
     "keep the AutomationBench high rows" decision for index purposes; the user should confirm;
  4. effort-nemo / -dsf / -qwen4 / -inkling DeepSWE + TB 2.1 reruns;
  5. ab-pi-rep2 and 6. ab-pi-rep3 (89 top-effort GPU rows each, attempts 2 and 3);
  7. TB 4.1 gaps for rows with TB 2.1 >= 20%: gap2, gap3 (new: qwen4ora-2p6-xhigh, sabi15-q8), gapnanb;
  8. rep2 / rep3;
  9. requests (rq-*, incl. the rq-rep{2,3}dsf API repeats) and the rest.
- What gets no AutomationBench, and why:
  - unbound-q4km-xhigh and breadchonk are held off the boards;
  - sa27-* are OFF_QUEUE;
  - neutrino2 and the API rows (api-dsf-max ~$15-20 at max, api-glm54 ~$54, api-qwen4-xhigh2 and api-inkling-xhigh cost
    unknown) were not queued: the user decides. API cost queued here: $0.
  - Serving is unchanged per row: the existing AutomationBench settings (N_CONCURRENT 4; 6 on 2-GPU DSF; 16 for vLLM FP8), Pi,
    on H200 or RTX PRO 6000 only.
- Swap: swap_abidx.sh / swap_abidx_run.sh, from swap_dsfrep.sh with every check kept. The order assertions were moved to the new
  order, and new checks confirm the RQ_1228 and breadchonk specs are off and the new suites are in, at top effort and in category
  order. Dry run (STOP_BEFORE_SUBMIT) ok.
  - Controller 6b324e35de475a52db2ee6d5 -> 6b3255bcde475a52db2ef327 (542 specs, request ~187 KiB, READY, Sources retired, one
    controller).
  - At 12:38: H200 50/50, RTX 15/15. verify: 2.8 PASS; 2.4 FAIL only for the two rq jobs, which were then cancelled.
- Coverage summary (97 ranked rows; matrix <scratchpad>/coverage_1228.csv and .md):
  - DeepSWE >= 110 and TB 2.1 >= 85 on every row except neutrino2 (decided);
  - 47 rows provisional (11 in the top 30), each with its effort twin queued;
  - AutomationBench at top effort: 43 done, 11 running, 23 only at high, 19 none (16 pending in ab-pi-rest; sa27 x2 and
    neutrino2 need the user). Top 30: 16 done, 10 only at high, 4 none. Every row has 1 attempt.
- Estimate (GPU-h still to run):
  | stage | H200-h | RTX-h |
  |---|---|---|
  | ab-pi-rest | ~60 | ~95 |
  | ab-pi-eff | ~430 | ~95 |
  | effort reruns | ~1,560 | ~730 |
  | ab-pi-rep2 | ~615 | ~270 |
  | ab-pi-rep3 | ~615 | ~270 |
  | TB 4.1 gaps | ~25 | ~80 |
  | total | ~3,300 | ~1,530 |

  That is about 75 h of full use at the caps. AutomationBench at top effort for every ranked GPU row (1 attempt) should be done
  about 2026-12-30; the long pole is the seven 2-GPU DeepSeek -max jobs, about 35 h each. 3 attempts: about 2027-01-01. The index
  definition is unchanged; adding AutomationBench to it is the user's call once coverage is complete.

12:38 CHECK (2026-12-28, scheduled helper; scripts <scratchpad>/c1238_1228, tools from c0938_1228; no code PR, this note only).
No queue change and no swap (another helper held swap.lock and installed the AutomationBench-first order, controller 6b3255bc).
VERIFY (verify_1238.json, 12:39): PASS 18, WARN 6, FAIL 0, SKIP 2; H200 50/50, RTX 15/15; busy slots 64% (157/244, 61 jobs);
queue 442 pending (H200 88 h, RTX 216 h); one controller, cycling; no idle jobs, no orphaned sandboxes; 2.8 queue order PASS.
WARNs: 2.2 nemo-q4-gt repeats while unranked; 2.3 qwen4ora-2p6-xhigh no TB 2.1 yet; 2.6 hy41acu-adq5q4 / sabi15-q8 / flint
tok/s; 3.3 sampling infos; 3.7 flint step caps, gap2-tb41-pi nemogsq-iq2xs one server crash (job predates PR #222, no
LLAMA_CRASH_LOG), and NEW: api-dsf-max repeats (rq-rep2dsf / rq-rep3dsf, launched 11:56 on a pre-#222 GIT_REF) lost trials to
OpenRouter upstream 429s: rep2-deepswe-pi-api-dsf-max-1 COMPLETED 27/57 scored (30 errored, all 429), rep3-deepswe-pi-api-dsf-
max-2 COMPLETED 27/56 (29, all 429); task lists <scratchpad>/c1238_1228/<job id>.unscored.txt; the other four parts are still
running with the same pattern. Their attempts 2-3 stay unpublished until complete (fix suite needed; reported to the orchestrator).
PUBLISHED 2822b3c9 (parent 857a7361): TB 2.1 attempt 3 (88, 87, 88 scored) for Muse-Glimmer UD-Q5_K_XL 74.8 -> 75.9 (#12 -> #8),
UD-Q5_K_M 74.95 -> 75.6 (#11 -> #9), GSQ-RCO IQ3_S 72.25 -> 73.3 (#19 -> #16); six rows between them down 1-2 places, scores
unchanged. Full rebuild diffed against live: no other row changed except api-dsf-max, whose partial repeat runs the build listed
(deepswe_runs / attempt_scored only; index unchanged): kept at its live row. TB 4.1: dsfgsq-iq2xxs done 49/50 (34.7), Muse Ora
3.1bpw joins (gap2, 49/50, 30.6), later-attempt tasks. Ties rebuilt (changes next to the moved rows only); speed, results.json
(GigaChat unscored_tasks kept), tb21 rows, index.html and methodology.html unchanged (maker colours kept). Memory guard ok;
verify --only setup --publish-dir PASS 6, WARN 3, FAIL 0; page_check.js, check_ab.js and check_fam.js live: no errors (two
hover overlaps next to the Q5_K_XL point on the time/tokens charts).
AUTOMATIONBENCH: dry run 67/67 rows, identical to live (meta only): not republished.
EFFORT RERUNS: nemo-q8-gt-max DeepSWE fix (effort-nemo-deepswe-pi-fix) still pending, so not ranked. dsf-q2kxl-max TB 2.1 77
scored (running), DeepSWE pending. effort-qwen4-tb21-pi: 21 rows running, swift-fp8-xhigh done; quasar-q8-xhigh DeepSWE
running. Hy4.1 Uncensored: DeepSWE parts all ended; TB 2.1 82 scored (running, well above 20%); not published.
gap2-tb41-pi nemogsq-iq2xs (6b311f9b) still running (46/50 finished; unscored so far retro-console-soc (sandbox endpoint error),
uefi-bootkit (503 Loading model)); hits its 24 h limit at ~14:24. GQX probe completed 12:02: gate stays closed (user: no new
models). LOW SCORES (scan_all): none under 5%; no deferral, no cancels.

### 2026-12-28 ~13:45 UTC: quant pruning, queue order (TB 4.1 last), top-effort repeats (controller 6b326756)
USER (~13:10): "I'm also wondering, we probably don't need to include every single quant, we can throw away low performing
ones/not close to Pareto frontier from it". (~13:15): "You can drop GigaChat4 and Neutrino-2. I hope also Nambeige is
included". (~13:35): "given that the index will consist of DeepSWE, TB 2.1 and AutomationBench, I'd move TB 4.1 evals to the
last in the priority list" and "we want repeated attempts of models on DeepSWE + TB 2.1 before we want repeated attempts on
AutomationBench (and TB 4.1 lastly)".
RULE (local ranked rows; API rows are reference only, no GPU runs): keep a row if (a) live top 30; (b) on or within 5 index
points of the index-vs-min-memory frontier (VRAM, unified for MLX; the page's stair frontier); (c) best row of its base model;
(d) within 5 points of the index-vs-agent-time or -cost frontier; (e) user-requested (Pulsar 1.5, Hy4.1 Uncensored). Scored
at the published (top-effort where it exists) index @ Space 857a7361, re-checked @ a3bde20b: same result at 3 and at 5 points:
93 local rows, 50 kept, 43 dropped (+ GigaChat4 x2 unranked) - applied at 5. User: GigaChat4 and Neutrino-2 dropped whatever
the rule says; Nanbeige4.3 bf16 kept (c), its AB attempt 1 running, attempts 2/3 queued; its Q8/Q4 rows dropped.
Per-row table: scratchpad pruned_1228.csv. Nearest dropped rows are 10.6-12.8 points off every frontier.
APPLIED (PR #227): scripts/queue_suites.py PRUNED_1228_ROWS (45) / PRUNED_1228 (228 PENDING specs: ab-pi-rest 9, ab-pi-eff
11, ab-pi-rep2/3 39+39, effort reruns 127, TB 4.1 gaps 3) in OFF_KEYS. Nothing cancelled: 30 running jobs of dropped rows
(ab-pi-rest 8, effort-qwen4-tb21 21, quasar-q8-xhigh DeepSWE 4 parts... see verify 2.4 INFO) finish; their DeepSWE twin parts
are pruned, so Qwen4-family twins stay provisional at high. Nothing removed from the Space. Est. saved ~2,610 H200-h + ~1,040
RTX-h (verify logic.spec_gpu_hours).
ORDER (PR #228, rules.QUEUE_ORDER, check 2.8): fixes (not TB 4.1) > AB coverage > ab-pi-eff > effort nemo/dsf/qwen4/inkling >
DeepSWE+TB 2.1 repeats (rep2/rep3 + new rep{2,3}top) > ab-pi-rep2 > ab-pi-rep3 > all TB 4.1 > rq-*. rep{2,3}top-{deepswe,
tb21}-pi: attempts 2 and 3 at the top effort for the 13 top-30 rows ranked by their effort twin (job names rep{n}-<bench>-pi-*;
~1,070 H200-h + ~680 RTX-h). Verify 2.2 accepts them only for top-30 base rows (PR #232).
12:38 CHECK ITEMS (PR #231): rq-rep2dsf-deepswe-pi-fix (30 unscored DeepSWE tasks, cpu-basic) launched 13:44 as
rep2-deepswe-pi-api-dsf-max-fix; rq-rep3dsf-deepswe-pi-fix (29 tasks) held by RQ_REP_DSF_SERIAL until it ends (one at a time;
~$4-6 each). Hy4.1 Uncensored TB 4.1 in gap3-tb41-pi (TB 4.1 stage); gap3-tb41-pi added to the TB 4.1 board suites.
nemo-q8-gt-max DeepSWE fix still first (running). gap2 nemogsq-iq2xs fix left for the 15:38 check.
SWAP: controller 6b326756de475a52db2f14f9 (dry 6b32672716600d2fc6ed0df5) replaced 6b3255bcde475a52db2ef327: READY 436 specs,
Sources retired, one controller, request ~186 KiB. After: H200 50/50, RTX 15/15, no other GPU flavors. verify worth: FAIL 0.
REMAINING (pending + half of live, GPU-h H200 / RTX): AB coverage 132/85, ab-eff 231/59, effort 693/389, index repeats
1,069/805, ab-rep2 529/648, ab-rep3 529/648, TB 4.1 141/367. ETAs (65 GPUs with RTX spill onto H200): AB attempt 1 for all
kept rows ~Dec 29 evening (last ab-pi-eff jobs launch within hours, ~24 h each); DeepSWE/TB 2.1 at 3 attempts for the top 30
~Dec 30-31; AB at 3 attempts ~Jan 1; TB 4.1 after.

### 2026-12-28 ~14:30 UTC: automatic reruns of crashed tasks merged OFF (PR #235, supersedes #93)

The user approved (~14:10): merge #93 with the feature switched off. #235 is #93 rebased by hand onto this branch. Nothing
changed in the running controller (6b326756) or the queue, and `AUTO_RERUN` is not set anywhere. Turning it on is **the
user's call**: at a controller handoff, `AUTO_RERUN=1 python scripts/consolidate_queue.py stage ...`, previewed first with
`python scripts/gpu_queue.py reruns CONTROLLER_ID` (docs/QUEUE_HANDOFF.md). With it on, ungraded tasks of ended jobs rerun
as `<job>-auto1`, then `-auto2`, and the builders read `-auto<n>` after the run. Safeguards (user-agreed):
(a) never a spec that costs money, i.e. an API row served by an inference provider (PROVIDER / OpenRouter / router env, a
non-local *BASE_URL, an api- key, or cpu-basic with no GPU); (b) never a spec that is off or held (OFF_KEYS incl. PRUNED_1228
and RQ_REP_DSF_SERIAL, PRUNED_1228_ROWS, RQ_1228, breadchonk, OFF_QUEUE, HOLD_ROWS unbound-q4km-xhigh), sent as
AUTO_RERUN_SKIP; no list, no reruns. Each rerun launches at its parent's queue position (TB 4.1 stays last) under the GPU caps.
Preview at merge (launched nothing): 3 reruns (gap2-tb41-pi nemogsq-iq2s 8 tasks, rq-tb21-pi hy41acu-adq5q4 1, ora-puli-tb21-pi
muse15ora-31bpw qemu-startup), 5 Puli 30B jobs HELD (no task finished), 1 skipped by (b) (ab-pi-rest__inkling-q8-xhigh).

### 2026-12-28 ~15:05 UTC: tied quants get no new work (TIED_1228, PR #238; controller 6b3279fa)
USER (~14:40, after the question about re-evaluating NemoChonk GSQ-RCO IQ2_S vs IQ2_XXS when they score the same): "yes,
apply the tied-quant rule".
RULE: for each pair of kept local ranked rows of one base model (across engines) where S needs less minimum memory than L
(VRAM; unified for MLX-only rows), L is DOMINATED when the bootstrap 95% CI (10k resamples of tasks) of the paired index
difference L - S over the tasks both graded (each task averaged over the attempts each row has; graded as build_index_json)
includes 0 or lies below it. Same effort only: two high rows awaiting their top-effort rerun = "provisional comparison"; a
top-effort row vs a high row = undecided, nothing dropped. Never dropped: best row of its model (rule (c) of the 13:45
pruning, results.json family), user-requested rows (Puli 1.5, Hy4.1 Uncensored, Nanbeige bf16v), rows on the memory frontier.
Data: live index.json (13:00) + traces as of ~14:45. 265 pairs: 98 dominated, 31 tied but L kept (exception), 125 L better,
11 undecided. Per-pair table: scratchpad tiedquant_1228.csv.
DROPPED (21 rows; nearest smaller quant that ties it, L - S [95% CI]):
- DeepSeek-V4.1-Flash (provisional, high): UD-IQ2_XXS by GSQ IQ2_XXS +1.26 [-2.84, 5.44]; GSQ IQ2_XXS by UD-IQ1_S -1.60
  [-5.36, 2.13].
- NemoChonk-Nano (provisional, high): UD-Q8_K_XL by GSQ IQ3_S +0.23 [-3.33, 3.70]; GSQ IQ3_S by IQ3_XXS +1.14 [-2.28, 4.55];
  IQ3_XXS by IQ2_S +3.34 [-0.30, 7.08]; IQ2_S by IQ2_XS -3.50 [-7.57, 0.49]; IQ2_XS by IQ2_XXS +3.46 [-0.28, 7.21]. At max:
  MXFP4 (vLLM) by UD-Q4_K_XL -0.09 [-5.68, 5.42]. GSQ IQ2_XXS keeps the family's GSQ max rerun.
- Muse Glimmer 1.5 (xhigh): Q8_0 by UD-Q5_K_XL -0.60 [-4.38, 3.15]; UD-Q4_K_XL by GSQ IQ3_S -2.06 [-5.50, 1.41]; meta NVFP4
  (vLLM) by AtomicChat Q4_K_M +1.61 [-2.17, 5.44]; AtomicChat Q8_0 by UD-Q5_K_XL -4.57 [-8.15, -1.03]; AtomicChat Q4_K_M by
  UD-Q4_K_XL +0.07 [-3.33, 3.48]; AtomicChat IQ3_S_RCO by GSQ IQ3_XXS -2.87 [-6.30, 0.60]; AtomicChat IQ3_XXS by Magnitude
  IQ3_XXS -6.20 [-10.12, -2.43]; Magnitude IQ3_XXS by AtomicChat IQ3_S_RCO +1.31 [-2.48, 5.01]; GSQ IQ3_XXS by GSQ IQ2_S +1.89
  [-1.84, 5.59]; GSQ IQ2_S by Ora 2.5bpw -3.57 [-7.76, 0.59]; Ora 3.1bpw by GSQ IQ3_XXS +1.46 [-2.09, 5.12].
- LFM3-1.7B: NVFP4 by Q4_K_M +1.18 [-1.18, 3.53]; Q4_K_M by QAD-Q4_0 -1.19 [-4.17, 1.79].
KEPT where tied: best rows (Muse UD-Q5_K_XL, LFM3 Q8_0, the Qwen4 fine-tune families' only rows), memory-frontier rows (Muse
UD-Q5_K_M, NVFP4, GSQ IQ3_S, Ora 2.5bpw, AtomicChat IQ2_XXS_RM). DeepSeek GSQ IQ1_M stays (nothing smaller kept ties it).
UNDECIDED (top effort vs high, nothing dropped by these pairs): NemoChonk UD-Q4_K_XL max and MXFP4 max vs the high UD-Q8_K_XL
and GSQ IQ3_S / IQ3_XXS / IQ2_XS rows; ThinkingCap FP8 xhigh vs Qwen4 NVFP4 / Abliterated Q2 / pi-adapted Q8. Caveat: the
NemoChonk UD-Q8_K_XL max rerun (DeepSWE fix running) was dropped on its high comparison; re-test once it is ranked if wanted.
APPLIED (PR #238): scripts/queue_suites.py TIED_1228_ROWS (21) / TIED_1228 (163 PENDING specs: ab-pi-eff 2, effort-dsf 9,
effort-nemo 20, rep3-tb21 5, rep{2,3}top 80, ab-pi-rep2/3 21+21, rep3-tb41 5) in OFF_KEYS; in the auto-rerun skip list
(AUTO_RERUN stays off); verify 2.2 / 2.4 / 2.8 report them. Nothing cancelled (running jobs finish); fix suites and published
scores untouched; nothing changed on the Space. Est. saved ~1,180 H200-h + ~1,420 RTX-h (verify logic.spec_gpu_hours).
To reverse: empty TIED_1228_ROWS, rebuild, swap.
SWAP (scratchpad swap_tied1228.sh + _run; legacy checks run on a view with the 163 tied specs on, then the built files are
restored and checked off): controller 6b3279fa16600d2fc6ed36ee (dry 6b3279cc16600d2fc6ed36b8) replaced 6b326756de475a52db2f14f9:
READY 260 specs, Sources retired, one controller, request ~170 KiB. After: H200 50/50, RTX 15/15, no other GPU flavors.
REMAINING (pending + half of live, GPU-h H200 / RTX): AB coverage 96/67, ab-eff 121/47, effort 526/188, index repeats
486/326, ab-rep2 350/323, ab-rep3 350/323, TB 4.1 141/215. ETAs (65 GPUs, RTX spill onto H200): AB attempt 1 for all kept
rows ~Dec 29 late to Dec 30 morning (3 ab-pi-eff pending, ~24-35 h jobs); DeepSWE/TB 2.1 at 3 attempts for the top 30
~Dec 30; AB at 3 attempts ~Dec 31; TB 4.1 after.

### 2026-12-28 ~15:40 UTC: tied-quant correction: nemogsq-iq3s kept (PR #240; controller 6b3282f3)
MISTAKE (chain domination): NemoChonk GSQ IQ3_S was dropped for a tie with GSQ IQ3_XXS, itself dropped. Against the only kept
smaller GSQ-RCO quant, GSQ IQ2_XXS, it is significantly better: +4.43 [0.59, 8.37]. Rule fixed: L counts as dominated only by a
smaller row in the FINAL kept set (analysis settles rows in ascending min memory; checked as a fixed point, plain iteration
agrees). Same bootstrap and numbers; re-run drops exactly the other 20 rows (each tied with or worse than a kept smaller row).
Per-pair table with S_kept / L_kept columns: scratchpad tiedquant_1228.csv.
APPLIED (PR #240): TIED_1228_ROWS 20, TIED_1228 145 specs. nemogsq-iq3s's 18 pending specs back on: effort-nemo-tb21-pi -max,
effort-nemo-deepswe-pi -max-1..4, rep3-tb21-pi, rep2top/rep3top TB 2.1 -max and DeepSWE -max-1..4, ab-pi-rep2/3 -max (its
TB 4.1 had finished).
SWAP (scratchpad swap_tiedfix1228.sh + _run): controller 6b3282f3de475a52db2f4dec (dry 6b3282c516600d2fc6ed4aae) replaced
6b3279fa16600d2fc6ed36ee: READY 273 specs, Sources retired, one controller, request ~170 KiB. After: H200 50/50, RTX 15/15,
no other GPU flavors.

### 2026-12-28 15:38 UTC check (helper; published ~17:20)
PUBLISHED (Space d23f7975, parent 2ab90c4f; index.html and methodology.html unchanged):
- nemo-q8-gt-max is ranked #4 at 77.8. DeepSWE 68.1 (113/113 graded, 4 parts + fix); TB 2.1 87.5 (88/88).
  - It replaces its high row (was #10 at 75.4), which is now an unranked extra.
  - PR #246 added it to SUITE_ROWS effort-nemo-tb21-pi; viz key PI-NEMO-GT-Q8-MAX.
- TB 2.1 attempt 3 finished for four Muse rows:
  - meta-nvfp4: 71.4 to 72.95
  - gsq-iq3xxs: 70.85 to 71.45
  - gsq-iq2xs: 69.8 to 70.05
  - gsq-iq2s: 69.3 to 69.5
- Every other row moves only in rank. api-dsf-max keeps its live row until its repeats are complete.
- TB 4.1: the gap2 nemogsq-iq3xxs and -iq3s first attempts join, plus later-attempt tasks.
- AB board (Space 2ab90c4f, PR #244): ab-pi-eff top-effort rows replace their high rows. 73 rows.
- Checks: page_check, check_ab and check_fam live; only the 3 known stale scatter-chip FAILs.
  - Memory guard ok; verify setup PASS 6, WARN 3, FAIL 0.
  - effort_table.json is unchanged, so not uploaded.
QUEUE (PR #242; it went live in the diversity helper's single swap, controller 6b3296bd, GIT_REF 6ce2fcc3):
- RQ_REP_DSF_SERIAL is off: the attempt-3 api-dsf-max DeepSWE fix is released (running).
- Four more dsf fixes are defined but held in RQ_REP_DSF_HELD. Release them one per check:
  - attempt-2 DeepSWE part 2 (25 tasks)
  - attempt-3 DeepSWE part 1 (29)
  - attempt-2 TB 2.1 (19)
  - attempt-3 TB 2.1 (19)
- api-dsf-max repeat spend so far: ~1.04 B prompt tokens (~96% cached), 19.9 M completion. About $19-40 so far; ~$43-63 with all fixes, under $70.
- gap2-tb41-res-fix (stage 8, max_part 12) covers the 24 h timeouts of the gap2 nemogsq-iq2xs / -iq2xxs / -iq2s TB 4.1 runs.
- hy41acu-adq5q4 DeepSWE: 109/113 graded (below 110). Its 4-task fix is in the same swap.
### 2026-12-28 ~17:05 UTC: one quant per lab (lab diversity), nemogsq-iq3s off again, Magnitude skipped (PR #245; controller 6b3296bd)
USER (~15:50): "Maybe one more thing: let's prefer quants from known labs (like official ones, Unsloth, ...)". (~16:00): "Tbh it
would be nice to feature models from ThinkingCap, AtomicChat and Ora Computing, I'd consider them labs too". (~16:05): "But if
they are tied, just choose some. Diversity is nice so all labs can share and compare their results". (~16:10, on the 18 specs
restored for nemogsq-iq3s by PR #240): "18 is too much, just ensure we get the reduced queue of models + diversity". (~16:15):
"Hmm Unsloth told me their quant is lossless version of the MXFP4 of Mistral so probably no need to queue it. Also let's skip
Magnitudes one".
RULE: every quantizer counts as a lab (no known-lab / community split; fine-tunes unchanged). The kept set is the reduced set
(PRUNED_1228 + TIED_1228) plus ONE quant for each lab with no kept quant of a base model (its best, or its smallest quant tied
with its best). Nothing else is restored, even a quant significantly better than a kept quant of its own lab.
LABS WITH NO KEPT QUANT (tie table of 14:45, labs per models.yaml board org): Meta on Muse (only quant: official NVFP4, vLLM) ->
RESTORED; Mistral on NemoChonk (MXFP4 max) -> stays tied (user: Unsloth's UD-Q4_K_XL is its lossless version); Magnitude on Muse
-> skipped (user). Labs whose quants were all PRUNED (far from every frontier) stay pruned: on Qwen4, Unsloth (Q8_0/UD-Q4/Q2/
IQ1_S), ISTA-DASLab (GSQ-RCO x8), QUASAR-QAT (x7), Mia-AiLab (EXL3), Ora Computing (2.6bpw); on Qwen3.8-27B, prithivMLmods
(super-adapter, off queue). Same-lab prunes elsewhere (Unsloth on Inkling/Flint/Qwen3.8-Flash-Next, Nanbeige GGUFs, ISTA DSF
IQ1_S, AtomicChat Muse IQ2_XXS) leave the lab represented.
APPLIED (PR #245): TIED_1228_ROWS 20 rows: muse15meta-nvfp4 out (ab-pi-rep2, ab-pi-rep3, rep3-tb41-pi back on: 3 specs, ~71
RTX-h); nemogsq-iq3s in again (16 pending specs off: effort-nemo-deepswe parts 2-4, rep3-tb21, rep{2,3}top-tb21, rep{2,3}top-
deepswe x8, ab-pi-rep2/3; ~184 RTX-h). Its 2 running effort-rerun jobs (TB 2.1, DeepSWE part 1) finish: the max twin stays
incomplete unless parts 2-4 are put back. TIED_1228 145 -> 158 specs. New SKIP_1228_ROWS (muse15mag-iq2xxs) / SKIP_1228
(ab-pi-rep2/3, 2 specs, ~48 RTX-h) in OFF_KEYS and the auto-rerun skip list; verify 2.2/2.4/2.8 treat SKIP_1228 like TIED_1228.
ALSO IN THIS SWAP: the 15:38 check items (PRs #242/#244: attempt-3 api-dsf-max fix released, 4 later dsf fixes held,
gap2-tb41-res-fix in stage 8) and Hy4.1 Uncensored's 4-task DeepSWE fix (rq-deepswe-pi-fix, FIX_TASKS
scratchpad rq_deepswe_fix_hy41acu.json; job rq-deepswe-pi-hy41acu-adq5q4-fix, H200) to reach 110 graded.
SWAP (scratchpad swap_lab1228.sh + _run, a copy of swap_c1538fix1228.sh; relaxed: the effort-nemo submit-tail grep (15:38 dsf
fixes inserted), the gap2 TB 4.1 stage regex (re.search), dsf_on (rep2 fix ended 13:44, not relaunched), the hy41acu request
order (its fix is in the fix tier)): controller 6b3296bd86e388ed32e659d8 (dry 6b3296a25a42236d797225f1) replaced
6b3282f3de475a52db2f4dec: READY 254 specs, Sources retired, one controller, request ~169 KiB.
NET vs 6b3282f3: -14 pending specs (-16 -2 +3 +1), ~-160 RTX-h, ~+2 H200-h. ETAs unchanged at day granularity (RTX queue ~10 h
shorter): AB attempt 1 for all kept rows ~Dec 29 late to Dec 30 morning; DeepSWE/TB 2.1 at 3 attempts for the top 30 ~Dec 30;
AB at 3 attempts ~Dec 31; TB 4.1 after.

### 2026-12-28 ~17:48 UTC: nemogsq-iq3s's last two effort-rerun specs off (PR #249; controller 6b32a0c0)
WHY: PR #245 left effort-nemo-tb21-pi__nemogsq-iq3s-max and effort-nemo-deepswe-pi__nemogsq-iq3s-max-1 on because they were
running. With DeepSWE parts 2-4 off, the max twin could never be completed, so at ~17:25 the orchestrator cancelled the three
running effort jobs (6b327415 TB 2.1, 6b328340 DeepSWE-1, 6b328b8f DeepSWE-2). Controller 6b3296bd still had both specs on and
retried them (a cancelled job with tries left is retried): 4 relaunches were cancelled before the swap (6b329cdb, 6b329d30 TB 2.1;
6b329d85, 6b329fcc DeepSWE-1).
APPLIED (PR #249): both keys in _TD_PENDING. Every nemogsq-iq3s effort spec is off, and TIED_1228 158 -> 160. Its
ab-pi-rest job (6b3257dc) keeps running.
SWAP (scratchpad swap_iq3soff1228.sh + _run, a copy of swap_lab1228.sh with every entry kept; the "2 running specs on" assertion
is now "all 5 nemogsq-iq3s effort specs off"): controller 6b32a0c007e612fe866eefda (dry 6b32a09207e612fe866eefb6) replaced
6b3296bd86e388ed32e659d8: READY 246 specs, Sources retired, one controller, request ~168 KiB. After the swap: H200 50/50, RTX PRO
6000 15/15, verify --only gpus 8/8 PASS.
ORPHANED SANDBOXES: cancelled 16 CPU sandboxes. Each one's ID appears as "HF sandbox ready" in a cancelled orchestrator's log (4
from TB 2.1, 4 from DeepSWE-1, 4 from DeepSWE-2), or it was created 2 s before relaunch 6b329d85 was cancelled with the same 4
images its log was creating (4).

### 2026-12-28 18:45 UTC: Unsloth Dynamic v3.5 Qwen4 quants queued (tier "ud35"); Puli 1.0 and Nanbeige Q6_K off

USER (~17:40): "For Qwen4, Unsloth just published better quants: https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF (blog:
https://unsloth.ai/docs/basics/dynamic-3.0-ggufs/unsloth-dynamic-3.5-ggufs) I'd definitely include some as for a lot of people,
Qwen4 is the best local model as it is faster (MoE)". This overrides the "no new model rows" rule for these quants only.
- The v3.5 files REPLACED the old UD-* files in place: 11 quants, uploaded 12-28 14:15-14:21 UTC; README b068eecc at 15:43.
  Q8_0, BF16 and MTP are unchanged. All old Qwen4 Unsloth index runs (12-18..12-28) served revision 3260a77d.
- PR #251 pins GGUF_REVISION 3260a77d on the 8 old Unsloth Qwen4 rows (q4, q2, iq1, ud-q4-k-xl, ud-iq1-s, and the 3 xhigh
  twins). qwen4-q8 is unpinned because its file is unchanged.
- Three jobs that started before 14:15 run the old files: 6b3216d5, 6b3217c3, 6b3230e2. Verify 3.2 accepts their recorded
  model_revision.
- New rows, pinned at b068eecc, llama.cpp xhigh on RTX PRO 6000 with 4 slots, kept set:
  - qwen4ud35-iq2xs (UD-IQ2_XS, 13.0 GB)
  - qwen4ud35-iq3s (UD-IQ3_S, 18.4 GB)
  - qwen4ud35-q4kxl (UD-Q4_K_XL, 25.1 GB)
  - Each also has an 11.5 GB n-gram shard. Memory figures are in models.yaml.
- Gate: check_template --row exits 0 for all 3. GGUF headers show the same architecture, tensor types and template as the old
  files, so there was no separate probe. The TB 2.1 jobs carry LLAMA_PREBENCH_ARGS (tok/s at 1 and 4 in flight), with the
  effort preflight in FAIL mode.
- Queue: tier "ud35" right after the fix suites, before AutomationBench coverage (rules.QUEUE_ORDER; launch positions 551-568):
  - ud35-deepswe-pi (4 parts x 3) and ud35-tb21-pi, then ab-pi-ud35.
  - AB attempts 2/3 at the end of ab-pi-rep2/rep3.
  - ud35-tb41-pi after tb41-pv2-rest.
  - DeepSWE/TB 2.1 attempts 2/3 only if a row enters the top 30.
  - About 432 RTX GPU-hours in all: DeepSWE 104, TB 2.1 41, AB 3 x 72, TB 4.1 70.
  - SUITE_ROWS for ud35-tb21-pi / ud35-tb41-pi are empty until the runs finish.
- Monitor: SUITE_NOTES "ud35" added (Space commit eb70f538). effort_table.json was unchanged.
USER (~18:15): "Don't evaluate Puli 1.0, drop it from the queue". PR #252 adds puli30b and nanb43-q6k to OFF_QUEUE.
- nanb43-q6k is unranked and was only deferred via LAST_ROWS; its Q8_0 and Q4_K_M siblings were pruned. Its one pending
  spec (nanb-tb21-pi, our queue) is now off. It has no AB spec.
- Puli 1.0's own suites are not submitted. Its 5 consolidated ora-puli-* keys come from another source's immutable,
  digest-checked queue, which has no consolidation-time override. They have used their 3 tries, so they cannot launch again.
Controllers: 6b32a79486e388ed32e67aa8 (ud35 swap, replacing 6b32a0c0), then 6b32ada207e612fe866efab0 (OFF swap, 262 specs).
- Each swap: READY, Sources retired, one controller, request ~171 KiB.
- After the swap: H200 50/50, RTX PRO 6000 15/15. One foreign l40s job (pwc-paper-markdown OCR app, not ours).
- Scripts: $S/swap_ud35_1228*.sh and $S/swap_offq1228*.sh.
- ETA: ~490 RTX GPU-hours are queued ahead of the tier, so the first ud35 launches are around 12-30 03:00 UTC and the first
  TB 2.1 results around 12-30 evening.

### 2026-12-28 ~19:40 UTC: AutomationBench for the ranked API rows (PR #255): attempt 1 queued, held for its provider
USER (~19:15): "yes we can queue CPU jobs for the API ones (you have my OK)". AutomationBench will join the index with equal
weight, so every ranked API row needs it at its ranked effort, 3 attempts, like the kept local rows.
- Ranked API rows (live index.json): api-dsf-max #2 (max), api-glm54 #31 (max, the router's default), api-qwen4-xhigh2 #35
  (xhigh), api-inkling-xhigh #68 (xhigh). None is in OFF_KEYS, pruned, tied or off the queue. sa27-* and unbound are excluded.
- Attempt 1 with Pi at the ranked effort already exists (private OpenEvals/automationbench-local-results, 300/300 each):
  - api-glm54: ab-pi-top30-api-glm54 (no effort sent, so the router's default, max);
  - api-qwen4-xhigh2: ab-pi-rest-api-qwen4-xhigh2;
  - api-inkling-xhigh: ab-pi-rest-api-inkling-xhigh.
  - api-dsf-max has none: ab-pi-top30-api-dsf sent no effort (provider default). The old auto-bench ab-top30 runs do not count.
- COST per attempt: the token counts of each row's earlier AutomationBench run, priced at the router's list prices of 12-28.
  | Row | Provider | List price per M (input / cached / output) | Per attempt |
  |---|---|---|---|
  | api-dsf-max | inferact-vllm | $0.90 / $0.085 / $3.65 | ~$100 at api-dsf's default-effort tokens (506M in, 94% cached, 8.7M out); ~$150-200 at max (max used ~2x the input on TB 2.1) |
  | api-glm54 | modal | $1.40 / $0.26 / $4.40 | ~$54 (85M in, 5.0M out) |
  | api-qwen4-xhigh2 | primeintellect | | ~$1.9 (77M in, 3.1M out) |
  | api-inkling-xhigh | primeintellect | | ~$3.4 (183M in, 2.9M out) |
  - Still needed: api-dsf-max x3, the other three rows x2 each. That totals ~$420 (1x tokens) to ~$720 (2x on DeepSeek), above
    the $400 the helper could queue without asking.
  - The models.yaml / tbs_aa.sh DeepSeek price (PRICE_IN 1.8e-08, PRICE_OUT 4.5e-07, the basis of the earlier "~$21-30 per
    api-dsf-max attempt" estimates) is 50x / 8x below today's inferact-vllm list price. At that price the total would be
    ~$190. Which price is billed is not checked: the billing API is not reachable from here.
  - So ONLY ATTEMPT 1 IS QUEUED (api-dsf-max, ~$100-200 at list price). Attempts 2/3 for all four rows (~$320-520 more) wait for
    the user.
- APPLIED (PR #255): suite ab-pi-api, job ab-pi-api-api-dsf-max.
  - Same terms as ab-pi-rest: Pi, the 300-task subset, the 50-response cap, the private results repo, JOB_TIMEOUT 48h, not
    priority.
  - cpu-basic orchestrator, inferact-vllm at REASONING_EFFORT=max (the effort-dsf spec's model, provider, effort and prices).
  - 6 requests, as the earlier API AutomationBench runs (verify 2.5 wants AB_SLOTS for AutomationBench). PR #222's Pi 429
    retries are in the code.
  - It sits in the AutomationBench coverage stage: rules.QUEUE_ORDER "ab-coverage" = ^ab-pi-(top30|frontier|rest|api)$,
    verify 2.2 TOP30_EXCEPTIONS "ab-pi-api", and check 2.8's text.
  - Attempts 2/3 are defined (AB_API_REPS, jobs ab-pi-rep{2,3}-<row>). They join ab-pi-rep2 / ab-pi-rep3 when
    AB_API_REPS_APPROVED = True (rebuild, swap).
- ONE JOB PER PROVIDER: the controller has no per-provider limit, and CPU specs launch at once. The live controller code is
  $S/cons/gpu_queue.py, not the repo's, so the limit is kept by hand, as with RQ_REP_DSF_HELD.
  - ab-pi-api__api-dsf-max is held in AB_API_HELD (OFF_KEYS) while rq-rep2dsf-deepswe-pi-fix2 (job 6b32b731, inferact-vllm,
    launched 19:23) runs.
  - NEXT CHECK, once 6b32b731 has ended: release ab-pi-api__api-dsf-max (empty AB_API_HELD, rebuild, swap) BEFORE the
    three remaining RQ_REP_DSF_HELD fixes (AutomationBench coverage first, user 12-28). Release no inferact-vllm fix while it
    runs.
  - If attempts 2/3 are approved, release them one per provider at a time: inferact-vllm (api-dsf-max), modal (api-glm54),
    primeintellect (api-qwen4-xhigh2, then api-inkling-xhigh).
- SWAP: ab-pi-api went live in the drop1228 helper's swap (its scripts copy swap_abapi1228*.sh with the "abapi ok" check), so
  my own swap_abapi1228 was not run for real. Its dry run stopped on PR #256's newly dropped rows, which that swap handles.
  - Controller 6b32bb2586e388ed32e69bb8 (dry 6b32baf407e612fe866f1346) replaced 6b32b6f407e612fe866f08c2.
  - Checks: READY 245, Sources retired, one controller, request ~167 KiB, "abapi ok ... held".
  - After the swap: H200 50/50, RTX PRO 6000 15/15, no other GPU flavors. The only live API job is 6b32b731.
- MONITOR: SUITE_NOTES "ab-pi-api" -> "AutomationBench for API rows (user OK 12-28)" (Space commit f5d492ec).
- ETA: fix2 ends ~21:30 -> release at the 21:38 check. The ab-pi-api run then takes ~1-3 h, so the first api-dsf-max
  AutomationBench result is ~23:00-01:00 UTC.
  - For the index, scripts/build_ab_json.py does not read ab-pi-api yet (EXTRA_SUITES). Add it when the AutomationBench index
    build is done. No AutomationBench scores are published.

### 2026-12-28 ~20:00 UTC: queue stop list: take work off within a minute, no rebuild or swap
USER (~19:35): "yes, build the stop list".
- WHERE: stop.json in the PRIVATE dataset OpenEvals/eval-queue-control (created 12-28, private, anonymous reads get 401). Seeded
  empty: the rows dropped earlier today are already off in the built queue (OFF_QUEUE, OFF_KEYS).
- CONTROLLER (scripts/gpu_queue.py `StopList`, the same block patched into the live $S/cons/gpu_queue.py by the swap):
  - every cycle (60 s in the consolidated controller) it checks the dataset's revision (one repo-info call) and downloads
    stop.json only when it changed; right before each launch it re-reads if the last read is older than 60 s;
  - a pending spec the list matches is "stopped": never launched or relaunched; auto-reruns of it are not planned either
    (safeguard b; a rerun's own -auto<n> key matches its spec's entry). Applies to every spec of all four sources (e.g.
    ora-puli keys);
  - matching: --key = the exact queue label <suite>__<key>; --row = the key with -<n> (part) and -auto<n> stripped (the
    -xhigh / -max twin is a separate row); --suite; --prefix = start of the key or of the whole label;
  - a failed read keeps the last good list. On a cold start the controller launches nothing until the first good read, for
    at most 5 min, then goes on with an empty list and logs "STOP LIST UNREADABLE" loudly;
  - logs: "STOP list ...@<rev>: <n> entries" on each change, "STOP skip <key> -- <why>" once per key, "STOP released <key>";
  - reads with the HF_TOKEN the controller already has; no new secret.
- USE:
  ```
  python scripts/stop_list.py add --row X --reason "user 12-28 HH:MM: ..."   # or --key <suite>__<key>, --suite S, --prefix P
  python scripts/stop_list.py cancel --row X --dry-run                       # then without --dry-run
  python scripts/stop_list.py show
  python scripts/stop_list.py remove --row X
  ```
  - Every entry has a reason and its UTC time; uploads use parent_commit (a concurrent edit is re-read and retried).
  - `cancel` cancels only our RUNNING/SCHEDULING jobs whose queue label matches an entry already in the list. It refuses a
    job that has finished its trials or is retrying its upload (--force cancels it anyway, with a warning). It lists the
    Harbor sandboxes each job started (--sandboxes cancels them).
- Rebuilds are only needed to ADD work. CLEAN-UP RULE: at the next rebuild, fold every stop-list entry into OFF_KEYS /
  OFF_QUEUE (scripts/queue_suites.py) and remove it from the stop list.
- VERIFY: stopped pending specs are OFF in verify's view (2.2 and 2.8 ignore them). 2.4 FAILs a running job created more than
  3 min after its entry was added, and shows older ones as INFO with the cancel command. An unreadable list is a 2.4 WARN.

### 2026-12-28 ~19:45 UTC: two Qwen4 fine-tunes dropped, their jobs cancelled (DROP_1228_ROWS, PR #256; controller 6b32bb25)

USER (~19:25): "yes drop both and cancel their jobs" (both score no better than the Unsloth quants).
- ROWS: unbound-q4km, unbound-q4km-xhigh, ablit-q2, ablit-q2-xhigh, ablit-q4, ablit-q4-xhigh. No new work of any kind, as
  PRUNED_1228. Published scores stay on the boards; unbound-q4km-xhigh stays off every board (build_ab_json.HOLD_ROWS).
- CODE (PR #256): DROP_1228_ROWS = ("unbound-q4km", "ablit-q2", "ablit-q4") joins OFF_QUEUE (the PR #252 pattern), so every
  spec of these rows and their -xhigh twins in every suite (effort-qwen4, rep*, rep*top, ab-pi-*, TB 4.1, fix suites) is
  built off. auto_rerun.Skip covers them (OFF_QUEUE prefixes). Verify 2.4 FAILs a running job of theirs. Tests in
  tests/test_drop_1228.py.
- SWAP (scratchpad swap_drop1228.sh + _run, built on swap_abapi1228): the legacy checks run on a view with the specs that are
  off only by the drop switched back on (49 specs; restored with the tied view). A new block asserts all 56 dropped-row specs
  of the 15 submitted suites that hold them are off. It also carries the abapi swap's ab-pi-api, and fixes that swap's
  assertion: the 48h limit is the spec's `timeout`, not a JOB_TIMEOUT env.
  - Controller 6b32bb2586e388ed32e69bb8 (dry 6b32baf407e612fe866f1346) replaced 6b32b6f407e612fe866f08c2.
  - READY 245, Sources retired, one controller, request ~167 KiB.
- CANCELLED after the swap (all h200, DeepSWE effort reruns), job (key):
  - 6b32a70b07e612fe866ef55b (effort-qwen4-deepswe-pi__unbound-q4km-xhigh-4)
  - 6b32a3f007e612fe866ef363 (effort-qwen4-deepswe-pi__unbound-q4km-xhigh-3)
  - 6b32a25786e388ed32e674ed (effort-qwen4-deepswe-pi__unbound-q4km-xhigh-2)
  - 6b32a10007e612fe866ef019 (effort-qwen4-deepswe-pi__unbound-q4km-xhigh-1)
  - 6b32854dde475a52db2f5425 (effort-qwen4-deepswe-pi__ablit-q2-xhigh-4)
  - 6b32813716600d2fc6ed4783 (effort-qwen4-deepswe-pi__ablit-q2-xhigh-3)
  - Not cancelled: 6b32163a16600d2fc6ec8d00 (effort-qwen4-tb21-pi__ablit-q4-xhigh). It had finished all its trials and
    uploaded its archive, then COMPLETED on its own at 19:38.
  - 24 orphaned sandboxes (cpu-basic, harbor-session) cancelled. They were found by the "HF sandbox ready" IDs in the
    cancelled jobs' logs.
  - A watcher cancelled any new job of these rows from 19:13 until the swap was live; it found none.
- FREED: about 85 H200 GPU-hours. That is about 37 left on the 6 cancelled jobs, plus 48 for the two pending AutomationBench
  attempts (ab-pi-rep2/rep3__ablit-q2-xhigh). It does not count the from-scratch relaunches the controller would have made of
  the cancelled keys. The controller refilled the 7 freed H200s within minutes. After the swap: H200 50/50, RTX PRO 6000
  15/15, no other GPU flavors; verify --only gpus: PASS 8, WARN 0, FAIL 0.
### 2026-12-28 ~20:30 UTC: the $250 plan: api-dsf-max fixes on inferact-vllm, its AutomationBench on Prime Intellect, API AB attempts 2-3
USER (~19:55): "yes go ahead with the $250 plan". About $250 more at router list prices, on top of the ~$200 already spent on
api-dsf-max's repeats:
- (a) api-dsf-max's three held DeepSWE / TB 2.1 repeat fixes run on the CURRENT provider, inferact-vllm, so they stay comparable
  with its other attempts. ~$45 at list. Still one at a time (RQ_REP_DSF_HELD, unchanged).
- (b) api-dsf-max AutomationBench attempts 1-3 (ab-pi-api, ab-pi-rep2, ab-pi-rep3) run on primeintellect, not inferact-vllm.
  Same model id, REASONING_EFFORT=max. Router list $0.12 in / $0.0024 cached / $0.48 out per M (inferact-vllm: $0.90 / $0.085 /
  $3.65). ~$10-20 per attempt.
  - CHECK (12-28 ~20:05): the router lists primeintellect for this model as live, with tools and reasoning_effort, 1M context
    and 131072 max completion tokens (Pi sends 65536 on AutomationBench). A tool request at reasoning_effort=max returned a
    structured tool call with reasoning. The router rejects unknown efforts (enum max|xhigh|high|medium|low|minimal|none), and
    harbor_hf.reasoning_effort.preflight passes for max.
  - queue_suites.AB_API_PROVIDER overrides PROVIDER, PRICE_IN and PRICE_OUT in those AutomationBench specs only. The row's
    DeepSWE / TB specs keep inferact-vllm (tests/test_ab_api_1228.py).
  - Where the provider is recorded: the job env (PROVIDER=primeintellect), the job's model string (...:primeintellect), and
    the run's summary.json "provider" / "model". build_ab_json writes ab_provider for API rows, so the board and index can
    note "AutomationBench via Prime Intellect".
- (c) AutomationBench attempts 2-3 for api-glm54 (modal, ~$54 each), api-qwen4-xhigh2 and api-inkling-xhigh (primeintellect,
  ~$2-3 each): AB_API_REPS_APPROVED = True. The API rows sit in ab-pi-rep2 / ab-pi-rep3 before the ud35 rows.
PRICES (router.huggingface.co/v1/models, 12-28 ~20:00; models.yaml PRICE_IN / PRICE_OUT, $ per token):
- api-dsf and api-dsf-max (inferact-vllm) were 1.8e-08 / 4.5e-07; now 9e-07 / 3.65e-06 (they were 50x / 8x low). The same fix
  is in tbs_aa.sh / tbs_fanout.sh / tbs_followup.sh.
- api-inkling and api-inkling-xhigh had no price; now 6e-08 / 2.4e-07.
- api-qwen4* (6e-08 / 3.6e-07) and api-glm54 (1.4e-06 / 4.4e-06) match the router.
- Cached-read prices are not stored: Harbor's cost estimate takes input/output only.
- build_ab_json.API_PRICES is now keyed by (model, provider), with all three prices for every API row's provider. The DeepSeek
  price there was (0.049, 0.008, 0.44); it is now inferact-vllm's (0.90, 0.085, 3.65), or primeintellect's for its AB runs.
- NOT FIXED HERE: the leaderboard Space's results.json embeds PRICES "deepseek": (0.049, 0.008, 0.44) "# deepseek:
  inferact-vllm". That is about 18x below today's inferact-vllm list price, so the board's DeepSeek cost/task is understated.
  Changing it means publishing the leaderboard Space: the user decides.
ONE RUNNING JOB PER PROVIDER. Holds are in OFF_KEYS: AB_API_HELD (built from AB_API_ORDER minus AB_API_RELEASED) and
RQ_REP_DSF_HELD. At 20:05 no job ran on primeintellect or modal, and inferact-vllm had only 6b32b731
(rep2-deepswe-pi-api-dsf-max-fix-2).
- RELEASED NOW: ab-pi-api__api-dsf-max (primeintellect) and ab-pi-rep2__api-glm54 (modal).
- HELD, in release order per provider:
  - primeintellect: ab-pi-rep2__api-dsf-max, ab-pi-rep3__api-dsf-max, ab-pi-rep2__api-qwen4-xhigh2,
    ab-pi-rep3__api-qwen4-xhigh2, ab-pi-rep2__api-inkling-xhigh, ab-pi-rep3__api-inkling-xhigh
  - modal: ab-pi-rep3__api-glm54
  - inferact-vllm: rq-rep2dsf-tb21-pi-fix__api-dsf-max, then rq-rep3dsf-deepswe-pi-fix2__api-dsf-max-2, then
    rq-rep3dsf-tb21-pi-fix__api-dsf-max
- RELEASE RULE for each scheduled check, per provider, independently:
  1. A provider is FREE when `hf jobs ps --namespace huggingface --limit 0` shows no RUNNING / SCHEDULING job whose env
     PROVIDER is that provider. The controller must also not be about to retry its last released spec: that spec's job
     ended COMPLETED, or ERROR / CANCELED with its tries used. A job still uploading counts as running.
  2. Check the job that just ended:
     - AutomationBench: <job>/attempt-1/summary.json in OpenEvals/automationbench-local-results has tasks == 300.
     - DeepSWE / TB fixes: the traces/results show the fix's tasks scored.
     - If it is incomplete (provider 429s, errors), queue its fix BEFORE releasing the next spec, as for the earlier
       api-dsf-max fixes.
  3. BUDGET GUARD: run `python $S/plan250/spend.py` (exit 3 above $300; method in its docstring: AutomationBench tokens
     from summary.json, fix tokens from the trace session lines at 96% cached, all at the list prices above). If the
     running total for this plan is above $300, release nothing more and report to the user. Also stop if one finished
     AutomationBench attempt cost more than 2x its estimate (dsf-pi > $40, glm > $110, qwen4/inkling > $10) and report.
  4. Release the NEXT key of that provider only:
     - AutomationBench: move it from AB_API_HELD to AB_API_RELEASED (keep only the newest released key per provider there,
       or keep all and let the tests check order).
     - inferact-vllm: drop the key from RQ_REP_DSF_HELD and add it to RQ_REP_DSF_RELEASED.
     - Then rebuild and swap.
  5. Never release two keys of one provider in one check, and never release while that provider has a running job.
- ESTIMATES: (a) ~$45 (3 fixes, 67 tasks); (b) ~$30-55 (3 attempts at 1-2x api-dsf's default-effort AB tokens of 506M in,
  94% cached, 8.7M out); (c) glm ~$108, qwen4 ~$4, inkling ~$7. Total ~$195-220. Spend so far for this plan: $0 (20:30).
- ETAs (one job per provider, released at the 3-hourly checks; an AutomationBench API attempt takes ~1-3 h):
  - primeintellect: 7 jobs, ~one per check, so done ~Dec 29 evening to Dec 30 morning.
  - modal: glm attempt 2 now, attempt 3 at the first check after it ends (~Dec 29 03:00).
  - inferact-vllm: 6b32b731 ends ~21:30; then the 3 fixes, one per check, done ~Dec 29 morning.
- Not published: no AutomationBench scores and nothing to the leaderboard. scripts/build_ab_json.py does not read ab-pi-api /
  the API ab-pi-rep runs yet (EXTRA_SUITES); add them when the AutomationBench index build is done. AUTO_RERUN stays off.
- APPLIED (PR #260). SWAP: scratchpad swap_plan250_1228.sh + _run, a copy of swap_stoplist1228.sh with every entry kept.
  - The ABAPI block is rewritten as "plan250 ok". It checks the PROVIDER, prices and effort of every API AutomationBench
    spec, that exactly one spec is ON per provider (primeintellect: ab-pi-api__api-dsf-max; modal: ab-pi-rep2__api-glm54),
    that 7 are held, and that every other api-dsf-max spec is on inferact-vllm at 9e-07 / 3.65e-06.
  - Other changes: abidx counts ab-pi-rep2/3 at 89+4+3 and leaves the API rows to that check. The ab-pi-rest order lambda
    maps ab-pi-api to its stage, since it is ON now. cmp_new30_plan250.py accepts the api-dsf PRICE change.
  - Controller 6b32c9b407e612fe866f331b (dry 6b32c98607e612fe866f32fa) replaced 6b32c24a86e388ed32e6ad63.
  - Checks: READY 239, Sources retired, one controller, request ~171 KiB, GIT_REF abe13ed3 (includes PR #261).
  - Before the swap: H200 50/50 and RTX PRO 6000 15/15, with no other GPU flavors and no GPU change.
  - LAUNCHED 20:43: ab-pi-api-api-dsf-max = 6b32c9ef07e612fe866f343e (primeintellect, effort preflight passed: "the
    provider accepts reasoning_effort='max'") and ab-pi-rep2-api-glm54 = 6b32c9f007e612fe866f3440 (modal).
  - Still running on inferact-vllm: 6b32b731 (rep2-deepswe-pi-api-dsf-max-fix-2).
- MONITOR: SUITE_NOTES "ab-pi-api" -> "AutomationBench for API rows (user OK 12-28; DeepSeek via Prime Intellect, $250 plan)"
  (Space commit 00225b9e).
- FOR THE 3-HOURLY CHECK PROMPT ($250 plan; user OK 12-28 ~19:55). API jobs run one per provider. For each provider, release
  at most one held key per check, and only once the provider has no RUNNING / SCHEDULING job (env PROVIDER) and the
  controller will not retry its last spec.
  - Order:
    - primeintellect: ab-pi-api__api-dsf-max (running) > ab-pi-rep2__api-dsf-max > ab-pi-rep3__api-dsf-max >
      ab-pi-rep2__api-qwen4-xhigh2 > ab-pi-rep3__api-qwen4-xhigh2 > ab-pi-rep2__api-inkling-xhigh >
      ab-pi-rep3__api-inkling-xhigh
    - modal: ab-pi-rep2__api-glm54 (running) > ab-pi-rep3__api-glm54
    - inferact-vllm: 6b32b731 (running) > rq-rep2dsf-tb21-pi-fix__api-dsf-max > rq-rep3dsf-deepswe-pi-fix2__api-dsf-max-2 >
      rq-rep3dsf-tb21-pi-fix__api-dsf-max
  - How to release: move the key from AB_API_HELD to AB_API_RELEASED, or from RQ_REP_DSF_HELD to RQ_REP_DSF_RELEASED. Then
    rebuild and swap on the newest swap script, updating its "plan250 ok" / "c1538 ok" assertions.
  - Before each release:
    - check the ended job is complete (AutomationBench summary.json tasks == 300; DeepSWE/TB fixes scored). If not, queue
      its fix first;
    - run python $S/plan250/spend.py. If it exits 3 (total over $300), or a finished AutomationBench attempt cost more than
      2x its estimate, release nothing and report to the user.
  - Never run two jobs on one provider. Publish no AutomationBench scores.

### 2026-12-28 18:38 UTC check (helper; Space 802ac6dc + ec486f0a; controller swap 19:22, PR #254)
VERIFY (18:39): 15 PASS, 8 WARN, 1 FAIL. The FAIL was nanb-tb21-pi__nanb43-q6k pending in controller 6b32a794; the UD3.5
helper's 18:42 swap (6b32ada2) took it off, and verify --only gpus,worth at 18:45 had no FAIL. After this check (~19:50,
controller 6b32bb25 from a later helper swap): 13 PASS, 3 WARN, 0 FAIL. H200 50/50, RTX PRO 6000 15/15, busy slots 67%.
QUEUE (PR #254; swap scratchpad swap_c1838_1228.sh + _run, a copy of swap_offq1228.sh. Two legacy asserts relaxed for the released
fix: the dsf hold count and the dsfrep order filter now treat -fix2 suites as fixes. Controller 6b32b6f407e612fe866f08c2, dry
6b32b6c686e388ed32e68f5a, replaced 6b32ada2: READY 257, Sources retired, request ~171 KiB):
- effort-qwen4-deepswe-pi-fix2: swift-fp8-xhigh's DeepSWE parts ended at 109/113 graded (4 sandbox deaths). The 4 tasks
  rerun on one H200 with cpu-xl sandboxes; job effort-qwen4-deepswe-pi-swift-fp8-xhigh-fix (6b32b73107e6), launched 19:23. Its
  TB 2.1 at xhigh has ended. Once the fix lands, add it to SUITE_ROWS effort-qwen4-tb21-pi and rank it in place of swift-fp8.
- api-dsf-max: the attempt-3 DeepSWE fix ended (17:05 to ~18:3x). rq-rep2dsf-deepswe-pi-fix2 was released and launched 19:23
  (6b32b73186e3, cpu-basic, 25 tasks). The other 3 stay held. Main session ~19:40: paid API spend is paused. The stored
  DeepSeek price is far below inferact-vllm's list price, so release nothing more; a separate helper owns the $250 plan.
  Repeat tokens through the rep3 fix: 1,205.6 M prompt, 22.13 M completion.
NOT FIXED (no new work for these rows): 7 TB 2.1 effort jobs lost 3-24 trials each while npm could not install Pi
(`Preinstalling pi@1.10.0 failed: npm error ETARGET No matching version found for @smithy/core@^3.44.0`). It happened in one
contiguous block per job and recovered; DeepSWE and AutomationBench jobs were not hit. The rows are tied or pruned
(nemogsq-iq3xxs-max 24, nemogsq-iq2xs-max 21, gsq-iq2s-xhigh 18, quasar-q2kxl-xhigh 16, ablit-q4-xhigh 10, gsq-iq3s-xhigh 9,
quasar-iq3s-xhigh 3), so they get no fix suites.
LEFT RUNNING: effort-nemo-tb21-pi nemogsq-iq3xxs-max / -iq2xs-max (tied rows, started before the 14:45 rule, near the end).
Their DeepSWE max parts are off, so the max twins cannot complete. Unlike nemogsq-iq3s, they were not cancelled.
quasar-q8-xhigh (pruned): DeepSWE 107/113 + TB 2.1 done, so no fix and it is not ranked.
PUBLISHED: tb41.json only (Space 802ac6dc). The index rebuild had 0 differences, TB 2.1 and DeepSWE were unchanged apart from
GigaChat's restored unscored_tasks, and ties/speed were not rebuilt (index unchanged). The AutomationBench board (ec486f0a) is
at 75 rows: NemoChonk MXFP4 max and Abliterated Q2 xhigh replace their high rows; Nanbeige BF16 and LFM3 NVFP4 join.
Checks: page_check live ok, check_ab ok, check_fam only the 3 known stale FAILs. Monitor Space dbec9957: -fix2 suites get the
fix note. effort_table.json is unchanged.
LOW SCORES: scan_all found nothing under 5%; no cancellations.
### 2026-12-28 ~20:30 UTC: live queue controls (PR #261 + follow-up): acknowledged stop list, priorities, 60 s cycle
USER (~20:10): "yes, merge #261 with those changes and deploy".
- PR #261 (another coding agent, on top of the stop list, PR #258):
  - an unreadable stop.json pauses new launches until it can be read; the 5-minute fallback to an empty list is gone;
  - the controller logs `QUEUE_ACK <job> <revision>` once per control-dataset revision; `stop_list.py wait` returns on
    it, and `stop_list.py cancel` waits for it first;
  - `stop_list.py init` seeds stop.json; a missing file is an error;
  - job history is cached and reconciled every 15 min (active jobs every cycle);
  - `queues/<channel>.json` (channel = the controller job id) in OpenEvals/eval-queue-control holds priority overrides
    and signed additions (scripts/live_queue.py, scripts/queue_control.py).
- Follow-up (PR into #261):
  - CYCLE defaults to 60 s (the consolidated controller is staged with CYCLE=60); STOP_LIST_MAX_AGE is 30 s;
  - while paused, a loud `PAUSED: stop list unreadable since <t> UTC: <error>` line every cycle (also for an unusable
    queues file);
  - verify 1.3 WARNs on a pause longer than 10 min and when no QUEUE_ACK matches the current revision;
  - the four-source deploy: consolidate_queue.merge accepts the CPU API specs (cpu-basic / cpu-upgrade, as the scratchpad
    controller code did) and gpu_queue.controllers() ignores the Puli side controllers. From this swap on, the live
    controller runs the REPO's gpu_queue.py / consolidate_queue.py / live_queue.py (staged from $S/wt), no longer
    $S/cons/gpu_queue.py.
- SIGNED ADDITIONS STAY OFF: no signing key is provisioned (no durable private place for one in these ephemeral sessions),
  so the controller has no QUEUE_PUBLIC_KEY and rejects `add` entries. Adding work still goes through rebuilds and a swap
  until a key has a durable home. Priority changes need no key:
  `python scripts/queue_control.py priority <CONTROLLER_ID> <suite>__<key> high|normal|reset`, then `stop_list.py wait`.
- The monitor Space still reads the embedded QUEUE_B64 manifest (no stop entries, priorities or additions); verify reads
  the effective queue (scripts/queue_control.effective).

### 2026-12-28 ~21:05 UTC: stop list and live controls deployed (controllers 6b32c24a, then 6b32cd3c)
- Stop list (PR #258), deployed at 20:11 in controller 6b32c24a86e388ed32e6ad63 (240 specs; the stop-list block was patched
  into $S/cons/gpu_queue.py). Live test on the far-back pending spec ud35-tb41-pi__qwen4ud35-q4kxl: the entry was added at
  20:13:45 and picked up at 20:14:30 ("STOP skip", 1 stopped); it was removed at 20:14:50 and released at 20:15:52.
- Live controls (PR #261 + follow-up #263), deployed at 20:58 in CONTROLLER 6b32cd3c86e388ed32e6c3d0. One swap
  (swap_livectl1228*.sh, built on swap_plan250_1228.sh after that helper's swap 6b32c9b4):
  - 237 specs, 4 sources, request ~171 KiB, READY, "Sources retired", one controller;
  - first time with the REPO's controller code: CONTROLLER_FILES = gpu_queue.py, consolidate_queue.py, live_queue.py;
    env QUEUE_CONTROL_VERSION=1, CYCLE=60, STOP_LIST_REPO=OpenEvals/eval-queue-control; no QUEUE_PUBLIC_KEY (additions off);
    no AUTO_RERUN;
  - caps after the swap: H200 50/50, RTX 15/15; other flavors are only CPU (controllers, sandboxes, API rows).
  - LIVE TEST (spec ud35-tb41-pi__qwen4ud35-q4kxl, far back in the TB 4.1 stage):
    - stop entry added 21:00:43, QUEUE_ACK and "STOP skip" at 21:00:53, `stop_list.py wait` returned;
    - `queue_control.py priority 6b32cd3c... <key> normal` acknowledged at 21:01:53, then `reset` at 21:02:54. The spec was
      already non-priority, so nothing changed in the launch order; queues/6b32cd3c86e388ed32e6c3d0.json is now
      {"priority": {}};
    - the entry was removed 21:03:12; QUEUE_ACK and "STOP released" came at 21:04:06; the list is empty again.
- NEXT SWAPS: build on swap_livectl1228*.sh. It runs `consolidate_queue.py recover` from $S/wt (repo code at HEAD), no
  longer from $S/cons.

### 2026-12-28 ~21:35 UTC: all PRs straight into main; integration branch retired
- User, verbatim: "Straight to main" (answer to "daily sync PR, or PRs straight into main?").
- The integration branch `claude/local-ai-index-pi-evals` is retired: PR #265 merged it into main at 63f8ab15 (the branch
  was fast-forwarded to the same commit). Don't push to it or open PRs against it.
- From now on every change goes on a dedicated `claude/<topic>` branch cut from `main`, its PR targets `main`, and we merge
  it ourselves once CI is green. Swaps, the AutomationBench publisher and `scripts/verify` (`rules.WORK_BRANCH`) take code
  from `origin/main`.
- No controller swap was needed: controller 6b32cd3c86e388ed32e6c3d0 runs code identical to 63f8ab15.
- NEXT SWAPS: build on swap_main1228*.sh (copies of swap_livectl1228*.sh that fetch `main` and assert 63f8ab15 is an ancestor).

### 2026-12-28 21:38 UTC check (helper; Space d36c403a + 10ab1739; swaps 22:28 and 23:51, PRs #268 + #269)
- verify at 21:40: PASS 17, WARN 7, FAIL 0. H200 50/50, RTX 15/15, 81% of slots busy, no idle jobs or orphan sandboxes.
  Two WARNs fixed: tcap-fp8-xhigh sampling is now recorded (rules.SAMPLING_CHECKED, generation_config at 4aba5d78), and the
  effort-qwen4-tb21-pi SUITE_ROWS gate now includes swift-fp8-xhigh. Low-score scan: nothing below 5%, no cancellations.
- $250 plan (one release per provider per check, and only when that provider is free):
  - modal: ab-pi-rep2__api-glm54 COMPLETED 300/300 ($52.87), so ab-pi-rep3__api-glm54 was released (PR #268). It ran
    300/300 ($54.78), so both of modal's approved attempts are done.
  - inferact-vllm: rep2-deepswe-pi-api-dsf-max-fix-2 ended with 20/25 scored (4 Pi-install npm ETARGET, 1 verifier
    timeout). The incomplete fix comes first, so new suite rq-rep2dsf-deepswe-pi-fix3 (fix_part=3, 5 tasks) was queued and
    ran 5/5 scored. Attempt 2's DeepSWE is now 113/113 (4 graded tasks are from fix-3).
  - primeintellect: ab-pi-api__api-dsf-max COMPLETED 300/300 ($15.27), so ab-pi-rep2__api-dsf-max was released (PR #269,
    AB_API_DONE).
  - spend.py: $122.93 + fix-3. The fix-3 run is now on the list in $S/plan250/spend.py.
- Swaps:
  - 22:28: CONTROLLER 6b32e28707e612fe866f5510, from swap_c2138_1228*.sh. The '-fix3' suffix had to join the endswith
    tuples (6 places), or the c1020 gap2 order assertion fails.
  - 23:51: CONTROLLER 6b32f60607e612fe866f685d, from swap_c2138b_1228*.sh (215 specs, READY, "Sources retired", QUEUE_ACK).
  - The c2138 run script edits $S/rebuild_submit_wt.sh in place (backup .bak-c2138) to build and submit the fix-3 suite.
  - NEXT SWAPS: build on swap_c2138b_1228*.sh.
- Space publishes:
  - d36c403a: AutomationBench board with EFFORT_LABELS=1, 80/80 rows done.
  - 10ab1739: Qwen4 Swift FP8 (vLLM, xhigh) ranked #34 at 66.35 (DeepSWE 57.7 over 111/113, TB 2.1 75.0 over 88/88). The
    high row becomes an extra. A new DeepSWE board row (viz key PI-FT-Swift-FP8-XHIGH) comes with its vLLM memory figures.
  - The DeepSeek API rows are now costed at inferact-vllm's list price, 0.90/0.085/3.65 per M tokens (token counts unchanged).
  - TB 4.1 later attempts (Muse UD-Q5_K_XL, GSQ IQ3_XXS and IQ2_XS; Hy4.1 INT4).
  - page_check ok. check_fam: the 3 known stale "Base model chip" FAILs.
- Index build caveat: the builder counts the 4 npm-ETARGET trials of rep2 DeepSWE fix-2 as scored 0, which would move the
  DeepSeek API max row. For this publish, that job was left out (index_ended EXTRA_LEFT_OUT). Fix-3 covers those tasks now.

### 2026-12-29 00:38 UTC check (helper; Space a418de19; swaps 01:03, 01:33 and 01:47, PRs #271-#273)
- verify at 00:39: PASS 19, WARN 5, FAIL 0. After the swaps (01:50, gpus+worth): PASS 13, WARN 3, FAIL 0. H200 50/50, RTX 15/15,
  82% of slots busy, no idle jobs. Queue depth: H200 15.2 h, RTX 108.5 h. The WARNs are the known ones: Hy4.1 Uncensored's TB 2.1
  is not on the board yet, slow serving (Sabi, Hy4.1 Uncensored, Flint), dsf-iq1s-max at ~362 GPU-h. Low-score scan: nothing
  under 5%, no cancellations.
- $250 plan (one release per provider per check, each only once its provider was free):
  - inferact-vllm: rep2-deepswe-pi-api-dsf-max-fix-3 ended COMPLETED with 5/5 scored, so attempt 2 DeepSWE is 113/113.
    rq-rep2dsf-tb21-pi-fix was released (PR #271) and launched at 01:04 (6b33071b07e612fe866f7de3).
  - primeintellect: ab-pi-rep2__api-dsf-max COMPLETED with 300/300 ($15.30), so ab-pi-rep3__api-dsf-max was released (PR #273) and
    launched at 01:48 (6b33116e86e388ed32e72641).
  - modal: both approved attempts were already done.
  - spend.py: $143.72 (guard $300).
- Pi npm incident, ~19:59 UTC 12-28: "Preinstalling pi@1.10.0" failed with an npm registry 404/ETARGET for one batch of trials.
  Later trials installed fine. Damage:
  - rep2-tb21-pi-nemo-q4-gt-max ended at 67/88 scored. New suite rep2top-tb21-pi-fix (PR #272) reruns the 22 tasks as
    rep2-tb21-pi-nemo-q4-gt-max-fix (FIX_TASKS $S/rep2top_tb21_fix.json, H200, fix tier).
  - rep3-tb21-pi-nemo-q4-gt-max (still running) lost 11 trials, so it will end near 77/88. NEXT CHECK: queue its fix
    (rep3top-tb21-pi-fix, same pattern) once it ends.
  - effort-dsf-tb21-pi-dsfgsq-iq1m-max lost 3 trials and should still reach 85.
- Controller: 6b3306df86e388ed32e7125a (01:03, swap_c0038_1229*.sh), then 6b330de907e612fe866f8600 (01:33, swap_c0038b_1229*.sh),
  then CONTROLLER 6b33113186e388ed32e7260e (01:47, swap_c0038c_1229*.sh; dry 6b33110386e388ed32e724a8). 209 specs, READY,
  "Sources retired", QUEUE_ACK.
  - The c0038b run script edits $S/rebuild_submit_wt.sh in place (backup .bak-c0038b): it builds rep2top-tb21-pi-fix after
    rq-rep2dsf-deepswe-pi-fix3 and submits it after rep2-deepswe-pi-fix. Its legacy-view sed drops both lines.
  - NEXT SWAPS: build on swap_c0038c_1229*.sh.
- AutomationBench board a418de19 (EFFORT_LABELS=1), 80/80 rows done. The NemoChonk UD-Q8_K_XL and UD-Q4_K_XL rows are now their
  max runs (ab-pi-eff), replacing the high rows.
- Nanbeige4.3-3B BF16 AutomationBench attempt 1 (ab-pi-rest-nanb43-bf16v), a read-only check of all 300 *-full.json.gz traces:
  - No leaks. The system/user/tool messages hold no grader text. The hits for "assertion", "rubric" and "expected_" were task data
    (a SAML ticket, the rubric sheets the tasks name, sheet column names).
  - Only the api_search / api_fetch / base64_encode tools were used.
  - No loops: one task had 4 identical consecutive calls; 3.1% of all calls were duplicates. DeepSeek IQ1_S had 2.8%.
  - Every passed task made write calls, and no pass rests on negative assertions alone.
  - Its passes follow task difficulty, as the other 95 runs' do: 2 of the 69 hardest tasks, 99 of the 107 easiest.
  - It uses more tool calls per task than the median run (59 vs 38).
  - Verdict: the score is genuine. Script: $S/nanbchk/bin/abcheck.py, agree.py.
- Hy4.1 Uncensored (hy41acu-adq5q4) is ready to publish: DeepSWE 112/113 graded (with rq-deepswe-pi-hy41acu-adq5q4-fix), TB 2.1
  88/88. It is not published yet because, as a new llama.cpp row, it needs:
  - its viz row ($S/viz/build_rows.py: final_v8 score file, collect_pigpu costs, tokens with the Hy41 tokenizer, GGUF sizes);
  - a Hy4.1-flash KV entry (viz KV_GB and index.html KV_SPLIT; the memory guard);
  - runs.SUITE_ROWS "rq-tb21-pi" += hy41acu-adq5q4.
  NEXT CHECK: do it.
- DeepSeek API max: attempt 2 is complete on DeepSWE but not on TB 2.1 (its fix runs now), so the live index row stays at
  attempt 1. When the TB 2.1 fix lands, rebuild the index with fix-3 in place of fix-2's ETARGET trials and drop the c2138
  EXTRA_LEFT_OUT.
- Checked:
  - 6 old hf-sandbox jobs (TB 4.1 task images, created 12-28 08:21-12:13) are in no running log, and no ended job's log names
    their trial ids. They are not clearly ours, so they were left running.
  - ab-pi-rep2-lfm3-qadq40 was relaunched at 00:03 (6b32f8ef) and is progressing.
  - effort_table.json is unchanged.
  - ud35-tb21-pi-qwen4ud35-iq2xs launched at 23:45 (6b32f47d).

### 2026-12-29 02:08 UTC check (helper; swap 02:32, PR #275)
- verify at 02:09: PASS 19, WARN 5, FAIL 0. H200 50/50, RTX 15/15, 76% of slots busy, no idle jobs or orphan sandboxes, stop
  list empty. Queue depth: H200 14.6 h, RTX 108.5 h. WARNs are the known ones: 2.3 hy41acu-adq5q4 TB 2.1 not on the board,
  2.6 slow serving (Sabi, Hy4.1 Uncensored, Flint), 2.7 dsf-iq1s-max ~362 GPU-h, 3.7 Flint AutomationBench runs mostly at the
  50-step cap, 3.10 provisional below-top-effort rows. After the swap (02:34, gpus+worth): FAIL 0; H200 49/50 was one cycle
  between a job ending and the next launch (50/50 from 02:35).
- rep3-tb21-pi-nemo-q4-gt-max ended at 77/88 scored: 11 trials lost to the 12-28 ~19:59 npm ETARGET on "Preinstalling
  pi@1.10.0". New suite rep3top-tb21-pi-fix (PR #275, same pattern as rep2top-tb21-pi-fix) reruns the 11 as
  rep3-tb21-pi-nemo-q4-gt-max-fix (FIX_TASKS $S/rep3top_tb21_fix.json, H200, fix tier). Launched 02:33 (6b331bef).
- rq-rep2dsf-tb21-pi-fix__api-dsf-max ended COMPLETED (19 traces uploaded). Attempt 2 of the DeepSeek API max row is now
  complete on both benchmarks; the index rebuild with fix-3 in place of fix-2's ETARGET trials (and dropping the c2138
  EXTRA_LEFT_OUT) is still to do at the next publish.
- Controller: CONTROLLER 6b331bb207e612fe866f9cfc (02:32, swap_c0208_1229*.sh; dry 6b331b84). 206 specs, READY, "Sources
  retired", QUEUE_ACK. The c0208 run script edits $S/rebuild_submit_wt.sh in place (backup .bak-c0208): it builds and submits
  rep3top-tb21-pi-fix right after rep2top-tb21-pi-fix; its legacy-view sed drops both.
  - NEXT SWAPS: build on swap_c0208_1229*.sh.
- Not done this check: Hy4.1 Uncensored publish prep (00:38 NEXT CHECK item) needs a Space publish, which this sweep may not do.

### 2026-12-29 03:38 UTC check (helper; Space 0348e41c; swap 04:10, PR #277)
- verify at 03:39: PASS 18, WARN 6, FAIL 0. H200 50/50, RTX 15/15, 87% of slots busy (186/214 over 51 jobs), no idle jobs or
  orphan sandboxes, stop list empty. Queue depth: H200 9.4 h at 50 GPUs (close to the 8 h refill line), RTX 100.4 h. WARNs:
  2.3 hy41acu-adq5q4 TB 2.1 not on the board (published this check), 2.6 slow serving, 2.7 dsf-iq1s-max ~362 GPU-h, 3.3
  nvfp4-xhigh sampling not recorded (PR #277 records it), 3.7 inkling-q4-xhigh AutomationBench 4/13 at the step cap, 3.10
  provisional rows. Setup verify before the publish: PASS 7, WARN 2, FAIL 0.
- Space publish 0348e41c (parent a418de19):
  - Hy4.1-flash Uncensored AD-Q5_K-Q4_K (llama.cpp, high) ranked #31 at 69.35 (DeepSWE 71/113 = 62.8 over 113/113 graded,
    77.6 H200-h, $387.94; TB 2.1 75.9 over 87/88). New viz row, KV_GB "Hy4.1-flash" 5.27 GB at 262k, index.html KV_SPLIT
    and MEM_NGRAM entries for Hy4.1-flash; SUITE_ROWS rq-tb21-pi gains hy41acu-adq5q4 (PR #277).
  - DeepSeek-V4.1-Flash FP8 (API, max): attempt 2 complete (DeepSWE reads fix-3 in place of fix-2's ETARGET trials; TB 2.1
    88/88 with the 19-task fix); the c2138 EXTRA_LEFT_OUT is dropped. #2 78.9 -> #1 82.15 (DeepSWE 75.0 -> 77.9, TB 2.1
    82.8 -> 86.4); tied with #2.
  - NemoChonk-Nano-95B-A7B UD-Q4_K_XL (llama.cpp, max): TB 2.1 attempts 2 and 3 at 88/88 after their fix runs. TB 2.1 87.5 ->
    86.4, index 76.5 -> 75.95, still #8. DeepSWE attempts 2/3 part 4 still running (86 and 48 of 113 scored).
  - page_check (local and live) ok; check_fam has the 3 known "no Base model chip" FAILs.
  - DeepSeek API price was already at inferact's list price (0.90/0.085/3.65) since the c2138 publish.
- AutomationBench board: dry run (publish_ab.sh + check_ab) passed with no row changes, so nothing was uploaded.
  ab-pi-rest-hy41acu-adq5q4 is at 278/300 (ETA ~05:30) and joins at the next AB publish. Averaging the API AB attempts and an
  ab_provider label need build_ab_json/apply_ab changes; deferred to the AB index build.
- $250 plan (PR #277): released rq-rep3dsf-deepswe-pi-fix2__api-dsf-max-2 (inferact) and ab-pi-rep2__api-qwen4-xhigh2
  (primeintellect; ab-pi-rep3-api-dsf-max ended 300/300). spend.py rc 0, $165.78. Both launched at 04:11; the first DSF
  launch failed its reasoning-effort preflight on a provider 429 and the controller relaunched it at 04:12 (running).
- Controller: CONTROLLER 6b3332ca07e612fe866fb6da (04:10, swap_c0338_1229*.sh; dry 6b33329c). 183 specs, READY, "Sources
  retired", QUEUE_ACK 3403e5ec, livectl post ok. No new rebuild-script edit.
  - NEXT SWAPS: build on swap_c0338_1229*.sh.
- AutomationBench index preview: kept ranked rows without an attempt-1 result are sabi15-q8 (ab-pi-rest, 153/300 TASK lines)
  and flint-q4 (238/300). nvfp4, qwen4-piad-q8 and inkling-q4 are covered by their -xhigh AB runs.
- ud35: DeepSWE parts iq2xs-4, iq3s-4, q4kxl-1, q4kxl-4 still running; TB 2.1 iq2xs/iq3s/q4kxl running; AB iq2xs/iq3s/q4kxl
  running (launched 02:50-03:00); no ud35 TB 4.1 job yet.
- Low scan: no rows under 5%, no cancellations.

### 2026-12-29 06:38 UTC check (helper; AutomationBench board 0c334871; swaps 07:19 and 07:41, PRs #279 + #280)
- verify at 06:39 (gpus+worth): PASS 14, WARN 2, FAIL 0. H200 50/50, RTX 15/15, 85% of slots busy (176/206 over 49 jobs), no idle
  jobs or orphan sandboxes, stop list empty, QUEUE_ACK current. WARNs are the known ones: 2.6 slow serving (Sabi ~6 tok/s, Hy4.1
  Uncensored, Flint), 2.7 dsf-iq1s-max ~362 GPU-h. H200 sat at 49/50 from 06:42 to 07:44: the next H200 specs were h200x2; the new
  1-GPU fix specs filled it. Low-score scan: nothing under 5% at the rule's thresholds, no cancellations.
- Pi npm incident (12-28 ~19:59, "Preinstalling pi@1.10.0" ETARGET/404), follow-up: a scan of the logs of every ended eval job
  created 12-27 20:00 - 12-28 21:00 found more lost trials than the TB 2.1 repeats fixed at 00:38/02:08. Kept rows get fixes now
  (PR #280, PI1228_FIX, fix tier; FIX_TASKS $S/pi1228_{rep2_deepswe,rep3_deepswe,effort_deepswe,effort_tb21}_fix.json, full
  task names from the subset files since trial ids truncate them at 32 characters):
  - nemo-q4-gt-max DeepSWE attempt 2 86/113 -> rep2top-deepswe-pi-fix (27 tasks); attempt 3 75/113 -> rep3top-deepswe-pi-fix (38).
    That is why NemoChonk Q4 max's DeepSWE repeats are not on the board yet.
  - effort DeepSWE: dsf-q2kxl-max 20, inkling-q4-xhigh 37 (parts 1/3/4; part 2 still running), nemogsq-iq2xxs-max 13 (parts 1-3;
    part 4 still running), qwen4-piad-q8-xhigh 14 (effort-{dsf,inkling,nemo,qwen4}-deepswe-pi-fix{2,,2,3}).
  - effort TB 2.1: nemogsq-iq2xxs-max 81/88 -> 8, qwen4-piad-q8-xhigh 78/88 -> 11 (effort-nemo-tb21-pi-fix2, effort-qwen4-tb21-pi-fix).
  - Pruned/tied/dropped rows lost trials too (ablit-q2-xhigh, quasar-*, gsq-*, qwen4-q4/-q8/-iq1, tcap-q4km, nemogsq-iq2xs/iq3xxs
    effort TB 2.1): no fix (no new work for them).
  - NEXT CHECK: when inkling-q4-xhigh part 2 and nemogsq-iq2xxs-max part 4 end, check them for lost trials (fix_part=2 suite if
    needed). Scan script: $S/c0638_1229/unscored.py.
- $250 plan (PR #279): inferact-vllm's rq-rep3dsf-deepswe-pi-fix2 ended COMPLETED 29/29 scored, so the last held fix,
  rq-rep3dsf-tb21-pi-fix__api-dsf-max (19 tasks), is released (RQ_REP_DSF_HELD now empty). primeintellect's
  ab-pi-rep2__api-qwen4-xhigh2 ended 300/300 ($1.97) -> AB_API_DONE; ab-pi-rep3__api-qwen4-xhigh2 released. Both launched 07:20.
  spend.py rc 0, $195.99 (DeepSWE fix-2 $28.23 for 29 tasks, under 2x). Still held: the two api-inkling-xhigh AB attempts.
- Controller: 6b335ef886e388ed32e7a21d (07:19, swap_c0638_1229*.sh, 166 specs), then CONTROLLER 6b33643b07e612fe8670061d (07:41,
  swap_c0638b_1229*.sh; dry 6b33640b86e388ed32e7ac8c). 173 specs, READY, "Sources retired", QUEUE_ACK 3403e5ec, livectl post ok.
  - The c0638b run script edits $S/rebuild_submit_wt.sh in place (backup .bak-c0638b): one `for p in ...; do FIX_TASKS=... build
    ...; done  # pi1228` line after the rep3top-tb21-pi-fix build, and the 8 suites right after rep3top-tb21-pi-fix in the submit
    list; its legacy-view sed drops both. swap_c0638b_1229.sh: the effort-order filters now skip -fix2/-fix3 suites too.
  - NEXT SWAPS: build on swap_c0638b_1229*.sh.
- Publish: none. The only index change since 0348e41c would be DeepSeek API max attempt 3 (its DeepSWE fix-2 is in; TB 2.1 fix
  running), which publishes only when complete. NemoChonk Q4 max's DeepSWE repeats wait for the fixes above. ud35 TB 2.1 still
  running (iq2xs 58, iq3s 33, q4kxl 39 of 88 at 06:55), so no ud35 publish; their DeepSWE and AutomationBench attempt 1 are done.
- AutomationBench board 0c334871 (parent 0348e41c, EFFORT_LABELS=1): Hy4.1-flash Uncensored AD-Q5_K-Q4_K joins (ab-pi-rest,
  300/300, ended ~08:00); no other row changed; check_ab passed. flint-q4 attempt 1 at 282/300 (07:47, ETA ~09:00).
- sabi15-q8 AutomationBench attempt 1 (6b31c15c): 164/300 at 07:47, ~3 tasks/h; its 48 h limit ends ~12-30 01:54, so it will end
  near 215-220/300. NEXT CHECK after it ends: queue a fix suite for its unscored tasks (ab-pi-rest-fix pattern, kept row).
- Index preview: not built. Attempt-1 AutomationBench is still missing for flint-q4 (282/300) and sabi15-q8 (164/300); the
  other 32 kept ranked rows are covered (nvfp4, qwen4-piad-q8, inkling-q4 by their -xhigh runs).
- Filler: H200 pending 349 GPU-h (7.0 h at 50) after the fixes, RTX 94.5 h. Candidates if it drops under ~6 h (not queued): TB 4.1
  attempts 2-3 for dsfgsq-iq1m (#18, h200x2) and a TB 4.1 attempt at max for nemo-q4-gt-max (#8; its TB 4.1 rows are high or
  tools-template runs). muse15ora-2p5 (#17) has no TB 4.1 result and its gap2-tb41-pi spec is neither pending nor live: check.

### 2026-12-29 ~08:20 UTC: nemo-q8-gt-max attempts 2 and 3 queued (helper; PR #281, swap 08:21)
- User, 2026-12-29 ~07:20 UTC: "yes, queue the NemoChonk Q8 max attempts". This is the request deferred on 12-28 ("We can queue
  that later yes").
- NemoChonk-Nano-95B-A7B UD-Q8_K_XL (llama.cpp, max; nemo-q8-gt-max, #4 at 77.8, 1 attempt) gets attempts 2 and 3 on DeepSWE-113
  (parts 1-4) and TB 2.1. Its base nemo-q8-gt stays in TIED_1228_ROWS. The user's approval overrides the tie for these 10
  specs only: `queue_suites.TIED_1228_RELEASED` = `rep{2,3}top-deepswe-pi__nemo-q8-gt-max-{1..4}` and
  `rep{2,3}top-tb21-pi__nemo-q8-gt-max`. TIED_1228 goes from 160 to 150 specs.
- Everything else stays off: its AutomationBench repeats (ab-pi-rep2/3), TB 4.1, and every other tied row.
- verify 2.2 treats the 10 released specs as approved work, not as a tied-quant FAIL.
- Serving is the same as nemo-q4-gt-max's repeats: 1 H200 per job, N_CONCURRENT=4, not priority, in the "DeepSWE + TB 2.1
  repeats (top-30)" tier.
- Controller: CONTROLLER 6b336d8586e388ed32e7baff (08:21; dry 6b336d56; replaces c0638b's 6b33643b). Swap script
  swap_q8rep_1229*.sh, copied from swap_c0638b_1229*.sh. It adds the q8rep build assertion and a post-swap pending check (the
  post check's import was fixed in the run script after the swap and then run by hand: ok). No rebuild-script edit.
  - Checks: 178 specs, READY, "Sources retired", QUEUE_ACK 3403e5ec, request ~166 KiB, exactly one controller.
  - Caps: H200 50/50, RTX 15/15. The 2 l40s jobs are another team's pwc-paper-markdown jobs, not ours.
  - NEXT SWAPS: build on swap_q8rep_1229*.sh.
- All 10 specs are pending. They sit at positions 12, 17-20, 24 and 35-38 of 97 pending. Only 5 H200 GPUs of work are ahead of
  the attempt-2 TB 2.1 spec, and 21 ahead of the attempt-3 DeepSWE parts.
- Estimate: ~80 H200-h in all (~40 per attempt, from nemo-q4-gt-max's 32.7 H200-h DeepSWE plus TB 2.1; Q8 is a bit
  slower). Expected launches: attempt 2 ~09:30-11:30 UTC, attempt 3 ~12:00-16:00 UTC, as H200s free up.

### 2026-12-29 09:38 UTC check (helper; Space fc82e60f; swap 10:18, PR #285)
- verify at 09:40 (gpus+worth): PASS 13, WARN 3, FAIL 0. H200 50/50, RTX 15/15, 83% of slots busy (175/210 over 51 jobs), no idle
  jobs. WARNs: 2.2 effort twins (dsf-q2kxl-max, inkling-q4-xhigh, nemogsq-iq2xxs-max, qwen4-piad-q8-xhigh) not ranked yet, running
  only; 2.6 slow serving (Sabi ~5-6 tok/s, Hy4.1 Uncensored TB 4.1, Flint); 2.7 dsf-iq1s-max ~362 GPU-h. Queue depth before the
  swap: H200 355 GPU-h (7.1 h at 50), RTX 88.9 h. Setup verify before the publish: PASS 7, WARN 2 (3.7, 3.10), FAIL 0.
- Space publish fc82e60f (parent ae33b158; index.json + ties.json only): DeepSeek-V4.1-Flash FP8 (API, max) attempt 3 complete
  (rep3 DeepSWE fix-2 29/29, rep3 TB 2.1 fix 19/19). Index over 3 attempts: 82.15 -> 83.7 (DeepSWE 77.9 -> 79.9, TB 2.1
  86.4 -> 87.5), still #1, tied with #2 (+2.3, -1.3 to +5.9), first ahead of #3. build_index_json --compare: no other row
  changed. Memory guard ok; page_check local and live ok. The DeepSeek API price stays at inferact's list price.
- $250 plan (PR #285): primeintellect's ab-pi-rep3__api-qwen4-xhigh2 ended 300/300 ($1.90) -> AB_API_DONE; ab-pi-rep2__api-inkling-xhigh
  released, launched 10:19 (6b338930). inferact-vllm: rq-rep3dsf-tb21-pi-fix ended COMPLETED 19/19 scored ($5.90); inferact's
  plan work is done. spend.py rc 0, $203.78. Still held: ab-pi-rep3__api-inkling-xhigh.
- Stop list rev 142dd43e (ab-pi-rep2/rep3__tcap-nvfp4-xhigh) folded into OFF_KEYS as STOP_1229 (PR #285).
- Controller: CONTROLLER 6b3388f55a1feff1998fc4d3 (10:18, swap_c0938_1229*.sh; dry 6b3388c7). 162 specs, READY, "Sources retired",
  QUEUE_ACK 142dd43e, livectl post ok, request ~165 KiB. swap_c0938_1229.sh: prune assertion counts STOP_1229 as off, plan250
  assertions updated, c0938 stop-fold check. The run script's q8rep post check accepts live/completed (attempt 2 launched).
  - NEXT SWAPS: build on swap_c0938_1229*.sh.
- PI1228 scan: inkling-q4-xhigh effort DeepSWE part 2 (28/28 scored) and nemogsq-iq2xxs-max part 4 (28/28) lost no trials: no
  fix_part=2 suite needed.
- Index preview (private, not published): $S/c0938_1229/preview/ (build_preview.py). All 33 kept ranked rows but sabi15-q8 have
  AutomationBench attempt 1 (user: "You can leave it out" for sabi15-q8).
- nemo-q8-gt-max: attempt 2 running (DeepSWE parts 1-4, TB 2.1); attempt 3 DeepSWE part 1 and TB 2.1 launched ~10:15.
- dsf-q2kxl-max: DeepSWE fix (effort-dsf-deepswe-pi-fix2) running since 08:57 (5 of 20 done at ~10:20); publish its max row once
  graded. Its max AutomationBench (ab-pi-eff) and attempts 2/3 are running too; dsf-iq1s-max and dsfgsq-iq1m-max likewise.
- ud35: TB 2.1 iq2xs 84, iq3s 57, q4kxl 65 of 88; no ud35 publish yet.
- Low scan: nothing under the defer thresholds; no cancellations.
- Filler: H200 queue under 8 h (7.1 h). Candidates (not queued): TB 4.1 attempts 2-3 for dsfgsq-iq1m, a TB 4.1 attempt at max for
  nemo-q4-gt-max.
- AutomationBench board 68aa7da0 (EFFORT_LABELS=1): the three finished Flint rows join (Q8_0, UD-Q4_K_XL, UD-IQ1_M); no other row
  changed; check_ab passed. Slip: a first run without EFFORT_LABELS=1 went up as 5c0fcc58 (every row labelled "default") and was
  replaced ~4 min later by 68aa7da0. publish_ab.sh does not set EFFORT_LABELS itself: always run it as
  `EFFORT_LABELS=1 bash $S/abboard/publish_ab.sh`.

### 2026-12-29 ~11:00 UTC: index v0.3 goes live once, as the official version (helper)

- User decision ("Let's go with option 2"): no public preview of index v0.3. v0.3 (DeepSWE-113 + Terminal-Bench 2.1 +
  AutomationBench-300, a third each; definition of 2026-12-28) goes live once, as the official version, around 2026-12-31,
  after the user confirms. Until then the Space stays on v0.2.
- The code is behind a switch: `scripts/build_index_json.py --version v0.3` (default v0.2, byte-identical) and
  `scripts/space_index_v03.py` (pages read index.json's `meta.version`; with v0.2 they render exactly as now). Go-live steps:
  docs/INDEX_V03_SWITCH.md. Nothing uploaded.

### 2026-12-29 12:38 UTC check (helper)

- Verify (gpus, worth) ~12:45: PASS 10, WARN 4, FAIL 0. H200 49/50, RTX PRO 6000 15/15; one controller, 4 sources, not paused.
  H200 pending ~190 GPU-h (3.8 h at 50), under the 8 h mark. dsf-iq1s-max needs ~362 GPU-h (WARN 2.7). Busy share not measured.
- Space: two publishes, both with parent_commit and page_check before and after (the frontier charts show the known "no tip").
  - e9400c3b (parent 68aa7da0):
    - Qwen4 UD3.5 IQ2_XS (llama.cpp, xhigh) is new at #63, index 57.35.
    - NemoChonk GSQ-RCO IQ2_XXS (high) TB 2.1 attempt 3 is complete; the row stays #27 at 70.1.
    - The Nanbeige page note is added.
  - b3d77aff:
    - DeepSeek-V4.1-Flash GSQ-RCO IQ1_M at max is now the ranked row for that GGUF, at #18 with 72.85. The high row is an
      unranked extra (PR #290: SUITE_ROWS; viz key PI-DSGSQ-IQ1_M-MAX in $S/viz/build_rows.py).
    - Muse 1.5 Ora 2.5bpw TB 2.1 attempt 3 is complete: index 73.1 to 72.8.
- Nanbeige (user decision, 12-29: "keep BF16 and add the page note"):
  - BF16 (vLLM) stays the ranked row, and its GGUF quants stay pruned.
  - Note text, in index.html DS_ROW_NOTES for the three Nanbeige4.3-3B rows (BF16, Q8_0, Q4_K_M), shown in their hover cards and
    table notes: "Nanbeige4.3-3B is ranked on its BF16 weights served with vLLM. Nanbeige's own GGUF quants (Q8_0, Q4_K_M) score
    lower (index 26.9 and 25.2 vs 32.0), mostly on DeepSWE. llama.cpp serves this architecture at only 6–8 tokens/s per request,
    so many of their DeepSWE trials hit the agent time limit. On Terminal-Bench 2.1 the three are within about 4 points."
  - scripts/space_index_v03.py still applies to the noted index.html and keeps the note.
- PR #288:
  - ud35-deepswe-pi-fix covers 4 qwen4ud35-iq3s DeepSWE tasks, priority, on RTX, with the kombu/pebble tasks on cpu-xl.
  - SUITE_ROWS gains qwen4ud35-iq2xs.
  - $250 plan: rep2 inkling AutomationBench is done ($3.59) and rep3 inkling is released. spend.py total $207.38; nothing is held.
- Controller 6b33b3ad6653ff6ce528465b (13:21, swap_c1238_1229*.sh): 149 specs, READY, "Sources retired", QUEUE_ACK 142dd43e,
  livectl and q8rep posts ok.
  - The run script edits rebuild_submit_wt.sh in place (backup .bak-c1238). The legacy-view sed drops `# ud35fix` lines.
  - The ud35 greps match 'build ud35-deepswe-pi |'. The first try failed when the new fix line made the count 2.
  - NEXT SWAPS: build on swap_c1238_1229*.sh.
- PR #289: the v0.3 builder now reads ab-pi-ud35 as an AutomationBench attempt-1 suite. Before, the ud35 rows showed as incomplete.
- Index v0.3 preview (private, not published): $S/c1238_1229/preview/ (top20_diff.txt).
  - 33 ranked rows; 12 have all 3 AutomationBench attempts.
  - Top-20 versus the 09:38 preview: dsfgsq-iq1m (high) left, replaced by its max row, which waits for its own AB attempt 1.
    Qwen4 FP8 (API, xhigh) entered at #20. Ora 2.5bpw slipped 0.2. Every other row is the same.
  - Waiting on:
    - (a) AB attempts 2-3 for the 21 kept rows that have fewer than 3. Most are pending on RTX behind the DeepSWE/TB work.
    - (b) the max rows of dsf-q2kxl and dsf-iq1s.
    - (c) sabi15-q8 AB attempt 1 (48 h limit ~01:54 12-30).
- ud35:
  - iq2xs is published.
  - iq3s: DeepSWE 109/113 with the fix queued; TB 2.1 is still running.
  - q4kxl: DeepSWE 112/113; TB 2.1 is still running.
- dsf-q2kxl-max DeepSWE fix: 18 of 20 done at ~13:50.
- nemo-q8-gt-max attempts 2-3 are running.
- Low scan: nothing deferrable; no cancellations. gap3-tb41-pi__hy41acu-adq5q4 is very slow (6/50 at 12:50) and may hit 24 h.
- AutomationBench board: dry run with EFFORT_LABELS=1 changed no rows, so nothing was uploaded.
- Filler: the H200 queue is under 8 h. Candidates (not queued; ask the user): TB 4.1 attempts 2-3 for dsfgsq-iq1m, and a TB 4.1
  attempt at max for nemo-q4-gt-max.
- NEXT CHECK:
  - Publish the dsf-q2kxl max row once its fix is graded.
  - Publish ud35 iq3s and q4kxl when TB 2.1 reaches at least 85/88.
  - Rank dsfgsq-iq1m-max in the v0.3 preview once ab-pi-eff ends.
  - Handle the sabi15-q8 AB fix after 01:54.

### 2026-12-29 15:38 UTC check (helper)

- Verify (gpus, worth) at 15:39: PASS 12, WARN 4, FAIL 0. H200 49/50, RTX PRO 6000 15/15. Busy slots 181/202 (90%). One
  controller, not paused, no idle jobs. Pending work: H200 2.8 h at 50 GPUs, RTX 75 h. dsf-iq1s-max still has ~334 GPU-h queued
  (WARN 2.7, as before).
- H200 1-GPU gap (H200 had been at 49/50 since 15:02):
  - Cause: the only H200 specs waiting were h200x2 (AutomationBench attempts 2-3 of dsf-q2kxl-max and dsfgsq-iq1m-max). The only
    1-GPU H200 specs were deferred, and `gpu_queue.cycle()` gives a deferred spec only a GPU kind nothing else waits for. The
    RTX spill onto H200 is also off while an H200 spec waits.
  - PR #292 fixes it:
    - `gapnanb-tb41-pi` is no longer deferred. Its only live row is nanb43-bf16v, the kept Nanbeige row. It was deferred by
      design, not by the low-score rule, and its TB 2.1 is 47.1%, so rule 2.3 allows TB 4.1. Its pruned Q8_0 / Q4_K_M specs
      stay off.
    - TB 4.1 stage filler, all on H200:
      - gap3-tb41-pi + nemo-q4-gt-max: a first attempt at max on one H200 (TB 2.1 87.5%).
      - New suites rep2b-/rep3b-tb41-pi: dsfgsq-iq1m TB 4.1 attempts 2-3, on h200x2 with its first attempt's settings, 48 h.
        Its TB 2.1 is 75.0%, and attempt 1 scored 48/50. The jobs are named rep2-/rep3-tb41-pi-dsfgsq-iq1m, the names the
        board reads.
      - Verify 2.2 has a new `top30-base` exception, for the lower-effort row of a twin ranked in the top 30.
    - rep3-tb41-pi__q38fn-q4 stays deferred: its first TB 4.1 attempt scored under 5% (rule 2.1), and the row is #34.
  - Swap swap_c1538_1229.sh + _run.sh (copies of the c1238 scripts):
    - All checks kept. Updated assertions: gap3 keys + nemo-q4-gt-max; the stray-rep2-tb41 check allows dsfgsq-iq1m; two
      submit-order greps ignore the rep2b/rep3b insertion; the order lambda knows rep2b-/rep3b-.
    - Added a c1538 block. rep2b/rep3b are built after the ud35fix line (`# c1538fill`) and submitted right after rep3-tb41-pi.
    - The STOP_BEFORE_SUBMIT dry run passed on the second try. The first failed on the stray-rep2-tb41 assertion.
    - NEW CONTROLLER 6b33dc1462d8b2d468cd18bf (16:13): READY 140, "Sources retired", QUEUE_ACK 142dd43e. Request ~160 KiB.
      livectl and q8rep post checks ok. H200 50/50 at 16:13.
    - NEXT SWAPS: build on swap_c1538_1229*.sh.
  - Proposal, not changed: in `cycle()`, while an h200x2 spec waits and only 1 H200 is free, let a 1-GPU spec (deferred, or an
    RTX spill) take it. Hold that back only once the x2 has waited more than N cycles, so 1-GPU jobs don't starve it.
- Space publish b97509fb (parent b3d77aff). Memory guard ok; verify `--only setup --publish-dir` 3.8 PASS. page_check before,
  local and after: no errors (the frontier charts show the known "no tip").
  - Qwen4 UD3.5 Q4_K_XL (xhigh): new at #42, index 62.20. DeepSWE 55.4, 112/113; TB 2.1 69.0, 87/88.
  - Qwen4 UD3.5 IQ3_S (xhigh): new at #44, index 62.05. DeepSWE 58.6, 111/113 with its fix (re-scored; viz key PI-UD35-IQ3S, 5
    jobs); TB 2.1 65.5, 87/88. experts_gb 15.97 (IQ3_S) and 21.94 (Q4_K_XL).
  - NemoChonk UD-Q4_K_XL at max: DeepSWE attempt 2 is complete with its fix (111/113). Index 75.95 to 76.75, still #6.
  - PR #293: SUITE_ROWS["ud35-tb21-pi"] gains iq3s and q4kxl. GigaChat unscored_tasks restored. index.html unchanged (the
    Nanbeige note is kept).
- dsf-q2kxl-max: its DeepSWE fix (6b3375dd) was still at 19/20 at 16:30 (2 verifier timeouts), so the max row is not published
  yet.
- AutomationBench board: dry run with EFFORT_LABELS=1 changed no rows (84 rows; only dataset revisions moved), so nothing was
  uploaded. No row is labelled "default".
- Low scan: nothing deferrable, no cancellations. ab-pi-rest__flint-q2 ended (pruned row, launched before the pruning).
- $250 plan: inkling AutomationBench attempt 3 is done (300/300). spend.py total $210.92. Nothing is held.
- Index v0.3 preview (private, not published): $S/c1538_1229/preview/ (top20_diff.txt).
  - 35 ranked rows (+ qwen4ud35-iq3s #23 and -q4kxl #21). 14 have 3 AutomationBench attempts, 1 has 2 (nanb43-bf16v), 20 have 1.
  - Top-20 unchanged versus 12:38, apart from nemo-q4-gt-max 70.30 to 70.83.
  - Waiting on:
    - dsfgsq-iq1m-max and sabi15-q8: AutomationBench attempt 1;
    - dsf-q2kxl-max and dsf-iq1s-max: their max rows;
    - AutomationBench attempts 2-3 for 21 rows, mostly RTX, queued behind dsf-iq1s-max's effort work.
- NEXT CHECK:
  - Publish the dsf-q2kxl-max max row once its fix ends.
  - Watch the nanb43-bf16v and nemo-q4-gt-max TB 4.1 launches into 1-GPU gaps.
  - Handle the sabi15-q8 AutomationBench fix after 01:54 on 12-30.

### 2026-12-29 ~17:20 UTC: AutomationBench attempts 2-3 ahead of DeepSeek IQ1_S max work; Muse Q5_K_XL leaves v0.3 (helper)

- USER (~17:15, "Option 2 sounds good", to: "Move AutomationBench attempts ahead of the DeepSeek IQ1_S max-effort runs. That
  gets most models to 3 attempts by about Dec 31, but delays IQ1_S's max row, which then stays provisional at launch.").
- New queue order (verify 2.8, `rules.QUEUE_ORDER`, RULES.md): fix suites (not TB 4.1) > ud35 > AutomationBench coverage >
  ab-pi-eff > **ab-pi-rep2 > ab-pi-rep3** > effort reruns > DeepSWE + TB 2.1 repeats > all TB 4.1 > requests.
- Applied LIVE, no rebuild or swap: one commit to queues/6b33dc1462d8b2d468cd18bf.json (rev 02df119d) sets priority high on the
  23 pending ab-pi-rep2 (8) and ab-pi-rep3 (15) specs; QUEUE_ACK by 6b33dc14 at 17:19:56. Priority is a stable class, so the
  launch order is now rep2 > rep3 > dsf-iq1s-max's effort-dsf-deepswe parts 1-4 > its rep2top/rep3top DeepSWE + TB 2.1 > TB 4.1.
  At the change the only pending effort reruns and repeats were dsf-iq1s-max's, so the category move and a dsf-iq1s-max-only
  move launch the same jobs. A priority spec that waits holds its GPU kind from non-priority specs (RTX here).
- A fresh controller channel drops these overrides, so the rebuild's submit order ($S/rebuild_submit_wt.sh) now lists
  `ab-pi-rep2 ab-pi-rep3` right after `ab-pi-eff`; the next swap builds on swap_abreps_1229.sh (order assertion updated).
- USER (~17:20, "Yeah we can drop it"): muse15-q5kxl (Muse Q5_K_XL) leaves index v0.3: tied with the smaller muse15-q5km (Dec-28
  diff +0.31, 95% CI -2.89..3.49), not Muse's best row any more nor on the frontier. TIED_1228_ROWS + muse15-q5kxl (21 rows);
  its ab-pi-rep2 (job 6b33bf62 cancelled), ab-pi-rep3 and rep3-tb41-pi specs are off (TIED_1228 150 -> 153), folding stop-list
  entry "row muse15-q5kxl" (rev 9e4ee188). build_index_json --version v0.3 lists it as "left out: user 2026-12-29 ~17:20:
  dropped from v0.3, tied with muse15-q5km" (queue_suites.TIED_REASON). Muse's best row is now muse15-q5km (#7 in a local
  build); no rule or assertion assumed q5kxl was the best row (tests/test_tied_1228.py KEPT updated). Keep the stop entry until
  a swap built from this commit is live; then remove it.
- ETAs (UTC, rough; Muse/Qwen4 AutomationBench ~4-5 h on 1 RTX, NemoChonk ~6 h, DeepSeek IQ1_S ~31 h on 2 RTX):
  - attempt 2: 1-RTX rows ~12-30 03:00; dsf-iq1s-max (2 RTX, launched 17:22) ~12-31 01:00; H200 rows unaffected.
  - attempt 3: 1-RTX rows ~12-30 12:00; dsf-iq1s-max ~12-31 08:00 (launches when ab-pi-eff__dsf-iq1s-max frees 2 RTX, ~12-30 01:00).
  - dsf-iq1s-max max row: DeepSWE parts 1-4 launch ~12-30 06:00-12:00 -> ranked (1 attempt, provisional) ~12-31 morning
    at the earliest, ~18 h later than before; its 2nd/3rd attempts ~01-01/01-02.
- Verify (gpus, worth) with the new rules: PASS 13, WARN 3 (2.2, 2.6, 2.7 as before), FAIL 0; 2.8 "ab-rep2 > ab-rep3 >
  effort-dsf > index-repeats > tb41". H200 50/50, RTX 15/15.

### 2026-12-29 17:08 UTC verify (helper)

- Full verify at 17:09: PASS 15, WARN 7, FAIL 2. H200 50/50 and RTX PRO 6000 15/15 at 17:09; busy slots 174/204 (85%). One
  controller (6b33dc14), cycling. Pending work: H200 129 GPU-h (2.6 h at 50), RTX 1103 GPU-h (73.5 h at 15).
- 1.5 IDLE, fixed: rep3top-deepswe-pi__nemogsq-iq2xxs-max-1 (6b338f7c, rtx-pro-6000, created 10:46). It returned 0 log lines and
  /health, /metrics and /v1/models all gave 503 at 17:09 and again at 17:26. It was not flagged at 15:09 or 15:39, so it probably
  died or restarted after that. The cancel dry run found no sandboxes. Stop-list key added (rev 4e5eaaa7, QUEUE_ACK by 6b33dc14),
  then the job was cancelled at ~17:30. The key stays on the stop list, so the controller will not relaunch it on its own. A
  relaunch would rerun the part under the same run name. Removing the stop entry relaunches it (1 of MAX_TRIES 3 used).
- 1.1, after the cancel: H200 at 49/50 from 17:22. The only H200 specs waiting are rep2b-/rep3b-tb41-pi__dsfgsq-iq1m (h200x2)
  and the deferred rep3-tb41-pi__q38fn-q4. The RTX spill is off while an H200 spec waits, so this is the same gap as at 15:38.
  One-GPU kept-row specs that could fill it are pending on RTX: gap2-tb41-res-fix__nemogsq-iq2s/-iq2xs/-iq2xxs (fix tier), and
  the ab-pi-rep2 specs for qwen4ud35-iq2xs/-iq3s/-q4kxl. Nothing was changed (it needs a queue change).
- Known WARNs, no action: 2.2 inkling-q4-xhigh effort fix (running, let it finish); 2.6 slow servers (hy41acu-adq5q4,
  sabi15-q8); 2.7 dsf-iq1s-max ~334 GPU-h; 3.7 flint-q4 AutomationBench step cap; 3.10 provisional rows. 3.1 and 3.2 WARNed
  only for the cancelled job.
- dsf-q2kxl-max DeepSWE fix (6b3375dd) COMPLETED: 20 finished, 18 scored, 2 errored (one sandbox exit 137, one verifier
  timeout). Traces uploaded. The max row can be published.
- nemo-q8-gt-max attempt 2: TB 2.1 and DeepSWE parts 3-4 are done; parts 1 and 2 are at 25/28 each. Attempt 3: TB 2.1 is done;
  DeepSWE parts 1-4 are at 24, 22, 17 and 16 finished.
- 2026-12-29 MEMORY FIGURES CORRECTED (user; Space discussion 83; scripts/space_kv_cache.py). llama-fit-params b13638 on the GGUF
  headers: KV cache at 262k is 8.8 GB for Inkling 2 Mini (was 4.4; looped layers, 48 slots), 6.8 for Qwen4-35B-A3B (was 5.7) and
  8.2 for Qwen3.8-Flash-Next (was 7.4; both: indexer keys 512 B per layer and token). All their llama.cpp rows in results.json
  went up by that much, with index.html's KV_SPLIT and the KV_GB in results.json's meta. Any generator copy with the old KV_GB
  (viz/build_rows.py) must take the new values before it republishes results.json; EXL3 rows keep 5.7. Qwen4's vLLM rows
  (vllm_memory.py KV) also keep 5.7: not measured there. New rows: use scripts/gguf_memory.py, whose presets are updated.

### 2026-12-29 ~19:00 UTC: Mistral 5 Flash Preview API row launched on CPU (helper; PR #300)
- USER (~18:45): "launch a CPU (API) eval" of Mistral 5 Flash Preview (NemoChonk family). An exception to "no new rows" and to the
  $250 plan, for this row only. Model: public, not gated, released 2026-12-17 under the Mistral 5 Ecosystem Open-Weight Licence
  (modified MIT; Model-as-a-Service or companies above $1B revenue need a separate agreement). 422.1B total / 24.1B active MoE
  (512 routed experts, top-10, routed experts MXFP4, GDP linear-attention hybrid, 3-token MTP), 1M context, text + image in.
  Reasoning effort low / high (default) / max; card sampling temp 1.0, top_p 1.0, min_p 0.005.
- Served by HF Inference Providers through one provider, Mistral (`:mistral`), billed to huggingface. List price $0.105 in /
  $0.0125 cached / $0.30 out per M tokens, 262k max output. Probes (18:50): structured tool calls over multi-turn with the
  reasoning passed back. Efforts low/high/max are accepted. "xhigh" is also accepted without an error, so max is set
  explicitly. Decode is ~140 tok/s with a ~1 s TTFT. A burst of 64 concurrent requests got no 429s (~9.2k tok/s aggregate).
  Prompt cache hit 10,752 of 10,828 tokens on a repeated prefix. The router takes no temperature / min_p for it, so the
  provider's sampling applies.
- Row `api-nemoflash-preview` (models.yaml: effort max, 16 requests). Suites nfp-tb21-pi, nfp-deepswe-pi (113 tasks in 4 parts,
  ROW_TASKS) and ab-pi-nfp (AutomationBench attempt 1, 6 requests, as ab-pi-api). All cpu-basic, launched by hand at merge
  c1b38d9 from their built specs (gpu_queue.launch, labels queue=<suite>__<key>). They are NOT in any controller's queue and
  use no GPU. No board lists these suites yet, so the row stays off the boards until its runs are complete. Publishing it then
  needs the suites added to runs.BOARDS["tb21"]["suites"] and build_ab_json, plus memory figures if it is to appear on the
  memory charts.
- PROBE nfp-probe-tb21-pi-api-nemoflash-preview (6b33fd60d7c8c7969f50e54b, 8 TB 2.1 tasks, 8 requests): 8/8 passed in 4.5 min,
  0 errors, incl. large-scale-text-editing, which api-dsf-max failed at max. Tokens 1.28M in / 80k out. api-dsf-max used
  2.19M / 137k on the same 8 tasks, so ~0.58x.
- JOBS (18:54): nfp-tb21-pi-api-nemoflash-preview 6b3401f8d7c8c7969f50ec54; nfp-deepswe-pi-api-nemoflash-preview-1..4
  6b3401f9d7c8c7969f50ec58, 6b3401f962d8b2d468cd64c8, 6b3401f9d7c8c7969f50ec5c, 6b3401f962d8b2d468cd64ca;
  ab-pi-nfp-api-nemoflash-preview 6b3401f962d8b2d468cd64cc. Preflights: effort max accepted on all six. Reasoning history is not
  checked (API provider).
- COST ESTIMATE at list prices, from api-dsf-max's tokens: DeepSWE + TB 2.1 at 827M in / 797M cached / 13.1M out gives ~$17, and
  AutomationBench at 532M in / 456M cached / 10.6M out gives ~$17. So ~$34 at 1x tokens, ~$20 at the probe's 0.58x, and ~$70 at
  2x. Well under the ~$150 line, so all three benchmarks were launched.
- ETA (rough): TB 2.1 ~3-5 h, AutomationBench ~3-4 h, DeepSWE parts ~6-10 h (TIMEOUT_MULTIPLIER 2.5). Expected done by ~05:00 UTC
  on 12-30.
- Follow-up for the checks: trials lost to provider 429s or sandbox deaths get fix suites (paid API row: auto_rerun never reruns
  it). Attempts 2 and 3 only if the row ranks in the top 30 and the user approves the cost.

### 2026-12-29 18:38 UTC check (helper)

- Verify at 18:40: PASS 18, WARN 4, FAIL 2. H200 50/50, RTX PRO 6000 15/15; busy slots 176/204 (86%). No idle jobs, no
  orphaned sandboxes. FAILs: 3.4 one off-branch GIT_REF (known, expected); 2.5 the Mistral 5 Flash Preview probe job ran
  N_CONCURRENT=8 (that helper's probe; left as is). Pending work at 18:40: H200 0 GPU-h queued (H200 is filled by RTX spill
  once its jobs end), RTX 766 GPU-h (51 h at 15).
- Controller: 6b340384d7c8c7969f50ef4b since 19:01 (the new1229 helper's swap, GIT_REF c1b38d91, 148 specs). Its q8rep post
  check failed: the nemo-q8-gt-max repeat specs that had ended are no longer in the spec list. rep3top-deepswe-pi parts 3-4 of
  nemo-q8-gt-max still run (live). No duplicate launches. Stop list: "row muse15-q5kxl" removed (a controller built after
  PR #296 is live; no q5kxl spec in it), QUEUE_ACK by 6b340384 at cb1736e8. Left: 2 tcap keys, 3 new1229 holds.
- rep3top-deepswe-pi__nemogsq-iq2xxs-max-1: the stop entry removed at 17:40 worked: spec pending (not error). It waits
  behind the priority ab-pi-rep3 specs on RTX.
- PR #302: SUITE_ROWS["effort-dsf-tb21-pi"] + dsf-q2kxl-max. Viz key PI-DSG-UD-Q2_K_XL-MAX in $S/viz/build_rows.py
  (score file final_v8_PI-DSG-UD-Q2_K_XL-MAX.md: parts 1-4 + fix, 111/113 graded, 86 passed); costs_pigpu/tokens key from 5
  jobs (61.6 H200-h, $307.97).
- Space publish 115a0ad0 (parent b397bb5d). Memory guard ok; verify --only setup 3.8 PASS; page_check before, local and after:
  no errors.
  - DeepSeek-V4.1-Flash UD-Q2_K_XL (llama.cpp, max) is the ranked row for this GGUF: #2, 81.65. DeepSWE 77.7 (attempts
    [111, 109, 111] scored), TB 2.1 85.6 (88/88 x3). The high row (81.4) is an unranked extra.
  - NemoChonk UD-Q8_K_XL max: TB 2.1 attempts 2-3 counted, index 77.8 to 75.7 (#4 to #9). DeepSWE attempt 2 has 109/113
    scored, so it does not count yet. Attempt 3's DeepSWE parts 3-4 are still running.
  - NemoChonk UD-Q4_K_XL max: DeepSWE attempt 3 counted, index 76.75 to 77.3 (#6 to #5).
- AutomationBench board b397bb5d: 84 to 86 rows (Flint UD-Q2_K_XL and Nanbeige Q8_0, both pruned rows whose runs began before
  the pruning; their sibling quants were already on the board). check_ab.js all ok; no row labelled "default".
- PR #303: Mistral 5 Flash Preview (api-nemoflash-preview) is wired into the TB 2.1 board, the AutomationBench extras and the
  v0.3 AB attempt-1 suites, gated off (SUITE_ROWS["nfp-tb21-pi"] and build_ab_json.SUITE_ROWS["ab-pi-nfp"] empty). To publish
  it after ~05:00 12-30: add the row to both gates and add a DeepSWE viz key. Board name stays "Mistral 5 Flash Preview": that
  is the card's own title.
- Coverage gaps: DeepSWE attempt 2 has 109/113 for both dsf-q2kxl-max and nemo-q8-gt-max (4 unscored tasks each), so neither
  attempt 2 counts. Fix suites not queued in this check, to avoid a second swap right after the new1229 one; next check.
- Low scan: nothing deferrable; no cancellations.
- $250 plan: $210.92, nothing released.
- Index v0.3 preview (private): $S/c1838_1229/preview/ (top20_diff.txt). 33 ranked rows. dsf-q2kxl-max and dsfgsq-iq1m-max wait
  on AB attempt 1 (ab-pi-eff 270/300 and 261/300 at 19:30); sabi15-q8 at 219/300 (48 h limit 01:54 12-30).
- NEXT CHECK: queue the attempt-2 DeepSWE fixes for dsf-q2kxl-max and nemo-q8-gt-max; rank the two DeepSeek max rows in the
  preview once their ab-pi-eff ends; sabi15-q8 AB fix after 01:54.
### 2026-12-29 ~19:15 UTC: new rows Hy4.1-flash GSQ-RCO and Gemma 4 31B, queued last (controller 6b340384, helper)

User, ~18:15: "As for new models, I'd like to queue: 1 or 2 quants of [ISTA-DASLab/Hy4.1-flash-GSQ-RCO-GGUF], 2 Gemma 4 quants
based on [unsloth.ai/docs/models/gemma-4]. Note: these should go after everything queued now". PR #299 adds the rows and a new
last tier `new1229` (verify 2.8, RULES.md); swap `$S/swap_new1229_1229*.sh` (built on swap_abreps_1229) started controller
**6b340384d7c8c7969f50ef4b** at 19:01 (request 163 KiB, recover READY, old 6b33dc14 retired, exactly one controller, the 48
running jobs adopted with no relaunch, stop list ACKed at 19:02). The abreps order holds: ab-pi-rep2/rep3 right after ab-pi-eff.

| Row | Quant | Core / min VRAM (4 x 262k KV) | Flavor | Effort / history |
|---|---|---|---|---|
| hy41gsq-iq2xxs | GSQ-RCO-IQ2_XXS | 43.7 / 50.4 GB | rtx-pro-6000 | high (top), keep |
| hy41gsq-iq2s | GSQ-RCO-IQ2_S | 53.4 / 60.1 GB | rtx-pro-6000 | high (top), keep |
| gemma4-q4kxl | UD-Q4_K_XL (31B dense) | 17.8 / 42.1 GB | h200 | thinking on (no levels), tool-turns |
| gemma4-iq3xxs | UD-IQ3_XXS (31B dense) | 11.2 / 35.4 GB | h200 | thinking on (no levels), tool-turns |

- Hy GSQ: pinned 3391f588, Engram table via `--ple`, llama.cpp b13681 build (as hy41acu); its template equals hy41acu's served one.
  IQ2_XXS is the card's closest to base, IQ2_S has its best DeepSWE. Near the board's memory frontier NemoChonk holds 75-78 at
  42-61 GB, so these land on it only at ~75+. Licence: Tencent Hy License 1.0, like the other Hy4.1 rows.
- Gemma 4: 31B dense over 26B-A4B (much stronger at agentic tool use per the card); pinned c1ac76e9; sampling 1.0/0.95/64 from
  the docs. KV is the bulk of its memory (80 KiB/token f16 on 10 global layers: ~91 GB for 4 x 262k), hence h200. Its template
  keeps reasoning inside a tool loop and drops it from earlier final answers: new REASONING_HISTORY value `tool-turns`
  (preflight + verify 3.1). Licence: Apache 2.0.
- Suites: n1229-probe (8 TB 2.1 tasks + tok/s at 1 and 4 in flight, priority, diagnostic), then new1229-deepswe-pi (Hy 8 parts,
  Gemma 4 parts), new1229-tb21-pi, ab-pi-new1229, all last. TB 4.1 only by rule 2.3 (TB 2.1 >= 20%), later.
- Probes (n1229-probe, launched 19:12-19:31, 8 TB 2.1 tasks each; per-request gen tok/s at 1 / 4 in flight, 16k | 64k ctx):
  - hy41gsq-iq2xxs (rtx-pro-6000, 6b340624): **8/8**; 49.2 / 28.9 | 33.9 / 14.4; preflight keep, effort high; 0 unparsed.
  - gemma4-q4kxl (h200, 6b34071c): **5/8**; 73.9 / 48.2 | 68.9 / 40.1; preflight tool-turns; reasoning_content on every agent
    step (thinking on), no empty replies, 0 unparsed.
  - hy41gsq-iq2s (rtx-pro-6000, 6b340a4f): 48.3 / 28.2 | 32.9 / 13.8; preflight keep, effort high; trials running at 19:55.
  - gemma4-iq3xxs (h200, 6b340a92): 67.1 / 41.8 | 63.0 / 36.1; preflight tool-turns; trials running at 19:55.
  - Hy on one RTX PRO 6000 is under the ~20 tok/s rule at 64k with 4 in flight (14) but over it at 16k (29); it is like
    hy41acu on H200, a WARN for verify 2.6, not a blocker.
- The full runs are held by stop-list suite entries (rev 2ba66222) until the probes pass; then
  `stop_list.py remove --suite new1229-deepswe-pi`, `--suite new1229-tb21-pi`, `--suite ab-pi-new1229` and `wait`.
- Stop list: row muse15-q5kxl removed at 19:09 (rev cb1736e8, ACKed by 6b340384; the row is tied, built off since PR #296).
- Estimate, from hy41acu on H200 (DeepSWE ~10 h a part, TB 2.1 ~14 h, AutomationBench ~27 h): ~120-170 RTX-h per Hy row,
  ~90-120 H200-h per Gemma row. Gemma starts ~2-3 h after its stop entries go (H200 queue ~130 GPU-h); Hy starts after the
  ~70 h of RTX work ahead (around 2027-01-01).
- PR #300's Mistral 5 Flash Preview CPU API row is not in this swap's submit list (its own session queues it).
- **NemoChonk Q8 max dropped** (user ~19:45: "drop NemoChonk Q8 max"): nemo-q8-gt-max is tied with the smaller nemo-mxfp4-max
  (+0.15, 95% CI -5.0..5.5) and leaves index v0.3 ("left out", TIED_REASON "user 2026-12-29 ~19:45: dropped from v0.3, tied
  with nemo-mxfp4-max"). It joins TIED_1228_ROWS and TIED_1228_RELEASED is now empty, so its 10 DeepSWE/TB 2.1 repeat specs are
  tied (off) again (TIED_1228 163). Attempt 3's DeepSWE parts still running (6b33a6d2, 6b339b97) finish; no DeepSWE fix for
  attempt 2. Its v0.2 row stays on the live board. Stop-list entry "row nemo-q8-gt-max" (rev 124bd81e, ACKed by 6b340384)
  stays until a controller built from this PR is live. The next swap script copy drops the nemo-q8 repeat assertions.

### 2026-12-29 ~19:57 UTC: Mistral 5 Flash Preview API row, attempts 2 and 3 launched on CPU (helper; PR #305)
- USER (~19:20): "Yes, run attempts 2 and 3", for api-nemoflash-preview, before the Dec 31 index launch (asked at an estimated
  $40-140 more). Suites rep2nfp-/rep3nfp-{deepswe,tb21}-pi and ab-pi-rep2nfp / ab-pi-rep3nfp (scripts/queue_suites.py) copy
  attempt 1's specs: DeepSWE all 113 in the same 4 parts (ROW_TASKS = attempt 1's row_tasks_nfp.json), TB 2.1 all 88,
  AutomationBench 300 at 6 requests; Mistral, effort max, cpu-basic. Job names are the ones the boards and the index read as
  attempts 2 and 3 (job_prefix): rep<n>-deepswe-pi-api-nemoflash-preview-1..4, rep<n>-tb21-pi-api-nemoflash-preview,
  ab-pi-rep<n>-api-nemoflash-preview. verify: attempt_of reads ab-pi-rep<n>nfp as attempt n; the six suites are top-30
  exceptions for this row only. NOT in any controller's queue, no GPU.
- ATTEMPT 1 HEALTH (19:40): no 429s and no 5xx from the provider in any of the six jobs' logs or in the 172 finished traces. One
  provider error: 11 x 403 "Request blocked by guardrail policy" on TB 2.1 feal-differential-cryptanalysis (Mistral's guardrail;
  graded 0, as a model refusal). Sandbox errors only: 3 DeepSWE trials (503 / sandbox death). DeepSWE parts 2 and 4 COMPLETED
  (28/28), parts 1 and 3 at 29/29 and 27/28; TB 2.1 at 73/88 (long tail); AutomationBench 87/300.
- LOAD: attempt 1 ran 86 requests at once with no 429s. Attempt 2 keeps 16 per job (5 x 16 + 6 = 86); attempt 3's DeepSWE / TB
  2.1 jobs run 8 per job (5 x 8 + 6 = 46). Attempt 2 was launched first (19:44) and ran ~11 min with attempt 1's tail with no
  429s before attempt 3 (19:57). Peak ~150 while attempt 1's TB tail runs, ~132 after. Pi retries provider 429s (PR #222).
- JOBS, attempt 2 (19:44, merge e2465a5): rep2-tb21-pi 6b340dd1d7c8c7969f50ff13; rep2-deepswe-pi-1..4 6b340dd162d8b2d468cd766d,
  6b340dd1d7c8c7969f50ff15, 6b340dd162d8b2d468cd766f, 6b340dd162d8b2d468cd7671; ab-pi-rep2 6b340dd162d8b2d468cd7673.
- JOBS, attempt 3 (19:57, merge e2465a5): rep3-tb21-pi 6b341080d7c8c7969f51036c; rep3-deepswe-pi-1..4 6b341080d7c8c7969f51036e,
  6b34108062d8b2d468cd7a17, 6b34108062d8b2d468cd7a1a, 6b34108062d8b2d468cd7a1c; ab-pi-rep3 6b3411cd62d8b2d468cd7cf8 (20:03, same spec, 48h).
  The first ab-pi-rep3 job (6b341080d7c8c7969f510370) ended ERROR at its Pi install: npm 404 on a just-published
  @aws-sdk/nested-clients 3.998.12 tarball (listed in the registry, not yet served; served from 20:01). Relaunched once it was.
- COST ESTIMATE from attempt 1's recorded tokens (99 DeepSWE trials 819M in / 7.3M out; 73 TB 2.1 trials 60M / 1.4M), scaled
  to 113 + 88: ~1.0B in / 9.9M out per attempt. At list ($0.105 in / $0.0125 cached / $0.30 out per M) and the probe's ~96%
  cache hits that is ~$19 for DeepSWE + TB 2.1; AutomationBench ~$17 (api-dsf-max's tokens). So ~$25-40 per attempt, ~$50-80
  for both; ~$100 if cache hits are nearer 80%.
- ETA: attempt 2 DeepSWE ~21:00, AutomationBench ~22:30, TB 2.1 ~23:00 (attempt 1's TB tail is long); attempt 3 (8 requests)
  DeepSWE ~22:30, AutomationBench ~23:00, TB 2.1 ~01:00 on 12-30. All well before the Dec 31 06:00 cutoff.
- Follow-up for the checks: trials lost to provider errors or sandbox deaths get fix suites (rep<n>-deepswe-pi-api-nemoflash-
  preview-fix, rep<n>-tb21-pi-…-fix: the names runs.py reads after the attempt; paid API row, auto_rerun never reruns it).
  The row still needs the board plumbing for its suites (the 18:38 check's helper) before it can be ranked.

### 2026-12-29 ~20:45 UTC: no new 8-bit quants; ThinkingCap NVFP4 replaces FP8 in v0.3, LFM3 Q8_0 out (helper; PR #311, controller 6b341e43)
- USER (~20:40, "go with your 8-bit suggestion"), to: "Policy: no new 8-bit quants from here on. v0.3: swap ThinkingCap FP8 for
  ThinkingCap NVFP4 and re-queue NVFP4's AutomationBench repeats. Drop LFM3 Q8_0. Keep Qwen4 Swift FP8, Qwen4 pi-adapted Q8_0
  and Sabi-Noema Q8_0 for now, since they're those fine-tunes' only rows. Existing 8-bit scores stay on the v0.2 board."
  Data: live v0.2 ThinkingCap FP8 xhigh 61.70 [54.8, 68.4] vs NVFP4 xhigh 61.60 [55.8, 67.4]; v0.3 preview FP8 #22 (57.87),
  LFM3 Q8_0 #32 (10.17) vs QAD-Q4_0 #33 (8.93).
- Facts: rows tcap-fp8-xhigh, tcap-nvfp4-xhigh, lfm3-q80. tcap-nvfp4-xhigh at xhigh: AutomationBench attempt 1 (ab-pi-rest)
  300/300 (1 h 45 min on 1 RTX); DeepSWE 111/113 and TB 2.1 88/88, 2 attempts each (its rep3 DeepSWE/TB 2.1 stay off: OFF_KEYS
  top-30 rule of 12-27, so its v0.3 index_attempts will be 2). tcap-fp8-xhigh and lfm3-q80: every job COMPLETED (AB 3 x 300/300,
  DeepSWE + TB 2.1 attempt 1, TB 4.1 for FP8); nothing pending or running, so nothing came off the queue.
- PR #311: `queue_suites.NO_NEW_8BIT`, `EIGHTBIT_ROWS_1229` (the 30 8-bit local rows of models.yaml, grandfathered), `is_8bit`,
  `new_8bit_rows`; tests/test_8bit_policy.py fails and verify 2.4 WARNs on any other 8-bit row (models.yaml or queue); RULES.md 2.
  tcap-nvfp4-xhigh out of PRUNED_1228_ROWS, STOP_1229 = (), so ab-pi-rep2/rep3__tcap-nvfp4-xhigh are ON (rtx-pro-6000, xhigh).
  tcap-fp8-xhigh and lfm3-q80 = `EIGHTBIT_1229_ROWS`, in TIED_1228_ROWS (24 rows, still 163 tied specs: no pending keys) with
  TIED_REASON "user 2026-12-29 ~20:40: 8-bit not better than 4-bit; replaced by NVFP4 in v0.3" / "... ; QAD-Q4_0 kept"; their
  v0.2 rows stay. Verify 2.2 also matches a tied row listed under its own key (tcap-fp8-xhigh), not only its base.
- Same PR, the 18:38 to-do: `rep2top-deepswe-pi-fix2` = dsf-q2kxl-max DeepSWE attempt 2 (109/113 scored): koota-composite-trait-
  aspects, pwntools-tube-multiplexing (verifier timeouts; cpu-xl sandboxes), pest-character-class-coalescing, sqlfmt-create-table-
  ddl-formatting (sandbox 503). Job rep2-deepswe-pi-dsf-q2kxl-max-fix, h200x2, max, fix tier; FIX_TASKS
  $S/dsf_q2kxl_rep2_deepswe_fix.json; submitted right after ud35-deepswe-pi-fix.
- SWAP $S/swap_8bit_1229*.sh (copies of swap_q8drop_1229*, all entries kept; tied count check 22 -> 24 rows; the c0938 STOP_1229
  check became the 8bit check; + dsffix rebuild edit/check; + 8bit post check). Dry run then real swap under swap.lock: controller
  **6b341e43d7c8c7969f511577** (GIT_REF 49dd505c, request 162 KiB), READY 138 at 20:56:06, "Sources retired", old 6b340384
  cancelled, exactly one controller, 50 live jobs adopted, nothing launched by the swap. ab-pi-rep2/rep3 still right after
  ab-pi-eff, new1229 last. The Mistral 5 Flash Preview CPU jobs (nfp-*, rep2nfp-*, rep3nfp-*, ab-pi-*nfp) are not in the
  submit list (checked by the run script) and kept running. Caps H200 50/50, RTX 15/15.
- Stop list: "row nemo-q8-gt-max" (a controller built after PR #306 is live) and the two tcap-nvfp4-xhigh keys removed; ACKed by
  6b341e43 at e11da65b. The stop list is empty.
- ETA: ab-pi-rep2/rep3__tcap-nvfp4-xhigh are first in the RTX launch order; they launch as the running 1-RTX AB repeats end
  (~21:30-23:00) and take ~2 h each, so both should land by ~01:00-02:00 on 12-30, well before the Dec 31 06:00 launch cutoff.
  The dsf-q2kxl-max fix launches at the next free H200 pair (fix tier).

### 2026-12-29 ~21:45 UTC: index v0.3 bars show run-to-run intervals (helper; branch claude/v03-run-to-run-ci)

User, ~21:20: "yes, show run-to-run intervals in v0.3". `build_index_json.py --version v0.3` only (v0.2 output byte-identical):
`index_ci_low/high` and `<b>_ci_low/high` (b = deepswe, tb21, ab) are now 95% run-to-run intervals on the fixed tasks,
half-width t x s / sqrt(k) per benchmark with s the pooled within-row sd of `<b>_attempt_scores` over every row with >= 2
complete attempts, combined as sqrt(a^2 + b^2 + c^2) / 3. A row with >= 3 attempts uses its own sd only if its variance is
above the 95% chi-square bound (`run_sd_own`). The task-sampling intervals stay as `index_task_ci_*` / `<b>_task_ci_*`
(AutomationBench now as DeepSWE: Wilson for 1 attempt, t-interval of per-task means otherwise, no more Wilson over 300 x n).
Meta: `interval method` = run-to-run, `run-to-run sd` = pooled sd / df / rows per benchmark. All complete attempts are
pooled (no machine-readable flag for degraded attempts). Ties (paired task bootstrap) unchanged; nothing reads index_ci_*.
Page patch: whisker caption "95% interval, run-to-run (same tasks)", hover card shows both intervals, methodology explains
both. 18:38 preview data: pooled sd DeepSWE 3.2, TB 2.1 2.8 points; index half-width about +/-3.0 with one attempt
everywhere, +/-2.1 with two, +/-1.7 with three (task-sampling: +/-4.6 typical for one attempt, +/-3.7 for three). Preview
in $S/c_rtr_1229/preview/ (not published; the Space stays v0.2). Still 3 attempts per ranked row.

### 2026-12-29 ~21:50 UTC: Unsloth Muse 1.5 NVFP4 GGUF leaves v0.3 (helper; branch claude/drop-muse15-nvfp4)
- USER (~21:45): "I would also drop one the Muse NVFP4 duplicates (Unsloth one is a lossless version)". muse15-nvfp4
  (Unsloth NVFP4 GGUF, llama.cpp) is out; Meta's official NVFP4 muse15meta-nvfp4 (vLLM) stays as Muse's NVFP4 row.
- Live already: stop-list entry "row muse15-nvfp4" (ACKed by controller 6b341e43); its running ab-pi-rep3__muse15-nvfp4
  (6b33fad3) cancelled. rep3-tb41-pi__muse15-nvfp4 was pending (now off by the stop list); its other specs had finished.
- Code: muse15-nvfp4 in TIED_1228_ROWS (25 rows) with TIED_REASON "user 2026-12-29 ~21:45: dropped from v0.3, duplicates
  Meta's official NVFP4 (muse15meta-nvfp4, kept)"; ab-pi-rep3 and rep3-tb41-pi keys folded into _TD_PENDING (165 tied
  specs), so the next rebuild builds them off and the stop-list entry can then go. Its v0.2 scores stay on the boards.
- v0.3 preview (18:38 data, AB d40e37f, not published) in $S/c_mnv_1229/preview/: muse15-nvfp4 was #9 (68.17), now "left
  out"; every row below it moves up one, no score changes. No rebuild or swap here: the next scheduled check does it.

### 2026-12-29 21:38 UTC check (helper; Space 4f829752 + AutomationBench board e1493a6e; PRs #315, #316)

- Verify at 21:39: PASS 18, WARN 4, FAIL 2. FAILs: 3.4 one off-branch GIT_REF (known, another session's CPU jobs); 2.1 the
  low-score rule on gemma4-q4kxl DeepSWE (below). H200 50/50, RTX PRO 6000 15/15; busy slots 194/218 (89%); one controller
  6b341e43, not paused, QUEUE_ACK current; no idle jobs or orphaned sandboxes. At 23:40: H200 50/50, RTX 15/15, busy 78%.
- H200: the H200 queue ran dry as expected (0 GPU-h pending at 22:20). Freed H200s went to RTX-kind work (effort-dsf-deepswe-pi
  dsf-iq1s-max parts 2-3 on h200x2, tb41-res-nemogsq-iq2xs-fix on one H200) and ab-pi-new1229: the spill works, H200 stays 50/50.
- LOW SCORE: new1229-deepswe-pi__gemma4-q4kxl, DeepSWE attempt 1 at 1/75 scored (1.3%) over its 4 parts; weights 17.8 GB, above
  the ~16 GB small-model exemption. Traces read: the agent loop works (bash/read/edit calls, reasoning on every step); the model
  edits without running the tests and ends early. Rule 2026-12-24 applies: stop-list entry `prefix new1229-deepswe-pi__gemma4-
  q4kxl` (rev b83e8db5, ACKed by 6b341e43), the 4 parts cancelled at ~21:58 (6b341297, 6b3412da, 6b3412e0, 6b34161c). NEXT
  REBUILD: fold it into deferred_low.json "deepswe" ({"gemma4-q4kxl": [1.3, 75]}), not OFF_KEYS, then remove the stop entry.
  gemma4-iq3xxs (11.2 GB) is exempt and runs to the end; Gemma TB 2.1 and AutomationBench run as queued.
- NPM 404 (19:59-20:18 UTC): npm served a 404 for a just-published @aws-sdk/nested-clients tarball, so every Pi install in a
  sandbox started then failed (trial without a reward). Hit: Mistral 5 Flash Preview attempt 2 (DeepSWE 45 tasks, TB 2.1 53) and
  attempt 3 (DeepSWE all 113, TB 2.1 54); 1 trial of rep3-deepswe-pi-dsfgsq-iq1m-max-4 (yjs-map-conflict-detection; the attempt
  still has 110/113) and 2 of gap3-tb41-pi-hy41acu-adq5q4 (running; check its TB 4.1 coverage when it ends). Not seen after 20:18.
- PR #315: fix suites nfp-deepswe-pi-fix (attempt 1's 4 unscored DeepSWE tasks), rep2nfp-/rep3nfp-{deepswe,tb21}-pi-fix
  (FIX_TASKS $S/c2138_1229/nfpfix/fix_<suite>.json), cpu-basic, launched by hand at merge 33bdd271 (~22:16):
  nfp-deepswe-pi-...-fix 6b34311bd7c8c7969f5137a3 (ended 22:5x, 3 of 4 scored); rep2-deepswe-pi-...-fix-1/-2 6b34311bd7c8c7969f5137a5,
  6b34311bd7c8c7969f5137a7; rep2-tb21-pi-...-fix 6b34311bd7c8c7969f5137a9; rep3-deepswe-pi-...-fix-1..4 6b34311bd7c8c7969f5137ab,
  6b34311b62d8b2d468cda96f, 6b34311b62d8b2d468cda971, 6b34311c62d8b2d468cda973; rep3-tb21-pi-...-fix 6b34311cd7c8c7969f5137ae.
  Healthy at 23:05 (no unscored trials, a few provider 429 lines that Pi retries).
  - 12-30 ~00:5x: the six rep2/rep3 DeepSWE fix parts above (…a5, …a7, …ab, …96f, …971, …973) had ended in ERROR at startup,
    "Tasks not found in deep-swe": their FIX_TASKS came from results keys, which for unrewarded trials are Harbor's 32-character
    trial-name prefixes. They wrote no results. PR #320: run.fetch_tasks resolves exact ids or unique prefixes (TaskIds).
    Missing (no reward): attempt 2 DeepSWE 45 tasks, attempt 3 all 113. Relaunched from main 582928c3 with full names
    (FIX_TASKS $S/nfpfix2/fix_rep<n>nfp-deepswe-pi-fix.json), same settings (cpu-basic, N_CONCURRENT 16 / 8, effort max), same
    job names: rep2-...-fix-1/-2 6b345380d7c8c7969f519ed2, 6b345380d7c8c7969f519ed4; rep3-...-fix-1..4 6b345380d7c8c7969f519ed6,
    6b345380d7c8c7969f519ed8, 6b34538062d8b2d468ce0b88, 6b345380d7c8c7969f519eda. All found their tasks, Pi installed, trials
    running. Est. ~$25-30 (158 tasks at attempt 1's ~$0.15/task list price, plus CPU).
- PUBLISHED Space 4f829752 (parent 454ac4e5). Memory guard ok; verify --only setup 3.8 PASS (GigaChat unscored_tasks restored);
  page_check local and live: no errors (frontier charts: the known "no tip").
  - Mistral 5 Flash Preview MXFP4 (API, max): new at #3, index 79.20. DeepSWE 73.2 (attempt 1, 112/113 graded with its fix),
    TB 2.1 85.2 (88/88). PR #316 adds it to runs.SUITE_ROWS["nfp-tb21-pi"] and build_ab_json.SUITE_ROWS["ab-pi-nfp"]; DeepSWE
    viz key PI-NEMOFLASH-API in $S/viz/build_rows.py (score file final_v8_PI-NEMOFLASH-API.md: 4 parts + fix; collect_pi.py:
    $16.96 at list price, reasoning share with the DeepSeek tokenizer as a proxy, the model ships only tekken.json).
    Ties: tied with #2 (+2.4, -2.5..7.5) and #4. Its attempts 2-3 count once their fix runs end.
  - DeepSeek-V4.1-Flash GSQ-RCO IQ1_M (max): DeepSWE attempt 3 counted (110/113), index 72.85 to 73.70 (#18 to #17).
  - NemoChonk UD-Q8_K_XL max: attempt 3 DeepSWE ended at 109/113, so it does not count (dropped from v0.3; no fix queued).
- AutomationBench board e1493a6e (parent 4f829752): 86 to 87 rows, + Mistral 5 Flash Preview (300/300). check_ab.js all ok.
- Low scan: gemma4-q4kxl DeepSWE (above); nothing else deferrable.
- Index v0.3 preview (private, not published): $S/c2138_1229/preview/ (top20_diff.txt, vs $S/c_rtr_1229). 31 ranked rows; Mistral
  5 Flash Preview enters at #2; muse15-nvfp4 left out (user ~21:45). Waiting: dsf-q2kxl-max and dsfgsq-iq1m-max (AutomationBench
  attempt 1, ab-pi-eff), sabi15-q8 (attempt 1; 48 h limit 01:54 12-30).
- Queue depth (verify 1.4 WARN at 23:40): H200 0 GPU-h, RTX 406 GPU-h, combined 6.2 h. Proposed filler for the next check (PR +
  swap): DeepSWE/TB 2.1 attempts 2-3 for top-30 v0.3 rows with one attempt (nemo-mxfp4-max, hy41acu-adq5q4, qwen4ud35-*,
  muse15ac-iq2xxsrm, muse15ac-gsqiq2xxss), within REPEAT_TOP30 rules.
- NEXT CHECK: fold the gemma4-q4kxl stop entry into deferred_low.json at the next rebuild; sabi15-q8 AutomationBench fix after
  01:54; Mistral attempts 2-3 count once the fix runs end (publish then); hy41acu TB 4.1 coverage; queue filler.

### 2026-12-30 ~00:20 UTC: v0.3 top-30 repeat filler queued (helper; PR #318; controller 6b344e29)

- WHY: the 21:38 check found the queue short (H200 0 GPU-h, RTX 406 GPU-h, 6.2 h combined). The user (~22:00, asleep) said
  "make autonomous decisions". Approved filler: verify FILLERS #1, DeepSWE-113 + TB 2.1 attempts 2-3 for top-30 rows.
- PR #318 (merged 581c53d9): `REPEAT_TOP30_V03` joins rep2/rep3-{deepswe,tb21}-pi (index-repeats tier, above TB 4.1 and new1229),
  each row with its first attempt's models.yaml settings. The rows are kept local rows in the v0.3 preview top 30
  ($S/c2138_1229/preview/index.json) with one attempt: H200 hy41acu-adq5q4 (#14), swift-fp8-xhigh (#16, a kept 8-bit row),
  nanb43-bf16v (#27), flint-q4 (#29), puli15 (#30); RTX qwen4ud35-q4kxl (#19), -iq3s (#21), -iq2xs (#23, the ud35 rows pinned
  to b068eecc), muse15ac-iq2xxsrm (#22), muse15ac-gsqiq2xxss (#25). tcap-nvfp4-xhigh (#20, 2 attempts): its 3rd TB 2.1 and
  DeepSWE (8 parts) attempts are no longer in OFF_KEYS. 109 new specs: 4 DeepSWE parts + 1 TB 2.1 per attempt (row_tasks_rep.json
  + 10 rows, all 113 tasks; backup .bak-top30fill).
  - Left out: API rows; nemo-mxfp4-max (tied); the provisional high rows nvfp4, qwen4-piad-q8 and inkling-q4 (their xhigh
    reruns decide what is ranked: nvfp4-xhigh and qwen4-piad-q8-xhigh are not in the v0.3 preview at all, worth a look).
  - verify 2.2: rules.V03_TOP30_FILL excepts these rows, because the live v0.2 index ranks them #32-#95.
  - gemma4-q4kxl DeepSWE folded into deferred_low.json "deepswe" [1.3, 75]; its stop-list prefix was removed
    (rev 51cf340d, ACKed by 6b344e29), so its 4 parts run deferred, at the end of the H200 queue.
- SWAP $S/swap_top30fill_1229*.sh, now the newest swap scripts. They are copies of swap_8bit_1229* with every check kept. Added:
  a top30fill legacy view (the new specs dropped and the tcap rep3 specs off), the OFF_KEYS literal check updated, tied count 165/25
  (PR #314), new1229 allows gemma4's deferred DeepSWE, the top30fill pre/post checks, and the row_tasks install. The 8bit/new1229
  post checks now accept finished specs. STOP_BEFORE_SUBMIT dry run passed, then the real swap under swap.lock: controller
  **6b344e2962d8b2d468cdff4e** (GIT_REF 581c53d9, request 175 KiB), READY 219 at 00:20:21, "Sources retired", old 6b341e43
  cancelled, exactly one controller, 50 live jobs adopted (nothing relaunched), H200 50/50, RTX 15/15. The run script's
  new1229 post check failed: 28 of 32 full-run specs listed, because finished specs leave the request. 8bit post: its 3 specs
  had finished. The top30fill post check run by hand passed (109 specs pending/live). CPU API suites (nfp etc.) were not in the
  submit list.
- Queue depth after the swap: 138 pending. Non-deferred: H200 415 GPU-h, RTX 890 GPU-h (deferred: H200 23, RTX 4), about
  20 h combined over 65 GPUs.
- Stop list: "row muse15-nvfp4" stays. The repo build turns its specs off, but the fixed source peg/ac2 still has a launchable
  peg-deepswe-pi__muse15-nvfp4 that the controller skips only because of this entry.

### 2026-12-30 00:38 UTC check (helper; Space c2997442 + AutomationBench board 4ae322f3)

- Verify at 00:39: PASS 19, WARN 4, FAIL 1. FAIL: 3.4 one off-branch GIT_REF (known, another session's CPU jobs). H200 50/50,
  RTX PRO 6000 15/15; busy slots 179/216 (83%); one controller 6b344e29 with its 4 sources, QUEUE_ACK current (rev 51cf340d);
  queue 137 pending, H200 406 GPU-h, RTX 890 GPU-h, ~20 h combined; no idle jobs, no orphaned sandboxes. WARNs: 2.2 INFO-only
  exceptions, 2.6 slow serving (Sabi ~5.5 tok/s, Hy4.1 rows, Gemma Q4_K_XL AutomationBench), 3.7 flint-q4 AutomationBench
  attempts 2-3 mostly at the 50-step cap (as attempt 1), 3.10 provisional rows. No cancellations.
- PUBLISHED Space c2997442 (parent e1493a6e). verify --only setup 3.8 PASS (memory guard, GigaChat unscored_tasks restored,
  costs kept); page_check local: no errors; live: the known frontier "no tip" only.
  - DeepSeek-V4.1-Flash UD-Q2_K_XL (llama.cpp, max): DeepSWE attempt 2 counts with its fix (rep2-deepswe-pi-dsf-q2kxl-max-fix,
    112/113): DeepSWE 77.7 -> 78.6, index 81.65 -> 82.10 (#2).
  - Mistral 5 Flash Preview (API, max): TB 2.1 attempts 2-3 complete with their fixes (88/88 each): TB 2.1 85.2 -> 86.4, index
    79.20 -> 79.80 (#3). Its DeepSWE attempts 2-3 (68/113 and 0/113 before the fixes) count once the relaunched fix parts end.
  - TB 4.1: third attempts for Muse NVFP4 (vLLM), GSQ-RCO IQ3_S and IQ2_XS; DSF GSQ-RCO IQ1_M (high) 49/50 graded.
  - Ties and speed rebuilt; results.json and tb21.json rows unchanged. The live index stays v0.2.
- AutomationBench board 4ae322f3 (EFFORT_LABELS=1, parent c2997442): 87 rows. DeepSeek-V4.1-Flash UD-Q2_K_XL's high row is
  replaced by its max rerun (ab-pi-eff, 300/300), as build_ab_json's EFFORT_SUITE does. check_ab.js local and live: all ok.
- Low scan: nothing new to defer. gemma4-iq3xxs DeepSWE is at 0% but exempt (11.2 GB). flint-q4 AutomationBench attempt 2 reads
  2% at 50 scored (attempt 1 was 5.0%), with ~263/300 and ~223/300 done on attempts 2-3: let finish (little GPU time left; they
  complete the row's three attempts for v0.3), not deferred.
- Index v0.3 private preview: $S/c0038_1230/preview/ (top20_diff.txt vs c2138_1229). 32 ranked: DSF UD-Q2_K_XL max enters at #2
  (AB attempt 1); Qwen4 ThinkingCap NVFP4 drops from #20 to #21. Readiness:
  - (a) ranked rows with fewer than 3 AutomationBench attempts: dsf-q2kxl-max (attempts 2-3 running), dsf-iq1s (high, provisional;
    its max twin's attempt 1 at ~286/300), flint-q4 (attempts 2-3 running), hy41acu-adq5q4 (one attempt, no repeat queued) and
    nemo-mxfp4-max (one attempt of every benchmark: its repeats are off as TIED_1228, yet the preview ranks it #5). The last
    two need a decision before go-live.
  - (b) dsf-q2kxl-max ranked. dsfgsq-iq1m-max: ab-pi-eff at ~294/300, joins at the next build. dsf-iq1s-max: effort DeepSWE
    parts 1-4 running (part 4 began 23:47), ab-pi-eff ~286/300, TB 2.1 attempt 2 running.
  - (c) sabi15-q8 AutomationBench attempt 1 (ab-pi-rest) ends at its 48 h limit ~01:54 at ~250/300. A fix needs work first:
    build_ab_json counts ab_scored before merging a fix run, so a fix that adds missing tasks would never read as done. Left for
    the 03:38 check.
- NEXT CHECK: sabi15-q8 AutomationBench fix (code + rebuild); dsfgsq-iq1m-max into the preview; Mistral DeepSWE attempts 2-3 once
  the fix parts end (publish then); the nemo-mxfp4-max / hy41acu-adq5q4 AutomationBench repeats question.

## 2026-12-30 ~02:45: sabi15-q8 AutomationBench attempt 1 fix (PR #323)

- ab-pi-rest-sabi15-q8 (job 6b31c15c) ended at its 48 h limit ("Job timeout") at ~01:54. Only operations reached the private
  results dataset (50/300; last commit "operations done" 01:05): run.py uploads a domain only once all 50 of its tasks are done,
  so the ~200 tasks of the other five domains were lost with the job. 250 tasks are missing, not ~50.
- PR #323 (merged): new suite ab-pi-rest-fix, with the sabi15-q8 row of ab-pi-rest (same serving, build, effort, h200, N_CONCURRENT=4),
  priority, fix tier, JOB_TIMEOUT 24h. It runs as five jobs with one lost domain each (50 tasks; FIX_TASKS
  $S/sabi_ab_fix.json, domain-interleaved): ab-pi-rest-sabi15-q8-fix-1..5. At the original pace one domain takes ~10 h.
  build_ab_json (FIX_RUNS) and build_index_json.ab_attempts now merge fix runs before counting, adding tasks the original never
  finished (ab_merge.merge add_missing), so ab_scored and attempt completion include the fixes.
- Controller swap: new controller 6b346fa8d7c8c7969f51dd17 (READY 217 specs, "Sources retired", request ~179 KiB, 50 live specs
  adopted, H200 50/50, RTX 15/15, stop list row muse15-nvfp4 kept). Newest swap script: $S/swap_sabifix_1230_run.sh, which runs
  $S/swap_sabifix_1230.sh. The new1229, 8bit and top30fill post checks now accept finished specs, and a sabifix check was added.
- fix-1 (finance) launched at 02:45 as job 6b34702c. fix-2..5 are pending at the top of the fix tier and take H200s as they free up.
  The row reaches 300/300 once all five have uploaded, likely ~12-30 evening, depending on when H200s free up. v0.3 does not wait
  for it.

### 2026-12-30 03:38 UTC check (helper; Space 16bdcaa7 + AutomationBench board 29f1fd45)

- Verify at 03:39: PASS 18, WARN 4, FAIL 2. FAILs: 3.4 one off-branch GIT_REF (known, another session's CPU jobs); 2.1 the
  low-score rule on gap3-tb41-pi__sabi15-q8 (below). H200 50/50, RTX PRO 6000 15/15; busy slots 180/242 (74%); one controller
  6b346fa8 with its 4 sources, QUEUE_ACK current; queue 130 pending, H200 373 GPU-h (7.5 h), RTX 880 GPU-h, ~19.3 h combined
  (H200 spills onto RTX-kind work, so no filler needed); no idle jobs, no orphaned sandboxes.
- LOW SCORE: gap3-tb41-pi__sabi15-q8 (TB 4.1 first attempt) at 3.7% over 27/50 scored, not a small model. Rule 2026-12-24:
  stop-list entry `key gap3-tb41-pi__sabi15-q8` (rev 230487da, ACKed by 6b346fa8), job 6b332ddd cancelled at 03:45 (6 min before
  its 24 h limit, no sandboxes left). This PR adds `"sabi15-q8": [3.7, 27]` to deferred_low.json "tb41". NEXT REBUILD: the stop
  entry can then go (the spec builds deferred, at the end of the H200 queue).
- PUBLISHED Space 16bdcaa7 (parent 4ae322f3). verify --only setup 3.8 PASS; page_check local and live: no errors (frontier "no tip").
  - Mistral 5 Flash Preview MXFP4 (API, max): all six relaunched DeepSWE fix parts COMPLETED; attempts 2 and 3 reach 112/113 and
    111/113 graded, so all three attempts count: DeepSWE 73.2 -> 74.6, index 79.80 -> 80.50 (#3, rank unchanged). TB 2.1 88/88 x3,
    AutomationBench 3 attempts at 300/300: every attempt passes the gates, nothing left to open.
  - TB 4.1: NemoChonk GSQ-RCO IQ2_S (high) rerun shown; third attempts update for Muse NVFP4, UD-Q5_K_M, GSQ-RCO IQ2_XS/IQ3_S and
    DSF GSQ-RCO IQ1_M (high). results.json unchanged. Ties and speed rebuilt. The live index stays v0.2.
- AutomationBench board 29f1fd45 (EFFORT_LABELS=1, parent 16bdcaa7): 87 rows. ab-pi-eff finished for dsfgsq-iq1m-max (300/300) and
  dsf-iq1s-max (300/300, job 6b329cdb COMPLETED), so their max rows replace the high rows. check_ab.js local and live: all ok.
- Low scan: nothing else to defer. ud35-tb41-pi__qwen4ud35-iq3s is at 0/12 (the rule applies at 25 scored); check next time.
- Index v0.3 private preview: $S/c0338_1230/preview/ (top20_diff.txt vs c0038_1230). 33 ranked: dsfgsq-iq1m-max enters at #11
  (AutomationBench attempt 1); Qwen4 UD3.5 Q4_K_XL drops from #20 to #21; Mistral 75.07 -> 75.53 (#3). Readiness:
  - (a) AutomationBench attempts 2-3 still running (from each domain's own pace; a domain runs one task at a time): flint-q4 rep3
    ~12:00 12-30; dsf-q2kxl-max rep2 ~01:00 / rep3 ~04:40 12-31; dsf-iq1s-max rep2 ~06:00 / rep3 ~10:30 12-31; dsfgsq-iq1m-max
    rep2 ~10:20 / rep3 ~15:00 12-31 (its hr domain at 12/50; 48 h limit 17:25 12-31, ~2.5 h margin). nemo-mxfp4-max and
    hy41acu-adq5q4 have one attempt and none queued (waiting for the user).
  - (b) dsf-q2kxl-max (#2) and dsfgsq-iq1m-max (#11) ranked. dsf-iq1s-max: effort DeepSWE parts at 26/29, 19/28, 19/28, 15/28 (all
    scored), ETA ~08:30 12-30; its AutomationBench attempt 1 is done (61.7%).
  - (c) sabi15-q8 attempt 1: the five ab-pi-rest-fix jobs all run (fix-1..5 launched 02:45-03:11), ~10 h each, ETA ~13:00-14:00 12-30.
- Sabi AutomationBench attempts 2-3 will hit the 48 h limit (every finished task is in the job log, saved as
  $S/c0338_1230/logs/<job>.txt). At 03:38: ab-pi-rep2__sabi15-q8 (6b32de4d, started 22:10 12-28, limit 22:10 12-30) at 160/300:
  operations 33, support 28, marketing 28, sales 27, finance 25, hr 19 of 50; only operations should finish (~18:50), so ~250 tasks
  will be lost. ab-pi-rep3__sabi15-q8 (6b3320ef, started 02:54 12-29, limit 02:54 12-31) at 139/300: operations 29, sales 26,
  support 25, marketing 23, finance 20, hr 16; operations should finish (~21:30), sales barely (~02:25 12-31), so 4-5 domains
  will be lost. Plan once each ends: fix suites ab-pi-rep2-fix / ab-pi-rep3-fix on the ab-pi-rest-fix pattern (one missing
  domain per job, same serving, JOB_TIMEOUT 24h, fix tier), and FIX_RUNS keyed by attempt: today build_ab_json.FIX_RUNS and
  build_index_json.ab_attempts merge fix runs into attempt 1 only. That is ~4-5 + 3-4 H200 jobs of ~10 h each.
- NEXT CHECK: dsf-iq1s-max ranks once its effort DeepSWE parts end; the sabi15-q8 attempt 1 fixes; flint-q4 rep3; ud35 TB 4.1
  low-score check; fold the gap3-tb41-pi__sabi15-q8 stop entry at the next rebuild.

### 2026-12-30 ~05:30 UTC: Hy4.1-flash Uncensored TB 4.1 24 h-limit fix (helper; PR #326; controller 6b349753)

- gap3-tb41-pi__hy41acu-adq5q4 (TB 4.1 first attempt) hit its 24 h job limit with 17 of 50 tasks scored. PR #326 (merged 98b24691):
  new suite gap3-tb41-res-fix, the row's serving (h200, JOB_TIMEOUT 24h), its 33 unscored tasks in 3 parts of 11
  (FIX_TASKS $S/gap3_tb41_res_fix.json), in the TB 4.1 stage (not priority), after gap2-tb41-res-fix, as gap2-tb41-res-fix did.
- Controller swap ($S/swap_gap3fix_1230_run.sh, which runs $S/swap_gap3fix_1230.sh; copies of the sabifix scripts with every
  check kept plus a gap3fix pre/post check; now the newest swap scripts): dry run, then the swap at 05:32. New controller
  **6b34975362d8b2d468ce894a** (GIT_REF 98b24691, 205 specs, request ~177 KiB), old 6b346fa8 retired, live jobs adopted, nothing
  relaunched. Post checks ok: sabifix (5 specs live), top30fill (105 repeat specs pending/live), gap3fix (3 specs pending).
  Stop list unchanged by the swap (row muse15-nvfp4, key gap3-tb41-pi__sabi15-q8).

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
