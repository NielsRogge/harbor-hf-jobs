# Plan: a Local AI Intelligence Index

Goal: an intelligence index for **local models**, like Artificial Analysis's index but for
models that run on-device without an API (GGUF and MLX), published on the
[Local LLM Leaderboard](https://huggingface.co/spaces/OpenEvals/local-llm-leaderboard).

Local models are slow to serve, so the index uses benchmarks that are **quick to run when a
new model or quant comes out**:

- a **40-task subset of DeepSWE** instead of all 113 tasks;
- **PLE**, all 29 tasks, 1 attempt per task;
- later, a subset of **Terminal-Bench 4.1**.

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
  `6b251fa41ba84414f28319a7`, suites `deepswe-rest-pi` (priority), `ctx-ab-pi2`, `deepswe40-pi`, `deepswe40-pi-fix`, `tb41-pi`). Every 10 min it counts
  GPUs in the namespace and launches the next queued runs that fit. Queued runs carry the
  label `queue=<suite>.<row>`. A job that ends in ERROR is relaunched, up to 3 tries.
- The PLE session's `scripts/ple_refill.sh` / `ple_rerun_failed.py` and this session's DeepSeek
  filler (`h200-filler-controller=1`) also launch within the same caps.
- A scheduled check in this session runs every 3 hours. It also checks by hand:

  ```bash
  hf jobs ps --namespace huggingface --limit 0
  ```

  Sum the H200 and RTX GPUs over RUNNING + SCHEDULING jobs. If usage is under the caps and
  nothing is queued, queue the next phase below.

## Phases

Status as of 2026-12-17 23:30 UTC.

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

### 2. Finish the DeepSeek-V4.1-Flash GGUF quants on DeepSWE + terminus-2 (113 tasks)

UD-IQ2_XXS, UD-Q2_K_XL and UD-IQ1_S run with a 5x timeout on h200x2 / RTX x4 / RTX x2. The
filler (job `6b2443faecc075d8acba194f`) relaunches failed tasks. All remaining tasks are running.

When they finish: score them, then add them to the leaderboard Space and the dashboard artifact.

### 3. Index v0: DeepSWE (113, terminus-2) + PLE (29, Pi)

For each row that has both results, the index is the mean of the two benchmark scores:

- DeepSWE: pass rate;
- PLE: mean score over the 29 tasks, normalised to 0-100.

Equal weight per benchmark, as in Artificial Analysis's index. Shown as a new column and the
default sort on the Space. Rows missing a benchmark show no index.

### 4. Migrate DeepSWE to Pi on a 40-task subset (all quants)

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

**Known limit.** The subset is tuned to separate local models, and it saturates near the top.
DeepSeek-V4.1-Flash (API) passes 38/40 with both terminus-2 and Pi, while on the full 113 tasks it
passes 81 vs 87. Swapping in harder tasks was considered and not done (user decision, 2026-12-18).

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

### 5. Index v1: DeepSWE-40 (Pi) + PLE (Pi)

Same formula as v0, with DeepSWE-40 + Pi in place of DeepSWE-113 + terminus-2. Keep the
terminus-2 DeepSWE-113 column on the Space for reference, and publish the per-model change
from v0 to v1.

**DeepSeek quants on all 113 tasks with Pi (user request 2026-12-18):** DeepSWE-40 cannot separate the
DeepSeek GGUFs (36/34/~33 of 40, vs the API's 35-38), so suite `deepswe-rest-pi` runs UD-Q2_K_XL,
UD-IQ2_XXS and UD-IQ1_S on the other 73 tasks (`subsets/deep-swe-rest-73.txt`), 4 jobs each, with
priority in the queue. Later the same day the user had the Inkling and Flint DeepSWE-40 jobs cancelled (partial results kept) to free
H200s for the DeepSeek quants and the Mistral 5 Nano GGUFs (AtomicChat/NemoChonk-Nano-95B-A7B-GGUF and its
Uncensored version) with Pi on all 113 tasks. Mistral 5 Nano was then skipped (user, 2026-12-18): its GGUFs need an unmerged llama.cpp PR,
the README states a 2,048-token limit, and its chat template has no tool role.

**DeepSWE-40 Pi vs terminus-2 at 11:30 (34 finished rows, fix batch 1 folded in):** mean gap -2.9 pp,
Spearman 0.35 / Kendall 0.26 across rows. Fix batch 2 (48 trials, 13 rows) queued.

### 6. Terminal-Bench 4.1 + Pi (task subset, all quants)

**Subset (confirmed by the user 2026-12-18):** `harbor_hf/benchmarks/subsets/terminal-bench-4.1-50.txt`. These are the 50
TB 4.1 tasks that run on HF sandboxes, leaving out the 3 GPU tasks. It is the set used for the
`tb41-full-*` and `tb41-1m-*` runs.

Once the first batch is in, it may be cut down the same way as DeepSWE-40.

Suite `tb41-pi`, after the context-window question below is settled.

### 7. Index v2: DeepSWE-40 + PLE + TB 4.1 (all with Pi)

The mean of the three, equal weights.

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
- Suite `ctx-ab-pi2` (with the empty-turn fix; the first try, `ctx-ab-pi`, was cancelled): Pi on the 50 TB 4.1 tasks, Qwen4 Q8_0 xhigh, 262k vs 1M, 1 RTX PRO 6000
  each, 2 slots.
- Measure peak context per trial and how often Pi compacts.
- If 262k + compaction is within noise of 1M, use 262k for every quant: it needs a quarter of
  the KV cache, more slots per GPU and faster runs.
- Otherwise run TB with 1M where the GPU fits it.
- PLE: check peak context and compactions in its Pi traces the same way.

## Who does what

| Area | Session |
|---|---|
| PLE runs and reruns (phase 1) | PLE session, branch `claude/glm-ple-eval-continue-nryyuc` |
| Everything else in this plan (phases 2-7, `gpu_queue.py`, the leaderboard Space and dashboard) | branch `claude/lucid-pasteur-x925wq` |
