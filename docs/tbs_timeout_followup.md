# Terminal-Bench-Science follow-up: 2.5× task time limit (planned, not launched)

**Status:** waiting for H200 capacity. Nothing in this plan runs until H200 use is cleared again
(HF infra asked us to cut H200 use on 2026-12-15).

## Why

In the first comparison every run had the tasks' own 8 h agent limit. GGUF quants served by
llama.cpp generate ~35–80 tok/s per request against ~100–200 tok/s for the API/vLLM runs, and they
hit the 8 h limit far more often:

| Model | 8 h timeouts, API / vLLM | 8 h timeouts, GGUF quants (partial runs) |
|---|---|---|
| Qwen4-35B-A3B | 7 / 57 (12%) | 3–7 of 9–13 trials (23–78%) |
| Inkling 2 Mini | 11 / 57 (19%) | 2–6 of 11–18 trials (11–55%) |
| DeepSeek-V4.1-Flash | 0 / 87 | too early |

So GGUF scores at 8 h partly measure throughput, not just quantization quality. This follow-up
gives every run the same, larger budget so the quants can be compared on quality.

## Design

- **Time limit:** `TIMEOUT_MULTIPLIER=2.5` (agent 20 h; verifier and build limits scale too), as in
  the DeepSWE comparison. Applied to every run, full-precision included, so runs stay comparable
  with each other (not with the 8 h leaderboard numbers).
- **Tasks:** a fixed 16-task subset, sampled with seed 20261215 from the tasks whose reference
  solution scores 1.0 here (excluded: baseline-free-localization, energy-routing,
  localized-sspd-solver, tess-transit-vetting, certified-sparse-regression,
  frustrated-heisenberg-nqs, pending their verifier check):

  betalactam-multimodal-transfer, cell-lineage-reconstruction, clinical-metadata-recovery,
  cmb-cross-inference, finite-free-stam, gen-turan-paths, genomic-model-ranking,
  highdim-mediation-debiasing, hysteretic-aquifer-control, mri-harmonization,
  nanoindentation-property-extraction, navigation-sensor-calibration, neo-orbit-determination,
  ode-law-discovery, regularized-game-proof, supraglacial-lake-classification

- **Attempts:** 1 per task (as before). Same per-model settings as `scripts/tbs_fanout.sh`.
- **Jobs:** with 4 llama.cpp slots and up to 20 h per task, each GGUF run is split into 4 jobs of 4
  tasks (`SPLIT=4`), so every task gets a slot from the start and the job finishes in one round.
  `JOB_TIMEOUT=24h` leaves ~2–4 h for sandbox build and grading after a 20 h agent run; if HF Jobs
  accepts a longer job timeout, use 26h. API and vLLM runs take all 16 tasks in one job.
- **Launch in waves** of at most ~20 H200 GPUs at a time (each GGUF run = 4 jobs; DeepSeek
  UD-Q2_K_XL uses 2×H200 per job).

## Runs and cost (upper bound = every job runs its full 24 h)

| Family | Full precision | GGUF quants | GPU jobs |
|---|---|---|---|
| Qwen4-35B-A3B | FP8 API | Q8_0, UD-Q4_K_XL, UD-Q2_K_XL, UD-IQ1_S | 16 × H200 |
| Qwen4 abliterated | – | UD-Q4_K_XL, UD-Q2_K_XL | 8 × H200 |
| ThinkingCap | FP8 vLLM | Q8_0, Q4_K_M | 1 + 8 × H200 |
| Swift | FP8 vLLM | Q4_K_XL | 1 + 4 × H200 |
| Inkling 2 Mini | FP4 API | UD-Q8_K_XL, UD-Q4_K_XL, UD-Q2_K_XL, UD-IQ1_S | 16 × H200 |
| DeepSeek-V4.1-Flash | API | UD-IQ1_S, UD-Q2_K_XL | 4 × H200 + 4 × 2×H200 |

- **Full plan:** 15 GGUF quants. Upper bound ≈ $7.7k of H200 time (14 × 4 × 24 h × $5 + DeepSeek
  UD-Q2_K_XL at 2×H200 ≈ $960) + 2 vLLM jobs (≤ $240) + API tokens (~$50–150 per model, 3 models).
  Expect ~60–70% of the bound, since jobs end when their 4 tasks finish: **~$5–5.5k**.
- **Core plan:** one ~4-bit quant per family (Qwen4 UD-Q4_K_XL, abliterated UD-Q4_K_XL,
  ThinkingCap Q4_K_M, Swift Q4_K_XL, Inkling UD-Q4_K_XL, DeepSeek UD-Q2_K_XL) plus the
  full-precision runs. Upper bound ≈ $3.6k, expected **~$2.5k**.

## Launch (once H200 use is cleared and the plan size is chosen)

```bash
export HF_BILL_TO=huggingface HF_JOBS_NAMESPACE=huggingface \
  TRACES_REPO=OpenEvals/terminal-bench-science-harbor-traces TIMEOUT_MULTIPLIER=2.5 \
  TASK_LIST=betalactam-multimodal-transfer,cell-lineage-reconstruction,clinical-metadata-recovery,cmb-cross-inference,finite-free-stam,gen-turan-paths,genomic-model-ranking,highdim-mediation-debiasing,hysteretic-aquifer-control,mri-harmonization,nanoindentation-property-extraction,navigation-sensor-calibration,neo-orbit-determination,ode-law-discovery,regularized-game-proof,supraglacial-lake-classification
SPLIT=4 SPLIT_INKLING=4 scripts/tbs_fanout.sh <labels of one wave>
```

`scripts/tbs_fanout.sh` sets `JOB_TIMEOUT=24h` and passes `TIMEOUT_MULTIPLIER` through the
environment; `SPLIT` applies to the Qwen-family and DeepSeek GGUF rows, `SPLIT_INKLING` to Inkling.

Score each family against its full-precision run on the 16 tasks, and report the 20 h timeout
rate per run next to the pass rate.
