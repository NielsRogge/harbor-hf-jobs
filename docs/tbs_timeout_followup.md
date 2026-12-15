# Terminal-Bench-Science follow-up: 2.5× task time limit (planned, not launched)

**Status:** approved; waiting for the hardware choice (H200 use is on hold since 2026-12-15, so
flavors are picked per model from what is available).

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

## Runs (chosen 2026-12-15; launcher: `scripts/tbs_followup.sh`)

Run alongside a Terminal-Bench 4.1 follow-up of the same design (16 of its 43 supported tasks,
same seed), which the DeepSWE session runs.

| Family | Anchor (full precision) | GGUF quants |
|---|---|---|
| Qwen4-35B-A3B | FP8 API; NVFP4 on vLLM (`nvidia/Qwen4-35B-NVFP4`) | Unsloth Q8_0, UD-Q4_K_XL, UD-Q2_K_XL, UD-IQ1_S; QUASAR-QAT Q4_K_XL; ISTA-DASLab GSQ-RCO IQ3_S; nokeepai Unbound Q4_K_M; ThinkingCap Q4_K_M |
| Qwen3.8-Flash-Next | – | UD-Q4_K_XL, UD-IQ1_S |
| Inkling 2 Mini | FP4 API | UD-Q4_K_XL |
| DeepSeek-V4.1-Flash | API | UD-IQ1_S, UD-Q2_K_XL |

13 GGUF runs + 1 vLLM run, each 4 jobs of 4 tasks (56 GPU jobs), + 3 CPU-only API runs. GPU
flavors are chosen at launch (`FLAVORS="label=flavor ..."`), depending on what is available; the
8 h runs used H200s, so per-task speed (and with it timeouts) can differ from them. Finished
trials of the 8 h runs are a separate comparison and are not mixed into the 2.5x scores.

## Launch (once the hardware is settled)

```bash
export HF_BILL_TO=huggingface HF_JOBS_NAMESPACE=huggingface \
  TRACES_REPO=OpenEvals/terminal-bench-science-harbor-traces
DRY_RUN=1 FLAVORS="qwen4-q4=<flavor> deepseek-iq1s=<flavor> ..." scripts/tbs_followup.sh <labels>
```

Score each family against its full-precision run on the 16 tasks, and report the 20 h timeout
rate per run next to the pass rate.
