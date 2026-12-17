# Terminal-Bench-Science v0.1.0: results (8 h task limit) — interim, 2026-12-15 19:30 UTC

terminus-2, 1 attempt per task, the tasks' own limits (8 h agent), per-model settings from the
DeepSWE comparison (`scripts/tbs_fanout.sh`). Traces and run archives: private
`OpenEvals/terminal-bench-science-harbor-traces`. Scores via `harbor_hf.scoring` (a model's
reruns replace its infra-failed trials).

**Interim:** the API runs' reruns (infra failures + the 6 newly supported multi-stage tasks) and
DeepSeek's outage rerun are still running; ThinkingCap FP8 / Swift FP8 reruns and their 6 new tasks
wait for H200 capacity. GGUF runs stopped at their 24 h job limit (by decision), so they are partial.

## Task set

- 70 tasks in v0.1.0; **63 run on this backend** (README: 5 docker-compose sidecar tasks,
  rdkit-ic-constraints' verifier can't clear `/tmp` in a sandbox, animal-reid doesn't build).
- **5 more excluded from scoring** because their reference solution doesn't score 1.0 here:
  baseline-free-localization (verifier worker hits its time limit), certified-sparse-regression
  (verifier timeout, 3600 s), energy-routing (objective 1% off the reference), localized-sspd-solver
  (reference solver exits 1), tess-transit-vetting (`EINVAL` creating files under `/run` in the
  verifier). Likely backend causes (verifiers that declare no CPUs get the 2-vCPU flavor;
  `/run` in sandboxes) — not yet investigated further.
- **58 scored tasks** (52 in the runs launched before the 6 multi-stage tasks were supported).

## Results

Pass rate = passed / graded tasks (of the 58). "8 h timeouts" counts every trial of the run
(reruns included) that hit the 28,800 s agent limit.

| Model | Serving | Graded | Passed | Pass rate | 8 h timeouts | Cost |
|---|---|---|---|---|---|---|
| DeepSeek-V4.1-Flash-1214 | API (inferact-vllm) | 42 | 6 | 14.3% | 10 / 103 | (rerun running) |
| Swift-Qwen4-35B-A3B | FP8, vLLM | 45 | 3 | 6.7% | 5 / 57 | $85 (17 h H200) |
| Qwen4-35B-A3B | FP8, API (primeintellect) | 47 | 0 | 0% | 7 / 57 | $119 tokens |
| ThinkingCap-Qwen4-35B-A3B | FP8, vLLM | 49 | 0 | 0% | 5 / 57 | $100 (20 h H200) |
| Inkling 2 Mini | FP4, API (primeintellect) | 50 | 0 | 0% | 11 / 57 | $132 tokens |

GGUF quants (llama.cpp, 1 H200 per job, 4 tasks at a time; each job stopped at 24 h, ~$120/job):

| Model | Quant | Graded | Passed | 8 h timeouts |
|---|---|---|---|---|
| Qwen4-35B-A3B | Q8_0 | 12 | 0 | 4 / 15 |
| | UD-Q4_K_XL | 8 | 0 | 3 / 15 |
| | UD-Q2_K_XL | 9 | 1 (stereo-dem-icesat2) | 6 / 13 |
| | UD-IQ1_S | 8 | 0 | 7 / 10 |
| Qwen4 abliterated | UD-Q4_K_XL | 9 | 0 | 5 / 14 |
| | UD-Q2_K_XL | 8 | 0 | 5 / 13 |
| ThinkingCap | Q8_0 | 16 | 2 (ambient-rna-correction, stereo-dem-icesat2) | 3 / 17 |
| | Q4_K_M | 10 | 0 | 2 / 17 |
| Swift | Q4_K_XL | 15 | 1 (mri-harmonization) | 2 / 19 |
| Inkling 2 Mini (2 jobs each) | UD-Q8_K_XL | 31 | 0 | 12 / 41 |
| | UD-Q4_K_XL | 31 | 0 | 8 / 40 |
| | UD-Q2_K_XL | 31 | 0 | 13 / 37 |
| | UD-IQ1_S | 29 | 0 | 12 / 33 |
| DeepSeek-V4.1-Flash (running, ends ~10:15 UTC 12-16) | UD-IQ1_S | 4 | 0 | 3 / 5 |
| | UD-Q2_K_XL | 4 | 0 | 3 / 4 |

GGUF compute so far: 17 finished jobs × ~24 h ≈ $2,040; DeepSeek GGUF jobs 3 H200s.

### Reading these numbers

- **Scores are low across the board** (0–14%); Artificial Analysis reports 5.2% for Qwen4-35B-A3B
  with mini-swe-agent, 3 repeats, all 70 tasks. Our Qwen4 FP8 0/47 is within chance of that
  (p ≈ 0.08 of 0 passes at a 5.2% rate), and its sibling fine-tune Swift FP8 gets 6.7% on the same setup. Many failed
  trials pass most tests and miss one (scoring is all-or-nothing).
- **The GGUF runs can't be compared with each other or with their full-precision run here**:
  within a family only 1–13 tasks were graded by every run, and llama.cpp's lower per-request speed
  makes them hit the 8 h limit far more often (up to 70% of trials vs ~10–20% for API/vLLM), so
  their scores mix quantization quality with throughput. The 2.5× follow-up below is built for
  that comparison.
- **DeepSeek-V4.1-Flash** is the strongest model here. In its terminus-2 traces ~12% of turns are
  DeepSeek's native tool-call markup instead of terminus-2 JSON (and ~12% are parse-error retries),
  so the harness likely costs it; a codex-harness run on the follow-up subset measures that
  (launched by the DeepSWE session, scored separately).
- **Trace audit** (`--audit`): all passing trials scanned; one flag, DeepSeek's
  microarch-modeling, which cloned the public ChampSim simulator the task is about. That is tool
  use the task allows (agents have internet), not the benchmark's solution repo; counted as a pass.

## Follow-up: 2.5× task limit on a fixed 16-task subset (running)

See `docs/tbs_timeout_followup.md`. Launched 2026-12-15 19:05 UTC: API anchors (Qwen4 FP8,
DeepSeek, Inkling FP4), Qwen4 NVFP4 (vLLM, RTX PRO 6000), and the first H200 wave (Qwen4 Q8_0,
UD-Q4_K_XL, DeepSeek UD-IQ1_S); the other 10 GGUF runs launch in waves under the 50-H200 cap.
