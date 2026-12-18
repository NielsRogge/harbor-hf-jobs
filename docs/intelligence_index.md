# Intelligence index for the local-LLM leaderboard

The index for [OpenEvals/local-llm-leaderboard](https://huggingface.co/spaces/OpenEvals/local-llm-leaderboard)
measures **local models** (GGUF and MLX quants that run without an API), like Artificial Analysis's index.
Local models are slow to serve, so it uses benchmarks that are quick to rerun when a new model or quant
comes out. `PLAN.md` has the schedule, who runs what and the GPU caps; this doc records the design and the
evidence behind it. Status as of 2026-12-18.

## Components

| Benchmark | Tasks | Harness | Attempts | Score | Status |
|---|---|---|---|---|---|
| DeepSWE-40 (`BENCHMARK=deep-swe`) | 40 of 113 (`harbor_hf/benchmarks/subsets/deep-swe-40.txt`) | Pi | 1 | pass rate ×100 | running for every leaderboard row (suite `deepswe40-pi`) |
| PLE (`BENCHMARK=ple`) | all 29 dev tasks | Pi | 1 | mean reward over tasks ×100 | done for 37 rows; on the Space as a column |
| Terminal-Bench 2.1 (`BENCHMARK=terminal-bench-2-1`) | all 89 | Pi | 1 | pass rate ×100 | pilot on 2 quants (see below) |

Every model runs with the same harness and settings per benchmark: Pi 1.10.0, a 262k context window, and
`TIMEOUT_MULTIPLIER=2.5` for self-served models. Tokens per second and GPU-hours are reported in their own
columns, so the index stays a measure of quality.

## Versions

| Version | Index = mean of | Notes |
|---|---|---|
| v0 | DeepSWE-113 (terminus-2) + PLE (Pi) | the runs already on the leaderboard |
| v1 | DeepSWE-40 (Pi) + PLE (Pi) | all Pi; keep the DeepSWE-113 column for reference and publish the change from v0 |
| v2 | DeepSWE-40 + PLE + Terminal-Bench 2.1 (all Pi) | if the TB 2.1 pilot passes |

Equal weights per benchmark, as in Artificial Analysis's index; rows missing a benchmark show no index.
**Open question:** whether PLE should get equal weight, since it barely separates quants (below).

## Harness: Pi

Pi ([pi.dev](https://pi.dev); native MCP, automatic context compaction) is the default harness for every
component, replacing terminus-2 and mini-swe-agent (`harbor_hf/pi_agent.py`, `AGENT=pi`).

Scores don't carry over from terminus-2 to Pi. On DeepSWE (API serving, timeout ×2.5, all 113 tasks):

| Model | Pi | terminus-2 (leaderboard) | Difference |
|---|---|---|---|
| DeepSeek-V4.1-Flash-1214 | 76.1 | 71.7 | +4.4 |
| Qwen4-35B-A3B (FP8 API) | 46.9 | 54.9 | −8.0 |

The shifts go in opposite directions, each within ~1.5× the ±4.7-point sampling noise of a 113-task score,
so every leaderboard model needs its own Pi run.

Self-served models sometimes end a turn with reasoning only: no text and no tool call. Pi used to end the
run there, unfinished. Since commit 4600cf6 it continues such a run with a nudge, up to `PI_EMPTY_NUDGES` (3)
times. Runs from before the fix are rerun (suite `deepswe40-pi-fix`).

## DeepSWE-40

`subsets/deep-swe-40.txt` was chosen from the 48 DeepSWE runs on the leaderboard (113 tasks each):

1. Drop tasks that fewer than 3% or more than 95% of runs pass.
2. Sort the rest by pass rate into 5 bins.
3. Take the 8 tasks with the highest item-rest correlation from each bin.

On held-out models (20 random 24/24 splits) it tracks the full scores with Pearson 0.973 and Kendall τ 0.868,
against 0.961 and 0.831 for a random 40. It takes about 35% of the agent time of all 113 tasks: roughly
24 H200-hours per GGUF model instead of ~69.

The `index-40` task set in `harbor_hf/benchmarks/deep_swe.yaml` came first: stratified random, Spearman
0.92 with the full 113. It is superseded by `deep-swe-40.txt`.

## PLE: barely separates quants of one model

On 35 rows with both scores:

| | Range | Std across rows | Noise of 1 run | Std / noise |
|---|---|---|---|---|
| DeepSWE (113, terminus-2) | 11.5–60.2 | 16.0 | 4.4 | 3.7 |
| PLE (29, Pi, 1 attempt) | 13.6–26.0 | 3.4 | 2.1 | 1.6 |

Across the Qwen4-35B-A3B quants alone, DeepSWE has a std of 11.3 against 3.2 for PLE. The two rank the rows
with Spearman 0.78.

Why PLE's range is narrow here:

- **One model.** 30 of the 37 scored rows are quants or fine-tunes of Qwen4-35B-A3B. On the dataset's Hub
  leaderboard, Qwen4-35B-A3B scores 24.8–27.7 with other harnesses. That leaderboard spans 0.7–35.3 because
  it mixes older models (Llama-4 Maverick 0.7, gpt-oss-120b 3.8) with current ones.
- **Partial credit.** The 14 rubric tasks give credit for a plausible memo even to a broken quant: the best
  row scores 34 on them and Qwen4 UD-IQ1_S still scores 28.
- **Floor.** On the 15 checks tasks, most runs score under 0.4 per task. Two tasks (data-center-site-model,
  data-hall-mep-routing-offset) score 0 for every run.
- **Harness.** On the Hub leaderboard the same model moves 6–10 points between harnesses (Inkling-2-Small:
  33.5 with Codex, 23.1 with terminus-2), about the width of our Qwen4 quant range.

PLE measures a second skill (engineering) and should spread more as distinct model families are added, but
DeepSWE does most of the work of separating quants.

**One attempt:** across the API configs, one attempt differs from the 3-attempt score by a median 1.1 points
(90th percentile 3.0) and ranks them with Spearman 0.95. A run with a self-served Qwen takes about 9–10 h.
Per-task Pi times range from 10 to 145 min; the slowest are the checks and data-hall tasks.

**On the Space:** a "PLE score" column next to the DeepSWE pass rate, read from the Space's `ple.json`. The
page merges it into the `results.json` rows when it loads, so rebuilding `results.json` keeps it. Rows with
fewer than 27 of 29 tasks scored show "running (n/29)".

## Terminal-Bench: 2.1 instead of 4.1

**TB 4.1 nearly floors for local models.** The `tb41-full-*` runs (mini-swe-agent, 1 attempt, 53 tasks,
updated through 2026-12-17) score 0–15.4%:

- Only 9 of 53 tasks were solved by any config. Six configs scored 0%, among them Qwen4 Q8_0 and NVFP4.
- The order is noise: Qwen4 Q4 8.0%, Q2 3.2%, Q8 0%. The noise of one run is ±5–7 points.
- 177 of 631 finished trials (28%) errored, mostly with ContextWindowExceeded.

The setup matters more than the model on 4.1: in a 10-easy-task A/B, Qwen4 Q8_0 went from 4/30 to 16/28
with xhigh effort and a 1M context. The last mini-swe-agent TB 4.1 runs were cancelled on 2026-12-18. The
`ctx-ab-pi2` runs (Pi, 262k vs 1M) continue, to settle whether 262k plus compaction is enough.

**Terminal-Bench 2.1** (`harborframework/terminal-bench-2.1`, pinned commit 3e235df):

- **Scores mid-range.** On its Hub leaderboard, local-sized models score 25–75%: Ornith 9B 43–47, Flint
  v1.1 64.5, Qwen3.8-27B 73, Jah-8.0 26B 71.6 with Pi. Frontier models reach 93%.
- **Runs on HF sandboxes.** All 89 tasks: no docker-compose, no GPU, no separate verifier, and each names a
  prebuilt public image.
- **Cheap.** Agent limits are mostly 15–30 min (48 tasks at 15, 17 at 30, 13 at 60, two over 1 h).
- **Caveat:** it is public and older, so newer models may have trained on it.

**Pilot (launched 2026-12-18):** Pi, 1 attempt, all 89 tasks, 4 slots, timeout ×2.5:

| Run | Job | Flavor |
|---|---|---|
| `tb21-pilot-pi-qwen4-q8-0` (unsloth Qwen4-35B-A3B Q8_0) | `6b24ecb5ecc075d8acbb1af5` | rtx-pro-6000 |
| `tb21-pilot-pi-qwen4-ud-iq1-s` (UD-IQ1_S) | `6b24eee30b2303e815911aa9` | h200 |

TB 2.1 goes into the index if Q8_0 scores above 20% and the gap between Q8_0 and UD-IQ1_S is well over
the noise of one run (about ±5 points). Then a `tb21-pi` suite runs every leaderboard row; a 40-task subset
can be cut later, the same way as DeepSWE-40.

## Left out

- **LHTB:** continue-until-timeout gives every task its full 3 h, about 228 sandbox-hours per model whatever
  the model, so scores also measure serving speed. Agents also read the hidden grader, so every run needs a
  trace audit.
- **Terminal-Bench-Science:** local models score 0–14% at the 8 h limit, and GGUF jobs hit the 24 h job
  limit after 8–31 tasks.
- **Terminal-Bench 4.1:** see above.

## Cost per model (measured on past runs)

- **DeepSWE, GGUF on llama.cpp** (4 slots per H200, timeout ×2.5):
  - median agent time is 122 min per task, and 19% of trials hit the 225-min limit;
  - all 113 tasks take ~69 H200-hours, and the 40-task subset ~24;
  - vLLM/EXL3 take ~52 h, and API runs a median 67 min per task.
- **PLE with Pi, self-served:** about 9–10 h per run.

## PLE dataset revision

Google re-published the dataset on 2026-12-11 as one commit (`cff3e54`); the `9ca4de8` that earlier runs
used no longer exists. Compared with the task checksums in the Kimi-K3.1-Pro run's `result.json` files:

- the 12 checks tasks are byte-identical in `cff3e54`;
- the 17 judge-graded tasks differ, even after the judge allowlist patch, so their scores from new runs may
  not match older ones.

Branch `claude/glm-ple-eval-continue-nryyuc` repins to `cff3e54`.

## Cheaper PLE subset

**`no-judge`** (`harbor_hf/benchmarks/ple.yaml`, `TASKS=set:no-judge`): the 9 checks-graded tasks other than
the three data-hall tasks, which score ≈0 for every model. Over 16 model/harness configs it ranks models like
all 29 (Spearman 0.93). It is not used: on the self-served rows it ranks with Spearman 0.45 against DeepSWE,
and its std / noise ratio (1.5) is no better than all 29 tasks.

Data behind these numbers:

- trial timings and rewards from every run archive in `OpenEvals/deep-swe-harbor-traces`,
  `OpenEvals/terminal-bench-harbor-traces` and `OpenEvals/ple-harbor-traces` (Harbor `result.json`);
- the dataset Hub leaderboards;
- the per-task PLE tables in `docs/HANDOFF.md`.
