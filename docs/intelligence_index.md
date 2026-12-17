# Intelligence index for the local-LLM leaderboard

Decision (2026-12-17): the index for
[OpenEvals/local-llm-leaderboard](https://huggingface.co/spaces/OpenEvals/local-llm-leaderboard) combines
**DeepSWE** and **PLE**, all tasks of both for now. Terminal-Bench 4.1, Terminal-Bench-Science and LHTB are
left out of the index. Tasks may be cut later (see "Cheaper subsets" below).

## Components

| Benchmark | Tasks | Attempts | Score | Grading |
|---|---|---|---|---|
| DeepSWE (`BENCHMARK=deep-swe`) | all 113 | 1 | pass rate, ×100 | hidden tests, deterministic |
| PLE (`BENCHMARK=ple`) | all 29 dev tasks | 3 | mean reward over tasks (each task: mean of its attempts), ×100 | 12 tasks by checks, 17 by a Claude Opus judge |

Index = mean of the two scores (equal weight). Every model runs with the same harness and settings per
benchmark, without extra time for slow serving. Tokens per second and GPU-hours are reported in their own
columns, so the index stays a measure of quality.

## Harness: DeepSWE moves to Pi

PLE runs with Pi (the go-to harness for local models); DeepSWE still uses terminus-2, and is to move to Pi
too. Until then the two components use different harnesses. The two DeepSWE runs with Pi so far (API
serving, timeout ×2.5, `pi-deepswe-{deepseek,qwen}` + their `-rerun`, scored over 113 with unscored = 0):

| Model | Pi | terminus-2 (leaderboard) | Difference |
|---|---|---|---|
| DeepSeek-V4.1-Flash-1214 | 76.1 | 71.7 | +4.4 |
| Qwen4-35B-A3B (FP8 API) | 46.9 | 54.9 | −8.0 |

The shifts go in opposite directions (each within ~1.5× the ±4.7-point sampling noise of a 113-task score),
so terminus-2 scores can't be converted to Pi: every leaderboard model needs a Pi run. At ~69 H200-hours per
GGUF model for all 113 tasks, the 46 current rows come to ~3,200 H200-hours (~$16k at $5/h); `index-40`
would bring that to ~1,100.

## Cost per model (measured on past runs)

- **DeepSWE, GGUF on llama.cpp (4 slots per H200, timeout ×2.5):** median agent time 122 min per task, 19%
  of trials hit the 225-min limit; jobs of ~19 tasks take a median 12.5 h, so a full run is **~69 H200-hours**
  (the leaderboard lists 86.6 h for Qwen4 Q8_0). vLLM/EXL3: ~52 h. API: median 67 min per task.
- **PLE:** API runs take a median 32 min per attempt with terminus-2 and 4.6 min with Codex; 29 × 3 with Codex
  at 29 concurrent took 98 min. For self-served models it has yet to be measured (the Pi-harness quant runs
  started 2026-12-17 will give it).

## Why the others are left out

- **LHTB:** continue-until-timeout gives every task its full 3 h, ~228 sandbox-hours per model whatever the
  model, so scores also measure serving speed; agents read the hidden grader, so every run needs a trace audit.
- **Terminal-Bench-Science:** local models score 0–14% at the 8 h limit; GGUF jobs hit the 24 h job limit
  after 8–31 tasks.
- **Terminal-Bench 4.1:** in the runs up to 2026-12-16 (default effort, ≤262k context), local models scored
  0–13.5% and 39 of 56 tasks were never passed. With mini-swe-agent at xhigh effort and 1M context, Qwen4 Q8
  passed 16/28 on a 10-task A/B subset of easier tasks (vs 4/30 at high effort, 7/30 at 262k context), so it
  could be revisited once the `tb41-1m-*` full runs finish.

## Cheaper subsets (if tasks are cut later)

Both are task sets in the profiles (`TASKS=set:NAME`, `harbor_hf.scoring --task-set NAME`):

- **DeepSWE `index-40`** (`harbor_hf/benchmarks/deep_swe.yaml`): 40 tasks stratified by pass rate (seed
  20261217). Over the 48 full terminus-2 runs: Spearman 0.92 and Pearson 0.97 with the full 113, mean
  |diff| 3.8 points (max 10.5), ~35% of the agent time (~24 H200-hours per GGUF model). Sampling noise at 40
  tasks × 1 attempt is about ±8 points.
- **PLE `no-judge`** (`harbor_hf/benchmarks/ple.yaml`): the 9 checks-graded tasks other than the three
  data-hall tasks (≈0 for every model; they reward image input). Over 16 model/harness configs: Spearman 0.93
  with all 29 and a wider spread (4.5–35.3 vs 15.2–35.3); 0.87 without data-center-site-model.

## PLE dataset revision

Google re-published the dataset on 2026-12-11 as one commit (`cff3e54`); the `9ca4de8` that earlier runs
used no longer exists. Against the task checksums in the Kimi-K3.1-Pro run's `result.json` files, all 12
checks tasks are byte-identical in `cff3e54`; the 17 judge-graded tasks differ (even after the judge
allowlist patch), so their scores from new runs may not match older ones. Branch
`claude/glm-ple-eval-continue-nryyuc` repins to `cff3e54`.

Data behind these numbers: trial timings from every run archive in `OpenEvals/deep-swe-harbor-traces` and
`OpenEvals/terminal-bench-harbor-traces` (Harbor `result.json`: phase timestamps, tokens, rewards), and the
per-task PLE tables in `docs/HANDOFF.md`.
