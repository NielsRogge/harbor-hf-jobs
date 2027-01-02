# Benchmark notes

Setup, supported tasks and grading notes per benchmark. For how to launch, follow, score and resume a run, see the
[README](../README.md). The pinned revisions and defaults are in the profiles, `harbor_hf/benchmarks/*.yaml`.
LHTB has its own page: [LHTB.md](LHTB.md).

## Terminal-Bench 4.1

`scripts/run_terminal_bench.sh` runs the Hub mirror
[`harborframework/terminal-bench`](https://huggingface.co/datasets/harborframework/terminal-bench)
pinned to a release tag (`TB_REVISION`, default `v4.1.0`), with terminus-2 and a model
through Inference Providers (default
[`thinkingmachines/Inkling-2-Mini`](https://huggingface.co/thinkingmachines/Inkling-2-Mini)
on `deepinfra`; `primeintellect` also serves it).

```bash
export HF_BILL_TO=huggingface TRACES_REPO=OpenEvals/terminal-bench-harbor-traces

# Smoke test: one task, a few turns
BENCHMARK=terminal-bench TASKS=fin-saccr-rwa MAX_TURNS=5 scripts/launch_job.sh

# Full run of every task the backend supports, 3 attempts each
BENCHMARK=terminal-bench N_ATTEMPTS=3 N_CONCURRENT=16 MAX_TURNS=150 JOB_TIMEOUT=24h \
  scripts/launch_job.sh
```

By default every task that `python -m harbor_hf.compat <tasks dir>` accepts runs, and the others are skipped. Our
leaderboard runs the 50 tasks in `harbor_hf/benchmarks/subsets/terminal-bench-4.1-50.txt` with Pi (`AGENT=pi`). Of the 66 tasks in v4.1.0, **53** run on this backend. Ten of them need a workaround,
set in `harbor_hf/benchmarks/terminal_bench.yaml`:

| Workaround | Tasks |
|---|---|
| private prebuilt image (`scripts/build_terminal_bench_image.sh`, kaniko in an HF Job): multi-stage build or `RUN` heredoc; for data-anonymization and vpp-loss-divergence also the verifier | data-anonymization, mp-checkpoint-consolidation, risk-scorer-replay, vpp-loss-divergence |
| public root copy of the `mambaorg/micromamba` base (`scripts/root_base_image.sh`) | freecad-impeller, freecad-platform-drawing, freecad-spring-clip |
| GPU flavor (`h200` for their H100) | fp8-rmsnorm-gemm, jax-speedrun-gpu, math-eval-grader |

To rebuild the images for another release: `scripts/build_terminal_bench_image.sh <task> [task|verifier] <tag>`.
13 tasks are skipped:

| Why | Tasks |
|---|---|
| docker-compose sidecar services (11) | ctr-optimization, cumulative-layout-shift, freight-dispatch-shift, heat-pump-warranty, intrastat-meldung, kv-live-surgery, legacy-utility-triage, live-database-cutover, medical-claims-processing, nextjs-performance, payments-pipeline-fix |
| verifier chowns to arbitrary uids, which sandboxes can't map (1) | vba-userform-port |
| verifier's isolated benchmark worker fails its setup in a sandbox (1) | distributed-dedup |

`AGENT=oracle` runs the tasks' reference solutions instead of a model: a check that each
environment builds and its grader passes a correct solution.

A score over the 53 tasks is therefore **not** comparable to the official 66-task
leaderboard, and terminus-2 is one harness among several. Terminal-Bench data is Apache-2.0
but carries a "never in training corpora" canary; traces still go to a private dataset.

## Terminal-Bench-Science

`BENCHMARK=terminal-bench-science` runs [`harborframework/terminal-bench-science`](https://huggingface.co/datasets/harborframework/terminal-bench-science)
(gated: accept its terms with the account whose token runs the jobs) pinned to a release tag
(`TBS_REVISION`, default `v0.1.0`, 70 tasks). Tasks sit under `tasks/<domain>/<field>/<task>/`; the
profile sets `source.nested: true`, so they are selected by their leaf name (`TASKS=symbolic-regression,...`).
Every task gives the agent 8 hours with internet access and grades in a separate verifier
environment (mostly no-network) from the artifacts the agent leaves behind. Agent settings follow
the `deep-swe` profile (`REASONING_EFFORT`, `INTERLEAVED_THINKING`, GGUF/vLLM serving).

```bash
export HF_BILL_TO=huggingface TRACES_REPO=OpenEvals/terminal-bench-science-harbor-traces

# Reference solutions on every supported task (CPU sandboxes only): checks the grading here
BENCHMARK=terminal-bench-science AGENT=oracle N_CONCURRENT=20 scripts/launch_job.sh

# One model, every supported task; scripts/tbs_fanout.sh launches the whole model comparison
BENCHMARK=terminal-bench-science MODEL_ID=Qwen/Qwen4-35B-A3B PROVIDER=primeintellect \
  N_CONCURRENT=20 JOB_TIMEOUT=24h scripts/launch_job.sh
```

Of the 70 tasks, **63** run on this backend; 7 are skipped:

| Why | Tasks |
|---|---|
| docker-compose sidecar services (5) | inverse-lithography, longitudinal-clinical-agent, noisy-blackbox-optimization, protein-active-learning, tamp-skill-planning |
| verifier empties `/tmp`, where the sandbox's `/tmp/termination-log` mount can't be removed (1) | rdkit-ic-constraints |
| upstream Dockerfile doesn't build: conflicting `lightglue` URLs (1) | animal-reid |

The 7 multi-stage tasks that build (6 agent images, 2 verifier images; rdkit-ic-constraints is one
of them) run from images built once per release with `scripts/build_tbs_image.sh <task>
<environment|tests>` (kaniko in an HF Job, pushed to private `cr.hf.co/openevals/tbs-<task>-<env>:<rev>`);
the profile's `HF_JOBS_IMAGE_TEMPLATE` points at them. The 6 that run score 1.0 with their
reference solutions.

The agent has internet and the source repo, with reference solutions, is public on GitHub, so
check passing trials' traces for fetches of it before trusting a score.

Results so far: [tbs_results.md](tbs_results.md) (8 h limit, interim) and the 2.5× follow-up plan
[tbs_timeout_followup.md](tbs_timeout_followup.md) (`scripts/tbs_followup.sh`).

## DeepSWE

`BENCHMARK=deep-swe` runs [`datacurve/deep-swe`](https://huggingface.co/datasets/datacurve/deep-swe)
(gated, 113 tasks, Harbor format) at a pinned revision. All 113 tasks run on this backend: each starts
from its prebuilt `public.ecr.aws` image, with no network, 2 CPUs / 8 GB, 90 minutes for the agent.
The official leaderboard uses Pier + mini-swe-agent; here the default harness is
terminus-2, and our leaderboard runs all 113 tasks with Pi (`AGENT=pi`).

Grading: Landlock blocks TCP by port, so it also blocks localhost, which many DeepSWE tests use
(servers they start, MongoDB) and Docker/Modal allow. The profile sets `HF_JOBS_VERIFIER_NETWORK=public`:
the agent stays without network and the verifier runs unconfined. Three tasks can't be passed as
published (their existing tests fail in the image at the base commit: polars >= 1.40, a stale
langchain snapshot; datacurve-ai/deep-swe#11, #17, #30). `harbor_hf/benchmarks/deep_swe.py` fixes
them in the grading phase (profile `prepare`). With both, the reference solutions (`AGENT=oracle`)
pass all tasks except a flaky timing test (happy-dom-abort-pending-body-read, 2 of 3 runs). Runs
started before these fixes are scored with `--exclude-set legacy-grading` (91 tasks). `AGENT=nop`
changes nothing, which shows whether a task's existing tests pass at the base commit. `TIMEOUT_MULTIPLIER` scales the agent and verifier
timeouts (2.5 for llama.cpp quants at 4 slots per GPU, which otherwise run out of time).

Because the verifier has network, an agent could leave code behind that fetches the upstream fix
during grading (it cannot reach the internet itself: the agent phase stays confined).
`harbor_hf/audit.py` scans the commands in each passing trial's trace for that: a file written
with a download from a code host or registry, a dependency manifest pointed at a git URL, a
test/install hook (conftest.py, sitecustomize.py, *.pth, package.json scripts, ...) that uses
the network, or an agent-phase request that got an answer. Scoring runs it for DeepSWE (profile
`scoring.audit: true`; `--no-audit` skips it) and lists flagged trials for manual review, with
the score if they were invalid. On the runs up to 2026-12-11 (733 trials) nothing was flagged;
the model does probe GitHub/registries with curl in about a quarter of trials, and every probe failed.

The leaderboard used to run 40-task subsets (`harbor_hf/benchmarks/subsets/deep-swe-40.txt`, and before it the profile's
`index-40` task set). Both are superseded; see [intelligence_index.md](intelligence_index.md).

`AGENT=oracle` runs each task's `solution/solve.sh` instead of a model: a cheap check (CPU sandboxes
only) of which tasks this backend grades correctly.

## Serving a quant inside the job

To evaluate a GGUF quant, set `GGUF_REPO` and `GGUF_QUANT` (the quant's folder in the repo). The
run job then uses a pinned llama.cpp CUDA image (`LLAMA_IMAGE`) on a GPU flavor (`JOB_FLAVOR`,
default `h200`), downloads the quant, starts `llama-server`, and points the
harness at it through `MODEL_BASE_URL` instead of the HF router. Agents that run inside the sandbox (Pi, Codex,
Claude Code, mini-swe-agent) reach it through an authenticated port of the job.

```bash
export HF_BILL_TO=huggingface TRACES_REPO=OpenEvals/deep-swe-harbor-traces

# Smoke test: one task, the 1-bit quant
BENCHMARK=deep-swe TASKS=abs-stepped-slices GGUF_REPO=unsloth/Qwen4-35B-A3B-GGUF GGUF_QUANT=UD-IQ1_S \
  N_CONCURRENT=1 JOB_TIMEOUT=3h scripts/launch_job.sh

# All tasks, 4 parallel slots on one GPU (LLAMA_PARALLEL defaults to N_CONCURRENT); split TASKS
# across several jobs so each finishes inside the 24h cap
BENCHMARK=deep-swe GGUF_REPO=unsloth/Qwen4-35B-A3B-GGUF GGUF_QUANT=UD-Q4_K_XL \
  N_CONCURRENT=4 TIMEOUT_MULTIPLIER=2.5 JOB_TIMEOUT=24h scripts/launch_job.sh

# Score, with the trace audit (runs started before the 2026-12-10 grading fixes: add --exclude-set legacy-grading)
python -m harbor_hf.scoring --benchmark deep-swe <run> [<run> ...]
```

`LLAMA_CTX` is the context per slot (default 262144; keep the profile's `MAX_INPUT_TOKENS`,
default 196608, below it). `LLAMA_SAMPLING` defaults to Qwen's thinking-mode recommendation;
`LLAMA_ARGS` adds llama-server flags. Every 5 minutes (`LLAMA_METRICS_INTERVAL`) the job log
gets a `LLAMA_METRICS` line with generation and prompt tok/s, requests in flight and generation tok/s
per request. `LLAMA_BENCH=1` runs `scripts/bench_llama.py` instead of a benchmark: per-request
generation speed at 1 and 8 concurrent requests with 32k and 128k-token prompts already cached (compare with the
providers' per-request throughput on the router). `MODEL_BASE_URL` also works on its own with any
OpenAI-compatible endpoint (`MODEL_API_KEY` is sent as the key).
