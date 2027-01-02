# harbor-hf-jobs

Run [Harbor](https://github.com/laude-institute/harbor) benchmarks entirely on Hugging Face: the Harbor orchestrator and
the task sandboxes run on [HF Jobs](https://huggingface.co/docs/hub/jobs-overview), and models are called through
[Inference Providers](https://huggingface.co/docs/inference-providers) or served inside the job (GGUF, EXL3, vLLM, ...).
Traces and results go to a private dataset on the Hub.

It feeds the [Local LLM Leaderboard](https://huggingface.co/spaces/OpenEvals/local-llm-leaderboard); running evals show up
on the [eval jobs monitor](https://huggingface.co/spaces/OpenEvals/eval-jobs-monitor).

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://huggingface.co/buckets/OpenEvals/hub-agent-evals-blog-figures/resolve/hub-eval-stack-hf-dark.png">
  <img src="https://huggingface.co/buckets/OpenEvals/hub-agent-evals-blog-figures/resolve/hub-eval-stack-hf-light.png" alt="Architecture: a laptop launches a CPU Job running Harbor; it reads tasks from the gated dataset, calls Inference Providers, drives agent and grader sandboxes on HF Jobs, and pushes traces and results to a private dataset. World images come from the container registry; Codex reaches the model through a relay inside the agent sandbox; graders reach only the LLM judge.">
</picture>

## Benchmarks

Each Harbor benchmark is a profile in `harbor_hf/benchmarks/`, picked with `BENCHMARK`:

| `BENCHMARK` | Benchmark | Notes |
|---|---|---|
| `deep-swe` | [DeepSWE](https://huggingface.co/datasets/datacurve/deep-swe) | [notes](docs/BENCHMARKS.md#deepswe) |
| `terminal-bench-2-1` | [Terminal-Bench 2.1](https://huggingface.co/datasets/harborframework/terminal-bench-2.1) | [profile](harbor_hf/benchmarks/terminal_bench_2_1.yaml) |
| `terminal-bench` | [Terminal-Bench 4.1](https://huggingface.co/datasets/harborframework/terminal-bench) | [notes](docs/BENCHMARKS.md#terminal-bench-41) |
| `terminal-bench-science` | [Terminal-Bench-Science](https://huggingface.co/datasets/harborframework/terminal-bench-science) | [notes](docs/BENCHMARKS.md#terminal-bench-science) |
| `ple` | [Physical-Engineering's Last Exam](https://huggingface.co/datasets/google/physical-engineerings-last-exam) | [results](docs/ple-results.md) |
| `lhtb` | [Long-Horizon Terminal-Bench 2.0](https://huggingface.co/datasets/IntelligenceLab/Long-Horizon-Terminal-Bench) | [notes](docs/LHTB.md) |

Evals that don't use Harbor live in `evals/`: AutomationBench (`evals/api/`), [HLE-Diamond](evals/hle/README.md),
[AA-Omniscience](evals/omniscience/README.md), [PerceptionBench](evals/perceptionbench/README.md) and
[IFBench](evals/ifbench/README.md).

## Run a benchmark

You need an `HF_TOKEN` with read access to the gated benchmark datasets, Inference Providers, `job.write` on the Jobs
namespace, and write access to `TRACES_REPO`. The job runs your committed code, so commit before launching.

```bash
export HF_BILL_TO=huggingface TRACES_REPO=OpenEvals/terminal-bench-harbor-traces

# Smoke test: one task, a few turns. The job prints JOB_NAME=..., then TRIAL/PROGRESS/ALERT lines
BENCHMARK=terminal-bench TASKS=fin-saccr-rwa MAX_TURNS=5 scripts/launch_job.sh

# A model through Inference Providers, with the Pi agent
BENCHMARK=terminal-bench AGENT=pi MODEL_ID=Qwen/Qwen4-35B-A3B PROVIDER=primeintellect \
  N_CONCURRENT=16 JOB_TIMEOUT=24h scripts/launch_job.sh

# A GGUF quant, served with llama-server in the same (GPU) job
BENCHMARK=terminal-bench AGENT=pi GGUF_REPO=unsloth/Qwen4-35B-A3B-GGUF GGUF_QUANT=UD-Q4_K_XL \
  N_CONCURRENT=4 JOB_TIMEOUT=24h scripts/launch_job.sh
```

`HF_BILL_TO` is the org that pays for inference, and the default namespace for the jobs. Common settings:

| Variable | Meaning |
|---|---|
| `TASKS` | `all`, a comma-separated list, or `set:NAME[:I/N]` for (part of) a task set of the profile |
| `AGENT` | `terminus-2` (default), `pi`, `codex`, `claude-code`, `mini-swe-agent`; `oracle` runs the reference solutions |
| `N_ATTEMPTS`, `N_CONCURRENT`, `MAX_TURNS` | attempts per task, parallel trials, step limit |
| `SANDBOX` | `hf-jobs` (default), `modal`, `e2b` or `daytona` ([details](docs/SANDBOX_BACKEND.md#other-sandbox-providers-modal-e2b-daytona)) |
| `GGUF_REPO`, `EXL3_MODEL`, `VLLM_MODEL`, `SGLANG_MODEL` | serve the model in the job ([details](docs/BENCHMARKS.md#serving-a-quant-inside-the-job)) |

All options are listed at the top of `scripts/launch_job.sh` and `harbor_hf/run.py`. To run the orchestrator on your own
machine, use `python -m harbor_hf.run --benchmark <name>`; `--dry-run` only prepares the tasks and prints the job config.

### Follow, score, regrade, resume

```bash
# Live per-task results, and the job's log
scripts/status.sh <JOB_NAME>
hf jobs logs <job id> --namespace huggingface

# Score one or more runs; --extra takes a task from a re-run
python -m harbor_hf.scoring --benchmark terminal-bench <JOB_NAME> [--extra <RERUN_JOB>:<task>]

# Regrade trials whose grading failed (agents are not re-run)
MODE=regrade RUN=<JOB_NAME> scripts/launch_job.sh

# Resume a killed run: same settings as the original, plus RESUME_FROM; then score both runs together
RESUME_FROM=<JOB_NAME> BENCHMARK=terminal-bench MODEL_ID=... PROVIDER=... scripts/launch_job.sh
python -m harbor_hf.scoring --benchmark terminal-bench <JOB_NAME> <RESUMED_JOB>
```

Resuming works per task: tasks that already have all their rewards are skipped, and the rest start over. Use the same
`TASKS` as the killed run and the exact job name; a name without a `results/<job>.json` skips nothing. What counts as a
model failure and what stays ungraded is in [docs/infra_failures_grading.md](docs/infra_failures_grading.md).

### What a run writes

| Path in `TRACES_REPO` | Written |
|---|---|
| `traces/<job>/<trial>.jsonl` | as each trial finishes ([Session Trace format](https://huggingface.co/docs/hub/en/session-traces-format), reward in the header) |
| `results/<job>.json` | after each finished trial: per-task rewards, means, errors |
| `runs/<job>.tar.gz` | at the end: the full Harbor job dir |
| `runs/<job>__regraded-<time>.tar.gz` | by a regrade job |

Traces contain benchmark task files, some of them gated, so uploads only go to **private** datasets; a public one is refused.

## Add a benchmark

Write `harbor_hf/benchmarks/<name>.yaml`: where the tasks come from (at a pinned revision), sandbox and agent defaults,
scoring, and the traces dataset. The docstring of `harbor_hf/benchmark.py` explains every field. Check it with
`python -m harbor_hf.run --benchmark <name> --tasks <one task> --dry-run`, then run one task. The runner stops if a task
needs something the sandboxes can't do (e.g. docker-compose); `SKIP_UNSUPPORTED=1` runs the others.

## Code layout

| Path | What |
|---|---|
| `harbor_hf/run.py`, `benchmark.py`, `benchmarks/` | The runner and the benchmark profiles |
| `harbor_hf/hf_jobs.py`, `hf_*.py`, `registry.py` | The HF Jobs sandbox backend ([how it works](docs/SANDBOX_BACKEND.md)) |
| `harbor_hf/scoring.py`, `grading.py`, `audit.py`, `regrade.py` | Scoring, grading rules, trace audit, regrades |
| `harbor_hf/live.py`, `traces.py`, `upload.py` | Uploading traces and results |
| `harbor_hf/models.yaml` | Every leaderboard model and how it is served |
| `scripts/launch_job.sh`, `serve_*.sh` | Launching a run; serving a model inside it |
| `scripts/gpu_queue.py`, `queue_suites.py` | The queue that keeps the GPU budget busy |
| `scripts/build_*_json.py`, `space_*.py` | Leaderboard data files and page patches |
| `scripts/verify/` | `python -m scripts.verify`: read-only check of the GPU caps, the queue and each job's setup |

## Tests

```bash
uv sync --locked --python 3.12
HF_HUB_OFFLINE=1 uv run --no-sync python -m pytest -q tests
```

No Hub token or GPU needed. GitHub Actions runs the same suite on pull requests and on pushes to `main`.

## More docs

- [PLAN.md](PLAN.md): current state, open work and decisions. [AGENTS.md](AGENTS.md): rules for agents, GPU caps included.
- [Leaderboard rules](docs/LEADERBOARD_RULES.md) and [building the leaderboard](docs/LEADERBOARD_BUILD.md), including how to
  add a model.
- [Benchmark notes](docs/BENCHMARKS.md), [sandbox backend](docs/SANDBOX_BACKEND.md) and
  [GPU queue handoff](docs/QUEUE_HANDOFF.md).
- [MLX models on a Mac](docs/MLX.md) (experimental).
