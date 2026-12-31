# harbor-hf-jobs

Run [Harbor](https://github.com/laude-institute/harbor) benchmarks entirely on Hugging Face:
task sandboxes on [HF Jobs](https://huggingface.co/docs/hub/jobs-overview), models through
[Inference Providers](https://huggingface.co/docs/inference-providers), and the Harbor
orchestrator itself in a CPU Job. Each benchmark is a small profile
(`harbor_hf/benchmarks/<name>.yaml`) run by one runner: [Physical-Engineering's Last Exam](https://huggingface.co/datasets/google/physical-engineerings-last-exam)
(`ple`), [Long-Horizon Terminal-Bench 2.0](https://huggingface.co/datasets/IntelligenceLab/Long-Horizon-Terminal-Bench)
(`lhtb`, see `docs/LHTB.md`) and [Terminal-Bench](https://huggingface.co/datasets/harborframework/terminal-bench)
(`terminal-bench`, see [Terminal-Bench](#terminal-bench)), [Terminal-Bench-Science](https://huggingface.co/datasets/harborframework/terminal-bench-science)
(`terminal-bench-science`, see [Terminal-Bench-Science](#terminal-bench-science)) and [DeepSWE](https://huggingface.co/datasets/datacurve/deep-swe)
(`deep-swe`, see [DeepSWE and GGUF quants](#deepswe-and-gguf-quants)).

## Workflow

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://huggingface.co/buckets/OpenEvals/hub-agent-evals-blog-figures/resolve/hub-eval-stack-hf-dark.png">
  <img src="https://huggingface.co/buckets/OpenEvals/hub-agent-evals-blog-figures/resolve/hub-eval-stack-hf-light.png" alt="Architecture: a laptop launches a CPU Job running Harbor; it reads tasks from the gated dataset, calls Inference Providers, drives agent and grader sandboxes on HF Jobs, and pushes traces and results to a private dataset. World images come from the container registry; Codex reaches the model through a relay inside the agent sandbox; graders reach only the LLM judge.">
</picture>

## Layout

| Path | What |
|---|---|
| `harbor_hf/hf_jobs.py` | Harbor environment backed by `huggingface_hub.Sandbox` (`--env harbor_hf.hf_jobs:HFJobsEnvironment`) |
| `harbor_hf/hf_exec.py` | Stream short commands and poll detached commands |
| `harbor_hf/hf_network.py` | Network policy helpers and sandbox proxy scripts |
| `harbor_hf/hf_flavors.py` | CPU and GPU selection for compatibility checks and sandbox creation |
| `harbor_hf/dockerfile_replay.py` | Dockerfile stage selection, build state and variable expansion |
| `harbor_hf/agent_install.py` | Agent installation scripts for HF Jobs and Modal |
| `harbor_hf/traces.py` | Harbor trajectory (ATIF) → Hub [Session Trace format](https://huggingface.co/docs/hub/en/session-traces-format) |
| `harbor_hf/upload.py` | Upload traces + a run archive to a **private** dataset; never overwrites other files |
| `harbor_hf/live.py` | During a run: push each finished trial's trace + `results/<job>.json` |
| `harbor_hf/regrade.py` | Re-run only the verifier for trials whose grading failed, from saved artifacts |
| `harbor_hf/benchmark.py` | Benchmark profiles: task source + pinned revision, prepare hook, sandbox defaults, agent defaults, scoring, traces repo |
| `harbor_hf/benchmarks/` | The profiles (`ple.yaml`, `lhtb.yaml`, `terminal_bench.yaml`, `deep_swe.yaml`) and their prepare hooks (`ple.py`: judge allowlist; `lhtb.py`: LHTB's continue-until-timeout harness and URL filter) |
| `harbor_hf/run.py` | Runs any profile: fetch tasks, prepare, write the Harbor job config, run, stream traces |
| `harbor_hf/scoring.py` | Score runs from `results/<job>.json`: mean over tasks or solved@threshold, with subsets and re-run merging |
| `harbor_hf/audit.py` | Scan passing trials' traces for fetching the solution from outside (run by scoring when the profile sets `scoring.audit`) |
| `scripts/launch_job.sh` | Starts a run (`MODE=run`, `BENCHMARK=...`) or a regrade (`MODE=regrade`) in an HF CPU Job |
| `scripts/serve_llama.sh` | With `GGUF_REPO`/`GGUF_QUANT`: serve a GGUF quant with llama-server in the (GPU) run job, then run the benchmark against it (`MODEL_BASE_URL`) |
| `scripts/mlx/` | MLX rows (`engine: mlx`) on a shared Mac, run from a machine on its tailnet: `serve_mlx.sh` (on the Mac), `run_mlx_eval.sh`, `speed_probe.sh` (`harbor_hf/mlx_run.py`); see [docs/MLX.md](docs/MLX.md) |
| `scripts/run_benchmark.sh` | What the run job executes (`python -m harbor_hf.run`); `run_ple.sh`, `run_lhtb.sh` and `run_terminal_bench.sh` set `BENCHMARK` and call it |
| `harbor_hf/image_files.py` | Pulls files out of public registry images for `COPY --from=<image>` (no Docker) |
| `harbor_hf/compat.py` | Lists which tasks of a dataset the backend can run, and why not the others |
| `scripts/regrade_job.sh` | Regrades a run from its archive in the dataset (what the regrade job executes) |
| `scripts/status.sh` | Orchestrator jobs, running sandboxes, and a run's live per-task results |
| `scripts/build_world_image.sh` | Build a PLE world task's multi-stage image with kaniko in an HF Job → private `cr.hf.co` |
| `harbor_hf/registry.py` | Run a private `cr.hf.co` image in a sandbox (Jobs can't pull it): build layers applied on the public base |
| `harbor_hf/probe_world.py` | Start a world image in a sandbox: startup time, listening ports, confined startup check |
| `harbor_hf/score.py` | PLE shortcut for `harbor_hf.scoring --benchmark ple` (kept for existing commands) |
| `evals/ifbench/` | Standalone IFBench eval through Inference Providers (no Harbor, no sandboxes); see its README |

## How the sandbox backend works

- **No image builds.** The sandbox starts from the Dockerfile's `FROM` image and the
  Dockerfile is replayed inside it (`RUN`, `ENV`, `ARG`, `WORKDIR`, `USER`, local
  `COPY`/`ADD`, `SHELL`). `COPY --from=<image>` (e.g. `ghcr.io/astral-sh/uv@sha256:… /uv`)
  pulls those paths from the registry on the orchestrator and uploads them. `$VAR` in
  `ENV` sees the base image's environment; `COPY` wildcards are expanded. Anything else
  (multi-stage, `COPY --from=<stage>`, remote `ADD`, `RUN --mount`) fails.
- **Users.** A sandbox runs as the image's default user and can't become root, nor chown to
  uids outside a limited range (`tar` in builds runs with `--no-same-owner`). A Dockerfile that
  starts from a non-root base and switches to `USER root` replays from a public copy of the base
  whose default user is root (`scripts/root_base_image.sh`, mapped with `HF_JOBS_BASE_IMAGES`).
- **Sizing.** The cheapest CPU flavor covering the task's cpus/memory (`HF_JOBS_FLAVOR` overrides).
  A task with `gpus` gets the cheapest GPU flavor with that many GPUs of an accepted model
  (`gpu_types`; HF Jobs has no H100, so H100 maps to the H200, the same Hopper chip);
  `HF_JOBS_GPU_FLAVOR` overrides.
- **Network.** HF sandboxes have no `NET_ADMIN` and can't create network namespaces, so
  `no-network` is enforced with **Landlock** (kernel ≥ 6.7): every command after the build runs
  with outbound TCP `connect` denied, inherited by children and irreversible, even for root.
  terminus-2's tmux shell is started under it, and tmux is pre-installed during the build.
  Limits: UDP is not blocked; TCP to localhost is blocked too.
- **Files.** Directory transfers are tar archives through the Sandbox file API.
- **World tasks (prebuilt images).** The 12 PLE world tasks have multi-stage Dockerfiles; they
  run from images built by `scripts/build_world_image.sh` (`HF_JOBS_IMAGE_TEMPLATE`). HF Jobs
  can't pull private `cr.hf.co` images, so the sandbox starts from the public base and applies
  the build layers itself with a short-lived pull-only token (`harbor_hf/registry.py`). The
  task's healthcheck starts the apps; apps, agent and collect hook share one Landlock
  confinement that allows TCP only to the apps' loopback ports (`HF_JOBS_SERVICE_PORTS`, never
  80/443). Landlock filters ports, not addresses, so this isolation is weaker than `no-network`.
  `{kind}` in the template is `task` (environment/) or `verifier` (tests/), so multi-stage
  graders can be prebuilt too. On a base without `python3` (e.g. `ubuntu`), the orchestrator
  downloads the layers and uploads them to the sandbox instead.

## Tests

GitHub Actions runs the unit suite on pull requests and pushes to `main`. To reproduce it locally with [uv](https://docs.astral.sh/uv/), run

```bash
uv sync --locked --python 3.12
HF_HUB_OFFLINE=1 uv run --no-sync python -m pytest -q tests
```

The tests use local fixtures and mocks. They require no Hub token or GPU.

## Verify

`python -m scripts.verify` checks, read-only, that every GPU in our caps is busy with no idle eval jobs, that every
running or queued eval is worth running by our rules, and that each job's setup is right; it prints PASS/WARN/FAIL per
check and exits 1 on a FAIL. It is the `verify` skill (`.claude/skills/verify/SKILL.md`, rules in `RULES.md` there).

## Run

Token (`HF_TOKEN`) needs: read access to public gated repos (and PLE access), Inference
Providers, `job.write` on the Jobs namespace, and repo write there if `TRACES_REPO` is set.

Everything runs in HF Jobs; the committed code is shipped to the job as an archive (no
GitHub access needed), so commit before launching.

```bash
export HF_BILL_TO=huggingface TRACES_REPO=OpenEvals/ple-harbor-traces

# A run: the job prints JOB_NAME=..., then TRIAL/PROGRESS/ALERT lines as trials finish
BENCHMARK=ple MODEL_ID=tencent/Hy4 PROVIDER=deepinfra TASKS=all N_ATTEMPTS=3 N_CONCURRENT=29 \
  MAX_TURNS=150 scripts/launch_job.sh
# codex instead of terminus-2 (the PLE leaderboard harness)
BENCHMARK=ple AGENT=codex MODEL_ID=... PROVIDER=... TASKS=all N_ATTEMPTS=3 scripts/launch_job.sh

# Score one or more runs (re-runs of infrastructure failures via --extra JOB:task)
python -m harbor_hf.scoring --benchmark ple <JOB_NAME> [--extra <RERUN_JOB>:<task>]
# What counts as a model failure and what stays ungraded: docs/infra_failures_grading.md

# Follow it without downloading anything
scripts/status.sh <JOB_NAME>
hf jobs logs <job id> --namespace huggingface

# Regrade trials whose grading failed (agents are not re-run)
MODE=regrade RUN=<JOB_NAME> scripts/launch_job.sh

# Resume a killed or evicted run: same settings, plus the earlier run(s); runs only the tasks
# without N_ATTEMPTS rewards in their results/<job>.json, then prints the scoring command
RESUME_FROM=<JOB_NAME>[,<JOB_NAME>...] BENCHMARK=ple MODEL_ID=... PROVIDER=... TASKS=all \
  N_ATTEMPTS=3 scripts/launch_job.sh
python -m harbor_hf.scoring --benchmark ple <JOB_NAME> <RESUMED_JOB>
```

Resuming works per task, not per agent step. A run uploads each trial to `TRACES_REPO` as it
finishes, so a killed job loses only the trials still in flight, and those start over. Trials
without a reward (infra errors, the kill itself) count as not done, and a task with only some of
its attempts runs again for all of them (the resumed run then wins for it in scoring). Use the
same `TASKS` as the killed run, e.g. its partition of a split run, so tasks another job is still
running aren't started twice. Pass the job names exactly: a name with no `results/<job>.json`
(typo, or no trial finished) skips nothing.

`scripts/run_benchmark.sh` (or `python -m harbor_hf.run --benchmark <name>`) also works locally
(Harbor on your machine, sandboxes on HF Jobs); `--dry-run` fetches and prepares the tasks and
prints the Harbor job config without running anything.

## Adding a benchmark

Write `harbor_hf/benchmarks/<name>.yaml` (see the docstring of `harbor_hf/benchmark.py`):

- `source`: a Hub repo with `<tasks_dir>/<task>/task.toml` at a pinned `revision` (commit or tag),
  or a Harbor Hub dataset (`type: harbor_hub`), or a local path.
- `prepare` (optional): a Python hook that edits the downloaded tasks, e.g. PLE's judge allowlist.
- `sandbox`: defaults for the backend's `HF_JOBS_*` settings (prebuilt image template, service ports).
- `agents`: per-harness defaults (`terminus-2`, `codex`; an `import_path` for a custom agent class).
- `scoring`: `mean` (mean over tasks) or `solved` (tasks with reward >= `threshold`), plus subsets.
- `traces`: the private dataset for traces and results, and the job-name prefix.

Check it with `python -m harbor_hf.run --benchmark <name> --tasks <one task> --dry-run`, then a
one-task run. The runner refuses to start if a selected task needs what the backend can't do
yet (docker-compose, GPUs, multi-stage Dockerfiles without a prebuilt image) and lists them;
`--skip-unsupported` (`SKIP_UNSUPPORTED=1`) runs the others.

`HF_BILL_TO` bills inference to an org (`X-HF-Bill-To`) and is the default namespace for
the orchestrator and sandbox Jobs. Of the 29 PLE dev tasks, 12 grade with plain Harbor; the
other 17 use verifier images that only the PLE kit's `eval/run.py` builds.

## Terminal-Bench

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

`TASKS=supported` (the default) selects the tasks `python -m harbor_hf.compat <tasks dir>`
accepts. Of the 66 tasks in v4.1.0, **53** run on this backend. Ten of them need a workaround,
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

### Other sandbox providers (Modal, E2B, Daytona)

`SANDBOX=modal | e2b | daytona` swaps the HF Jobs backend for one of Harbor's own, which
build the task's Dockerfile as a real image (no replay limits). The orchestrator still runs
in an HF CPU Job; `scripts/launch_job.sh` passes the provider's key from your environment as
a job secret (`MODAL_TOKEN_ID` + `MODAL_TOKEN_SECRET`, `E2B_API_KEY`, `DAYTONA_API_KEY`).

```bash
SANDBOX=modal BENCHMARK=terminal-bench TASKS=all N_ATTEMPTS=3 N_CONCURRENT=16 MAX_TURNS=150 \
  JOB_TIMEOUT=24h scripts/launch_job.sh
```

Modal and Daytona run docker-compose tasks with Docker-in-Docker and allocate GPUs, so
every task is attempted; E2B has neither, so its 11 compose and 3 GPU tasks are skipped
(52 run). Anything else a provider can't do shows up as a failed trial with its exception.
E2B's free Hobby tier also caps sandboxes at 1 hour, 8 GiB of RAM and 10 at once.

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
<environment|tests>` (kaniko in an HF Job, pushed to private `cr.hf.co/<ns>/tbs-<task>-<env>:<rev>`);
the profile's `HF_JOBS_IMAGE_TEMPLATE` points at them. The 6 that run score 1.0 with their
reference solutions.

Backend behaviour these tasks needed (it now matches Docker):
- Dockerfile line continuations are joined without a space, and `RUN [ ... ]` is shell form unless
  it parses as a JSON array.
- Commands run with `bash -c` when the image has bash, as Harbor's Docker environment does, so a
  `test.sh` whose shebang is not on line 1 still runs under bash.
- no-network confinement falls back to Perl where the image has no `python3` (R verifier images),
  and allows R's PSOCK ports (11000-11999) in images with R, whose workers connect over loopback.
- Prebuilt images apply on base images without `python3` too (a pinned standalone CPython is
  uploaded for the layer apply and removed after).
- A Dockerfile `RUN` step has no time limit of its own; Harbor's start timeout (`build_timeout_sec`
  times `BUILD_TIMEOUT_MULTIPLIER`, 8 in this profile) bounds the build. hbv-calibration-1 compiles
  22 R packages from source in every trial.

The agent has internet and the source repo, with reference solutions, is public on GitHub, so
check passing trials' traces for fetches of it before trusting a score.

Results so far: `docs/tbs_results.md` (8 h limit, interim) and the 2.5× follow-up plan
`docs/tbs_timeout_followup.md` (`scripts/tbs_followup.sh`).

## DeepSWE and GGUF quants

`BENCHMARK=deep-swe` runs [`datacurve/deep-swe`](https://huggingface.co/datasets/datacurve/deep-swe)
(gated, 113 tasks, Harbor format) at a pinned revision. All 113 tasks run on this backend: each starts
from its prebuilt `public.ecr.aws` image, with no network, 2 CPUs / 8 GB, 90 minutes for the agent.
The leaderboard uses Pier + mini-swe-agent; here the harness is terminus-2.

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

**Index subset.** The local-LLM leaderboard's intelligence index runs DeepSWE on the 40 tasks in
`harbor_hf/benchmarks/subsets/deep-swe-40.txt` (suite `deepswe40-pi` in `scripts/queue_suites.py`; how
they were chosen is in `docs/intelligence_index.md`). It tracks the full 113 tasks at about a third
of the agent time. The profile's `scoring.task_sets.index-40` (`TASKS=set:index-40[:I/N]`,
`harbor_hf.scoring --task-set index-40`) is an earlier stratified-random 40 and is superseded.

**Adding a model to the leaderboard.** Its rows go in `harbor_hf/models.yaml` (one per quant: repo, serving
settings, GPU, leaderboard names); the file's header explains the fields. Then name their keys in a suite in
`scripts/queue_suites.py`, which decides what runs on which benchmark. Never rename a key: job names and queue
labels are built from it, and that is how the queue knows what has already run.

`AGENT=oracle` runs each task's `solution/solve.sh` instead of a model: a cheap check (CPU sandboxes
only) of which tasks this backend grades correctly.

To evaluate a GGUF quant, set `GGUF_REPO` and `GGUF_QUANT` (the quant's folder in the repo). The
run job then uses a pinned llama.cpp CUDA image (`LLAMA_IMAGE`) on a GPU flavor (`JOB_FLAVOR`,
default `h200`), downloads the quant, starts `llama-server` on `127.0.0.1`, and points terminus-2
at it through `MODEL_BASE_URL` instead of the HF router. The model never leaves the job.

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
OpenAI-compatible endpoint (terminus-2 only; `MODEL_API_KEY` is sent as the key).

## MLX models on a Mac (experimental)

`scripts/mlx/` serves an MLX row with mlx_lm.server on a shared Apple Silicon Mac and runs Harbor from a machine on the
same tailnet (sandboxes still on HF Jobs; the model relay runs on that machine and reaches the sandboxes through their
authenticated proxy, `HF_JOBS_RELAY_SIDE=orchestrator`). Setup, the speed probe and full runs: [docs/MLX.md](docs/MLX.md).

## Leaderboard builders

The builders write local files for the Space. Run them from the repository root with the project dependencies installed.

| Script | Output |
|---|---|
| `scripts/build_tb_json.py` | `tb21.json` or `tb41.json` |
| `scripts/build_ple_json.py` | `ple.json` from the Hub or a local directory of run summaries |
| `scripts/grade_results_json.py` | An updated copy of the DeepSWE board's `results.json` |
| `scripts/build_index_json.py` | `index.json` and optional private per-task outcomes |

Shared code lives in `scripts/build_leaderboard/`. The reader in `io.py` pins each traces dataset to one commit,
lists only `results/` and downloads the selected summaries. It also provides the UTF-8 JSON writer.
Use `models.py` for names and links derived from `harbor_hf/models.yaml`, and `runs.py` for the queue rows
and run order shared by DeepSWE, Terminal-Bench and the index. PLE selects timestamped runs in its own builder.

## Leaderboard index

`scripts/build_index_json.py` rebuilds the Space's `index.json` from the two private traces datasets
(DeepSWE-113 and Terminal-Bench 2.1, both with Pi) from a fresh clone. It needs an `HF_TOKEN` that can read
OpenEvals' private datasets, and it publishes nothing. Its docstring has the scoring rules.

```bash
pip install huggingface_hub==2.4.0 pyyaml
# Every attempt, averaged per task (repeats: the rep<n>-* suites of scripts/queue_suites.py)
python3 scripts/build_index_json.py index.json
# First attempts only and ungraded tasks as 0, as the index was published up to 2026-12-24, checked against the
# live file. Reads the traces as they were when that file was published (--as-of picks another time).
python3 scripts/build_index_json.py index.json --max-attempts 1 --unscored zero --compare-space
# What leaving ungraded tasks out changes: the same command without --unscored zero
python3 scripts/build_index_json.py index.json --max-attempts 1 --compare-space
# Tests, no network needed
python3 -m unittest tests.test_build_index_json
```

## Dataset layout

| Path | Written |
|---|---|
| `traces/<job>/<trial>.jsonl` | as each trial finishes (Session Trace format, reward in the header) |
| `results/<job>.json` | after each finished trial: per-task rewards, means, errors |
| `runs/<job>.tar.gz` | at the end: the full Harbor job dir |
| `runs/<job>__regraded-<time>.tar.gz` | by a regrade job |

## Memory figures before every publish

Every ranked local row must have the memory figures the memory charts read, or it is left off them. Compute them before
publishing: GGUF/EXL3 rows `min_vram_gb` / `min_unified_gb` (`scripts/gguf_memory.py`; add a `--kv` preset for a new
architecture) and, for llama.cpp, `experts_gb` (0 for a dense model); vLLM rows `vllm_mem` (`scripts/vllm_memory.py`:
the checkpoint in `CHECKPOINTS`, its base model in `KV`). A new base model also needs a `KV_SPLIT` entry in the Space's
`index.html`. Then check the files about to be uploaded; it exits 1 and names the rows if any figure is missing:

```bash
python scripts/space_memory_check.py DIR        # DIR: the new results.json, index.json and index.html
python scripts/space_memory_check.py --space    # the live Space
```

## Index v0.3 (not live yet)

`scripts/build_index_json.py --version v0.3` builds index v0.3, (DeepSWE + Terminal-Bench 2.1 + AutomationBench) / 3;
the default is still v0.2. `scripts/space_index_v03.py` makes the Space's pages follow index.json's version. Go-live
steps: [docs/INDEX_V03_SWITCH.md](docs/INDEX_V03_SWITCH.md).

## Ties between leaderboard rows

Which gaps in the index are real? `harbor_hf/ties.py` compares each row with the next one, overall and within
its base model, on the same tasks and averaged over repeat attempts. It needs `index.json` and the private
per-task rewards behind it:

```bash
python scripts/build_index_json.py index.json --outcomes outcomes.json
python -m harbor_hf.ties index.json outcomes.json ties.json
python scripts/space_ties.py publish ties.json   # live leaderboard: adds the "Which gaps are real?" section
```

`python -m harbor_hf.bootstrap` compares any two rows by their run names; `/` separates repeat attempts.

## Traces

PLE's access terms forbid redistributing the benchmark data, and traces contain task prompts
and file contents, so `harbor_hf.upload` only writes to private datasets and refuses public ones.

For a handoff between live GPU queues, see [Consolidating HF Jobs GPU queues](docs/QUEUE_HANDOFF.md).
