# harbor-hf-jobs

Run [Harbor](https://github.com/laude-institute/harbor) benchmarks entirely on Hugging Face:
task sandboxes on [HF Jobs](https://huggingface.co/docs/hub/jobs-overview), models through
[Inference Providers](https://huggingface.co/docs/inference-providers), and the Harbor
orchestrator itself in a CPU Job. Each benchmark is a small profile
(`harbor_hf/benchmarks/<name>.yaml`): [Physical-Engineering's Last Exam](https://huggingface.co/datasets/google/physical-engineerings-last-exam)
(`ple`) and [Terminal-Bench](https://huggingface.co/datasets/harborframework/terminal-bench)
(`terminal-bench`, profile only so far); Long-Horizon Terminal-Bench is in review (PR #4).

## Workflow

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://huggingface.co/buckets/OpenEvals/hub-agent-evals-blog-figures/resolve/hub-eval-stack-hf-dark.png">
  <img src="https://huggingface.co/buckets/OpenEvals/hub-agent-evals-blog-figures/resolve/hub-eval-stack-hf-light.png" alt="Architecture: a laptop launches a CPU Job running Harbor; it reads tasks from the gated dataset, calls Inference Providers, drives agent and grader sandboxes on HF Jobs, and pushes traces and results to a private dataset. World images come from the container registry; Codex reaches the model through a relay inside the agent sandbox; graders reach only the LLM judge.">
</picture>

## Layout

| Path | What |
|---|---|
| `harbor_hf/hf_jobs.py` | Harbor environment backed by `huggingface_hub.Sandbox` (`--env harbor_hf.hf_jobs:HFJobsEnvironment`) |
| `harbor_hf/traces.py` | Harbor trajectory (ATIF) → Hub [Session Trace format](https://huggingface.co/docs/hub/en/session-traces-format) |
| `harbor_hf/upload.py` | Upload traces + a run archive to a **private** dataset; never overwrites other files |
| `harbor_hf/live.py` | During a run: push each finished trial's trace + `results/<job>.json` |
| `harbor_hf/regrade.py` | Re-run only the verifier for trials whose grading failed, from saved artifacts |
| `harbor_hf/benchmark.py` | Benchmark profiles: task source + pinned revision, prepare hook, sandbox defaults, agent defaults, scoring, traces repo |
| `harbor_hf/benchmarks/` | The profiles (`ple.yaml`, `terminal_bench.yaml`) and their prepare hooks (`ple.py`: judge allowlist) |
| `harbor_hf/run.py` | Runs any profile: fetch tasks, prepare, write the Harbor job config, run, stream traces |
| `harbor_hf/scoring.py` | Score runs from `results/<job>.json`: mean over tasks or solved@threshold, with subsets and re-run merging |
| `scripts/launch_job.sh` | Starts a run (`MODE=run`, `BENCHMARK=...`) or a regrade (`MODE=regrade`) in an HF CPU Job |
| `scripts/run_benchmark.sh` | What the run job executes (`python -m harbor_hf.run`); `scripts/run_ple.sh` = `BENCHMARK=ple` |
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
  `COPY`/`ADD`). Anything else (multi-stage, `COPY --from`, remote `ADD`, `SHELL`) fails.
- **Sizing.** The cheapest CPU flavor covering the task's cpus/memory (`HF_JOBS_FLAVOR` overrides).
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

# Follow it without downloading anything
scripts/status.sh <JOB_NAME>
hf jobs logs <job id> --namespace huggingface

# Regrade trials whose grading failed (agents are not re-run)
MODE=regrade RUN=<JOB_NAME> scripts/launch_job.sh
```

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

## Dataset layout

| Path | Written |
|---|---|
| `traces/<job>/<trial>.jsonl` | as each trial finishes (Session Trace format, reward in the header) |
| `results/<job>.json` | after each finished trial: per-task rewards, means, errors |
| `runs/<job>.tar.gz` | at the end: the full Harbor job dir |
| `runs/<job>__regraded-<time>.tar.gz` | by a regrade job |

## Traces

PLE's access terms forbid redistributing the benchmark data, and traces contain task prompts
and file contents, so `harbor_hf.upload` only writes to private datasets and refuses public ones.
