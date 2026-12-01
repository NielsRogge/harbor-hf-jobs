# harbor-hf-jobs

Run [Harbor](https://github.com/laude-institute/harbor) benchmarks entirely on Hugging Face:
task sandboxes on [HF Jobs](https://huggingface.co/docs/hub/jobs-overview), models through
[Inference Providers](https://huggingface.co/docs/inference-providers), and the Harbor
orchestrator itself in a CPU Job. Built for
[Physical-Engineering's Last Exam](https://huggingface.co/datasets/google/physical-engineerings-last-exam) (PLE);
also runs [Terminal-Bench](https://huggingface.co/datasets/harborframework/terminal-bench)
(see [Terminal-Bench](#terminal-bench)).

## Workflow

```mermaid
flowchart TD
    dev(["💻 Your machine<br/>scripts/launch_job.sh"])
    dev -- "committed code as tar.gz<br/>+ HF_TOKEN / JUDGE_API_KEY secrets" --> orch

    subgraph hf["☁️ Hugging Face"]
        subgraph orch["HF CPU Job: orchestrator"]
            mode{MODE}
            run["run_ple.sh<br/>preflight: dataset access + router"]
            harbor["Harbor + terminus-2<br/>N_ATTEMPTS × tasks, N_CONCURRENT in parallel"]
            live["harbor_hf.live<br/>watches finished trials"]
            final["final sync + harbor_hf.upload"]
            regrade["regrade_job.sh<br/>re-run verifier only for failed grading"]
            mode -- run --> run --> harbor
            harbor -. trial finished .-> live
            harbor -- all trials done --> final
            mode -- regrade --> regrade
        end

        ple[("PLE dataset<br/>google/physical-engineerings-last-exam")]
        sandbox["HF Jobs sandboxes<br/>HFJobsEnvironment<br/>Dockerfile replayed, Landlock no-network"]
        router["Inference Providers<br/>router.huggingface.co"]
        traces[("Private traces dataset<br/>TRACES_REPO")]

        ple -- tasks --> harbor
        harbor <-- "agent commands + verifier" --> sandbox
        harbor <-- "model calls (LiteLLM)" --> router
        live -- "traces/#lt;job#gt;/#lt;trial#gt;.jsonl<br/>results/#lt;job#gt;.json" --> traces
        final -- "runs/#lt;job#gt;.tar.gz" --> traces
        traces -- "runs/#lt;job#gt;.tar.gz" --> regrade
        regrade <-- verifier --> sandbox
        regrade -- "updated traces + results<br/>runs/#lt;job#gt;__regraded-#lt;time#gt;.tar.gz" --> traces
    end

    judge["LLM judge<br/>(JUDGE_BASE_URL, optional)"]
    sandbox -. "judge-graded tasks:<br/>only the judge host is allowed" .-> judge
    status(["💻 scripts/status.sh"]) -. polls .-> traces
```

## Layout

| Path | What |
|---|---|
| `harbor_hf/hf_jobs.py` | Harbor environment backed by `huggingface_hub.Sandbox` (`--env harbor_hf.hf_jobs:HFJobsEnvironment`) |
| `harbor_hf/traces.py` | Harbor trajectory (ATIF) → Hub [Session Trace format](https://huggingface.co/docs/hub/en/session-traces-format) |
| `harbor_hf/upload.py` | Upload traces + a run archive to a **private** dataset; never overwrites other files |
| `harbor_hf/live.py` | During a run: push each finished trial's trace + `results/<job>.json` |
| `harbor_hf/regrade.py` | Re-run only the verifier for trials whose grading failed, from saved artifacts |
| `harbor_hf/registry.py` | Pulls files out of registry images for `COPY --from=<image>` (no Docker) |
| `harbor_hf/compat.py` | Lists which tasks of a dataset the backend can run, and why not the others |
| `scripts/launch_job.sh` | Starts a run (`MODE=run`) or a regrade (`MODE=regrade`) in an HF CPU Job |
| `scripts/run_ple.sh` | Runs PLE with Harbor + terminus-2 (what the run job executes) |
| `scripts/run_terminal_bench.sh` | Runs Terminal-Bench with Harbor + terminus-2 (`BENCHMARK=terminal-bench`) |
| `scripts/regrade_job.sh` | Regrades a run from its archive in the dataset (what the regrade job executes) |
| `scripts/status.sh` | Orchestrator jobs, running sandboxes, and a run's live per-task results |

## How the sandbox backend works

- **No image builds.** The sandbox starts from the Dockerfile's `FROM` image and the
  Dockerfile is replayed inside it (`RUN`, `ENV`, `ARG`, `WORKDIR`, `USER`, local
  `COPY`/`ADD`, `SHELL`). `COPY --from=<image>` (e.g. `ghcr.io/astral-sh/uv@sha256:… /uv`)
  pulls those paths from the registry on the orchestrator and uploads them. `$VAR` in
  `ENV` sees the base image's environment; `COPY` wildcards are expanded. Anything else
  (multi-stage, `COPY --from=<stage>`, remote `ADD`, `RUN --mount`) fails.
- **Users.** A sandbox runs as the image's default user and can't become root, nor chown to
  uids outside a limited range (`tar` in builds runs with `--no-same-owner`).
- **Sizing.** The cheapest CPU flavor covering the task's cpus/memory (`HF_JOBS_FLAVOR` overrides).
- **Network.** HF sandboxes have no `NET_ADMIN` and can't create network namespaces, so
  `no-network` is enforced with **Landlock** (kernel ≥ 6.7): every command after the build runs
  with outbound TCP `connect` denied, inherited by children and irreversible, even for root.
  terminus-2's tmux shell is started under it, and tmux is pre-installed during the build.
  Limits: UDP is not blocked; TCP to localhost is blocked too.
- **Files.** Directory transfers are tar archives through the Sandbox file API.

## Run

Token (`HF_TOKEN`) needs: read access to public gated repos (and PLE access), Inference
Providers, `job.write` on the Jobs namespace, and repo write there if `TRACES_REPO` is set.

Everything runs in HF Jobs; the committed code is shipped to the job as an archive (no
GitHub access needed), so commit before launching.

```bash
export HF_BILL_TO=huggingface TRACES_REPO=huggingface/ple-harbor-traces

# A run: the job prints JOB_NAME=..., then TRIAL/PROGRESS/ALERT lines as trials finish
TASKS=all N_ATTEMPTS=3 MAX_TURNS=150 scripts/launch_job.sh

# Follow it without downloading anything
scripts/status.sh <JOB_NAME>
hf jobs logs <job id> --namespace huggingface

# Regrade trials whose grading failed (agents are not re-run)
MODE=regrade RUN=<JOB_NAME> scripts/launch_job.sh
```

`scripts/run_ple.sh` also works locally (Harbor on your machine, sandboxes on HF Jobs).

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
export HF_BILL_TO=huggingface TRACES_REPO=huggingface/terminal-bench-harbor-traces

# Smoke test: one task, a few turns
BENCHMARK=terminal-bench TASKS=fin-saccr-rwa MAX_TURNS=5 scripts/launch_job.sh

# Full run of every task the backend supports, 3 attempts each
BENCHMARK=terminal-bench N_ATTEMPTS=3 N_CONCURRENT=16 MAX_TURNS=150 JOB_TIMEOUT=24h \
  scripts/launch_job.sh
```

`TASKS=supported` (the default) selects the tasks `python -m harbor_hf.compat <tasks dir>`
accepts. Of the 66 tasks in v4.1.0, **43** run on this backend; 23 are skipped:

| Why | Tasks |
|---|---|
| docker-compose sidecar services (11) | ctr-optimization, cumulative-layout-shift, freight-dispatch-shift, heat-pump-warranty, intrastat-meldung, kv-live-surgery, legacy-utility-triage, live-database-cutover, medical-claims-processing, nextjs-performance, payments-pipeline-fix |
| GPU (3) | fp8-rmsnorm-gemm, jax-speedrun-gpu, math-eval-grader |
| multi-stage build (4) | data-anonymization, mp-checkpoint-consolidation, risk-scorer-replay, vpp-loss-divergence |
| base image runs as a non-root user but the build needs root (3) | freecad-impeller, freecad-platform-drawing, freecad-spring-clip |
| verifier chowns to arbitrary uids, which sandboxes can't map (1) | vba-userform-port |
| verifier's isolated benchmark worker fails its setup in a sandbox (1) | distributed-dedup |

A score over the 43 tasks is therefore **not** comparable to the official 66-task
leaderboard, and terminus-2 is one harness among several. Terminal-Bench data is Apache-2.0
but carries a "never in training corpora" canary; traces still go to a private dataset.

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
