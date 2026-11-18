# harbor-hf-jobs

Run [Harbor](https://github.com/laude-institute/harbor) benchmarks entirely on Hugging Face:
task sandboxes on [HF Jobs](https://huggingface.co/docs/hub/jobs-overview), models through
[Inference Providers](https://huggingface.co/docs/inference-providers), and the Harbor
orchestrator itself in a CPU Job. Built for
[Physical-Engineering's Last Exam](https://huggingface.co/datasets/google/physical-engineerings-last-exam) (PLE).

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
| `scripts/launch_job.sh` | Starts a run (`MODE=run`) or a regrade (`MODE=regrade`) in an HF CPU Job |
| `scripts/run_ple.sh` | Runs PLE with Harbor + terminus-2 (what the run job executes) |
| `scripts/regrade_job.sh` | Regrades a run from its archive in the dataset (what the regrade job executes) |
| `scripts/status.sh` | Orchestrator jobs, running sandboxes, and a run's live per-task results |
| `scripts/build_world_image.sh` | Build a PLE world task's multi-stage image with kaniko in an HF Job → private `cr.hf.co` |
| `harbor_hf/registry.py` | Run a private `cr.hf.co` image in a sandbox (Jobs can't pull it): build layers applied on the public base |
| `harbor_hf/probe_world.py` | Start a world image in a sandbox: startup time, listening ports, confined startup check |
| `harbor_hf/score.py` | Combine `results/<job>.json` files into the per-task table and the mean over tasks |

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
