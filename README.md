# harbor-hf-jobs

Run [Harbor](https://github.com/laude-institute/harbor) benchmarks entirely on Hugging Face:
task sandboxes on [HF Jobs](https://huggingface.co/docs/hub/jobs-overview), models through
[Inference Providers](https://huggingface.co/docs/inference-providers), and the Harbor
orchestrator itself in a CPU Job. Built for
[Physical-Engineering's Last Exam](https://huggingface.co/datasets/google/physical-engineerings-last-exam) (PLE).

## Layout

| Path | What |
|---|---|
| `harbor_hf/hf_jobs.py` | Harbor environment backed by `huggingface_hub.Sandbox` (`--env harbor_hf.hf_jobs:HFJobsEnvironment`) |
| `harbor_hf/traces.py` | Harbor trajectory (ATIF) → Hub [Session Trace format](https://huggingface.co/docs/hub/en/session-traces-format) |
| `harbor_hf/upload.py` | Upload traces + a run archive to a **private** dataset; never overwrites |
| `scripts/run_ple.sh` | Runs PLE with Harbor + terminus-2 (locally or in a Job) |
| `scripts/launch_job.sh` | Starts `run_ple.sh` in an HF CPU Job |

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

## Run

Token (`HF_TOKEN`) needs: read access to public gated repos (and PLE access), Inference
Providers, `job.write` on the Jobs namespace, and repo write there if `TRACES_REPO` is set.

Locally (Harbor on your machine, sandboxes on HF Jobs):

```bash
HF_BILL_TO=huggingface TRACES_REPO=huggingface/ple-harbor-traces scripts/run_ple.sh
```

In a CPU Job (needs `GH_TOKEN`, a read-only token for this repo, and a pushed commit):

```bash
GH_TOKEN=... HF_BILL_TO=huggingface TRACES_REPO=huggingface/ple-harbor-traces \
  TASKS=all N_ATTEMPTS=3 MAX_TURNS=150 scripts/launch_job.sh
```

`HF_BILL_TO` bills inference to an org (`X-HF-Bill-To`) and is the default namespace for
the orchestrator and sandbox Jobs. Of the 29 PLE dev tasks, 12 grade with plain Harbor; the
other 17 use verifier images that only the PLE kit's `eval/run.py` builds.

## Traces

PLE's access terms forbid redistributing the benchmark data, and traces contain task prompts
and file contents, so `harbor_hf.upload` only writes to private datasets and refuses public ones.
