# The HF Jobs sandbox backend

How `harbor_hf/hf_jobs.py` runs Harbor task environments on [HF Jobs](https://huggingface.co/docs/hub/jobs-overview).
`python -m harbor_hf.compat <tasks dir>` lists which tasks of a dataset it can run, and why not the others.

## How it works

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

## Matching Docker's behaviour

- Dockerfile line continuations are joined without a space, and `RUN [ ... ]` is shell form unless
  it parses as a JSON array.
- Commands run with `bash -c` when the image has bash, as Harbor's Docker environment does, so a
  `test.sh` whose shebang is not on line 1 still runs under bash.
- no-network confinement falls back to Perl where the image has no `python3` (R verifier images),
  and allows R's PSOCK ports (11000-11999) in images with R, whose workers connect over loopback.
- Prebuilt images apply on base images without `python3` too (a pinned standalone CPython is
  uploaded for the layer apply and removed after).
- A Dockerfile `RUN` step has no time limit of its own; Harbor's start timeout (`build_timeout_sec`
  times `BUILD_TIMEOUT_MULTIPLIER`, 8 in the Terminal-Bench-Science profile) bounds the build.
  That benchmark's hbv-calibration-1 compiles 22 R packages from source in every trial.

## Other sandbox providers (Modal, E2B, Daytona)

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

A comparison of the four on Terminal-Bench 4.1: [SANDBOX_PROVIDERS.md](SANDBOX_PROVIDERS.md).
