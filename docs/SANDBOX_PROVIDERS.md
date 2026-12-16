# Sandbox providers on Terminal-Bench 4.1 (HF Jobs, Modal, E2B, Daytona)

Inkling-2-Mini (`thinkingmachines/Inkling-2-Mini` on `deepinfra`) with terminus-2 on
Terminal-Bench v4.1.0 (66 tasks), with the orchestrator in an HF CPU Job each time
(`SANDBOX=<provider> scripts/launch_job.sh`). Runs from 2026-12-13/14; the Modal, E2B and
Daytona runs were stopped early on purpose: they are a check of each provider, not a score.

## Summary

| | HF Jobs | Modal | E2B (Hobby, free) | Daytona (Tier 1, free) |
|---|---|---|---|---|
| Tasks it can run | 43 of 66 at the time (53 with this PR's workarounds) | **66** | 42 | 46 |
| Can't run | 11 compose, 2 sandbox limits (and, before this PR, 4 multi-stage, 3 non-root base, 3 GPU) | none | 11 compose, 3 GPU, plus tasks over its 8 GiB / 1 h caps | GPU tasks (no credits), tasks over 4 vCPU / 8 GB / 10 GB |
| Run checked | `6b0eb2436c5d61fff1931178`: 129 trials in 12.2 h | `6b16ce842d75eb8a069b3899`: 39 trials in 3.2 h | `6b16e0ccd4e4160c761b0f27`: 10 trials | `6b16ceee2d75eb8a069b3a4b`: 4 trials |
| Graded / infra errors | 100 / 29 (12 replay `RUN` failures, 5 `ExecResult` validation, 3 start timeouts, 3 sandbox API, 2 verifier timeouts, 4 other) | 38 / 1 (UTF-8 decode, fixed here) | 9 / 1 (cut at the 1-hour sandbox cap) | 0 / 4 (start timeouts: org quota) |
| Concurrency used | 16 | 16 | 4 (10 sandboxes; 2 per trial) | 1–3 fit the org quota |
| Throughput | 10.6 trials/h | 12.3 trials/h | 5.8 trials/h | n/a |
| Median agent time | 57 min | 39 min | | |
| Mean reward (partial runs) | 0.039 | 0.026 | 0.11 (9 trials) | |
| Smoke test (7 hard tasks: compose, multi-stage, GPU, freecad, vba, distributed-dedup, fin) | n/a | 7 / 7 graded | 4 / 4 of the ones it can run | 3 / 7 |

**Recommendation: Modal** for full 66-task runs: every task runs (Docker-in-Docker for
compose, H100s for GPU tasks), with the fewest infrastructure errors. HF Jobs now covers 53
tasks with no third-party account. E2B's and Daytona's free tiers are too small for this
benchmark (E2B: 1-hour sandboxes, 8 GiB; Daytona: a 10 vCPU / 30 GiB org pool, so 1–3
sandboxes at once; Tier 2 needs a card and a $25 top-up).

## Provider notes (what the backends in `harbor_hf/providers.py` work around)

- **Modal**: the client speaks gRPC, so it runs only from the HF Job (not through an HTTP
  proxy); it needs `MODAL_IMAGE_BUILDER_VERSION=2025.06`; exec output is decoded leniently
  (a task printed invalid UTF-8).
- **E2B**: no compose, GPUs or multi-stage builds (Harbor rejects `COPY --from`), so
  `COPY --from=<image>` files are pulled from the registry and inlined; `ENV` is dropped at
  build (`PATH` in `RUN`) and at run time, so it is re-applied per command; the layer cache
  went stale (builds skip it); failed builds leave a `default` tag, so a template counts only
  with a READY build; sandboxes are capped at 1 hour.
- **Daytona**: Harbor 0.20.0 needs the `daytona` SDK < 1.0; Tier 1 limits are 4 vCPU,
  8 GB RAM, 10 GB disk per sandbox and no GPUs.
