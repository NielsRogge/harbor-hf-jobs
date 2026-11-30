# Long-Horizon Terminal-Bench 2.0 on Hugging Face Jobs

Goal: evaluate `tencent/Hy4-flash` on LHTB 2.0 (77 tasks; dataset card
https://huggingface.co/datasets/IntelligenceLab/Long-Horizon-Terminal-Bench, harness
https://github.com/zli12321/LHTB) with terminus-2, everything on HF Jobs.
Branch: `claude/lhtb-hy4-flash`. Traces + run archives: private dataset
`huggingface/lhtb-harbor-traces` (contains task files incl. hidden graders: keep private).

## How to run

```
MODE=lhtb TRACES_REPO=huggingface/lhtb-harbor-traces TASKS=all N_ATTEMPTS=1 N_CONCURRENT=29 \
  JOB_TIMEOUT=30h scripts/launch_job.sh
```

Set `TRACES_REPO` explicitly: the session default points at the PLE dataset.
`scripts/run_lhtb.sh` (inside the job) downloads the 77 tasks from Harbor Hub
(`harbor download silrlab/long-horizon-terminal-bench-2.0`; the HF dataset withholds tests/),
installs LHTB's harness drop-in and runs Harbor with a generated job config.
`scripts/status.sh <job name>` shows progress (orchestrator label `harbor-orchestrator=lhtb`).

## Harness (what matches the official LHTB 2.0 runs)

Official setup (`configs/examples/full_benchmark_2.0.yaml`, README "LHTB 2.0 results"):
terminus-2, `parser_name: json`, temperature 1, `enable_summarize`, summarization threshold
8000, `max_tokens 16384`, `override_timeout_sec: 10800` (3 h per task), `timeout_multiplier 1`,
one trial per task, continue-until-timeout with binary feedback and a verifier checkpoint every
30 min. Score: solved = reward >= 0.95 (leaderboard ids `lhtb2_solved` / `lhtb_solved`), mean
reward reported alongside (unscored = 0).

Here:
- Harbor 0.20.0 + LHTB's drop-in `harbor/patches/single_step.py.harbor-0.20.0` (commit
  `679cd5b`, sha256-pinned). It runs the agent in phases (30 min, or until the agent stops),
  freezes the agent's process tree, runs an interim verifier, scrubs `/tests` and
  `/logs/verifier`, thaws, and re-invokes the agent with the instruction plus a binary
  "did not pass" note, until the task passes or the 3 h run out.
- Two adaptations so the drop-in works on stock 0.20.0 + this backend:
  1. Stock terminus-2 has no `resume()`; the drop-in then stops after the first phase.
     `harbor_hf/lhtb_agent.py:LHTBTerminus2` adds it as the drop-in documents it ("each phase
     is a fresh agent .run() ... shell/project state persists ... the conversation restarts").
     Earlier phases' trajectories are kept as `agent/phase-<n>.trajectory.json`; traces
     concatenate all phases.
  2. The drop-in scrubs `/logs/verifier` only for providers it knows copy logs out (Daytona,
     E2B); the HF Jobs environment also has no bind mounts, so `hf-jobs` is added to that list
     (otherwise grader logs would stay readable between phases).
- Leak checks: the freeze/thaw commands were tested in an HF sandbox through the Landlock exec
  wrapper (shared mode stops tmux descendants incl. `nohup` jobs while services keep running;
  separate mode stops every process except the sandbox server, which stays responsive).
  Each trial also records `agent/phase-audit.txt`: what `/tests` and `/logs/verifier` contain
  when the agent resumes.

## Backend (harbor_hf/hf_jobs.py)

- Task images: each sandbox starts from the task's `[environment] docker_image` (Docker Hub,
  `zli12321/*`, `zhongzhi660/*`; the 30 reconstruction tasks digest-pinned), like Harbor's
  docker environment without `force_build`. WORKDIR/USER from the running image. Starts are
  staggered (max 6 concurrent creates per orchestrator) and retried with backoff (pull 429s).
  Digest references exceed the Jobs API's 100-char job name, so an explicit name label is set.
- Separate verifiers (genetic-convergence-testing, langchain-version-migration,
  nbody-accel-iterative): built by replaying `tests/Dockerfile` (single-stage) in a fresh
  sandbox, with network during the build, then confined.
- Network: `allow_internet = false` (23 tasks) -> Harbor's `no-network` -> Landlock (no outbound
  TCP). `allow_internet = true` (24) -> unconfined. `network = false` (30 reconstruction tasks,
  schema 1.2): **Harbor 0.20.0 and LHTB's own Harbor fork both ignore this key**, so in the
  official runs these tasks had internet. Here they run without network
  (`HF_JOBS_NETWORK_FALSE=no-network`), as the task README states ("no network") and because
  the graders, incl. the reference oracle, are public on GitHub.
- Sizing: smallest CPU flavor covering cpus/memory (cpu-basic 2 vCPU/16 GB for 2-CPU tasks,
  cpu-upgrade 8 vCPU/32 GB for the 4-CPU tasks): more memory than the official 4-8 GB limits.

## Model route

`tencent/Hy4-flash:deepinfra` via router.huggingface.co, billed to `huggingface`
($0.07/M in, ~$0.003/M cached, $0.281/M out; 1M context). The router lists this provider as
fp4-quantized, ~59 tok/s.
