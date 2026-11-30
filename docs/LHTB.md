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

Protocol (SUBMIT-2.0.md in the `IntelligenceLab/LHTB-leaderboard` dataset, which holds the
2.0 runs under `submissions/longer-horizon-terminal-bench-2.0/candidate-77/`): terminus-2,
`parser_name: json`, temperature 1, `enable_summarize`, summarization threshold 8000,
`override_timeout_sec: 10800` (3 h per task), `timeout_multiplier 1`, one trial per task,
continue-until-timeout with binary feedback and a verifier checkpoint every 30 min
(Harbor 0.20.x + LHTB's drop-in). Submissions must declare `reasoning_effort` and
`continuation` (`same-conversation` or `restart-per-phase`), since both move scores.
Score: solved = reward >= 0.95 (leaderboard ids `lhtb2_solved` / `lhtb_solved`), mean reward
reported alongside (unscored = 0). For the 30 reconstruction tasks the shipped `test.sh` already
writes the six-stage `dense_reward` (the leaderboard's mean-reward basis).

Settings used here follow the **Hunyuan hy4 2.0 baseline**
(`candidate-77/terminus-2__hunyuan-hy4-3h/metadata.yaml` + its trial `config.json`):
`reasoning_effort: high`, `max_tokens: 32768`, `continuation: same-conversation`, checkpoint
30 min, binary feedback. (The public example config instead has `max_tokens 16384` and
provider-default reasoning.) Reference results (README, all 77 / original 46 / new 31):
Hunyuan hy4 0.532 mean, 15/77 solved (6/46, 9/31); top GPT-6-astra 0.687, 36/77.

Here:
- Harbor 0.20.0 + LHTB's drop-in `harbor/patches/single_step.py.harbor-0.20.0` (commit
  `679cd5b`, sha256-pinned). It runs the agent in phases (30 min, or until the agent stops),
  freezes the agent's process tree, runs an interim verifier, scrubs `/tests` and
  `/logs/verifier`, thaws, and re-invokes the agent with the instruction plus a binary
  "did not pass" note, until the task passes or the 3 h run out.
- Two adaptations so the drop-in works on stock 0.20.0 + this backend:
  1. Stock terminus-2 has no `resume()`; the drop-in then stops after the first phase.
     `harbor_hf/lhtb_agent.py:LHTBTerminus2` adds it. `LHTB_CONTINUATION=same-conversation`
     (default) continues the chat + tmux session with the rejection as a new user turn (ported
     from `resume_after_verifier_rejection` in LHTB's Harbor fork, same wording);
     `restart-per-phase` re-runs terminus-2 fresh on the same tmux session (earlier phases
     kept as `agent/phase-<n>.trajectory.json`). Phases report token deltas (terminus-2 counts
     cumulatively; the drop-in sums phases).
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

## Smoke tests (2026-11-30)

1. Job `6b0d495654072e8b7172496c` (run `lhtb2-tencent-Hy4-flash-20261130-100134`;
   restart-per-phase, max_tokens 16384, 25-min budget, 5-min checkpoints): 4 tasks
   (acoustic_beamforming_peak__01 `network = false`, dicom-radiology-audit public,
   sudoku-recovery no-network + healthcheck, genetic-convergence-testing separate verifier).
   Sandboxes start from the Docker Hub images in seconds; 5 phases each; all graded; audits
   clean. Finding: Hy4-flash often spends the whole 16k `max_tokens` on one reply (truncated);
   at deepinfra's ~59 tok/s that is ~4.6 min, so several 5-min phases produced no step.
2. Job `6b0d50e06c5d61fff1910ec7` (run `lhtb2-tencent-Hy4-flash-20261130-103342`; final
   settings: same-conversation, reasoning high, max_tokens 32768; 40-min budget, 10-min
   checkpoints): acoustic 0.625 (checkpoints 0.17, 0.17, 0.625), genetic-convergence 0.364,
   sudoku 0.0; 3-4 same-conversation continuations each; `/tests` absent and `/logs/verifier`
   empty at every resume; ~1.3-2.4M prompt tokens per trial (~95% cached), ~$0.03-0.04 each.

## Full run (2026-11-30)

Main run: orchestrator job `6b0d5b3e54072e8b717272fc`, run `lhtb2-tencent-Hy4-flash-20261130-111752`
(11:17-20:15 UTC): 77 tasks x 1 attempt, same-conversation, reasoning high, max_tokens 32768,
3 h per task, N_CONCURRENT=29. 64 scored, 13 unscored:
- 11 infra: the deepinfra route for `tencent/Hy4-flash` returned `BadRequestError: model not supported
  by provider` from ~19:00 UTC (router showed 99.2% uptime for the day; the route works again
  since). Every trial still running then died (after 1h40-2h40 of their 3 h). Re-run from scratch
  in job `6b0dd9c854072e8b71736984` (run `lhtb2-tencent-Hy4-flash-20261130-201740`).
- 2 agent: the model ended its own interactive shell, so the tmux session (and the trial) died:
  robotics-slam-benchmark-repair typed `... || exit 1` at the prompt (last checkpoint reward 0.029);
  poc-exploit-craft had run `set -e` in the shell earlier, so a later failing command exited it
  (last checkpoint 0.892). Counted as unscored = 0, as the leaderboard does.

Interim (main run only, 11 infra-killed counted 0): solved 15/77 (orig 5/46, new 10/31),
mean 0.488. Final numbers below once the re-run is in.
