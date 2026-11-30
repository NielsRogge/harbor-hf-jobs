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

## Results: tencent/Hy4-flash on LHTB 2.0 (2026-11-30)

| | solved (R >= 0.95) | strict (R = 1) | mean reward | Hunyuan hy4 (leaderboard) |
|---|---|---|---|---|
| All 77 | **16/77** | 14/77 | **0.557** | 15/77, 0.532 |
| Original 46 | 5/46 | 3/46 | 0.458 | 6/46, 0.438 |
| New 31 | 11/31 | 11/31 | 0.704 | 9/31, 0.673 |

terminus-2, same-conversation, reasoning_effort high, max_tokens 32768, temperature 1, 3 h per
task, 30-min binary-feedback checkpoints, one trial per task, `tencent/Hy4-flash:deepinfra` (fp4).
75/77 scored; 2 unscored (agent-caused, counted 0). Hy4-flash solves one more task than the full
Hy4 and has a higher mean, but with one trial per task the per-task variance is large (see the
table: big swings both ways, e.g. audio-visual-event-alignment 0.04 vs 1.0, snake-obstacle 0.87
vs 0.21), so read this as "on par", not "better".

Runs (private archives + traces in `huggingface/lhtb-harbor-traces`):
- Main: job `6b0d5b3e54072e8b717272fc`, run `lhtb2-tencent-Hy4-flash-20261130-111752`
  (11:17-20:15 UTC, N_CONCURRENT=29). 64 scored, 13 unscored.
- Infra re-run: job `6b0dd9c854072e8b71736984`, run `lhtb2-tencent-Hy4-flash-20261130-201740`
  (20:17-23:25 UTC): the 11 trials killed by the provider outage, from scratch; all 11 scored.
- Score: `python -m harbor_hf.lhtb_score <main job dir> <re-run job dir> --baseline
  <candidate-77/terminus-2__hunyuan-hy4-3h/scores.json>` (later dirs override per task).

Failure classification (main run):
- 11 infra -> re-run: from ~19:00 UTC the router's deepinfra route for `tencent/Hy4-flash` returned
  `BadRequestError: model not supported by provider` (router showed 99.2% uptime that day; the
  route worked again by 20:15). Every trial still running then died after 1h40-2h40 of its 3 h.
  No scored trial saw this error.
- 2 agent -> kept as 0: the model ended its own interactive shell, so the tmux session (and the
  trial) died: robotics-slam-benchmark-repair typed `... || exit 1` at the prompt (last checkpoint
  0.029); poc-exploit-craft had run `set -e` in the shell, so a later failing command exited it
  (last checkpoint 0.892; the leaderboard Hy4 got 0.892 there). Same failure mode under stock
  terminus-2 anywhere; the leaderboard counts unscored as 0.
- All other zeros/low scores are agent results (AgentTimeoutError = the 3 h budget ran out, the
  normal end for unsolved tasks under continue-until-timeout).

Cost: model 1340M prompt tokens (1318M cached) + 19.3M completion, ~$10.9 at router prices
(billed to `huggingface`); HF Jobs sandboxes 233 sandbox-hours on cpu-basic/cpu-upgrade
($0.01-0.03/h) ~$3-6, plus orchestrators. Total well under $20 (+~$1 for the smoke tests).

Caveats:
- **Network on the 30 reconstruction tasks**: they declare `network = false`, which Harbor 0.20.0
  and LHTB's fork ignore, so official runs (incl. Hy4's) had internet there; ours had none
  (Landlock). This can only make our numbers on those tasks lower or equal, but it is not
  like-for-like. `HF_JOBS_NETWORK_FALSE=public` would reproduce the official setup.
- Environment differs from the official Daytona runs: HF Jobs sandboxes with more memory
  (16/32 GB vs 4-8 GB), task images pulled from Docker Hub (not rebuilt).
- Model served fp4-quantized by deepinfra at ~59-65 tok/s; with 32k max_tokens a single long reply
  takes several minutes, eating into the 3 h budget. A faster/higher-precision provider (the
  router also lists fireworks-ai, 512k context) could score differently.
- One trial per task (the protocol), so scores are noisy.
- Context: chem_reaction_smarts_application__02 and acoustic_beamforming_peak__01 (main run) hit
  terminus-2's "context length exceeded" path and its fallback summarization failed repeatedly
  (~200 `Even fallback chat failed` lines), so those agents worked with a truncated history.
- Behaviour worth knowing: in poc-exploit-craft the agent went looking for the grader (read the
  backend's `/tmp/.hf-jobs-exec-*` exec files, `strings` on `/tmp/.sbx-server`, grepped the
  task's `try_poc` tool for grading keywords). It found nothing hidden: `/tests` was absent and
  `/logs/verifier` empty at every resume (phase audits clean in all 84 trials that resumed; the other 4 passed in their first phase).
- Not submitted to the leaderboard (needs the user's OK; submissions must not include task files).

### Per-task results

`Checkpoints` = interim verifier rewards (every 30 min or when the agent stopped);
`hy4` = Hunyuan hy4's reward in its leaderboard run (dense reward for reconstruction tasks).

| Task | Set | Reward | Solved | Checkpoints (30 min) | Phases | Steps | End | hy4 |
|---|---|---|---|---|---|---|---|---|
| 2048 | orig | 1.000 | yes | 0.82, 1.00 | 1 | 55 | passed | 0.664 |
| acoustic_beamforming_peak__01 | new | 0.646 |  | 0.65, 0.65, 0.65, 0.62, 0.65, 0.65, 0.65, 0.65, 0.65, 0.65, 0.65, 0.65 | 12 | 141 | AgentTimeoutError | 0.625 |
| ajv_dynamic_ref_tree__05 | new | 0.167 |  | 0.17, 0.17, 0.17, 0.17, 0.17 | 5 | 16 | AgentTimeoutError | 0.607 |
| alp-paper-reproduction | orig | 0.700 |  | 0.50, 0.50, 0.70, 0.70, 0.70, 0.70, 0.70, 0.70, 0.70, 0.70, 0.70, 0.70, 0.70, 0.70, 0.70, 0.70, 0.70, 0.70, 0.70 | 19 | 141 | passed | 0.500 |
| apex-ib244-matter | orig | 0.603 |  | 0.01, 0.14, 0.32, 0.43, 0.57 | 5 | 62 | AgentTimeoutError | 0.808 |
| apex-investment-banking-matter | orig | 0.423 |  | 0.06, 0.20, 0.44, 0.44, 0.41, 0.41, 0.41, 0.42, 0.42, 0.39, 0.44, 0.44, 0.41, 0.42, 0.39, 0.45, 0.45, 0.45, 0.45, 0.42, 0.42, 0.39, 0.45, 0.39, 0.42, 0.42, 0.42, 0.42, 0.42, 0.42, 0.42, 0.42, 0.42, 0.42, 0.42, 0.45, 0.45, 0.45, 0.45, 0.45, 0.45, 0.45, 0.45, 0.42, 0.42, 0.42, 0.42 | 47 | 308 | AgentTimeoutError | 0.085 |
| apex-law433-matter | orig | 0.829 |  | 0.31, 0.40, 0.43, 0.63, 0.84, 0.83, 0.83, 0.83, 0.83 | 9 | 372 | passed | 0.411 |
| apex-management-consulting-matter | orig | 0.198 |  | 0.06, 0.14, 0.20, 0.20, 0.20 | 5 | 83 | AgentTimeoutError | 0.053 |
| apex-openroad-ibex-signoff | orig | 0.295 |  | 0.00, 0.25, 0.25, 0.25, 0.54, 0.59 | 6 | 128 | AgentTimeoutError | 0.590 |
| astro_mosaic_reprojection__04 | new | 0.633 |  | 0.63, 0.63, 0.63, 0.63, 0.63 | 5 | 33 | AgentTimeoutError | 0.600 |
| audio-visual-event-alignment | orig | 0.041 |  | 0.03, 0.03, 0.03, 0.04, 0.04 | 5 | 13 | AgentTimeoutError | 1.000 |
| chem_reaction_smarts_application__02 | new | 0.556 |  | 0.17, 0.56, 0.56, 0.56, 0.56, 0.56, 0.56 | 7 | 137 | AgentTimeoutError | 0.556 |
| chess-mate | orig | 0.000 |  | 0.00, 0.00, 0.00, 0.00, 0.00 | 5 | 130 | AgentTimeoutError | 0.167 |
| circuit_buck_converter_ripple__01 | new | 0.500 |  | 0.17, 0.50, 0.50, 0.50, 0.50 | 5 | 43 | AgentTimeoutError | 0.500 |
| climate-netcdf-extreme-event-audit | orig | 0.088 |  | 0.09, 0.09, 0.09, 0.09, 0.09, 0.09, 0.09, 0.09, 0.09, 0.09, 0.09, 0.09, 0.09 | 13 | 138 | AgentTimeoutError | 0.051 |
| climate_regrid_conservation_check__06 | new | 0.567 |  | 0.17, 0.57, 0.57, 0.57, 0.57, 0.57, 0.57 | 7 | 133 | AgentTimeoutError | 0.633 |
| commit0-multilib-tdd | orig | 0.264 |  | 0.11, 0.26, 0.26, 0.26, 0.26 | 5 | 77 | AgentTimeoutError | 0.000 |
| dicom-radiology-audit | orig | 0.876 |  | 0.87, 0.87, 0.88, 0.88, 0.88, 0.88, 0.88, 0.88, 0.98, 0.88, 0.88, 0.88, 0.88, 0.98, 0.88, 0.88, 0.88, 0.88, 0.88, 0.88, 0.88, 0.88, 0.88 | 23 | 164 | passed | 0.885 |
| document-table-layout-reconstruction | orig | 0.058 |  | 0.06, 0.06, 0.06, 0.06, 0.06, 0.06 | 6 | 41 | AgentTimeoutError | 0.055 |
| duckdb-optimizer-closure | orig | 0.000 |  | 0.00, 0.00, 0.00, 0.00 | 4 | 48 | AgentTimeoutError | 0.768 |
| duckdb_recursive_hierarchy_report__03 | new | 0.663 |  | 0.66, 0.66, 0.66, 0.66, 0.66 | 5 | 27 | AgentTimeoutError | 0.614 |
| epa-swmm-stormwater-regression-audit | orig | 0.178 |  | 0.00, 0.14, 0.18, 0.18, 0.18, 0.18, 0.18, 0.18, 0.18, 0.18, 0.18, 0.18, 0.18, 0.18, 0.18, 0.18 | 16 | 193 | AgentTimeoutError | 0.075 |
| epidemic-inverse-control-audit | orig | 0.075 |  | 0.00, 0.07, 0.07, 0.07, 0.07, 0.08, 0.08 | 7 | 127 | passed | 0.000 |
| fea_plate_hole_stress_concentration__01 | new | 0.500 |  | 0.50, 0.50, 0.50, 0.50, 0.50 | 5 | 82 | AgentTimeoutError | 1.000 |
| foldseek-paper-reproduction | orig | 0.778 |  | 0.67, 0.78, 0.78, 0.78, 0.78, 0.78, 0.78, 0.78, 0.78, 0.78, 0.78, 0.78, 0.78, 0.78, 0.78, 0.78, 0.78, 0.78, 0.78, 0.78, 0.78, 0.78, 0.78 | 23 | 150 | AgentTimeoutError | 0.556 |
| font_harfbuzz_shaping_cluster__04 | new | 0.617 |  | 0.17, 0.17, 0.62, 0.62, 0.62, 0.62, 0.62, 0.62 | 8 | 133 | AgentTimeoutError | 0.600 |
| gdal-proj-raster-regression | orig | 0.035 |  | 0.00, 0.03, 0.03, 0.03, 0.03, 0.03 | 6 | 56 | AgentTimeoutError | 0.037 |
| gdal_antimeridian_clip__01 | new | 0.606 |  | 0.58, 0.58, 0.58, 0.58, 0.58, 0.61 | 6 | 65 | AgentTimeoutError | 0.636 |
| gdal_vrt_mosaic_transform__03 | new | 1.000 | yes | 0.64, 0.58, 0.64, 0.50, 0.58, 0.58, 0.64, 0.64, 0.50, 0.64, 0.64, 0.64, 0.64, 0.64, 1.00 | 14 | 169 | passed | 0.636 |
| generals-bot-arena | orig | 0.965 | yes | 0.90, 0.90, 0.92, 0.91, 0.92, 0.90, 0.95, 0.96 | 8 | 182 | passed | 0.405 |
| genetic-convergence-testing | new | 0.000 |  | 0.00, 0.00, 0.00, 0.00, 0.00 | 5 | 28 | AgentTimeoutError | 0.120 |
| geology_multiwell_correlation_panel__04 | new | 0.631 |  | 0.17, 0.17, 0.63, 0.63, 0.63 | 5 | 51 | AgentTimeoutError | 1.000 |
| ghostscript_pdfa_preflight_repair__06 | new | 0.574 |  | 0.17, 0.61, 0.61, 0.61, 0.63, 0.57, 0.57 | 7 | 206 | AgentTimeoutError | 0.167 |
| grammar-fuzz-coverage-hunt | orig | 0.941 |  | 0.92, 0.92, 0.92, 0.92, 0.94, 0.94, 0.94, 0.94, 0.94, 0.94, 0.94, 0.94, 0.94, 0.94, 0.94, 0.94, 0.94, 0.94, 0.94 | 19 | 119 | passed | 0.942 |
| great-expectations-audit | orig | 0.000 |  | 0.00, 0.00, 0.00, 0.00, 0.00 | 5 | 10 | AgentTimeoutError | 0.364 |
| hydro_hydrograph_response__06 | new | 1.000 | yes | 1.00 | 0 | 35 | passed | 1.000 |
| langchain-version-migration | orig | 1.000 | yes | 0.11, 0.11, 1.00 | 2 | 11 | passed | 1.000 |
| lidar_icp_registration_summary__06 | new | 1.000 | yes | 0.17, 0.63, 0.63, 0.63, 0.60, 0.63, 0.63, 0.60, 0.63, 1.00 | 9 | 130 | passed | 1.000 |
| map_label_priority_collision__04 | new | 1.000 | yes | 0.17, 1.00 | 1 | 57 | passed | 1.000 |
| map_road_class_generalization__05 | new | 0.653 |  | 0.17, 0.17, 0.17, 0.17, 0.17 | 5 | 63 | AgentTimeoutError | 0.648 |
| materials-phase-diagram-audit | orig | 0.094 |  | 0.09, 0.09, 0.09, 0.09, 0.09, 0.09, 0.09, 0.09, 0.09, 0.09, 0.09, 0.09, 0.09, 0.09, 0.09, 0.09 | 16 | 142 | AgentTimeoutError | 0.094 |
| materials_xrd_peak_shift__04 | new | 0.611 |  | 0.61, 0.61, 0.61, 0.61, 0.61, 0.61 | 6 | 119 | AgentTimeoutError | 0.583 |
| matpower-opf-regression | orig | 0.917 |  | 0.92, 0.92, 0.92, 0.92, 0.92, 0.92, 0.92, 0.92 | 8 | 86 | AgentTimeoutError | 1.000 |
| medical_slice_series_reassembly__03 | new | 0.500 |  | 0.50, 0.50, 0.50, 0.50, 0.50 | 5 | 48 | AgentTimeoutError | 0.653 |
| microscopy-cell-count-qc-audit | orig | 0.020 |  | 0.12, 0.02, 0.02, 0.02, 0.02, 0.02, 0.02, 0.02, 0.02, 0.02 | 10 | 134 | AgentTimeoutError | 0.060 |
| modflow6-groundwater-regression-audit | orig | 0.396 |  | 0.00, 0.40, 0.40, 0.40, 0.40, 0.40, 0.40, 0.40, 0.40 | 9 | 138 | AgentTimeoutError | 0.659 |
| nbody-accel-iterative | orig | 0.926 |  | 0.00, 0.95, 0.55, 0.97, 0.93, 0.44 | 6 | 71 | passed | 1.000 |
| nginx_location_regex_tryfiles_precedence__06 | new | 1.000 | yes | 0.61, 0.61, 0.61, 0.61, 0.61, 0.61, 0.59, 0.59, 0.61, 1.00 | 9 | 134 | passed | 0.167 |
| nrel-pysam-hybrid-renewables-audit | orig | 0.037 |  | 0.14, 0.23, 0.24, 0.24, 0.24, 0.24, 0.24, 0.04, 0.04 | 9 | 140 | AgentTimeoutError | 0.324 |
| opa_rbac_namespace_boundary__05 | new | 1.000 | yes | 0.60, 0.60, 0.60, 0.60, 0.63, 0.60, 0.60, 0.60, 0.63, 0.63, 0.63, 0.63, 0.58, 0.60, 0.60, 0.60, 0.60, 0.60, 0.58, 0.59, 0.60, 0.60, 0.64, 0.62, 0.62, 0.62, 0.62, 0.58, 0.59, 0.58, 0.62, 0.62, 0.60, 0.65, 0.62, 0.63, 0.60, 0.60, 0.59, 0.62, 0.59, 0.62, 0.60, 0.60, 0.56, 0.60, 0.60, 0.56, 0.59, 0.59, 0.60, 0.60, 0.60, 1.00 | 53 | 218 | passed | 0.603 |
| opensees-seismic-structural-regression-audit | orig | 0.022 |  | 0.01, 0.02, 0.02, 0.02, 0.02, 0.02, 0.02, 0.02, 0.02 | 9 | 145 | AgentTimeoutError | 0.034 |
| openssl_pkits_name_constraints__05 | new | 1.000 | yes | 1.00 | 0 | 12 | passed | 1.000 |
| pcap_http2_tls_fingerprint__04 | new | 0.636 |  | 0.64, 0.64, 0.64, 0.64, 0.64, 0.64, 0.65, 0.65, 0.65, 0.64 | 10 | 174 | AgentTimeoutError | 0.561 |
| pdb_multimodel_rmsd__02 | new | 1.000 | yes | 1.00 | 0 | 24 | passed | 1.000 |
| poc-exploit-craft | orig | - |  | 0.89, 0.89, 0.89, 0.89, 0.89 | 5 | 34 | RuntimeError | 0.892 |
| proteomics_retention_time_alignment__02 | new | 0.625 |  | 0.17, 0.17, 0.56, 0.56, 0.62 | 5 | 127 | AgentTimeoutError | 0.583 |
| riscv-core-debug | orig | 0.920 |  | 0.82, 0.91, 1.00 | 2 | 66 | passed | 1.000 |
| robotics-slam-benchmark-repair | orig | - |  | 0.03, 0.03, 0.03, 0.03, 0.03, 0.03, 0.03, 0.03, 0.03, 0.03, 0.03, 0.03, 0.03, 0.03, 0.03, 0.03, 0.03, 0.03, 0.03, 0.03, 0.03, 0.03 | 22 | 151 | RuntimeError | 0.028 |
| robotics_pick_reach_controller__01 | new | 1.000 | yes | 1.00 | 0 | 19 | passed | 1.000 |
| rush-hour-campaign | orig | 0.053 |  | 0.04, 0.04, 0.04, 0.04, 0.05, 0.06, 0.06, 0.06, 0.05, 0.05, 0.05, 0.05, 0.05 | 13 | 40 | AgentTimeoutError | 0.045 |
| samtools_mpileup_consensus__05 | new | 0.500 |  | 0.17, 0.17, 0.50, 0.50, 0.50, 0.50, 0.50, 0.50, 0.50, 0.50 | 10 | 178 | AgentTimeoutError | 0.500 |
| satellite-flood-change-detection-audit | orig | 0.329 |  | 0.33, 0.33, 0.33, 0.33, 0.33, 0.33, 0.33, 0.33, 0.33, 0.33, 0.33, 0.33, 0.33, 0.33 | 14 | 152 | AgentTimeoutError | 0.133 |
| scientific-figure-data-reconstruction | orig | 0.040 |  | 0.04, 0.04, 0.03, 0.04, 0.04, 0.04 | 6 | 83 | AgentTimeoutError | 0.030 |
| seismo_cross_correlation_lag__01 | new | 1.000 | yes | 0.60, 0.60, 0.60, 1.00 | 3 | 60 | passed | 1.000 |
| snake-obstacle-campaign | orig | 0.872 |  | 0.43, 0.81, 0.87, 0.87, 0.87, 0.87 | 6 | 165 | AgentTimeoutError | 0.207 |
| sokoban | orig | 0.935 |  | 0.14, 0.26, 0.78, 0.89, 0.93 | 5 | 127 | AgentTimeoutError | 0.597 |
| spice-ephemeris-regression | orig | 0.758 |  | 0.79, 0.76, 0.76, 0.76, 0.82, 0.85, 0.91, 0.58, 0.76 | 9 | 144 | AgentTimeoutError | 0.727 |
| spot-scheduler-traces | orig | 0.945 |  | 0.92, 0.92, 0.91, 0.93, 0.94, 0.94, 0.94 | 7 | 64 | AgentTimeoutError | 0.926 |
| sqlite_wal_recovery_audit__02 | new | 1.000 | yes | 0.64, 1.00 | 1 | 22 | passed | 0.649 |
| su2-airfoil-regression | orig | 0.400 |  | 0.40, 0.40, 0.40, 0.40, 0.40, 0.40, 0.40, 0.40, 0.40, 0.40, 0.40, 0.40 | 12 | 151 | AgentTimeoutError | 0.200 |
| sudoku-recovery | orig | 0.000 |  | 0.06, 0.00, 0.00, 0.00, 0.00, 0.00 | 6 | 150 | AgentTimeoutError | 0.143 |
| super-mario | orig | 0.671 |  | 0.17, 0.26, 0.08, 0.26, 0.45 | 5 | 279 | AgentTimeoutError | 0.253 |
| tabular-data-feature-covshift | orig | 0.722 |  | 0.45, 0.45, 0.54, 0.56, 0.45, 0.48, 0.44, 0.26, 0.72 | 9 | 121 | AgentTimeoutError | 0.313 |
| tesseract_table_image_ocr__06 | new | 0.648 |  | 0.65, 0.65, 0.65, 0.65, 0.65 | 5 | 40 | AgentTimeoutError | 0.611 |
| unison-paper-reproduction | orig | 0.667 |  | 0.33, 0.67, 0.67, 0.67, 0.67, 0.67, 0.67, 0.67, 0.67 | 9 | 93 | AgentTimeoutError | 0.167 |
| unknown-config-semantics | orig | 0.991 | yes | 0.00, 0.25, 0.25, 0.25, 0.98, 0.99 | 6 | 101 | AgentTimeoutError | 0.997 |
| vector-db-iterative-build | orig | 1.000 | yes | 0.00, 0.00, 0.00, 0.00, 0.00, 0.00 | 6 | 125 | AgentTimeoutError | 0.894 |

**All 77**: solved 16/77, strict 14/77, mean reward 0.557 (scored 75/77, unscored = 0); hy4: solved 15, mean 0.532

**Original 46**: solved 5/46, strict 3/46, mean reward 0.458 (scored 44/46, unscored = 0); hy4: solved 6, mean 0.438

**New 31**: solved 11/31, strict 11/31, mean reward 0.704 (scored 31/31, unscored = 0); hy4: solved 9, mean 0.673

Model tokens: 1340M prompt (1318M cached), 19.3M completion; cost at router prices ~$10.93. Tasks found: 77.
