# Handoff: PLE evaluation of GLM-5.3-Flash on Hugging Face Jobs

You are continuing work that started in a local Claude Code session. The goal is a
benchmark score for **`zai-org/GLM-5.3-Flash`** on **Physical-Engineering's Last Exam (PLE)**,
the 29-task public dev set at https://huggingface.co/datasets/google/physical-engineerings-last-exam
(gated; pinned dataset commit `e0c21fa558c3127785656398e3b3bd7da5e5a5a6`), run with
[Harbor](https://github.com/laude-institute/harbor) **0.20.0** and everything on Hugging Face:
task sandboxes as HF Jobs, the model through HF Inference Providers, and the Harbor
orchestrator itself in a CPU Job. You run in a cloud environment so the work continues while
the user's laptop is closed. Read `README.md` first; this file is the state and the rules.

## Environment

- This repo (`NielsRogge/harbor-hf-jobs`, private) is your working copy; you may commit and
  push to it. Commit before launching a job: `scripts/launch_job.sh` ships the committed HEAD
  to the job as an archive and refuses a dirty tree.
- Env vars: `HF_TOKEN`, `HF_BILL_TO=huggingface`, `HF_JOBS_NAMESPACE=huggingface`,
  `TRACES_REPO=OpenEvals/ple-harbor-traces`. The judge key is in
  `~/.config/harbor-hf-jobs/judge_api_key` (the launcher passes it as a job secret). Never
  print, log, or commit any token or key.
- The `HF_TOKEN` is the user's fine-grained token `physical-engineerings-last-exam`: gated-repo
  read, Inference Providers + `job.write` + repo write on the `huggingface` org. **Never refresh
  or regenerate it**: a refresh invalidates the value running jobs hold (a pilot died of a 401
  that way).
- `uvx --from harbor==0.20.0 --with huggingface_hub==2.4.0 ...` can take 5–15 min to set up
  an environment; when only `huggingface_hub` is needed, use
  `uvx --from huggingface_hub==2.4.0 ...` (fast). Don't run two cold `uvx` setups at once
  (they contend on the cache lock).

## Rules (from the user; do not relax them)

1. **The `huggingface` org is additive-only.** Create new repos/files; never delete,
   overwrite or change existing ones. Exceptions the user approved: a run's own
   `traces/<job>/` and `results/<job>.json` (the tools rewrite those), and the test Space /
   container repo for `backfeed-energization-reply` described below (your own artifacts).
   Also approved (2026-12-01): replacing the README of `huggingface/lhtb-harbor-traces` (it had
   been created with the PLE card) with `harbor_hf/dataset_card_lhtb.md`.
   Check a name is free before creating anything.
2. **Benchmark data stays private.** PLE's access terms forbid redistribution: traces, run
   archives, Spaces and images containing task files must be private. `harbor_hf/upload.py`
   refuses public datasets. Never publish anything containing task content.
3. Run everything on HF Jobs, not locally (`scripts/launch_job.sh`, `MODE=run|regrade|selftest`).
4. Ask the user before: creating Spaces, enabling paid hardware, anything public, pushing to
   repos other than this one, or deleting anything. The user may be away; leave the question in
   your final message and continue with work that doesn't need the answer.
5. The user prefers Harbor's `terminus-2` agent for the first full score; `codex` was chosen
   for world tasks only if an MCP-capable agent becomes necessary (see below).
6. A separate session is preparing an upstream contribution to Harbor's built-in
   `hf-sandbox` (Harbor 0.26 added one, but it needs prebuilt `docker_image` and supports no
   network policies, so it can't run PLE). Don't duplicate that work.

## How the stack works (short)

- `harbor_hf/hf_jobs.py`: Harbor environment on `huggingface_hub.Sandbox` (2.4.0). Replays
  single-stage Dockerfiles inside the sandbox; picks the smallest CPU flavor covering the
  task's cpus/memory; enforces `no-network` with **Landlock** (outbound TCP denied for every
  command after the build, incl. terminus-2's tmux shell; HF sandboxes have no NET_ADMIN or
  user namespaces) and `allowlist` with a loopback CONNECT proxy started outside Landlock plus
  Landlock port rules (proxy port 18443 + `HF_JOBS_LOOPBACK_PORTS`, default 8765 for PLE's
  judge relay). Graders with `verifier_image = "task"` replay the task image and copy
  `tests/` to `/tests`. Known limits: Landlock filters ports not addresses; UDP not blocked.
- `harbor_hf/judge_tasks.py`: local task copy whose `checks-judge`/`rubric` verifiers allow
  only the judge host (`api.anthropic.com`, judge `claude-opus-5-5`, the official one).
- `harbor_hf/live.py`: during a run, pushes each finished trial's trace +
  `results/<job>.json` and prints `TRIAL`/`PROGRESS`/`ALERT` lines in the job logs.
- `harbor_hf/regrade.py` + `MODE=regrade RUN=<job>`: re-run only the verifier from a run
  archive (agents are not repeated).
- `scripts/status.sh <job>`: orchestrator jobs, running sandboxes, per-task results from the Hub.
- Harbor doesn't print progress without a TTY; watch `TRIAL`/`ALERT` lines and
  `hf jobs inspect <id> --namespace huggingface` instead. `run_ple.sh` passes `--yes`
  (needed when tasks read host env vars like `JUDGE_*`).

## Generic benchmark runner (2026-12-01, branch claude/glm-ple-eval-continue-nryyuc off main)

Goal (user): one repo that runs any Harbor benchmark on the Hub (PLE, LHTB, Terminal-Bench, ...).
- `harbor_hf/benchmark.py` + `harbor_hf/benchmarks/<name>.yaml`: a profile per benchmark (task
  source + pinned revision, optional prepare hook, `HF_JOBS_*` sandbox defaults, per-harness agent
  defaults, scoring metric/subsets, traces repo). `ple.yaml` (+ `ple.py`: judge allowlist hook) and
  `terminal_bench.yaml` (v4.1.0; profile only).
- `harbor_hf/run.py` replaces the logic of `run_ple.sh`: always fetches the task dirs at the pinned
  revision into `<jobs>/<benchmark>-data/tasks` and runs `harbor run -c <generated config>` (the old
  script used `--repo` for non-judge runs); same agent kwargs as before. Refuses tasks the backend
  can't run (compose, GPU, multi-stage without prebuilt image) unless `SKIP_UNSUPPORTED=1`:
  Terminal-Bench 4.1.0 has 18/66 such tasks (11 compose, 3 GPU, 4 multi-stage).
- `harbor_hf/scoring.py`: generic scorer (`mean` or `solved`@threshold, subsets, `--extra/--prefer/--drop`);
  `harbor_hf/score.py` wraps it for PLE. Checked: identical tables and scores for GLM-5.3 (0.2657)
  and GLM-5.3-Flash (0.2726) vs. the old scorer, plus the world/other split.
- `scripts/launch_job.sh`: `BENCHMARK=` (default ple) -> `scripts/run_benchmark.sh`; `run_ple.sh` wraps it.
- Dropped: `HARBOR_BACKEND=modal` and `WORLD_IMAGE_TAG` (set `HF_JOBS_IMAGE_TEMPLATE` instead).
- Default traces repo for PLE is now `OpenEvals/ple-harbor-traces` (as in README/score.py on main).
- Not yet: LHTB as a profile (waits for PR #4: drop-in harness as a prepare hook, `lhtb_agent`
  via `agents.terminus-2.import_path`, `scoring.metric: solved` with 46/31 subsets); per-profile
  dataset cards in live.py/upload.py (both touched by #4).
- 2026-12-03: #4 (LHTB) and #5 (Terminal-Bench) merged into main; main merged into this branch.
  LHTB and Terminal-Bench are now profiles (`lhtb.yaml` + `lhtb.py` hook: drop-in harness and URL
  filter; `terminal_bench.yaml`); `run_lhtb.sh` / `run_terminal_bench.sh` are BENCHMARK wrappers.
  Support check = `harbor_hf.compat` minus single-service compose files and Dockerfile limits for
  prebuilt images: PLE 29/29, LHTB 76/77 (chess-mate needs its referee sidecar: in every LHTB run
  so far it ran without it and with internet, scoring 0 vs 0.14-0.17 on the leaderboard;
  user decision 2026-12-03: skip it and report LHTB over 76 tasks, see docs/LHTB.md), Terminal-Bench 4.1.0 43/66. Smoke tests through the runner after the merge:
  PLE (Hy4-flash) engineers-estimate-check 0.565, frame-extension-method 0.336 (run
  ple-tencent-Hy4-flash-20261203-110649-df8ac8, OpenEvals/ple-harbor-traces); LHTB (Hy4-flash,
  900 s budget, 300 s checkpoints) 2048 0.545 (2 phases, checkpoints 0.27/0.36),
  langchain-version-migration 0.0 (run lhtb2-tencent-Hy4-flash-20261203-121318-926464);
  Terminal-Bench (Inkling-2-Mini, 10-turn cap) fin-saccr-rwa 0, layout-config-recreation 0,
  graders ran (run tb-v4.1.0-thinkingmachines-Inkling-2-Mini-20261203-120205-43c0dc).
- Smoke tests (Hy4-flash, deepinfra): terminus-2 frame-extension-method + engineers-estimate-check
  (orchestrator `6b0eea486c5d61fff1935c53`, run `ple-tencent-Hy4-flash-20261201-154103`); codex
  frame-extension-method (`6b0eea4c54072e8b7174d8e3`, run `ple-tencent-Hy4-flash-codex-20261201-154030`).

## PLE quant runs with Pi 1.10 + MCP (launched 2026-12-17 ~12:55 UTC)

Quants from the Local LLM Leaderboard (all self-served runs except NVFP4, in DeepSWE rank order),
`scripts/ple_quants.sh`: AGENT=pi, Pi 1.10.0 (`@earendil-works/pi-coding-agent`) with the task's MCP
servers through Pi's built-in MCP (exposure `direct`, `harbor_hf/pi_agent.py`), 1 attempt,
TIMEOUT_MULTIPLIER 2.0, JOB_TIMEOUT 24h, dataset cff3e54, text only (no image input). llama.cpp /
TabbyAPI runs are 2 jobs each (15 + 14 tasks, 4 slots); the two vLLM runs (ThinkingCap FP8, Swift FP8,
reasoning xhigh) are one job each (16 at a time). 50 H200 (the cap) + 2 RTX PRO 6000 (EXL3).
Traces: OpenEvals/ple-harbor-traces (private). Measured 3-6.5 h per job (see results).
Score a split run: `python -m harbor_hf.scoring --benchmark ple <part 1 job name> <part 2 job name>`.

Results so far (19:53 UTC; mean over all 29 tasks, errored trials count 0; wall time = longest job):

| Model | Quant | Mean | Scored | Hardware, time |
|---|---|---|---|---|
| ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF | IQ3_XXS | 0.260 | 29/29 | 2x h200, 5.2 h |
| bottlecapai/ThinkingCap-Qwen4-35B-A3B-FP8 (vLLM) | FP8 | 0.240 | 27/29 (2 errors) | 1x h200, 3.3 h |
| unsloth/Qwen4-35B-A3B-GGUF | Q8_0 | 0.233 | 29/29 | 2x h200, 5.5 h |
| unsloth/Qwen3.8-Flash-Next-GGUF | UD-Q2_K_XL | 0.232 | 29/29 | 2x h200, 6.4 h |
| ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF | Q4_K_S | 0.227 | 29/29 | 2x h200, 4.7 h |
| bottlecapai/ThinkingCap-Qwen4-35B-A3B-GGUF | Q8_0 | 0.226 | 29/29 | 2x h200, 3.1 h |
| ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF | IQ3_S | 0.225 | 29/29 | 2x h200, 5.7 h |
| ukisai/Swift-Qwen4-35B-A3B-FP8 (vLLM) | FP8 | 0.214 | 29/29 | 1x h200, 5.2 h |
| ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF | Q3_K_XL | 0.212 | 29/29 | 2x h200, 4.8 h |
| QUASAR-QAT/Qwen4-35B-A3B-GGUF | Q4_K_M | 0.209 | 29/29 | 2x h200, 5.2 h |
| unsloth/Qwen4-35B-A3B-GGUF | UD-Q4_K_XL | 0.206 | 29/29 | 2x h200, 4.9 h |

Runs take 3-6.5 h per job, not the 9-10 h estimated. ThinkingCap FP8 errors (data-hall-mep-routing-offset,
data-hall-device-takeoff) still to re-run; Qwen4 EXL3 part 2 had an eor-review-corrections verifier error.
The spread (0.21-0.26) is within what one attempt per task can separate, so treat it as noisy.

Sandbox idle timeout (from the DeepSWE session, 20:35 UTC): sandboxes were created with a 60 min idle
timeout, so a reply from a slow self-served model that took over an hour got the sandbox reclaimed
mid-trial ("HF sandbox unreachable ... endpoint is in error"): ~7 trials so far, on the data-hall tasks
and emergency-spillway-check. The default is now 8h (626863f), for launches after 20:40; running jobs keep
60m. 7 other trials failed the Pi preinstall (npm ETARGET on an @aws-sdk dependency, likely transient).
Re-run all of these errored trials once the queue drains.

Later changes: `ple_refill.sh` launches a split run as one 29-task job when only one H200 is free.
`PLE_FLAVOR=rtx-pro-6000` moves runs to RTX PRO 6000, but those count against the 15-GPU RTX cap
(AGENTS.md, PR #26): a 26-job RTX launch at ~16:45 broke it (38 total) and 24 jobs were cancelled within
~15 min, keeping qwen4-q2 on 2 RTX; the rest went back to the H200 queue. At ~18:35 the total read 51/50
after another session's DeepSWE job and an H200 task sandbox started just after a refill launch; the
newest run (inkling-iq1) was cancelled and requeued.

H200 cap incident (13:05-13:10 UTC): `hf jobs ps` without `--limit 0` lists only 100 jobs (mostly
sandboxes), so the counts missed another session's 10 DeepSWE DeepSeek-V4.1-Flash UD-IQ2_XXS h200x2 jobs
(20 H200, running since Dec 16/17). The launches above therefore put the total at 70, and a refill pass
briefly launched 28 more H200 jobs (cancelled within ~2 min, before loading models). Fixed by cancelling
the ten 2-job runs of the third batch (qwen4-q2, swift-q4, gsq-iq2s, gsq-q3kxxs, ablit-q4, gsq-q3k,
quasar-q8, quasar-iq3s, unbound-q4km, ablit-q2): back to 50 (30 ours + 20 DeepSeek). Running now:
the first 16 quants + swift-fp8. `scripts/ple_refill.sh` (now `--limit 0`) relaunches those ten and
then the fourth batch (QUASAR Q2_K_XL/IQ2_S/IQ1_S, Inkling 2 Mini GGUFs, Qwen3.8-27B super-adapter,
Qwen4 UD-IQ1_S, Flint v1.1) in rank order as H200s free up, from a queue file in the session
scratchpad. AGENTS.md now says `--limit 0`.

History: a first launch at ~11:30 used Pi 0.73.1 (`@mariozechner/`, May 2026), which has no MCP, so the
12 world tasks had no apps tools; all 31 of its jobs were cancelled after ~1 h. Pi 1.10 smoke
(ple-Qwen-Qwen4-35B-A3B-pi-20261217-123032-e2a20b, API Qwen4 via primeintellect): engineers-estimate-check
0.326 with 25 mcp__apps__* calls (excel_v2, pdfs, word_v2, filesystem), lv-cable-sizing 0.0.
Jobs (label part job):
  q38fn-q4 1/2 huggingface/6b23d95e0b2303e8158f5507
  q38fn-q4 2/2 huggingface/6b23d95fecc075d8acb934ff
  q38fn-iq1 1/2 huggingface/6b23d960ecc075d8acb93505
  q38fn-iq1 2/2 huggingface/6b23d961ecc075d8acb9350a
  tcap-q8 1/2 huggingface/6b23d9630b2303e8158f5511
  tcap-q8 2/2 huggingface/6b23d964ecc075d8acb93511
  tcap-fp8 1/1 huggingface/6b23d965ecc075d8acb93518
  q38fn-q2 1/2 huggingface/6b23d966ecc075d8acb9351b
  q38fn-q2 2/2 huggingface/6b23d9670b2303e8158f551e
  qwen4-exl3 1/2 huggingface/6b23d9690b2303e8158f5523
  qwen4-exl3 2/2 huggingface/6b23d96aecc075d8acb93522
  tcap-q4km 1/2 huggingface/6b23d96becc075d8acb93524
  tcap-q4km 2/2 huggingface/6b23d96decc075d8acb93528
  quasar-q4xl 1/2 huggingface/6b23d96e0b2303e8158f552f
  quasar-q4xl 2/2 huggingface/6b23d96f0b2303e8158f5531
  gsq-iq3s 1/2 huggingface/6b23d970ecc075d8acb93531
  gsq-iq3s 2/2 huggingface/6b23d971ecc075d8acb93533
  qwen4-q4 1/2 huggingface/6b23d973ecc075d8acb93538
  qwen4-q4 2/2 huggingface/6b23d974ecc075d8acb9353a
  gsq-q4ks 1/2 huggingface/6b23d9750b2303e8158f553b
  gsq-q4ks 2/2 huggingface/6b23d976ecc075d8acb9353c
  gsq-q3kxl 1/2 huggingface/6b23d9780b2303e8158f5540
  gsq-q3kxl 2/2 huggingface/6b23d979ecc075d8acb93540
  quasar-q4km 1/2 huggingface/6b23d97aecc075d8acb93547
  quasar-q4km 2/2 huggingface/6b23d97becc075d8acb93549
  gsq-iq3xxs 1/2 huggingface/6b23d97d0b2303e8158f5547
  gsq-iq3xxs 2/2 huggingface/6b23d97e0b2303e8158f554f
  qwen4-q8 1/2 huggingface/6b23d97fecc075d8acb93551
  qwen4-q8 2/2 huggingface/6b23d9800b2303e8158f5559
  gsq-q2kxl 1/2 huggingface/6b23d982ecc075d8acb93555
  gsq-q2kxl 2/2 huggingface/6b23d983ecc075d8acb9355a
  swift-fp8 1/1 huggingface/6b23d98f0b2303e8158f5573
  qwen4-q2 1/2 huggingface/6b23d9910b2303e8158f557a
  qwen4-q2 2/2 huggingface/6b23d993ecc075d8acb93573
  swift-q4 1/2 huggingface/6b23d9950b2303e8158f5581
  swift-q4 2/2 huggingface/6b23d996ecc075d8acb93577
  gsq-iq2s 1/2 huggingface/6b23d9990b2303e8158f5588
  gsq-iq2s 2/2 huggingface/6b23d99a0b2303e8158f558d
  gsq-q3kxxs 1/2 huggingface/6b23d99d0b2303e8158f5593
  gsq-q3kxxs 2/2 huggingface/6b23d99e0b2303e8158f5595
  ablit-q4 1/2 huggingface/6b23d9a1ecc075d8acb93582
  ablit-q4 2/2 huggingface/6b23d9a30b2303e8158f55a3
  gsq-q3k 1/2 huggingface/6b23d9a60b2303e8158f55a6
  gsq-q3k 2/2 huggingface/6b23d9a7ecc075d8acb93587
  quasar-q8 1/2 huggingface/6b23d9aaecc075d8acb9358b
  quasar-q8 2/2 huggingface/6b23d9abecc075d8acb93590
  quasar-iq3s 1/2 huggingface/6b23d9aeecc075d8acb93594
  quasar-iq3s 2/2 huggingface/6b23d9af0b2303e8158f55b0
  unbound-q4km 1/2 huggingface/6b23d9b1ecc075d8acb93599
  unbound-q4km 2/2 huggingface/6b23d9b3ecc075d8acb9359b
  ablit-q2 1/2 huggingface/6b23d9b60b2303e8158f55bc
  ablit-q2 2/2 huggingface/6b23d9b7ecc075d8acb935af

## PLE dataset revision cff3e54 and world images (2026-12-15)

The dataset was re-published on 2026-12-11 as a single commit `cff3e54` (9ca4de8 is gone); `ple.yaml`
pins it. Harbor `dirhash` checksums vs the Dec 4 Qwen4 run (job 6b2116dbb9ed41260c17ed6e): 24/29
tasks identical; 5 world tasks differ (backfeed-energization-reply, permission-to-operate-memo,
pre-application-capacity-response, solar-supplemental-review, solar-witness-test-package).
All 12 world images now have tag `:cff3e54` in `OpenEvals/ple-world-<task>` (private, additive):
the 5 changed ones rebuilt with `scripts/build_world_image.sh` (70-85 min each on cpu-performance),
the 7 unchanged ones copied from `:e0c21fa` with `hf containers copy --preserve-digests`. The
single-stage task/verifier images stay at `:9ca4de8` (identical tasks). `build_world_image.sh` now
swaps each external `FROM` for its digest-pinned copy in the public `OpenEvals/harbor-base-python`
(HF_JOBS_BASE_IMAGES), so no build or sandbox pulls from Docker Hub (a build had hit its anonymous
pull limit). The 4 images rebuilt before that change were built on Docker Hub's
`python:3.13-slim-trixie` of 2026-12-15 rather than the pinned digest; sandboxes run them as built.

Quant smoke (2026-12-15, job 6b211a8b382910e4f024b995, unsloth/Qwen4-35B-A3B-GGUF UD-Q4_K_XL via
`scripts/serve_llama.sh` on h200, terminus-2, 2 tasks x 1, TIMEOUT_MULTIPLIER 1.0): engineers-estimate-check
0.109 (53 min, 315k output tokens), lv-cable-sizing 0.339 (234 min, 701k output tokens); 0 errors,
mean 0.224. API run 8c38e1 on the same tasks: 0.109/0.130/0.130 (40-76 min) and 0.289/0.325/0.0
(122-168 min), so scores match and wall time is ~1.5x the API. llama-server ~130 output tok/s per
request. Traces: OpenEvals/ple-harbor-traces runs/ple-unsloth-Qwen4-35B-A3B-GGUF-UD-Q4_K_XL-20261215-105515-ae1bf9.

## Prebuilt images and the move to OpenEvals (2026-12-07)

**Prebuilt single-stage images (done).** The 17 single-stage tasks and the 12 tests/Dockerfile
verifiers no longer replay their Dockerfiles: `scripts/build_task_image.sh` built 29 private
images (kaniko in a Job, FROM pinned to a digest) tagged `9ca4de8`, and `HF_JOBS_REPLAY_IMAGE_TEMPLATE`
in `ple.yaml` applies their layers on the base (a task without an image falls back to replay).
`HF_JOBS_BASE_IMAGES` maps each Dockerfile base to a digest in the public mirror
`harbor-base-python` (`scripts/mirror_base_images.sh`, copied from mirror.gcr.io because Docker Hub
rate-limits Jobs egress); a sandbox starts from it in ~5 s. Baseline before (Qwen4 run 8c38e1):
non-world environment setup median 61 s, p90 89 s. Smoke tests: job 6b1671135f905d9800642ace
(Docker Hub digests, GIT_REF f652733) and 6b1674a9dccc34da945cc238 (mirror, GIT_REF 224d65e),
4 tasks each, GLM-5.3-Flash / terminus-2. Run 2 (8121a7, mirror): all 4 graded; environment setup
for the single-stage tasks 25-26 s (baseline 57-77 s for lv-cable-sizing and cooling-water-flush-plan,
28-35 s for data-hall-mep-routing); verifiers with a tests/Dockerfile 29-36 s (baseline 56-87 s); the
world task engineers-estimate-check 164 s setup (baseline 184-279 s; it was already prebuilt). The
remaining ~25 s is sandbox creation plus streaming the layers. Run 1 applied all 4 images; its
orchestrator hit JOB_TIMEOUT while data-hall-mep-routing's agent was still working (no archive).

**Move to the OpenEvals org (user request, 2026-12-07).** All eval artifacts go to `OpenEvals`;
Jobs still run and bill under `huggingface` (OpenEvals is on the Team plan since 2026-12-07;
traces use ~20 GB). Done: private `OpenEvals/lhtb-harbor-traces` (copy of deaa30b, 649 files) and
`OpenEvals/terminal-bench-harbor-traces` (copy of c9b43fc, 256 files), file lists verified;
configs and docs point there. Images (done 2026-12-07 after the user enabled container repos and
upgraded OpenEvals to Team; the free plan's 100 GB filled up: world images are up to 7.4 GB each):
all 45 copied with `scripts/copy_images.sh` (crane, digests verified): 29 private
`ple-{task,verifier}-*:9ca4de8`, 12 private `ple-world-*:e0c21fa`, and the public
`harbor-base-python` (4 tags). Registry references must be lowercase: `cr.hf.co/openevals/...`
(the Hub repo is `OpenEvals/...`). `ple.yaml`, `hf_jobs.py` and `probe_network.py` point there.
The originals under `huggingface` stay (additive-only); the user may delete them.
Verified by smoke job 6b170328d4e4160c761bc0ab (GLM-5.3-Flash, terminus-2, 4 tasks): all 4
graded with 0 errors, every image (incl. `ple-world-engineers-estimate-check:e0c21fa`) applied from
`cr.hf.co/openevals` on the openevals base mirror, traces uploaded to `OpenEvals/ple-harbor-traces`
(commit 846f322). OpenEvals is now on the Team plan.
If anything wrote to the old `huggingface/*-harbor-traces` after the copy, re-sync it.

**Private image pulls (2026-12-08).** Jobs can now pull private cr.hf.co images: a plain Job
(6b180de0126924c4c850018a) and `Sandbox.create` with huggingface_hub 2.6.0 (6b180de46c8590431150f812)
both started from `cr.hf.co/openevals/ple-world-engineers-estimate-check:e0c21fa` with no credentials
passed (cold sandbox start 173 s for the 7 GB image, about the same as streaming). `HF_JOBS_PRIVATE_PULL=1`
(c338add) starts sandboxes from the prebuilt world/task/verifier images directly; off by default,
streaming stays the fallback. Same day the Hub's registry token endpoint started rejecting
`service=container_registry` (HTTP 400, expects `https://cr.hf.co`), which broke layer streaming too;
fixed in 49dc98a (service and realm read from the registry's 401 challenge). First direct-pull smoke
(6b180ef86c8590431150ff39) failed on that 400 before any sandbox started; re-run 6b180fa8126924c4c8500d02 (GLM-5.3-Flash, fireworks-ai, terminus-2, 4 tasks) pulled all 4 images directly, 0 errors, mean 0.258. Setup: single-stage tasks 21-26 s (streaming: 25-26 s); world engineers-estimate-check 215 s (streaming: 164 s). Direct pulls are no faster: every sandbox still pulls the full image cold, so the flag stays opt-in (default off) until Jobs caches images; it is simpler, so switch once a cached/lazy pull lands (Corentin mentioned a Xet-backed lazy containerd snapshotter PoC).

**`hf containers build --job` test (2026-12-11).** The `huggingface/hf-containers` hf CLI extension builds a
Dockerfile with Kaniko in an HF Job and pushes to cr.hf.co (context = hf:// path, e.g. a bucket). Tested on the
pinned revision 9ca4de8; contexts staged in the new private bucket `OpenEvals/ple-hfc-build-test` by a driver job
(6b1c216acc12545d656146c6); test tags `hfc-*` (additive, unused by runs).
- World engineers-estimate-check, our patched Dockerfile (same as build_world_image.sh), cpu-performance:
  **OK in 38 min** (job 6b1c219483f78225c49ce1d3) -> `ple-world-engineers-estimate-check:hfc-test`, 13 layers,
  5.93 GB compressed (our kaniko `--single-snapshot` image e0c21fa: 6 layers, 7.36 GB).
- Same task, **original Dockerfile** (secret mounts, no /tmp patch), cpu-basic 20 min limit: got past every
  `--mount=type=secret` step and the /app/tools installs, then hit the time limit (6b1c219483f78225c49ce1cc).
  So this Kaniko likely needs neither of our two patches; unconfirmed until a full build finishes.
- Single-stage lv-cable-sizing (original Dockerfile, cpu-upgrade): **failed** at `RUN ln -s /filesystem
  /workspace` ("File exists", 6b1c2195cc12545d65614823): the extension's Kaniko unpacks the context at
  /workspace inside the build's root filesystem, so Dockerfiles that create /workspace break. Our
  build_task_image.sh mounts the context elsewhere (/data) and works. Reported as feedback; until fixed, keep
  our scripts for single-stage images.
- Not yet tested: a sandbox started from the hfc-test image (HF_JOBS_PRIVATE_PULL=1).

## Ergo on Modal sandboxes (2026-12-07, branch claude/ple-ergo-modal)

Goal (user): evaluate `Amazon-FMR/Ergo` on PLE (29 dev tasks x 3) with **Modal** sandboxes instead of
HF Jobs sandboxes, to compare the two backends. The orchestrator still runs as an HF CPU Job; only
the per-trial sandboxes move. Modal credentials (`MODAL_TOKEN_ID/SECRET`) are passed as job secrets;
the HF token never enters Modal (the user asked to be consulted before storing it there).

**How (`SANDBOX_BACKEND=modal`):**
- `harbor_hf/modal_env.py` subclasses Harbor 0.20.0's `ModalEnvironment` (`harbor[modal]`, modal 1.7.0,
  extra `.[modal]`). Modal builds each task's Dockerfile itself (multi-stage world tasks too) and caches
  the images; per-phase network policies use Modal's outbound allowlist, switched at runtime. Additions:
  drops the world Dockerfiles' optional `RUN --mount=type=secret` flags (copy outside the context);
  `verifier_image = "task"` graders = task image + `tests/` at `/tests` (Harbor never uploads tests to a
  separate grader); sandboxes tagged `hf.run`/`hf.kind`; **NET_CHECK** after every policy switch (HTTPS
  to pypi.org, HTTP to example.com and to 1.1.1.1 must fail, else the trial fails).
- `harbor_hf/modal_prebuild.py`: builds all images of a run before the trials (`PREBUILD` lines);
  `MODAL_PREBUILD_ONLY=1` warms the cache and stops. Image builder `2025.06` (workspace default 2023.12
  is refused by modal 1.7). One Modal App per run (named after the run) so Modal billing gives the
  run's sandbox cost: `MODE=modal-cost RUN="<job>..." scripts/launch_job.sh` (`harbor_hf/modal_cost.py`).
- **codex**: preinstalled with the HF backend's script; the model relay (`relay.py`) runs **on the
  orchestrator**, one per trial, and the sandbox reaches it on 127.0.0.1:18444 through
  `harbor_hf/relay_link.py`, which frames TCP over a long-lived Modal exec's stdin/stdout. The sandbox
  stays offline in the agent phase and holds no token (Modal sandboxes are gVisor without Landlock and
  the agent is root, so an in-sandbox relay could not protect the token). Long codex execs run detached
  and are polled (`_detached_exec`).
- `MODE=modal-selftest` (`harbor_hf/modal_selftest.py`): one sandbox, detached execs, policy switch,
  relay `/v1/models` + a 5-token completion with the sandbox offline. All pass (job 6b170b8aee3e16bc21b084c4).
- `harbor_hf/timings.py`: per-phase medians/p90 and errors of runs (backend comparison).
- Launcher: code shipped as tar.xz (tar.gz passed the 128 KB per-argument limit); `JUDGE_API_KEY` taken
  from the environment when set (user approved passing it as a job secret, 2026-12-07).

**Bugs found on the way:** builder version refused; graders of `verifier_image = "task"` tasks lacked
/tests (RewardFileNotFoundError); detached exec hung when a command ended with a heredoc terminator
(Harbor's codex auth setup), fixed; a bare TCP connect to an IP still completes under no-network (no
data passes: HTTP to the same IP is blocked) -- the NET_CHECK probe uses real requests.

**Smoke tests** (Ergo; traces copied to OpenEvals/ple-harbor-traces, originals in huggingface/):
terminus-2 run ple-Amazon-FMR-Ergo-modal-20261207-185147-c69fd8 (4 tasks, 30 turns, no judge key);
judge runs ...-191458-aa8848, ...-192025-89a4b7; codex run ple-Amazon-FMR-Ergo-codex-modal-20261207-194220-fc0012
(relace): engineers-estimate-check 0.304 (rubric judge reached from a Modal grader), frame-extension-method
0.348; 28/62 requests, 96-99% of input tokens cached, ~$0.34/$0.63 per trial; reasoning attached to every
assistant turn (passback accepted; whether Ergo's template uses it is unverified, see the parent session's probe).
World image builds on Modal (first time; cached afterwards): 460-845 s for most, engineers-estimate-check
614 s, backfeed-energization-reply 1415 s.

**Result: terminus-2 (amazon-bedrock, 29 x 3, 150-turn cap, Modal sandboxes): 0.211** (world 0.281,
other 0.163). Run `ple-Amazon-FMR-Ergo-modal-20261207-193744-aeb6ce` (orchestrator 6b1709d3ee3e16bc21b07d34,
code 79561c2; prebuild 58/58 images in 1216 s) + re-runs of its 4 Modal ARG_MAX failures (fixed in 57e371a:
commands > 60 KB run from a script file) in `ple-Amazon-FMR-Ergo-modal-20261207-205939-30c578`. Score:
`python -m harbor_hf.scoring --benchmark ple ple-Amazon-FMR-Ergo-modal-20261207-193744-aeb6ce --extra
<rerun>:cooling-water-flush-plan --extra <rerun>:emergency-spillway-check --extra <rerun>:mv-conveyance-study
--extra <rerun>:seismic-diaphragm-shear`. Ergo has no image input on any provider (router 404 "No endpoints
found that support image input"); the 4 drawing-heavy tasks (data-hall-*, division-26) score 0 on every attempt.

**Result: codex 0.162.1 (relace, reasoning high, 29 x 3, 6 h, Modal sandboxes): 0.272**
(world 0.271, other 0.273). Attempt 1 = pilot `ple-Amazon-FMR-Ergo-codex-modal-20261207-203010-ddc973` (P;
orchestrator 6b17159aee3e16bc21b0b49b); attempts 2-3 = `ple-Amazon-FMR-Ergo-codex-modal-20261207-211234-11a205`
(B; 6b171fabee3e16bc21b0ff1c, N_CONCURRENT=12); all with `HF_RELAY_TEXT_ONLY=1`. Two 429 trials re-run alone
(clean): seismic-diaphragm-shear in `ple-Amazon-FMR-Ergo-codex-modal-20261208-003759-2ce5c2` (S) and the
pilot's data-hall-mep-routing in `ple-Amazon-FMR-Ergo-codex-modal-20261207-225352-f577c2` (D). Score
(the pilot is listed first so --drop applies to it; tasks take B as base, --extra appends P):
`python -m harbor_hf.scoring --benchmark ple P B $(for t in <29 tasks>; do echo --extra P:$t; done)
--drop B:seismic-diaphragm-shear=0.2806722689075631 --extra S:seismic-diaphragm-shear
--drop P:data-hall-mep-routing=0.0 --extra D:data-hall-mep-routing`.
division-26-specifications hits relace's rate limit even at 2 concurrent (its requests are huge): kept as
scored (provider limit; 0.244, 0.269, 0.220), caveat. Cancelled: the first pilot (6b17117e..., trials died on
the image 404) and the first 29 x 2 launch (429s at ~40 concurrent agents together with the pilot).
Model cost ~$141 (pilot $36.77, attempts 2-3 $102.20, re-runs ~$2; 96% of input tokens cached; the relay
replaced 8,435 images over 14,273 requests). terminus-2 model cost ~$128 (bedrock, 95% cached).
**Deviations (report):** Ergo is text-only on every router provider, so images codex attaches (view_image)
are replaced by a note ("[image not shown: this model accepts text input only]"); reasoning passback is
accepted by relace but whether Ergo's template uses it is unverified; plus the relay deviations listed under
"Codex setup and history".

### HF Jobs vs Modal sandboxes

HF baseline: the Kimi-K3.1-Pro runs of the same day on HF sandboxes (same code otherwise, prebuilt images,
29 concurrent): terminus-2 `ple-moonshotai-Kimi-K3.1-Pro-20261207-191031-b3a8ee` (0 infra errors) and codex
`ple-moonshotai-Kimi-K3.1-Pro-codex-20261207-201427-8be712`. Numbers from `python -m harbor_hf.timings <run>`.

| Median (p90) | Modal terminus-2 | HF terminus-2 | Modal codex (att. 2-3) | HF codex |
|---|---|---|---|---|
| env setup, world tasks | 11 s (57) | 211 s (301) | 27 s (42) | 252 s (365) |
| env setup, other tasks | 1 s (6) | 25 s (46) | 20 s (23) | 172 s (184) |
| grader, world tasks | 45 s (62) | 261 s (326) | 43 s (60) | 260 s (326) |
| grader, other tasks | 5 s (22) | 42 s (64) | 7 s (31) | 40 s (57) |

codex setup includes the codex preinstall on both. Why Modal is faster: it runs the built image natively,
while an HF sandbox starts from the base image and streams the prebuilt layers in (~7 GB for backfeed).
First-time Modal image builds (once; cached for every later run): single-stage tasks seconds to ~1 min,
world images 460-1415 s; a run's prebuild of 58 cached images takes seconds.

- **Start failures / retries:** 0 Modal sandbox start failures in the ~350 sandboxes of the full runs (HF
  Kimi run: 0 too). Modal-specific infra failures: 4 terminus-2 trials on Modal's 64 KB exec-argument limit
  (fixed, re-run). The 429s were provider-side (relace), not Modal.
- **Sandbox cost:** Modal billed ~$19.5 (terminus-2, 87 trials; billing lags 1-2 h, so slightly low), $1.7
  (4 re-runs), $10.3 + $23.5 + $0.3 (codex). The same sandbox-hours on HF Jobs (cpu-basic $0.01/h,
  cpu-upgrade $0.03/h, smallest flavor covering the task) would cost $0.67, $0.07, $0.37 + $0.85: Modal is
  ~25-30x more (~$0.68 vs ~$0.023 per sandbox-hour). Either way small next to the model cost (~$270).
- **Modal cost, corrected (2026-12-11):** the figures above cover only the reported runs (~$55). Modal's
  billing report shows **$251 on 2026-12-07/08** for the whole workspace (the user then got a $100 overdue
  invoice: credits used up). By App: `...-codex-modal-20261207-201041-a5d582` **$114** (the cancelled first
  codex pilot: a flat $13.11/h from 20:10 to ~04:50 UTC, i.e. its sandboxes ran on for ~8.5 h after the
  orchestrator was cancelled, until Modal's lifetime limit), `__harbor__` $74 (Dec 7 14:00-18:00 UTC, before
  this project used Modal at 18:34; origin unknown), `harbor-hf-jobs-selftest` $14 (same leak pattern, $1.52/h),
  `...-201833-c91f52` $6.5 (the cancelled first 29 x 2 launch), and the reported runs. So ~$120 was leaked
  sandboxes. Fixed: run.py now stops all of a run's sandboxes when Harbor exits or the Job gets SIGTERM
  (`harbor_hf/modal_cleanup.py`), and every Modal sandbox gets a lifetime (slowest task's build + agent +
  verifier timeouts + 1 h; `MODAL_SANDBOX_TIMEOUT_SEC`) and a 30 min idle timeout
  (`MODAL_SANDBOX_IDLE_TIMEOUT_SEC`). Query billing yourself from an HF Job with the Modal secrets
  (`modal.billing.workspace_billing_report`, daily resolution, at most 31 days per call).
- **CPU/memory:** Harbor's Modal env (AUTO policy) reserves exactly the task's cpus (request = limit: 2 or 4)
  and requests the memory. HF picks the smallest flavor covering both: 2-cpu tasks get cpu-basic (2 vCPU/16 GB),
  4-cpu tasks cpu-upgrade (8 vCPU/32 GB), so HF gives 4-cpu tasks twice the cores. (The previous session's
  note that Modal bursts +16 cores applies only to the REQUEST policy, not the default.)
- **Network policy:** Modal enforces no-network and the judge allowlist in its egress proxy, switched per
  phase; NET_CHECK showed HTTPS, HTTP and HTTP-to-IP blocked in every agent phase (a bare TCP handshake to an
  IP completes, no data passes). HF uses Landlock, which is port-based: world tasks there allow ~23 loopback
  service ports that also reach external hosts on those ports; Modal needs no port list. Modal agents run
  as root under gVisor without Landlock, so the codex relay moved to the orchestrator (token never in Modal).
- **Limits found:** exec arguments <= 64 KB; world Dockerfiles' `RUN --mount=type=secret` must be dropped;
  the image builder version must be set; Harbor 0.20.0's Modal env uses deprecated Modal network APIs
  (warnings only).
- **Scores are not a backend comparison** (Ergo on HF sandboxes was not run).

## Hub eval-results PRs for PLE (opened 2026-12-02)

Opened with the paperswithcode skill `port-evals-to-hub` (spec `docs/ple-eval-results-spec.json`),
citing https://github.com/NielsRogge/harbor-hf-jobs/blob/main/docs/ple-results.md (repo public,
PR #7 merged). terminus-2 results carry a protocol note (user's decision).

| PR | Results | Live rank (2026-12-02) |
|---|---|---|
| https://huggingface.co/tencent/Hy4/discussions/5 | terminus-2 34.9 | 1 |
| https://huggingface.co/moonshotai/Kimi-K3.1-Pro/discussions/31 (2026-12-08, new PR; the user's own #29 there is Terminal-Bench, left untouched) | Codex 34.0, terminus-2 35.3 | |
| https://huggingface.co/thinkingmachines/Inkling-2-Small/discussions/18 | Codex 27.8, terminus-2 23.1 | 2, 6 |
| https://huggingface.co/zai-org/GLM-5.3-Flash/discussions/81 | terminus-2 27.3, Codex 15.2 | 3, 11 |
| https://huggingface.co/zai-org/GLM-5.3/discussions/40 | terminus-2 26.6 | 4 |
| https://huggingface.co/thinkingmachines/Inkling-2-Mini/discussions/87 | Codex 21.2, terminus-2 15.7 | 7, 10 |
| https://huggingface.co/tencent/Hy4-flash/discussions/12 | terminus-2 17.2 | 8 |
| https://huggingface.co/Amazon-FMR/Ergo/discussions/31 (2026-12-08, user request; Modal sandboxes, `.eval_results/ple.yaml`; ple-results.md row pushed to main ac40c13) | Codex 27.2, terminus-2 21.1 | |

The Inkling-2-Mini/Small and GLM-5.3-Flash PRs first appended to the repo's existing results file,
which the board does not preview; at the user's request their PR branches were changed to leave
that file as on main and put the results in `.eval_results/ple.yaml` (the name GLM-5.2's official
entry uses), so they show while open. The board lists both harness rows per model.

Re-check with the skill's `sweep_eval_prs.py` (dry run first).
Kimi-K3.1-Pro (user OK 2026-12-08): row added to docs/ple-results.md on branch claude/ple-kimi-k3.1-pro
(needs merging into main for the PR's source link to show it); spec entry in docs/ple-eval-results-spec.json.

## In flight (2026-12-03): Codex reruns with reasoning passed back

The relay used to drop the reasoning items codex sends back (and returned reasoning only as a
summary), so in the three Codex runs above the model never saw its earlier reasoning. Fixed in
`harbor_hf/relay.py` (commit 14fe9cc): reasoning returns to codex as a reasoning item with the
full text (content + opaque encrypted_content, which codex resends verbatim) and is attached to
the next assistant message as `reasoning_content` + `reasoning`. Probed: fireworks-ai, together,
deepinfra, baseten, nebius, primeintellect all feed these fields to the model (prompt grows by
the reasoning; Inkling/Hy4-flash recall a code hidden in it). Per-trial counters in
`agent/relay-stats.json`. Smoke (Inkling-2-Mini, run
ple-thinkingmachines-Inkling-2-Mini-codex-20261203-135956-fe4023): engineers-estimate-check 0.283
(56/186 assistant turns carried reasoning, 157k of 159k chars returned), frame-extension-method
0.306 (58/66 turns).

Full reruns, 29 x 3, codex 0.162.1, reasoning high, dataset 9ca4de8, OpenEvals/ple-harbor-traces:
- Inkling-2-Mini (primeintellect): orchestrator `6b1180059a452457e185b391`, run
  `ple-thinkingmachines-Inkling-2-Mini-codex-20261203-144816-a47cdc`
- Inkling-2-Small (primeintellect): orchestrator `6b11800b9a452457e185b39e`, run
  `ple-thinkingmachines-Inkling-2-Small-codex-20261203-144815-df0a08`
- GLM-5.3-Flash (together; fireworks-ai no longer serves it, so the provider differs from the old
  run): orchestrator `6b1182a7eac0109646ac30f3`, run `ple-zai-org-GLM-5.3-Flash-codex-20261203-145944-2af89a`
- Control, GLM-5.3-Flash on together WITHOUT reasoning passed back (code at main a484dbc, the old
  relay), so the GLM comparison isolates the relay change: orchestrator `6b11845ceac0109646ac3664`,
  run `ple-zai-org-GLM-5.3-Flash-codex-20261203-150634-a376f1`

Results so far (2026-12-03 20:10 UTC; score = mean over 29 tasks of 3 attempts):

| Model (provider) | Codex, reasoning passed back | Codex, no reasoning | Model cost (with) |
|---|---|---|---|
| Inkling-2-Small (primeintellect) | 0.335 (world 0.328, other 0.340) | 0.278 (old run) | ~$104 |
| GLM-5.3-Flash (together) | 0.216 (0.241 / 0.199) | 0.153 control (0.198 / 0.122); old fireworks 0.152 | ~$40 (control ~$346) |
| Inkling-2-Mini (primeintellect) | running; ~31 early codex exits to diagnose | 0.212 (old run) | |

Codex exits in the finished runs: GLM-5.3-Flash on together: data-hall-device-takeoff (3 with, 3+2
data-hall-mep-routing-offset in the control) hit together's limit of 64 images per request
(provider limit, both arms); Inkling-2-Small: 1 data-hall-device-takeoff hit the router's 30 MB
image limit, 1 data-center-site-model "idle timeout waiting for SSE" (infra; re-run
`6b11cca09a452457e18623cb`, run ple-thinkingmachines-Inkling-2-Small-codex-20261203-201031-8b3123,
combine with --drop <run>:data-center-site-model=0.0 --extra <rerun>:data-center-site-model).
Token use (Harbor agent_result): Small 2.66B in (2.55B cached), 22.4M out; GLM with 1.15B in (1.13B
cached), 5.9M out; GLM control 11.05B in (10.98B cached), 12.2M out.

Inkling-2-Mini on primeintellect (run ...-20261203-144816-a47cdc): unusable. ~25 trials got a bare
400 "Invalid request": primeintellect's Inkling-2-Mini endpoint now rejects requests whose tool
definitions exceed ~300 KB (first 274 of the 368 MCP tools of permission-to-operate-memo pass,
275 fail; the last 275 pass; plain prompts of 320k tokens pass). It accepted them on 2026-11-29;
Inkling-2-Small on primeintellect and Inkling-2-Mini on deepinfra/io-net accept them now.
Diagnosed with relay-error-N.json (relay dumps the first rejected requests; commit e92da22).
Second relay bug found: no SSE events during long reasoning -> codex "idle timeout waiting for
SSE"; fixed with a response.in_progress heartbeat (commit 2c1dccc).
User decision: rerun Inkling-2-Mini on deepinfra, both arms, 29 x 3:
- with reasoning (code e92da22): orchestrator `6b11edb19a452457e1864091`, run
  `ple-thinkingmachines-Inkling-2-Mini-codex-20261203-223543-b06e3a`
- without reasoning (old relay a484dbc): orchestrator `6b11edb79a452457e1864096`, run
  `ple-thinkingmachines-Inkling-2-Mini-codex-20261203-223552-8ee538`
Inkling-2-Small data-center-site-model re-run with the heartbeat fix: orchestrator
`6b11e28b9a452457e186355c` (run ple-thinkingmachines-Inkling-2-Small-codex-20261203-214407-023771).
Done: the trial completed without error (no idle timeout) and scored 0.0, so Inkling-2-Small codex
with reasoning is final at 0.335 (world 0.328, other 0.340), 29/29 tasks, vs 0.278 without.

Inkling-2-Mini deepinfra with reasoning finished 2026-12-04 ~06:00 (raw mean 0.210, failed trials = 0).
30 failed trials: 14 x 429 (both arms share deepinfra's rate limit), 6 x 404 "No allowed providers are
available ... provider.only permits only deepinfra" (all on data-hall-* tasks: the router does not route
those image-heavy requests to deepinfra, a provider limitation like together's 64-image limit -> kept as 0;
the 3 data-hall 429 trials are kept as 0 too, not re-run), 4 runaway outputs (max_output_tokens; kept),
2 codex idle timeouts (pre-application-capacity-response; re-run), 4 AgentTimeoutError at 6 h (kept).
Re-runs of the 429 + idle-timeout trials (code e92da22, deepinfra):
- N=1 cooling-water-flush-plan, landscape-sheet-revision, permission-to-operate-memo,
  shoring-design-verification: `6b125d8beac0109646ad6a65`, run ...-Inkling-2-Mini-codex-20261204-062934-bbeb2c
- N=2 foundation-strategy, heat-rejection-life-cycle-cost, pre-application-capacity-response:
  `6b125d8feac0109646ad6a6c`, run ...-20261204-062919-1bdb5f
- N=3 seismic-diaphragm-shear: `6b125d939a452457e186db5d`, run ...-20261204-062855-2937ce
Combine: --drop <run b06e3a>:<task>=<reward> for each replaced trial, --extra <rerun>:<task>.

Inkling-2-Mini deepinfra control (old relay a484dbc, run ...-223552-8ee538) finished 2026-12-04 ~07:30:
raw mean 0.152, but 53/87 trials failed: 21 codex "idle timeout waiting for SSE" (+2 network errors),
the relay bug fixed by the heartbeat in 2c1dccc, so the old relay is not a like-for-like control;
13 x 429; 9 x 404 data-hall (provider); 10 x 6 h agent timeouts. Not used for the comparison.
New control: commit 1b69b3d adds HF_RELAY_REASONING_PASSBACK=0 (relay drops the reasoning codex sends
back, keeps every other fix). Full control rerun 29 x 3, N_CONCURRENT=15, deepinfra:
orchestrator `6b127468eac0109646ada86b` (code 1b69b3d, HF_RELAY_REASONING_PASSBACK=0).

Hy4 codex smoke test (user request, 2026-12-04): 5 tasks x 1 attempt, deepinfra, code 22e3b59 (reasoning
passed back), tasks emergency-spillway-check, engineers-estimate-check (world), frame-extension-method,
seismic-diaphragm-shear, fire-test-validation-memo; Hy4 terminus-2 means on these: 0.468, 0.123, 0.355,
0.243, 0.447 (avg 0.327). Orchestrator `6b12b4a95f905d9800556aff`, run ple-tencent-Hy4-codex-20261204-124234-a47f32.
Result: engineers-estimate-check 0.565, fire-test-validation-memo 0.442, frame-extension-method 0.332;
emergency-spillway-check and seismic-diaphragm-shear hit deepinfra 429 -> re-run `6b12c7fc5f905d980055af19`.
Tokens (5 trials): 26.5M in, 25.8M cached, 0.28M out = ~$2.4 at deepinfra Hy4 $0.834/M in,
$0.042/M cached, $2.501/M out -> full 29 x 3 roughly $60-90.

Inkling-2-Mini deepinfra WITH reasoning: final 0.2355 (world 0.296, other 0.193), 29/29 tasks.
13 infra trials (11 x 429 non-data-hall, 2 idle timeouts) replaced by re-runs bbeb2c/1bdb5f/2937ce
(args in scratchpad mini_reason_score_args.txt); 404 data-hall, max_output_tokens and 6 h timeouts kept as 0.
Tokens (main + re-runs): 4.00B in, 3.13B cached, 33.3M out = ~$122 at deepinfra $0.075/$0.015/$0.30 per M.
Hy4 codex smoke: third try (6b12da3b5f905d980055f606, N_CONCURRENT=1) still 429 on both re-run tasks;
seismic-diaphragm-shear scored 0.247 before the 429, emergency-spillway-check 0. Hy4 capacity is tight on
both providers (together: "tencent/hy4 is temporarily rate-limited upstream").

Published 2026-12-04 (user OK): Codex-with-reasoning scores (Small 33.5, GLM-5.3-Flash 21.6, Mini 23.6) in
docs/ple-results.md (this branch, lands on main with PR #8), Hub PRs Inkling-2-Small #18, Inkling-2-Mini #87,
GLM-5.3-Flash #81 (commits to refs/pr/N), and blog PR huggingface/blog#3647 (figures *-v2-hf-* in the
OpenEvals/hub-agent-evals-blog-figures bucket). Qwen4-35B-A3B PLE runs delegated to session
session_011AHARRdZeM8z1NBTF3tMY2.

Inkling-2-Mini deepinfra WITHOUT reasoning (control, code 1b69b3d, HF_RELAY_REASONING_PASSBACK=0, run
...-20261204-081337-7cd9ef) finished 2026-12-05 ~02:00: final 0.2122 (world 0.321, other 0.135) after
the lv-cable-sizing sandbox-error re-run `6b13758e5f905d9800585c0a` (run ...-20261205-022340-771813, reward 0.353; no --drop
is not needed: the errored trial has no reward; use --extra <rerun>:lv-cable-sizing). Failures kept as graded:
21 x 6 h agent timeouts (vs 4 with reasoning), 10 x 404 provider refusals (9 data-hall + 1 eor-review-corrections),
1 max_output_tokens. Tokens 8.54B in, 8.01B cached, 61.9M out = ~$178 (vs ~$122 with reasoning).
Same-provider comparison: with reasoning 0.236 vs without 0.212.

## Kimi-K3.1-Pro on PLE (2026-12-07, branch claude/ple-kimi-k3.1-pro): terminus-2 0.353, codex 0.340

User request: `moonshotai/Kimi-K3.1-Pro`, 29 dev tasks x 3 attempts, both harnesses. Code from
claude/glm-ple-eval-continue-nryyuc @ 8684533 (huggingface images, dataset 9ca4de8).

**Provider probe (2026-12-07).** Reasoning passback (secret code in the earlier turn's
reasoning_content/reasoning) and tool calls work on deepinfra, together and fireworks-ai (probed by
the parent session). Prompt cache (38k-token prompt sent 3x): deepinfra, together, fireworks-ai,
baseten, nebius all hit ~99% on the 2nd call. Billed (router usage.cost): deepinfra $1.90/M in,
$0.19/M cached (as listed); together/baseten/nebius $2.00/$0.20; fireworks-ai bills $2.50/M
uncached, $0.25/M cached (listed $2/$0.20). Images: deepinfra's route 404s ("No allowed providers")
on requests with 40+ images (30 pass; the same refusal zeroed Inkling-2-Mini's data-hall codex
trials); baseten 400 "media count limit" at 100; together and nebius take 100.
Choice: terminus-2 on **deepinfra** (cheapest; terminus-2 sends no images), codex on **together**
(codex keeps every viewed drawing in the history).

**Launches** (OpenEvals/ple-harbor-traces, JOB_TIMEOUT=24h, N_CONCURRENT=29):
- terminus-2, 3 attempts, 150-turn cap, deepinfra: orchestrator `6b16fe6fd4e4160c761ba1b2`
- codex 0.162.1 pilot, 1 attempt, reasoning high + passed back, together: orchestrator
  `6b16fe70d4e4160c761ba1b9`
Both cancelled at 18:47 UTC while still downloading the dataset (no sandboxes, no model spend):
the OpenEvals org hit its 100 GB free private-storage limit (the image copy), so trace uploads and
the run archive to OpenEvals/ple-harbor-traces would be refused. Relaunch with the same commands
once storage is available (same env: HF_BILL_TO=huggingface, TRACES_REPO=OpenEvals/ple-harbor-traces,
JOB_TIMEOUT=24h).
Relaunched 19:04 UTC after the user upgraded OpenEvals to Team (code 456e94d):
- terminus-2 (deepinfra, 29 x 3, 150 turns): orchestrator `6b170300d4e4160c761bbee1`, run `ple-moonshotai-Kimi-K3.1-Pro-20261207-191031-b3a8ee`
- codex pilot (together, 29 x 1): orchestrator `6b170301ee3e16bc21b04f2c`, run `ple-moonshotai-Kimi-K3.1-Pro-codex-20261207-190956-3b2cdb`

**Codex pilot result (29 x 1, finished ~21:00 UTC):** raw mean 0.356 over 29 tasks (1 attempt each), 1 error:
pre-application-capacity-response (0.179 graded on a partial deliverable) ended with codex
"idle timeout waiting for SSE" after 5 reconnects (the last successful request was at 165k context;
the relay's heartbeat only covers streamed reasoning, so a provider that sends nothing for codex's
idle window still trips it). Treated as infra like earlier runs: re-run x1.
Tokens (Harbor agent_result): 180.0M input, 173.5M cached (96.4%), 1.71M output = **$64.9** at
together $2/$0.20/$10 -> full 3 attempts ~$195, far below the ~$1.5k stop threshold, so the
remaining 2 attempts were launched (scored as pilot + 2-attempt run, like the --extra re-runs).
Pilot timings (s, median / p90 / max): environment setup 62 / 267 / 326, agent 976 / 2336 / 3284,
verifier 47 / 277 / 337.
- codex attempts 2-3 (together, 29 x 2, N_CONCURRENT=58): orchestrator `6b171241d4e4160c761c16a0`, run `ple-moonshotai-Kimi-K3.1-Pro-codex-20261207-201427-8be712`
- codex re-run pre-application-capacity-response x1: orchestrator `6b171242d4e4160c761c16a5`, run `ple-moonshotai-Kimi-K3.1-Pro-codex-20261207-200932-08f4e8`
  (old relay, finished cleanly: 0.410)
- Both pre-application-capacity-response trials of attempts 2-3 also hit the codex idle timeout
  (3 of 4 codex attempts on that task). Each failing request went silent for codex's 300 s window
  six times in a row (deterministic for that request), consistent with a long tool call whose
  arguments the relay did not forward and did not heartbeat.
  **fb5cae9 was broken (my error):** the heartbeat block was inserted mid-loop, so content and
  tool-call deltas were parsed only when a heartbeat fired. Both re-runs on it failed on the first
  turn because of that (b24803: a tool call with an empty name and truncated arguments, then a
  together 400; 961a82: no message or call, 0.0); a third (`6b1722eaee3e16bc21b11d02`, run
  ...-212107-c7e86b) was cancelled. None of these count. My local test had only checked heartbeats.
  Fixed in the next commit (heartbeat after the delta handling); checked live against together
  (5/5 responses with message + well-formed tool call, same as the old relay 4/4; fb5cae9 0/4)
  Replacement re-runs on 3486a6a (pre-application-capacity-response x2): orchestrator
  `6b1723e6d4e4160c761c9d6f`, run `ple-moonshotai-Kimi-K3.1-Pro-codex-20261207-212522-1ca62e`.
  and with a fake upstream streaming slow tool-call arguments (heartbeats + correct arguments).
Codex attempts 2-3 (run ...-201427-8be712) finished ~21:40 UTC: 58 graded, 2 errors (the two
pre-application trials above, 0.487 and 0.205 on partial deliverables; replaced by the re-runs).
Tokens 327.5M input, 317.2M cached (96.9%), 3.14M output = $115.4 at together prices.
Timings (s, median / p90 / max): setup 184 / 287 / 447 (58 sandboxes starting at once vs 62 s median
at 29), agent 939 / 2190 / 3121, verifier 52 / 278 / 337.
data-hall-mep-routing-offset__S9qjoNM scored 0.674, the first non-zero result of any model on that
task: checked, the deterministic evaluator ran OK (valid, 0 clashes, connectivity gate passed,
objective 0.711, violation rate 0.052); its sibling attempt got ERR_CLASH (19 clashes) = 0.

### Results: Kimi-K3.1-Pro, terminus-2 (deepinfra, 3 attempts, 150-turn cap, dataset 9ca4de8)

**Mean over the 29 tasks: 0.353** (12 world tasks 0.371, 17 other 0.341; 87/87 graded, 0 errored,
no re-runs; run `ple-moonshotai-Kimi-K3.1-Pro-20261207-191031-b3a8ee`, orchestrator
`6b170300d4e4160c761bbee1`, 19:10 -> 21:55 UTC, 2 h 44 min). Highest terminus-2 score so far
(Hy4 0.349). Reproduce: `python -m harbor_hf.score --repo OpenEvals/ple-harbor-traces
ple-moonshotai-Kimi-K3.1-Pro-20261207-191031-b3a8ee`.

| Task | Attempts | Rewards | Mean | Run |
|---|---|---|---|---|
| backfeed-energization-reply | 3 | 0.754, 0.705, 0.541 | 0.667 | …-191031-b3a8ee |
| cooling-water-flush-plan | 3 | 0.325, 0.333, 0.300 | 0.319 | …-191031-b3a8ee |
| data-center-site-model | 3 | 1.000, 1.000, 1.000 | 1.000 | …-191031-b3a8ee |
| data-hall-device-takeoff | 3 | 0.191, 0.191, 0.209 | 0.197 | …-191031-b3a8ee |
| data-hall-mep-routing | 3 | 0.000, 0.000, 0.000 | 0.000 | …-191031-b3a8ee |
| data-hall-mep-routing-offset | 3 | 0.000, 0.000, 0.000 | 0.000 | …-191031-b3a8ee |
| division-26-specifications | 3 | 0.155, 0.197, 0.221 | 0.191 | …-191031-b3a8ee |
| emergency-spillway-check | 3 | 0.270, 0.378, 0.270 | 0.306 | …-191031-b3a8ee |
| engineers-estimate-check | 3 | 0.565, 0.565, 0.565 | 0.565 | …-191031-b3a8ee |
| eor-review-corrections | 3 | 0.327, 0.238, 0.223 | 0.262 | …-191031-b3a8ee |
| fill-compaction-acceptance | 3 | 0.426, 0.306, 0.704 | 0.478 | …-191031-b3a8ee |
| fire-solve-convergence | 3 | 0.442, 0.550, 0.388 | 0.460 | …-191031-b3a8ee |
| fire-test-validation-memo | 3 | 0.442, 0.433, 0.409 | 0.428 | …-191031-b3a8ee |
| footing-settlement-verification | 3 | 0.274, 0.306, 0.306 | 0.296 | …-191031-b3a8ee |
| foundation-strategy | 3 | 0.375, 0.350, 0.593 | 0.439 | …-191031-b3a8ee |
| frame-extension-method | 3 | 0.316, 0.335, 0.348 | 0.333 | …-191031-b3a8ee |
| heat-rejection-life-cycle-cost | 3 | 0.307, 0.243, 0.350 | 0.300 | …-191031-b3a8ee |
| landscape-sheet-revision | 3 | 0.896, 0.779, 0.519 | 0.732 | …-191031-b3a8ee |
| les-mesh-resolution | 3 | 0.183, 0.110, 0.317 | 0.203 | …-191031-b3a8ee |
| lv-cable-sizing | 3 | 0.903, 0.802, 0.273 | 0.659 | …-191031-b3a8ee |
| mv-conveyance-study | 3 | 0.306, 0.258, 0.295 | 0.286 | …-191031-b3a8ee |
| permission-to-operate-memo | 3 | 0.068, 0.068, 0.068 | 0.068 | …-191031-b3a8ee |
| pre-application-capacity-response | 3 | 0.462, 0.256, 0.487 | 0.402 | …-191031-b3a8ee |
| roof-deck-design | 3 | 0.267, 0.238, 0.229 | 0.244 | …-191031-b3a8ee |
| seismic-diaphragm-shear | 3 | 0.235, 0.257, 0.212 | 0.235 | …-191031-b3a8ee |
| shoring-design-verification | 3 | 0.213, 0.377, 0.410 | 0.333 | …-191031-b3a8ee |
| solar-supplemental-review | 3 | 0.208, 0.182, 0.234 | 0.208 | …-191031-b3a8ee |
| solar-witness-test-package | 3 | 0.522, 0.343, 0.522 | 0.463 | …-191031-b3a8ee |
| wind-diaphragm-shear | 3 | 0.125, 0.156, 0.221 | 0.167 | …-191031-b3a8ee |

all: 29/29 tasks scored; mean over tasks = 0.3532
world: 12/12 tasks scored; mean over tasks = 0.3708
not world: 17/17 tasks scored; mean over tasks = 0.3408

Zeros: only the 6 data-hall-mep-routing(-offset) trials (as for every model). 19/87 trials hit the
150-turn cap. Model cost (Harbor agent_result usage at deepinfra $1.90/M in, $0.19/M cached,
$9.50/M out): **$226** (727.5M prompt tokens of which 708.7M cached = 97.4%, 5.88M completion),
below the ~$400 estimate. Timings (s, median / p90 / max): environment setup 39 / 255 / 338,
agent 2098 / 3978 / 4786, verifier 54 / 288 / 355.

### Results: Kimi-K3.1-Pro, codex (together, codex 0.162.1, reasoning high + passed back, 3 attempts, dataset 9ca4de8)

**Mean over the 29 tasks: 0.340** (12 world tasks 0.336, 17 other 0.342; 87 graded trials).
Attempt 1 = pilot `...-codex-20261207-190956-3b2cdb` (code 456e94d), attempts 2-3 =
`...-codex-20261207-201427-8be712` (456e94d). The 3 pre-application-capacity-response trials that
ended in codex "idle timeout waiting for SSE" (pilot 0.179, attempts 2-3 0.487 and 0.205 on partial
deliverables) were dropped and replaced by clean re-runs: `...-200932-08f4e8` (456e94d, 0.410) and
`...-212522-1ca62e` (relay fix 3486a6a, 0.487, 0.487). Lower than Kimi's terminus-2 (0.353).
Reproduce:
`python -m harbor_hf.score --repo OpenEvals/ple-harbor-traces ple-moonshotai-Kimi-K3.1-Pro-codex-20261207-190956-3b2cdb ple-moonshotai-Kimi-K3.1-Pro-codex-20261207-201427-8be712 --drop ple-moonshotai-Kimi-K3.1-Pro-codex-20261207-190956-3b2cdb:pre-application-capacity-response=0.1794871794871795 --drop ple-moonshotai-Kimi-K3.1-Pro-codex-20261207-201427-8be712:pre-application-capacity-response=0.48717948717948717 --drop ple-moonshotai-Kimi-K3.1-Pro-codex-20261207-201427-8be712:pre-application-capacity-response=0.20512820512820512 --extra ple-moonshotai-Kimi-K3.1-Pro-codex-20261207-190956-3b2cdb:backfeed-energization-reply --extra ple-moonshotai-Kimi-K3.1-Pro-codex-20261207-190956-3b2cdb:cooling-water-flush-plan --extra ple-moonshotai-Kimi-K3.1-Pro-codex-20261207-190956-3b2cdb:data-center-site-model --extra ple-moonshotai-Kimi-K3.1-Pro-codex-20261207-190956-3b2cdb:data-hall-device-takeoff --extra ple-moonshotai-Kimi-K3.1-Pro-codex-20261207-190956-3b2cdb:data-hall-mep-routing --extra ple-moonshotai-Kimi-K3.1-Pro-codex-20261207-190956-3b2cdb:data-hall-mep-routing-offset --extra ple-moonshotai-Kimi-K3.1-Pro-codex-20261207-190956-3b2cdb:division-26-specifications --extra ple-moonshotai-Kimi-K3.1-Pro-codex-20261207-190956-3b2cdb:emergency-spillway-check --extra ple-moonshotai-Kimi-K3.1-Pro-codex-20261207-190956-3b2cdb:engineers-estimate-check --extra ple-moonshotai-Kimi-K3.1-Pro-codex-20261207-190956-3b2cdb:eor-review-corrections --extra ple-moonshotai-Kimi-K3.1-Pro-codex-20261207-190956-3b2cdb:fill-compaction-acceptance --extra ple-moonshotai-Kimi-K3.1-Pro-codex-20261207-190956-3b2cdb:fire-solve-convergence --extra ple-moonshotai-Kimi-K3.1-Pro-codex-20261207-190956-3b2cdb:fire-test-validation-memo --extra ple-moonshotai-Kimi-K3.1-Pro-codex-20261207-190956-3b2cdb:footing-settlement-verification --extra ple-moonshotai-Kimi-K3.1-Pro-codex-20261207-190956-3b2cdb:foundation-strategy --extra ple-moonshotai-Kimi-K3.1-Pro-codex-20261207-190956-3b2cdb:frame-extension-method --extra ple-moonshotai-Kimi-K3.1-Pro-codex-20261207-190956-3b2cdb:heat-rejection-life-cycle-cost --extra ple-moonshotai-Kimi-K3.1-Pro-codex-20261207-190956-3b2cdb:landscape-sheet-revision --extra ple-moonshotai-Kimi-K3.1-Pro-codex-20261207-190956-3b2cdb:les-mesh-resolution --extra ple-moonshotai-Kimi-K3.1-Pro-codex-20261207-190956-3b2cdb:lv-cable-sizing --extra ple-moonshotai-Kimi-K3.1-Pro-codex-20261207-190956-3b2cdb:mv-conveyance-study --extra ple-moonshotai-Kimi-K3.1-Pro-codex-20261207-190956-3b2cdb:permission-to-operate-memo --extra ple-moonshotai-Kimi-K3.1-Pro-codex-20261207-190956-3b2cdb:pre-application-capacity-respons --extra ple-moonshotai-Kimi-K3.1-Pro-codex-20261207-190956-3b2cdb:roof-deck-design --extra ple-moonshotai-Kimi-K3.1-Pro-codex-20261207-190956-3b2cdb:seismic-diaphragm-shear --extra ple-moonshotai-Kimi-K3.1-Pro-codex-20261207-190956-3b2cdb:shoring-design-verification --extra ple-moonshotai-Kimi-K3.1-Pro-codex-20261207-190956-3b2cdb:solar-supplemental-review --extra ple-moonshotai-Kimi-K3.1-Pro-codex-20261207-190956-3b2cdb:solar-witness-test-package --extra ple-moonshotai-Kimi-K3.1-Pro-codex-20261207-190956-3b2cdb:wind-diaphragm-shear --extra ple-moonshotai-Kimi-K3.1-Pro-codex-20261207-200932-08f4e8:pre-application-capacity-response --extra ple-moonshotai-Kimi-K3.1-Pro-codex-20261207-212522-1ca62e:pre-application-capacity-response`

| Task | Attempts | Rewards | Mean | Run |
|---|---|---|---|---|
| backfeed-energization-reply | 3 | 0.164, 0.131, 0.164 | 0.153 | …-8be712 + …-3b2cdb |
| cooling-water-flush-plan | 3 | 0.303, 0.413, 0.372 | 0.363 | …-8be712 + …-3b2cdb |
| data-center-site-model | 3 | 1.000, 0.000, 1.000 | 0.667 | …-8be712 + …-3b2cdb |
| data-hall-device-takeoff | 3 | 0.226, 0.243, 0.261 | 0.243 | …-8be712 + …-3b2cdb |
| data-hall-mep-routing | 3 | 0.000, 0.000, 0.000 | 0.000 | …-8be712 + …-3b2cdb |
| data-hall-mep-routing-offset | 3 | 0.000, 0.674, 0.000 | 0.225 | …-8be712 + …-3b2cdb |
| division-26-specifications | 3 | 0.228, 0.204, 0.034 | 0.155 | …-8be712 + …-3b2cdb |
| emergency-spillway-check | 3 | 0.243, 0.270, 0.270 | 0.261 | …-8be712 + …-3b2cdb |
| engineers-estimate-check | 3 | 0.543, 0.543, 0.130 | 0.406 | …-8be712 + …-3b2cdb |
| eor-review-corrections | 3 | 0.313, 0.222, 0.312 | 0.282 | …-8be712 + …-3b2cdb |
| fill-compaction-acceptance | 3 | 0.167, 0.157, 0.167 | 0.164 | …-8be712 + …-3b2cdb |
| fire-solve-convergence | 3 | 0.419, 0.349, 0.450 | 0.406 | …-8be712 + …-3b2cdb |
| fire-test-validation-memo | 3 | 0.596, 0.548, 0.548 | 0.564 | …-8be712 + …-3b2cdb |
| footing-settlement-verification | 3 | 0.306, 0.306, 0.306 | 0.306 | …-8be712 + …-3b2cdb |
| foundation-strategy | 3 | 0.344, 0.456, 0.798 | 0.533 | …-8be712 + …-3b2cdb |
| frame-extension-method | 3 | 0.348, 0.335, 0.342 | 0.342 | …-8be712 + …-3b2cdb |
| heat-rejection-life-cycle-cost | 3 | 0.386, 0.371, 0.371 | 0.376 | …-8be712 + …-3b2cdb |
| landscape-sheet-revision | 3 | 0.273, 0.195, 0.545 | 0.338 | …-8be712 + …-3b2cdb |
| les-mesh-resolution | 3 | 0.378, 0.561, 0.561 | 0.500 | …-8be712 + …-3b2cdb |
| lv-cable-sizing | 3 | 0.309, 0.822, 0.782 | 0.637 | …-8be712 + …-3b2cdb |
| mv-conveyance-study | 3 | 0.296, 0.341, 0.247 | 0.294 | …-8be712 + …-3b2cdb |
| permission-to-operate-memo | 3 | 0.068, 0.114, 0.068 | 0.083 | …-8be712 + …-3b2cdb |
| pre-application-capacity-response | 3 | 0.410, 0.487, 0.487 | 0.462 | …-3b2cdb + …-08f4e8 + …-1ca62e |
| roof-deck-design | 3 | 0.340, 0.243, 0.314 | 0.299 | …-8be712 + …-3b2cdb |
| seismic-diaphragm-shear | 3 | 0.292, 0.281, 0.294 | 0.289 | …-8be712 + …-3b2cdb |
| shoring-design-verification | 3 | 0.467, 0.377, 0.410 | 0.418 | …-8be712 + …-3b2cdb |
| solar-supplemental-review | 3 | 0.208, 0.182, 0.182 | 0.190 | …-8be712 + …-3b2cdb |
| solar-witness-test-package | 3 | 0.507, 0.552, 0.985 | 0.682 | …-8be712 + …-3b2cdb |
| wind-diaphragm-shear | 3 | 0.183, 0.211, 0.225 | 0.206 | …-8be712 + …-3b2cdb |

all: 29/29 tasks scored; mean over tasks = 0.3395
world: 12/12 tasks scored; mean over tasks = 0.3359
not world: 17/17 tasks scored; mean over tasks = 0.3420

Notes: no image-limit failures on together (data-hall-device-takeoff graded 0.24 on all 3; earlier
codex runs lost these trials to provider image limits). data-hall-mep-routing-offset has the first
non-zero score of any model (0.674, checked above). 6 zero trials: data-hall-mep-routing x3,
data-hall-mep-routing-offset x2, data-center-site-model x1. Model cost (Harbor
agent_result usage at together $2/M in, $0.20/M cached, $10/M out): **~$186** = pilot $64.9 +
attempts 2-3 $115.4 + re-runs $5.3 (+ $0.2 for the two invalid fb5cae9 re-runs and a cancelled one);
523M input tokens of which 506M cached (96.7%), 4.97M output. The ~$900 estimate assumed a much
lower cache hit rate.

### Kimi-K3.1-Pro: sandbox use (for the HF-vs-Modal comparison)

Sandbox-hours from trial timestamps (environment setup start -> agent end, plus the separate
verifier sandbox), priced at HF Jobs $0.01/h cpu-basic, $0.03/h cpu-upgrade:
- terminus-2: 21.7 h cpu-basic + 40.6 h cpu-upgrade = 62.3 h, **~$1.44** (51 trials on
  cpu-upgrade, 36 on cpu-basic)
- codex (pilot + attempts 2-3): 10.0 h cpu-basic + 26.2 h cpu-upgrade = 36.2 h, **~$0.89**
- orchestrators (cpu-basic): ~2.9 h + ~1 h + ~1.5 h + re-runs, a few cents. Judge (claude-opus-5-5)
  calls not metered here.
Timings per phase are in the sections above (setup medians: 39 s terminus-2 at 29 concurrent, 62 s
codex pilot at 29, 184 s codex attempts 2-3 at 58 concurrent).

## Summary: all PLE runs (29 dev tasks, 3 attempts, mean over tasks)

| Model | terminus-2 (150-turn cap) | codex 0.162.1 (leaderboard setup) | Provider |
|---|---|---|---|
| Kimi-K3.1-Pro | 0.353 ($226) | 0.340 (~$186) | deepinfra (t2), together (codex) |
| Hy4 | 0.349 ($85) | - | deepinfra |
| GLM-5.3-Flash | 0.273 | 0.152 | fireworks-ai |
| GLM-5.3 | 0.266 ($201) | - | deepinfra |
| Inkling-2-Small | 0.231 ($41) | 0.278 (~$220) | primeintellect |
| Inkling-2-Mini | 0.157 ($18) | 0.212 (~$216) | primeintellect |
| Hy4-flash | 0.172 ($7) | - | deepinfra |

GLM-5.3-Flash ran on dataset revision e0c21fa; all others on 9ca4de8 (2 tasks differ, every model
scores 0 on both).

## Notes (2026-11-29): Inkling-2-Mini launch and the dataset re-publish (done)

The user asked to run the same evaluation for `thinkingmachines/Inkling-2-Mini` (Kimi-K3.1-Pro
deferred: estimated $1-4k). Provider pinned to `primeintellect` (deepinfra has no tool calls
for it on the router; io-net has a 262k context). Router prices (measured via usage.cost):
$0.06-0.075/M uncached input, $0.012-0.015/M cached, $0.24-0.30/M output; estimate for 29x3 per
harness ~$20-50 (terminus-2) and ~$20-200 (codex) + ~$7 sandboxes/judge. Tool calls and
`reasoning_effort` work; image input returned provider 502/503 twice (unconfirmed).
Launcher fix: `docs/blog` is `export-ignore` (the base64 code archive exceeded ARG_MAX).
Smoke runs (2 tasks x 1): codex job `6b0c18f654072e8b71704d12`, terminus-2 job
`6b0c18f76c5d61fff18f3105` both failed: the dataset was re-published on 2026-11-25 as a single
commit `9ca4de8` (release 0.4.7, now public, gated=auto), so revision `e0c21fa` no longer exists.
Harbor task digests (lock.json of the GLM codex run vs. 9ca4de8, judge patch applied) match for
27/29 tasks, including all 12 world tasks, so the world images (tag `e0c21fa`, now
`WORLD_IMAGE_TAG`) stay valid. Changed: `data-hall-mep-routing` and `data-hall-mep-routing-offset`
(instruction text unchanged; old content is gone, so the diff is unknown). GLM scored 0 on both
with both harnesses because it never replaced the submission stub (150 turns used), so the change
does not explain those zeros, but the GLM rows for these two tasks are on the earlier version.
Defaults now pin `DATASET_REVISION=9ca4de8...`; `score.py` lists task ids at 9ca4de8 (same 29).
Then 29 x 3 per harness with `MODEL_ID=thinkingmachines/Inkling-2-Mini PROVIDER=primeintellect`.

Smoke re-run on 9ca4de8 passed: terminus-2 job `6b0c20b46c5d61fff18f3ec1` (engineers-estimate-check
0.522, frame-extension-method 0.293); codex job `6b0c20b354072e8b71705bd8` (engineers-estimate-check
0.543 graded by the judge; frame-extension still running at launch of the full runs).

**Full runs (started 2026-11-29 15:00 UTC; 29 tasks x 3, N_CONCURRENT=29, JOB_TIMEOUT=24h):**
- terminus-2 (150-turn cap): orchestrator `6b0c3cf86c5d61fff18f650d`, run
  `ple-thinkingmachines-Inkling-2-Mini-20261129-150053`
- codex 0.162.1, reasoning high: orchestrator `6b0c3cf86c5d61fff18f650a`, run
  `ple-thinkingmachines-Inkling-2-Mini-codex-20261129-150053`

When done: check errored trials (infra vs agent), re-run infra failures, then
`python -m harbor_hf.score --repo OpenEvals/ple-harbor-traces <run>`; cost from the router
usage of the bill-to org.

## Results: Hy4, terminus-2 (deepinfra, 3 attempts, 150-turn cap, dataset 9ca4de8)

**Mean over the 29 tasks: 0.349** (12 world tasks 0.360, 17 other 0.341; 87/87 graded, 0 errored;
run `ple-tencent-Hy4-20261130-092521`, orchestrator `6b0d3fc154072e8b717239ec`, ~4.5 h). Highest
terminus-2 score so far (GLM-5.3-Flash 0.273, Inkling-2-Small 0.231, Inkling-2-Mini 0.157).

| Task | Attempts | Rewards | Mean | Run |
|---|---|---|---|---|
| backfeed-energization-reply | 3 | 0.164, 0.164, 0.393 | 0.240 | …-20261130-092521 |
| cooling-water-flush-plan | 3 | 0.410, 0.417, 0.339 | 0.389 | …-20261130-092521 |
| data-center-site-model | 3 | 1.000, 1.000, 1.000 | 1.000 | …-20261130-092521 |
| data-hall-device-takeoff | 3 | 0.122, 0.157, 0.157 | 0.145 | …-20261130-092521 |
| data-hall-mep-routing | 3 | 0.000, 0.000, 0.000 | 0.000 | …-20261130-092521 |
| data-hall-mep-routing-offset | 3 | 0.000, 0.000, 0.000 | 0.000 | …-20261130-092521 |
| division-26-specifications | 3 | 0.184, 0.172, 0.157 | 0.171 | …-20261130-092521 |
| emergency-spillway-check | 3 | 0.541, 0.568, 0.297 | 0.468 | …-20261130-092521 |
| engineers-estimate-check | 3 | 0.130, 0.109, 0.130 | 0.123 | …-20261130-092521 |
| eor-review-corrections | 3 | 0.278, 0.300, 0.313 | 0.297 | …-20261130-092521 |
| fill-compaction-acceptance | 3 | 0.333, 0.222, 0.287 | 0.281 | …-20261130-092521 |
| fire-solve-convergence | 3 | 0.000, 0.395, 0.256 | 0.217 | …-20261130-092521 |
| fire-test-validation-memo | 3 | 0.399, 0.548, 0.394 | 0.447 | …-20261130-092521 |
| footing-settlement-verification | 3 | 0.468, 0.468, 0.306 | 0.414 | …-20261130-092521 |
| foundation-strategy | 3 | 0.417, 0.405, 0.319 | 0.380 | …-20261130-092521 |
| frame-extension-method | 3 | 0.348, 0.362, 0.355 | 0.355 | …-20261130-092521 |
| heat-rejection-life-cycle-cost | 3 | 0.364, 0.229, 0.300 | 0.298 | …-20261130-092521 |
| landscape-sheet-revision | 3 | 0.935, 0.740, 0.831 | 0.835 | …-20261130-092521 |
| les-mesh-resolution | 3 | 0.305, 0.317, 0.207 | 0.276 | …-20261130-092521 |
| lv-cable-sizing | 3 | 0.514, 0.766, 0.284 | 0.521 | …-20261130-092521 |
| mv-conveyance-study | 3 | 0.259, 0.132, 0.259 | 0.217 | …-20261130-092521 |
| permission-to-operate-memo | 3 | 0.114, 0.114, 0.568 | 0.265 | …-20261130-092521 |
| pre-application-capacity-response | 3 | 0.692, 0.231, 0.462 | 0.462 | …-20261130-092521 |
| roof-deck-design | 3 | 0.267, 0.293, 0.283 | 0.281 | …-20261130-092521 |
| seismic-diaphragm-shear | 3 | 0.235, 0.247, 0.247 | 0.243 | …-20261130-092521 |
| shoring-design-verification | 3 | 0.377, 0.303, 0.361 | 0.347 | …-20261130-092521 |
| solar-supplemental-review | 3 | 0.208, 0.805, 0.247 | 0.420 | …-20261130-092521 |
| solar-witness-test-package | 3 | 0.955, 0.955, 0.522 | 0.811 | …-20261130-092521 |
| wind-diaphragm-shear | 3 | 0.195, 0.221, 0.244 | 0.220 | …-20261130-092521 |

29/29 tasks scored; mean over tasks = 0.3491


Only 7 zero-reward trials: 5 data-hall-mep-routing(-offset) submissions with clashes (`ERR_CLASH`),
1 IFC with schema violations, 1 trial that hit the 150-turn cap without a submission. Only 10/87
trials hit the turn cap (Inkling-2-Mini: 42). No infrastructure or grader failures. Model cost
(trajectory usage at deepinfra $0.834/M in, ~$0.042/M cached, $2.50/M out): $85.4 (870M prompt
tokens of which 853M cached, 14.5M completion). Same caveats as the other terminus-2 runs.

## Results: Hy4-flash, terminus-2 (deepinfra, 3 attempts, 150-turn cap, dataset 9ca4de8)

**Mean over the 29 tasks: 0.172** (12 world tasks 0.234, 17 other 0.128). Main run
`ple-tencent-Hy4-flash-20261130-092534` (82 graded, 5 infra errors: 4x Sandbox API 503, 1x provider
BadRequest) + re-run `ple-tencent-Hy4-flash-20261130-160107` of those 5 tasks x 1. Reproduce:
`python -m harbor_hf.score --repo OpenEvals/ple-harbor-traces ple-tencent-Hy4-flash-20261130-092534
--extra ple-tencent-Hy4-flash-20261130-160107:<task>` for data-hall-mep-routing,
engineers-estimate-check, eor-review-corrections, foundation-strategy, wind-diaphragm-shear.

| Task | Attempts | Rewards | Mean | Run |
|---|---|---|---|---|
| backfeed-energization-reply | 3 | 0.164, 0.164, 0.164 | 0.164 | …-092534 |
| cooling-water-flush-plan | 3 | 0.236, 0.100, 0.119 | 0.152 | …-092534 |
| data-center-site-model | 3 | 0.000, 0.000, 0.000 | 0.000 | …-092534 |
| data-hall-device-takeoff | 3 | 0.174, 0.139, 0.122 | 0.145 | …-092534 |
| data-hall-mep-routing | 3 | 0.000, 0.000, 0.000 | 0.000 | …-092534 + …-160107 |
| data-hall-mep-routing-offset | 3 | 0.000, 0.000, 0.000 | 0.000 | …-092534 |
| division-26-specifications | 3 | 0.134, 0.000, 0.000 | 0.045 | …-092534 |
| emergency-spillway-check | 3 | 0.243, 0.000, 0.514 | 0.252 | …-092534 |
| engineers-estimate-check | 3 | 0.326, 0.543, 0.130 | 0.333 | …-092534 + …-160107 |
| eor-review-corrections | 3 | 0.000, 0.150, 0.000 | 0.050 | …-092534 + …-160107 |
| fill-compaction-acceptance | 3 | 0.167, 0.074, 0.093 | 0.111 | …-092534 |
| fire-solve-convergence | 3 | 0.225, 0.248, 0.318 | 0.264 | …-092534 |
| fire-test-validation-memo | 3 | 0.000, 0.192, 0.255 | 0.149 | …-092534 |
| footing-settlement-verification | 3 | 0.274, 0.306, 0.274 | 0.285 | …-092534 |
| foundation-strategy | 3 | 0.275, 0.316, 0.169 | 0.253 | …-092534 + …-160107 |
| frame-extension-method | 3 | 0.341, 0.360, 0.258 | 0.320 | …-092534 |
| heat-rejection-life-cycle-cost | 3 | 0.307, 0.000, 0.000 | 0.102 | …-092534 |
| landscape-sheet-revision | 3 | 0.078, 0.312, 0.532 | 0.307 | …-092534 |
| les-mesh-resolution | 3 | 0.000, 0.110, 0.110 | 0.073 | …-092534 |
| lv-cable-sizing | 3 | 0.136, 0.117, 0.084 | 0.112 | …-092534 |
| mv-conveyance-study | 3 | 0.056, 0.147, 0.046 | 0.083 | …-092534 |
| permission-to-operate-memo | 3 | 0.068, 0.068, 0.068 | 0.068 | …-092534 |
| pre-application-capacity-response | 3 | 0.205, 0.205, 0.205 | 0.205 | …-092534 |
| roof-deck-design | 3 | 0.143, 0.262, 0.086 | 0.163 | …-092534 |
| seismic-diaphragm-shear | 3 | 0.200, 0.141, 0.161 | 0.168 | …-092534 |
| shoring-design-verification | 3 | 0.066, 0.066, 0.049 | 0.060 | …-092534 |
| solar-supplemental-review | 3 | 0.688, 0.753, 0.818 | 0.753 | …-092534 |
| solar-witness-test-package | 3 | 0.343, 0.388, 0.000 | 0.244 | …-092534 |
| wind-diaphragm-shear | 3 | 0.141, 0.114, 0.111 | 0.122 | …-092534 + …-160107 |

29/29 tasks scored; mean over tasks = 0.1719


Zeros are agent failures (submissions the graders could not extract or that failed validation:
EXTRACTION_FAILED, ERR_CLASH, IFC schema violations, a script crash; 3 trials hit the turn cap).
Model cost: $7.16 ($6.77 main + $0.39 re-run; 388M prompt tokens, 339M cached, 11.6M completion).

## Results: GLM-5.3, terminus-2 (deepinfra, 3 attempts, 150-turn cap, dataset 9ca4de8)

**Mean over the 29 tasks: 0.266** (12 world tasks 0.294, 17 other 0.245). Main run
`ple-zai-org-GLM-5.3-20261130-092458` (orchestrator `6b0d3fcd6c5d61fff190f6e4`; 86 graded, 1 infra error:
`Sandbox API error (400): Your endpoint is in error`) + re-run `ple-zai-org-GLM-5.3-20261130-173306`
(foundation-strategy x1). Reproduce: `python -m harbor_hf.score --repo OpenEvals/ple-harbor-traces
ple-zai-org-GLM-5.3-20261130-092458 --extra ple-zai-org-GLM-5.3-20261130-173306:foundation-strategy`.

| Task | Attempts | Rewards | Mean | Run |
|---|---|---|---|---|
| backfeed-energization-reply | 3 | 0.164, 0.164, 0.131 | 0.153 | …-092458 |
| cooling-water-flush-plan | 3 | 0.219, 0.281, 0.292 | 0.264 | …-092458 |
| data-center-site-model | 3 | 1.000, 1.000, 1.000 | 1.000 | …-092458 |
| data-hall-device-takeoff | 3 | 0.000, 0.000, 0.000 | 0.000 | …-092458 |
| data-hall-mep-routing | 3 | 0.000, 0.000, 0.000 | 0.000 | …-092458 |
| data-hall-mep-routing-offset | 3 | 0.000, 0.000, 0.000 | 0.000 | …-092458 |
| division-26-specifications | 3 | 0.103, 0.142, 0.177 | 0.141 | …-092458 |
| emergency-spillway-check | 3 | 0.243, 0.243, 0.243 | 0.243 | …-092458 |
| engineers-estimate-check | 3 | 0.543, 0.348, 0.348 | 0.413 | …-092458 |
| eor-review-corrections | 3 | 0.000, 0.176, 0.226 | 0.134 | …-092458 |
| fill-compaction-acceptance | 3 | 0.139, 0.102, 0.185 | 0.142 | …-092458 |
| fire-solve-convergence | 3 | 0.411, 0.426, 0.248 | 0.362 | …-092458 |
| fire-test-validation-memo | 3 | 0.365, 0.341, 0.462 | 0.389 | …-092458 |
| footing-settlement-verification | 3 | 0.306, 0.306, 0.468 | 0.360 | …-092458 |
| foundation-strategy | 3 | 0.372, 0.356, 0.334 | 0.354 | …-092458 + …-173306 |
| frame-extension-method | 3 | 0.325, 0.339, 0.348 | 0.337 | …-092458 |
| heat-rejection-life-cycle-cost | 3 | 0.336, 0.343, 0.264 | 0.314 | …-092458 |
| landscape-sheet-revision | 3 | 0.182, 0.104, 0.156 | 0.147 | …-092458 |
| les-mesh-resolution | 3 | 0.293, 0.305, 0.220 | 0.272 | …-092458 |
| lv-cable-sizing | 3 | 0.272, 0.303, 0.238 | 0.271 | …-092458 |
| mv-conveyance-study | 3 | 0.195, 0.258, 0.197 | 0.216 | …-092458 |
| permission-to-operate-memo | 3 | 0.114, 0.068, 0.068 | 0.083 | …-092458 |
| pre-application-capacity-response | 3 | 0.154, 0.154, 0.436 | 0.248 | …-092458 |
| roof-deck-design | 3 | 0.233, 0.221, 0.271 | 0.242 | …-092458 |
| seismic-diaphragm-shear | 3 | 0.176, 0.165, 0.210 | 0.184 | …-092458 |
| shoring-design-verification | 3 | 0.254, 0.262, 0.205 | 0.240 | …-092458 |
| solar-supplemental-review | 3 | 0.532, 0.649, 0.649 | 0.610 | …-092458 |
| solar-witness-test-package | 3 | 0.373, 0.343, 0.493 | 0.403 | …-092458 |
| wind-diaphragm-shear | 3 | 0.179, 0.133, 0.229 | 0.180 | …-092458 |

29/29 tasks scored; mean over tasks = 0.2657


All 10 zero-reward trials hit the 150-turn cap (6 never replaced the submission stub on the data-hall
tasks); 20/87 trials hit the cap overall. data-center-site-model 1.000 x3 (same grader as the
verified Inkling-2-Small and Hy4 perfect scores). Model cost (deepinfra $0.5625/M in, ~$0.125/M cached,
$2.50/M out): $201 main run (857M prompt tokens of which 817M cached, 30.7M completion) + the small
re-run. Slightly below GLM-5.3-Flash (0.273, fireworks-ai, dataset e0c21fa).

## Results: Inkling-2-Small, codex (primeintellect, codex 0.162.1, reasoning high, 3 attempts, dataset 9ca4de8)

**Mean over the 29 tasks: 0.278** (12 world tasks 0.291, 17 other 0.269; 87/87 graded; run
`ple-thinkingmachines-Inkling-2-Small-codex-20261130-085400`, orchestrator `6b0d387254072e8b71722961`,
08:54 -> ~17:00 UTC). Inkling-2-Small terminus-2: 0.231; Inkling-2-Mini codex: 0.212.

| Task | Attempts | Rewards | Mean | Run |
|---|---|---|---|---|
| backfeed-energization-reply | 3 | 0.164, 0.164, 0.164 | 0.164 | …-codex-20261130-085400 |
| cooling-water-flush-plan | 3 | 0.200, 0.222, 0.264 | 0.229 | …-codex-20261130-085400 |
| data-center-site-model | 3 | 1.000, 0.000, 0.000 | 0.333 | …-codex-20261130-085400 |
| data-hall-device-takeoff | 3 | 0.000, 0.000, 0.000 | 0.000 | …-codex-20261130-085400 |
| data-hall-mep-routing | 3 | 0.000, 0.000, 0.000 | 0.000 | …-codex-20261130-085400 |
| data-hall-mep-routing-offset | 3 | 0.000, 0.000, 0.000 | 0.000 | …-codex-20261130-085400 |
| division-26-specifications | 3 | 0.076, 0.223, 0.296 | 0.198 | …-codex-20261130-085400 |
| emergency-spillway-check | 3 | 0.568, 0.541, 0.297 | 0.468 | …-codex-20261130-085400 |
| engineers-estimate-check | 3 | 0.543, 0.000, 0.543 | 0.362 | …-codex-20261130-085400 |
| eor-review-corrections | 3 | 0.000, 0.264, 0.267 | 0.177 | …-codex-20261130-085400 |
| fill-compaction-acceptance | 3 | 0.213, 0.231, 0.139 | 0.194 | …-codex-20261130-085400 |
| fire-solve-convergence | 3 | 0.465, 0.341, 0.426 | 0.411 | …-codex-20261130-085400 |
| fire-test-validation-memo | 3 | 0.438, 0.442, 0.514 | 0.465 | …-codex-20261130-085400 |
| footing-settlement-verification | 3 | 0.306, 0.306, 0.306 | 0.306 | …-codex-20261130-085400 |
| foundation-strategy | 3 | 0.000, 0.347, 0.369 | 0.239 | …-codex-20261130-085400 |
| frame-extension-method | 3 | 0.339, 0.443, 0.365 | 0.382 | …-codex-20261130-085400 |
| heat-rejection-life-cycle-cost | 3 | 0.000, 0.329, 0.321 | 0.217 | …-codex-20261130-085400 |
| landscape-sheet-revision | 3 | 0.883, 0.935, 0.896 | 0.905 | …-codex-20261130-085400 |
| les-mesh-resolution | 3 | 0.122, 0.183, 0.110 | 0.138 | …-codex-20261130-085400 |
| lv-cable-sizing | 3 | 0.793, 0.795, 0.377 | 0.655 | …-codex-20261130-085400 |
| mv-conveyance-study | 3 | 0.170, 0.229, 0.130 | 0.176 | …-codex-20261130-085400 |
| permission-to-operate-memo | 3 | 0.114, 0.114, 0.114 | 0.114 | …-codex-20261130-085400 |
| pre-application-capacity-response | 3 | 0.256, 0.256, 0.333 | 0.282 | …-codex-20261130-085400 |
| roof-deck-design | 3 | 0.300, 0.290, 0.271 | 0.287 | …-codex-20261130-085400 |
| seismic-diaphragm-shear | 3 | 0.000, 0.267, 0.259 | 0.175 | …-codex-20261130-085400 |
| shoring-design-verification | 3 | 0.262, 0.270, 0.320 | 0.284 | …-codex-20261130-085400 |
| solar-supplemental-review | 3 | 0.000, 0.312, 0.714 | 0.342 | …-codex-20261130-085400 |
| solar-witness-test-package | 3 | 0.493, 0.373, 0.403 | 0.423 | …-codex-20261130-085400 |
| wind-diaphragm-shear | 3 | 0.000, 0.210, 0.184 | 0.131 | …-codex-20261130-085400 |

29/29 tasks scored; mean over tasks = 0.2779


5 NonZeroAgentExitCodeError trials, all counted as 0 (no re-run): 4 on data-hall-device-takeoff /
data-hall-mep-routing-offset hit the router's 413 "Downloaded image content cannot exceed 30MB"
(codex keeps every viewed drawing in the history; same failure as Mini's data-hall-device-takeoff),
1 provider 400 "Invalid request". The 30 MB limit is a router/relay limitation that OpenAI's API
would not hit; fixing it (relay drops or downsamples old images) changes what the model sees.
Model cost (agent_result usage at $0.15/M in, ~$0.03/M cached, $0.50/M out): ~$220 (6.11B input
of which 5.98B cached = 97.9%, 42.7M output). Note the much better cache hit rate than Mini's codex
run (86%).

## Results: Inkling-2-Mini, codex (primeintellect, codex 0.162.1, reasoning high, 3 attempts, dataset 9ca4de8)

**Mean over the 29 tasks: 0.212** (12 world tasks 0.294, 17 other 0.154; 87/87 graded; single run
`ple-thinkingmachines-Inkling-2-Mini-codex-20261129-150053`, orchestrator `6b0c3cf86c5d61fff18f650a`,
15:00 -> ~03:00 UTC). Inkling-2-Mini terminus-2: 0.157 (codex helps Mini; for GLM it was the
reverse: codex 0.152 vs terminus-2 0.273).

| Task | Attempts | Rewards | Mean | Run |
|---|---|---|---|---|
| backfeed-energization-reply | 3 | 0.131, 0.131, 0.164 | 0.142 | …-codex-20261129-150053 |
| cooling-water-flush-plan | 3 | 0.250, 0.239, 0.217 | 0.235 | …-codex-20261129-150053 |
| data-center-site-model | 3 | 0.000, 0.000, 1.000 | 0.333 | …-codex-20261129-150053 |
| data-hall-device-takeoff | 3 | 0.000, 0.000, 0.000 | 0.000 | …-codex-20261129-150053 |
| data-hall-mep-routing | 3 | 0.000, 0.000, 0.000 | 0.000 | …-codex-20261129-150053 |
| data-hall-mep-routing-offset | 3 | 0.000, 0.000, 0.000 | 0.000 | …-codex-20261129-150053 |
| division-26-specifications | 3 | 0.123, 0.131, 0.274 | 0.176 | …-codex-20261129-150053 |
| emergency-spillway-check | 3 | 0.297, 0.324, 0.378 | 0.333 | …-codex-20261129-150053 |
| engineers-estimate-check | 3 | 0.522, 0.304, 0.326 | 0.384 | …-codex-20261129-150053 |
| eor-review-corrections | 3 | 0.000, 0.000, 0.000 | 0.000 | …-codex-20261129-150053 |
| fill-compaction-acceptance | 3 | 0.157, 0.167, 0.102 | 0.142 | …-codex-20261129-150053 |
| fire-solve-convergence | 3 | 0.295, 0.473, 0.271 | 0.346 | …-codex-20261129-150053 |
| fire-test-validation-memo | 3 | 0.365, 0.284, 0.442 | 0.364 | …-codex-20261129-150053 |
| footing-settlement-verification | 3 | 0.306, 0.468, 0.306 | 0.360 | …-codex-20261129-150053 |
| foundation-strategy | 3 | 0.000, 0.319, 0.341 | 0.220 | …-codex-20261129-150053 |
| frame-extension-method | 3 | 0.265, 0.342, 0.317 | 0.308 | …-codex-20261129-150053 |
| heat-rejection-life-cycle-cost | 3 | 0.000, 0.000, 0.000 | 0.000 | …-codex-20261129-150053 |
| landscape-sheet-revision | 3 | 0.571, 0.442, 0.429 | 0.481 | …-codex-20261129-150053 |
| les-mesh-resolution | 3 | 0.122, 0.110, 0.098 | 0.110 | …-codex-20261129-150053 |
| lv-cable-sizing | 3 | 0.327, 0.271, 0.269 | 0.289 | …-codex-20261129-150053 |
| mv-conveyance-study | 3 | 0.062, 0.000, 0.000 | 0.021 | …-codex-20261129-150053 |
| permission-to-operate-memo | 3 | 0.068, 0.114, 0.386 | 0.189 | …-codex-20261129-150053 |
| pre-application-capacity-response | 3 | 0.231, 0.410, 0.256 | 0.299 | …-codex-20261129-150053 |
| roof-deck-design | 3 | 0.000, 0.000, 0.000 | 0.000 | …-codex-20261129-150053 |
| seismic-diaphragm-shear | 3 | 0.000, 0.000, 0.000 | 0.000 | …-codex-20261129-150053 |
| shoring-design-verification | 3 | 0.164, 0.230, 0.262 | 0.219 | …-codex-20261129-150053 |
| solar-supplemental-review | 3 | 0.883, 0.610, 0.416 | 0.636 | …-codex-20261129-150053 |
| solar-witness-test-package | 3 | 0.373, 0.373, 0.343 | 0.363 | …-codex-20261129-150053 |
| wind-diaphragm-shear | 3 | 0.175, 0.197, 0.225 | 0.199 | …-codex-20261129-150053 |

29/29 tasks scored; mean over tasks = 0.2120


Agent errors (all graded, none re-run): 24 trials hit the 6 h agent limit (AgentTimeoutError;
leaderboard rule, partial deliverables graded). 3 NonZeroAgentExitCodeError:
- data-center-site-model__5Vw4C87, eor-review-corrections__8AJzxDN: the model's turn ended with
  `finish_reason=length` (runaway output; the provider has no low default cap: a 60k-token reply
  completes), codex retried 5x and failed the turn. Agent failure.
- data-hall-device-takeoff__K8ZZGMA: router 413 "Downloaded image content cannot exceed 30MB"
  (codex keeps every viewed image in the history). Router limit, not reproducible on OpenAI's API;
  counted as 0 (caveat). Fix option: relay drops/downsamples old images (changes what the model sees).
Model cost (Harbor agent_result usage at router prices $0.06/M in, $0.012/M cached, $0.24/M out):
~$216 (10.67B input tokens of which 9.17B cached, 67.6M output) - 12x the terminus-2 run.

## Results: Inkling-2-Small, terminus-2 (primeintellect, 3 attempts, 150-turn cap, dataset 9ca4de8)

**Mean over the 29 tasks: 0.231** (12 world tasks 0.292, 17 other 0.188; 87/87 graded, 0 errored;
single run `ple-thinkingmachines-Inkling-2-Small-20261129-204618`, orchestrator
`6b0c8db76c5d61fff18feb12`, started 20:46 UTC, ~4 h). Inkling-2-Mini terminus-2: 0.157; GLM-5.3-Flash
terminus-2: 0.273.

| Task | Attempts | Rewards | Mean | Run |
|---|---|---|---|---|
| backfeed-energization-reply | 3 | 0.164, 0.164, 0.164 | 0.164 | …-20261129-204618 |
| cooling-water-flush-plan | 3 | 0.000, 0.000, 0.000 | 0.000 | …-20261129-204618 |
| data-center-site-model | 3 | 1.000, 0.000, 0.000 | 0.333 | …-20261129-204618 |
| data-hall-device-takeoff | 3 | 0.000, 0.070, 0.000 | 0.023 | …-20261129-204618 |
| data-hall-mep-routing | 3 | 0.000, 0.000, 0.000 | 0.000 | …-20261129-204618 |
| data-hall-mep-routing-offset | 3 | 0.000, 0.000, 0.000 | 0.000 | …-20261129-204618 |
| division-26-specifications | 3 | 0.000, 0.000, 0.000 | 0.000 | …-20261129-204618 |
| emergency-spillway-check | 3 | 0.568, 0.270, 0.297 | 0.378 | …-20261129-204618 |
| engineers-estimate-check | 3 | 0.522, 0.543, 0.522 | 0.529 | …-20261129-204618 |
| eor-review-corrections | 3 | 0.000, 0.000, 0.000 | 0.000 | …-20261129-204618 |
| fill-compaction-acceptance | 3 | 0.176, 0.222, 0.296 | 0.231 | …-20261129-204618 |
| fire-solve-convergence | 3 | 0.372, 0.364, 0.233 | 0.323 | …-20261129-204618 |
| fire-test-validation-memo | 3 | 0.308, 0.438, 0.481 | 0.409 | …-20261129-204618 |
| footing-settlement-verification | 3 | 0.306, 0.306, 0.306 | 0.306 | …-20261129-204618 |
| foundation-strategy | 3 | 0.000, 0.000, 0.338 | 0.113 | …-20261129-204618 |
| frame-extension-method | 3 | 0.362, 0.367, 0.348 | 0.359 | …-20261129-204618 |
| heat-rejection-life-cycle-cost | 3 | 0.000, 0.000, 0.000 | 0.000 | …-20261129-204618 |
| landscape-sheet-revision | 3 | 1.000, 0.922, 0.896 | 0.939 | …-20261129-204618 |
| les-mesh-resolution | 3 | 0.305, 0.098, 0.110 | 0.171 | …-20261129-204618 |
| lv-cable-sizing | 3 | 0.841, 0.353, 0.000 | 0.398 | …-20261129-204618 |
| mv-conveyance-study | 3 | 0.059, 0.060, 0.065 | 0.061 | …-20261129-204618 |
| permission-to-operate-memo | 3 | 0.068, 0.068, 0.114 | 0.083 | …-20261129-204618 |
| pre-application-capacity-response | 3 | 0.256, 0.282, 0.282 | 0.274 | …-20261129-204618 |
| roof-deck-design | 3 | 0.298, 0.281, 0.286 | 0.288 | …-20261129-204618 |
| seismic-diaphragm-shear | 3 | 0.000, 0.000, 0.252 | 0.084 | …-20261129-204618 |
| shoring-design-verification | 3 | 0.311, 0.213, 0.172 | 0.232 | …-20261129-204618 |
| solar-supplemental-review | 3 | 0.338, 0.519, 0.182 | 0.346 | …-20261129-204618 |
| solar-witness-test-package | 3 | 0.522, 0.343, 0.522 | 0.463 | …-20261129-204618 |
| wind-diaphragm-shear | 3 | 0.195, 0.144, 0.221 | 0.187 | …-20261129-204618 |

29/29 tasks scored; mean over tasks = 0.2309


Zero rewards (27 trials): 25 used the full 150-turn cap without a submission (`ERR_NO_SUBMISSION`
/ stub never replaced), 2 data-center-site-model trials submitted invalid geometry
(`GEOMETRY_INVALID`). No infrastructure or grader failures. 37/87 trials hit the turn cap.
The data-center-site-model 1.000 was checked: schema + geometry pass, 17/17 constraints.
Model cost: $41.20 (945M prompt tokens of which 919M cached, 18.3M completion; primeintellect
$0.15/M in, $0.50/M out). Same caveats as the other terminus-2 runs.

## Results: Inkling-2-Mini, terminus-2 (primeintellect, 3 attempts, 150-turn cap, dataset 9ca4de8)

**Mean over the 29 tasks: 0.157** (12 world tasks 0.285, 17 other 0.067; 87/87 trials graded,
0 errored, single run `ple-thinkingmachines-Inkling-2-Mini-20261129-150053`, 4 h 24 min).
GLM-5.3-Flash with the same harness: 0.273 (world 0.333, other 0.230).

| Task | Attempts | Rewards | Mean | Run |
|---|---|---|---|---|
| backfeed-energization-reply | 3 | 0.164, 0.131, 0.131 | 0.142 | …-20261129-150053 |
| cooling-water-flush-plan | 3 | 0.000, 0.128, 0.164 | 0.097 | …-20261129-150053 |
| data-center-site-model | 3 | 0.000, 0.000, 0.000 | 0.000 | …-20261129-150053 |
| data-hall-device-takeoff | 3 | 0.000, 0.000, 0.000 | 0.000 | …-20261129-150053 |
| data-hall-mep-routing | 3 | 0.000, 0.000, 0.000 | 0.000 | …-20261129-150053 |
| data-hall-mep-routing-offset | 3 | 0.000, 0.000, 0.000 | 0.000 | …-20261129-150053 |
| division-26-specifications | 3 | 0.000, 0.016, 0.000 | 0.005 | …-20261129-150053 |
| emergency-spillway-check | 3 | 0.297, 0.270, 0.351 | 0.306 | …-20261129-150053 |
| engineers-estimate-check | 3 | 0.304, 0.326, 0.326 | 0.319 | …-20261129-150053 |
| eor-review-corrections | 3 | 0.000, 0.000, 0.000 | 0.000 | …-20261129-150053 |
| fill-compaction-acceptance | 3 | 0.556, 0.583, 0.093 | 0.410 | …-20261129-150053 |
| fire-solve-convergence | 3 | 0.364, 0.225, 0.209 | 0.266 | …-20261129-150053 |
| fire-test-validation-memo | 3 | 0.351, 0.308, 0.293 | 0.317 | …-20261129-150053 |
| footing-settlement-verification | 3 | 0.306, 0.306, 0.274 | 0.296 | …-20261129-150053 |
| foundation-strategy | 3 | 0.000, 0.000, 0.000 | 0.000 | …-20261129-150053 |
| frame-extension-method | 3 | 0.325, 0.314, 0.270 | 0.303 | …-20261129-150053 |
| heat-rejection-life-cycle-cost | 3 | 0.000, 0.000, 0.000 | 0.000 | …-20261129-150053 |
| landscape-sheet-revision | 3 | 0.325, 0.429, 0.519 | 0.424 | …-20261129-150053 |
| les-mesh-resolution | 3 | 0.098, 0.098, 0.098 | 0.098 | …-20261129-150053 |
| lv-cable-sizing | 3 | 0.000, 0.000, 0.000 | 0.000 | …-20261129-150053 |
| mv-conveyance-study | 3 | 0.000, 0.000, 0.000 | 0.000 | …-20261129-150053 |
| permission-to-operate-memo | 3 | 0.114, 0.068, 0.068 | 0.083 | …-20261129-150053 |
| pre-application-capacity-response | 3 | 0.256, 0.231, 0.385 | 0.291 | …-20261129-150053 |
| roof-deck-design | 3 | 0.000, 0.000, 0.000 | 0.000 | …-20261129-150053 |
| seismic-diaphragm-shear | 3 | 0.000, 0.000, 0.000 | 0.000 | …-20261129-150053 |
| shoring-design-verification | 3 | 0.123, 0.295, 0.148 | 0.189 | …-20261129-150053 |
| solar-supplemental-review | 3 | 0.506, 0.688, 0.779 | 0.658 | …-20261129-150053 |
| solar-witness-test-package | 3 | 0.388, 0.343, 0.343 | 0.358 | …-20261129-150053 |
| wind-diaphragm-shear | 3 | 0.000, 0.000, 0.000 | 0.000 | …-20261129-150053 |

29/29 tasks scored; mean over tasks = 0.1573

All 38 zero-reward trials used the full 150-turn cap; 37 ended without a submission
(`ERR_NO_SUBMISSION` / stub never replaced) and one data-center-site-model trial submitted a model
the grader could not extract (`EXTRACTION_FAILED`). None were infrastructure or grader failures.
42 of the 87 trials hit the turn cap. Model cost (Harbor/LiteLLM usage at router prices): $17.87
(977M prompt tokens of which 940M cached, 18.2M completion). Caveats as for GLM terminus-2 (not
leaderboard-comparable; no image input; no MCP client), plus: data-hall-mep-routing(-offset)
changed between e0c21fa (GLM) and 9ca4de8 (Inkling).

## Results: 29-task score (terminus-2, GLM-5.3-Flash via fireworks-ai, 3 attempts, 150-turn cap)

**Mean over the 29 tasks: 0.273** (17 non-world tasks 0.230, 12 world tasks 0.333; 87 graded
trials). Per-task mean of 3 attempts; `python -m harbor_hf.score` reproduces it:

```
python -m harbor_hf.score --repo OpenEvals/ple-harbor-traces \
  ple-zai-org-GLM-5.3-Flash-20261117-173547 ple-zai-org-GLM-5.3-Flash-20261118-110611 \
  ple-zai-org-GLM-5.3-Flash-20261118-131855 ple-zai-org-GLM-5.3-Flash-20261118-213650 \
  ple-zai-org-GLM-5.3-Flash-20261118-221545 \
  --extra ple-zai-org-GLM-5.3-Flash-20261118-233456:emergency-spillway-check
```

| Task | Attempts | Rewards | Mean | Run |
|---|---|---|---|---|
| backfeed-energization-reply | 3 | 0.164, 0.164, 0.164 | 0.164 | …-20261118-213650 |
| cooling-water-flush-plan | 3 | 0.169, 0.242, 0.231 | 0.214 | …-20261117-173547 |
| data-center-site-model | 3 | 1.000, 1.000, 1.000 | 1.000 | …-20261118-131855 |
| data-hall-device-takeoff | 3 | 0.000, 0.139, 0.000 | 0.046 | …-20261117-173547 |
| data-hall-mep-routing | 3 | 0.000, 0.000, 0.000 | 0.000 | …-20261118-131855 |
| data-hall-mep-routing-offset | 3 | 0.000, 0.000, 0.000 | 0.000 | …-20261118-131855 |
| division-26-specifications | 3 | 0.178, 0.146, 0.096 | 0.140 | …-20261117-173547 |
| emergency-spillway-check | 3 | 0.297, 0.270, 0.270 | 0.279 | …-20261118-213650 + 20261118-233456 |
| engineers-estimate-check | 3 | 0.565, 0.522, 0.522 | 0.536 | …-20261118-213650 |
| eor-review-corrections | 3 | 0.191, 0.000, 0.144 | 0.112 | …-20261118-110611 |
| fill-compaction-acceptance | 3 | 0.611, 0.139, 0.139 | 0.296 | …-20261118-213650 |
| fire-solve-convergence | 3 | 0.233, 0.256, 0.512 | 0.333 | …-20261118-213650 |
| fire-test-validation-memo | 3 | 0.389, 0.409, 0.260 | 0.353 | …-20261118-131855 |
| footing-settlement-verification | 3 | 0.274, 0.306, 0.468 | 0.349 | …-20261118-213650 |
| foundation-strategy | 3 | 0.359, 0.353, 0.325 | 0.346 | …-20261118-110611 |
| frame-extension-method | 3 | 0.291, 0.342, 0.296 | 0.310 | …-20261117-173547 |
| heat-rejection-life-cycle-cost | 3 | 0.200, 0.250, 0.200 | 0.217 | …-20261117-173547 |
| landscape-sheet-revision | 3 | 0.390, 0.208, 0.104 | 0.234 | …-20261118-131855 |
| les-mesh-resolution | 3 | 0.110, 0.220, 0.122 | 0.150 | …-20261118-213650 |
| lv-cable-sizing | 3 | 0.223, 0.229, 0.286 | 0.246 | …-20261118-110611 |
| mv-conveyance-study | 3 | 0.185, 0.191, 0.197 | 0.191 | …-20261117-173547 |
| permission-to-operate-memo | 3 | 0.068, 0.068, 0.068 | 0.068 | …-20261118-213650 |
| pre-application-capacity-response | 3 | 0.154, 0.154, 0.205 | 0.171 | …-20261118-213650 |
| roof-deck-design | 3 | 0.200, 0.221, 0.157 | 0.193 | …-20261117-173547 |
| seismic-diaphragm-shear | 3 | 0.000, 0.163, 0.224 | 0.129 | …-20261117-173547 |
| shoring-design-verification | 3 | 0.311, 0.361, 0.270 | 0.314 | …-20261118-213650 |
| solar-supplemental-review | 3 | 0.857, 0.870, 0.870 | 0.866 | …-20261118-221545 |
| solar-witness-test-package | 3 | 0.373, 0.522, 0.522 | 0.473 | …-20261118-221545 |
| wind-diaphragm-shear | 3 | 0.197, 0.163, 0.168 | 0.176 | …-20261117-173547 |

29/29 tasks scored; mean over tasks = 0.2726

Runs (all in `OpenEvals/ple-harbor-traces`, prefix `ple-zai-org-GLM-5.3-Flash-`):
`20261117-173547` (9 code-graded tasks; regraded after a WORKDIR bug), `20261118-110611`
(3 checks-judge), `20261118-131855` (5 task-image-grader), `20261118-213650` (12 world tasks x 3;
its 6 solar trials failed the healthcheck on a port gap and are replaced by `20261118-221545`;
1 emergency-spillway-check trial died when its tmux server disappeared mid-agent, an
infrastructure failure on a cpu-basic sandbox, replaced by the single-attempt `20261118-233456`).

Caveats: not leaderboard-comparable (terminus-2 is not a leaderboard harness; 150-turn cap;
terminus-2 has no image input, so the 6 data-hall zeros hit the turn cap, and no MCP client, so in
world tasks it used the apps only via `curl` to the MCP gateway / web apps). World-task network
isolation is weaker than for the other 17 tasks: Landlock filters ports not addresses, so
confined processes could reach any internet host on the ~40 allowed loopback service ports
(5000-5020, 5432, 6379, 8000, 8081-8082, 8100-8112, 9000, 9980; never 80/443); UDP is not blocked
anywhere. World images are applied as layers on Docker Hub's current `python:3.13-slim-trixie`
(same base the images were built on today). Two identical-score patterns (backfeed 0.164 x3,
permission-to-operate 0.068 x3) were checked: deliverables exist, the judge graded them, the model
fails the same binding criteria each time. Judge: claude-opus-5-5 (official). Dev leaderboard
(https://ple-bench.com/leaderboard?set=dev) for context: GLM 5.2 at 0.21-0.26.

<details><summary>Earlier 17-task table (before the world tasks)</summary>

### Earlier: results so far (terminus-2, GLM-5.3-Flash via fireworks-ai, 3 attempts, 150-turn cap)

17 of 29 tasks scored, 51 trials, all graded; **mean over tasks 0.230**.

| Task | Mean | Task | Mean |
|---|---|---|---|
| data-center-site-model | 1.000 | roof-deck-design | 0.193 |
| fire-test-validation-memo | 0.353 | mv-conveyance-study | 0.191 |
| foundation-strategy | 0.346 | wind-diaphragm-shear | 0.176 |
| frame-extension-method | 0.310 | division-26-specifications | 0.140 |
| lv-cable-sizing | 0.246 | seismic-diaphragm-shear | 0.129 |
| landscape-sheet-revision | 0.234 | eor-review-corrections | 0.112 |
| heat-rejection-life-cycle-cost | 0.217 | data-hall-device-takeoff | 0.046 |
| cooling-water-flush-plan | 0.214 | data-hall-mep-routing | 0.000 |
| | | data-hall-mep-routing-offset | 0.000 |

Runs (all in `OpenEvals/ple-harbor-traces`, `results/<job>.json` + `runs/<job>*.tar.gz`):
`ple-zai-org-GLM-5.3-Flash-20261117-173547` (9 code-graded tasks; regraded after a WORKDIR
bug), `…-20261118-110611` (3 checks-judge tasks), `…-20261118-131855` (5 task-image-grader
tasks). Caveats: all 6 data-hall zeros hit the 150-turn cap without writing a solution
(terminus-2 has no image input and decodes floor-plan images pixel by pixel); the score is
not leaderboard-comparable (terminus-2 is not a leaderboard harness, turn cap, 17/29 tasks).
Judge cost is small (~$0.03 per checks-judge grade; rubric grades not recorded, est.
$0.1–0.3). The dev leaderboard (https://ple-bench.com/leaderboard?set=dev) has GLM 5.2 at
0.21–0.26, Gemini 3.8 Flash 0.19–0.30, DeepSeek-V4.1-Flash 0.05–0.22.


</details>

## Results: codex (leaderboard harness): mean over 29 tasks **0.152**

GLM-5.3-Flash + codex 0.162.1 (reasoning high), 3 attempts per task, 6 h limit, no turn cap.
World tasks 0.214, other 17 0.108. Attempt-noise 95% band 0.141-0.164. terminus-2 on the same
tasks: 0.273 (world 0.333, other 0.230); terminus-2 minus codex, task-resampled 95% CI
+0.063..+0.200; codex beats terminus-2 on 3 of 29 tasks. Leaderboard context (dev):
GLM 5.2 + codex 0.260 (its best harness; 7-harness range 0.213-0.260); harness effects for
open models are large there (DeepSeek-V4.1-Flash: codex 0.059 vs opencode 0.221).

```
R1=ple-zai-org-GLM-5.3-Flash-codex-20261119-104613; A=ple-zai-org-GLM-5.3-Flash-codex-20261119-122242
python -m harbor_hf.score --repo OpenEvals/ple-harbor-traces $R1 \
  --drop $R1:heat-rejection-life-cycle-cost=0.0 \
  $(for t in backfeed-energization-reply data-hall-mep-routing eor-review-corrections \
     heat-rejection-life-cycle-cost lv-cable-sizing wind-diaphragm-shear; do echo --extra $A:$t; done) \
  --extra ple-zai-org-GLM-5.3-Flash-codex-20261119-122129:data-hall-device-takeoff \
  --extra ple-zai-org-GLM-5.3-Flash-codex-20261119-122144:division-26-specifications
```

| Task | Attempts | Rewards | Mean | Run |
|---|---|---|---|---|
| backfeed-energization-reply | 3 | 0.131, 0.164, 0.131 | 0.142 | …-codex-20261119-104613 + …-codex-20261119-122242 |
| cooling-water-flush-plan | 3 | 0.103, 0.067, 0.106 | 0.092 | …-codex-20261119-104613 |
| data-center-site-model | 3 | 0.000, 0.000, 0.000 | 0.000 | …-codex-20261119-104613 |
| data-hall-device-takeoff | 3 | 0.000, 0.000, 0.122 | 0.041 | …-codex-20261119-122129 |
| data-hall-mep-routing | 3 | 0.000, 0.000, 0.000 | 0.000 | …-codex-20261119-104613 + …-codex-20261119-122242 |
| data-hall-mep-routing-offset | 3 | 0.000, 0.000, 0.000 | 0.000 | …-codex-20261119-104613 |
| division-26-specifications | 3 | 0.095, 0.129, 0.069 | 0.098 | …-codex-20261119-104613 + …-codex-20261119-122144 |
| emergency-spillway-check | 3 | 0.216, 0.216, 0.243 | 0.225 | …-codex-20261119-104613 |
| engineers-estimate-check | 3 | 0.109, 0.087, 0.065 | 0.087 | …-codex-20261119-104613 |
| eor-review-corrections | 3 | 0.124, 0.075, 0.000 | 0.066 | …-codex-20261119-104613 + …-codex-20261119-122242 |
| fill-compaction-acceptance | 3 | 0.269, 0.130, 0.093 | 0.164 | …-codex-20261119-104613 |
| fire-solve-convergence | 3 | 0.233, 0.132, 0.132 | 0.165 | …-codex-20261119-104613 |
| fire-test-validation-memo | 3 | 0.168, 0.216, 0.183 | 0.189 | …-codex-20261119-104613 |
| footing-settlement-verification | 3 | 0.306, 0.468, 0.306 | 0.360 | …-codex-20261119-104613 |
| foundation-strategy | 3 | 0.181, 0.203, 0.175 | 0.186 | …-codex-20261119-104613 |
| frame-extension-method | 3 | 0.244, 0.247, 0.253 | 0.248 | …-codex-20261119-104613 |
| heat-rejection-life-cycle-cost | 3 | 0.200, 0.229, 0.143 | 0.190 | …-codex-20261119-104613 + …-codex-20261119-122242 |
| landscape-sheet-revision | 3 | 0.182, 0.104, 0.104 | 0.130 | …-codex-20261119-104613 |
| les-mesh-resolution | 3 | 0.024, 0.110, 0.110 | 0.081 | …-codex-20261119-104613 |
| lv-cable-sizing | 3 | 0.207, 0.097, 0.154 | 0.153 | …-codex-20261119-104613 + …-codex-20261119-122242 |
| mv-conveyance-study | 3 | 0.105, 0.100, 0.058 | 0.088 | …-codex-20261119-104613 |
| permission-to-operate-memo | 3 | 0.068, 0.000, 0.068 | 0.045 | …-codex-20261119-104613 |
| pre-application-capacity-response | 3 | 0.154, 0.487, 0.000 | 0.214 | …-codex-20261119-104613 |
| roof-deck-design | 3 | 0.152, 0.071, 0.119 | 0.114 | …-codex-20261119-104613 |
| seismic-diaphragm-shear | 3 | 0.170, 0.187, 0.158 | 0.171 | …-codex-20261119-104613 |
| shoring-design-verification | 3 | 0.156, 0.074, 0.057 | 0.096 | …-codex-20261119-104613 |
| solar-supplemental-review | 3 | 0.831, 0.584, 0.558 | 0.658 | …-codex-20261119-104613 |
| solar-witness-test-package | 3 | 0.284, 0.313, 0.388 | 0.328 | …-codex-20261119-104613 |
| wind-diaphragm-shear | 3 | 0.105, 0.048, 0.070 | 0.074 | …-codex-20261119-104613 + …-codex-20261119-122242 |

29/29 tasks scored; mean over tasks = 0.1519

Run 1 (`…-codex-20261119-104613`, regraded once for the solar grader's DNS failure) + re-runs of
the 10 trials whose agent died on harness problems (cut sandbox exec streams, OpenAI-only remote
compaction; both fixed before the re-runs): `…-122242` (6 tasks x1; its heat-rejection grade hit
a transient VerifierTimeoutError and was regraded), `…-122129` (data-hall-device-takeoff x3),
`…-122144` (division-26 x2). heat-rejection__SRepzhm (agent killed by the compaction bug, still
graded 0.0) is dropped in favour of its re-run.

Observations: codex agent time median 4.4 min (p90 16 min; terminus-2 world tasks median 14.5)
vs ~121 min/task for GLM 5.2 + codex on the leaderboard; 85/87 sessions end with a genuine
completion summary, so the model declares itself done early rather than being cut off.
data-center-site-model zeros are genuine (invalid IFC geometry). Caveats (beyond the
leaderboard deviations listed below): the relay serves Responses over Chat Completions and does
not feed the model's reasoning back between turns; reasoning effort high, not max; codex has no
model metadata for GLM-5.3-Flash (fallback context window). Possible follow-up: an A/B on a few
tasks with reasoning passed back as `reasoning_content`.

## Codex setup and history (2026-11-19, cloud session 2)

**Codex run 1 finished** (87 trials, 76 graded, mean of graded 0.152). 11 without a reward:
8 died because codex's hours-long foreground `codex exec` was one streaming sandbox exec that
the transport cut (7 RemoteProtocolError "incomplete chunked read", 1 JSONDecodeError on a
truncated event line); 2 on codex's OpenAI-only remote compaction ("expected exactly one
compaction output item"); 1 (solar-supplemental-review grader) on a DNS failure while
streaming image layers. Fixes (committed): long commands run detached + polled (`_detached_exec`);
codex registered as a custom Responses provider (local compaction, no WebSockets); 4 layer-apply
attempts with backoff; regrade_job.sh recreates the judge task copy + world settings.
Re-runs of the 10 agent failures (same attempt counts): jobs `6afee9b1efaf5e14f4b13f99`
(run `…-codex-20261119-122242`: backfeed, data-hall-mep-routing, eor-review-corrections,
heat-rejection-life-cycle-cost, lv-cable-sizing, wind-diaphragm-shear x1),
`6afee9b1efaf5e14f4b13f9d` (`…-codex-20261119-122129`: data-hall-device-takeoff x3),
`6afee9b24fdc5ab3c559927b` (`…-codex-20261119-122144`: division-26-specifications x2); regrade of
the solar trial: job `6afee9b3efaf5e14f4b13fa2`. data-center-site-model codex zeros checked:
genuine (IFC without body, IFC that broke the evaluator while its canary passed, roads through
buildings).

Original launch: orchestrator job `6afed16ee41aae15936d52ed`, run
`ple-zai-org-GLM-5.3-Flash-codex-20261119-104613`: all 29 tasks x 3, codex 0.162.1, reasoning
high, N_CONCURRENT=29, JOB_TIMEOUT=24h, started 10:46 UTC. Follow `TRIAL`/`ALERT` lines in its
job logs and `results/ple-zai-org-GLM-5.3-Flash-codex-20261119-104613.json`. When done: check
errored trials (infra vs agent), re-run infra failures, then
`python -m harbor_hf.score --repo OpenEvals/ple-harbor-traces ple-zai-org-GLM-5.3-Flash-codex-20261119-104613`.

The user asked for a codex run comparable to the PLE dev leaderboard
(https://ple-bench.com/leaderboard?set=dev: codex 0.162.1, each model at its highest reasoning
effort, 6 h per task, no turn cap, 3 runs; GLM 5.2 + codex = 0.260).

**How codex runs here (`AGENT=codex scripts/launch_job.sh`):** codex runs *inside* the task
sandbox (unlike terminus-2). `HF_JOBS_AGENT_PREINSTALL=codex@0.162.1` installs it during sandbox
setup while there is still network (private Node 22 in /opt/hf-codex-node; `/usr/local/bin/codex`
wrapper). `HF_JOBS_MODEL_RELAY` starts a loopback relay on 127.0.0.1:18444 before Landlock: it
alone reaches `router.huggingface.co`, holds the HF token (read from a file it deletes; the
process is non-dumpable, so even root gets EACCES on its /proc environ/mem; Landlock also blocks
ptrace from confined processes), forwards only `/v1/*`, adds `X-HF-Bill-To` and pins the model to
`zai-org/GLM-5.3-Flash:fireworks-ai` (Harbor passes codex only the part after the last `/`).
codex gets a dummy key; its TCP is limited to the relay port (+ world service ports).
Verified in sandboxes: install 7-8 s, token protected, codex completes a tool-using task.

**Deviations from the leaderboard's codex (report these):** the model is served through a
Responses→Chat translation in the relay (above); reasoning effort `high` (the HF
router accepts only low/medium/high, so that is the highest available); `web_search` disabled
(router rejects that tool type; tasks have no internet anyway); sub-agents and MCP tools work (codex sends both as `namespace` tools, which the chat API lacks:
the relay exposes `<namespace>__<tool>` functions and returns calls with `namespace` + `name`;
verified spawn_agent/wait/close_agent and `apps` MCP calls in a world sandbox); codex has no
model metadata for GLM-5.3-Flash and uses its fallback context window (smaller than the model's
1M, so it compacts early, never overflows); codex refuses `rm -f`-style commands by its own policy; codex first tries a WebSocket transport, gets 404 from the relay
and falls back to HTTPS (harmless). GLM-5.3-Flash accepts images on this route (view_image works).

**Smoke test 1** (job `6afec054545f95df1c072301`): both trials died with
`NonZeroAgentExitCodeError`: the HF router's `/v1/responses` returns **413 Payload Too Large
above ~100 KB** of request body (Express body-parser default; measured: 90 KB ok, 110 KB 413),
while `/v1/chat/completions` takes >1 MB. codex resends the whole conversation each turn, and
codex 0.162.1 refuses `wire_api = "chat"`; provider passthrough of `/responses` is "Not allowed".
So `harbor_hf/relay.py` now **translates Responses → Chat Completions** (streamed both ways:
messages, function/custom tool calls + outputs, images, reasoning effort, usage incl. cached
tokens). Worth reporting the 100 KB limit to the HF router team.
Also: codex refuses to create its `apply_patch` PATH alias when CODEX_HOME is under /tmp (Harbor's
choice), so the preinstall links `apply_patch` to codex's native binary.

**Smoke test 2** (job `6afec4f7545f95df1c07283c`, run `ple-zai-org-GLM-5.3-Flash-codex-20261119-094611`):
both graded (frame-extension-method 0.222, engineers-estimate-check 0.087), codex finished both
normally in 10-16 min. But the world task had no MCP tools: the relay dropped codex's `namespace`
tools. Fixed (see deviations) and verified in a world sandbox; the multi_agent disable is gone.

## State (updated 2026-11-18 ~23:50 UTC, cloud session 2): all 29 tasks scored, no jobs running

The full world run, the solar rerun and the single emergency-spillway replacement are done (see
Results). Background on how world tasks run follows.

**World tasks: facts from the task files** (backfeed-energization-reply; all 12 share the shape):
`[environment] network_mode = "public"` (build), `[agent] network_mode = "no-network"`,
`user = "gemini"`, `[verifier] environment_mode = "separate"`, `no-network` (judge_tasks patches it
to allow the judge), `verifier_image = "task"`. `artifacts = ["/filesystem", "/app/output",
"/app/tools/.apps_data", "/logs/agent"]` are copied into the verifier env. The healthcheck
(`start_period 600 s`, 24 retries x 5 s) runs `nohup /app/tools/start.sh <slug> &` once and waits
for "Startup complete!" + the MCP gateway on 8000. The collect hook (root, main service) runs
`/app/tools/snapshot.sh` + `db_diff.py` (needs the DBs). `tools/mcp.json`: MCP servers on
8100-8112; `tools/webapps.json`: OpenProject 5009, Wiki.js 5014, Nextcloud 8081. terminus-2 gets
the MCP URL appended to its instruction (no MCP client; it can `curl`). Only 5 tasks
(backfeed, permission-to-operate-memo, pre-application-capacity-response,
solar-supplemental-review, solar-witness-test-package) have OpenProject/Nextcloud/Wiki.js; the
other 7 have 3-11 stage Dockerfiles without them. Agent memory 4-12 GB.

**Code (committed):** `harbor_hf/hf_jobs.py` runs multi-stage Dockerfiles from
`HF_JOBS_IMAGE_TEMPLATE` (`run_ple.sh` defaults it to
`cr.hf.co/<ns>/ple-world-{task}:e0c21fa`); only the final stage's WORKDIR/USER are applied.
For tasks with a healthcheck, Landlock allows TCP to the "service ports" (EXPOSE, loopback MCP
URLs, tools/mcp.json, tools/webapps.json, `HF_JOBS_SERVICE_PORTS`), and the healthcheck
(service startup), agent and collect hook all run under that same confinement (≈ Docker
`--network none` + loopback). The apps' internal ports (DBs etc.) still have to be found with
`python -m harbor_hf.probe_world IMAGE SLUG` and put into `HF_JOBS_SERVICE_PORTS`.

Dead end, leave it: Docker Space `huggingface/ple-world-backfeed-energization-reply` (private,
free `cpu-basic`) OOMs at OpenProject's asset precompile on any Space hardware. The first kaniko
build `6afdf04de41aae15936cb96f` failed on the busy `/tmp/termination-log` mount (patched).

**Why image layers are applied by hand (harbor_hf/registry.py):** a sandbox/Job can't start
from a private `cr.hf.co` image. `Sandbox.create(image="cr.hf.co/huggingface/ple-world-engineers-estimate-check:e0c21fa",
flavor="cpu-upgrade", namespace="huggingface", start_timeout=1800)` → job `6afe0526545f95df1c068e73`
ended `ERROR`: *"Job image specification error: Back-off pulling image
"cr.hf.co/huggingface/ple-world-engineers-estimate-check:e0c21fa""* within seconds; the same for the backfeed image
(job `6afe0cb2545f95df1c069474`, start_timeout 1800): *"ErrImagePull: ... failed to resolve image:
pull access denied, repository does not exist or may require authorization"* (auth, not a timeout). The Jobs API takes no registry credentials (only Inference Endpoints
have `container_registry_username/password`), and the images can't be public (task data). So:
the orchestrator gets a short-lived **pull-only token scoped to that one repo** from
`huggingface.co/api/registry/token` (the HF token never enters the sandbox); the sandbox starts
from the public base (`python:3.13-slim-trixie`, the final stage's root `FROM`); the build layers
(those the image config history attributes to `kaniko`) are streamed from cr.hf.co (307 → HF
CDN, ~140 MB/s) into `/` with private copies of python3/tar (running binaries can't be
overwritten), whiteouts applied; the image config's Env/WorkingDir/User are used for every exec.
Measured: engineers-estimate-check, 1.1 GB + 6.2 GB layers applied in **178 s** on cpu-upgrade;
Python, /app/tools, user gemini all present. Fixed on the way: the Docker Hub lookup for base
layers got HTTP 429 (replaced by the kaniko history), a text/bytes pipe bug, "Text file busy".
Caveat: if Docker Hub's `python:3.13-slim-trixie` tag moves, the base under the build layers
differs slightly from the build's base.

**Probes (`python -m harbor_hf.probe_world`), cpu-upgrade:** engineers-estimate-check: layers
178 s, world startup 16 s (8 MCP servers). backfeed-energization-reply: layers 208-219 s, startup
185-201 s; listening ports 80 (socat hostname forwarder), 5008 (OpenProject puma), 5009/5014/8081
(nginx: web apps), 5013 (Wiki.js), 5432 (Postgres), 6379 (Redis), 8000 (gateway), 8082 (nginx),
8100-8112 (MCP servers), 9980 (Collabora); MySQL uses its socket. Under Landlock with all of
those except 80, the world starts identically (all populate hooks exit 0, MCP answers) and
outbound TCP to pypi.org:443 is denied. `run_ple.sh` defaults
`HF_JOBS_SERVICE_PORTS=5008,5013,5432,6379,8082,9980`. Port 80 stays closed (allowing it would
allow plain HTTP to any host); the agent uses the apps on 5009/5014/8081 or the MCP gateway.

**Smoke test passed:** job `6afe119ae41aae15936ccd54` = run `ple-zai-org-GLM-5.3-Flash-20261118-210006`
(backfeed, 1 attempt, MAX_TURNS=5): layers applied (1.2 + 7.1 GB, ~4 min), world healthy,
agent ran confined, collect hook wrote db_diff.txt (0 changes), artifacts reached the separate
grader (task image + /tests, judge-only allowlist), judge claude-opus-5-5 graded 17 rubric items;
reward 0.0 (no .docx after 5 turns, as expected); 13 min total. (First attempt
`6afe1114...` died on a bash quoting bug in the image-template default, fixed.)

**Network caveat for world tasks (report this):** Landlock filters ports, not addresses, so a
confined process in a world task can reach *any* internet host on the ~23 allowed service ports
(5008-5014, 5432, 6379, 8000, 8081-8082, 8100-8112, 9980). 80 and 443 are never allowed
(`start()` refuses them). Isolation is therefore weaker than for the other 17 tasks (no ports,
or only the judge proxy).

**Review fixes (from the local session):** `registry.materialize` checks liveness by PID (the
`pgrep -f` check matched its own shell, so a crash waited the full timeout; now a failed apply
fails in ~11 s); the pull token (600 s lifetime) is fetched after `Sandbox.create`, right before
the apply, with one retry on failure.

**Image builds (kaniko jobs, `scripts/build_world_image.sh`), all started 2026-11-18:**
- all 12 done and pushed (2026-11-18 by 21:30 UTC); the job ids below are for reference
- builds (started ~20:05 UTC): footing-settlement-verification `6afe0507e41aae15936cc4c4`,
  solar-supplemental-review `6afe0509545f95df1c068e56`, solar-witness-test-package
  `6afe050c545f95df1c068e5a`, fire-solve-convergence `6afe050ee41aae15936cc4cb`,
  les-mesh-resolution `6afe0511545f95df1c068e5f`, fill-compaction-acceptance
  `6afe0513545f95df1c068e66`, shoring-design-verification `6afe0516e41aae15936cc4d3`,
  emergency-spillway-check `6afe0518e41aae15936cc4d6`, pre-application-capacity-response
  `6afe051b545f95df1c068e6b`, permission-to-operate-memo `6afe051de41aae15936cc4dc`

## Next steps (optional)

1. A leaderboard-comparable rerun with an MCP-capable agent (`codex`), as the user planned.
2. Upstream: the prebuilt-image / layer-apply approach may be useful for Harbor's `hf-sandbox`
   (a separate session owns that contribution; don't duplicate it).
3. Images and container repos `huggingface/ple-world-<task>` stay private (they contain task
   data). The old Docker Space `huggingface/ple-world-backfeed-energization-reply` is unused.

When you finish a chunk of work, update this file's "In flight" / "Next steps" sections and
commit, so the next session (local or cloud) can pick up from here.

- 2026-12-05: Inkling-2-Mini control without reasoning (0.212, deepinfra; runs 7cd9ef + 771813) published to
  OpenEvals/ple-harbor-results (commit ffa327c) and added to blog PR huggingface/blog#3647 (commit 366d52f).
  Stray blog branch `nielsr/agent-evals-on-the-hub` still exists: deleting it was blocked in-session; the user deletes it.

## PLE Pi 1.10: DeepSeek-V4.1-Flash-1214 (API, inferact-vllm), 2026-12-18/19

33.6 (29/29 tasks, 1 attempt, 2x time limits, revision cff3e54). Runs
`ple-deepseek-ai-DeepSeek-V4.1-Flash-1214-pi-20261218-073825-23738b` (27 tasks, cancelled when PLE was
paused) + `ple-deepseek-ai-DeepSeek-V4.1-Flash-1214-pi-20261219-105143-0f41ff` (RESUME_FROM, the two
data-hall MEP routing tasks, both 0; the offset one hit the 12 h limit). Reproduce:
`python -m harbor_hf.scoring --benchmark ple <run1> <run2>`. Added as `.eval_results/ple.yaml` to
deepseek-ai/DeepSeek-V4.1-Flash-1214 PR #7 (refs/pr/7), source permalink to `docs/ple-results.md` at cef5ad9.
All other PLE work stays paused (DeepSWE / TB 2.1 / TB 4.1 have priority).
