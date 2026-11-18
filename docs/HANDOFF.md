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
  `TRACES_REPO=huggingface/ple-harbor-traces`. The judge key is in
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

## Results so far (terminus-2, GLM-5.3-Flash via fireworks-ai, 3 attempts, 150-turn cap)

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

Runs (all in `huggingface/ple-harbor-traces`, `results/<job>.json` + `runs/<job>*.tar.gz`):
`ple-zai-org-GLM-5.3-Flash-20261117-173547` (9 code-graded tasks; regraded after a WORKDIR
bug), `…-20261118-110611` (3 checks-judge tasks), `…-20261118-131855` (5 task-image-grader
tasks). Caveats: all 6 data-hall zeros hit the 150-turn cap without writing a solution
(terminus-2 has no image input and decodes floor-plan images pixel by pixel); the score is
not leaderboard-comparable (terminus-2 is not a leaderboard harness, turn cap, 17/29 tasks).
Judge cost is small (~$0.03 per checks-judge grade; rubric grades not recorded, est.
$0.1–0.3). The dev leaderboard (https://ple-bench.com/leaderboard?set=dev) has GLM 5.2 at
0.21–0.26, Gemini 3.8 Flash 0.19–0.30, DeepSeek-V4.1-Flash 0.05–0.22.

## In flight: building the first world-task image

The remaining 12 tasks are **world tasks** (all `rubric`, `verifier_image = "task"`):
engineers-estimate-check, footing-settlement-verification, solar-supplemental-review,
solar-witness-test-package, fire-solve-convergence, les-mesh-resolution,
fill-compaction-acceptance, shoring-design-verification, emergency-spillway-check,
pre-application-capacity-response, permission-to-operate-memo, backfeed-energization-reply.
Each has a 14-stage Dockerfile (`COPY --from`, BuildKit secret mounts) with FreeCAD,
LibreOffice, MySQL, PostgreSQL, Nextcloud, OpenProject, Wiki.js and MCP tool servers, a
`docker-compose.yml` with one service (`world`), `[[environment.mcp_servers]]`
(`http://127.0.0.1:8000/mcp/`), a healthcheck that launches `/app/tools/start.sh <slug>`
(start period 600 s), agent user `gemini`, and a verifier `collect` hook. Up to 12 GB RAM.

What was tried for images:
- Docker Space `huggingface/ple-world-backfeed-energization-reply` (private, now on free
  `cpu-basic`): three builds all **OOMKilled** at OpenProject's `rake assets:precompile`,
  also with `cpu-upgrade` hardware and with `NODE_OPTIONS=--max-old-space-size=3072` (the
  builder's memory is fixed). That Space's Dockerfile carries the Node-cap edit; it is a dead
  end, leave it.
- **Current route:** kaniko in a `cpu-performance` Job pushing to HF's container registry.
  Container Images is enabled for `huggingface`; private repo
  `huggingface/ple-world-backfeed-energization-reply` exists. A first kaniko build
  (`6afdf04de41aae15936cb96f`) failed after 30 min: `nextcloud_browser/scripts/install.sh`
  runs `rm -rf ... /tmp/* ...`, and under kaniko RUN steps run in the Job's own filesystem,
  where `/tmp/termination-log` is a busy mount. `scripts/build_world_image.sh` now inserts a
  patch after each `COPY tools...` that makes those cleanups skip that file. Build job
  **`6afdf900545f95df1c06859e`** (started 2026-11-18 ~19:16 UTC, 3 h timeout, launched with
  the script) builds `cr.hf.co/huggingface/ple-world-backfeed-energization-reply:e0c21fa`.
  Check it: `hf jobs inspect 6afdf900545f95df1c06859e --namespace huggingface` and
  `hf jobs logs ...`. Kaniko builds stages serially (the first stage alone takes ~30 min);
  watch for OpenProject's "Precompiling assets" → "Assets precompiled", then the snapshot and
  push. Log lines with "error" in package names are not errors; the real failure line starts
  with `error building image`. If it fails, read the lines just before that, fix in
  `scripts/build_world_image.sh`, commit, and rerun the script.

## Next steps

1. **Finish the backfeed image** (above). Then verify a sandbox can start from it:
   `Sandbox.create(image="cr.hf.co/huggingface/ple-world-backfeed-energization-reply:e0c21fa",
   flavor="cpu-upgrade", namespace="huggingface")` — check pull time, that
   `/app/tools/start.sh ee-w014-halbray-backfeed-reply-57e00138` reaches "Startup complete!",
   and that `http://127.0.0.1:8000/mcp/` answers. Kill the sandbox afterwards.
2. **Backend support for prebuilt images** in `harbor_hf/hf_jobs.py`: for tasks whose
   Dockerfile can't be replayed (multi-stage), start from the registry image (e.g. a mapping
   task → `cr.hf.co/huggingface/ple-world-<task>:<tag>`, or a `[environment].docker_image`
   override in the local task copy) instead of replaying; the task-image grader then uses the
   same image + `tests/` at `/tests`.
3. **World runtime under Landlock**: run the healthcheck/start.sh (service startup) *outside*
   confinement, before it begins; allow confined processes TCP only to the service ports the
   agent needs (8000 MCP gateway, ports in `tools/mcp.json`/`webapps.json`). Respect
   `[agent].user`. Handle the `[verifier].collect` hook (runs in the agent env after the agent).
4. **Agent**: run the world tasks with `terminus-2` first (the user wants a 29-task terminus-2
   number). It has no MCP client but can reach the apps' HTTP APIs or the MCP endpoint with
   `curl`; make sure the task instruction plus open ports let it. `codex` (MCP-capable,
   on the leaderboard) is the later option for a leaderboard-comparable full rerun.
5. Smoke-test one world task (`MAX_TURNS=5`), then build images for the other 11 tasks with
   `scripts/build_world_image.sh <task>` (each creates a private container repo; that is
   approved for world-task images), then run the 12 tasks × 3 with
   `TASKS=... N_ATTEMPTS=3 N_CONCURRENT=12 MAX_TURNS=150 JOB_TIMEOUT=12h scripts/launch_job.sh`.
6. Report the 29-task terminus-2 score (mean over tasks of the per-task mean of 3 attempts),
   with the caveats above.

When you finish a chunk of work, update this file's "In flight" / "Next steps" sections and
commit, so the next session (local or cloud) can pick up from here.
