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

## In flight (updated 2026-11-18 ~19:40 UTC, cloud session 2)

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

**Image builds (kaniko jobs, `scripts/build_world_image.sh`):**
- `6afdf900545f95df1c06859e` backfeed-energization-reply (started 19:14 UTC)
- `6afdfbede41aae15936cbf39` engineers-estimate-check (started ~19:30; 3 stages, proves the push path)

## Next steps

1. **Images:** when a build ends, check for `error building image` (log lines with "error" in
   package names are not errors). The kaniko `/tmp/termination-log` cleanup patch is in
   `scripts/build_world_image.sh`. Once one push works, build the rest:
   `for t in ...; do scripts/build_world_image.sh $t; done` (each makes a private container
   repo `huggingface/ple-world-<task>`; approved for world-task images).
2. **Probe** each distinct image family (one OpenProject world, one small world):
   `HF_JOBS_NAMESPACE=huggingface python -m harbor_hf.probe_world IMAGE SLUG` (slug = the
   `start.sh` argument in task.toml's healthcheck). Note pull time, whether startup completes,
   the listening ports (put the internal ones in `HF_JOBS_SERVICE_PORTS`, then re-probe with
   `--confine-ports` = full list), that exec sees the image ENV (PATH, PYTHONPATH), and that a
   `nohup ... &` from one `sandbox.run` survives. It kills the sandbox at the end.
3. **Smoke test** one world task: `TASKS=<task> N_ATTEMPTS=1 MAX_TURNS=5 JOB_TIMEOUT=3h
   HF_JOBS_SERVICE_PORTS=... scripts/launch_job.sh`; check healthcheck, agent, collect hook
   (db_diff.txt under /app/output/.helpers_cache), artifacts in the verifier, judge grade.
4. **Full run:** the 12 world tasks x 3, `N_CONCURRENT=12 MAX_TURNS=150 JOB_TIMEOUT=24h` (agent
   timeout is 6 h per trial). Then report the 29-task terminus-2 score (mean over tasks of the
   per-task mean of 3 attempts) with the caveats above, plus: world tasks with terminus-2 use
   the apps only through curl (no MCP client); Landlock port filter (not address); UDP open.

When you finish a chunk of work, update this file's "In flight" / "Next steps" sections and
commit, so the next session (local or cloud) can pick up from here.
