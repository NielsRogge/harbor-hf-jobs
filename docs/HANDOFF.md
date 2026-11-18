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

## In flight (updated 2026-11-18 ~21:40 UTC, cloud session 2)

**FULL WORLD RUN RUNNING:** orchestrator job `6afe194ae41aae15936cd1e9`, run
`ple-zai-org-GLM-5.3-Flash-20261118-213650`: the 12 world tasks x 3, terminus-2, MAX_TURNS=150,
N_CONCURRENT=12, JOB_TIMEOUT=24h, started 21:36 UTC. Follow `TRIAL`/`ALERT` lines in
`hf jobs logs 6afe194ae41aae15936cd1e9 --namespace huggingface` and
`results/ple-zai-org-GLM-5.3-Flash-20261118-213650.json` in the traces dataset. In that run the 2 solar
tasks fail their healthcheck (HealthcheckError): their worlds use other internal ports
(OpenProject puma 5007, Wiki.js node 5014/5015, php-fpm 9000; probed). `run_ple.sh` now allows
5000-5020 + 9000 (confined probe of solar-supplemental-review: identical startup), and a separate
run for those 2 tasks x 3 was launched: job `6afe2338e41aae15936cdcb9` (~22:20 UTC). Score the
solar tasks from that run, the other 10 from the main run. When done:
regrade trials without a reward (`MODE=regrade RUN=...`), then compute the 29-task score.
All 12 images are in cr.hf.co (`huggingface/ple-world-<task>:e0c21fa`, private). The
11-stage worlds (probed: footing-settlement-verification) start in ~16 s under confinement
with the ports `hf_jobs` computes; layer apply there took 323 s.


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
