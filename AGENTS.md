# Agent instructions for harbor-hf-jobs

## What this project works on

This project serves two Spaces in the OpenEvals org:

- **[OpenEvals/local-llm-leaderboard](https://huggingface.co/spaces/OpenEvals/local-llm-leaderboard)**:
  a leaderboard like Artificial Analysis, but for local models. The evals run here feed it.
- **[OpenEvals/eval-jobs-monitor](https://huggingface.co/spaces/OpenEvals/eval-jobs-monitor)**:
  all evals run on HF Jobs, and this Space is how we monitor them. Use it to check what is
  running, queued or failed.

**Keep the GPUs busy.** At all times, all of our GPU budget should be in use: the full
**50 H200s** and **15 RTX PRO 6000s** (see the caps under "Compute and billing"). These are
both a ceiling and a target: never go above them, but when the monitor (or
`hf jobs ps --namespace huggingface`) shows GPUs idle, queue more eval runs to fill them.

## Where things are published: the OpenEvals org

Everything this project publishes to the Hub goes to the **`OpenEvals`** org, never to
`huggingface` or a personal namespace. That covers:

- traces and run archives (`TRACES_REPO`, the profiles' `traces.repo`):
  `OpenEvals/<benchmark>-harbor-traces`, e.g. `OpenEvals/deep-swe-harbor-traces`,
  `OpenEvals/ple-harbor-traces`, `OpenEvals/terminal-bench-harbor-traces`,
  `OpenEvals/lhtb-harbor-traces`;
- audits, score tables, result files and any other dataset;
- figures and other files in buckets (e.g. `OpenEvals/hub-agent-evals-blog-figures`);
- new models, Spaces or collections made for this work.

Before any upload, check that the target repo starts with `OpenEvals/`. Some shells have
`TRACES_REPO` exported to an old value, so pass `TRACES_REPO=OpenEvals/...` explicitly when
launching a run. If a profile, script or doc still names a `huggingface/...` repo as a target,
change it to `OpenEvals/...`.

Traces and run archives contain benchmark task files (gated or held-out data such as DeepSWE,
PLE and LHTB's hidden graders): those datasets stay **private**. `harbor_hf/upload.py` and
`harbor_hf/live.py` create them private and refuse a public one; never make them public.

The older `huggingface/lhtb-harbor-traces` and `huggingface/terminal-bench-harbor-traces` were
copied in full to their `OpenEvals/` namesakes on 2026-12-09 (every file verified identical).
Use the OpenEvals copies; never write to the `huggingface/` ones.

## Compute and billing

HF Jobs (orchestrator and sandboxes) and Inference Providers run and bill under the
`huggingface` namespace: `HF_BILL_TO=huggingface`, `HF_JOBS_NAMESPACE=huggingface`. Running a
job is not publishing; its outputs still go to OpenEvals.

### Use all allowed compute, always

Keep every GPU the caps below allow busy at all times (user, 2026-12-19). When GPUs of either kind sit
idle and nothing queued fits, queue more useful evals on them right away (extra attempts on a benchmark,
missing benchmark/quant pairs, backfill suites in `scripts/gpu_queue.py`) and report what you added.
Don't ask the user whether to fill idle GPUs. Still ask before changing the benchmark mix, the index
definition or anything the user paused (e.g. PLE), and never exceed a cap.

### H200 cap: at most 50 H200 GPUs until Thursday 2026-12-17

The H200s on HF Jobs are shared with Inference Endpoints customers, and on 2026-12-15 the
infra team asked us not to go above the **50 H200s** we were using then, at least until
Thursday 2026-12-17. Until the cap is lifted:

- Keep the total across all our running and queued jobs at **≤ 50 H200 GPUs**. Count GPUs,
  not jobs: an `h200x4` job uses 4 of the 50. Include other sessions' runs (e.g.
  Terminal-Bench Science) in the count.
- Check current usage with `hf jobs ps --namespace huggingface --limit 0` before launching anything
  on H200, and do not queue jobs beyond the cap. Without `--limit 0` it lists only 100 jobs, and
  sandbox jobs can hide every GPU job.
- Prefer other GPU flavors where a run doesn't need H200.
- Don't raise the cap on your own after Thursday; wait for the user to confirm it is lifted.

### RTX PRO 6000 cap: at most 15 RTX PRO 6000 GPUs at all times

This cap is permanent, with no end date:

- Keep the total across all our running and queued jobs at **≤ 15 RTX PRO 6000 GPUs**.
  Count GPUs, not jobs: an `rtx-pro-6000x4` job uses 4 of the 15. Include other sessions'
  runs, and sandboxes that the GPU sizing in `harbor_hf/hf_jobs.py` put on an
  `rtx-pro-6000*` flavor.
- Check current usage with `hf jobs ps --namespace huggingface` before launching anything
  on RTX PRO 6000 (the `EXL3_MODEL` orchestrator defaults to `rtx-pro-6000`), and do not
  queue jobs beyond the cap.
- When moving a run off H200 to stay under the H200 cap, it still has to fit within this one.
- Never raise this cap on your own.

## Development workflow

- Commit each feature request and each non-hotfix bug fix on a dedicated
  `<agent>/<short-feature-name>` branch. Use the name of the coding agent doing the work
  as the prefix, for example `codex/queue-handoff`, `claude/ple-scoring`, or
  `cursor/monitor-labels`. Use lowercase words separated by hyphens and name the
  affected benchmark, model, or component.
- If the session starts on an auto-generated branch, create the descriptive branch
  before the first commit and tell the user its name. Leave branches with open PRs
  unchanged.
- Automatically push the branch and open a GitHub pull request for each dedicated
  codebase improvement, bug fix, or new feature. All features and bug fixes, including
  hotfixes, must reach `main` through a merged pull request. Never push them directly
  to `main`.
- Once GitHub confirms the PR has merged, automatically remove the dedicated worktree
  created for that PR. Leave the primary checkout and unrelated worktrees intact.
  If the worktree contains uncommitted changes or untracked files, preserve it and
  tell the user what prevented cleanup.

## Running

See `README.md` (layout, launching runs, profiles) and `docs/HANDOFF.md` (state of past runs).
Runs execute committed code (`scripts/launch_job.sh` ships `GIT_REF`), so commit before
launching.

`PLAN.md` holds the current state (controller, swap script, live controls), open work, and the user's decisions; read it first.
It is not a change log: PRs, commit messages and the Space's commit messages record changes. Overwrite "Current state" when it
changes, and add a dated note only for a decision by the user or an action outside the repo that a later session needs to know.
Don't open a PR just to log a publish or a check. The full rules are in `PLAN.md` under "How to write here".

Leaderboard rules (what is shown, hidden, ranked, queued) live in `docs/LEADERBOARD_RULES.md`; change them only with the
user's approval and update that file in the same PR.
