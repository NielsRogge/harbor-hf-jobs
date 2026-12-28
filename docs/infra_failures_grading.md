# Infrastructure failures are ungraded, not failed

Issue #42. Code: `harbor_hf/grading.py` (the rule), `harbor_hf.scoring.grade_row` (one row from its runs).

## The rule

| How the trial ended | Counts as |
|---|---|
| The verifier returned a reward, including after the agent's time limit | that reward |
| No reward, and the model hit its agent time limit (`AgentTimeoutError`) or its context / output limit | 0, a model failure |
| No reward for any other reason: sandbox died, model server or provider error, verifier crashed or timed out, reward file missing | ungraded |
| No finished trial (job killed) | ungraded |
| Graded, but listed in `server_error_trials.json` (the model server had crashed) | ungraded |

A row's score is the mean over its graded tasks, and the row carries `graded_tasks`, `unscored_tasks`,
`infra_errors` and `agent_timeouts`. The minimum coverage for a ranked row is unchanged: 110/113 on DeepSWE,
85/88 on Terminal-Bench 2.1, 48/50 on Terminal-Bench 4.1. An exception type nobody has listed counts as
infrastructure, so a new kind of crash costs coverage and never lowers a score.

Two limits of the rule:

- **Verifier timeouts are ungraded even when the model's own code hangs the tests.** The result files don't say
  which it was. Two DeepSeek UD-Q2_K_XL tasks timed out this way twice (PLAN.md, section 4).
- **Older graded zeros can hide a crash.** Until this change `results/<run>.json` kept no exception for a trial
  that got a reward. `harbor_hf.live` now records it as `graded_errors`; older runs need their archives checked.

## Where it applies

- Terminal-Bench boards: `scripts/build_tb_json.py`. DeepSWE board: `scripts/grade_results_json.py`.
- Index: `scripts/build_index_json.py`. `--unscored zero` keeps the old rule, to compare with an index published
  before the change; each row's `unscored` field says which rule made it.
- Pages: `scripts/space_coverage.py` adds a "Tasks graded" column to All runs and corrects the notes there and in
  methodology.html. Publish it together with the four rebuilt files, so that pages and scores follow the same rule.
- Terminus-2 rows on the DeepSWE board keep the old rule: which of their tasks were graded is not recorded.

The boards show a run's first attempt, the index the mean over its attempts, so an index can differ from the mean of
the two columns beside it; the page says so. One row also differs in its first attempt: for DeepSeek-V4.1-Flash FP8
(API, default, Pi) the DeepSWE board uses `pi-deepswe-deepseek` with its rerun2 (87 passed, 113 graded), the index
later runs (85 passed, 111 graded).

## Automatic reruns

The queue controller can rerun ungraded tasks by itself (`scripts/auto_rerun.py`). It is off unless the controller is
started with `AUTO_RERUN=1`; docs/QUEUE_HANDOFF.md says how. Once a queued job has ended:

1. Its ungraded tasks, by the rule above, run again as `<job>-auto1` with the job's own spec: same code, model
   settings, GPU flavor and priority. What is still ungraded runs once more as `<job>-auto2`, then it stops
   (`AUTO_RERUN_ROUNDS`, default 2). Tasks with a grade are never rerun, so a rerun can't replace a score.
2. The builders read `-auto<n>` right after the run it belongs to, in every attempt. A row that was one task short of the
   minimum is ranked at the next build.

Never rerun, whatever their tasks (safeguards, user 2026-12-28; checked before any results file is read):

- **(a) Specs that cost money**: API rows served by an inference provider. A spec counts as one if its env has `PROVIDER`,
  an OpenRouter or `router.huggingface.co` setting, or a `*BASE_URL` that is not local; if its key starts with `api-`; or if
  its flavor is not a capped GPU (`h200*`, `rtx-pro-6000*`), e.g. `cpu-basic`.
- **(b) Specs that are off or held**: the spec's `off` flag, a queue key in `queue_suites.OFF_KEYS`, a row in
  `PRUNED_1228_ROWS`, `TIED_1228_ROWS`, `RQ_1228` (breadchonk among them) or `OFF_QUEUE`, any `breadchonk` row, and `build_ab_json.HOLD_ROWS`
  (`unbound-q4km-xhigh`). Rows match on a `-` boundary (a row's parts and its `-xhigh`/`-max` twin). The list is computed
  at `stage` / `submit` and sent to the controller as `AUTO_RERUN_SKIP`; a controller without it plans no rerun.

A rerun launches at its parent job's place in the queue (so the queue order, TB 4.1 last, holds) and counts against the
GPU caps like any launch. AutomationBench specs carry no task list, so they are never rerun (logged `HELD`).

Left to a person:

- **Jobs that failed as a whole**, logged once as `HELD`: no task finished; at least 4 tasks crashed and they are more
  than half of the finished ones; or the job used up its tries with under half of its tasks graded.
- **Jobs that ended cancelled**, and suites marked `diagnostic`.
- **Deferred rows (under 5%) whose job solved nothing**, in line with dropping such rows' TB 4.1 gap fills (PLAN.md,
  2026-12-25 09:50). Other deferred rows get reruns, which stay deferred: they start only on GPUs nothing else waits for.
- **Tasks a `-fix` suite covers**: one in the same queue (its own crashed tasks get reruns), or an earlier `-fix` result
  that graded them. It can't see a `-fix` job launched outside the queue until that job has written its results.

Sandboxes keep their flavor. The `cpu-xl` sandboxes used for the kombu and pebble tasks in some manual reruns still
died in 11 of 21 reruns, against 170 of 681 first runs of those tasks (results files, 2026-12-25).

## What was wrong before

- `scripts/build_tb_json.py` filled every task without a reward with 0 and divided by 88 or 50.
- The DeepSWE board divides by 113 whatever was graded. PLAN.md records it, e.g. Qwen4 Q8_0 with Pi: 67 passed,
  111 graded, published as 59.3 = 67/113.

## DeepSWE scores that would change

Computed from the passed and graded counts written in PLAN.md (Pi, 2026-12-18 to 2026-12-23), not from the live
files, which the session that wrote this could not reach. "New" is an upper bound: if an ungraded task was an agent
timeout, it keeps counting 0. Later reruns may have filled some gaps. Rows whose graded count PLAN.md does not give
are not listed.

| Row (Pi) | Passed | Graded | Published | New, at most | Change |
|---|---|---|---|---|---|
| NemoChonk Nano UD-Q4_K_XL | 67 | 109/113 | 59.3 | 61.5 | +2.2 |
| Qwen4 QUASAR Q8_0 | 63 | 110/113 | 55.8 | 57.3 | +1.5 |
| DeepSeek-V4.1-Flash UD-Q2_K_XL | 93 | 111/113 | 82.3 | 83.8 | +1.5 |
| Qwen4 GSQ-RCO Q3_K | 52 | 110/113 | 46.0 | 47.3 | +1.3 |
| Inkling 2 Mini UD-Q8_K_XL | 48 | 110/113 | 42.5 | 43.6 | +1.2 |
| Qwen4 Q8_0 | 67 | 111/113 | 59.3 | 60.4 | +1.1 |
| Muse Glimmer 1.5 Uncensored IQ3_S_RCO | 65 | 111/113 | 57.5 | 58.6 | +1.0 |
| Qwen4 GSQ-RCO Q2_K_XL | 61 | 111/113 | 54.0 | 55.0 | +1.0 |
| NemoChonk Nano UD-Q8_K_XL | 60 | 111/113 | 53.1 | 54.1 | +1.0 |
| Qwen4 QUASAR IQ3_S | 59 | 111/113 | 52.2 | 53.2 | +0.9 |
| Qwen4 GSQ-RCO IQ2_S | 54 | 111/113 | 47.8 | 48.6 | +0.9 |
| DeepSeek-V4.1-Flash UD-IQ1_S | 83 | 112/113 | 73.5 | 74.1 | +0.7 |
| Muse Glimmer 1.5 Magnitude QAD IQ3_XXS | 70 | 112/113 | 61.9 | 62.5 | +0.6 |
| Qwen4 UD-IQ1_S | 33 | 111/113 | 29.2 | 29.7 | +0.5 |
| Qwen4 Abliterated UD-Q2_K_XL | 65 | 112/113 | 57.5 | 58.0 | +0.5 |
| Muse Glimmer 1.5 Magnitude QAD IQ2_XXS | 60 | 112/113 | 53.1 | 53.6 | +0.5 |
| Qwen4 QUASAR IQ1_S | 28 | 111/113 | 24.8 | 25.2 | +0.4 |
| Qwen4 UD-Q2_K_XL | 56 | 112/113 | 49.6 | 50.0 | +0.4 |
| Muse Glimmer 1.5 Uncensored IQ2_XXS_RM | 50 | 112/113 | 44.2 | 44.6 | +0.4 |
| Qwen4 Swift Q4_K_XL | 49 | 112/113 | 43.4 | 43.8 | +0.4 |
| Inkling 2 Mini UD-IQ1_S | 24 | 111/113 | 21.2 | 21.6 | +0.4 |
| Qwen4 Unbound Q4_K_M | 43 | 112/113 | 38.1 | 38.4 | +0.3 |
| Flint v1.1 UD-Q4_K_XL | 25 | 112/113 | 22.1 | 22.3 | +0.2 |
| Flint v1.1 Q8_0 | 18 | 112/113 | 15.9 | 16.1 | +0.1 |
| Flint v1.1 UD-IQ1_M | 13 | 112/113 | 11.5 | 11.6 | +0.1 |

## Terminal-Bench

`scripts/build_tb_json.py` prints every score that differs from the old rule, with the errors behind it:

    python3 scripts/build_tb_json.py tb21 /tmp/tb21.json --no-jobs
    python3 scripts/build_tb_json.py tb41 /tmp/tb41.json --no-jobs

At the coverage floor a score rises by at most a factor of 88/85 on TB 2.1 and 50/48 on TB 4.1. For example,
Qwen4 UD-Q4_K_XL on TB 4.1, logged at 10.0 with 48/50 graded after two sandbox deaths, becomes 10.4.
