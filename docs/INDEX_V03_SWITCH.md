# Switching the leaderboard to index v0.3

Index v0.3 = (DeepSWE-113 + Terminal-Bench 2.1 + AutomationBench-300) / 3, all with Pi, equal weights. The user decided
on 2026-12-29 (~11:00, "option 2"): no public preview; v0.3 goes live once, as the official version, around 2026-12-31,
**after the user confirms**. Until then the Space stays on v0.2. Nothing in this repository publishes by itself.

What is ready (PR "index v0.3 behind a switch"):

- `scripts/build_index_json.py --version v0.3` (default stays v0.2, byte for byte: `tests/test_index_v03.py`).
  Adds `ab`, `ab_passed`, `ab_ci_low/high`, `ab_attempts`, `ab_attempt_scores`, `ab_attempt_scored`, `ab_runs`,
  `ab_provider` (API rows), `ab_effort`/`ab_key` (a provisional row whose AutomationBench is its top-effort run's),
  `index_v02`; the v0.3 index and interval; rows outside the kept set (queue_suites `PRUNED/TIED/SKIP/DROP_1228_ROWS`)
  or without a complete AutomationBench attempt go to `unranked` with `unranked_reason` (a left-out row with all three
  scores keeps an index there, for the "Show hidden quants" toggle; `scripts/space_hidden_index.py` draws it); meta `version` is `v0.3`.
  `--outcomes` also writes AutomationBench per-task results, and `harbor_hf.ties` then weighs all three benchmarks.
- Intervals (user 2026-12-29 ~21:20, "yes, show run-to-run intervals in v0.3"): in v0.3, `index_ci_low/high` and each
  `<b>_ci_low/high` (b = deepswe, tb21, ab) are **run-to-run** 95% intervals on the fixed task set: per benchmark,
  t x s / sqrt(k), k the row's complete attempts and s the benchmark's pooled within-row sd of `<b>_attempt_scores` (every
  row with >= 2 complete attempts; a row with >= 3 attempts whose variance is above the 95% chi-square bound uses its own
  sd and lists the benchmark in `run_sd_own`), combined as sqrt(a^2 + b^2 + c^2) / 3. The task-sampling intervals stay as
  `index_task_ci_low/high` and `<b>_task_ci_low/high` (AutomationBench like DeepSWE: Wilson for one attempt, else a
  t-interval of the per-task means). Meta: `interval method` = `run-to-run`, `run-to-run sd` = {benchmark: {sd, df,
  rows}}. Every complete attempt is pooled: no flag marks a degraded attempt. `harbor_hf.ties` (paired task bootstrap)
  does not read either interval. Check the printout's pooled sds at go-live (2026-12-29 18:38 data: DeepSWE 3.2, TB 2.1
  2.8 points; index about +/-3.0 with one attempt everywhere, +/-1.7 with three).
- `scripts/space_index_v03.py patch IN OUT`: makes the Space's `index.html` and `methodology.html` read `meta.version`
  from index.json. With a v0.2 index.json they render exactly as today (checked pixel for pixel on 2026-12-29); with v0.3
  they show the v0.3 text. `methodology.html` is rendered by `scripts/space_methodology_v03.py` as one generated v0.3
  document (v0.1 and v0.2 only in its version history); `patch` calls it.

## Go-live steps (only after the user's go)

Work in a scratch directory `$W`, a Python with the repo's dependencies, `PYTHONPATH=.` at the repo root on `main`, and
always `env -u TRACES_REPO`.

1. Check the Space is idle (no other helper mid-swap) and note its HEAD revision `$REV`.
2. Build, at one pinned AutomationBench revision (note it):
   ```bash
   env -u TRACES_REPO EFFORT_LABELS=1 python scripts/build_index_json.py $W/index.json --version v0.3 \
       --outcomes $W/outcomes.json            # private: never upload outcomes.json
   python -m harbor_hf.ties $W/index.json $W/outcomes.json $W/ties.json
   ```
   Check the printout: every ranked row has `AB ... (n)`, the left-out rows carry their reason, no unexpected
   `incomplete`. EFFORT_LABELS=1 is required (rows name their effort level; meta carries the version).
3. Patch the pages from the live Space at `$REV`:
   ```bash
   hf download OpenEvals/local-llm-leaderboard index.html methodology.html --repo-type space --revision $REV --local-dir $W/live
   python scripts/space_index_v03.py patch $W/live $W/site
   ```
   If an edit no longer applies (the page changed since 2026-12-29), the script names it: rebase that edit on the new
   page in a PR first. `space_index_v03.py check DIR` says whether a page already has the switch.
4. Render locally before uploading: copy the Space's other files (results.json, tb21.json, tb41.json, ple.json,
   speed.json, automationbench.json, request.html) next to `$W/site/{index,methodology}.html`, `index.json` and
   `ties.json`; serve with `python -m http.server`, then
   ```bash
   NODE_PATH=$(npm root -g) node scripts/verify/page_check.js http://127.0.0.1:PORT/ 'DeepSeek|NemoChonk|Muse'
   python scripts/space_memory_check.py $W/site
   ```
   Also check: no console errors, the index card's whisker caption ("95% interval, run-to-run (same tasks)") and both
   intervals in its hover card, no "v0.2" left in index.html's text, titles, data-foot or SVG text (methodology names
   it only in its version history), the v0.3 badge, and an index hover card shows an AutomationBench line (API rows: "via
   Prime Intellect" / "via Modal").
5. Upload in one commit to `OpenEvals/local-llm-leaderboard`: `index.json`, `ties.json`, `index.html`,
   `methodology.html` (parent `$REV`; retry from step 1 if HEAD moved). Never upload outcomes.json or any
   AutomationBench per-task file.
6. Check the live page with `page_check.js` (default URL) and the `verify` skill; describe the publish in the Space's commit
   message, and update the AutomationBench revision and row count under "Current state" in PLAN.md.

To roll back: upload the previous index.json and ties.json (v0.2). The patched pages need no change: they show v0.2
text again with a v0.2 index.json.

## Notes

- `--version v0.3 --base INDEX.json --ab-local DIR --ab-revision SHA` applies v0.3 to an index.json built as v0.2 (no
  outcomes, so no ties); used to compare with the private preview of 2026-12-29: same 33 ranked rows, index within 0.01
  (AutomationBench is rounded to 0.1 before the mean here, like DeepSWE and TB 2.1; ties in the index get consecutive
  ranks ordered by name, as in v0.2).
- The kept set is read from `scripts/queue_suites.py` at build time: emptying one of the `*_1228_ROWS` tuples brings
  its rows back into the ranking.
