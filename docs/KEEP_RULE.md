# Which rows to keep, and which to hide

Standing rules for the Local LLM Leaderboard's rows (user, 2026-12-30). They decide which rows index v0.3 ranks and which
rows the boards show by default. The rows they leave out stay on every board behind the "Show hidden quants" toggle, so
readers can see that a larger quant was not significantly better, and sometimes a lot worse.

## 1. The keep rule (index v0.3; `harbor_hf/keep_rule.py`)

User, ~14:00: "Update the rules of what to keep vs what to hide based on this". Applied to a first batch of seven rows at
~14:52. The module only reports candidates. It never drops a row: dropping is a user decision, or follows this rule for a
batch the user has approved.

1. Group the kept, ranked rows by base model, whoever made the quant and whatever the engine. A fine-tune (Uncensored,
   ThinkingCap, Swift, pi-adapted, ...) is its own group.
2. Compare at each row's ranked effort, on the index and on each benchmark, with the paired task bootstrap of
   `harbor_hf/ties.py`: the 95% interval of the larger row minus the smaller one.
3. A quant is a candidate when a smaller kept quant of its group (weights GB) is tied with it or better on the index, and is
   not significantly worse on any benchmark. Sizes within 5% count as equal; the row with more completed attempts counts as
   the smaller one, then the llama.cpp row.
4. So a larger quant is kept only when it is significantly better than every smaller kept quant of its group.
5. Fine-tunes: a fine-tune's row is a candidate when it is no better than a kept quant of its base model that is no larger
   (within 5%). A fine-tune row smaller than every kept base quant stays, as a memory-frontier point.
6. Never candidates: API rows and the user's exceptions (`EXCEPTIONS` in the module). When the rule would pick one, it is
   reported as flagged and stays kept.

A dropped row goes into `TIED_1228_ROWS` and `TIED_REASON` in `scripts/queue_suites.py`. Its pending specs are stopped
(stop list, then folded into `OFF_KEYS` at the next controller swap). Its evidence is written by

    python -m harbor_hf.keep_rule INDEX.json OUTCOMES.json RESULTS.json \
        --evidence-out scripts/build_leaderboard/keep_evidence.json

(aggregates only: the smaller row, both sizes, the index difference and its interval, and the benchmarks on which it was
significantly worse). The boards render that evidence as the row's hover text, generated, not written by hand. For example:
"Not better than Muse-Glimmer-1.5-30B NVFP4 (vLLM, xhigh) (17.4 GB vs 19.2 GB): index +0.9 points [95% CI -1.6, +3.4];
significantly worse on AutomationBench."

## 2. Hidden rows on the boards (`scripts/build_leaderboard/hidden.py`)

One rule for every board (DeepSWE, TB 2.1, TB 4.1, AutomationBench, index, speed):

- Rows that index v0.3 leaves out (tied, dropped or skipped quants) are hidden at the **filter** level: off by default,
  shown by the toggle. Each has a short label ("tied with a smaller quant", "worse than a smaller quant", "no better than
  its base model", ...) and a reason. Where keep-rule evidence exists, the reason is the generated sentence above, and the
  row carries `hidden_vs`.
- **Lower effort** (user, ~09:50: "we do everything on highest reasoning effort now"): on a board, a row is hidden at the
  filter level when the same quant at a higher reasoning effort has a score on that board. The label is "lower effort
  (ranked at <effort>)". This covers API rows and local rows alike. Where the higher-effort row has no score on a board yet
  (for example while its TB 4.1 runs are going), the lower-effort row stays shown there.
- The **removed** level (never on the page) is only for rows that are wrong, not merely redundant (`REMOVED`, `REMOVED_ON`).
- New rows go on each benchmark's chart once their evals are in, and onto the index once every benchmark the index needs
  is in (PLAN.md, "Publishing rule").
