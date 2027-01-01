#!/usr/bin/env python3
"""TB 4.1 board: run-to-run whiskers (user 2027-01-01 ~14:45 UTC, "yes, switch to run-to-run intervals for TB 4.1").

scripts/build_tb_json.py now writes tb41_ci_low/high as index v0.3's run-to-run interval (tb41_ci_kind "run") and keeps
the task-sampling interval in tb41_task_ci_low/high. This patches the Space's live index.html and methodology.html at
anchors so their text says so: the TB 4.1 board's subtitle and note, its hover card (both intervals, as the index's), the
main table's TB 4.1 cell title, and the methodology's interval section. Applying it to a page that already has it
changes nothing.

    python3 scripts/space_tb41_run_ci.py patch INDEX.html [METHODOLOGY.html]   # in place
"""
import sys
from pathlib import Path

SUB_OLD = "solved (%) · 1–2 attempts per task (mean over attempts) · Whiskers: 95% interval over the tasks · Higher is better"
SUB_NEW = ("solved (%) · 1–3 attempts per task (mean over attempts) · Whiskers: 95% run-to-run interval "
           "(same tasks; wider with fewer attempts) · Higher is better")

NOTE_OLD = "Whiskers are 95% intervals over the graded tasks. Earlier TB 4.1 runs"
NOTE_NEW = ("Whiskers are 95% run-to-run intervals on these 50 tasks, computed as the index's "
            "(<a href=\"methodology.html#intervals\">how</a>): how far a run's score could move if the same tasks were run again. "
            "They use the run-to-run spread pooled over every TB 4.1 run with two or more complete attempts, so a run with one "
            "attempt has wider whiskers than one with three. The hover card also gives the interval over tasks (task sampling). "
            "Earlier TB 4.1 runs")
NOTE_ATTEMPTS = [
    ("Each run gets two attempts per task: a task's score is the mean over its finished attempts, and the board shows a run "
     "as soon as its first attempt is done (at least 48 of 50 tasks scored), so its score moves as the second attempt lands "
     "(hover a column for how many tasks have both).",
     "Each run gets up to three attempts per task: a task's score is the mean over its finished attempts, and the board shows "
     "a run as soon as its first attempt is done (at least 48 of 50 tasks scored), so its score moves as later attempts land "
     "(a later attempt counts once it too has 48 of 50 scored)."),
]

HOVER_OLD = ("      line(`${b === 'tb21' ? 'Terminal-Bench 2.1' : 'Terminal-Bench 4.1'} score ${f1(d[b + '_score'])}, "
             "95% interval ${f0(d[b + '_ci_low'])}–${f0(d[b + '_ci_high'])}`);")
HOVER_MARK = "// TB 4.1: run-to-run whiskers"
HOVER_NEW = (
    "      if (b === 'tb41' && d.tb41_ci_kind) {   " + HOVER_MARK + " (tb41_ci_*), task sampling in tb41_task_ci_*\n"
    "        const k = (d.tb41_attempt_scores || []).filter((x) => x != null).length;\n"
    "        line(`Terminal-Bench 4.1 score ${f1(d.tb41_score)}` + (k > 1 ? ` (mean of ${k} attempts)` : ' (1 attempt)'));\n"
    "        if (d.tb41_ci_kind === 'run') line(`95% interval, run-to-run (same tasks): ${f1(d.tb41_ci_low)}–${f1(d.tb41_ci_high)}`"
    " + (k > 1 ? '' : ', wider with 1 attempt'));\n"
    "        if (d.tb41_task_ci_low != null) line(`95% interval over tasks (task sampling): ${f1(d.tb41_task_ci_low)}–${f1(d.tb41_task_ci_high)}`);\n"
    "      } else\n" + HOVER_OLD)

CELL_OLD = "`; 95% interval ${f1(r.tb41_tb.tb41_ci_low)} to ${f1(r.tb41_tb.tb41_ci_high)}`"
CELL_NEW = ("`; 95% ${r.tb41_tb.tb41_ci_kind === 'run' ? 'run-to-run ' : ''}interval ${f1(r.tb41_tb.tb41_ci_low)} to "
            "${f1(r.tb41_tb.tb41_ci_high)}`")

METH_OLD = "the benchmark leaderboards show this kind for their first attempt.</p>"
METH_NEW = ("the benchmark leaderboards show this kind for their first attempt, except the Terminal-Bench 4.1 board "
            "(below).</p>\n"
            "    <p><b>Terminal-Bench 4.1 board.</b> Its whiskers are run-to-run 95% intervals too, computed the same way on its own "
            "runs: score ± t × s / √k, with k the run's complete attempts (each with ≥ 48 of 50 tasks graded) and s the "
            "run-to-run standard deviation of its per-attempt scores, pooled over every Terminal-Bench 4.1 run with two or more "
            "complete attempts (tb41.json's <code>meta</code>, “run-to-run sd”). A run with one attempt uses the same s with "
            "k = 1, so its whiskers are wider. The hover card also gives its interval over tasks (tb41.json's "
            "<code>tb41_task_ci_low</code>/<code>_high</code>).</p>")


def sub1(s: str, old: str, new: str, what: str, done: str) -> str:
    """Replace the one occurrence of `old`; unchanged if `done` (a piece of the new text) is already there."""
    if done in s:
        return s
    if s.count(old) != 1:
        raise SystemExit(f"anchor for {what} found {s.count(old)} times; the page changed shape, update the patch")
    return s.replace(old, new)


def patch_index(s: str) -> str:
    s = sub1(s, SUB_OLD, SUB_NEW, "TB 4.1 subtitle", SUB_NEW)
    s = sub1(s, NOTE_OLD, NOTE_NEW, "TB 4.1 note", "Whiskers are 95% run-to-run intervals on these 50 tasks")
    for old, new in NOTE_ATTEMPTS:
        s = sub1(s, old, new, "TB 4.1 note attempts", new)
    s = sub1(s, HOVER_OLD, HOVER_NEW, "TB hover card", HOVER_MARK)
    s = sub1(s, CELL_OLD, CELL_NEW, "TB 4.1 table cell title", CELL_NEW)
    return s


def patch_methodology(s: str) -> str:
    return sub1(s, METH_OLD, METH_NEW, "methodology intervals", "<b>Terminal-Bench 4.1 board.</b>")


if __name__ == "__main__":
    if len(sys.argv) < 3 or sys.argv[1] != "patch":
        raise SystemExit(__doc__)
    for path, fn in zip(sys.argv[2:4], (patch_index, patch_methodology)):
        p = Path(path)
        old = p.read_text(encoding="utf-8")
        new = fn(old)
        if new != old:
            p.write_text(new, encoding="utf-8")
        print(f"{path}: {'patched' if new != old else 'unchanged'}")
