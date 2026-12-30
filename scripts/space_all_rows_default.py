#!/usr/bin/env python3
"""Every shown row with a score on the Local LLM Leaderboard Space's bar charts by default (no top-30 cutoff).

User, 2026-12-30 ~13:45 UTC (standing policy): "we should always add them to the individual charts once evals are in, and to
the index once all benchmarks that the index requires are in".

Before, each bar chart (the index bar chart, DeepSWE, Terminal-Bench 2.1 and 4.1, AutomationBench, and the DeepSWE time,
cost and token charts) showed only its top 30 runs by default (TOP_N in defaultOff0), so a new row below the cutoff (e.g.
Gemma 4 31B UD-Q4_K_XL on TB 2.1, 40.9) was in the table and the run menu but not in the chart. Now every row that is not
hidden (scripts/build_leaderboard/hidden.py: hidden_rows, behind "Show hidden quants") and has a completed score on the
chart's benchmark is drawn by default; rows with no score yet (in progress) stay off, as before. Since hiding took the clutter
off the boards there are at most ~45 such rows per chart. The harness chip (Pi by default on the results.json charts), the
hidden-quants toggle and the index scatters' Artificial-Analysis-style default set (dsDefaultSet: every run is still drawn
there, the ones outside the set as faint dots) are unchanged. The run menu's reset button reads "Reset to default".

The page is edited by several sessions, so this is a patch at anchors of the current index.html; each anchor must occur
exactly once, and a page that already has the patch is left unchanged.

    python3 scripts/space_all_rows_default.py patch IN.html OUT.html
"""
import sys

MARK = "every shown run with a score, no cutoff (user 2026-12-30"

EDITS = [
    ("  const TOP_N = 30, ALL_BY_DEFAULT = new Set(['tableBody']);   // the table shows every run; the index scatters show their "
     "default set (dsDefaultSet)",
     "  const ALL_BY_DEFAULT = new Set(['tableBody']);   // the table shows every run; the index scatters show their default set "
     "(dsDefaultSet); the bar charts every shown run with a score, no cutoff (user 2026-12-30 ~13:45: \"we should always add "
     "them to the individual charts once evals are in\")"),
    ("    const f = RANK_FIELD[n] || 'pass_rate', hd = HARNESS_DEFAULT(n);\n"
     "    const topOf = (rows) => rows.filter((r) => r[f] != null).sort((a, b) => b[f] - a[f] || a.cost_per_task - b.cost_per_task)"
     ".slice(0, TOP_N).map((r) => r.model);\n"
     "    const top = new Set([...topOf(all), ...(hd.length ? topOf(all.filter((r) => hd.includes(r.harness))) : [])]);   // top 30 "
     "of the default harness, plus the overall top 30 for when the chip is cleared\n"
     "    return new Set(all.filter((r) => !top.has(r.model)).map((r) => r.model));",
     "    const f = RANK_FIELD[n] || 'pass_rate';   // every shown run with a completed score (hidden rows: the toggle; harness: the chips)\n"
     "    return new Set(all.filter((r) => r[f] == null).map((r) => r.model));"),
    ("ALL_BY_DEFAULT.has(n) ? 'Reset to all runs' : `Reset to top ${TOP_N}`);",
     "ALL_BY_DEFAULT.has(n) ? 'Reset to all runs' : 'Reset to default');"),
    ("  DS_SRC.lbAb = 'ab'; RANK_FIELD.lbAb = 'ab_score';   // top-30 default set like the other boards (user, 2026-12-26)",
     "  DS_SRC.lbAb = 'ab'; RANK_FIELD.lbAb = 'ab_score';   // default set like the other boards: every shown row with a score"),
]


# Text made stale by the AutomationBench board reading every attempt-1 suite (build_ab_json.attempt1_suites): Gemma 4 31B
# UD-Q4_K_XL's attempt 1 is now on that board, and it is off the index because it has no DeepSWE score (v0.2 needs DeepSWE and
# TB 2.1). Applied where found (once), independently of MARK.
TEXT_EDITS = [
    ("so it has no DeepSWE score. Not in the index: no AutomationBench run yet.</li>",
     "so it has no DeepSWE score. Not in the index, which needs a DeepSWE score.</li>"),
]


def patch(html: str) -> str:
    for old, new in TEXT_EDITS:
        if html.count(old) == 1:
            html = html.replace(old, new)
    if MARK in html:
        return html
    for old, new in EDITS:
        n = html.count(old)
        if n != 1:
            raise SystemExit(f"anchor found {n} times, expected 1: {old[:100]!r}")
        html = html.replace(old, new)
    if "TOP_N" in html:
        raise SystemExit("TOP_N is still used elsewhere in the page")
    return html


def main(argv: list[str]) -> int:
    if len(argv) != 4 or argv[1] != "patch":
        print(__doc__, file=sys.stderr)
        return 2
    src = open(argv[2], encoding="utf-8").read()
    out = patch(src)
    open(argv[3], "w", encoding="utf-8").write(out)
    print("unchanged (already patched)" if out == src else f"patched -> {argv[3]}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
