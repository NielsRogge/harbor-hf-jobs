#!/usr/bin/env python3
"""Show hidden quants on the index charts of the Local LLM Leaderboard Space's index.html.

Since index v0.3 went live, "Show hidden quants" added almost nothing to the index charts and the table's Index column: the
page skipped every hidden row that index.json moved from `unranked`, which in v0.3 is every row left out by a decision (tied,
pruned, skipped, dropped, lower effort). scripts/build_index_json.py now gives those rows an index when all three benchmarks
are complete; this patch draws every hidden row with an index, wherever it came from. Rows without one stay off. With an older
index.json the page is unchanged. They stay muted, unranked and off every frontier (docs/LEADERBOARD_RULES.md section 5).
Their status ("left out", "extra") is not "provisional": only `provisional` marks a hidden row as such.

A patch at anchors of the current page, applied after space_hidden_filter.py and space_index_v03.py; a page that already has it
is left unchanged.

    python3 scripts/space_hidden_index.py IN.html OUT.html
"""
import sys

MARK = "hidden-index-1231"
EDITS = (
    ("const irH = keepH(ix).filter((x) => x.hidden_from !== 'unranked')",
     "const irH = keepH(ix).filter((x) => x.index != null)"),
    ("irH.forEach((x) => { if (x.deepswe_row._hid) Object.assign(x.deepswe_row, {index_v1: x.index, "
     "index_status: x.provisional ? 'provisional' : x.status,",
     "/* hidden-index-1231 */ irH.forEach((x) => { if (x.deepswe_row._hid) Object.assign(x.deepswe_row, {index_v1: x.index, "
     "index_status: x.provisional ? 'provisional' : 'official',"),
)


def patch(html: str) -> str:
    if MARK in html:
        return html
    for old, new in EDITS:
        if html.count(old) != 1:
            raise SystemExit(f"anchor found {html.count(old)} times, not once: {old[:90]}")
        html = html.replace(old, new)
    return html


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit(__doc__)
    with open(sys.argv[1], encoding="utf-8", newline="") as f:
        page = f.read()
    with open(sys.argv[2], "w", encoding="utf-8", newline="") as f:
        f.write(patch(page))
