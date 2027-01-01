#!/usr/bin/env python3
"""Clearer filter rows in the run menus of the Local LLM Leaderboard Space's index.html.

User, 2027-01-01, on the new Dense / MoE row: "I dont see it here. Also, the harness filter is pretty useless since there is only
one harness for now". The row's label "Type" becomes "Dense/MoE", and the Harness row shows only in menus whose runs have more than
one harness: the charts drawn from results.json still have older terminus-2 runs, off by default and reachable only through it.

A patch at anchors of the current page, after space_arch_filter.py; a page that already has it is left unchanged.

    python3 scripts/space_menu_rows.py IN.html OUT.html
"""
import sys

MARK = "menu-rows-0101"
EDITS = (
    ("      ['arch', 'Type', ", "      ['arch', 'Dense/MoE', "),
    ("      ['harness', 'Harness', ['terminus-2', 'Pi'].filter((v) => all.some((r) => r.harness === v))],\n",
     "      ...[['harness', 'Harness', ['terminus-2', 'Pi'].filter((v) => all.some((r) => r.harness === v))]].filter((g) => g[2].length > 1),"
     "  // menu-rows-0101: only where there is a choice\n"),
    ("until you change the Harness chips (Pi or terminus-2) in a chart's runs menu,",
     "until you change the Harness chips (Pi or terminus-2) in a chart's runs menu (shown where a chart has runs of both),"),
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
