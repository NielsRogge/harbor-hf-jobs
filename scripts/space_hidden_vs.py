#!/usr/bin/env python3
"""Hidden quants say what they were compared against: the Local LLM Leaderboard Space's index.html renders `hidden_vs`.

User, 2026-12-30 ~14:58 UTC: "Regarding the pruning, we could still show them (not by default) with the toggle so that people
know they aren't significantly better and sometimes a lot worse". scripts/build_leaderboard/hidden.py gives a row that index
v0.3 leaves out as a tied or dropped quant a `hidden_vs` field ({key, row, gb, own_gb, diff, ci_low, ci_high, benchmarks,
worse_on}, from harbor_hf.keep_rule's evidence). With this patch the hover card of a revealed hidden row ("Show hidden quants")
and the tooltip of its table badge read, for example, "Hidden by default (tied with a smaller quant): Not better than
Muse-Glimmer-1.5-30B NVFP4 (vLLM, xhigh) (17.4 GB vs 19.2 GB): index +0.9 points [95% CI -1.6, +3.4]; significantly worse on
AutomationBench." (the same words as harbor_hf.keep_rule.sentence). Rows without `hidden_vs` keep their `hidden_reason`.
The default view does not change.

The page is edited by several sessions, so this is a patch at anchors of the current index.html; each anchor must occur
exactly once, and a page that already has the patch is left unchanged.

    python3 scripts/space_hidden_vs.py patch IN.html OUT.html
"""
import sys

MARK = "dsHidWhy"

HELPER = """  // hidden_vs (scripts/build_leaderboard/hidden.py, harbor_hf.keep_rule.sentence): what a hidden quant was compared against
  const dsHidWhy = (d) => {
    const v = d && d.hidden_vs; if (!v) return (d && d.hidden_reason) || '';
    const sg = (x) => (x >= 0 ? '+' : '') + Number(x).toFixed(1), gb = (x) => Number(x).toFixed(1);
    const what = (v.benchmarks || []).length === 3 ? 'index' : (v.benchmarks || []).join(' + ') + ' mean';
    return `${v.ci_high < 0 ? 'Worse than' : 'Not better than'} ${v.row} (${gb(v.gb)} GB vs ${gb(v.own_gb)} GB): ${what} ${sg(v.diff)} points `
      + `[95% CI ${sg(v.ci_low)}, ${sg(v.ci_high)}]` + ((v.worse_on || []).length ? `; significantly worse on ${v.worse_on.join(', ')}` : '') + '.';
  };
"""

EDITS = [
    ("  const dsMuteHidden = (el) =>", HELPER + "  const dsMuteHidden = (el) =>"),
    ("(d.hidden_reason ? `: ${d.hidden_reason}` : '')", "(dsHidWhy(d) ? `: ${dsHidWhy(d)}` : '')"),
    ("hb.title = r.hidden_reason || '';", "hb.title = dsHidWhy(r);"),
]


def patch(html: str) -> str:
    if MARK in html:
        return html
    for old, new in EDITS:
        n = html.count(old)
        if n != 1:
            raise SystemExit(f"anchor found {n} times, expected 1: {old[:80]!r}")
        html = html.replace(old, new)
    return html


def main(argv: list[str]) -> None:
    if len(argv) != 4 or argv[1] != "patch":
        raise SystemExit(__doc__)
    with open(argv[2]) as f:
        html = f.read()
    with open(argv[3], "w") as f:
        f.write(patch(html))


if __name__ == "__main__":
    main(sys.argv)
