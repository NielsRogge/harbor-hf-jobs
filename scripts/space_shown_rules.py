#!/usr/bin/env python3
""""Which models are shown, and why" on the Local LLM Leaderboard Space's methodology.html.

User, 2026-12-30 ~14:52 UTC: "You can add the rules markdown file too, and update the methodology". The section is the
public, plain-words version of docs/LEADERBOARD_RULES.md (sections 2-5, 7 and the attempts): when a run appears on the
charts and in the index, top reasoning effort only, which quants of a model are kept and which are hidden, the "Show hidden
quants" toggle and its labels, removed runs, the 8-bit policy, attempts and run-to-run variation. It names no index version,
so it reads the same under v0.2 and v0.3 (scripts/space_index_v03.py adds one v0.3 sentence to it at go-live).

The page is edited by several sessions, so this is a patch at anchors of the current methodology.html; each anchor must
occur once, and a page that already has the section is left unchanged.

    python3 scripts/space_shown_rules.py patch IN.html OUT.html
"""
from __future__ import annotations

import sys

MARK = '<h2 id="shown">'

TOC = """      <li><a href="#shown">Which models are shown, and why</a>
        <ol>
          <li><a href="#shown-when">When a run appears</a></li>
          <li><a href="#shown-effort">Top reasoning effort</a></li>
          <li><a href="#shown-quants">Which quants are kept</a></li>
          <li><a href="#shown-hidden">Hidden and removed runs</a></li>
          <li><a href="#shown-8bit">8-bit quants</a></li>
          <li><a href="#shown-attempts">Attempts and run-to-run variation</a></li>
        </ol>
      </li>
"""

SECTION = """    <h2 id="shown">Which models are shown, and why</h2>
    <p>We evaluate more runs than the charts show. A model often comes in many quants, from its developer and from community quantizers, and several of them score the same within noise. These rules decide what is drawn by default, what is ranked and what is only available behind the “Show hidden quants” toggle. They are the same on every leaderboard, so a model shows the same quants everywhere.</p>

    <h3 id="shown-when">When a run appears</h3>
    <ul>
      <li><b>On a benchmark's leaderboard and charts</b> as soon as its evaluation there is complete: at least 110 of the 113 DeepSWE tasks graded, 85 of the 88 Terminal-Bench 2.1 tasks, all 300 AutomationBench tasks, or 48 of the 50 Terminal-Bench 4.1 tasks of its first attempt. There is no cutoff: every run that is not hidden is drawn (the bar charts scroll sideways).</li>
      <li><b>In the index</b> once every benchmark the index needs is complete. Until then it has no index score and no rank, but its finished benchmarks are already on their own leaderboards.</li>
    </ul>

    <h3 id="shown-effort">Top reasoning effort</h3>
    <p>Each model is ranked at the highest reasoning effort its developer officially supports, every quant of a model at the same level (<a href="#principles">Principles</a>). A run at a lower level is ranked as provisional only until its top-effort rerun is in; the top-effort run then takes its place, and the lower-level run is hidden on every leaderboard where the top-effort run has a score.</p>

    <h3 id="shown-quants">Which quants are kept</h3>
    <p>Quants of the same weights are compared with each other, whoever made them (the model's developer, Unsloth, community quantizers) and whichever engine serves them:</p>
    <ul>
      <li><b>Smaller wins a tie.</b> If a smaller quant scores the same as a larger one, or better, the smaller one is shown and the larger one is hidden. “The same” means a paired bootstrap over the tasks both runs were graded on cannot tell them apart (the 95% interval of the difference includes zero).</li>
      <li><b>A larger quant is shown only if it is significantly better</b> than the smaller quants that are shown.</li>
      <li><b>Near-equal sizes.</b> Quants within 5% of each other in size count as the same size; we keep the one with more attempts, then the llama.cpp one, then the developer's official release.</li>
      <li><b>Fine-tunes</b> are compared with their own quants, and a fine-tune is hidden when it does no better than a quant of its base model of the same size or smaller.</li>
      <li><b>Copies.</b> A quant that is a lossless copy of the developer's own release is hidden in favour of the release.</li>
      <li><b>Always shown:</b> each API model at its highest reasoning effort (a reference for the full-precision model; its runs at a lower effort are hidden like any other) and runs we added at a specific request.</li>
    </ul>
    <p>Hiding a run is a decision we take by hand, checked against these rules; the scores of hidden runs are never changed or deleted.</p>

    <h3 id="shown-hidden">Hidden and removed runs</h3>
    <ul>
      <li><b>Hidden runs</b> are left out of every chart and table by default. The “Show hidden quants” toggle on the index card, on each leaderboard and on the table of all runs brings them back, muted, with a short label (for example “tied with a smaller quant”, “worse than a smaller quant”, “lower effort”, “8-bit not better than 4-bit”) and the full reason in the hover card, including the comparison behind the decision where there is one. They never get an index rank and are never part of a Pareto frontier or a model's line.</li>
      <li><b>Removed runs</b> are not shown at all, not even with the toggle: for example a model whose runs scored very low and whose licence allows evaluation only, and a lower-effort run superseded by the same quant at its top effort. A run can also be removed from one view only, such as the index, while it has no complete score for one of the index's benchmarks.</li>
      <li>Every hidden or removed run keeps its data: the JSON files on this Space list them under <code>hidden_rows</code>, with <code>hidden_level</code> (“filter” or “removed”) and <code>hidden_reason</code>.</li>
    </ul>

    <h3 id="shown-8bit">8-bit quants</h3>
    <p>No 8-bit quant (GGUF Q8_0 and Q8_K_XL, FP8, INT8) we tested beat its own model's 4-bit-or-smaller quant meaningfully, so since 2026-12-29 we add no new 8-bit quants. The 8-bit runs made before then keep their scores and stay on the leaderboards unless another rule hides them. A fine-tune whose only run is 8-bit keeps it. API rows are not affected.</p>

    <h3 id="shown-attempts">Attempts and run-to-run variation</h3>
    <p>An agent run is not deterministic: the same model on the same tasks scores a few points differently from one attempt to the next (typically about 3 points on DeepSWE or Terminal-Bench 2.1). That is why runs get up to three attempts per benchmark, the top 30 of the index first, and a task's score is its mean over the attempts that graded it. The benchmark leaderboards show the first attempt; the index uses every complete attempt. Runs a few points apart can still be tied: the paired bootstrap on the main page (“Which gaps are real?”) says which differences are significant.</p>

"""

EDITS = [
    ('      <li><a href="#serving">Models, serving and hardware</a></li>\n', TOC + '      <li><a href="#serving">Models, serving and hardware</a></li>\n'),
    ('    <h2 id="serving">Models, serving and hardware</h2>\n', SECTION + '    <h2 id="serving">Models, serving and hardware</h2>\n'),
]


def patch(html: str) -> str:
    """methodology.html with the section and its table-of-contents entry; unchanged if it has them already."""
    if MARK in html:
        return html
    for i, (old, new) in enumerate(EDITS, 1):
        n = html.count(old)
        if n != 1:
            raise SystemExit(f"methodology.html: edit {i} expects its anchor once, found {n}: {old[:90]!r}")
        html = html.replace(old, new)
    return html


def main(argv: list[str]) -> int:
    if len(argv) == 3 and argv[0] == "patch":
        with open(argv[1], encoding="utf-8") as f:
            out = patch(f.read())
        with open(argv[2], "w", encoding="utf-8") as f:
            f.write(out)
        print(f"{argv[2]}: shown-rules section {'present' if MARK in out else 'missing'}")
        return 0
    print(__doc__, file=sys.stderr)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
