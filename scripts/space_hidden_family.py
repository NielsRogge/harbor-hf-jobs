#!/usr/bin/env python3
"""Picking a model in a chart's run menu shows all of its hidden quants, on the Local LLM Leaderboard Space's index.html.

User, 2026-12-31: "it doesn't seem like it's possible to see all hidden quants of a given model family". With "Show hidden
quants" on, the index scatters start with every hidden run unticked, and the bar charts with those scoring below their lowest
shown run, so a Model chip listed a family's hidden quants without drawing them. Now, with the toggle on, picking a Model chip
ticks every hidden run of that family (in either order: chip first or toggle first). Runs can still be unticked one by one;
dropping the chip puts the runs it ticked back to unticked. Nothing changes while the toggle is off or no model is picked, and
hidden runs stay muted, unranked and off the frontiers. A run with no figure for a chart is still not drawn there.

A patch at anchors of the current page, after space_hidden_in_menu.py; a page that already has it is left unchanged.

    python3 scripts/space_hidden_family.py IN.html OUT.html
"""
import sys

MARK = "hidden-family-1231"
EDITS = (
    ("  document.addEventListener('ds-hidden', () => Object.entries(dsPick).forEach(([n, st]) => {\n",
     """  // hidden-family-1231: with hidden runs shown, a picked Model chip ticks all of that family's hidden runs (st.famOn: base model
  // -> the runs it ticked, unticked again when the chip is dropped).
  const famHidden = (n, st) => {
    const on = st.famOn || (st.famOn = new Map());
    [...on].forEach(([m, runs]) => { if (!window.dsShowHidden || !st.model.has(m)) { runs.forEach((x) => st.off.add(x)); on.delete(m); } });
    const d = dash.data(DS_SRC[n] || 'results');
    if (!window.dsShowHidden || d.status !== 'ok') return;
    st.model.forEach((m) => {
      if (on.has(m)) return;
      const runs = d.data.filter((r) => r._hid && r.base_model === m && st.off.has(r.model)).map((r) => r.model);
      runs.forEach((x) => st.off.delete(x)); on.set(m, runs);
    });
  };
  document.addEventListener('ds-hidden', () => Object.entries(dsPick).forEach(([n, st]) => {
"""),
    ("    (st.hidOff || []).forEach((m) => st.off.delete(m)); st.hidOff = [];\n",
     "    if (st.famOn) st.famOn.clear();\n    (st.hidOff || []).forEach((m) => st.off.delete(m)); st.hidOff = [];\n"),
    ("    st.hidOff = hidRows.map((r) => r.model).filter((m) => st.off.has(m) && !before.has(m));\n",
     "    st.hidOff = hidRows.map((r) => r.model).filter((m) => st.off.has(m) && !before.has(m));\n    famHidden(n, st);\n"),
    ("          else st[key].has(v) ? st[key].delete(v) : st[key].add(v);\n",
     "          else st[key].has(v) ? st[key].delete(v) : st[key].add(v);\n          if (key === 'model') famHidden(n, st);\n"),
    ("bReset.addEventListener('click', () => { st.off = defaultOff(n, all);",
     "bReset.addEventListener('click', () => { if (st.famOn) st.famOn.clear(); st.off = defaultOff(n, all);"),
    ("'Tied or worse than a smaller quant, lower effort, pruned or dropped');",
     "'Tied or worse than a smaller quant, lower effort, pruned or dropped. Pick a model above to see all of its hidden quants.');"),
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
