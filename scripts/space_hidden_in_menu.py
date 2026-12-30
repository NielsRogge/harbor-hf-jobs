#!/usr/bin/env python3
""""Show hidden quants" moves into each chart's run menu on the Local LLM Leaderboard Space's index.html.

User, 2026-12-30 ~16:40 UTC: "Regarding the 'Show hidden quants' toggle, I would prefer to have that within the filter
menu." scripts/space_hidden_filter.py put a "Show hidden quants (N)" checkbox in the header row of the index card, the
DeepSWE, TB 2.1, TB 4.1 and AutomationBench boards and the All runs table. This patch, applied after it:
- removes those header checkboxes (the hidtoggles draw and its CSS);
- puts the same checkbox at the top of the run menu (the "44 of 45 runs" button) of every chart whose runs include hidden
  ones (the boards, the table, the index card and the index scatters), with a one-line grey explanation; it is the same
  state everywhere (dash.setHidden), and the menu stays open, scrolled to the same place, after it is clicked;
- makes the button say "44 of 45 runs + 3 of 76 hidden" while hidden rows are shown, and marks hidden runs in the menu's
  list with a "hidden" badge (their label in its tooltip).
What the toggle reveals (muted marks, labels, hidden_vs in the hover card, never ranked) is unchanged. The menu is HTML
outside the chart's SVG, so "Download image" exports never contain it.

The page is edited by several sessions, so this is a patch at anchors of the current index.html; each anchor must occur
exactly as often as expected, and a page that already has the patch is left unchanged.

    python3 scripts/space_hidden_in_menu.py patch IN.html OUT.html
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import space_hidden_filter as shf  # noqa: E402

MARK = "hidden-in-menu-1230"

OLD_CSS = """  .ds-hidtoggle { display: inline-flex; align-items: center; gap: 6px; font-size: 14px; color: var(--color-fg-muted); cursor: pointer; white-space: nowrap; }
  .ds-hidtoggle[hidden] { display: none; }
"""
CSS = """  /* hidden-in-menu-1230: "Show hidden quants" at the top of each run menu */
  .ds-phid { display: flex; align-items: flex-start; gap: 8px; padding: 2px 2px 8px; border-bottom: 1px solid var(--color-border-line); font-size: 13px; color: var(--color-fg); cursor: pointer; }
  .ds-phid input { margin: 2px 0 0; flex: none; width: 15px; height: 15px; accent-color: var(--color-fg); cursor: pointer; }
  .ds-phid-t { display: flex; flex-direction: column; gap: 1px; min-width: 0; }
  .ds-phid-t b { font-weight: 600; font-variant-numeric: tabular-nums; }
  .ds-phid-t small { font-size: 12px; line-height: 1.35; color: var(--color-fg-muted); }
  .ds-plist .ds-hidbadge { font-size: 10.5px; }
"""

TOGGLE_SPAN = '  <span data-draw="hidtoggles" hidden></span>\n'
HID_TOGGLES = shf.HID_OFF[shf.HID_OFF.index('  // "Show hidden quants (N)": one shared state'):]

HELPERS = """  // hidden-in-menu-1230: "Show hidden quants (N)" at the top of each run menu. One state for every chart (dash.setHidden);
  // N counts the hidden runs that chart would add. Turning it on redraws every chart and rebuilds the menus, so the menu
  // that was clicked is opened again, with its checkbox where it was on the screen.
  const dsMemKeep = (n, rows) => (MEMCHARTS.has(n) ? rows.filter((r) => n === 'frontierOff' ? r.min_offload_vram_gb : Object.values(MEM_KIND).some((f) => r[f]) || dsVllmMem(r)) : rows);   // runs without a memory figure are never drawn (vLLM: its vllm_mem figure, not on the experts-in-RAM chart)
  const dsHidPool = (n) => dsMemKeep(n, dash.hiddenRows(DS_SRC[n] || 'results'));
  let dsPickQuiet = false;   // reopening a menu after the toggle: don't move the focus to its search box (the phone keyboard)
  const dsHidRow = (n) => {
    const k = dsHidPool(n).length;
    if (!k) return null;
    const lab = mk('label', 'ds-phid'), cb = mk('input'), t = mk('span', 'ds-phid-t');
    cb.type = 'checkbox'; cb.checked = !!window.dsShowHidden;
    lab.title = 'Quants hidden by default: tied with or no better than a smaller quant of the same model, a lower reasoning effort, pruned, dropped, or a lossless copy of an official release. Shown muted, never ranked; hover one for why it is hidden. One setting for every chart.';
    t.append(mk('b', null, `Show hidden quants (${k})`), mk('small', null, 'Tied with or worse than a smaller quant, lower effort, pruned or dropped. Shown muted, never ranked.'));
    lab.append(cb, t);
    cb.addEventListener('change', () => {
      const host = lab.closest('.ds-pick'), y = cb.getBoundingClientRect().top;
      dash.setHidden(cb.checked);
      const btn = host && host.querySelector('.ds-pbtn');
      if (!btn) return;
      dsPickQuiet = true; try { btn.click(); } finally { dsPickQuiet = false; }
      const ncb = host.querySelector('.ds-phid input');
      if (ncb) { window.scrollBy({top: ncb.getBoundingClientRect().top - y, behavior: 'instant'}); ncb.focus({preventScroll: true}); }
    });
    return lab;
  };
"""

OLD_MEM = "    if (MEMCHARTS.has(n)) all = all.filter((r) => n === 'frontierOff' ? r.min_offload_vram_gb : Object.values(MEM_KIND).some((f) => r[f]) || dsVllmMem(r));   // runs without a memory figure are never drawn (vLLM: its vllm_mem figure, not on the experts-in-RAM chart)\n"
NEW_MEM = "    all = dsMemKeep(n, all);\n"

OLD_LABEL = """      const shown = all.filter((r) => dsShown(n, r)).length;
      blabel.textContent = `${shown} of ${all.length} runs`;
      btn.classList.toggle('ds-pbtn-on', shown !== all.length);
"""
NEW_LABEL = """      const allB = all.filter((r) => !r._hid), allH = all.filter((r) => r._hid);   // hidden-in-menu-1230: hidden runs counted apart
      const shown = allB.filter((r) => dsShown(n, r)).length, shownH = allH.filter((r) => dsShown(n, r)).length;
      blabel.textContent = `${shown} of ${allB.length} runs` + (allH.length ? ` + ${shownH} of ${allH.length} hidden` : '');
      btn.classList.toggle('ds-pbtn-on', shown !== allB.length || shownH > 0);
"""

EDITS = [
    (OLD_CSS, CSS, 1),
    (TOGGLE_SPAN, "", 1),
    (HID_TOGGLES, "", 1),
    ("      hiddenCount(name) { return (hid[name] || []).length; },\n",
     "      hiddenCount(name) { return (hid[name] || []).length; },\n"
     "      hiddenRows(name) { return hid[name] || []; },\n", 1),
    ("  const buildPicker = (host, all) => {\n", HELPERS + "  const buildPicker = (host, all) => {\n", 1),
    (OLD_MEM, NEW_MEM, 1),
    (OLD_LABEL, NEW_LABEL, 1),
    ("      lab.append(cb, sw, logo, name); li.appendChild(lab); list.appendChild(li);\n",
     "      if (r._hid) { const hb = mk('span', 'ds-hidbadge', 'hidden'); hb.title = 'Hidden by default: ' + r._hid; name.appendChild(hb); }\n"
     "      lab.append(cb, sw, logo, name); li.appendChild(lab); list.appendChild(li);\n", 1),
    ("      search.focus({preventScroll: true});\n", "      if (!dsPickQuiet) search.focus({preventScroll: true});\n", 1),
    ("    panel.append(search, chips, list, foot);\n",
     "    const hrow = dsHidRow(n);\n    panel.append(...(hrow ? [hrow] : []), search, chips, list, foot);\n", 1),
]


def patch(html: str) -> str:
    if MARK in html:
        return html
    if shf.MARK not in html:
        raise SystemExit("apply scripts/space_hidden_filter.py first")
    for old, new, n in EDITS:
        got = html.count(old)
        if got != n:
            raise SystemExit(f"anchor found {got} times, expected {n}: {old[:100]!r}")
        html = html.replace(old, new)
    return html


if __name__ == "__main__":
    if len(sys.argv) != 4 or sys.argv[1] != "patch":
        raise SystemExit(__doc__)
    src = open(sys.argv[2], encoding="utf-8").read()
    open(sys.argv[3], "w", encoding="utf-8").write(patch(src))
