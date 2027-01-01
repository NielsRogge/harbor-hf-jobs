#!/usr/bin/env python3
"""API runs start unticked in every run menu of the Local LLM Leaderboard Space's index.html.

User, 2027-01-01: "Can you also toggle off API runs by default in the filters?" The board is about local models, and API runs are
only reference points. They stay in every menu's list and are unticked in all charts and the table: like any other unticked run
they leave the bar charts and the table, and are faint dots on the index scatters. Ranks don't change, so the table can skip one.

Picking the API chip (Engine or Hardware) ticks the API runs, and so does the Model chip of a model with no scored local run in that chart (GLM-5.4);
otherwise those chips would leave a chart empty. Dropping the chip unticks the runs it ticked. A Model chip with hidden quants
shown no longer ticks that model's hidden API runs.

A patch at anchors of the current page, after space_menu_rows.py; a page that already has it is left unchanged.

    python3 scripts/space_api_off.py IN.html OUT.html
"""
import sys

MARK = "api-off-0101"
TICK = """  // api-off-0101: API runs start unticked; the API chips, or the Model chip of a model with no scored local run, tick them
  // (st.apiOn: run -> whether the chip ticked it, so that dropping the chip unticks it again).
  const apiTick = (n, st) => {
    const on = st.apiOn || (st.apiOn = new Map()), d = dash.data(DS_SRC[n] || 'results');
    if (d.status !== 'ok') return;
    const all = st.engine.has('API') || st.hardware.has('API'), f = RANK_FIELD[n] || 'pass_rate';
    const scored = (r) => BYBASE.has(n) || ALL_BY_DEFAULT.has(n) || r[f] != null;
    const local = new Set(d.data.filter((r) => !dsIsRef(r) && scored(r)).map((r) => r.base_model));
    const want = new Set(d.data.filter((r) => dsIsRef(r) && scored(r) && (all
      || (st.model.has(r.base_model) && !local.has(r.base_model)))).map((r) => r.model));
    [...on].forEach(([m, mine]) => { if (!want.has(m)) { if (mine) st.off.add(m); on.delete(m); } });
    want.forEach((m) => { if (!on.has(m)) { on.set(m, st.off.has(m)); st.off.delete(m); } });
  };
  const apiUntick = (st) => { if (st.apiOn) { st.apiOn.forEach((mine, m) => { if (mine) st.off.add(m); }); st.apiOn.clear(); } };
"""
EDITS = (
    ("  document.addEventListener('ds-hidden', () => Object.entries(dsPick).forEach(([n, st]) => {\n    if (!st.init) return;\n",
     TICK + "  document.addEventListener('ds-hidden', () => Object.entries(dsPick).forEach(([n, st]) => {\n    if (!st.init) return;\n    apiUntick(st);\n"),
    ("    if (!window.dsShowHidden) return;\n    const d = dash.data(DS_SRC[n] || 'results'); if (d.status !== 'ok') return;\n",
     "    if (!window.dsShowHidden) { apiTick(n, st); return; }\n    const d = dash.data(DS_SRC[n] || 'results'); if (d.status !== 'ok') return;\n"),
    ("    famHidden(n, st);\n  }));\n", "    famHidden(n, st); apiTick(n, st);\n  }));\n"),
    ("d.data.filter((r) => r._hid && r.base_model === m && st.off.has(r.model))",
     "d.data.filter((r) => r._hid && !dsIsRef(r) && r.base_model === m && st.off.has(r.model))"),
    # Hidden API runs stay off when hidden quants are shown.
    ("  const hidOff = (n, shown, off, hidRows) => {\n",
     "  const hidOff = (n, shown, off, hidRows) => {\n    hidRows.forEach((r) => { if (dsIsRef(r)) off.add(r.model); });\n"),
    ("    hidOff(n, all, off, all0.filter((r) => r._hid));\n    return off;\n",
     "    all.forEach((r) => { if (dsIsRef(r)) off.add(r.model); });\n    hidOff(n, all, off, all0.filter((r) => r._hid));\n    return off;\n"),
    # The index scatters' default set: local runs only.
    ("best local run, (3) while there is room, up to API_MAX API runs (reference\n"
     "  // rings: each base model's best one, if it scores in the top half of the local runs, highest first), (4) while there is room,\n",
     "best local run, (3) while there is room,\n"),
    ("  const DEFAULT_CAP = 30, API_MAX = 3, dsDefaultCache", "  const DEFAULT_CAP = 30, dsDefaultCache"),
    ("    const med = d3.median(local, (r) => +r.pass_rate);\n", ""),
    ("    best(ok.filter(dsIsRef)).filter((r) => +r.pass_rate >= med).sort((a, b) => b.pass_rate - a.pass_rate).slice(0, API_MAX)\n"
     "      .forEach((r) => { if (why.size < DEFAULT_CAP) add(r, 'API reference'); });\n", ""),
    ("    const best = d3.groups(all.filter((r) => !dsBroken(r) && dsTokS(r)", "    const best = d3.groups(all.filter((r) => !dsBroken(r) && !dsIsRef(r) && dsTokS(r)"),
    ("          if (key === 'model') famHidden(n, st);\n",
     "          if (key === 'model') famHidden(n, st);\n          if (key === 'model' || key === 'engine' || key === 'hardware') apiTick(n, st);\n"),
    ("BYBASE.has(n) ? 'Reset to default' : ALL_BY_DEFAULT.has(n) ? 'Reset to all runs' : 'Reset to default'", "'Reset to default'"),
    ("    bAll.addEventListener('click', () => { st.off.clear(); changed(); });",
     "    bAll.addEventListener('click', () => { st.off.clear(); if (st.apiOn) st.apiOn.forEach((_, m) => st.apiOn.set(m, false)); changed(); });"),
    ("() => { if (st.famOn) st.famOn.clear(); st.off = defaultOff(n, all);",
     "() => { if (st.famOn) st.famOn.clear(); if (st.apiOn) st.apiOn.clear(); st.off = defaultOff(n, all);"),
    ("      <li>Pi is the default agent harness:",
     "      <li>API runs are reference points and are off by default in every chart and the table. To show them, pick API under Engine or "
     "Hardware in a runs menu, or tick single runs in its list. Ranks count them, so the table can skip a rank.</li>\n"
     "      <li>Pi is the default agent harness:"),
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
