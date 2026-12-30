#!/usr/bin/env python3
"""Hidden quants behind a toggle on the Local LLM Leaderboard Space's index.html; the PLE board off the page.

User, 2026-12-30 ~09:50 UTC: "hide the PLE leaderboard (we won't be including it in the index anyway)" and "of the
remaining hidden, I feel like it would still be useful for people to be able to filter them (although they shouldn't be
shown by default in the charts)". scripts/build_leaderboard/hidden.py puts every hidden row in its file's hidden_rows with
hidden_level "filter" or "removed". This patch:
- loads the "filter" rows of results.json, tb21.json, tb41.json, automationbench.json, index.json and speed.json as datasets
  of their own, linked only to other hidden rows, so the default view (tables, charts, frontiers, index ranks) is unchanged;
  "removed" rows are never read;
- adds "Show hidden quants (N)" to the index card, the DeepSWE, TB 2.1, TB 4.1 and AutomationBench boards and the All runs
  table, one state shared by all of them (dash.setHidden); revealed rows are muted marks (bars, columns, faint dots on the
  index scatters) with "Hidden by default (<label>): <reason>" in their hover card, and in the table a muted row with a
  "hidden: <label>" badge; they never get an index rank, never join a Pareto frontier or a base-model line, and the bar
  charts add only those that score at least as high as the lowest run they already show (the run menu can add the rest);
- removes the PLE board and its chart (ple.json stays on the Space, and the table's PLE column stays).

The header checkboxes moved into each chart's run menu (user ~16:40 UTC): apply scripts/space_hidden_in_menu.py after this
patch; a fresh build runs both, in that order.

The page is edited by several sessions, so this is a patch at anchors of the current index.html; each anchor must occur
exactly as often as expected, and a page that already has the patch is left unchanged.

    python3 scripts/space_hidden_filter.py patch IN.html OUT.html
"""
import sys

MARK = "dsShowHidden"

PLE_SECTION = """  <section class="ds-card ds-lb" id="ple-leaderboard" data-embeddable data-foot="Local LLM Leaderboard · PLE, 29 dev tasks, not in the index · huggingface.co/spaces/OpenEvals/local-llm-leaderboard">
    <div class="ds-cardhead"><h2>PLE Leaderboard<span class="ds-scope-tag" title="Not part of the Intelligence index">not in the index</span></h2><div class="ds-pick" data-for="lbPle"></div></div>
    <p class="ds-sub"><a href="https://huggingface.co/datasets/google/physical-engineerings-last-exam" target="_blank" rel="noopener">Physical-Engineering's Last Exam</a>: mean reward over its 29 dev tasks (×100) · 1 attempt per task · Partial credit · Whiskers: 95% interval over the 29 tasks · Higher is better</p>
    <div class="ds-chart" data-draw="lbPle" data-source="results"></div>
  </section>
"""
PLE_DRAW = ("  dsDraw('lbPle', (el) => dsLeaderboard(el, {field: 'ple_score', lo: 'ple_ci_low', hi: 'ple_ci_high', fmt: (v, wide) => "
            "d3.format(wide ? '.1f' : '.0f')(v), label: 'PLE leaderboard: mean reward ×100 per run as columns, highest first'}));\n")

CSS = """  .ds-hidtoggle { display: inline-flex; align-items: center; gap: 6px; font-size: 14px; color: var(--color-fg-muted); cursor: pointer; white-space: nowrap; }
  .ds-hidtoggle[hidden] { display: none; }
  .ds-hidmark { opacity: .35; }
  .ds-table tr.ds-hidrow td { opacity: .6; }
  .ds-rc.ds-hidrow { opacity: .7; }
  .ds-hidbadge { display: inline-block; margin-left: 6px; padding: 0 6px; border-radius: 9999px; font-size: 11px; font-weight: 600; background: var(--cds-chart-grid); color: var(--color-fg-muted); white-space: nowrap; vertical-align: 1px; }
"""

LOAD_HIDDEN = """      // Hidden rows (scripts/build_leaderboard/hidden.py): hidden_level "filter" rows come back, muted, behind the boards'
      // "Show hidden quants" toggle (dash.setHidden); "removed" rows are never read. Hidden rows link only to other hidden rows,
      // so the default view is unchanged, and they never get an index rank.
      const keepH = (f) => (f.hidden_rows || []).filter((x) => x.hidden_level !== 'removed').map((x) => ({...x, _hid: x.hidden_label || 'hidden'}));
      const hRows = keepH(d).map((r) => memInit({...r, ...(byModel.get(r.model) || {})})), RENH = new Map(REN);
      hRows.forEach((r) => { const o = r.model; const n = r.harness === 'Pi' ? o.replace(/, Pi\\)$/, ')') : r.harness === 'terminus-2' ? o.replace(/\\)$/, ', terminus-2)') : o; if (n !== o) { RENH.set(o, n); r.model = n; } });
      const renH = (x) => (x && x.deepswe_model && RENH.has(x.deepswe_model) ? {...x, deepswe_model: RENH.get(x.deepswe_model)} : x);
      hid.results = hRows;
"""

JOIN_HIDDEN = """        const dsH = new Map([...ds, ...hRows.map((r) => [r.model, r])]);
        hid.ab = keepH(abd).map(renH).map((x) => ({...x, pass_rate: x.ab_score ?? undefined, ci_low: x.ab_ci_low ?? undefined,
          ci_high: x.ab_ci_high ?? undefined, deepswe: (x.deepswe_model && dsH.get(x.deepswe_model)) || null}));
        ts.forEach((t, i) => { const k = TB_BOARDS[i];
          hid[k] = keepH(t).map(renH).map((x) => { const b = x.deepswe_model && dsH.get(x.deepswe_model); if (b && b._hid) Object.assign(b, {[k + '_col']: x[k + '_score'], [k + '_tb']: x}); return {...(b || memOf(x)), ...x, deepswe: b || null}; }); });
        const irH = keepH(ix).filter((x) => x.hidden_from !== 'unranked').map(renH).map((x) => { const b = dsH.get(x.deepswe_model); return b ? {...b, ...x, rank: null, deepswe_row: b} : null; }).filter(Boolean);
        irH.forEach((x) => { if (x.deepswe_row._hid) Object.assign(x.deepswe_row, {index_v1: x.index, index_status: x.provisional ? 'provisional' : x.status, effort_top: x.effort_top, index_parts: {deepswe: x.deepswe, tb21: x.tb21, deepswe_attempts: x.deepswe_attempts, tb21_attempts: x.tb21_attempts}}); });
        keepH(sp).map(renH).forEach((x) => { const b = dsH.get(x.deepswe_model); if (b && b._hid) Object.assign(b, {tok_s: x.tok_s, timeout_share: x.timeout_share, speed_row: x}); });
        hid.index = irH.map((x) => ({...x, pass_rate: x.index, ci_low: x.index_ci_low, ci_high: x.index_ci_high}));
"""

HID_OFF = """  // Hidden rows shown by the toggle: on the index scatters faint dots (off in the run menu); on the bar charts those scoring at
  // least as high as the lowest run already shown (the run menu can add the rest); in the table all of them.
  const hidOff = (n, shown, off, hidRows) => {
    if (ALL_BY_DEFAULT.has(n)) return;
    if (BYBASE.has(n)) { hidRows.forEach((r) => off.add(r.model)); return; }
    const f = RANK_FIELD[n] || 'pass_rate', on = shown.filter((r) => !off.has(r.model) && r[f] != null), cut = on.length ? d3.min(on, (r) => +r[f]) : Infinity;
    hidRows.forEach((r) => { if (r[f] == null || +r[f] < cut) off.add(r.model); });
  };
  document.addEventListener('ds-hidden', () => Object.entries(dsPick).forEach(([n, st]) => {
    if (!st.init) return;
    (st.hidOff || []).forEach((m) => st.off.delete(m)); st.hidOff = [];
    if (!window.dsShowHidden) return;
    const d = dash.data(DS_SRC[n] || 'results'); if (d.status !== 'ok') return;
    const before = new Set(st.off), hidRows = d.data.filter((r) => r._hid);
    hidOff(n, d.data.filter((r) => !r._hid), st.off, hidRows);
    st.hidOff = hidRows.map((r) => r.model).filter((m) => st.off.has(m) && !before.has(m));
  }));
  // "Show hidden quants (N)": one shared state, a checkbox before the run menu of each board, the index card and the table.
  const HID_FOR = {scoreChart: 'index', lbDeepswe: 'results', lbTb21: 'tb21', lbTb41: 'tb41', lbAb: 'ab', tableBody: 'results'};
  dash.draw('hidtoggles', () => Object.entries(HID_FOR).forEach(([n, src]) => {
    const host = document.querySelector(`.ds-pick[data-for="${n}"]`); if (!host) return;
    let lab = host.parentNode.querySelector(`.ds-hidtoggle[data-for="${n}"]`);
    if (!lab) {
      lab = document.createElement('label'); lab.className = 'ds-hidtoggle'; lab.dataset.for = n;
      lab.title = 'Quants hidden by default: tied with or no better than a smaller quant of the same model, pruned, dropped, or a lossless copy of an official release. Shown muted, never ranked; hover one for why it is hidden.';
      const cb = document.createElement('input'); cb.type = 'checkbox'; cb.addEventListener('change', () => dash.setHidden(cb.checked));
      lab.append(cb, document.createElement('span')); host.before(lab);
    }
    const k = dash.hiddenCount(src);
    lab.hidden = !k; lab.querySelector('input').checked = !!window.dsShowHidden; lab.querySelector('span').textContent = `Show hidden quants (${k})`;
  }));
"""

MUTE = """  // Hidden rows shown by the toggle: their marks (bars, columns, dots, labels) are muted.
  const dsMuteHidden = (el) => { if (!window.dsShowHidden) return; el.querySelectorAll('svg *').forEach((e) => { const d = e.__data__; if (d && (d._hid || (d.r && d.r._hid)) && !(e.parentElement && e.parentElement.closest('.ds-hidmark'))) e.classList.add('ds-hidmark'); }); };
"""

TIP = """  // Hover card of a hidden row shown by the toggle: why it is hidden.
  const dsTip2 = window.dsTip;
  window.dsTip = (el) => {
    const t = dsTip2(el);
    return {...t, show(ev, d) {
      t.show(ev, d);
      const tip = d && d._hid && [...el.children].find((c) => c.classList.contains('ds-tip'));
      if (!tip) return;
      const n = document.createElement('div'); n.className = 'ds-tip-note'; n.textContent = `Hidden by default (${d._hid})` + (d.hidden_reason ? `: ${d.hidden_reason}` : '');
      tip.insertBefore(n, tip.querySelector('.ds-tip-link'));
      dsTipPlace(el, tip, ev);
    }};
  };
"""

# (old, new, how many times old occurs on the page)
EDITS = [
    (PLE_SECTION, "", 1),
    (PLE_DRAW, "", 1),
    ('  <span data-draw="pickers" data-source="results" hidden></span>\n',
     '  <span data-draw="pickers" data-source="results" hidden></span>\n  <span data-draw="hidtoggles" hidden></span>\n', 1),
    ("  .ds-table tr.ds-grouprow td {", CSS + "  .ds-table tr.ds-grouprow td {", 1),
    ("    const palette = () =>", "    const hid = {}, hidAll = {}; window.dsShowHidden = false;\n    const palette = () =>", 1),
    ("      data(name) {\n", "      data(name, base) {\n", 1),
    ("        if (name === 'results') return {status: 'ok', data: rows};\n"
     "        if (tbRows[name]) return {status: 'ok', data: tbRows[name]};\n"
     "        if (calcs[name]) return {status: 'ok', data: calcs[name].fn(rows)};\n",
     "        // base: without the hidden rows, whatever the toggle says (defaults, frontiers, status lines)\n"
     "        const w = (n, v) => (base || !window.dsShowHidden || !(hid[n] || []).length ? v : (hidAll[n] || (hidAll[n] = v.concat(hid[n]))));\n"
     "        if (name === 'results') return {status: 'ok', data: w('results', rows)};\n"
     "        if (tbRows[name]) return {status: 'ok', data: w(name, tbRows[name])};\n"
     "        if (calcs[name]) return {status: 'ok', data: calcs[name].fn(w('results', rows))};\n", 1),
    ("      calc(name, def) { calcs[name] = def; },\n",
     "      calc(name, def) { calcs[name] = def; },\n"
     "      hiddenCount(name) { return (hid[name] || []).length; },\n"
     "      setHidden(on) { window.dsShowHidden = !!on; Object.keys(hidAll).forEach((k) => delete hidAll[k]); document.dispatchEvent(new CustomEvent('ds-hidden')); redraw(); },\n", 1),
    ("[rows, ...Object.values(tbRows)]", "[rows, ...Object.values(tbRows), ...Object.values(hid)]", 2),
    ("      const ren = (x) => (x && x.deepswe_model && REN.has(x.deepswe_model) ? {...x, deepswe_model: REN.get(x.deepswe_model)} : x);\n",
     "      const ren = (x) => (x && x.deepswe_model && REN.has(x.deepswe_model) ? {...x, deepswe_model: REN.get(x.deepswe_model)} : x);\n" + LOAD_HIDDEN, 1),
    ("        tbRows.index = ir.map(", JOIN_HIDDEN + "        tbRows.index = ir.map(", 1),
    ("  window.dsDefaultSet = () => {\n    const d = dash.data('index');\n",
     "  window.dsDefaultSet = () => {\n    const d = dash.data('index', true);\n", 1),
    ("    if (!ds || n !== 'frontierSpeed') return ds && ds.set;\n",
     "    if (!ds || n !== 'frontierSpeed') return ds && ds.set;\n    all = all.filter((r) => !r._hid);\n", 1),
    ("  const defaultOff = (n, all) => {\n    if (BYBASE.has(n)) {",
     HID_OFF + "  const defaultOff = (n, all0) => {\n    const all = all0.filter((r) => !r._hid), off = defaultOff0(n, all);\n"
     "    hidOff(n, all, off, all0.filter((r) => r._hid));\n    return off;\n  };\n"
     "  const defaultOff0 = (n, all) => {\n    if (BYBASE.has(n)) {", 1),
    ("  window.dsDraw = (name, fn) => { const f = (el) => { const out = fn(el); dsLinkNames(el); dsHalo(el);",
     MUTE + "  window.dsDraw = (name, fn) => { const f = (el) => { const out = fn(el); dsLinkNames(el); dsHalo(el); dsMuteHidden(el);", 1),
    ("  // Under the chart: when the data was built, and the runs without a score yet",
     TIP + "  // Under the chart: when the data was built, and the runs without a score yet", 1),
    ("host = card && card.querySelector('[data-index-status]'), d = dash.data('index');",
     "host = card && card.querySelector('[data-index-status]'), d = dash.data('index', true);", 1),
    ("d = dash.data(b);", "d = dash.data(b, true);", 1),
    ("d = dash.data('ab');", "d = dash.data('ab', true);", 1),
    ("rows.filter((r) => dsHardware(r.serving) !== 'API' && !dsBroken(r)).sort(",
     "rows.filter((r) => !r._hid && dsHardware(r.serving) !== 'API' && !dsBroken(r)).sort(", 1),
    ("d3.groups(pts.filter((p) => !dsIsRef(p.r) && !dsBroken(p.r) && p.r.base_model)",
     "d3.groups(pts.filter((p) => !p.r._hid && !dsIsRef(p.r) && !dsBroken(p.r) && p.r.base_model)", 1),
    ("[...idx.data].sort((a, b) => b.pass_rate - a.pass_rate)", "idx.data.filter((x) => !x._hid).sort((a, b) => b.pass_rate - a.pass_rate)", 1),
    ("best = d3.max(gr, (x) => x.index_v1)", "best = d3.max(gr.filter((x) => !x._hid), (x) => x.index_v1)", 1),
    ("      tr.cells[0].prepend(dsLogoImg(r, 16));\n",
     "      tr.cells[0].prepend(dsLogoImg(r, 16));\n"
     "      if (r._hid) { tr.classList.add('ds-hidrow'); const hb = document.createElement('span'); hb.className = 'ds-hidbadge'; hb.textContent = 'hidden: ' + r._hid; hb.title = r.hidden_reason || ''; tr.cells[0].appendChild(hb); }\n", 1),
    ("const card = el('article', 'ds-rc');", "const card = el('article', 'ds-rc' + (r._hid ? ' ds-hidrow' : ''));", 1),
]


def patch(html: str) -> str:
    if MARK in html:
        return html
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
