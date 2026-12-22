# One-off patch applied to the Space index.html on 2026-12-22 (Space commit 401ccd76): memory chart coloured by base model
# with a Pareto line per base model, "Group by base model" in the All runs table, Model chips from the data.
# Usage: python scripts/space_group_by_base.py index.html
import sys
p=sys.argv[1]; s=open(p).read()
def rep(a,b):
    global s
    assert s.count(a)==1, a[:80]
    s=s.replace(a,b)
# (a) Model chips from the data, in family order
rep("['model', 'Model', ['Qwen4-35B-A3B', 'DeepSeek-V4.1-Flash', 'Qwen3.8-Flash-Next', 'Qwen3.8-27B', 'Inkling 2 Mini', 'Flint v1.1'].filter((v) => all.some((r) => r.base_model === v))],",
    "['model', 'Model', dsBaseModels(all)],\n      ...(n === 'frontierVram' ? [['colorby', 'Colour by', ['Base model', 'Publisher']]] : []),")
# (b) state + single choice + reset
rep("memkind: new Set(['VRAM'])});\n",
    "memkind: new Set(['VRAM']), colorby: new Set(['Base model'])});\n"
    "  // Base models in family order (any not in dsFamilies go last), and one colour each, kept by the model whatever the filters:\n"
    "  // the validated 8-hue categorical palette (dataviz reference), light and dark steps.\n"
    "  window.dsBaseModels = (rows) => [...new Set(rows.map((r) => r.base_model).filter(Boolean))].sort((a, b) => ((window.dsFamilies.indexOf(a) + 1) || 99) - ((window.dsFamilies.indexOf(b) + 1) || 99));\n"
    "  const BASE_PAL = {light: ['#257de0', '#f47230', '#00b894', '#f2a600', '#ee7fac', '#008a17', '#6a4ce2', '#ec4647'], dark: ['#338ced', '#e76624', '#00a888', '#d28e05', '#e24d8b', '#0aac23', '#9887ef', '#eb6263']};\n"
    "  window.dsBaseColor = (b) => { const all = dsBaseModels(dash.data('results').data || []), i = all.indexOf(b); const pal = BASE_PAL[matchMedia('(prefers-color-scheme: dark)').matches ? 'dark' : 'light']; return i < 0 ? '#9CA3AF' : pal[i % pal.length]; };\n")
rep("const SINGLE = {fits: false, memkind: true};", "const SINGLE = {fits: false, memkind: true, colorby: true};")
rep("st.fits.clear(); st.memkind = new Set(['VRAM']); search.value = '';", "st.fits.clear(); st.memkind = new Set(['VRAM']); st.colorby = new Set(['Base model']); search.value = '';")
# (c) frontier: colour by base model, lines joining each base model's local quants
rep("    const tip = dsTip(el);\n    const pts = rows.map((r) => ({r, px: x(r.tok), py: y(r.pass_rate)}));\n    g.selectAll('circle.dot').data(pts).join('circle').attr('class', 'dot').attr('cx', (p) => p.px).attr('cy', (p) => p.py).attr('r', 5.5)\n      .style('fill', (p) => dsIsRef(p.r) ? API_STRIPE : dsColor(p.r.org))",
    "    const tip = dsTip(el);\n    const pts = rows.map((r) => ({r, px: x(r.tok), py: y(r.pass_rate)}));\n"
    "    const byBase = !!o.byBase, dotColor = (r) => dsIsRef(r) ? API_STRIPE : byBase ? dsBaseColor(r.base_model) : dsColor(r.org);\n"
    "    if (byBase) {   // one line per base model: its own Pareto frontier over its local quants\n"
    "      d3.groups(pts.filter((p) => !dsIsRef(p.r) && p.r.base_model), (p) => p.r.base_model).forEach(([b, ps]) => {\n"
    "        const f = []; ps.sort((a, c) => a.px - c.px || c.r.pass_rate - a.r.pass_rate).forEach((p) => { if (!f.length || p.r.pass_rate > f[f.length - 1].r.pass_rate) f.push(p); });   // its own frontier\n"
    "        if (f.length < 2) return;\n"
    "        g.append('path').attr('class', 'ds-baseline').attr('d', d3.line().x((p) => p.px).y((p) => p.py)(f))\n"
    "          .attr('fill', 'none').attr('stroke', dsBaseColor(b)).attr('stroke-width', 2).attr('stroke-opacity', 0.45).attr('stroke-linejoin', 'round');\n"
    "      });\n"
    "    }\n"
    "    if (o.keyEl) o.keyEl.replaceChildren(...(byBase ? dsBaseModels(rows.filter((r) => !dsIsRef(r))).map((b) => { const li = document.createElement('li'), sw = document.createElement('span'); sw.className = 'ds-sw'; sw.style.background = dsBaseColor(b); li.append(sw, document.createTextNode(`${b} (${rows.filter((r) => r.base_model === b && !dsIsRef(r)).length})`)); return li; }) : []));\n"
    "    g.selectAll('circle.dot').data(pts).join('circle').attr('class', 'dot').attr('cx', (p) => p.px).attr('cy', (p) => p.py).attr('r', 5.5)\n      .style('fill', (p) => dotColor(p.r))")
rep("      ticks: [8, 12, 16, 24, 32, 48, 64, 96, 128, 192, 256, 384], fmt: (v) => v + ' GB'});",
    "      ticks: [8, 12, 16, 24, 32, 48, 64, 96, 128, 192, 256, 384], fmt: (v) => v + ' GB',\n"
    "      byBase: pickState('frontierVram').colorby.has('Base model'), keyEl: el.closest('.ds-card').querySelector('.ds-basekey')});")
# memory card text + key
rep("<li><span class=\"ds-line-pareto\"></span>Pareto frontier (local runs)</li>\n    </ul>\n    <div class=\"ds-chart\" data-draw=\"frontierVram\" data-source=\"index\"></div>",
    "<li><span class=\"ds-line-pareto\"></span>Pareto frontier (local runs)</li>\n    </ul>\n"
    "    <ul class=\"ds-legend ds-legend-plain ds-basekey\" aria-label=\"Base models (colour and line)\"></ul>\n"
    "    <div class=\"ds-chart\" data-draw=\"frontierVram\" data-source=\"index\"></div>")
rep("with a high index and little memory. Hover a dot for its run.</p>",
    "with a high index and little memory. Dots are coloured by base model, and a line per base model joins its best quants (each one beats every smaller quant of that model), so you can see what each step down in memory costs for that model; switch to the weights publisher's colours with the Colour by chips in the runs menu. Hover a dot for its run.</p>")
# (d) table grouping toggle
rep("<div class=\"ds-cardhead\"><h2>All runs</h2><div class=\"ds-pick\" data-for=\"tableBody\"></div></div>",
    "<div class=\"ds-cardhead\"><h2>All runs</h2><label class=\"ds-grouptoggle\"><input type=\"checkbox\" id=\"dsGroupBase\"> Group by base model</label><div class=\"ds-pick\" data-for=\"tableBody\"></div></div>")
rep("  dsDraw('tableBody', (tb) => {",
    "  document.getElementById('dsGroupBase').addEventListener('change', () => redrawOne('tableBody'));\n  dsDraw('tableBody', (tb) => {")
rep("    [...d.data].sort((a, b) => {\n      const va = val(a), vb = val(b);",
    "    const grouped = document.getElementById('dsGroupBase').checked, bases = dsBaseModels(d.data), bi = (r) => (bases.indexOf(r.base_model) + 1) || 99;\n"
    "    let lastBase;\n"
    "    [...d.data].sort((a, b) => {\n      if (grouped && bi(a) !== bi(b)) return bi(a) - bi(b);\n      const va = val(a), vb = val(b);")
rep("    }).forEach((r) => {\n      const tr = tb.insertRow();",
    "    }).forEach((r) => {\n"
    "      if (grouped && r.base_model !== lastBase) {   // a header row per base model: its run count and best index\n"
    "        lastBase = r.base_model;\n"
    "        const gr = d.data.filter((x) => x.base_model === lastBase), best = d3.max(gr, (x) => x.index_v1);\n"
    "        const h = tb.insertRow(); h.className = 'ds-grouprow'; const c = h.insertCell(); c.colSpan = 14;\n"
    "        const sw = document.createElement('span'); sw.className = 'ds-sw'; sw.style.background = dsBaseColor(lastBase);\n"
    "        c.append(sw, ' ', Object.assign(document.createElement('b'), {textContent: lastBase || 'Other'}), ` · ${gr.length} run${gr.length > 1 ? 's' : ''}` + (best != null ? ` · best index ${f1(best)}` : ''));\n"
    "      }\n"
    "      const tr = tb.insertRow();")
# css
rep("  .ds-sw { width: 10px; height: 10px; border-radius: 9999px; display: inline-block; }",
    "  .ds-sw { width: 10px; height: 10px; border-radius: 9999px; display: inline-block; }\n"
    "  .ds-basekey:empty { display: none; }\n"
    "  .ds-grouptoggle { display: inline-flex; align-items: center; gap: 6px; font-size: 14px; color: var(--color-fg-muted); margin-left: auto; margin-right: 12px; cursor: pointer; white-space: nowrap; }\n"
    "  .ds-table tr.ds-grouprow td { font-family: var(--font-sans); font-size: 14px; background: var(--page-bg); padding-top: 14px; border-bottom: 1px solid var(--cds-chart-grid); text-align: left; }")
open(p,"w").write(s); print("ok")
