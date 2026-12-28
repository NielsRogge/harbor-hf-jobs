"""Charts of the Space: a page-wide "Model maker | Quant org" switch for their colours and logos.

Model maker (default): bars and logos follow the base model's maker (all NemoChonk rows get Mistral's orange and logo).
Quant org: bars and logos follow the org that published the weights (Unsloth green, Atomic Chat black, ...).
Five steps, each applied if its mark is not on the page yet: the bar charts (EDITS), the Pareto scatters (PARETO_EDITS),
where the switch replaces the "Colour by" chips of the run menus. The second step also hides the status line under the
index chart unless a ranked run's DeepSWE score is not a Pi run. The third (FONT_EDITS) embeds the page's web font in
downloaded chart images, which fell back to a wider font and clipped the longest run names.
The fourth (GROUP_EDITS) groups the All runs table by base model by default.
The fifth (COLUMN_EDITS) gives that table Engine and Effort columns in place of the brackets in its run names.

A patch at anchors of the current index.html (several sessions edit the page):
    python3 scripts/space_bar_logos.py IN.html OUT.html
"""
import base64
import re
import sys
from pathlib import Path

MARK = "bar-logos-1228"
PARETO_MARK = "pareto-switch-1228"
FONT_MARK = "export-fonts-1228"
GROUP_MARK = 'id="dsGroupBase" checked>'
COLUMN_MARK = "effort-engine-cols-1228"

EDITS = [
    # The switch: styled as .ds-seg, under its own class, since the Bars / Columns handlers select every ".ds-seg button" of a card.
    ("  .ds-seg button:focus-visible { outline: 2px solid #3B82F64D; outline-offset: 1px; }\n",
     """  .ds-seg button:focus-visible { outline: 2px solid #3B82F64D; outline-offset: 1px; }
  .ds-byseg { display: inline-flex; gap: 2px; padding: 2px; border: 1px solid var(--color-border-line); border-radius: 9999px; }   /* bar-logos-1228 */
  .ds-byseg button { font: inherit; font-size: var(--cds-font-size-caption); border: 0; background: transparent; color: var(--color-fg-muted); padding: 3px 12px; border-radius: 9999px; cursor: pointer; white-space: nowrap; }
  .ds-byseg button[aria-pressed="true"] { background: var(--color-fg); color: var(--color-panel); font-weight: 600; }
  .ds-byseg button:focus-visible { outline: 2px solid #3B82F64D; outline-offset: 1px; }
"""),
    # Logos on the bars (dsLogo is only used by the bar charts).
    ("    sel.filter((r) => dsLogos[r.org]).append('image').attr('class', 'ds-logo').attr('href', (r) => dsLogos[r.org])\n",
     "    sel.filter((r) => dsLogos[dsBarOrg(r)]).append('image').attr('class', 'ds-logo').attr('href', (r) => dsLogos[dsBarOrg(r)])\n"),
    ("      .append('title').text((r) => 'Weights: ' + (dsOrgName[r.org] || r.org));\n",
     "      .append('title').text((r) => dsBarOrgTitle(r));\n"),
    # Colours.
    ("""  const dsBarFill = (el, r) => (FAMBARS.has(el.dataset.draw) ? (dsIsRef(r) ? 'url(#ds-ref-hatch)' : dsBaseColor(r.base_model)) : dsRunFill(r));
  const dsBarColor = (el, r) => (FAMBARS.has(el.dataset.draw) ? (dsIsRef(r) ? API_GREY : dsBaseColor(r.base_model)) : dsRunColor(r));
""",
     """  // bar-logos-1228: these charts' colours and logos both follow dsBarBy, switched for all of them at once: 'maker' (default), the
  // base model's maker, or 'org', the org that published the weights (Unsloth green, Atomic Chat black).
  let dsBarBy = 'maker';
  const dsBarOrg = (r) => (dsBarBy === 'maker' && dsMakerOf(r.base_model)) || r.org;   // an unknown base model keeps its publisher's logo
  const dsBarOrgTitle = (r) => dsBarBy === 'maker' && dsMakerOf(r.base_model) ? 'Model by ' + dsMakerName(dsMakerOf(r.base_model)) : 'Weights: ' + (dsOrgName[r.org] || r.org);
  const dsByMakerNow = (el) => FAMBARS.has(el.dataset.draw) && dsBarBy === 'maker';
  const dsBarFill = (el, r) => (dsByMakerNow(el) ? (dsIsRef(r) ? 'url(#ds-ref-hatch)' : dsBaseColor(r.base_model)) : dsRunFill(r));
  const dsBarColor = (el, r) => (dsByMakerNow(el) ? (dsIsRef(r) ? API_GREY : dsBaseColor(r.base_model)) : dsRunColor(r));
"""),
    # Colour key above each chart.
    ("  // base models side by side (most bars first); the API chip when an API run is drawn. Logos still show the publisher.\n",
     "  // base models side by side (most bars first); the API chip when an API run is drawn. By quant org: one chip per publisher.\n"),
    ("ul.className = 'ds-legend ds-legend-plain ds-basekey ds-famkey'; ul.setAttribute('aria-label', \"Colours: base model, in its maker's colour\");\n",
     "ul.className = 'ds-legend ds-legend-plain ds-basekey ds-famkey';\n"),
    ("    const seen = new Set(), drawn = [];\n    el.querySelectorAll('svg path')",
     "    ul.setAttribute('aria-label', dsBarBy === 'maker' ? \"Colours: base model, in its maker's colour\" : 'Colours: weights publisher');\n"
     "    const seen = new Set(), drawn = [];\n    el.querySelectorAll('svg path')"),
    ("    const chip = (bg, text, title, ref) => {\n", "    const chip = (bg, text, title, ref, org) => {\n"),
    ("t.textContent = text; li.title = title; li.append(sw, t); return li;\n",
     "t.textContent = text; li.title = title; li.append(sw, ...(dsLogos[org] ? [dsLogoImg({org}, 16)] : []), t); return li;\n"),
    ("""lk.textContent = "Colour = base model's maker";\n""",
     """lk.textContent = dsBarBy === 'maker' ? "Colour = base model's maker" : 'Colour = weights';
    const orgChips = () => d3.groups(local, (r) => r.org).sort((a, b) => b[1].length - a[1].length || a[0].localeCompare(b[0])).map(([o, rs]) =>
      chip(dsColor(o), `${dsOrgName[o] || o} · ${rs.length}`, `${rs.length} run${rs.length === 1 ? '' : 's'} in this chart with weights published by ${dsOrgName[o] || o}`, null, o));
"""),
    ("    ul.replaceChildren(...(drawn.length ? [lk] : []), ...groups.map(([b, rs]) => {\n",
     "    ul.replaceChildren(...(drawn.length ? [lk] : []), ...(dsBarBy === 'org' ? orgChips() : groups.map(([b, rs]) => {\n"),
    ("(o ? `, in the colour of its maker ${dsMakerName(o)} on the Pareto charts` : ''));\n    }), ...(nApi",
     "(o ? `, in the colour of its maker ${dsMakerName(o)} on the Pareto charts` : ''), null, o);\n    })), ...(nApi"),
    # Run menus of the bar charts: swatch and logo as on the bars.
    ("      const sw = mk('span', 'ds-sw'); sw.style.background = FAMBARS.has(n) ? (dsIsRef(r) ? API_GREY : dsBaseColor(r.base_model)) : dsColor(r.org);\n",
     """      const sw = mk('span', 'ds-sw'), logo = dsLogoImg(r, 16);
      const paint = () => {
        if (!FAMBARS.has(n)) { sw.style.background = dsColor(r.org); return; }
        sw.style.background = dsIsRef(r) ? API_GREY : dsBarBy === 'maker' ? dsBaseColor(r.base_model) : dsColor(r.org);
        logo.src = dsLogos[dsBarOrg(r)] || ''; logo.title = dsBarOrgTitle(r);
      };
      paint();
"""),
    ("      lab.append(cb, sw, dsLogoImg(r, 16), name); li.appendChild(lab); list.appendChild(li);\n      return {r, li, cb};\n    });\n",
     "      lab.append(cb, sw, logo, name); li.appendChild(lab); list.appendChild(li);\n      return {r, li, cb, paint};\n    });\n"
     "    dsPickPaint.set(n, () => items.forEach((it) => it.paint()));\n"),
    ("  const buildPicker = (host, all) => {\n",
     """  // bar-logos-1228: the "Model maker | Quant org" switch, on every per-run bar chart; one setting for all of them.
  const dsPickPaint = new Map();   // chart -> repaints its run menu's swatches and logos
  const setBarBy = (v) => {
    if (v === dsBarBy) return;
    dsBarBy = v;
    document.querySelectorAll('.ds-byseg button').forEach((b) => b.setAttribute('aria-pressed', String(b.dataset.by === v)));
    FAMBARS.forEach((n) => { redrawOne(n); if (dsPickPaint.has(n)) dsPickPaint.get(n)(); });
  };
  document.querySelectorAll('.ds-pick').forEach((host) => {
    if (!FAMBARS.has(host.dataset.for)) return;
    const seg = mk('div', 'ds-byseg'); seg.setAttribute('role', 'group'); seg.setAttribute('aria-label', 'Bar colours and logos, on every bar chart');
    [['maker', 'Model maker', 'Colours and logos: who made the base model (all bar charts)'], ['org', 'Quant org', 'Colours and logos: who published the weights (all bar charts)']].forEach(([v, text, title]) => {
      const b = mk('button', null, text); b.type = 'button'; b.dataset.by = v; b.title = title; b.setAttribute('aria-pressed', String(v === dsBarBy));
      b.addEventListener('click', () => {
        const y = b.getBoundingClientRect().top;
        setBarBy(v);
        window.scrollBy({top: b.getBoundingClientRect().top - y, behavior: 'instant'});   // keys above may have changed height: keep the switch under the pointer
      });
      seg.appendChild(b);
    });
    host.before(seg);
  });

  const buildPicker = (host, all) => {
"""),
    ("  // the score inside the column, 95% whiskers on top, the weights publisher's logo under it and the run name\n",
     "  // the score inside the column, 95% whiskers on top, the logo (dsBarOrg) under it and the run name\n"),
]


OLD_COLOUR_TEXT = "is in the colour of its weights publisher's logo (the key below the chart), and a dashed grey line per base model"
NEW_COLOUR_TEXT = "is in the colour of its base model's maker, or of the org that published its weights (Model maker / Quant org above; key below), and a line per base model"

# (old, new) for one occurrence, (old, new, None) for all of them
PARETO_EDITS = [
    # State: dsBarBy replaces the per-chart "Colour by" chips.
    (", colorby: new Set([COLORBY_DEFAULT(n)])});\n", "});\n"),
    ("  const COLORBY_DEFAULT = (n) => BYBASE.has(n) ? 'Publisher' : 'Base model';   // every index scatter: the publisher's logo colour by default\n", ""),
    ("// index scatters with Colour by chips\n", "// index scatters\n"),
    ("      ...(BYBASE.has(n) ? [['colorby', 'Colour by', ['Base model', 'Publisher']]] : []),\n", ""),
    ("memkind: true, colorby: true};", "memkind: true};"),
    (" st.colorby = new Set([COLORBY_DEFAULT(n)]);", ""),
    ("    byBase: pickState(n).colorby.has('Base model'), keyEl:", "    keyEl:"),
    ("  let dsBarBy = 'maker';\n", "  // pareto-switch-1228: the index scatters (BYBASE) follow it too.\n  let dsBarBy = 'maker';\n"),
    ("const byBase = BYBASE.has(el.dataset.draw) && pickState(el.dataset.draw).colorby.has('Base model'),",
     "const byBase = BYBASE.has(el.dataset.draw) && dsBarBy === 'maker',"),
    # Scatter key: logos by maker too, and a label that says what the colours are.
    ("    if (keyEl) keyEl.replaceChildren(...(byBase ?",
     "    if (keyEl) keyEl.setAttribute('aria-label', byBase ? \"Colours: base model, in its maker's colour\" : 'Weights publishers (colour) and base-model lines');\n"
     "    if (keyEl) keyEl.replaceChildren(...(byBase ?"),
    ("keyLi(swOf(dsBaseColor(b)), `${dsBaseLabel(b)} · ${k}`)",
     "keyLi(swOf(dsBaseColor(b)), ...(dsLogos[dsMakerOf(b)] ? [dsLogoImg({org: dsMakerOf(b)}, 16)] : []), `${dsBaseLabel(b)} · ${k}`)"),
    # Switch and run menus on the scatters.
    ("  // bar-logos-1228: the \"Model maker | Quant org\" switch, on every per-run bar chart; one setting for all of them.\n",
     "  // bar-logos-1228: the \"Model maker | Quant org\" switch, on every bar chart and index scatter; one setting for all of them.\n"
     "  const SWITCHED = new Set([...FAMBARS, ...BYBASE]);\n"),
    ("    FAMBARS.forEach((n) => { redrawOne(n);", "    SWITCHED.forEach((n) => { redrawOne(n);"),
    ("    if (!FAMBARS.has(host.dataset.for)) return;\n", "    if (!SWITCHED.has(host.dataset.for)) return;\n"),
    ("'Bar colours and logos, on every bar chart'", "'Colours and logos, on every chart'"),
    ("who made the base model (all bar charts)", "who made the base model (all charts)"),
    ("who published the weights (all bar charts)", "who published the weights (all charts)"),
    ("        if (!FAMBARS.has(n)) { sw.style.background", "        if (!SWITCHED.has(n)) { sw.style.background"),
    # Text that described the old default.
    ("mk('li', 'ds-lkey', 'Colour = weights'), ...orgs", "mk('li', 'ds-lkey', 'Quant org colours'), ...orgs"),
    (OLD_COLOUR_TEXT, NEW_COLOUR_TEXT, None),
    ("Dots are in the colour of their weights publisher's logo, with a dashed grey line per base model through its best quants.",
     "Dots are in the colour of their base model's maker, or of the org that published their weights (Model maker / Quant org above), with a line per base model through its best quants."),
    ("; colour by base model instead with the Colour by chips in the runs menu", "", None),
    # Status line under the index chart: only while some ranked run's DeepSWE score is not a Pi run.
    ("    host.replaceChildren(document.createTextNode((meta.updated ? `Updated ${meta.updated} · ` : '') + `${d.data.length} runs ranked ·",
     "    host.hidden = !prov.length;\n    if (!prov.length) { host.replaceChildren(); return; }\n"
     "    host.replaceChildren(document.createTextNode((meta.updated ? `Updated ${meta.updated} · ` : '') + `${d.data.length} runs ranked ·"),
    ("their top-effort rerun lands` : '')));\n    if (!prov.length) return;\n", "their top-effort rerun lands` : '')));\n"),
]


FONT_EDITS = [
    ("    const exportCard = async (card, btn) => {\n",
     r"""    // export-fonts-1228: an SVG drawn as an image can't use the page's web fonts, and the fallback font is wider than the one the
    // names were measured in. So the @font-face rules its text needs go into the SVG, with the font files inlined.
    const fontFiles = new Map();
    const getOnce = (url, read) => {
      if (!fontFiles.has(url)) fontFiles.set(url, fetch(url).then((r) => { if (!r.ok) throw new Error(r.status); return read(r); }).catch((e) => { fontFiles.delete(url); throw e; }));
      return fontFiles.get(url);
    };
    const toDataUrl = async (r) => { const b = await r.blob(); return new Promise((res, rej) => { const f = new FileReader(); f.onload = () => res(f.result); f.onerror = rej; f.readAsDataURL(b); }); };
    const fontCss = async (svg) => {
      const link = document.querySelector('link[rel="stylesheet"][href*="fonts.googleapis.com"]');
      if (!link) return '';
      const texts = [...svg.querySelectorAll('text, tspan')].filter((t) => t.textContent.trim()), chars = [...new Set(texts.map((t) => t.textContent).join(''))].map((ch) => ch.codePointAt(0));
      const families = texts.map((t) => getComputedStyle(t).fontFamily).join();
      const rules = ((await getOnce(link.href, (r) => r.text())).match(/@font-face\s*{[^}]*}/g) || []).filter((f) => {
        const fam = /font-family:\s*['"]?([^'";]+)/.exec(f), range = /unicode-range:\s*([^;}]+)/.exec(f);
        return fam && families.includes(fam[1]) && (!range || range[1].split(',').some((u) => { const [a, b] = u.trim().slice(2).split('-').map((h) => parseInt(h, 16)); return chars.some((ch) => ch >= a && ch <= (b || a)); }));
      });
      return (await Promise.all(rules.map(async (f) => { const u = /url\(([^)]+)\)/.exec(f)[1].replace(/['"]/g, ''); return f.replace(/url\([^)]+\)/, `url(${await getOnce(u, toDataUrl)})`); }))).join('\n');
    };
    const exportCard = async (card, btn) => {
"""),
    ("        clone.setAttribute('width', W); clone.setAttribute('height', Hc);\n",
     """        const css = await fontCss(svg).catch(() => '');   // fonts unreachable: the image still downloads, in the fallback font
        if (css) { const st = document.createElementNS('http://www.w3.org/2000/svg', 'style'); st.textContent = css; clone.insertBefore(st, clone.firstChild); }
        clone.setAttribute('width', W); clone.setAttribute('height', Hc);
"""),
]


GROUP_EDITS = [('id="dsGroupBase">', GROUP_MARK)]


COLUMN_EDITS = [
    ('          <th data-field="serving" title=',
     '          <th data-field="engine" title="Inference engine that served the model, or API for runs through a hosted provider">Engine</th>\n'
     '          <th data-field="reasoning_effort" title="Reasoning effort the run asked for. default: none was set, so the model\'s own default applied; provider default: the same, through a hosted provider">Effort</th>\n'
     '          <th data-field="serving" title='),
    ('.ds-table td.ds-hw, .ds-table th[data-field="serving"] {',
     '.ds-table td.ds-hw, .ds-table th[data-field="engine"], .ds-table th[data-field="reasoning_effort"], .ds-table th[data-field="serving"] {'),
    ("  const dsTableSort = {field: 'pass_rate', dir: -1};\n",
     """  const dsTableSort = {field: 'pass_rate', dir: -1};
  // effort-engine-cols-1228: engine and effort have their own columns, so the table's run names drop their "(engine, effort)";
  // only a terminus-2 run still says so, as the table has no harness column. Efforts sort by level, not by name.
  const DS_TEXT_COLS = new Set(['model', 'engine', 'serving']);   // first sorted A to Z
  const DS_EFFORTS = ['default', 'provider default', 'none', 'minimal', 'low', 'medium', 'high', 'xhigh', 'max'];
  const dsEffortRank = (r) => { const i = DS_EFFORTS.indexOf(r.reasoning_effort); return i < 0 ? null : i; };
  const dsTableName = (r) => r.model.replace(/ \\([^()]*\\)$/, '') + (r.harness && r.harness !== 'Pi' ? ` (${r.harness})` : '');
"""),
    ("text = f === 'model' || f === 'serving';", "text = DS_TEXT_COLS.has(f);"),
    ("dsTableSort.dir = f === 'model' || f === 'serving' ? 1 : -1;", "dsTableSort.dir = DS_TEXT_COLS.has(f) ? 1 : -1;"),
    ("val = (r) => field === 'serving' ? dsHardware(r.serving) :", "val = (r) => field === 'serving' ? dsHardware(r.serving) : field === 'reasoning_effort' ? dsEffortRank(r) :"),
    ("c.colSpan = 20;", "c.colSpan = 22;", None),
    ("      [r.model, dsHardware(r.serving), dsCtx(r) == null", "      [dsTableName(r), r.engine || '—', r.reasoning_effort || '—', dsHardware(r.serving), dsCtx(r) == null"),
    # The cells after the two new columns.
    ("tr.cells[11]", "tr.cells[13]", None),
    ("tr.cells[10]", "tr.cells[12]", None),
    ("tr.cells[9]", "tr.cells[11]", None),
    ("tr.cells[8]", "tr.cells[10]", None),
    ("tr.cells[2].title", "tr.cells[4].title"),
    ("tr.cells[1].title = r.serving; tr.cells[1].className = 'ds-hw';", "tr.cells[3].title = r.serving; [1, 2, 3].forEach((i) => { tr.cells[i].className = 'ds-hw'; });"),
    ("a.rel = 'noopener'; a.textContent = r.model; a.title = 'Open '", "a.rel = 'noopener'; a.textContent = dsTableName(r); a.title = 'Open '"),
    # Phone cards: engine and effort on the line under the name.
    ("[cell('serving').textContent, r.engine, r.harness && r.harness !== 'Pi' ? r.harness : '']", "[cell('serving').textContent, r.engine, r.reasoning_effort ? `${r.reasoning_effort} effort` : '']"),
    ("if (f === 'model' || f === 'serving' || RC_KEY", "if (f === 'model' || f === 'engine' || f === 'reasoning_effort' || f === 'serving' || RC_KEY"),
    ("Each row's name says the level it ran at.", "Each run's name in the charts, and the table's Effort column, say the level it ran at."),
]


def apply(s, edits):
    for old, new, *count in edits:
        n = s.count(old)
        if n == 0 or (not count and n != 1):   # count None: every occurrence, at least one
            raise SystemExit(f"anchor found {n} times; index.html changed shape, update the patch: {old[:90]!r}")
        s = s.replace(old, new)
    return s


def flint_logo(s):
    """Recursive SI's mark is white on transparent, invisible on the light page: use the copy on a black tile."""
    png = base64.b64encode((Path(__file__).parent.parent / "viz/logos/RecursiveSI.png").read_bytes()).decode()
    s, n = re.subn(r'("RecursiveSI": "data:image/png;base64,)[^"]+"', lambda m: m[1] + png + '"', s)
    if n != 1:
        raise SystemExit(f"RecursiveSI logo found {n} times")
    return s


def patch(s):
    steps = [e for m, e in ((MARK, EDITS), (PARETO_MARK, PARETO_EDITS), (FONT_MARK, FONT_EDITS), (GROUP_MARK, GROUP_EDITS),
                             (COLUMN_MARK, COLUMN_EDITS)) if m not in s]
    if not steps:
        raise SystemExit("already patched")
    for edits in steps:
        s = apply(s, edits)
    return flint_logo(s)


if __name__ == "__main__":
    src, out = sys.argv[1:]
    with open(src, encoding="utf-8", newline="") as f:
        html = patch(f.read())
    with open(out, "w", encoding="utf-8", newline="") as f:
        f.write(html)
