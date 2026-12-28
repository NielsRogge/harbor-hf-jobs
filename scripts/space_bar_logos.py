"""Bar charts of the Space: the model maker's logo on every row, and a "Model maker | Quant org" switch.

Model maker (default): bars and logos follow the base model's maker (all NemoChonk rows get Mistral's orange and logo).
Quant org: bars and logos follow the org that published the weights (Unsloth green, Atomic Chat black, ...).
The switch sits on every per-run bar chart and is page-wide: they all change together. The scatters are untouched.

A patch at anchors of the current index.html (several sessions edit the page):
    python3 scripts/space_bar_logos.py IN.html OUT.html
"""
import sys

MARK = "bar-logos-1228"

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


def patch(s):
    if MARK in s:
        raise SystemExit("already patched")
    for old, new in EDITS:
        if s.count(old) != 1:
            raise SystemExit(f"anchor found {s.count(old)} times; index.html changed shape, update the patch: {old[:90]!r}")
        s = s.replace(old, new)
    return s


if __name__ == "__main__":
    src, out = sys.argv[1:]
    with open(src, encoding="utf-8", newline="") as f:
        html = patch(f.read())
    with open(out, "w", encoding="utf-8", newline="") as f:
        f.write(html)
