#!/usr/bin/env python3
"""Run names under the Local LLM Leaderboard Space's column charts never overlap.

User, 2026-12-30 ~15:05 UTC: "I see much overlapping text at the bottom of those charts, can you fix that?" Since every shown
row with a score is drawn (scripts/space_all_rows_default.py, no top-30 cutoff) the column charts hold up to ~45 columns, and
their rotated names ran into each other: the leaderboards (DeepSWE, Terminal-Bench 2.1 and 4.1, AutomationBench columns) drew
each name on two lines at 45° on a 26 px pitch, which needs ~38 px; the index's Columns view and the token chart squeezed the
columns into the card with one line at 45/65° and 40°.

Now (dsColFit):
- each name is one line: "Model Quant" then the muted, smaller "(engine, effort)" on the same baseline (dsName1), so no
  information moves to the hover card and a column needs only one line's height of clearance;
- the columns' pitch is at least the name's measured height (+3 px) over sin(angle), so neighbouring names cannot touch;
- the angle is the shallowest of 45/50/55/60/65/70° at which all columns, and the room the first names reach to the left, fit
  in the card; when none does, 70° and the plot is wider than the card: it scrolls sideways inside the card (dsColScroll), the
  index chart's y-axis labels staying in place (.ds-sticky-y), and "Download image" draws the full width (the SVG keeps its
  width; the held axis is put back at the left in the copy);
- the token chart's totals above the columns are drawn at 13 px, else 11 px, only where the widest fits the pitch (the hover
  card always has them).
Font sizes stay at 13 px (names) and 11 px (the muted part). Phones are unchanged: the leaderboards and token chart draw names
above bars there (dsStackBars) and the index columns are drawn at desktop width and scaled down.

The page is edited by several sessions, so this is a patch at anchors of the current index.html; each anchor must occur
exactly once, and a page that already has the patch is left unchanged.

    python3 scripts/space_chart_labels.py patch IN.html OUT.html
"""
import sys

MARK = "label-fit-1230"

HELPERS = r"""  // label-fit-1230: a run's name on one line, "Model Quant" then the muted "(engine, effort)" on the same baseline. Returns its width.
  window.dsName1 = (text, model) => {
    const i = model.lastIndexOf(' (');
    const [a, b] = i > 0 ? [model.slice(0, i), model.slice(i + 1)] : [model, ''];
    text.text(null).attr('dy', '0.35em');
    text.append('tspan').text(a);
    if (b) text.append('tspan').style('fill', 'var(--cds-text-secondary)').style('font-size', '11px').text(' ' + b);
    return text.node().getComputedTextLength();
  };
  // Column charts' names, rotated under their columns, must not touch: the pitch is at least the name's height (+3 px) over
  // sin(angle). The angle is the shallowest of 45..70° at which the columns, and the room the first names reach to the left of
  // the plot, fit in Wbox; if none does, 70° and a plot wider than Wbox (dsColScroll). nws: each name's width, lineH: the
  // tallest name's height, maxStep: widest pitch, minLeft: least left margin. Returns {ang, sin, cos, step, left, W}.
  window.dsColFit = (nws, Wbox, lineH, maxStep, minLeft = 12) => {
    const n = Math.max(1, nws.length);
    const fit = (ang) => {
      const sin = Math.sin(Math.PI * ang / 180), cos = Math.cos(Math.PI * ang / 180), minStep = Math.ceil((lineH + 3) / sin);
      const stepOf = (left) => Math.min(Math.max((Wbox - left - 8) / n, minStep), maxStep);
      let left = minLeft;
      for (let k = 0; k < 6; k++) left = Math.max(minLeft, d3.max(nws, (w, i) => w * cos + 10 - (i + 0.5) * stepOf(left)) || 0);   // a name reaches left of its column by width × cos
      const step = stepOf(left);
      return {ang, sin, cos, step, left, W: Math.max(Wbox, Math.ceil(left + n * step + 8))};
    };
    for (const a of [45, 50, 55, 60, 65]) { const f = fit(a); if (f.W <= Wbox) return f; }
    return fit(70);
  };
  // A column plot wider than its card scrolls sideways inside it; groups of class ds-sticky-y (an axis) stay at the left.
  window.dsColScroll = (el, svg, W, Wbox, scaled) => {
    const on = W > Wbox + 0.5 && !scaled;
    el.classList.toggle('ds-colscroll', on);
    if (!on) return;
    svg.style('width', W + 'px').style('max-width', 'none');
    if (!el.dsStickyBound) {
      el.dsStickyBound = true;
      el.addEventListener('scroll', () => el.querySelectorAll('.ds-sticky-y').forEach((g) => g.setAttribute('transform', `translate(${el.scrollLeft},0)`)), {passive: true});
    }
    el.scrollLeft = 0;
  };
"""

NEW_LOOP = '    for (const a of [45, 50, 55, 60, 65]) { const f = fit(a); if (f.W <= Wbox) return f; }\n    return fit(70);\n'

EDITS = [
    # Helpers, next to dsName2.
    ("  // Run names in two lines: \"Model Quant\" over a muted \"(engine, effort)\". Returns the wider line's width.\n"
     "  window.dsName2 = (text, model) => {\n",
     HELPERS +
     "  // Run names in two lines: \"Model Quant\" over a muted \"(engine, effort)\". Returns the wider line's width.\n"
     "  window.dsName2 = (text, model) => {\n"),
    # CSS: the scrolling column plots.
    ("  .ds-chart.ds-stacked { min-height: 0; }\n",
     "  .ds-chart.ds-stacked { min-height: 0; }\n"
     "  .ds-chart.ds-colscroll { overflow-x: auto; overflow-y: hidden; }   /* label-fit-1230 */\n"),
    # dsCols (the index's Columns view).
    ("const scaled = dsPhone() && !el.closest('.ds-zoom'), W = scaled ? DS_VIRTUAL_W : (el.clientWidth || 460);",
     "const scaled = dsPhone() && !el.closest('.ds-zoom'), Wbox = scaled ? DS_VIRTUAL_W : (el.clientWidth || 460);"),
    ("    const ang = W / rows.length < 30 ? 65 : 45;   // steeper names when columns are narrow, so they don't touch\n"
     "    // Each rotated name reaches left of its column by width × cos(angle): leave room for whichever reaches furthest.\n"
     "    const cos = Math.cos(Math.PI * ang / 180);\n"
     "    const nws = rows.map((r) => { const t = svg.append('text').attr('class', 'ds-name').text(r.model); const w = t.node().getComputedTextLength(); t.remove(); return w; });\n"
     "    let left = 30;\n"
     "    for (let k = 0; k < 4; k++) {   // the margin narrows the columns, which moves the names: settle it\n"
     "      const step = Math.min((W - left) / rows.length, 80);\n"
     "      left = Math.max(30, d3.max(nws, (w, i) => w * cos - i * step - step * 0.39 + 2));\n"
     "    }\n"
     "    const m = {t: 18, b: Math.ceil(d3.max(nws) * Math.sin(Math.PI * ang / 180)) + 18 + 22, l: left, r: 4};   // + 22: the logo row\n"
     "    H = 320 + m.b;   // plot height stays fixed; the name band grows with the longest name\n"
     "    svg.attr('viewBox', `0 0 ${W} ${H}`).attr('height', H);\n"
     "    dsScaleSvg(el, svg, scaled);\n"
     "    const x = d3.scaleBand().domain(rows.map((r) => r.model)).range([m.l, Math.min(W - m.r, m.l + rows.length * 80)]).paddingInner(0.22).paddingOuter(0.05);\n",
     "    // Names at the shallowest angle at which they clear each other (dsColFit); past 70° the plot scrolls, its y-axis held.\n"
     "    let lineH = 0;\n"
     "    const nws = rows.map((r) => { const t = svg.append('text').attr('class', 'ds-name').text(r.model); const w = t.node().getComputedTextLength(); lineH = Math.max(lineH, t.node().getBBox().height); t.remove(); return w; });\n"
     "    const {ang, sin, step, left, W} = dsColFit(nws, Wbox, lineH, 80, 30);\n"
     "    const m = {t: 18, b: Math.ceil(d3.max(nws) * sin) + 18 + 22, l: left, r: 4};   // + 22: the logo row\n"
     "    H = 320 + m.b;   // plot height stays fixed; the name band grows with the longest name\n"
     "    svg.attr('viewBox', `0 0 ${W} ${H}`).attr('height', H);\n"
     "    dsScaleSvg(el, svg, scaled);\n"
     "    dsColScroll(el, svg, W, Wbox, scaled);\n"
     "    const x = d3.scaleBand().domain(rows.map((r) => r.model)).range([m.l, m.l + rows.length * step]).paddingInner(0.22).paddingOuter(0.05);\n"),
    ("    g.selectAll('text.gyl').data(y.ticks(4)).join('text').attr('x', m.l - 6)",
     "    const gyl = g.append('g').attr('class', 'ds-sticky-y');   // stays at the left while the plot scrolls (dsColScroll)\n"
     "    if (W > Wbox && !scaled) gyl.append('rect').attr('x', 0).attr('y', 0).attr('width', m.l - 2).attr('height', H - m.b + 6).style('fill', 'var(--color-panel)');\n"
     "    gyl.selectAll('text.gyl').data(y.ticks(4)).join('text').attr('x', m.l - 6)"),
    ("    col.filter((r) => r.reference).append('title').text((r) => r.note);\n  };\n  // Leaderboard columns",
     "    col.filter((r) => r.reference).append('title').text((r) => r.note);\n    gyl.raise();\n  };\n  // Leaderboard columns"),
    # dsLeaderboard (DeepSWE, Terminal-Bench 2.1 and 4.1, AutomationBench columns).
    ("  // below at 45°, in two lines like the bar charts (model and quant over the muted engine and effort).\n",
     "  // below on one line (model and quant, then the muted engine and effort), at the shallowest angle from 45° at which the\n"
     "  // names clear each other (dsColFit, label-fit-1230); a plot wider than the card scrolls sideways.\n"),
    ("    const ang = 45, cos = Math.cos(Math.PI * ang / 180), sin = Math.sin(Math.PI * ang / 180);\n"
     "    const Wbox = dsVirtualW(el);",
     "    const Wbox = dsVirtualW(el);"),
    ("    // Width of each name's longer line, measured as drawn.\n"
     "    const nws = rows.map((r) => { const t = svg.append('text').attr('class', 'ds-name').attr('x', 0); const w = dsName2(t, short(r.model)); t.remove(); return w; });\n"
     "    const MIN_STEP = 26, MAX_STEP = 64;\n"
     "    // Narrow screens scroll sideways instead of squeezing the columns below MIN_STEP.\n"
     "    let left = 12, W = Wbox;\n"
     "    for (let k = 0; k < 5; k++) {\n"
     "      const step = Math.min(Math.max((W - left - 8) / rows.length, MIN_STEP), MAX_STEP);\n"
     "      W = Math.max(Wbox, left + rows.length * MIN_STEP + 8);\n"
     "      // A rotated name reaches left of its column centre by about width × cos(angle).\n"
     "      left = Math.max(12, d3.max(nws, (w, i) => w * cos + 10 - (i + 0.5) * step));\n"
     "    }\n"
     "    const step = Math.min(Math.max((W - left - 8) / rows.length, MIN_STEP), MAX_STEP);\n",
     "    // Each name's width and height on one line, measured as drawn; the pitch and angle keep them apart (dsColFit).\n"
     "    let lineH = 0;\n"
     "    const nws = rows.map((r) => { const t = svg.append('text').attr('class', 'ds-name').attr('x', 0); const w = dsName1(t, short(r.model)); lineH = Math.max(lineH, t.node().getBBox().height); t.remove(); return w; });\n"
     "    const {ang, sin, cos, step, left, W} = dsColFit(nws, Wbox, lineH, 64);\n"),
    (".attr('transform', `translate(${bw / 2 + 4},${ny}) rotate(-${ang})`).each(function (r) { dsName2(d3.select(this), short(r.model)); });",
     ".attr('transform', `translate(${bw / 2 + 4},${ny}) rotate(-${ang})`).each(function (r) { dsName1(d3.select(this), short(r.model)); });"),
    # The score inside narrower columns (whole numbers at 11 px fit a 14 px column).
    ("    const fs = bw >= 30 ? 13 : bw >= 18 ? 11 : 0;\n",
     "    const fs = bw >= 30 ? 13 : bw >= 14 ? 11 : 0;   // label-fit-1230: 14, not 18, now that the pitch follows the names\n"),
    ("    const fs = bw >= 30 ? 13 : bw >= 22 ? 11 : 0;\n",
     "    const fs = bw >= 30 ? 13 : bw >= 14 ? 11 : 0;   // label-fit-1230: whole numbers at 11 px fit a 14 px column\n"),
    # Token chart (vertical on wide screens).
    ("      const nws = rows.map((r) => probe.append('text').attr('class', 'ds-name').style('font-size', 'var(--cds-font-size-caption)').text(r.model).node().getComputedTextLength());\n"
     "      probe.remove();\n"
     "      const cos40 = Math.cos(Math.PI * 40 / 180), sin40 = Math.sin(Math.PI * 40 / 180);\n"
     "      let left = 8;\n"
     "      for (let k = 0; k < 4; k++) { const st = Math.min((W - left) / rows.length, 90); left = Math.max(8, d3.max(nws, (w, i) => w * cos40 - i * st - st * 0.36 + 2)); }\n"
     "      const m = {t: 22, b: Math.ceil(d3.max(nws) * sin40) + 18 + 22, l: left, r: 8};   // + 22: the logo row\n"
     "      H = 320 + m.b;\n"
     "      const x = d3.scaleBand().domain(rows.map((r) => r.model)).range([m.l, Math.min(W - m.r, m.l + rows.length * 90)]).paddingInner(0.28).paddingOuter(0.1);\n"
     "      const y = d3.scaleLinear().domain([0, maxV * 1.06]).range([H - m.b, m.t]);\n"
     "      svg = d3.select(el).append('svg').attr('viewBox', `0 0 ${W} ${H}`).attr('height', H).attr('role', 'img').attr('aria-label', 'Output tokens per DeepSWE task per run, answer and reasoning, fewest first');\n",
     "      let lineH = 0;   // names at the shallowest angle at which they clear each other (dsColFit); past 70° the plot scrolls\n"
     "      const nws = rows.map((r) => { const t = probe.append('text').attr('class', 'ds-name').style('font-size', 'var(--cds-font-size-caption)').text(r.model); lineH = Math.max(lineH, t.node().getBBox().height); return t.node().getComputedTextLength(); });\n"
     "      const {ang, sin: sinA, step, left, W: Wc} = dsColFit(nws, W, lineH, 90, 8);\n"
     "      // Totals above the columns: 13 px, else 11 px, only where the widest fits the pitch (the hover card has them).\n"
     "      const totW = (fs) => d3.max(rows, (r) => probe.append('text').attr('class', 'ds-val').style('font-weight', 600).style('font-size', fs + 'px').text(k(r.tot)).node().getComputedTextLength()) || 0;\n"
     "      const totFs = totW(13) <= step - 3 ? 13 : totW(11) <= step - 3 ? 11 : 0;\n"
     "      probe.remove();\n"
     "      const m = {t: 22, b: Math.ceil(d3.max(nws) * sinA) + 18 + 22, l: left, r: 8};   // + 22: the logo row\n"
     "      H = 320 + m.b;\n"
     "      const x = d3.scaleBand().domain(rows.map((r) => r.model)).range([m.l, m.l + rows.length * step]).paddingInner(0.28).paddingOuter(0.1);\n"
     "      const y = d3.scaleLinear().domain([0, maxV * 1.06]).range([H - m.b, m.t]);\n"
     "      svg = d3.select(el).append('svg').attr('viewBox', `0 0 ${Wc} ${H}`).attr('height', H).attr('role', 'img').attr('aria-label', 'Output tokens per DeepSWE task per run, answer and reasoning, fewest first');\n"
     "      dsColScroll(el, svg, Wc, W, false);\n"),
    ("\n      g.selectAll('line.gy').data(y.ticks(4)).join('line').attr('x1', m.l).attr('x2', W - m.r)",
     "\n      g.selectAll('line.gy').data(y.ticks(4)).join('line').attr('x1', m.l).attr('x2', Wc - m.r)"),
    ("      col.append('text').attr('class', 'ds-val').attr('x', bw / 2).attr('y', (r) => y(r.tot) - 6).attr('text-anchor', 'middle').style('font-weight', 600).text((r) => k(r.tot));\n",
     "      if (totFs) col.append('text').attr('class', 'ds-val').attr('x', bw / 2).attr('y', (r) => y(r.tot) - 6).attr('text-anchor', 'middle').style('font-weight', 600).style('font-size', totFs + 'px').text((r) => k(r.tot));\n"),
    ("`translate(${bw / 2 + 4},${H - m.b + 32}) rotate(-40)`)",
     "`translate(${bw / 2 + 4},${H - m.b + 32}) rotate(-${ang})`)"),
    # Download image: the held axis goes back to the left of the full-width copy.
    ("        const clone = svg.cloneNode(true);\n",
     "        const clone = svg.cloneNode(true);\n"
     "        clone.querySelectorAll('.ds-sticky-y').forEach((g) => g.removeAttribute('transform'));   // label-fit-1230: the axis held while scrolling\n"),
]


# A page with the first version of the patch (fallback at 65°: the token chart scrolled by ~25 px on a 1400 px screen) gets the
# 70° step. Applied where found (once), independently of MARK.
UPGRADES = [
    ("    for (const a of [45, 50, 55, 60]) { const f = fit(a); if (f.W <= Wbox) return f; }\n    return fit(65);\n", NEW_LOOP),
]


def patch(html: str) -> str:
    for old, new in UPGRADES:
        if html.count(old) == 1:
            html = html.replace(old, new)
    if MARK in html:
        return html
    for old, new in EDITS:
        n = html.count(old)
        if n != 1:
            raise SystemExit(f"anchor found {n} times, expected 1: {old[:100]!r}")
        html = html.replace(old, new)
    return html


def main(argv: list[str]) -> int:
    if len(argv) != 4 or argv[1] != "patch":
        print(__doc__, file=sys.stderr)
        return 2
    src = open(argv[2], encoding="utf-8").read()
    out = patch(src)
    open(argv[3], "w", encoding="utf-8").write(out)
    print("unchanged (already patched)" if out == src else f"patched -> {argv[3]}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
