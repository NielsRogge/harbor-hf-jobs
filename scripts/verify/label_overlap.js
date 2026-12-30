// Read-only Playwright check that no bar chart's run names overlap (OpenEvals/local-llm-leaderboard).
//   NODE_PATH=$(npm root -g) node scripts/verify/label_overlap.js [BASE_URL] [SHOT_DIR]
// For each bar chart (index columns and bars, DeepSWE, Terminal-Bench 2.1 and 4.1, AutomationBench columns and bars, the
// DeepSWE time, cost and token charts), in desktop light/dark and iPhone 13 light/dark:
//   - each run name's lines (text.ds-name, or its tspans) as oriented boxes in the SVG's own units (rotation included, from
//     getBBox and getCTM), and fail if two names' boxes intersect by more than TOL px, or a name intersects another text of
//     the chart (values, axis labels), or two of those other texts intersect;
//   - fail if a name reaches outside the SVG's viewBox (clipped at the left or bottom edge).
// With SHOT_DIR, every chart card is screenshotted there as <chart>[-<view>]-<config>.png (the chart scrolled to its start).
// Exit 1 on any failure.
const { chromium, devices } = require('playwright');
const TOL = 1;   // px of overlap tolerated (antialiasing, glyph side bearings)
const CHARTS = [['scoreChart', 'bars'], ['scoreChart', 'cols'], ['lbDeepswe'], ['lbTb21'], ['lbTb41'], ['lbAb', 'cols'], ['lbAb', 'bars'],
                ['timeChart'], ['costChart'], ['tokenChart']];
(async () => {
  const base = (process.argv[2] || 'https://openevals-local-llm-leaderboard.static.hf.space/').replace(/\/?$/, '/');
  const shots = process.argv[3];
  const b = await chromium.launch();
  const cfgs = [['desktop-light', {viewport: {width: 1400, height: 900}, colorScheme: 'light'}],
                ['desktop-dark', {viewport: {width: 1400, height: 900}, colorScheme: 'dark'}],
                ['iphone13-light', {...devices['iPhone 13'], colorScheme: 'light'}],
                ['iphone13-dark', {...devices['iPhone 13'], colorScheme: 'dark'}]];
  let fails = 0;
  for (const [cname, opt] of cfgs) {
    const ctx = await b.newContext(opt); const p = await ctx.newPage();
    const errs = []; p.on('pageerror', (e) => errs.push(e.message));
    await p.goto(base + 'index.html?v=' + Date.now(), {waitUntil: 'networkidle'}); await p.waitForTimeout(4000);
    for (const [n, view] of CHARTS) {
      if (view) {   // the card's Bars / Columns switch
        const sw = await p.evaluate(([n, view]) => { const el = document.querySelector(`[data-draw="${n}"]`); const card = el && el.closest('.ds-card');
          const btn = card && card.querySelector(`.ds-seg button[data-view="${view}"]`); if (!btn) return false; btn.click(); return true; }, [n, view]);
        if (!sw) { console.log(cname, n, view, 'no such view'); continue; }
        await p.waitForTimeout(600);
      }
      const r = await p.evaluate(([n, TOL]) => {
        const el = document.querySelector(`[data-draw="${n}"]`); if (!el) return null;
        const svg = [...el.querySelectorAll(':scope > svg, :scope svg')].find((s) => s.getBoundingClientRect().width > 0 && s.querySelector('text'));
        if (!svg) return {names: 0, overlaps: 0, clipped: 1, note: 'no svg drawn'};
        const vb = svg.viewBox.baseVal, root = svg.getScreenCTM().inverse();
        // Oriented box of an element, in the SVG's user units.
        const box = (e) => { const bb = e.getBBox(); if (!bb.width || !bb.height) return null; const m = root.multiply(e.getScreenCTM());
          return [[bb.x, bb.y], [bb.x + bb.width, bb.y], [bb.x + bb.width, bb.y + bb.height], [bb.x, bb.y + bb.height]]
            .map(([x, y]) => [m.a * x + m.c * y + m.e, m.b * x + m.d * y + m.f]); };
        // Overlap depth along the separating axes of two convex quads (0 or less: apart).
        const depth = (P, Q) => { let min = Infinity;
          for (const poly of [P, Q]) for (let i = 0; i < 4; i++) {
            const [x1, y1] = poly[i], [x2, y2] = poly[(i + 1) % 4]; let ax = y1 - y2, ay = x2 - x1; const L = Math.hypot(ax, ay); if (!L) continue; ax /= L; ay /= L;
            const pr = (S) => S.map(([x, y]) => x * ax + y * ay); const a = pr(P), q = pr(Q);
            min = Math.min(min, Math.min(Math.max(...a), Math.max(...q)) - Math.max(Math.min(...a), Math.min(...q))); }
          return min; };
        const names = [...svg.querySelectorAll('text.ds-name')].filter((t) => t.textContent.trim());
        const parts = []; names.forEach((t, k) => { const ts = [...t.querySelectorAll('tspan')].filter((s) => s.textContent.trim());
          (ts.length ? ts : [t]).forEach((e) => { const q = box(e); if (q) parts.push({k, q, s: e.textContent.trim()}); }); });
        const others = [...svg.querySelectorAll('text')].filter((t) => !t.closest('text.ds-name') && t.textContent.trim()).map((t) => ({q: box(t), s: t.textContent.trim()})).filter((o) => o.q);
        const bad = [];
        for (let i = 0; i < parts.length; i++) for (let j = i + 1; j < parts.length; j++) {
          if (parts[i].k === parts[j].k) continue; const d = depth(parts[i].q, parts[j].q); if (d > TOL) bad.push(`${parts[i].s} x ${parts[j].s} (${d.toFixed(1)}px)`); }
        for (const a of parts) for (const o of others) { const d = depth(a.q, o.q); if (d > TOL) bad.push(`${a.s} x text "${o.s}" (${d.toFixed(1)}px)`); }
        for (let i = 0; i < others.length; i++) for (let j = i + 1; j < others.length; j++) {   // values and axis labels among themselves
          const d = depth(others[i].q, others[j].q); if (d > TOL) bad.push(`text "${others[i].s}" x text "${others[j].s}" (${d.toFixed(1)}px)`); }
        const x0 = vb.width ? vb.x : 0, y0 = vb.width ? vb.y : 0, x1 = vb.width ? vb.x + vb.width : svg.clientWidth, y1 = vb.width ? vb.y + vb.height : svg.clientHeight;
        const clip = parts.filter((a) => a.q.some(([x, y]) => x < x0 - TOL || y < y0 - TOL || x > x1 + TOL || y > y1 + TOL)).map((a) => a.s);
        el.scrollLeft = 0;
        return {names: names.length, overlaps: bad.length, clipped: clip.length, ex: bad.slice(0, 3), clipEx: clip.slice(0, 3),
                scroll: el.scrollWidth > el.clientWidth + 1 ? `${el.scrollWidth}/${el.clientWidth}` : '', stacked: el.classList.contains('ds-stacked'), scaled: el.classList.contains('ds-scaled')};
      }, [n, TOL]);
      const label = n + (view ? '-' + view : '');
      const fail = r && (r.overlaps > 0 || r.clipped > 0);
      if (fail) fails++;
      console.log(cname.padEnd(15), label.padEnd(16), fail ? 'FAIL' : 'ok  ', JSON.stringify(r));
      if (shots && r) {
        const card = p.locator(`[data-draw="${n}"]`).first().locator('xpath=ancestor::section[contains(@class,"ds-card")][1]');
        try { await card.scrollIntoViewIfNeeded({timeout: 3000}); await card.screenshot({path: `${shots}/${label}-${cname}.png`, timeout: 10000}); } catch (x) { console.log('  no screenshot', String(x).slice(0, 80)); }
      }
    }
    if (errs.length) { fails++; console.log(cname, 'page errors', JSON.stringify(errs.slice(0, 3))); }
    await ctx.close();
  }
  await b.close(); process.exit(fails ? 1 : 0);
})();
