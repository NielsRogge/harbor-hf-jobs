"""Touch on the leaderboard's charts: a run's card that is easy to close, and pinch to zoom.

Cards: on touch, a tap on a run shows its card pinned to the bottom of the screen (a copy of the hover card), with a close
button and a link to the Hub in place of "tap again". A tap anywhere outside closes it; a tap on another dot of a scatter
switches to that run. Scrolling keeps it open. The mouse behaves as before.
Zoom: a pinch on a scaled-down chart opens it full screen and keeps zooming; the full-screen view zooms about the fingers.

A patch at anchors of the current index.html (several sessions edit the page):
    python3 scripts/space_mobile_touch.py IN.html OUT.html
"""
import sys

from space_bar_logos import apply

MARK = "ds-sheet"

CSS = """  .ds-tip.ds-sheet { position: fixed; left: 8px; right: 8px; bottom: calc(8px + env(safe-area-inset-bottom, 0px)); max-width: 460px; margin: 0 auto; box-sizing: border-box; padding: 0; pointer-events: auto; z-index: 1100; }
  .ds-sheet .ds-sheet-body { box-sizing: border-box; max-height: 65vh; max-height: 65dvh; overflow-y: auto; overscroll-behavior: contain; padding: 12px; }
  .ds-tip.ds-sheet strong { margin-right: 28px; }
  .ds-tip.ds-sheet span.ds-mem-lab { white-space: normal; }
  .ds-sheet .ds-sheet-x { position: absolute; top: 0; right: 0; width: 42px; height: 42px; padding: 0; border: 0; border-radius: var(--cds-radius); background: var(--cds-surface-popover); color: var(--color-fg); font: inherit; font-size: 18px; line-height: 1; cursor: pointer; }
  .ds-tip.ds-sheet a.ds-tip-link { display: block; padding: 8px 0 4px; color: var(--accent-hover, #4F46E5); text-decoration: underline; overflow-wrap: anywhere; }
"""

JS = """  // Touch: a tap on a run shows its card as a sheet at the bottom of the screen (a copy of the hover card, so it is readable at
  // any zoom), closed by its button or a tap anywhere outside it; a tap on another dot switches to that run. Drags and scrolls
  // never open or close it. The charts' own handlers build the card: a tap replays as one pointermove on what was tapped.
  let dsSheet = null, dsSheetFor = null, dsTapping = false;
  const dsIsTouch = (ev) => ev.pointerType === 'touch' || ev.pointerType === 'pen';
  window.dsSheetClose = () => { if (dsSheet) dsSheet.remove(); dsSheet = dsSheetFor = null; };
  const dsTipMouse = window.dsTip;
  window.dsTip = (el) => {
    const t = dsTipMouse(el);
    return {...t, show(ev, d) {
      if (!dsIsTouch(ev)) return t.show(ev, d);
      if (!dsTapping) return;
      t.show(ev, d);
      const tip = [...el.children].find((c) => c.classList.contains('ds-tip'));
      if (!tip) return;
      dsSheetClose();
      dsSheet = document.createElement('div'); dsSheet.className = 'ds-tip ds-sheet';
      dsSheet.setAttribute('role', 'dialog'); dsSheet.setAttribute('aria-label', d.model);
      const x = document.createElement('button'); x.type = 'button'; x.className = 'ds-sheet-x'; x.setAttribute('aria-label', 'Close'); x.textContent = '✕';
      x.addEventListener('click', dsSheetClose);
      const body = document.createElement('div'); body.className = 'ds-sheet-body';   // scrolls under the button, which stays in the corner
      body.append(...[...tip.childNodes].map((n) => n.cloneNode(true)));
      dsSheet.append(body, x);
      const link = dsSheet.querySelector('.ds-tip-link'), url = dsRepoUrl(d);
      if (link && url) {
        const a = document.createElement('a'); a.className = 'ds-tip-link'; a.href = url; a.target = '_blank'; a.rel = 'noopener'; a.textContent = `Open ${dsRepo(d)} on the Hub`;
        link.replaceWith(a);
      }
      t.hide();
      document.body.appendChild(dsSheet);
    }};
  };
  (function () {
    let down = null, fingers = new Set(), swallow = false;
    // What a tap is on, by its exact spot: browsers snap taps to a nearby link, and the names are links. A name stands for its
    // run (the card has the link); where dots overlap, the nearest one.
    const tapped = (chart, x, y) => {
      const at = document.elementsFromPoint(x, y).filter((n) => chart.contains(n)), hits = [...chart.querySelectorAll('circle.hit')];
      const name = at[0] && at[0].closest('a') && at[0].closest('text'), run = name && d3.select(name).datum();
      const own = run && hits.find((h) => d3.select(h).datum().r === run);
      if (own) return own;
      const far = (h) => { const b = h.getBoundingClientRect(); return Math.hypot(b.left + b.width / 2 - x, b.top + b.height / 2 - y); };
      return at.filter((n) => n.classList.contains('hit')).sort((a, b) => far(a) - far(b))[0] || at.find((n) => !n.closest('a, button')) || null;
    };
    document.addEventListener('pointerdown', (ev) => {
      swallow = false;
      if (!dsIsTouch(ev)) return;
      fingers.add(ev.pointerId);
      down = fingers.size === 1 ? {id: ev.pointerId, x: ev.clientX, y: ev.clientY} : null;   // a second finger: a pinch, not a tap
    }, true);
    document.addEventListener('pointercancel', (ev) => { fingers.delete(ev.pointerId); down = null; }, true);
    document.addEventListener('pointerup', (ev) => {
      if (!dsIsTouch(ev)) return;
      fingers.delete(ev.pointerId);
      const tap = down && down.id === ev.pointerId && Math.hypot(ev.clientX - down.x, ev.clientY - down.y) < 10, at = ev.target;
      down = null;
      if (!tap || !at || !at.closest || at.closest('.ds-sheet')) return;
      const was = dsSheetFor, chart = at.closest('.ds-chart'), on = chart && !chart.classList.contains('ds-scaled') && !at.closest('button') ? tapped(chart, ev.clientX, ev.clientY) : null;
      if (was) {
        dsSheetClose();
        swallow = !!chart;   // this tap only closes the card: no full screen, no link
        if (!on || !on.classList.contains('hit') || on === was) return;
      }
      if (!on) return;
      dsTapping = true;
      try { on.dispatchEvent(new PointerEvent('pointermove', {bubbles: true, clientX: ev.clientX, clientY: ev.clientY, pointerType: ev.pointerType})); } finally { dsTapping = false; }
      if (dsSheet) { dsSheetFor = on; swallow = true; }   // the tap's click may land on the new card or on a name's link
    }, true);
    window.addEventListener('click', (ev) => {
      if (swallow) { ev.stopPropagation(); ev.preventDefault(); }
      swallow = false;
    }, true);
    document.addEventListener('keydown', (ev) => { if (ev.key === 'Escape') dsSheetClose(); });
  })();
"""

PINCH = """  // Two fingers on `el`: start(x, y) returns the zoom to drive ({get, set(scale, x, y)}), which then follows the fingers.
  const dsPinch = (el, start) => {
    let g = null, raf = 0;
    const mid = (t) => [(t[0].clientX + t[1].clientX) / 2, (t[0].clientY + t[1].clientY) / 2], gap = (t) => Math.hypot(t[0].clientX - t[1].clientX, t[0].clientY - t[1].clientY) || 1;
    el.addEventListener('touchstart', (ev) => {
      if (ev.touches.length !== 2) { g = null; return; }
      const z = start(...mid(ev.touches));
      if (!z) return;
      if (ev.cancelable) ev.preventDefault();
      g = {z, d: gap(ev.touches), s: z.get(), at: mid(ev.touches)};
    }, {passive: false});
    el.addEventListener('touchmove', (ev) => {
      if (!g || ev.touches.length !== 2) return;
      if (ev.cancelable) ev.preventDefault();
      const s = g.s * gap(ev.touches) / g.d, m = mid(ev.touches);
      cancelAnimationFrame(raf);
      raf = requestAnimationFrame(() => { if (g) { g.z.set(s, ...m, ...g.at); g.at = m; } });
    }, {passive: false});
    ['touchend', 'touchcancel'].forEach((n) => el.addEventListener(n, (ev) => { if (ev.touches.length < 2) g = null; }));
  };
"""

EDITS = [
    ("  .ds-tip .ds-tip-link { margin-top: 4px;", CSS + "  .ds-tip .ds-tip-link { margin-top: 4px;"),
    ("content: 'Tap the chart to open it full screen and zoom'", "content: 'Pinch or tap the chart to zoom in full screen'"),
    ("  .ds-chart.ds-scaled { min-height: 0; cursor: zoom-in; }", "  .ds-chart.ds-scaled { min-height: 0; cursor: zoom-in; touch-action: pan-x pan-y; }"),
    ("touch-action: pan-x pan-y pinch-zoom; }", "touch-action: pan-x pan-y; }"),
    ("  // Its long note: two lines behind a Read more toggle, as above the", JS + "  // Its long note: two lines behind a Read more toggle, as above the"),
    # The scatters' own tap handling, replaced by the sheet's.
    ("""  document.addEventListener('pointerdown', (ev) => {
    if (ev.pointerType === 'mouse') return;
    document.querySelectorAll('.ds-chart').forEach((c) => { if (c.dsTipHide && !(ev.target.classList && ev.target.classList.contains('hit') && c.contains(ev.target))) c.dsTipHide(); });
  });
""", ""),
    ("""    // Touch: a tap shows the run's card (a second tap opens it on the Hub, as before) and a tap anywhere else hides it.
""", ""),
    ("""
      .on('pointerdown', (ev, p) => { if (ev.pointerType !== 'mouse') tip.show(ev, p.r); });""", ";"),
    ("  let dsZoomEl = null;\n  const dsZoomClose = () => { if (!dsZoomEl) return;", PINCH + "  let dsZoomEl = null;\n  const dsZoomClose = () => { if (!dsZoomEl) return; dsSheetClose();"),
    ("dsZoomOpen(el, ev); }, true);\n", """dsZoomOpen(el, ev); }, true);
      dsPinch(el, (x, y) => { if (!el.classList.contains('ds-scaled')) return null; dsZoomOpen(el, {clientX: x, clientY: y, pinch: true}); return dsZoomEl && dsZoomEl.dsZoom; });
"""),
    ("    if (src.dsTipHide) src.dsTipHide();\n", "    dsSheetClose();\n"),
    ("""    const sr = src.getBoundingClientRect(), cr = chart""",
     """    // Zoom of the view, 1 = desktop size: from the whole chart's width up to 3x, keeping the point under (x, y) in place.
    const fitTo = () => Math.min(1, body.clientWidth / 1200);
    let scale = 1;
    const setZoom = (s, x = 0, y = 0, x0 = x, y0 = y) => {   // (x0, y0): where that point was before
      const b = body.getBoundingClientRect(), px = (body.scrollLeft + x0 - b.left) / scale, py = (body.scrollTop + y0 - b.top) / scale;
      scale = Math.max(fitTo(), Math.min(3, s)); inner.style.zoom = String(scale);
      body.scrollLeft = px * scale - (x - b.left); body.scrollTop = py * scale - (y - b.top);
      fit.textContent = scale <= fitTo() + 0.01 ? 'Actual size' : 'Fit to screen';
    };
    ov.dsZoom = {get: () => scale, set: setZoom};
    dsPinch(body, () => ov.dsZoom);
    if (ev && ev.pinch) setZoom(fitTo());   // opened by a pinch: from the size it had on the page
    const sr = src.getBoundingClientRect(), cr = chart"""),
    ("body.scrollTop = cr.top - br.top + fy * chart.offsetHeight - body.clientHeight / 2;", "body.scrollTop = cr.top - br.top + fy * cr.height - body.clientHeight / 2;"),
    ("""    let fitted = false;
    fit.addEventListener('click', () => { fitted = !fitted; inner.style.zoom = fitted ? String(Math.min(1, body.clientWidth / inner.scrollWidth)) : ''; fit.textContent = fitted ? 'Actual size' : 'Fit to screen'; });
""", """    fit.addEventListener('click', () => { const b = body.getBoundingClientRect(); setZoom(scale <= fitTo() + 0.01 ? 1 : fitTo(), b.left + b.width / 2, b.top + b.height / 2); });
"""),
]


def patch(s):
    if MARK in s:
        raise SystemExit("already patched")
    return apply(s, EDITS)


if __name__ == "__main__":
    src, out = sys.argv[1:]
    with open(src, encoding="utf-8", newline="") as f:
        html = patch(f.read())
    with open(out, "w", encoding="utf-8", newline="") as f:
        f.write(html)
