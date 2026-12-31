"""Full-screen charts on phones: zoom the chart only, not the note above it and the key below it.

Zoomed out, that text was drawn at about 4 px; iPhone browsers then enlarge it but keep its line height, so its lines overlapped.
It now keeps its normal size, fitted to the screen and in view while the chart pans, and that enlargement is off in this view.

A patch at anchors of the current index.html (several sessions edit the page):
    python3 scripts/space_zoom_text.py IN.html OUT.html
"""
import sys

from space_bar_logos import apply

MARK = "const zoomBox = "

EDITS = [
    ("  .ds-zoom { position: fixed; inset: 0;", "  .ds-zoom { -webkit-text-size-adjust: 100%; text-size-adjust: 100%; position: fixed; inset: 0;"),
    ("  .ds-zoomcard { width: 1200px; box-sizing: border-box; margin: 0; border: 0; box-shadow: none; }\n",
     "  .ds-zoomcard { width: 1184px; box-sizing: border-box; margin: 0; padding: 12px; border: 0; box-shadow: none; }\n"
     "  .ds-zoomcard > :not(.ds-chart) { position: sticky; left: 12px; box-sizing: border-box; width: calc(100vw - 24px); max-width: 1160px; }\n"
     "  .ds-zoomcard .ds-legend { gap: 6px; }\n"
     "  .ds-zoomcard .ds-legend li { height: auto; min-height: 26px; box-sizing: border-box; padding: 2px 8px; gap: 6px; font-size: 12px; line-height: 1.35; }\n"
     "  .ds-zoomcard .ds-legend li .ds-sw { flex: none; }\n"),
    ("    const fitTo = () => Math.min(1, body.clientWidth / 1200);\n",
     "    // Only the chart is zoomed: the note and the key keep their size and the screen's width.\n"
     "    const fitTo = () => Math.min(1, (body.clientWidth - 24) / 1160);\n"
     "    const zoomBox = () => chart.getBoundingClientRect();\n"),
    ("    let scale = 1;\n"
     "    const setZoom = (s, x = 0, y = 0, x0 = x, y0 = y) => {   // (x0, y0): where that point was before\n"
     "      const b = body.getBoundingClientRect(), px = (body.scrollLeft + x0 - b.left) / scale, py = (body.scrollTop + y0 - b.top) / scale;\n"
     "      scale = Math.max(fitTo(), Math.min(3, s)); inner.style.zoom = String(scale);\n"
     "      body.scrollLeft = px * scale - (x - b.left); body.scrollTop = py * scale - (y - b.top);\n",
     "    let scale = 1, pin = null;   // pin: the chart's point that follows the fingers through a pinch, even where the scroll can't reach yet\n"
     "    const grab = (x, y) => {   // fingers beside the chart: its nearest point\n"
     "      const b = zoomBox(), px = Math.max(0, Math.min(x - b.left, b.width)) / scale, py = Math.max(0, Math.min(y - b.top, b.height)) / scale;\n"
     "      pin = {px, py, dx: b.left + px * scale - x, dy: b.top + py * scale - y};\n"
     "    };\n"
     "    const setZoom = (s, x = 0, y = 0) => {\n"
     "      if (!pin) grab(x, y);\n"
     "      scale = Math.max(fitTo(), Math.min(3, s)); chart.style.zoom = String(scale); inner.style.width = 1160 * scale + 24 + 'px';\n"
     "      const c = zoomBox();\n"
     "      body.scrollLeft += c.left + pin.px * scale - x - pin.dx;\n"
     "      body.scrollTop = scale <= fitTo() ? 0 : body.scrollTop + c.top + pin.py * scale - y - pin.dy;   // zoomed out: the whole chart in view\n"),
    ("    ov.dsZoom = {get: () => scale, set: setZoom};\n    dsPinch(body, () => ov.dsZoom);\n",
     "    ov.dsZoom = {get: () => scale, set: setZoom, grab};\n    dsPinch(body, (x, y) => { grab(x, y); return ov.dsZoom; });\n"),
    ("    if (ev && ev.pinch) setZoom(fitTo());   // opened by a pinch: from the size it had on the page\n    const sr = src.getBoundingClientRect(), cr = chart",
     "    const sr = src.getBoundingClientRect();\n"
     "    if (ev && ev.pinch) {   // opened by a pinch: from the size it had on the page, and the pinched spot comes to the fingers\n"
     "      setZoom(fitTo());\n"
     "      pin = {px: (ev.clientX - sr.left) / sr.width * 1160, py: (ev.clientY - sr.top) / sr.height * zoomBox().height / scale, dx: 0, dy: 0};\n"
     "    }\n"
     "    const cr = chart"),
    ("    if (ev && sr.width) {\n", "    if (ev && !ev.pinch && sr.width) {\n"),
    ("const b = body.getBoundingClientRect(); setZoom(scale <=", "const b = body.getBoundingClientRect(); pin = {px: 580, py: zoomBox().height / scale / 2, dx: 0, dy: 0}; setZoom(scale <="),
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
