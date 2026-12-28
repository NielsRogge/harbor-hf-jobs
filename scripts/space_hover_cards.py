"""Hover cards of the Space's charts: never on top of the row being pointed at.

Near the bottom of a chart the card used to be pushed up until it fitted, which put it over the pointer and the rows
around it. It now goes below the row, else above it, else beside the pointer.

A patch at an anchor of the current index.html (several sessions edit the page):
    python3 scripts/space_hover_cards.py IN.html OUT.html
"""
import sys

from space_bar_logos import apply

MARK = "hover-cards-1228"

EDITS = [(
    """    // Hover cards: below and right of the pointer, moved up as far as needed to end inside the chart and the viewport;
    // above the chart's top only where the chart doesn't clip it (the leaderboards scroll sideways and clip).
    window.dsTipPlace = (el, tip, ev) => {
      const box = el.getBoundingClientRect(), w = tip.offsetWidth, h = tip.offsetHeight;
      const clip = getComputedStyle(el).overflowY !== 'visible';
      let x = ev.clientX - box.left + 12, y = ev.clientY - box.top + 12;
      if (x + w > box.width || box.left + x + w > window.innerWidth - 8) x = Math.max(0, ev.clientX - box.left - w - 12);
      y = Math.max(clip ? 0 : Math.min(0, 8 - box.top), Math.min(y, box.height - h, window.innerHeight - 8 - box.top - h));
      tip.style.left = x + 'px'; tip.style.top = y + 'px';
    };
""",
    """    // hover-cards-1228: a hover card never covers the row it is about. Below the row if it ends inside the chart, else above it,
    // else below past the chart's end; where the viewport has room for neither, beside the pointer. Always inside the viewport,
    // and inside the chart where the chart clips it (the leaderboards scroll sideways and clip).
    window.dsTipPlace = (el, tip, ev) => {
      Object.assign(tip.style, {left: '0', width: '', boxSizing: 'border-box'});   // its natural width, wherever it goes next
      const box = el.getBoundingClientRect(), w = Math.ceil(tip.getBoundingClientRect().width);
      tip.style.width = w + 'px';
      const h = tip.offsetHeight, clip = getComputedStyle(el).overflowY !== 'visible', px = ev.clientX - box.left, py = ev.clientY - box.top;
      const t = ev.target && ev.target.getBoundingClientRect ? ev.target.getBoundingClientRect() : null, row = t && t.height > 0 && t.height < 90;   // a row or a dot; a column or the whole plot: just the pointer
      const above = (row ? Math.min(t.top - box.top, py) : py - 12) - 4 - h, below = (row ? Math.max(t.bottom - box.top, py) : py + 8) + 4;
      const minY = Math.max(clip ? 0 : -Infinity, 8 - box.top), viewY = window.innerHeight - 8 - box.top - h, maxY = Math.min(box.height - h, viewY);
      let x = px + 12;
      if (x + w > box.width || box.left + x + w > window.innerWidth - 8) x = Math.max(0, px - w - 12);
      let y = below <= maxY ? below : above >= minY ? above : !clip && below <= viewY ? below : null;
      if (y == null) {
        const maxB = clip ? maxY : viewY;
        y = Math.max(clip ? 0 : -Infinity, Math.min(Math.max(minY, py - h / 2), Math.max(maxB, minY)));   // level with the pointer, its top in view if it is taller than the viewport
        if (clip) y = Math.max(0, Math.min(y, box.height - h));
        if (!clip && box.left + px + 12 + w <= window.innerWidth - 8) x = px + 12;   // may reach past the chart's side
        else if (!clip && box.left + px - 12 - w >= 8) x = px - 12 - w;
      }
      tip.style.left = x + 'px'; tip.style.top = y + 'px';
    };
""",
)]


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
