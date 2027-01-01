"""Logos, names and colours for ornith-ai and turboderp, and ggml-org's missing logo (their Hub avatars, 48x48 PNG in viz/logos).

A patch at anchors of the current index.html (several sessions edit the page):
    python3 scripts/space_logos_ornith_turboderp.py IN.html OUT.html
"""
import base64
import sys
from pathlib import Path

from space_bar_logos import apply

LOGOS = Path(__file__).resolve().parent.parent / "viz" / "logos"


def uri(org):
    return "data:image/png;base64," + base64.b64encode((LOGOS / f"{org}.png").read_bytes()).decode()


MARK = '"ornith-ai": "data:image'
EDITS = [
    ("window.dsLogos = {", "window.dsLogos = {" + "".join(f'"{o}": "{uri(o)}", ' for o in ("ornith-ai", "turboderp", "ggml-org"))),
    ("'ggml-org': 'ggml-org'};", "'ggml-org': 'ggml-org', 'ornith-ai': 'Ornith', turboderp: 'turboderp'};"),
    ("      'ggml-org': ['#827A16', '#E8E07C'],",
     "      'ornith-ai': ['#F0997D', '#FFC9B0'],      // cockatiel with peach cheeks: peach (paler than Loyal's rose)\n"
     "      turboderp: ['#912F08', '#E9400C'],        // kitten on a wooden floor: mahogany (bronze sat next to ggml-org's olive; its grey fur would join the grey logos)\n"
     "      'ggml-org': ['#827A16', '#E8E07C'],"),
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
