"""Logos and colours for openbmb (MiniCPM5), XHToken (Spark-X2.6), bartowski (the Ling-3.0-tiny GGUF) and inclusionAI
(Ling-3.0's maker): their Hub avatars, 48x48 PNG in viz/logos. Their display names are already on the page
(scripts/space_spr_page.py). Without a colour their bars took the page's fallback instead of their maker's colour (check_ab.js).

Colours, each from its logo and at CIE76 dE >= ~14 from every other entry in light and dark mode (the palette is crowded):
  openbmb      blue/cyan bricks       -> aqua cyan (lighter than SC117's cyan-blue)
  XHToken      violet star on black   -> deep purple (darker than DeepSeek's purple and Ora's violet)
  inclusionAI  blue figure on black   -> turquoise (bluer than Unsloth's emerald, lighter than Nanbeige's teal)
  bartowski    photo, navy suit, red tie -> crimson (navy is magnitudedev's; redder than turboderp's mahogany)

A patch at anchors of the current index.html (several sessions edit the page):
    python3 scripts/space_logos_minicpm_spark_ling.py IN.html OUT.html
"""
import base64
import sys
from pathlib import Path

from space_bar_logos import apply

LOGOS = Path(__file__).resolve().parent.parent / "viz" / "logos"
ORGS = ("openbmb", "XHToken", "inclusionAI", "bartowski")


def uri(org):
    return "data:image/png;base64," + base64.b64encode((LOGOS / f"{org}.png").read_bytes()).decode()


MARK = '"openbmb": "data:image'
EDITS = [
    ("window.dsLogos = {", "window.dsLogos = {" + "".join(f'"{o}": "{uri(o)}", ' for o in ORGS)),
    ("      'ggml-org': ['#827A16', '#E8E07C'],",
     "      'ggml-org': ['#827A16', '#E8E07C'],\n"
     "      openbmb: ['#1FC8E3', '#A5F3FC'],          // blue/cyan bricks: aqua cyan (lighter than SC117's cyan-blue)\n"
     "      XHToken: ['#6B21A8', '#E9D5FF'],          // violet star on black: deep purple (darker than DeepSeek's purple and Ora's violet)\n"
     "      inclusionAI: ['#2DD4BF', '#0D9488'],      // Ling's maker (no run of its own): turquoise (bluer than Unsloth's emerald)\n"
     "      bartowski: ['#9F1239', '#BE123C'],        // photo with a red tie: crimson (navy is magnitudedev's; redder than turboderp's mahogany)"),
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
