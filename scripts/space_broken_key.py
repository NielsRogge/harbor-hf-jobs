"""Take "Broken quant" out of the scatter charts' keys: it is one run, a faint ring by default. Its hover card says it instead.

A patch at anchors of the current index.html (several sessions edit the page):
    python3 scripts/space_broken_key.py IN.html OUT.html
"""
import re
import sys

from space_bar_logos import apply

KEY = re.compile(r'      <li><span class="ds-sw"[^>]*></span>Broken quant \([^<]*\)</li>\n')
EDITS = [
    ("        line(`Intelligence index v0.2 ${f1(d.index)}",
     "        if (dsBroken(d)) line('Broken quant: does not work properly in our setup, so it is left out of the frontier');\n"
     "        line(`Intelligence index v0.2 ${f1(d.index)}"),
]


def patch(s):
    s, n = KEY.subn("", s)
    if not n:
        raise SystemExit("no key entry left: already patched?")
    print(f"{n} key entries removed")
    return apply(s, EDITS)


if __name__ == "__main__":
    src, out = sys.argv[1:]
    with open(src, encoding="utf-8", newline="") as f:
        html = patch(f.read())
    with open(out, "w", encoding="utf-8", newline="") as f:
        f.write(html)
