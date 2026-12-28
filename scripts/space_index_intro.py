"""Remove the long intro paragraph above the Space's index chart: its "v0.2 preview" tag already links to the methodology page.

    python3 scripts/space_index_intro.py IN.html OUT.html
"""
import re
import sys


def patch(s):
    s, n = re.subn(r'      <p class="ds-sub">Index v0\.2 \(preview\): the mean of the (?:(?!</p>).)*</p>\n(?=      <div class="ds-chart" data-draw="scoreChart")', "", s)
    if n != 1:
        raise SystemExit(f"intro paragraph found {n} times; already removed, or index.html changed shape")
    return s


if __name__ == "__main__":
    src, out = sys.argv[1:]
    with open(src, encoding="utf-8", newline="") as f:
        html = patch(f.read())
    with open(out, "w", encoding="utf-8", newline="") as f:
        f.write(html)
