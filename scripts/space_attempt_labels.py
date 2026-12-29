"""Say on the DeepSWE and Terminal-Bench 2.1 boards that they show a run's first attempt, while the index averages its attempts.

Space discussion 131 took the difference (69.6 on the board, 72.3 in the index's hover card) for outdated results. The
boards' subtitles now say it, and the hover card of a run with repeats gives the mean that counts in the index.

A patch at anchors of the current index.html (several sessions edit the page):
    python3 scripts/space_attempt_labels.py IN.html OUT.html
"""
import sys

from space_bar_logos import apply

MARK = "dsIndexMean"
NOTE = "first attempt only (the Intelligence index averages up to 3 attempts, so its scores can differ)"

EDITS = [
    ("Pi agent (terminus-2 where the name says so), 1 attempt per task ·", f"Pi agent (terminus-2 where the name says so), {NOTE} ·"),
    ('<a href="methodology.html#coverage">why 88</a>) · 1 attempt per task ·', f'<a href="methodology.html#coverage">why 88</a>) · {NOTE} ·'),
    ("  // A benchmark's share of an index row:",
     """  // The boards show a run's first attempt; with repeats, their hover cards add the mean the index uses. r: a results.json row.
  const dsIndexMean = (r, b) => { const p = r && r.index_parts, n = p && p[b + '_attempts']; return n > 1 ? [`First attempt; the index uses the mean of ${n} attempts: ${d3.format('.1f')(p[b])}`] : []; };
  // A benchmark's share of an index row:"""),
    ("95% interval ${d3.format('.0f')(d.ci_low)}–${d3.format('.0f')(d.ci_high)}%`,\n          ...(d.ple_score",
     "95% interval ${d3.format('.0f')(d.ci_low)}–${d3.format('.0f')(d.ci_high)}%`,\n          ...dsIndexMean(d, 'deepswe'),\n          ...(d.ple_score"),
    ("      if (d.deepswe && d.deepswe.pass_rate != null) line(`DeepSWE pass rate",
     "      if (b === 'tb21') dsIndexMean(d.deepswe, 'tb21').forEach(line);\n"
     "      if (d.deepswe && d.deepswe.pass_rate != null) line(`DeepSWE pass rate"),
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
