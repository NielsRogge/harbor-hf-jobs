# One-off patch for the Space index.html (2026-12-23), after scripts/space_group_by_base2.py.
# Every index scatter (memory, time, cost, output tokens) shows all runs by default, not only the memory chart.
import sys
p = sys.argv[1]; s = open(p).read()
def rep(a, b):
    global s
    assert s.count(a) == 1, a[:90]
    s = s.replace(a, b)
rep("ALL_BY_DEFAULT = new Set(['tableBody', 'frontierVram']);   // the memory chart shows every run with a memory figure",
    "ALL_BY_DEFAULT = new Set(['tableBody', ...BYBASE]);   // the index scatters show every run too")
rep('''  // By default each chart shows the top 30 runs by pass rate (ties: cheaper first), like Artificial Analysis;
  // the "All runs" table shows every run.''',
    '''  // By default each bar chart shows the top 30 runs by pass rate (ties: cheaper first), like Artificial Analysis;
  // the index scatters and the "All runs" table show every run.''')
# The hollow dot now shows on these charts by default, so their key explains it, as on the memory chart.
API = '      <li><span class="ds-sw-api"></span>API run (reference only)</li>\n'
HOLLOW = '      <li><span class="ds-sw" style="background:none;box-shadow:inset 0 0 0 2px currentColor"></span>Broken quant (not on the frontier)</li>\n'
for draw in ("frontierTime", "scatterChart", "frontierTokens"):
    i = s.index(f'<div class="ds-chart" data-draw="{draw}"'); j = s.rindex(API, 0, i) + len(API)
    assert "<section" not in s[j:i], draw
    s = s[:j] + HOLLOW + s[j:]
open(p, "w").write(s); print("ok")
