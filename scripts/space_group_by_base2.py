# One-off patch applied to the Space index.html on 2026-12-22 (Space commit e7438fbb), after scripts/space_group_by_base.py.
# Colour by base model (with a Pareto line per base model) on every index scatter, not only memory.
import re, sys
p = sys.argv[1]; s = open(p).read()
def rep(a, b):
    global s
    assert s.count(a) == 1, a[:90]
    s = s.replace(a, b)
rep("  window.dsBaseModels = (rows)",
    "  const BYBASE = new Set(['frontierVram', 'frontierTime', 'frontierTokens', 'scatterChart']);   // index scatters with Colour by chips\n  window.dsBaseModels = (rows)")
rep("...(n === 'frontierVram' ? [['colorby',", "...(BYBASE.has(n) ? [['colorby',")
rep("const byBase = !!o.byBase,", "const byBase = BYBASE.has(el.dataset.draw) && pickState(el.dataset.draw).colorby.has('Base model'), keyEl = el.closest('.ds-card') && el.closest('.ds-card').querySelector('.ds-basekey'),")
rep("if (o.keyEl) o.keyEl.replaceChildren(", "if (keyEl) keyEl.replaceChildren(")
SENT = (" Dots are coloured by base model, and a line per base model joins its best runs (each one beats every run of that model"
        " further left), so you can compare models at a glance; switch to the weights publisher's colours with the Colour by chips in the runs menu.")
for draw in ("frontierTime", "scatterChart", "frontierTokens"):
    div = f'    <div class="ds-chart" data-draw="{draw}" data-source="index"></div>'
    rep(div, '    <ul class="ds-legend ds-legend-plain ds-basekey" aria-label="Base models (colour and line)"></ul>\n' + div)
    # the card's subtitle: the last </p> before this chart's div
    i = s.index(div); j = s.rindex("</p>", 0, i)
    s = s[:j] + SENT + s[j:]
open(p, "w").write(s); print("ok")
