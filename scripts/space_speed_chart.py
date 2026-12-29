"""Add the "Intelligence index vs. speed" scatter: the index against each run's measured tokens per second (speed.json).

It is drawn by dsFrontier like the time and token scatters, but more is better on its x axis, so the green quadrant is the
top right and the frontiers run the other way (option `high`).

A patch at anchors of the current index.html (several sessions edit the page):
    python3 scripts/space_speed_chart.py IN.html OUT.html
"""
import sys

from space_bar_logos import apply

MARK = "frontierSpeed"
FOOT = "Local LLM Leaderboard · Local AI Intelligence Index v0.2 (DeepSWE + Terminal-Bench 2.1) · {} · huggingface.co/spaces/OpenEvals/local-llm-leaderboard"

CARD = f"""  <section class="ds-card" id="frontier-speed" data-embeddable data-foot="{FOOT.format('output tokens per second per request, as served in our evals')}">
    <div class="ds-cardhead"><h2>Intelligence index vs. speed</h2><div class="ds-pick" data-for="frontierSpeed"></div></div>
    <p class="ds-sub">One dot per run: its index v0.2 score against its output speed, in tokens per second per request (log scale). Up and to the right is better. Speed was measured during our evals on data-center GPUs (H200 or RTX PRO 6000), with several requests at once (usually 4), and includes reading the prompt. So compare runs with each other: your own hardware will give different numbers. The DeepSeek-V4.1-Flash quants ran on two GPUs, most others on one, and vLLM is usually faster than llama.cpp. Hover a dot for its hardware and spread. Dotted: the Pareto frontier of local runs, those that no other local run beats on both speed and index. API runs (dashed grey rings) are for reference only.</p>
    <ul class="ds-legend ds-legend-plain" aria-label="Chart key">
      <li><span class="ds-sw ds-sw-quad"></span>Most attractive: above the middle of the index axis, faster than the median run</li>
      <li><span class="ds-line-pareto"></span>Pareto frontier (local runs)</li>
      <li><span class="ds-sw-apiring"></span>API run (reference only, dashed grey ring)</li>
      <li><span class="ds-sw" style="background:none;box-shadow:inset 0 0 0 2px currentColor"></span>Broken quant (solid ring, not on the frontier)</li>
    </ul>
    <ul class="ds-legend ds-legend-plain ds-basekey" aria-label="Weights publishers (colour) and base-model lines"></ul>
    <div class="ds-chart" data-draw="frontierSpeed" data-source="index"></div>
  </section>

"""

EDITS = [
    ('  <section class="ds-card" id="frontier-time"', CARD + '  <section class="ds-card" id="frontier-time"'),
    ("'frontierTime', 'frontierTokens', 'scatterChart']);   // index scatters",
     "'frontierTime', 'frontierTokens', 'frontierSpeed', 'scatterChart']);   // index scatters"),
    ("frontierTokens: 'index', frontierVram", "frontierTokens: 'index', frontierSpeed: 'index', frontierVram"),
    # Its default runs: its own frontier and each base model's best run per engine, as speed depends on the engine (kept out of
    # SCATTER_X, so the other charts' sets don't change).
    ("  const defaultOff = (n, all) => {\n    if (BYBASE.has(n)) { const ds = dsDefaultSet(); return new Set(ds ? all.filter((r) => !ds.set.has(r.model)).map((r) => r.model) : []); }",
     """  window.dsTokS = (r) => +((r.deepswe_row || r).tok_s) || 0;
  window.dsDefaultFor = (n, all) => {
    const ds = dsDefaultSet();
    if (!ds || n !== 'frontierSpeed') return ds && ds.set;
    const pts = all.filter((r) => !dsBroken(r) && !dsIsRef(r) && dsTokS(r) && !isNaN(+r.pass_rate)).map((r) => ({r, x: -dsTokS(r), y: +r.pass_rate}));
    const best = d3.groups(all.filter((r) => !dsBroken(r) && dsTokS(r) && !isNaN(+r.pass_rate)), (r) => r.base_model + '|' + r.engine).map(([, v]) => v.reduce((a, b) => (+b.pass_rate > +a.pass_rate ? b : a)));
    return new Set([...stairOf(pts).map((p) => p.r.model), ...best.map((r) => r.model)]);
  };
  const defaultOff = (n, all) => {
    if (BYBASE.has(n)) { const ds = dsDefaultFor(n, all); return new Set(ds ? all.filter((r) => !ds.has(r.model)).map((r) => r.model) : []); }"""),
    ("nSel = rows.filter(sel).length, ds = dsDefaultSet();", "nSel = rows.filter(sel).length, ds = dsDefaultFor(n, d0.data), dir = o.high ? -1 : 1;"),
    ("ds && rows.every((r) => sel(r) === ds.set.has(r.model))", "ds && rows.every((r) => sel(r) === ds.has(r.model))"),
    ("the Pareto frontier and each model's best run. Faint dots: other runs.", "the Pareto frontier and each model's best run${o.high ? ' per engine' : ''}. Faint dots: other runs."),
    ("    const x = d3.scaleLog().domain([medTok / k, medTok * k]).range([m.l, W - m.r]);",
     "    const x = d3.scaleLog().domain(o.high ? [t0 / 1.25, t1 * 1.35] : [medTok / k, medTok * k]).range([m.l, W - m.r]);"),
    ("const cx = (m.l + W - m.r) / 2, cy = (m.t + H - m.b) / 2;", "const cx = o.high ? x(medTok) : (m.l + W - m.r) / 2, cy = (m.t + H - m.b) / 2;"),
    ("g.append('rect').attr('x', m.l).attr('y', m.t).attr('width', cx - m.l).attr('height', cy - m.t)",
     "g.append('rect').attr('x', o.high ? cx : m.l).attr('y', m.t).attr('width', o.high ? W - m.r - cx : cx - m.l).attr('height', cy - m.t)"),
    ("g.append('rect').attr('x', cx).attr('y', cy).attr('width', W - m.r - cx).attr('height', H - m.b - cy)",
     "g.append('rect').attr('x', o.high ? m.l : cx).attr('y', cy).attr('width', o.high ? cx - m.l : W - m.r - cx).attr('height', H - m.b - cy)"),
    (".sort((a, b) => a.tok - b.tok || b.pass_rate - a.pass_rate).forEach((r) => { if (!front.length",
     ".sort((a, b) => dir * (a.tok - b.tok) || b.pass_rate - a.pass_rate).forEach((r) => { if (!front.length"),
    ("const f = []; ps.sort((a, c) => a.px - c.px || c.r.pass_rate - a.r.pass_rate)", "const f = []; ps.sort((a, c) => dir * (a.px - c.px) || c.r.pass_rate - a.r.pass_rate)"),
    ("  dsDraw('frontierTokens', (el) =>",
     """  dsDraw('frontierSpeed', (el) => dsFrontier(el, {val: dsTokS, high: true, what: 'output speed', axis: 'Output tokens per second per request, as served in our evals (log scale)',
    ticks: [10, 15, 20, 30, 50, 75, 100, 150, 200, 300, 500, 1000], fmt: (v) => v}));
  dsDraw('frontierTokens', (el) =>"""),
    ("        line(`Per DeepSWE task: $",
     """        const sp = d.deepswe_row && d.deepswe_row.speed_row;
        if (el.dataset.draw === 'frontierSpeed' && sp) line(`Speed: ${f0(sp.tok_s)} tokens/s per request (10th–90th percentile ${f0(sp.tok_s_p10)}–${f0(sp.tok_s_p90)})`);
        line(`Per DeepSWE task: $"""),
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
