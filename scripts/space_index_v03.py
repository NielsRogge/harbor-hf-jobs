#!/usr/bin/env python3
"""Make the Local LLM Leaderboard Space's index.html and methodology.html follow index.json's version (index v0.3).

Index v0.3 (user, 2026-12-28/29: official from about 2026-12-31, no public preview) adds AutomationBench to the index:
(DeepSWE + Terminal-Bench 2.1 + AutomationBench) / 3 (scripts/build_index_json.py --version v0.3). The patched pages read
`meta.version` from index.json and show the v0.3 text only when it says v0.3. With a v0.2 index.json they render exactly as
before: every change is either JavaScript that keeps the v0.2 string under v0.2, or HTML that is hidden under v0.2.
v0.3 text on the main page never says "v0.2"; methodology.html keeps the v0.2 text as the previous version.
methodology.html also gets "Which models are shown, and why" (scripts/space_shown_rules.py) if the live page lacks it, plus
one v0.3 sentence in it (run-to-run whiskers).

    python3 scripts/space_index_v03.py patch IN_DIR OUT_DIR   # IN_DIR/{index,methodology}.html -> OUT_DIR
    python3 scripts/space_index_v03.py check DIR              # exit 1 unless DIR's two pages carry the switch
    python3 scripts/space_index_v03.py fixup IN.html OUT.html # LIVE_FIXES on an index.html that already has the switch

Edits are exact replacements: the script stops, naming the edit, if the page has changed so that one no longer applies
(rebase the edit on the new page then). Applying it to a page that already has the switch is refused. Nothing is uploaded:
docs/INDEX_V03_SWITCH.md says how to publish at go-live.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

try:
    from scripts import space_shown_rules as shown
except ImportError:   # run as python3 scripts/space_index_v03.py
    import space_shown_rules as shown

MARK = "<!-- index-v03-switch -->"

# AutomationBench provider names on the index page (index.json `ab_provider`, an Inference Providers id). 2026-12-31: "mistral"
# (the Mistral 5 Flash Preview API row) was missing, so the provider line showed the raw lower-case id.
AB_PROVIDER_JS = ("window.dsAbProvider = (p) => ({primeintellect: 'Prime Intellect', modal: 'Modal', 'inferact-vllm': 'Inferact (vLLM)', "
                  "mistral: 'Mistral'})[p] || p;")
# Fixes for a page that already carries the switch (the live Space since 2026-12-31): (old, new), each applied where old occurs
# once; a page that already has new is left as is. `fixup` applies them.
LIVE_FIXES = [
    ("window.dsAbProvider = (p) => ({primeintellect: 'Prime Intellect', modal: 'Modal', 'inferact-vllm': 'Inferact (vLLM)'})[p] || p;",
     AB_PROVIDER_JS),
]

# ---------------------------------------------------------------- index.html

V03_NOTE = (
    'Intelligence index v0.3 (2026-12-31; full details on the <a href="methodology.html">methodology</a> page): DeepSWE-113 pass '
    'rate, Terminal-Bench 2.1 score and AutomationBench-300 pass rate, a third each, all run with the Pi agent (Pi 1.10.0). '
    "Each benchmark's score is the mean over the run's complete attempts (up to 3): a DeepSWE or Terminal-Bench 2.1 repeat "
    "counts once at least 110 of the 113, or 85 of the 88, tasks are graded, an AutomationBench attempt only once all 300 of "
    "its tasks are done. The benchmark leaderboards and the DeepSWE and TB 2.1 columns show the first attempt only, so an "
    "index can differ from the mean of those. Terminal-Bench 2.1 is scored over 88 tasks: install-windows-3.11 is left out "
    "for every run (see its note below). The ranking keeps one set of runs: quants that were pruned, tied with a smaller "
    "quant of the same model, skipped or dropped on 2026-12-28 are left out of it; their scores stay on the benchmark "
    "boards. <b>Reasoning effort</b>: each model is ranked at the highest reasoning effort its developer officially "
    "supports, and every quant of a model at the same level: Qwen4 (and its fine-tunes) and Inkling 2 Mini at xhigh, "
    "NemoChonk-Nano and DeepSeek-V4.1-Flash at max, Muse Glimmer 1.5 and Qwen3.8 at xhigh (their default), Hy4.1 at high, "
    "GLM-5.4 at max. Each run's name says the level it ran at. Runs that ran below their model's top level are "
    'provisional (marked "prov." in the table) until their top-effort rerun lands; where their top-effort AutomationBench '
    "run is done, they take their AutomationBench score from it (the hover card says so). API runs call the model through "
    "Hugging Face Inference Providers, as CPU jobs; their hover card names the AutomationBench provider. The index chart's "
    "whiskers are 95% run-to-run intervals on the same tasks: how much a run's index would move if its tasks were run again. "
    "Per benchmark the half-width is t × s / √k, with k the run's complete attempts and s the benchmark's run-to-run "
    "standard deviation pooled over all runs with repeats; the three combine as √(a² + b² + c²)/3. More attempts narrow "
    "it. The hover card also gives the wider interval over tasks, which says how much a score might change on a different "
    "set of similar tasks; only more tasks would narrow that one (methodology page). "
    "PLE and Terminal-Bench 4.1 are not part of the index (their boards stay below). Cost, time, tokens and memory in the "
    "index charts are those of the run's DeepSWE row on this page. The previous version (DeepSWE + Terminal-Bench 2.1, half "
    'each) is on the methodology page. Data: <a href="index.json" target="_blank" rel="noopener">index.json</a>.')

V03_INDEX_TH = (
    "Intelligence index v0.3: DeepSWE, Terminal-Bench 2.1 and AutomationBench, a third each, all with Pi and averaged over a "
    "run's complete attempts, while the DeepSWE and TB 2.1 columns show the first attempt. Shown on the run whose DeepSWE "
    "score it uses; 'prov.' = provisional (ran below its model's top reasoning effort), ranked, will change")

V03_WHISKERS = (
    "Whiskers: <b>95% interval, run-to-run (same tasks)</b>: how much a run's index would move if the same tasks were run "
    "again; more attempts narrow it. The wider interval over tasks (how much a score might change on a different set of "
    'similar tasks) is in the hover card and on the <a href="methodology.html#v03-intervals">methodology</a> page.')

V03_SCRIPT = MARK + r"""
<script>
  // Index v0.3 (scripts/space_index_v03.py): the page's static text follows index.json's meta.version. Under v0.2 this
  // does nothing; the charts' own labels check window.dsV03() where they are drawn.
  window.dsV03Apply = () => {
    if (!window.dsV03() || document.body.dataset.indexV03) return;
    document.body.dataset.indexV03 = '1';
    const swap = (s) => s.replace(/Local AI Intelligence Index v0\.2 \(DeepSWE \+ Terminal-Bench 2\.1\)/g, 'Local AI Intelligence Index v0.3 (DeepSWE + Terminal-Bench 2.1 + AutomationBench)')
      .replace('AutomationBench (preview), 300 tasks, not in the index', 'AutomationBench, 300 tasks, a third of the index')
      .replace(/(an|its) index v0\.2 score/g, '$1 index v0.3 score');   // its: the speed chart (space_speed_chart.py)
    document.querySelectorAll('[data-foot]').forEach((el) => { el.dataset.foot = swap(el.dataset.foot); });
    const walk = document.createTreeWalker(document.querySelector('.ds-page') || document.body, NodeFilter.SHOW_TEXT);
    for (let n = walk.nextNode(); n; n = walk.nextNode()) { if (n.nodeValue.includes('v0.2')) n.nodeValue = swap(n.nodeValue); }
    // Index chart: what its whiskers are (run-to-run, fixed tasks).
    const head = document.querySelector('#score .ds-cardhead');
    if (head && !document.querySelector('#score [data-index-whiskers]')) {
      const cap = document.createElement('p');
      cap.className = 'ds-sub'; cap.dataset.indexWhiskers = '';
      cap.innerHTML = __WHISKERS__;
      head.after(cap);
    }
    const tag = document.querySelector('#score .ds-tag-link');
    if (tag) { tag.textContent = 'v0.3'; tag.title = 'How the index is calculated: DeepSWE, Terminal-Bench 2.1 and AutomationBench, a third each'; }
    const th = document.querySelector('th[data-field="index_v1"]');
    if (th) { th.textContent = 'Index v0.3'; th.title = __TH__; }
    const li = [...document.querySelectorAll('#notes li')].find((x) => x.textContent.startsWith('Intelligence index v0.2'));
    if (li) li.innerHTML = __NOTE__;
    // AutomationBench: now a third of the index.
    const ab = document.getElementById('automationbench-leaderboard');
    if (ab) {
      const h2 = ab.querySelector('h2'), t = h2 && h2.firstChild, sc = h2 && h2.querySelector('.ds-scope-tag');
      if (t && t.nodeType === 3) t.nodeValue = t.nodeValue.replace('AutomationBench Leaderboard (preview)', 'AutomationBench Leaderboard');
      if (sc) { sc.textContent = 'a third of the index'; sc.title = 'One of the three benchmarks of the Intelligence index v0.3'; }
      const p = ab.querySelector('p[data-ab-note]');
      if (p) {
        p.innerHTML = p.innerHTML.replace('Pi agent, 1 attempt per task · Whiskers: 95% interval · Higher is better · A preview, <b>not part of the Intelligence index</b>.',
          "Pi agent, each run's first attempt · Whiskers: 95% interval · Higher is better · <b>A third of the Intelligence index v0.3</b>, which uses the mean over a run's complete attempts (up to 3; an attempt counts once all 300 tasks are done).")
          .replace('A run is shown once all 300 tasks are done.', 'A run is shown once all 300 tasks are done. API runs call the model through Hugging Face Inference Providers, as CPU jobs; the provider can differ from the one of their other benchmarks.<span data-ab-provider></span>');
        const ix = window.dash && window.dash.data('index'), api = ix && ix.status === 'ok' ? ix.data.filter((r) => r.ab_provider) : [];
        const host = p.querySelector('[data-ab-provider]');
        if (host && api.length) host.textContent = ' AutomationBench providers of the ranked API runs: ' + api.map((r) => `${r.model}: ${window.dsAbProvider(r.ab_provider)}`).join('; ') + '.';
      }
    }
  };
</script>
"""

# The index rows' parts for the hover card. Since the "Show hidden quants" toggle (2026-12-30) the page sets them twice, for
# the shown rows (ir) and the hidden ones (irH): this anchor may occur more than once, and every copy gets AutomationBench.
INDEX_PARTS = "index_parts: {deepswe: x.deepswe, tb21: x.tb21, deepswe_attempts: x.deepswe_attempts, tb21_attempts: x.tb21_attempts}"
ANY_COUNT = frozenset({INDEX_PARTS})   # anchors replaced wherever they occur (at least once)

INDEX_EDITS = [
    # 1. The version, read with index.json; the data-loading comment.
    ("window.dsIndexProv = []; window.dsIndexMeta = [];",
     "window.dsIndexProv = []; window.dsIndexMeta = [];\n"
     "    // Index version (meta.version of index.json): the page shows v0.3 text only when it says v0.3 (scripts/space_index_v03.py).\n"
     "    window.dsIndexVersion = 'v0.2'; window.dsV03 = () => window.dsIndexVersion === 'v0.3';\n"
     "    " + AB_PROVIDER_JS),
    ("window.dsIndexMeta = ix.meta || [];",
     "window.dsIndexMeta = ix.meta || [];\n"
     "        window.dsIndexVersion = ((ix.meta || []).find((m) => m.label === 'version') || {}).value || 'v0.2';"),
    ("    // Intelligence index v0.2 (index.json): 50% DeepSWE + 50% TB 2.1, both Pi.",
     "    // Intelligence index (index.json): v0.2 = 50% DeepSWE + 50% TB 2.1, v0.3 = DeepSWE + TB 2.1 + AutomationBench, a third each; all Pi."),
    (INDEX_PARTS,
     "index_parts: {deepswe: x.deepswe, tb21: x.tb21, deepswe_attempts: x.deepswe_attempts, tb21_attempts: x.tb21_attempts, ab: x.ab, ab_attempts: x.ab_attempts}"),
    # 2. Static text swapped before the first draw.
    (".finally(() => { if (document.readyState === 'loading') document.addEventListener('DOMContentLoaded', redraw); else redraw(); });",
     ".finally(() => { const go = () => { if (window.dsV03Apply) window.dsV03Apply(); redraw(); }; if (document.readyState === 'loading') document.addEventListener('DOMContentLoaded', go); else go(); });"),
    # 3. Chart titles, aria labels and axis labels.
    ("label: 'Intelligence index v0.2 (50% DeepSWE + 50% Terminal-Bench 2.1) per run, ranked'}",
     "label: dsV03() ? 'Intelligence index v0.3 (DeepSWE + Terminal-Bench 2.1 + AutomationBench, a third each) per run, ranked' : 'Intelligence index v0.2 (50% DeepSWE + 50% Terminal-Bench 2.1) per run, ranked'}"),
    (".attr('aria-label', 'Intelligence index v0.2 (50% DeepSWE + 50% Terminal-Bench 2.1) per run as columns, highest first')",
     ".attr('aria-label', dsV03() ? 'Intelligence index v0.3 (DeepSWE + Terminal-Bench 2.1 + AutomationBench, a third each) per run as columns, highest first' : 'Intelligence index v0.2 (50% DeepSWE + 50% Terminal-Bench 2.1) per run as columns, highest first')"),
    (".text('Intelligence index v0.2 (preview)');",
     ".text(dsV03() ? 'Intelligence index v0.3' : 'Intelligence index v0.2 (preview)');"),
    ("label: 'AutomationBench (preview): pass rate per run, ranked, with 95% intervals'}",
     "label: dsV03() ? 'AutomationBench: pass rate per run (first attempt), ranked, with 95% intervals' : 'AutomationBench (preview): pass rate per run, ranked, with 95% intervals'}"),
    ("label: 'AutomationBench (preview): pass rate per run as columns, highest first, with 95% intervals'}",
     "label: dsV03() ? 'AutomationBench: pass rate per run (first attempt) as columns, highest first, with 95% intervals' : 'AutomationBench (preview): pass rate per run as columns, highest first, with 95% intervals'}"),
    # 4. Hover cards and tooltips.
    ("        line(`Intelligence index v0.2 ${f1(d.index)}, 95% interval ${f0(d.index_ci_low)}–${f0(d.index_ci_high)} (preview)`);",
     "        if (dsV03()) {\n"
     "          line(`Intelligence index v0.3 ${f1(d.index)}` + (d.provisional ? ' (provisional: below top reasoning effort)' : ''));\n"
     "          line(`95% interval, run-to-run (same tasks): ${f1(d.index_ci_low)}–${f1(d.index_ci_high)}`);\n"
     "          if (d.index_task_ci_low != null) line(`95% interval over tasks (task sampling): ${f1(d.index_task_ci_low)}–${f1(d.index_task_ci_high)}`);\n"
     "        } else line(\n"
     "          `Intelligence index v0.2 ${f1(d.index)}, 95% interval ${f0(d.index_ci_low)}–${f0(d.index_ci_high)} (preview)`);"),
    ("        line(`Terminal-Bench 2.1 ${f1(d.tb21)} (${dsIndexPart(d, 'tb21')})`);",
     "        line(`Terminal-Bench 2.1 ${f1(d.tb21)} (${dsIndexPart(d, 'tb21')})`);\n"
     "        if (dsV03() && d.ab != null) line(`AutomationBench ${f1(d.ab)}% (300 tasks` + (d.ab_attempts > 1 ? `, mean of ${d.ab_attempts} attempts` : '') + (d.ab_effort ? `, at ${d.ab_effort}` : '') + (d.ab_provider ? `, via ${dsAbProvider(d.ab_provider)}` : '') + ')');"),
    ("line(`Intelligence index v0.2 ${f1(d.deepswe.index_v1)} (AutomationBench is not part of it)`);",
     "line(dsV03() ? `Intelligence index v0.3 ${f1(d.deepswe.index_v1)} (AutomationBench is a third of it)` : `Intelligence index v0.2 ${f1(d.deepswe.index_v1)} (AutomationBench is not part of it)`);"),
    ("return `Mean of DeepSWE ${p.deepswe.toFixed(1)}${n(p.deepswe_attempts)} and Terminal-Bench 2.1 ${p.tb21.toFixed(1)}${n(p.tb21_attempts)}` + ",
     "return (p.ab != null ? `Mean of DeepSWE ${p.deepswe.toFixed(1)}${n(p.deepswe_attempts)}, Terminal-Bench 2.1 ${p.tb21.toFixed(1)}${n(p.tb21_attempts)} and AutomationBench ${p.ab.toFixed(1)}${n(p.ab_attempts)}` : `Mean of DeepSWE ${p.deepswe.toFixed(1)}${n(p.deepswe_attempts)} and Terminal-Bench 2.1 ${p.tb21.toFixed(1)}${n(p.tb21_attempts)}`) + "),
    ("tr.cells[11].title = 'Provisional: this DeepSWE score is not a Pi run on the board yet; the run is ranked, and its index will change once its Pi run is in';",
     "tr.cells[11].title = dsV03() ? 'Provisional: ran below its model\\'s top reasoning effort; ranked until its top-effort rerun lands' : 'Provisional: this DeepSWE score is not a Pi run on the board yet; the run is ranked, and its index will change once its Pi run is in';"),
    # 5. The static-text switch itself, last in the body.
    ("</main>\n<p class=\"ds-foot\">", "</main>\n" + V03_SCRIPT.replace("__TH__", json.dumps(V03_INDEX_TH, ensure_ascii=False)).replace("__NOTE__", json.dumps(V03_NOTE, ensure_ascii=False)).replace("__WHISKERS__", json.dumps(V03_WHISKERS, ensure_ascii=False)) + "<p class=\"ds-foot\">"),
]

# ---------------------------------------------------------------- methodology.html

M_STYLE = """  .mt-tag.mt-v03 { background: #DCFCE7; color: #166534; }
  @media (prefers-color-scheme: dark) { .mt-tag.mt-v03 { background: #052E16; color: #86EFAC; } }
  .mt-prev { color: var(--color-fg-muted); font-size: 15px; margin: 40px 0 -24px; }
</style>
"""

M_TOC = """      <li data-index-v03 hidden><a href="#index-v03">Local AI Intelligence Index v0.3</a>
        <ol>
          <li><a href="#v03-formula">Formula</a></li>
          <li><a href="#v03-intervals">95% intervals</a></li>
          <li><a href="#v03-automationbench">AutomationBench</a></li>
          <li><a href="#v03-attempts">Attempts</a></li>
          <li><a href="#v03-kept">Kept set</a></li>
          <li><a href="#v03-effort">Reasoning effort</a></li>
        </ol>
      </li>
"""

M_V03 = MARK + """
    <section data-index-v03 hidden>
    <h2 id="index-v03">Local AI Intelligence Index <span class="mt-tag mt-v03">v0.3</span></h2>
    <p>Version 0.3 (from 2026-12-31) adds a third agentic benchmark, <a href="#v03-automationbench">AutomationBench</a>: business workflows done through the APIs of simulated apps. The three benchmarks have equal weight, run with the same agent harness (<a href="https://pi.dev" target="_blank" rel="noopener">Pi</a>) at each model's top reasoning effort, so differences between rows come from the model and its quantization. v0.3 is the official version, not a preview; the previous version is kept <a href="#index">below</a> for the record.</p>
    <div class="mt-tw"><table class="mt-t">
      <thead><tr><th>Category</th><th>Evaluation</th><th>Tasks</th><th>Attempts</th><th>Scoring</th><th>Weight</th><th>Harness</th><th>Agent internet</th></tr></thead>
      <tbody>
        <tr><td>Coding</td><td><a href="#deepswe">DeepSWE</a></td><td class="n">113</td><td class="n">1 to 3</td><td>Pass rate: hidden tests pass</td><td class="n">⅓</td><td>Pi 1.10.0</td><td>No</td></tr>
        <tr><td>Terminal / general agentic</td><td><a href="#tb21">Terminal-Bench 2.1</a></td><td class="n">88 of 89</td><td class="n">1 to 3</td><td>Share of tasks solved (task tests pass)</td><td class="n">⅓</td><td>Pi 1.10.0</td><td>Yes, filtered</td></tr>
        <tr><td>Business workflows</td><td><a href="#v03-automationbench">AutomationBench</a></td><td class="n">300</td><td class="n">1 to 3</td><td>Pass rate: every state assertion passes</td><td class="n">⅓</td><td>Pi 1.10.0</td><td>No (simulated apps)</td></tr>
      </tbody>
    </table></div>

    <h3 id="v03-formula">Formula</h3>
    <div class="mt-formula">index = (DeepSWE pass rate + Terminal-Bench 2.1 score + AutomationBench pass rate) / 3</div>
    <p>Each score is from 0 to 100 and rounded to one decimal before the mean, so the index can be checked from the three numbers shown. DeepSWE and Terminal-Bench 2.1 are scored as in v0.2 (<a href="#formula">below</a>), over their graded tasks. AutomationBench pass rate = tasks passed ÷ 300 × 100. For example, a run that passes 62 of 113 DeepSWE tasks (54.9), solves 67 of 88 Terminal-Bench 2.1 tasks (76.1) and passes 150 of the 300 AutomationBench tasks (50.0) gets an index of (54.9 + 76.1 + 50.0) / 3 = 60.33. The benchmarks are not normalized: one where models spread out more contributes more to differences in the index.</p>

    <h3 id="v03-intervals">95% intervals</h3>
    <p>Two kinds of uncertainty matter for a score, and v0.3 reports both.</p>
    <p><b>Run-to-run (same tasks): the whiskers on the index chart.</b> An agent run is not deterministic: run the same model on the same tasks again and its score moves by a few points. This interval says how far the run's mean score on these fixed tasks could move over further attempts. Per benchmark, half-width = t × s / √k, where k is the run's number of complete attempts on that benchmark and s is the benchmark's run-to-run standard deviation: the spread of the per-attempt scores within a run, pooled over every run with two or more complete attempts (with only one to three attempts per run, a run's own spread is too noisy to use on its own). A run with three or more attempts whose own spread is significantly larger than the pooled one (above the 95% chi-square bound) uses its own instead, so an unusually noisy run shows it. The three benchmarks combine as independent errors: index ± √(a² + b² + c²) / 3, with a, b and c their half-widths. A run with one attempt on each benchmark gets about ±3 index points, three attempts about ±1.7: more attempts narrow it. index.json's <code>meta</code> gives the pooled standard deviations (“run-to-run sd”); every complete attempt is pooled, as there is no machine-readable flag for a degraded attempt (tasks lost to provider errors are ungraded, not scored 0).</p>
    <p><b>Task sampling: in the hover card.</b> Each benchmark is a sample of the tasks it could have had. This wider interval says how much a score might change on a different set of similar tasks; only more tasks would narrow it, not more attempts (a third attempt barely moves it). DeepSWE and AutomationBench use a <a href="https://en.wikipedia.org/wiki/Binomial_proportion_confidence_interval#Wilson_score_interval" target="_blank" rel="noopener">Wilson score interval</a> for one attempt, otherwise a t-interval of the per-task means, as does Terminal-Bench 2.1 (<a href="#intervals">below</a>); the index's combines the three as √(a² + b² + c²) / 3, per side. index.json has it as <code>index_task_ci_low</code>/<code>index_task_ci_high</code> and <code>&lt;benchmark&gt;_task_ci_low</code>/<code>_high</code>.</p>
    <p>Runs are evaluated on the same tasks, so for pairwise comparisons the leaderboard uses a paired bootstrap over the tasks of all three benchmarks (“Which gaps are real?”), not either interval.</p>

    <h3 id="v03-automationbench">AutomationBench</h3>
    <div class="mt-card">
      <dl class="mt-dl">
        <dt>Benchmark</dt><dd><a href="https://github.com/zapier/AutomationBench" target="_blank" rel="noopener">AutomationBench</a> by <a href="https://zapier.com/benchmarks" target="_blank" rel="noopener">Zapier</a> (MIT licence), at revision <code>6d21054</code> (<a href="https://github.com/zapier/AutomationBench/tree/6d210543b7a046f0f451c828cd2dadef774276eb" target="_blank" rel="noopener">6d210543b7a0</a>).</dd>
        <dt>Task set</dt><dd>300 of its public tasks, 6 domains × 50: in each of finance, HR, marketing, operations, sales and support, the 50 tasks whose names have the lowest SHA-256 (subset digest <code>16f725b25a1b</code>). The same 300 tasks for every run.</dd>
        <dt>Task</dt><dd>A business workflow in AutomationBench's simulated apps (CRM, e-mail, calendars, spreadsheets, support desks…), done through a bridge to its api toolset (<code>api_search</code>, <code>api_fetch</code>, <code>base64_encode</code>).</dd>
        <dt>Grading</dt><dd>AutomationBench's own state assertions check the apps at the end. A task passes only if every assertion passes; partial credit (the share of assertions passed) is shown on the AutomationBench board but is not part of the index.</dd>
        <dt>Step cap</dt><dd>Pi gets at most 50 model responses (steps) per task; a task still unfinished at the cap is graded on the state it left.</dd>
        <dt>Serving</dt><dd>Self-served rows serve the model as for their other benchmarks (same engine, weights, sampling and reasoning effort). API rows run as CPU jobs on Hugging Face Jobs and call the model through Hugging Face Inference Providers; the provider can differ from their other benchmarks' (DeepSeek-V4.1-Flash (API, max) ran AutomationBench on Prime Intellect), and the index hover card names it.</dd>
        <dt>Metric</dt><dd>Pass rate over the 300 tasks (on the AutomationBench board, the first attempt with a 95% Wilson interval; in the index, the mean over attempts with the run-to-run interval above). Not comparable to AutomationBench's official leaderboard (Zapier's private task set), to Artificial Analysis's AutomationBench-AA, or to the public-set numbers in its README.</dd>
        <dt>Data</dt><dd>Only aggregate scores are published (<a href="automationbench.json">automationbench.json</a>, the board's first attempts; <a href="index.json">index.json</a>, the index's mean over attempts), no task contents, prompts or transcripts.</dd>
      </dl>
    </div>

    <h3 id="v03-attempts">Attempts</h3>
    <p>Each benchmark's score is the mean over the row's complete attempts, up to three. A DeepSWE or Terminal-Bench 2.1 repeat counts once at least 110 of the 113, or 85 of the 88, tasks are graded, and a task's score is its mean over the attempts that scored it. An AutomationBench attempt counts only once all 300 tasks are done; with every attempt on the same 300 tasks, its score is the mean of the attempts' pass rates. The benchmark leaderboards show the first attempt only, so the index can differ from the mean of the board scores.</p>

    <h3 id="v03-kept">Kept set</h3>
    <p>The ranking keeps one set of runs per model, chosen by the rules in <a href="#shown">Which models are shown, and why</a>: quants of the same weights are compared whoever made them, a smaller quant that ties a larger one is kept and the larger one left out, a larger quant stays only if it is significantly better, a fine-tune only if it does better than its base model, and each model is ranked at its top reasoning effort. Runs left out are hidden on every leaderboard (“Show hidden quants” in each chart’s run menu, the “N of M runs” button, shows them, with the reason), and index.json lists them as unranked with the reason; their scores are kept. A run whose first AutomationBench attempt has not finished is unranked until it has.</p>

    <h3 id="v03-effort">Reasoning effort</h3>
    <p>As in v0.2, each model is ranked at the highest reasoning effort its developer officially supports, every quant of a model at the same level (Qwen4 and its fine-tunes and Inkling 2 Mini at xhigh, NemoChonk-Nano and DeepSeek-V4.1-Flash at max, Muse Glimmer 1.5 and Qwen3.8 at xhigh, Hy4.1 at high, GLM-5.4 at max), and each row's name says the level it ran at. A row ranked below its model's top level is provisional until its top-effort rerun lands. Where such a row's top-effort AutomationBench run has finished, its AutomationBench score comes from that run (index.json's <code>ab_effort</code>; the hover card says so), its DeepSWE and Terminal-Bench 2.1 scores from its own runs.</p>
    <p>Coverage and failure rules, testing parameters, serving and the cost, time, token and memory figures are unchanged from v0.2 (below).</p>
    </section>
    <p class="mt-prev" data-index-v03 hidden>Previous version, kept for the record: index v0.2 (2026-12-28 to 2026-12-31).</p>

"""

M_HIST = """        <tr data-index-v03 hidden><td>v0.3</td><td>2026-12-31</td><td>Adds AutomationBench (300 public tasks, Pi): DeepSWE, Terminal-Bench 2.1 and AutomationBench, a third each, each the mean over a run's complete attempts. The official version, no longer a preview. The ranking keeps one set of runs: quants pruned, tied, skipped or dropped on 2026-12-28 are left out of it (their scores stay on the benchmark boards). Each model at its top reasoning effort, as in v0.2; a provisional row takes its AutomationBench score from its top-effort run where that is done.</td></tr>
"""

M_SCRIPT = MARK + """
<script>
  // Index v0.3 (scripts/space_index_v03.py): show the v0.3 sections when index.json says v0.3; under v0.2 nothing changes.
  fetch('index.json').then((r) => r.ok ? r.json() : {}).then((ix) => {
    const v = ((ix.meta || []).find((m) => m.label === 'version') || {}).value;
    if (v !== 'v0.3') return;
    document.querySelectorAll('[data-index-v03]').forEach((e) => { e.hidden = false; });
    document.querySelectorAll('[data-v03-text]').forEach((e) => { e.textContent = e.dataset.v03Text; });
    if (location.hash) { const t = document.getElementById(location.hash.slice(1)); if (t) t.scrollIntoView(); }
  }).catch(() => {});
</script>
"""

# The shown-models section (scripts/space_shown_rules.py, added to the page first if missing) gets one v0.3 sentence.
M_SHOWN_ANCHOR = "The benchmark leaderboards show the first attempt; the index uses every complete attempt."
M_SHOWN_V03 = (' <span data-index-v03 hidden>In index v0.3 the whiskers on the index chart show this run-to-run variation as a 95% '
               'interval (<a href="#v03-intervals">how</a>).</span>')
assert M_SHOWN_ANCHOR in shown.SECTION

METHODOLOGY_EDITS = [
    ("  .mt-card { border: 1px solid var(--color-border-line); border-radius: 12px; padding: 4px 20px 14px; background: var(--color-panel); margin: 16px 0; }\n</style>\n",
     "  .mt-card { border: 1px solid var(--color-border-line); border-radius: 12px; padding: 4px 20px 14px; background: var(--color-panel); margin: 16px 0; }\n" + M_STYLE),
    ('    <ol>\n      <li><a href="#index">Local AI Intelligence Index</a></li>',
     '    <ol>\n' + M_TOC + '      <li><a href="#index" data-v03-text="Previous version: v0.2">Local AI Intelligence Index</a></li>'),
    ('    <h2 id="index">Local AI Intelligence Index <span class="mt-tag">v0.2 preview</span></h2>',
     M_V03 + '    <h2 id="index">Local AI Intelligence Index <span class="mt-tag" data-v03-text="v0.2 preview · previous version">v0.2 preview</span></h2>'),
    ('    <p>Shown as separate leaderboards on the main page, not part of the v0.2 index:</p>',
     '    <p data-v03-text="Shown as separate leaderboards on the main page, not part of the index (v0.3 or v0.2):">Shown as separate leaderboards on the main page, not part of the v0.2 index:</p>'),
    ('      <tbody>\n        <tr><td>v0.2 preview</td><td>2026-12-28</td>',
     '      <tbody>\n' + M_HIST + '        <tr><td>v0.2 preview</td><td>2026-12-28</td>'),
    (M_SHOWN_ANCHOR, M_SHOWN_ANCHOR + M_SHOWN_V03),
    ('</main>\n<p class="ds-foot">', '</main>\n' + M_SCRIPT + '<p class="ds-foot">'),
]


def apply(html: str, edits: list[tuple[str, str]], name: str) -> str:
    if MARK in html:
        raise SystemExit(f"{name}: already has the index v0.3 switch")
    for i, (old, new) in enumerate(edits, 1):
        n = html.count(old)
        if n != 1 and not (old in ANY_COUNT and n > 1):
            raise SystemExit(f"{name}: edit {i} expects its anchor once, found {n}: {old[:90]!r}")
        html = html.replace(old, new)
    return html


def patch(src: Path, dst: Path) -> None:
    dst.mkdir(parents=True, exist_ok=True)
    for name, edits in (("index.html", INDEX_EDITS), ("methodology.html", METHODOLOGY_EDITS)):
        html = (src / name).read_text(encoding="utf-8")
        if name == "methodology.html":
            html = shown.patch(html)   # "Which models are shown, and why", if the live page does not have it yet
        (dst / name).write_text(apply(html, edits, name), encoding="utf-8")
        print(f"{dst / name}: {len(edits)} edits")


def fixup_html(html: str, name: str = "index.html") -> str:
    """LIVE_FIXES on a page that already has the switch."""
    if MARK not in html:
        raise SystemExit(f"{name}: no index v0.3 switch (run: scripts/space_index_v03.py patch)")
    for i, (old, new) in enumerate(LIVE_FIXES, 1):
        n = html.count(old)
        if n == 1:
            html = html.replace(old, new)
        elif n or new not in html:
            raise SystemExit(f"{name}: fix {i} expects its anchor once, found {n}: {old[:90]!r}")
    return html


def fixup(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_text(fixup_html(src.read_text(encoding="utf-8"), src.name), encoding="utf-8")
    print(f"{dst}: {len(LIVE_FIXES)} fixes checked")


def check(d: Path) -> int:
    bad = [n for n in ("index.html", "methodology.html") if MARK not in (d / n).read_text(encoding="utf-8")]
    for n in bad:
        print(f"{d / n}: no index v0.3 switch (run: scripts/space_index_v03.py patch)")
    return 1 if bad else 0


def main(argv: list[str]) -> int:
    if len(argv) == 3 and argv[0] == "patch":
        patch(Path(argv[1]), Path(argv[2]))
        return 0
    if len(argv) == 3 and argv[0] == "fixup":
        fixup(Path(argv[1]), Path(argv[2]))
        return 0
    if len(argv) == 2 and argv[0] == "check":
        return check(Path(argv[1]))
    print(__doc__, file=sys.stderr)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
