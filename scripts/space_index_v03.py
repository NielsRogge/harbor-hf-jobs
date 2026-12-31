#!/usr/bin/env python3
"""Make the Local LLM Leaderboard Space's index.html and methodology.html follow index.json's version (index v0.3).

Index v0.3 (user, 2026-12-28/29: official from about 2026-12-31, no public preview) adds AutomationBench to the index:
(DeepSWE + Terminal-Bench 2.1 + AutomationBench) / 3 (scripts/build_index_json.py --version v0.3). The patched pages read
`meta.version` from index.json and show the v0.3 text only when it says v0.3. With a v0.2 index.json they render exactly as
before: every change is either JavaScript that keeps the v0.2 string under v0.2, or HTML that is hidden under v0.2.
v0.3 text on the main page never says "v0.2". methodology.html is replaced by the single v0.3 document of
scripts/space_methodology_v03.py (2026-12-31; v0.1 and v0.2 only in its version history).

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
    from scripts import space_methodology_v03 as methodology
except ImportError:   # run as python3 scripts/space_index_v03.py
    import space_methodology_v03 as methodology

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
# Since 2026-12-31 ~10:00 (user: "It looks like we need to update the methodology for v0.3") methodology.html is one v0.3
# document generated by scripts/space_methodology_v03.py. The first go-live patch (a v0.3 section stacked on the v0.2
# preview text, METHODOLOGY_EDITS) is gone, so no publish can add the v0.2 text back.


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
    html = (src / "index.html").read_text(encoding="utf-8")
    (dst / "index.html").write_text(apply(html, INDEX_EDITS, "index.html"), encoding="utf-8")
    print(f"{dst / 'index.html'}: {len(INDEX_EDITS)} edits")
    html = methodology.render((src / "methodology.html").read_text(encoding="utf-8"))
    (dst / "methodology.html").write_text(html, encoding="utf-8")
    print(f"{dst / 'methodology.html'}: the v0.3 document (scripts/space_methodology_v03.py)")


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
    return methodology.fit_header(html, name)   # the narrow-phone header rule (2026-12-31)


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
