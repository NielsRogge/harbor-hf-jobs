#!/usr/bin/env python3
"""The Local LLM Leaderboard Space's methodology.html for index v0.3, as one document.

User, 2026-12-31 ~09:35 UTC: "It looks like we need to update the methodology for v0.3, can you do that?" At go-live
(Space 07abbd13) the page had a short v0.3 section stacked on the whole v0.2 preview document (scripts/space_index_v03.py's
first methodology patch). This script replaces the page's <main> with a single v0.3 document: v0.1 and v0.2 appear only in
the version history. It keeps the page's <head> (fonts, theme, dark mode), header and nav, and footer from the live page.

The facts follow docs/LEADERBOARD_RULES.md, docs/INDEX_V03_SWITCH.md, harbor_hf/ties.py, harbor_hf/keep_rule.py,
scripts/build_index_json.py and scripts/build_ab_json.py; change the text here when those change. No per-model
AutomationBench pass rates (they stay out of git).

    python3 scripts/space_methodology_v03.py render IN.html OUT.html   # live methodology.html -> the v0.3 page
    python3 scripts/space_methodology_v03.py check FILE.html            # exit 1 if FILE is not the v0.3 page

render is idempotent (rendering its own output gives the same page). The ids other pages link to stay valid: every id of
the previous page exists, as a heading or an alias anchor (ALIASES), so index.html's #coverage, #tb41-subset and
#v03-intervals links still land. Other publish tools leave the page alone: space_shown_rules.patch sees its
<h2 id="shown">, space_coverage.patch_methodology its "leave the denominator", space_index_v03.check its MARK, and
space_index_v03.patch renders this page instead of re-adding the v0.2 text.
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
try:
    from scripts import space_shown_rules as shown
except ImportError:   # run as python3 scripts/space_methodology_v03.py
    import space_shown_rules as shown

MARK = "<!-- index-v03-switch -->"          # = space_index_v03.MARK (its check() looks for it)
DOC_MARK = "<!-- methodology-v03: scripts/space_methodology_v03.py -->"
TB41_SUBSET = ROOT / "harbor_hf" / "benchmarks" / "subsets" / "terminal-bench-4.1-50.txt"


def _li(start: str) -> str:
    """A list item of space_shown_rules.SECTION, word for word (check tools compare these two items with it)."""
    return re.search(re.escape(start) + r".*?</li>", shown.SECTION).group(0)


LI_ALWAYS = _li("<li><b>Always shown:</b>")
LI_HIDDEN = _li("<li><b>Hidden runs</b>")

# Ids of the previous page that now point into a merged section: {alias: the section it lands in}. Each becomes an empty
# <span id=...> just before that section's heading, so old links (index.html, external) keep working.
ALIASES = {"index-v03": "index", "v03-formula": "formula", "v03-intervals": "intervals",
           "v03-automationbench": "automationbench", "v03-attempts": "attempts", "shown-attempts": "attempts",
           "v03-kept": "shown-quants", "v03-effort": "shown-effort"}

LINK = 'target="_blank" rel="noopener"'
WILSON = f'<a href="https://en.wikipedia.org/wiki/Binomial_proportion_confidence_interval#Wilson_score_interval" {LINK}>Wilson score interval</a>'

STYLE = """<style>
  .mt { display: grid; grid-template-columns: 220px minmax(0, 1fr); gap: 40px; align-items: start; font-family: var(--font-sans); color: var(--color-fg); }
  @media (max-width: 860px) { .mt { grid-template-columns: minmax(0, 1fr); } .mt-toc { position: static !important; } }
  .mt-toc { position: sticky; top: 16px; font-size: 14px; border-left: 1px solid var(--color-border-line); padding-left: 14px; }
  .mt-toc p { margin: 0 0 8px; font-size: 12px; font-weight: 600; letter-spacing: .04em; text-transform: uppercase; color: var(--color-fg-muted); }
  .mt-toc ol { list-style: none; margin: 0; padding: 0; display: flex; flex-direction: column; gap: 6px; }
  .mt-toc ol ol { padding-left: 12px; margin-top: 6px; }
  .mt-toc a { color: var(--color-fg-muted); text-decoration: none; }
  .mt-toc a:hover { color: var(--accent-hover); }
  .mt-body { max-width: 860px; font-size: 16px; line-height: 1.6; }
  .mt-body h1 { font-size: 32px; font-weight: 700; letter-spacing: -.015em; line-height: 1.15; margin: 0 0 6px; }
  .mt-body h2 { font-size: 22px; font-weight: 700; margin: 40px 0 8px; padding-top: 8px; border-top: 1px solid var(--color-border-line); scroll-margin-top: 16px; }
  .mt-body h3 { font-size: 18px; font-weight: 600; margin: 24px 0 6px; scroll-margin-top: 16px; }
  .mt-body p, .mt-body li { color: var(--color-fg); }
  .mt-body a { color: inherit; text-decoration: underline; text-underline-offset: 2px; }
  .mt-body a:hover { color: var(--accent-hover); }
  .mt-body code { font-family: var(--font-mono); font-size: 13.5px; }
  .mt-anchor { display: block; position: relative; top: -16px; visibility: hidden; }
  .mt-kicker { color: var(--color-fg-muted); font-size: 18px; font-weight: 600; margin: 0 0 16px; }
  .mt-tag { display: inline-block; vertical-align: middle; margin-left: 8px; font-size: 12px; font-weight: 600; padding: 1px 8px; border-radius: 9999px; background: #FEF3C7; color: #B45309; }
  @media (prefers-color-scheme: dark) { .mt-tag { background: #422006; color: #FCD34D; } }
  .mt-tag.mt-v03 { background: #DCFCE7; color: #166534; }
  @media (prefers-color-scheme: dark) { .mt-tag.mt-v03 { background: #052E16; color: #86EFAC; } }
  .mt-formula { font-family: var(--font-mono); font-size: 15px; background: var(--color-panel); border: 1px solid var(--color-border-line); border-radius: 8px; padding: 12px 16px; margin: 12px 0; overflow-x: auto; }
  .mt-tw { overflow-x: auto; margin: 12px 0; }
  .mt-t { border-collapse: collapse; width: 100%; font-size: 14px; }
  .mt-t th, .mt-t td { text-align: left; padding: 7px 10px; border-bottom: 1px solid var(--color-border-line); vertical-align: top; }
  .mt-t th { color: var(--color-fg-muted); font-weight: 600; white-space: nowrap; }
  .mt-t td.n { text-align: right; font-variant-numeric: tabular-nums; white-space: nowrap; }
  .mt-dl { display: grid; grid-template-columns: 170px minmax(0, 1fr); gap: 6px 16px; margin: 10px 0; font-size: 15px; }
  .mt-dl dt { color: var(--color-fg-muted); font-weight: 600; }
  .mt-dl dd { margin: 0; }
  @media (max-width: 560px) { .mt-dl { grid-template-columns: 1fr; } .mt-dl dd { margin-bottom: 8px; } }
  .mt-credit { font-size: 15px; background: var(--color-panel); border: 1px solid var(--color-border-line); border-left: 3px solid #FF9D00; border-radius: 8px; padding: 10px 14px; margin: 0 0 8px; }
  .mt-cols { columns: 3 220px; column-gap: 24px; font-size: 14px; margin: 8px 0; padding-left: 28px; }
  .mt-cols li { break-inside: avoid; }
  .mt-card { border: 1px solid var(--color-border-line); border-radius: 12px; padding: 4px 20px 14px; background: var(--color-panel); margin: 16px 0; }
</style>
"""

TOC = """  <nav class="mt-toc" aria-label="On this page">
    <p>On this page</p>
    <ol>
      <li><a href="#index">Local AI Intelligence Index v0.3</a></li>
      <li><a href="#principles">Principles</a></li>
      <li><a href="#calculation">How the index is calculated</a>
        <ol>
          <li><a href="#formula">Formula</a></li>
          <li><a href="#coverage">Coverage and failures</a></li>
          <li><a href="#intervals">95% intervals</a></li>
          <li><a href="#provisional">Final and provisional runs</a></li>
        </ol>
      </li>
      <li><a href="#parameters">Testing parameters</a></li>
      <li><a href="#evals">Index evaluations</a>
        <ol>
          <li><a href="#deepswe">DeepSWE</a></li>
          <li><a href="#tb21">Terminal-Bench 2.1</a></li>
          <li><a href="#automationbench">AutomationBench</a></li>
        </ol>
      </li>
      <li><a href="#additional">Additional evaluations</a>
        <ol><li><a href="#tb41-subset">Terminal-Bench 4.1 subset</a></li></ol>
      </li>
      <li><a href="#shown">Which models are shown, and why</a>
        <ol>
          <li><a href="#shown-when">When a run appears</a></li>
          <li><a href="#shown-effort">Top reasoning effort</a></li>
          <li><a href="#shown-quants">Which quants are kept</a></li>
          <li><a href="#shown-hidden">Hidden and removed runs</a></li>
          <li><a href="#shown-damage">Quantization damage</a></li>
          <li><a href="#shown-8bit">8-bit quants</a></li>
        </ol>
      </li>
      <li><a href="#attempts">Attempts</a></li>
      <li><a href="#serving">Models, serving and hardware</a></li>
      <li><a href="#metrics">Cost, time, tokens and memory</a></li>
      <li><a href="#traces">Traces and data</a></li>
      <li><a href="#history">Version history</a></li>
    </ol>
  </nav>
"""

INTRO = f"""    <h1>Methodology</h1>
    <p class="mt-kicker">How the Local AI Intelligence Index and the leaderboards on this Space are produced.</p>
    <p class="mt-credit">The Local AI Intelligence Index is inspired by the <a href="https://artificialanalysis.ai/methodology/intelligence-benchmarking" {LINK}>Artificial Analysis Intelligence Index</a>, which benchmarks hosted models and APIs. This is a variant of it for models you run yourself: it compares specific quants and file formats (GGUF, EXL3, FP8/FP4) served with local inference engines, on agentic benchmarks. Its methodology page, structure and principles follow theirs; credit to the Artificial Analysis team for the original.</p>

    __A:index__<h2 id="index">Local AI Intelligence Index <span class="mt-tag mt-v03">v0.3</span></h2>
    <p>The Local AI Intelligence Index measures how well a model, in the exact form you would run it locally (a specific <a href="https://huggingface.co/docs/hub/en/gguf" {LINK}>GGUF</a>, <a href="https://github.com/turboderp-org/exllamav3" {LINK}>EXL3</a> or FP8/FP4 <a href="https://huggingface.co/docs/transformers/main/en/quantization/overview" {LINK}>quant</a>, i.e. a compressed version of a model's weights, with a specific inference engine), performs as an autonomous agent. Version 0.3 (from 2026-12-31) combines three agentic benchmarks with equal weight: software engineering in real repositories, general work in a Linux terminal, and business workflows done through the APIs of simulated apps. All three are run with the same agent harness (<a href="https://pi.dev" {LINK}>Pi</a>), the same context window and each model's top reasoning effort, so differences between rows come from the model and its quantization.</p>
    <div class="mt-tw"><table class="mt-t">
      <thead><tr><th>Category</th><th>Evaluation</th><th>Tasks</th><th>Attempts</th><th>Scoring</th><th>Weight</th><th>Harness</th><th>Agent internet</th></tr></thead>
      <tbody>
        <tr><td>Coding</td><td><a href="#deepswe">DeepSWE</a></td><td class="n">113</td><td class="n">1 to 3</td><td>Pass rate: hidden tests pass</td><td class="n">⅓</td><td>Pi 1.10.0</td><td>No</td></tr>
        <tr><td>Terminal / general agentic</td><td><a href="#tb21">Terminal-Bench 2.1</a></td><td class="n">88 of 89</td><td class="n">1 to 3</td><td>Share of tasks solved (task tests pass)</td><td class="n">⅓</td><td>Pi 1.10.0</td><td>Yes, filtered</td></tr>
        <tr><td>Business workflows</td><td><a href="#automationbench">AutomationBench</a></td><td class="n">300</td><td class="n">1 to 3</td><td>Pass rate: every state assertion passes</td><td class="n">⅓</td><td>Pi 1.10.0</td><td>No (simulated apps)</td></tr>
      </tbody>
    </table></div>
    <p>v0.3 is the official version, no longer a preview; benchmarks, weights and the number of attempts can still change in later versions (<a href="#history">version history</a>). Terminal-Bench 4.1 is shown as a separate leaderboard (<a href="#additional">additional evaluations</a>), not part of the index. PLE is not part of the index.</p>
"""

PRINCIPLES = f"""
    <h2 id="principles">Principles</h2>
    <ul>
      <li><b>The artifact you download is what we test.</b> Every row is one specific set of weights (a quant file, or an API endpoint for reference), served the way a local user would serve it: <a href="https://github.com/ggml-org/llama.cpp" {LINK}>llama.cpp</a> for GGUF, <a href="https://github.com/theroyallab/tabbyAPI" {LINK}>TabbyAPI</a> (ExLlamaV3) for EXL3, <a href="https://github.com/vllm-project/vllm" {LINK}>vLLM</a> for FP8/NVFP4 checkpoints. A row runs one pinned revision of its repository: when a publisher replaces a file under the same name, the new file gets a row of its own.</li>
      <li><b>Same harness, same budget.</b> Every run in the index uses Pi 1.10.0, a 262,144-token context window with Pi's automatic compaction, each model's highest officially supported reasoning effort (each row's name says the level it ran at; see <a href="#shown-effort">Top reasoning effort</a>), the sampling settings its model card recommends, and the same limits for every run on a benchmark.</li>
      <li data-effort-note><b>Reasoning effort.</b> Each model is ranked at the highest reasoning effort its developer officially supports, and every quant of a model at the same level: Qwen4 (and its fine-tunes) and Inkling 2 Mini at xhigh, NemoChonk-Nano and DeepSeek-V4.1-Flash at max, Muse Glimmer 1.5 and Qwen3.8 at xhigh (their default), Hy4.1 at high, GLM-5.4 at max; Gemma 4 with thinking on (it has no levels). Pi sends the level as the request's reasoning_effort and the chat template writes it into the prompt; every run checks at start-up that the served prompt carries it. Each row's name says the level it ran at.</li>
      <li><b>Agentic and verifiable.</b> Tasks are graded by the benchmark's own checks after the agent is done: DeepSWE's and Terminal-Bench's tests in a fresh sandbox, AutomationBench's assertions on the state of its simulated apps. No LLM judge is involved in the index.</li>
      <li><b>Transparent.</b> Every trial's full trace (agent messages, tool calls, logs and grader output) is stored in datasets on the Hugging Face Hub (private for now, see <a href="#traces">Traces and data</a>), and the scores, intervals and run lists behind every chart are downloadable as JSON. The code that runs the evaluations is open: <a href="https://github.com/NielsRogge/harbor-hf-jobs" {LINK}>harbor-hf-jobs</a>.</li>
      <li><b>Reproducible infrastructure.</b> All compute runs on <a href="https://huggingface.co/docs/hub/jobs-overview" {LINK}>Hugging Face Jobs</a>; DeepSWE and Terminal-Bench tasks run in <a href="https://harborframework.com" {LINK}>Harbor</a>, a framework for running agent benchmarks in sandboxes, with pinned dataset revisions; AutomationBench runs at a pinned revision of its repository.</li>
    </ul>
"""

CALCULATION = f"""
    <h2 id="calculation">How the index is calculated</h2>
    __A:formula__<h3 id="formula">Formula</h3>
    <p>Each benchmark gives a score from 0 to 100: the percentage of its tasks the run solved. The index is their mean:</p>
    <div class="mt-formula">index = (DeepSWE pass rate + Terminal-Bench 2.1 score + AutomationBench pass rate) / 3</div>
    <p>DeepSWE pass rate = tasks passed ÷ tasks graded × 100, of 113 tasks. Terminal-Bench 2.1 score = tasks solved ÷ tasks graded × 100, of 88 tasks. AutomationBench pass rate = tasks passed ÷ 300 × 100. With several attempts, a task counts with its mean over them (<a href="#attempts">Attempts</a>). Each score is rounded to one decimal before the mean, so the index can be checked from the three numbers shown. For example, a run with every task graded that passes 62 of 113 DeepSWE tasks (54.9), solves 67 of 88 Terminal-Bench 2.1 tasks (76.1) and passes 150 of the 300 AutomationBench tasks (50.0) gets an index of (54.9 + 76.1 + 50.0) / 3 = 60.33.</p>
    <p>The benchmarks are not normalized: one where models spread out more contributes more to differences in the index. However many attempts a run has, every graded task weighs the same within its benchmark.</p>

    <h3 id="coverage">Coverage and failures</h3>
    <ul>
      <li><b>Limits the model runs into count as failures.</b> A task that ends without a grade because the model ran out of time, context or output scores 0, as in normal use. An AutomationBench task still unfinished at the step cap is graded on the state it left.</li>
      <li><b>Infrastructure failures are rerun once.</b> Trials lost to problems on our side (a sandbox that died, a provider rate limit, a verifier time-out) are rerun in a separate job; when a task has several graded trials in an attempt, the last one counts. Tasks still without a reward after the rerun are ungraded: they leave the denominator, and the main page shows how many tasks of each run were graded.</li>
      <li><b>Minimum coverage.</b> A DeepSWE attempt counts once at least 110 of the 113 tasks are graded, a Terminal-Bench 2.1 attempt once at least 85 of the 88 are graded and the run has finished, and an AutomationBench attempt only once all 300 tasks are done. When an AutomationBench job reaches its time limit, the domains it did not finish are rerun in separate jobs on the same setup and joined to the attempt, each task counted once.</li>
      <li><b>Ranked</b> once the first attempt is complete on all three benchmarks. A few rows have a documented exception (index.json's <code>rank_exception</code>, or <code>deepswe_counted_failed</code> where ungraded DeepSWE tasks count as failed by our decision).</li>
      <li><b>One Terminal-Bench 2.1 task, install-windows-3.11, is left out</b> for every run. Its name contains a dot, which Hugging Face Jobs does not accept in the labels our harness gives each sandbox, so until 2026-12-19 its sandbox was refused and the task went ungraded (scored 0) in every run. The label handling is fixed, but most runs were made before the fix; rather than mix runs with and without the task, Terminal-Bench 2.1 is scored over the other 88 tasks for everyone.</li>
    </ul>

    __A:intervals__<h3 id="intervals">95% intervals</h3>
    <p>Two kinds of uncertainty matter for a score, and the index reports both.</p>
    <p><b>Run-to-run (same tasks): the whiskers on the index chart.</b> An agent run is not deterministic: run the same model on the same tasks again and its score moves by a few points. This interval says how far the run's mean score on these fixed tasks could move over further attempts. Per benchmark, half-width = t × s / √k, where k is the run's number of complete attempts on that benchmark and s is the benchmark's run-to-run standard deviation: the spread of the per-attempt scores within a run, pooled over every run with two or more complete attempts (with only one to three attempts per run, a run's own spread is too noisy to use on its own), and t the 97.5% <a href="https://en.wikipedia.org/wiki/Student%27s_t-distribution" {LINK}>Student-t</a> quantile for the pooled degrees of freedom. A run with three or more attempts whose own spread is significantly larger than the pooled one (above the 95% chi-square bound) uses its own instead, so an unusually noisy run shows it (index.json's <code>run_sd_own</code>). The three benchmarks combine as independent errors: index ± √(a² + b² + c²) / 3, with a, b and c their half-widths. A run with one attempt on each benchmark gets about ±3 index points, three attempts about ±1.7: more attempts narrow it. index.json's <code>meta</code> gives the pooled standard deviations (“run-to-run sd”); every complete attempt is pooled, as there is no machine-readable flag for a degraded attempt (tasks lost to provider errors are ungraded, not scored 0).</p>
    <p><b>Task sampling: in the hover card.</b> Each benchmark is a sample of the tasks it could have had. This wider interval says how much a score might change on a different set of similar tasks; only more tasks would narrow it, not more attempts. DeepSWE and AutomationBench use a {WILSON} for one attempt, otherwise a t-interval of the per-task means; Terminal-Bench 2.1 uses mean ± t × sd / √n over the n graded tasks' scores. The index's combines the three as √(a² + b² + c²) / 3, where a, b and c are the distances from each benchmark score to its own bound, computed separately for the lower and upper side. index.json has it as <code>index_task_ci_low</code>/<code>index_task_ci_high</code> and <code>&lt;benchmark&gt;_task_ci_low</code>/<code>_high</code>; the benchmark leaderboards show this kind for their first attempt, except the Terminal-Bench 4.1 board (below).</p>
    <p><b>Terminal-Bench 4.1 board.</b> Its whiskers are run-to-run 95% intervals too, computed the same way on its own runs: score ± t × s / √k, with k the run's complete attempts (each with ≥ 48 of 50 tasks graded) and s the run-to-run standard deviation of its per-attempt scores, pooled over every Terminal-Bench 4.1 run with two or more complete attempts (tb41.json's <code>meta</code>, “run-to-run sd”). A run with one attempt uses the same s with k = 1, so its whiskers are wider. The hover card also gives its interval over tasks (tb41.json's <code>tb41_task_ci_low</code>/<code>_high</code>).</p>
    <p>Runs are evaluated on the same tasks, so two runs can differ significantly even when their whiskers overlap. For pairwise comparisons the leaderboard uses a paired <a href="https://en.wikipedia.org/wiki/Bootstrapping_(statistics)" {LINK}>bootstrap</a> over the tasks of all three benchmarks (“Which gaps are real?” on the main page; <code>harbor_hf.ties</code> in the repository), not either interval: each draw resamples each benchmark's tasks, the same tasks for both runs, after averaging each task over its attempts.</p>

    <h3 id="provisional">Final and provisional runs</h3>
    <ul>
      <li><b>Final</b>: the run is at its model's top reasoning effort and every score in its index is a Pi run.</li>
      <li><b>Provisional</b>: the run is at a lower reasoning effort than its model's top level (its template's default, high). It is ranked, marked “prov.” in the table, until its top-effort rerun lands; the rerun then takes its place and the earlier run stays listed as an unranked extra. Where such a run's top-effort AutomationBench run has finished, its AutomationBench score comes from that run (index.json's <code>ab_effort</code>; the hover card says so), its DeepSWE and Terminal-Bench 2.1 scores from its own runs.</li>
    </ul>
    <p>Earlier DeepSWE runs on this Space used Harbor's terminus-2 agent; every quant was rerun with Pi, and the index uses only Pi runs.</p>
"""

PARAMETERS = """
    <h2 id="parameters">Testing parameters</h2>
    <dl class="mt-dl">
      <dt>Agent harness</dt><dd><a href="https://pi.dev" target="_blank" rel="noopener">Pi</a> coding agent 1.10.0: inside each task's sandbox through Harbor for DeepSWE and Terminal-Bench, and through a bridge to the simulated apps' API tools for AutomationBench.</dd>
      <dt>Context window</dt><dd>262,144 tokens, with Pi's automatic compaction when a conversation gets close (16,384 tokens reserved). Up to 32,768 output tokens per model call; on Terminal-Bench 4.1, up to 131,072 for runs launched from 2027-01-01 (earlier attempts used 32,768; a row whose per-slot serving context is smaller gets at most that).</dd>
      <dt>Reasoning effort</dt><dd>The level the run received, named in the row (e.g. "high", "max"; API rows that sent none: "provider default"). Correction, 2026-12-24: Qwen4 FP8 (API), ThinkingCap FP8 and Swift FP8 were labelled "xhigh" here, but Pi sent "high" to the model, so their runs are now labelled "high". The scores are unchanged. Pi is fixed for new runs.</dd>
      <dt>Sampling</dt><dd>As recommended on each model card (e.g. temperature 1.0, top-p 0.95 for Muse Glimmer 1.5; temperature 1 without truncation for Inkling 2 Mini); otherwise the engine's defaults for the model. The same for all three benchmarks.</dd>
      <dt>Attempts</dt><dd>One to three per benchmark, averaged per task in the index (<a href="#attempts">Attempts</a>). The benchmark leaderboards show the first attempt.</dd>
      <dt>Time limits</dt><dd>DeepSWE and Terminal-Bench 2.1: 2.5× each task's own agent and verifier time limits, since local quants generate more slowly than hosted APIs; from 2026-12-27, a single shell command in an agent's run is stopped after 30 minutes. AutomationBench: at most 50 model responses (steps) per task.</dd>
      <dt>Concurrency</dt><dd>4 tasks at a time per llama.cpp or TabbyAPI server, 16 per vLLM server. Each DeepSWE or Terminal-Bench task has its own CPU sandbox.</dd>
      <dt>Sandboxes</dt><dd>Each DeepSWE or Terminal-Bench task runs in its own container on a Hugging Face Jobs CPU instance (cpu-basic; larger for tasks that need it). The grader runs in the same container after the agent finishes. AutomationBench's simulated apps run in the evaluation job itself.</dd>
    </dl>
"""

EVALS = f"""
    <h2 id="evals">Index evaluations</h2>
    <div class="mt-card">
      <h3 id="deepswe">DeepSWE</h3>
      <dl class="mt-dl">
        <dt>Dataset</dt><dd><a href="https://huggingface.co/datasets/datacurve/deep-swe" {LINK}>datacurve/deep-swe</a> at revision <code>6d6f134</code>, all 113 tasks.</dd>
        <dt>Task</dt><dd>Implement a feature or fix in a real open-source repository from an issue-style description. Graded by hidden tests that must pass after the agent's changes.</dd>
        <dt>Implementation</dt><dd>The agent has no network access. Git history past each task's base commit is removed before the agent starts, so it cannot read the upstream solution from later commits or branches. The grader runs with network access; three broken tasks are fixed in the grading step, so the reference solutions pass all 113.</dd>
        <dt>Metric</dt><dd>Pass rate over the graded tasks of 113.</dd>
        <dt>Note</dt><dd>The official DeepSWE leaderboard uses <a href="https://github.com/SWE-agent/mini-swe-agent" {LINK}>mini-swe-agent</a>, so our scores are comparable with each other, not with that leaderboard or with model-card numbers.</dd>
        <dt>Traces</dt><dd>On the Hugging Face Hub, private for now (<a href="#traces">why</a>).</dd>
      </dl>
    </div>
    <div class="mt-card">
      <h3 id="tb21">Terminal-Bench 2.1</h3>
      <dl class="mt-dl">
        <dt>Dataset</dt><dd><a href="https://huggingface.co/datasets/harborframework/terminal-bench-2.1" {LINK}>harborframework/terminal-bench-2.1</a> at revision <code>3e235df</code>: 89 tasks, 88 scored (install-windows-3.11 left out, see <a href="#coverage">Coverage and failures</a>).</dd>
        <dt>Task</dt><dd>Hard, realistic tasks in a Linux terminal: building and debugging software, system administration, data processing, security, scientific computing. Graded by each task's test script.</dd>
        <dt>Implementation</dt><dd>The agent has internet access through a URL filter that blocks the benchmark's own sources. The grader runs unconfined, as on Docker (needed for tasks that start local process groups); the two torch-* tasks get a larger CPU sandbox so their tests fit in the time limit.</dd>
        <dt>Metric</dt><dd>Mean task reward ×100 over the graded tasks of 88.</dd>
        <dt>Traces</dt><dd>On the Hugging Face Hub, private for now (<a href="#traces">why</a>).</dd>
      </dl>
    </div>
    <div class="mt-card">
      __A:automationbench__<h3 id="automationbench">AutomationBench</h3>
      <dl class="mt-dl">
        <dt>Benchmark</dt><dd><a href="https://github.com/zapier/AutomationBench" {LINK}>AutomationBench</a> by <a href="https://zapier.com/benchmarks" {LINK}>Zapier</a> (MIT licence), at revision <code>6d21054</code> (<a href="https://github.com/zapier/AutomationBench/tree/6d210543b7a046f0f451c828cd2dadef774276eb" {LINK}>6d210543b7a0</a>).</dd>
        <dt>Task set</dt><dd>300 of its public tasks, 6 domains × 50: in each of finance, HR, marketing, operations, sales and support, the 50 tasks whose names have the lowest SHA-256 (subset digest <code>16f725b25a1b</code>). The same 300 tasks for every run.</dd>
        <dt>Task</dt><dd>A business workflow in AutomationBench's simulated apps (CRM, e-mail, calendars, spreadsheets, support desks…), done by Pi through a bridge to its api toolset (<code>api_search</code>, <code>api_fetch</code>, <code>base64_encode</code>).</dd>
        <dt>Grading</dt><dd>AutomationBench's own state assertions check the apps at the end. A task passes only if every assertion passes; partial credit (the share of assertions passed) is shown on the AutomationBench board but is not part of the index.</dd>
        <dt>Step cap</dt><dd>Pi gets at most 50 model responses (steps) per task; a task still unfinished at the cap is graded on the state it left.</dd>
        <dt>Serving</dt><dd>Self-served rows serve the model as for their other benchmarks (same engine, weights, sampling and reasoning effort). API rows run as CPU jobs on Hugging Face Jobs and call the model through Hugging Face Inference Providers; the provider can differ from their other benchmarks' (DeepSeek-V4.1-Flash (API, max) ran AutomationBench on Prime Intellect), and the index hover card names it.</dd>
        <dt>Metric</dt><dd>Pass rate over the 300 tasks (on the AutomationBench board, the first attempt with a 95% Wilson interval; in the index, the mean over attempts with the run-to-run interval above). Not comparable to AutomationBench's official leaderboard (Zapier's private task set), to Artificial Analysis's AutomationBench-AA, or to the public-set numbers in its README.</dd>
        <dt>Data</dt><dd>Only aggregate scores are published (<a href="automationbench.json">automationbench.json</a>, the board's first attempts; <a href="index.json">index.json</a>, the index's mean over attempts), no task contents, prompts or transcripts.</dd>
      </dl>
    </div>
"""


def tb41_list() -> str:
    names = [ln.strip() for ln in TB41_SUBSET.read_text().splitlines() if ln.strip() and not ln.startswith("#")]
    assert len(names) == 50, f"{TB41_SUBSET}: {len(names)} tasks, not 50"
    return '<ol class="mt-cols">' + "".join(f"<li><code>{n}</code></li>" for n in names) + "</ol>"


ADDITIONAL = f"""
    <h2 id="additional">Additional evaluations</h2>
    <p>Shown as separate leaderboards on the main page, not part of the index:</p>
    <div class="mt-tw"><table class="mt-t">
      <thead><tr><th>Evaluation</th><th>Tasks</th><th>Attempts</th><th>Harness</th><th>Notes</th></tr></thead>
      <tbody>
        <tr><td><a href="https://huggingface.co/datasets/harborframework/terminal-bench" {LINK}>Terminal-Bench 4.1</a></td><td class="n">50</td><td class="n">up to 3</td><td>Pi 1.10.0</td><td>A fixed 50-task subset of v4.1.0 (<a href="#tb41-subset">which tasks</a>), at the benchmark's own time limits and up to 131,072 output tokens per model call (from 2027-01-01; earlier attempts 32,768), for runs with a Terminal-Bench 2.1 score of at least 20%. Every run shown by default gets three attempts at its top reasoning effort. A run shows once its first attempt has ≥ 48 of 50 tasks graded, and a repeat counts once it has ≥ 48 of 50 too; a task's score is the mean over its counted attempts. Candidate for a future index version.</td></tr>
      </tbody>
    </table></div>
    <p>The AutomationBench, DeepSWE and Terminal-Bench 2.1 leaderboards show each run's first attempt on those benchmarks. <a href="https://huggingface.co/datasets/google/physical-engineerings-last-exam" {LINK}>PLE (Physical-Engineering&#39;s Last Exam)</a> runs are paused and its leaderboard is no longer shown; its data stays in <a href="ple.json">ple.json</a>.</p>
    <h3 id="tb41-subset">Terminal-Bench 4.1 task subset</h3>
    <p>Terminal-Bench 4.1 (v4.1.0) has 66 tasks. 16 of them cannot run in Hugging Face Jobs sandboxes: 11 need a multi-container (docker-compose) environment, 2 exceed the sandboxes' resource limits and 3 need a GPU. Every run uses the other 50, listed in <code>harbor_hf/benchmarks/subsets/terminal-bench-4.1-50.txt</code> in the repository:</p>
    __TB41__
"""

SHOWN = f"""
    <h2 id="shown">Which models are shown, and why</h2>
    <p>We evaluate more runs than the charts show. A model often comes in many quants, from its developer and from community quantizers, and several of them score the same within noise. These rules decide what is drawn by default, what is ranked and what is only available behind the “Show hidden quants” toggle. They are the same on every leaderboard, so a model shows the same quants everywhere.</p>

    <h3 id="shown-when">When a run appears</h3>
    <ul>
      <li><b>On a benchmark's leaderboard and charts</b> as soon as its evaluation there is complete: at least 110 of the 113 DeepSWE tasks graded, 85 of the 88 Terminal-Bench 2.1 tasks, all 300 AutomationBench tasks, or 48 of the 50 Terminal-Bench 4.1 tasks of its first attempt. There is no cutoff: every run that is not hidden is drawn (the bar charts scroll sideways).</li>
      <li><b>In the index</b> once all three benchmarks are complete. Until then it has no index score and no rank, but its finished benchmarks are already on their own leaderboards.</li>
    </ul>

    __A:shown-effort__<h3 id="shown-effort">Top reasoning effort</h3>
    <p>Each model is ranked at the highest reasoning effort its developer officially supports, every quant of a model at the same level (<a href="#principles">Principles</a>). A run at a lower level is ranked as provisional only until its top-effort rerun is in (<a href="#provisional">Final and provisional runs</a>); the top-effort run then takes its place, and the lower-level run is hidden on every leaderboard where the top-effort run has a score.</p>

    __A:shown-quants__<h3 id="shown-quants">Which quants are kept</h3>
    <p>The ranking keeps one set of runs per model. Quants of the same weights are compared with each other, whoever made them (the model's developer, Unsloth, community quantizers) and whichever engine serves them, each at its ranked reasoning effort:</p>
    <ul>
      <li><b>Smaller wins a tie.</b> If a smaller quant scores the same as a larger one, or better, the smaller one is shown and the larger one is hidden. “The same” means the paired bootstrap over the tasks both runs were graded on cannot tell them apart on the index (the 95% interval of the difference includes zero), and the smaller quant is not significantly worse on any of the three benchmarks.</li>
      <li><b>A larger quant is shown only if it is significantly better</b> than every smaller quant of its model that is shown.</li>
      <li><b>Near-equal sizes.</b> Quants within 5% of each other in size (weights GB) count as the same size; we keep the one with more attempts, then the llama.cpp one, then the developer's official release.</li>
      <li><b>Fine-tunes</b> are compared with their own quants, and a fine-tune is hidden when it does no better than a quant of its base model of the same size or smaller. A fine-tune smaller than every shown quant of its base model stays.</li>
      <li><b>Copies.</b> A quant that is a lossless copy of the developer's own release is hidden in favour of the release.</li>
      {LI_ALWAYS}
    </ul>
    <p>Each board also hides a larger quant that a paired bootstrap over that board's own tasks puts no better than a smaller shown quant of the same model. Runs left out of the ranking for an earlier decision are hidden the same way: quants pruned on 2026-12-28 (outside the top 30, more than 5 index points from the memory, time and cost frontiers, and not their model's best run), quants we chose to skip, and fine-tunes that scored no better than their base model's quants. index.json lists the runs it leaves out with the reason.</p>
    <p>Hiding a run is a decision we take by hand, checked against these rules; the scores of hidden runs are never changed or deleted.</p>

    <h3 id="shown-hidden">Hidden and removed runs</h3>
    <ul>
      {LI_HIDDEN}
      <li><b>Removed runs</b> are not shown at all, not even with the toggle: for example a model whose runs scored very low and whose licence allows evaluation only, and a lower-effort run superseded by the same quant at its top effort. A run can also be removed from one view only, such as the index, while it has no complete score for one of the index's benchmarks.</li>
      <li>Every hidden or removed run keeps its data: the JSON files on this Space list them under <code>hidden_rows</code>, with <code>hidden_level</code> (“filter” or “removed”) and <code>hidden_reason</code>.</li>
      <li><b>At the v0.3 launch (2026-12-31)</b> two runs left the ranking: Muse-Glimmer-1.5-30B Ora 2.5bpw (llama.cpp, xhigh), the file as first published (it was replaced under the same name by a file of the same size, which has its own row, Muse-Glimmer-1.5-30B Ora 2.5bpw v2 (llama.cpp, xhigh)), and NemoChonk-Nano-95B-A7B UD-Q4_K_XL (llama.cpp, max) (tied with the smaller NemoChonk-Nano-95B-A7B GSQ-RCO IQ2_XXS (llama.cpp, max)). Both stay behind the toggle with their reason.</li>
    </ul>

    <h3 id="shown-damage">Quantization damage</h3>
    <p>A smaller quant is normally preferred, but one that scores far below its model's larger quant and shows signs of quantization damage in its traces is hidden instead. Gemma 4 31B UD-IQ3_XXS (llama.cpp) is hidden this way, on every board and in the index, labelled “far below the Q4_K_XL”: its traces show far more failed edits than those of Gemma 4 31B UD-Q4_K_XL (llama.cpp), and dropped letters in identifiers.</p>

    <h3 id="shown-8bit">8-bit quants</h3>
    <p>No 8-bit quant (GGUF Q8_0 and Q8_K_XL, FP8, INT8) we tested beat its own model's 4-bit-or-smaller quant meaningfully, so since 2026-12-29 we add no new 8-bit quants. The 8-bit runs made before then keep their scores and stay on the leaderboards unless another rule hides them. A fine-tune whose only run is 8-bit keeps it. API rows are not affected.</p>
"""

ATTEMPTS = """
    __A:attempts__<h2 id="attempts">Attempts</h2>
    <p>An agent run is not deterministic: the same model on the same tasks scores a few points differently from one attempt to the next (typically about 3 points on DeepSWE or Terminal-Bench 2.1). That is why runs get up to three attempts per benchmark: repeats went to the top 30 of the index first, and every run shown by default is now queued for three.</p>
    <ul>
      <li><b>DeepSWE and Terminal-Bench 2.1</b>: a repeat counts once at least 110 of the 113, or 85 of the 88, tasks are graded (an unfinished repeat would be skewed towards the tasks that end early). A task's score is its mean over the attempts that graded it, and the benchmark's score the mean over its graded tasks.</li>
      <li><b>AutomationBench</b>: an attempt counts only once all 300 tasks are done. Every attempt has the same 300 tasks, so the score is the mean of the attempts' pass rates.</li>
      <li><b>Terminal-Bench 4.1</b> (not in the index): a repeat counts at 48 of 50 tasks graded, as the first attempt.</li>
    </ul>
    <p>The benchmark leaderboards show the first attempt; the index uses every complete attempt, so it can differ from the mean of the board scores. The whiskers on the index chart show the run-to-run variation as a 95% interval (<a href="#intervals">how</a>). Runs a few points apart can still be tied: the paired bootstrap on the main page (“Which gaps are real?”) says which differences are significant.</p>
"""

SERVING = """
    <h2 id="serving">Models, serving and hardware</h2>
    <ul>
      <li><b>GGUF quants</b> are served with llama.cpp (one recent build for all runs; a newer build where a model needs it), 4 parallel slots.</li>
      <li><b>EXL3 quants</b> are served with TabbyAPI (ExLlamaV3) on one RTX PRO 6000.</li>
      <li><b>FP8 and NVFP4 checkpoints</b> are served with vLLM.</li>
      <li><b>API rows</b> (grey in the charts) call the model's original weights through <a href="https://huggingface.co/docs/inference-providers/en/index" target="_blank" rel="noopener">Hugging Face Inference Providers</a>, as a reference for what the quants lose. They are ranked like any other row and never left out by the quant rules.</li>
      <li>Self-served models run on NVIDIA <a href="https://www.nvidia.com/en-us/data-center/h200/" target="_blank" rel="noopener">H200</a> (141 GB) or <a href="https://www.nvidia.com/en-us/products/workstations/professional-desktop-gpus/rtx-pro-6000/" target="_blank" rel="noopener">RTX PRO 6000</a> (96 GB) GPUs on Hugging Face Jobs, 1–4 GPUs per job depending on the model's size. The hardware does not change scores, only speed and cost.</li>
    </ul>

    <h2 id="metrics">Cost, time, tokens and memory</h2>
    <ul>
      <li><b>Cost per task</b>: for self-served runs, the GPU time of every job in the run (including reruns and idle time at the end of a job) at $5 per H200-hour and $2.75 per RTX PRO 6000-hour, divided by the number of tasks. For API runs, the recorded tokens at the provider's listed prices. CPU sandboxes are the same for every run and are left out. The index charts use the run's DeepSWE cost; the AutomationBench board uses the run's AutomationBench jobs over its 300 tasks.</li>
      <li><b>Time per task</b>: mean agent wall-clock minutes per task, from the traces.</li>
      <li><b>Output tokens</b>: totals reported by the serving engine or API; the reasoning share is estimated by tokenizing each step's reasoning and answer text with the model's own tokenizer.</li>
      <li><b>Minimum memory</b>: what one request at the full 262,144-token context needs: the weights (without input tables that llama.cpp keeps in system RAM), the KV cache at that context and about 1.5 GB of compute buffers. Shown as VRAM and as unified memory (for Macs, which by default let the GPU use about 75% of RAM).</li>
    </ul>

    <h2 id="traces">Traces and data</h2>
    <ul>
      <li>Traces of every trial (agent messages, tool calls, sandbox logs, grader output, per-run results) are stored in datasets on the Hugging Face Hub, but are <b>private for now</b>. They contain the benchmarks' task files, tests and the agents' solutions: publishing them could leak test data into future training sets (data contamination), and would redistribute benchmark content beyond what the datasets' licenses and access terms allow (DeepSWE, Terminal-Bench 4.1 and PLE are gated on the Hub). We plan to release them in a form that respects both. AutomationBench's per-task results are kept private too; only aggregate scores are published.</li>
      <li>Index and leaderboard data on this Space: <a href="index.json">index.json</a> (index, both intervals, attempts, final/provisional status, runs left out and why), <a href="ties.json">ties.json</a> (the paired comparisons), <a href="results.json">results.json</a> (DeepSWE runs with cost, time, tokens and memory), <a href="tb21.json">tb21.json</a> and <a href="tb41.json">tb41.json</a> (Terminal-Bench runs and their job lists), <a href="automationbench.json">automationbench.json</a> (AutomationBench first attempts) and <a href="speed.json">speed.json</a>.</li>
      <li>Evaluation code, benchmark profiles and the job queue: <a href="https://github.com/NielsRogge/harbor-hf-jobs" target="_blank" rel="noopener">harbor-hf-jobs</a>.</li>
    </ul>
"""

HISTORY = """
    <h2 id="history">Version history</h2>
    <div class="mt-tw"><table class="mt-t">
      <thead><tr><th>Version</th><th>Date</th><th>Changes</th></tr></thead>
      <tbody>
        <tr><td>v0.3</td><td>2026-12-31</td><td>Adds AutomationBench (300 public tasks, Pi): DeepSWE, Terminal-Bench 2.1 and AutomationBench, a third each, each the mean over a run's complete attempts (up to three). The official version, no longer a preview. The index chart's whiskers are run-to-run 95% intervals on the fixed tasks; the task-sampling intervals move to the hover card. The ranking keeps one set of runs per model: the tie test between quants of a model covers the index and all three benchmarks, and quants pruned, tied, skipped or dropped are left out of the ranking (their scores stay behind the toggle). Each model at its top reasoning effort; a provisional row takes its AutomationBench score from its top-effort run where that is done. At launch, Gemma 4 31B UD-IQ3_XXS (llama.cpp) is hidden from the index as on the boards, and Muse-Glimmer-1.5-30B Ora 2.5bpw (llama.cpp, xhigh) (the first-published file) and NemoChonk-Nano-95B-A7B UD-Q4_K_XL (llama.cpp, max) are dropped. Terminal-Bench 4.1, still a separate board, gets three attempts for every run shown by default.</td></tr>
        <tr><td>v0.2 preview</td><td>2026-12-28</td><td>Same benchmarks and weights (50% DeepSWE + 50% Terminal-Bench 2.1, Pi). Each model is ranked at the highest reasoning effort its developer officially supports, every quant of a model at the same level, and every row names the level it ran at. Rows that ran at a lower level stay ranked, marked provisional, until their rerun at the top level lands; the rerun then takes their place and they stay on the benchmark boards as unranked extras. First top-level rerun ranked: DeepSeek-V4.1-Flash FP8 (API) at max. 95% intervals over tasks (Wilson for DeepSWE, t-interval for Terminal-Bench 2.1).</td></tr>
        <tr><td>v0.1 preview</td><td>2026-12-20</td><td>50% DeepSWE (113 tasks) + 50% Terminal-Bench 2.1 (88 tasks), both with Pi. Methodology page modelled on Artificial Analysis'. Replaces the DeepSWE-only index (terminus-2) previously shown on this Space. Every run with both scores is ranked; runs whose DeepSWE score is not yet a Pi run are marked provisional.</td></tr>
      </tbody>
    </table></div>
"""


def _anchors(html: str) -> str:
    """__A:<id>__ markers -> alias spans for every ALIASES entry landing on <id>."""
    def sub(m):
        return "".join(f'<span class="mt-anchor" id="{a}"></span>' for a, t in ALIASES.items() if t == m[1] and a != t)
    return re.sub(r"__A:([\w-]+)__", sub, html)


# The site header on narrow phones (2026-12-31): on an iPhone 13 (390 px) the "GitHub" button ended at 400.5 px, so
# methodology.html scrolled 11 px sideways. index.html already set the brand to 20 px below 420 px (and fit there with 12 px
# to spare), methodology.html did not. This rule gives both pages that 20 px brand and lets the brand text shorten with an
# ellipsis instead of pushing the nav out on still narrower screens (360 px); the nav and its button keep their size.
HEADER_FIT_MARK = "<!-- header-fit: scripts/space_methodology_v03.py -->"
HEADER_FIT = (HEADER_FIT_MARK + "\n<style>\n  @media (max-width: 420px) {\n"
              "    .hf-brand { font-size: 20px; min-width: 0; }\n"
              "    .hf-brand span { min-width: 0; overflow: hidden; text-overflow: ellipsis; }\n"
              "    .hf-nav { flex: none; }\n"
              "    .hf-cta { white-space: nowrap; }\n  }\n</style>\n")


def fit_header(html: str, name: str = "page") -> str:
    """Add HEADER_FIT before </head> (idempotent: a page that has it, or has no site header, is returned unchanged)."""
    if HEADER_FIT_MARK in html or 'class="hf-header"' not in html:
        return html
    if html.count("</head>") != 1:
        raise SystemExit(f"{name}: the hf-header page needs exactly one </head> for the header rule")
    return html.replace("</head>", HEADER_FIT + "</head>")


def main_html() -> str:
    """The page's <main> element."""
    body = (INTRO + PRINCIPLES + CALCULATION + PARAMETERS + EVALS + ADDITIONAL.replace("__TB41__", tb41_list())
            + SHOWN + ATTEMPTS + SERVING + HISTORY)
    return ('<main class="hf-main">\n' + DOC_MARK + "\n" + MARK + "\n" + STYLE + '\n<div class="mt">\n' + TOC
            + '\n  <article class="mt-body">\n' + _anchors(body) + "  </article>\n</div>\n\n</main>\n")


def render(html: str) -> str:
    """The live methodology.html with its <main> replaced by the v0.3 document. The <head>, header, nav and footer are kept;
    the old version-switch script after </main> is dropped (nothing on the page depends on index.json's version now)."""
    i, j = html.find('<main class="hf-main">'), html.find("</main>")
    if i < 0 or j < i:
        raise SystemExit('methodology.html: no <main class="hf-main"> ... </main>')
    tail = html[j + len("</main>"):].lstrip("\n")
    tail = re.sub(re.escape(MARK) + r"\s*<script>.*?</script>\s*", "", tail, flags=re.S)
    return fit_header(html[:i] + main_html() + tail, "methodology.html")


def problems(html: str) -> list[str]:
    """Why `html` is not the v0.3 page (empty if it is)."""
    out = []
    if DOC_MARK not in html:
        out.append("not rendered by scripts/space_methodology_v03.py")
    if 'class="hf-header"' in html and HEADER_FIT_MARK not in html:
        out.append("no narrow-phone header rule (fit_header)")
    ids = re.findall(r'\bid="([^"]+)"', html)
    out += [f"duplicate id {i}" for i in sorted({i for i in ids if ids.count(i) > 1})]
    for href in re.findall(r'href="#([^"]+)"', html):
        if href not in ids:
            out.append(f"link to missing #{href}")
    for need in ("index", "coverage", "tb41-subset", "intervals", "v03-intervals", "automationbench", "shown", "attempts",
                 "history", *ALIASES):
        if need not in ids:
            out.append(f"missing id {need}")
    hist = html.find('<h2 id="history">')
    text = re.sub(r"<[^>]+>", " ", html[:hist] if hist >= 0 else html)
    if "v0.2" in text or "v0.1" in text:
        out.append("v0.1/v0.2 mentioned outside the version history")
    if "preview" in text.replace("no longer a preview", "").lower():
        out.append('"preview" outside the version history')
    if "data-index-v03" in html or "data-v03-text" in html:
        out.append("v0.2/v0.3 switch attributes left")
    return out


def main(argv: list[str]) -> int:
    if len(argv) == 3 and argv[0] == "render":
        out = render(Path(argv[1]).read_text(encoding="utf-8"))
        bad = problems(out)
        if bad:
            raise SystemExit("\n".join(bad))
        Path(argv[2]).write_text(out, encoding="utf-8")
        print(f"{argv[2]}: methodology v0.3 ({len(out)} bytes)")
        return 0
    if len(argv) == 2 and argv[0] == "check":
        bad = problems(Path(argv[1]).read_text(encoding="utf-8"))
        for b in bad:
            print(f"{argv[1]}: {b}")
        return 1 if bad else 0
    print(__doc__, file=sys.stderr)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
