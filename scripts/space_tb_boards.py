#!/usr/bin/env python3
"""Add the Terminal-Bench 2.1 and 4.1 leaderboards to the Local LLM Leaderboard Space's index.html, and publish.

The Space's page (OpenEvals/local-llm-leaderboard) is edited by several sessions, so this is a patch applied
at anchors of the current index.html, not a copy of it: two sections after the PLE leaderboard, a note per
board, and the JS that loads tb21.json / tb41.json (built by scripts/build_tb_json.py) as datasets of their
own. Applying it to a page that already has it changes nothing.

    python3 scripts/space_tb_boards.py patch IN.html OUT.html
    python3 scripts/space_tb_boards.py publish tb21.json tb41.json   # HEAD -> patch -> one commit, retried if HEAD moves
"""
import re, sys, tempfile

SPACE = "OpenEvals/local-llm-leaderboard"
MARK = "<!-- tb-boards -->"
BOARDS = [
    ("tb21", "lbTb21", "Terminal-Bench 2.1", "Terminal-Bench 2.1, 88 tasks",
     "Share of 88 of Terminal-Bench 2.1's 89 terminal tasks solved (%) · Pi agent, 1 attempt per task · Whiskers: 95% interval over the tasks · Higher is better"),
    ("tb41", "lbTb41", "Terminal-Bench 4.1", "Terminal-Bench 4.1, 50 tasks",
     "Share of a fixed 50-task subset of Terminal-Bench 4.1 solved (%) · Pi agent, 1–2 attempts per task (mean over attempts) · Whiskers: 95% interval over the tasks · Higher is better"),
]

CSS = """
  .ds-tb-status { margin-top: 10px; }
  .ds-tb-status details { margin-top: 4px; }
  .ds-tb-status summary { cursor: pointer; color: var(--color-fg); }
  .ds-tb-status ul { margin: 6px 0 0; padding-left: 18px; columns: 2 280px; column-gap: 24px; }
  .ds-tb-status li { margin: 2px 0; break-inside: avoid; }
  .ds-tb-status .ds-tb-n { font-variant-numeric: tabular-nums; color: var(--color-fg-muted); }"""

SECTIONS = "".join(f"""
  <section class="ds-card ds-lb" id="{b}-leaderboard" data-embeddable data-foot="Local LLM Leaderboard · {foot} · huggingface.co/spaces/OpenEvals/local-llm-leaderboard">
    <div class="ds-cardhead"><h2>{title} Leaderboard</h2><div class="ds-pick" data-for="{draw}"></div></div>
    <p class="ds-sub">{sub}</p>
    <p class="ds-lb-key"><i></i>API run (reference only)</p>
    <div class="ds-chart" data-draw="{draw}" data-source="{b}"></div>
    <div class="ds-sub ds-tb-status" data-tb-status="{b}"></div>
  </section>
""" for b, draw, title, foot, sub in BOARDS)

NOTES = """
      <li>Terminal-Bench 2.1 leaderboard: <a href="https://huggingface.co/datasets/harborframework/terminal-bench-2.1" target="_blank" rel="noopener">Terminal-Bench 2.1</a> (revision 3e235df), run with the Pi agent (Pi 1.10.0) in Hugging Face Jobs sandboxes, one attempt per task, 262,144-token context, 2.5× the time limits, default reasoning effort unless the name says otherwise. install-windows-3.11 is left out for every run (a sandbox bug kept it from starting before 2026-12-19), so the score is the share of the other 88 tasks solved, over the tasks that were graded: a run out of time, context or output counts as a failure, a task lost to an infrastructure failure is left out. A run shows once at least 85 of the 88 tasks are scored and it has finished; until then it is listed under the chart. Whiskers are 95% intervals over the n graded tasks (mean ± t × sd/√n). Each run's name matches its quant's row in the charts above (hover a column for its DeepSWE pass rate). Data: <a href="tb21.json" target="_blank" rel="noopener">tb21.json</a>.</li>
      <li>Terminal-Bench 4.1 leaderboard: a fixed 50-task subset of <a href="https://huggingface.co/datasets/harborframework/terminal-bench" target="_blank" rel="noopener">Terminal-Bench 4.1</a> (v4.1.0) that HF Jobs sandboxes can run, with the Pi agent (Pi 1.10.0), 262,144-token context and the benchmark's own time limits. Each run gets two attempts per task: a task's score is the mean over its finished attempts, and the board shows a run as soon as its first attempt is done (at least 48 of 50 tasks scored), so its score moves as the second attempt lands (hover a column for how many tasks have both). The score is over the tasks that were graded: a run out of time, context or output counts as a failure, a task lost to an infrastructure failure is left out. Whiskers are 95% intervals over the graded tasks. Earlier TB 4.1 runs with terminus-2 or mini-swe-agent are not on this board. Data: <a href="tb41.json" target="_blank" rel="noopener">tb41.json</a>.</li>"""

HEAD_FETCH = """
    // Terminal-Bench leaderboards (tb21.json, tb41.json): rows of their own, each linked to its quant's results.json row by deepswe_model.
    const TB_BOARDS = ['tb21', 'tb41'], tbRows = {};
    const tbs = Promise.all(TB_BOARDS.map((b) => fetch(b + '.json').then((r) => r.ok ? r.json() : {rows: []}).catch(() => ({rows: []}))));
    window.dsTbMeta = {};"""

HEAD_MERGE = """
      return tbs.then((ts) => ts.forEach((t, i) => {
        const ds = new Map(rows.map((r) => [r.model, r]));
        tbRows[TB_BOARDS[i]] = (t.rows || []).map((x) => { const b = x.deepswe_model && ds.get(x.deepswe_model); return {...(b || {}), ...x, deepswe: b || null}; });
        window.dsTbMeta[TB_BOARDS[i]] = t.meta || [];
      }));"""

DRAW = r"""
  // Terminal-Bench leaderboards: columns as the DeepSWE and PLE ones, drawn from tb21.json / tb41.json (DS_SRC);
  // their tooltip tells the TB score, tasks and attempts, and the DeepSWE pass rate of the same quant.
  const dsTip0 = window.dsTip;
  window.dsTip = (el) => {
    const t = dsTip0(el), b = el.dataset && DS_SRC[el.dataset.draw];
    if (!b) return t;
    const f1 = d3.format('.1f'), f0 = d3.format('.0f');
    return {...t, show(ev, d) {
      t.show(ev, d);
      const tip = [...el.children].find((c) => c.classList.contains('ds-tip'));
      if (!tip) return;
      const link = tip.querySelector('.ds-tip-link');
      tip.replaceChildren();
      const add = (tag, text) => { const n = document.createElement(tag); n.textContent = text; tip.appendChild(n); return n; };
      const line = (text) => { add('div', '').appendChild(document.createElement('span')).textContent = text; };
      add('strong', d.model);
      line(`${b === 'tb21' ? 'Terminal-Bench 2.1' : 'Terminal-Bench 4.1'} score ${f1(d[b + '_score'])}, 95% interval ${f0(d[b + '_ci_low'])}–${f0(d[b + '_ci_high'])}`);
      line(`${d[b + '_scored']} of ${d[b + '_total']} tasks scored` + (b === 'tb41' ? (d.tb41_attempts > 1 ? `, ${d.tb41_scored_r2} with 2 attempts` : ', 1 attempt') + (d.tb41_r2_running ? ' (second attempt running)' : '') : '') + (d[b + '_status'] === 'rerunning' ? ' (some tasks being re-graded)' : ''));
      if (d.deepswe && d.deepswe.pass_rate != null) line(`DeepSWE pass rate ${f1(d.deepswe.pass_rate)}% (${d.deepswe.passed}/${d.deepswe.graded_tasks ?? d.deepswe.total}, ${d.deepswe.harness === 'Pi' ? 'Pi' : 'terminus-2'})`);
      if (d.deepswe && d.deepswe.ple_score != null) line(`PLE score ${f1(d.deepswe.ple_score)}`);
      line(d.serving + (d.file_gb ? `, ${f1(d.file_gb)} GB` : ''));
      if (link) tip.appendChild(link);
      const box = el.getBoundingClientRect();
      let x = ev.clientX - box.left + 12, y = ev.clientY - box.top + 12;
      const w = tip.offsetWidth, h = tip.offsetHeight;
      if (x + w > box.width) x = Math.max(0, ev.clientX - box.left - w - 12);
      if (y + h > box.height) y = Math.max(0, box.height - h);
      tip.style.left = x + 'px'; tip.style.top = y + 'px';
    }};
  };
  // Under the chart: when the data was built, and the runs without a score yet (still running, or finished short of the minimum).
  const dsTbStatus = (el, b) => {
    const card = el.closest('.ds-card'), host = card && card.querySelector(`[data-tb-status="${b}"]`), d = dash.data(b);
    if (!host || d.status !== 'ok') return;
    const meta = Object.fromEntries((window.dsTbMeta[b] || []).map((m) => [m.label, m.value]));
    const wait = d.data.filter((r) => r[b + '_score'] == null);
    const n = (s) => wait.filter((r) => r[b + '_status'] === s).length;
    const parts = [`${d.data.length - wait.length} runs scored`, ...[['running', 'running'], ['incomplete', 'finished short of the minimum, to rerun'], ['queued', 'queued']].filter(([s]) => n(s)).map(([s, t]) => `${n(s)} ${t}`)];
    host.replaceChildren(document.createTextNode((meta.updated ? `Updated ${meta.updated} · ` : '') + parts.join(' · ')));
    if (!wait.length) return;
    const det = document.createElement('details'), sum = document.createElement('summary'), ul = document.createElement('ul');
    sum.textContent = 'Runs without a score yet';
    wait.forEach((r) => {
      const li = document.createElement('li'), s = document.createElement('span');
      s.className = 'ds-tb-n';
      s.textContent = ` ${r[b + '_status']}, ${b === 'tb41' ? (r.tb41_scored_r1 || 0) : r[b + '_scored']}/${r[b + '_total']} scored`;
      li.append(document.createTextNode(r.model), s); ul.appendChild(li);
    });
    det.append(sum, ul); host.appendChild(det);
  };
  [['tb21', 'lbTb21', 'Terminal-Bench 2.1'], ['tb41', 'lbTb41', 'Terminal-Bench 4.1']].forEach(([b, n, name]) => dsDraw(n, (el) => {
    dsLeaderboard(el, {field: b + '_score', lo: b + '_ci_low', hi: b + '_ci_high', fmt: (v, wide) => d3.format(wide ? '.1f' : '.0f')(v), label: `${name} leaderboard: share of tasks solved per run as columns, highest first, with 95% intervals`});
    dsTbStatus(el, b);
  }));"""


def sub1(s, old, new, what):
    if s.count(old) != 1:
        raise SystemExit(f"anchor for {what} found {s.count(old)} times; index.html changed shape, update the patch")
    return s.replace(old, new)


def patch(s):
    if MARK in s:
        return s
    s = sub1(s, "  .ds-lb .ds-chart { overflow-x: auto; overflow-y: hidden; }", "  .ds-lb .ds-chart { overflow-x: auto; overflow-y: hidden; }" + CSS, "CSS")
    a = "const ple = fetch('ple.json').then((r) => r.ok ? r.json() : {rows: []}).catch(() => ({rows: []}));"
    s = sub1(s, a, a + HEAD_FETCH, "head fetch")
    a = "rows = d.rows.map((r) => ({...r, ...(byModel.get(r.model) || {})}));"
    s = sub1(s, a, a + HEAD_MERGE, "head merge")
    a = "if (name === 'results') return {status: 'ok', data: rows};"
    s = sub1(s, a, a + "\n        if (tbRows[name]) return {status: 'ok', data: tbRows[name]};", "dash.data")
    m = re.search(r"const RANK_FIELD = \{([^}]*)\};[^\n]*", s)
    if not m:
        raise SystemExit("anchor for RANK_FIELD not found")
    s = s[:m.start()] + (f"const RANK_FIELD = {{{m.group(1)}, lbTb21: 'tb21_score', lbTb41: 'tb41_score'}};   // charts ranked by another score than the DeepSWE pass rate\n"
                         f"  const DS_SRC = {{lbTb21: 'tb21', lbTb41: 'tb41'}};   // charts drawn from another dataset than results.json") + s[m.end():]
    s = sub1(s, "const d = dash.data('results');\n    if (d.status === 'ok') { st.off = defaultOff(n, d.data); st.init = true; }",
             "const d = dash.data(DS_SRC[n] || 'results');\n    if (d.status === 'ok') { st.off = defaultOff(n, d.data); st.init = true; }", "ensureInit")
    s = sub1(s, "window.dsData = (el) => {\n    const d = dash.data('results');",
             "window.dsData = (el) => {\n    const d = dash.data((el && el.dataset && DS_SRC[el.dataset.draw]) || 'results');", "dsData")
    s = sub1(s, "document.querySelectorAll('.ds-pick').forEach((host) => buildPicker(host, d.data));",
             "document.querySelectorAll('.ds-pick').forEach((host) => buildPicker(host, DS_SRC[host.dataset.for] ? (dash.data(DS_SRC[host.dataset.for]).data || []) : d.data));", "pickers")
    m = re.search(r"\n  dsDraw\('lbPle', [^\n]*", s)
    if not m:
        raise SystemExit("anchor for the lbPle draw not found")
    s = s[:m.end()] + DRAW + s[m.end():]
    i = s.find('id="ple-leaderboard"')
    j = s.find("</section>", i)
    if i < 0 or j < 0:
        raise SystemExit("PLE section not found")
    j += len("</section>")
    s = s[:j] + "\n  " + MARK + SECTIONS.rstrip("\n") + s[j:]
    i = s.find("<li>PLE score:")
    j = s.find("</li>", i)
    if i < 0 or j < 0:
        raise SystemExit("PLE note not found")
    j += len("</li>")
    s = s[:j] + NOTES + s[j:]
    return s


def publish(jsons):
    import os
    from huggingface_hub import CommitOperationAdd, HfApi, hf_hub_download
    assert SPACE.startswith("OpenEvals/")
    api = HfApi()
    for attempt in range(5):
        head = api.space_info(SPACE).sha
        with tempfile.TemporaryDirectory() as tmp:
            src = open(hf_hub_download(SPACE, "index.html", repo_type="space", revision=head, local_dir=tmp)).read()
            new = patch(src)
            ops = [CommitOperationAdd(path_in_repo=os.path.basename(p), path_or_fileobj=p) for p in jsons]
            if new != src:
                ops.append(CommitOperationAdd(path_in_repo="index.html", path_or_fileobj=new.encode()))
            try:
                info = api.create_commit(repo_id=SPACE, repo_type="space", parent_commit=head, operations=ops,
                                         commit_message="Terminal-Bench 2.1 and 4.1 leaderboards (Pi): " + ", ".join(os.path.basename(p) for p in jsons)
                                         + (" and their sections" if new != src else ""))
                print(f"parent {head} -> {info.oid}")
                return info.oid
            except Exception as ex:   # HEAD moved: start again from the new HEAD
                print(f"attempt {attempt + 1}: {ex}", file=sys.stderr)
    raise SystemExit("gave up after 5 attempts")


if __name__ == "__main__":
    if sys.argv[1] == "patch":
        out = patch(open(sys.argv[2]).read())
        open(sys.argv[3], "w").write(out)
    elif sys.argv[1] == "publish":
        publish(sys.argv[2:])
    else:
        raise SystemExit(__doc__)
