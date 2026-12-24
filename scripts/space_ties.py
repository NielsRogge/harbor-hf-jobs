#!/usr/bin/env python3
"""Show on the Local LLM Leaderboard Space which gaps between neighbouring rows are real, and publish.

Adds one section before "All runs" to the current index.html: the index ranking, each row with its paired
95% interval against the next row and against the next quant of the same base model. It draws ties.json
(built by harbor_hf/ties.py) and nothing else, so it doesn't depend on the page's other data or scripts.
It is a list of its own because "All runs" can be sorted by any column, where "next row" changes meaning.
Applying it to a page that already has it replaces the section.

    python3 scripts/space_ties.py patch IN.html OUT.html
    python3 scripts/space_ties.py publish ties.json   # HEAD -> patch -> one commit, retried if HEAD moves
"""
import json, os, re, sys, tempfile

SPACE = "OpenEvals/local-llm-leaderboard"
START, END = "<!-- index-ties -->", "<!-- /index-ties -->"
ANCHOR = '<div class="ds-cardhead"><h2>All runs</h2>'

SECTION = START + r"""
  <section class="ds-card" id="index-ties">
    <style>
      #index-ties .tie-scroll { overflow: auto; max-height: 640px; margin-top: 12px; }
      #index-ties table { width: 100%; border-collapse: collapse; font-size: 14px; }
      #index-ties th, #index-ties td { text-align: left; vertical-align: top; padding: 8px 12px 8px 0; border-bottom: 1px solid var(--cds-chart-grid, #8884); }
      #index-ties th { font-weight: 600; white-space: nowrap; }
      #index-ties .tie-num { text-align: right; font-variant-numeric: tabular-nums; }
      #index-ties .tie-tied { color: var(--color-fg-muted, #6b7280); }
      #index-ties .tie-tied b { font-weight: 400; }
      #index-ties small { display: block; color: var(--color-fg-muted, #6b7280); font-size: 12px; }
    </style>
    <div class="ds-cardhead"><h2>Which gaps are real?</h2></div>
    <p class="ds-sub">The index ranking, with each row compared to the one below it on the same tasks. “Ahead” means the 95% interval of the difference is above zero. “Tied” means it includes zero, so these runs can't tell which of the two is better. Repeat attempts are averaged per task. Neighbours are often tied, so the last column gives the first row each run is really ahead of.</p>
    <p class="ds-sub" data-ties-summary></p>
    <div class="tie-scroll" tabindex="0" role="region" aria-label="Index ranking with ties"><table>
      <thead><tr><th class="tie-num">Rank</th><th>Run</th><th class="tie-num">Index</th><th>Against the next row</th><th>Against the next quant of the same model</th><th>First row it is really ahead of</th></tr></thead>
      <tbody></tbody>
    </table></div>
    <script>
    (() => {
      const card = document.getElementById('index-ties'), body = card.querySelector('tbody'), summary = card.querySelector('[data-ties-summary]');
      const signed = (v) => (v < 0 ? '−' : '+') + Math.abs(v).toFixed(1);
      const small = (text) => Object.assign(document.createElement('small'), {textContent: text});
      const gap = (td, c, name) => {
        if (!c) { td.textContent = '—'; return; }
        td.className = 'tie-' + c.verdict;
        td.append(Object.assign(document.createElement('b'), {textContent: {ahead: 'Ahead', behind: 'Behind', tied: 'Tied', unknown: 'Not compared'}[c.verdict]}));
        if (c.verdict === 'unknown') td.append(small(c.reason));
        else td.append(` ${signed(c.diff)} (${signed(c.ci_low)} to ${signed(c.ci_high)})`);
        if (name) td.append(small('vs ' + c.model));
        if (c.verdict !== 'unknown' && c.provisional) td.append(small('provisional: a score in this pair will change'));
      };
      fetch('ties.json').then((r) => { if (!r.ok) throw new Error(r.status); return r.json(); }).then(({rows}) => {
        const n = (v) => rows.filter((r) => r.vs_next && r.vs_next.verdict === v).length;
        const real = n('ahead') + n('behind');
        summary.textContent = `Of ${rows.length - 1} neighbouring pairs, ${real} ${real === 1 ? 'has' : 'have'} a real gap and ${n('tied')} ${n('tied') === 1 ? 'is' : 'are'} tied` + (n('unknown') ? `; ${n('unknown')} could not be compared.` : '.');
        rows.forEach((r) => {
          const tr = body.insertRow(), cell = (text, cls) => { const td = tr.insertCell(); td.textContent = text; if (cls) td.className = cls; return td; };
          cell(r.rank, 'tie-num');
          const tries = Object.values(r.attempts || {});
          const run = cell(r.model);
          if (tries.length) run.append(small(`${Math.min(...tries) === Math.max(...tries) ? tries[0] : `${Math.min(...tries)}–${Math.max(...tries)}`} ${Math.max(...tries) === 1 && Math.min(...tries) === 1 ? 'attempt' : 'attempts'} per task`));
          cell(r.index_v1.toFixed(1), 'tie-num');
          gap(tr.insertCell(), r.vs_next, false);
          gap(tr.insertCell(), r.vs_next_same_base, true);
          const lead = cell(r.first_ahead ? `#${r.first_ahead.rank}` : '—');
          if (r.first_ahead) lead.append(small(r.first_ahead.model));
        });
      }).catch(() => { summary.textContent = 'The comparison data could not be loaded.'; });
    })();
    </script>
  </section>
  """ + END


def patch(s):
    if START in s:
        return re.sub(re.escape(START) + ".*?" + re.escape(END), lambda _: SECTION, s, count=1, flags=re.S)
    if s.count(ANCHOR) != 1:
        raise SystemExit(f"anchor for the All runs section found {s.count(ANCHOR)} times; index.html changed shape, update the patch")
    i = s.rfind("<section", 0, s.index(ANCHOR))
    if i < 0 or "</section>" in s[i:s.index(ANCHOR)]:
        raise SystemExit("the All runs heading is not inside a <section>; index.html changed shape, update the patch")
    return s[:i] + SECTION + "\n\n  " + s[i:]


def publish(path):
    from huggingface_hub import CommitOperationAdd, HfApi, hf_hub_download
    assert SPACE.startswith("OpenEvals/")
    with open(path) as f:
        assert json.load(f)["rows"], f"{path} has no rows"
    api = HfApi()
    for attempt in range(5):
        head = api.space_info(SPACE).sha
        with tempfile.TemporaryDirectory() as tmp:
            with open(hf_hub_download(SPACE, "index.html", repo_type="space", revision=head, local_dir=tmp)) as f:
                src = f.read()
        new = patch(src)
        ops = [CommitOperationAdd(path_in_repo="ties.json", path_or_fileobj=os.fspath(path))]
        if new != src:
            ops.append(CommitOperationAdd(path_in_repo="index.html", path_or_fileobj=new.encode()))
        try:
            info = api.create_commit(repo_id=SPACE, repo_type="space", parent_commit=head, operations=ops,
                                     commit_message="Index: mark which gaps between neighbouring rows are real (ties.json)")
            print(f"parent {head} -> {info.oid}")
            return
        except Exception as ex:   # HEAD moved: start again from the new HEAD
            print(f"attempt {attempt + 1}: {ex}", file=sys.stderr)
    raise SystemExit("gave up after 5 attempts")


if __name__ == "__main__":
    if len(sys.argv) == 4 and sys.argv[1] == "patch":
        with open(sys.argv[2]) as f:
            out = patch(f.read())
        with open(sys.argv[3], "w") as f:
            f.write(out)
    elif len(sys.argv) == 3 and sys.argv[1] == "publish":
        publish(sys.argv[2])
    else:
        raise SystemExit(__doc__)
