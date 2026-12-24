#!/usr/bin/env python3
"""Show on the Local LLM Leaderboard Space how many tasks of each row were graded, and publish.

A patch at anchors of the current index.html (several sessions edit the page), applied after space_tb_boards.py
and space_table_ctx_tb.py:
  - "All runs" gets a "Tasks graded" column: DeepSWE · TB 2.1 · TB 4.1, e.g. 110/113 · 87/88 · 48/50, a dash
    where the count is unknown or the row has no score on that board; hover a cell for what the rest ended on;
  - pass counts are shown over the graded tasks (63/110, not 63/113), as the pass rate now is;
  - the notes say that infrastructure failures are left out instead of counting as failures, and where they still count;
  - the index's chart, column and note say that it averages a run's attempts, while the DeepSWE and TB 2.1 columns
    beside it show the first one; hover an index for the two scores behind it.
methodology.html, which states the scoring rules, gets the matching text. Applying it to a page that already has it changes nothing. The counts come from results.json
(grade_results_json.py) and tb21.json / tb41.json (build_tb_json.py): publish the page together with those files.

    python3 scripts/space_coverage.py patch IN.html OUT.html        # index.html or methodology.html
    python3 scripts/space_coverage.py publish results.json tb21.json tb41.json index.json [--reviewed]

patch lists the places it could not settle by itself, e.g. the DeepSWE note; publish stops on them unless --reviewed
says that someone looked at the list and will edit what is left right after.
"""
import json, os, re, sys, tempfile

SPACE = "OpenEvals/local-llm-leaderboard"
MARK = "dsGraded"
FILES = {"results.json", "tb21.json", "tb41.json", "index.json"}

HEADER = """
          <th data-field="graded_tasks" title="Tasks with a grade out of all tasks: DeepSWE · Terminal-Bench 2.1 · Terminal-Bench 4.1. Scores are over the graded tasks. A task is ungraded when the infrastructure failed (sandbox, model server or tests); a model that ran out of time counts as a failure. A dash means no count for that benchmark. Sorts by DeepSWE. Hover a cell for details">Tasks graded</th>"""

HELPERS = r"""
  // Tasks graded per benchmark, [name, graded, total, lost to infrastructure, model limits], from results.json, tb21.json and tb41.json.
  const dsGraded = (r) => [['DeepSWE', r.graded_tasks, r.total, r.infra_errors, r.agent_timeouts]].concat(['tb21', 'tb41'].map((b) => {
    const t = r[b + '_tb'] || {};
    return [b === 'tb21' ? 'Terminal-Bench 2.1' : 'Terminal-Bench 4.1', t[b + '_graded_tasks'] ?? t[b + '_scored'], t[b + '_total'], t[b + '_infra_errors'], t[b + '_agent_timeouts']];
  }));
  const dsGradedText = (r) => { const g = dsGraded(r); return g.every(([, n]) => n == null) ? '—' : g.map(([, n, of]) => n == null ? '—' : `${n}/${of}`).join(' · '); };
  const dsGradedTitle = (r) => dsGraded(r).map(([name, n, of, infra, limit]) => `${name}: ` + (n == null ? 'no count' : `${n} of ${of} tasks graded` + (infra ? `, ${infra} lost to infrastructure failures` : '') + (limit ? `, ${limit} failed at a time, context or output limit without being graded` : ''))).join('\n');
  // A benchmark's share of an index row: "112 of 113 tasks graded, mean of 3 attempts".
  const dsIndexPart = (d, b) => `${d[b + '_graded_tasks'] ?? d[b + '_scored']} of ${d[b + '_total']} tasks graded` + (d[b + '_attempts'] > 1 ? `, mean of ${d[b + '_attempts']} attempts` : '');
  const dsIndexTitle = (p) => { const n = (k) => k > 1 ? ` (mean of ${k} attempts)` : ''; return `Mean of DeepSWE ${p.deepswe.toFixed(1)}${n(p.deepswe_attempts)} and Terminal-Bench 2.1 ${p.tb21.toFixed(1)}${n(p.tb21_attempts)}` + (p.deepswe_attempts > 1 || p.tb21_attempts > 1 ? '. The DeepSWE and TB 2.1 columns show the first attempt only' : ''); };
"""

SORT = "  const dsTableSort = {field: 'pass_rate', dir: -1};\n"
CELL = "r.tb41_col != null ? f1(r.tb41_col) : r.tb41_tb ? 'running' : '—', "
PARTS_OLD = "Object.assign(x.deepswe_row, {index_v1: x.index, index_status: x.status});"
PARTS_NEW = ("Object.assign(x.deepswe_row, {index_v1: x.index, index_status: x.status, "
             "index_parts: {deepswe: x.deepswe, tb21: x.tb21, deepswe_attempts: x.deepswe_attempts, tb21_attempts: x.tb21_attempts}});")
TIP_OLD = "(${d.deepswe_passed}/${d.deepswe_total}${d.deepswe_harness"
TIP_NEW = "(${dsIndexPart(d, 'deepswe')}${d.deepswe_harness"
TIP_TB_OLD = "(${d.tb21_scored} of ${d.tb21_total} tasks scored)"
TIP_TB_NEW = "(${dsIndexPart(d, 'tb21')})"
TITLES = "      const url = dsRepoUrl(r);\n"
TH = "tr.closest('table').querySelectorAll('thead th')"
RULE = "a run out of time, context or output counts as a failure, a task lost to an infrastructure failure is left out"
NOTES = [
    ("so the score is the share of the other 88 tasks solved; tasks without a reward count as failures.",
     f"so the score is the share of the other 88 tasks solved, over the tasks that were graded: {RULE}."),
    ("Whiskers are 95% intervals over the 88 tasks (mean ± t × sd/√88).", "Whiskers are 95% intervals over the n graded tasks (mean ± t × sd/√n)."),
    ("Tasks without a reward count as failures. Whiskers are 95% intervals over the 50 tasks.",
     f"The score is over the tasks that were graded: {RULE}. Whiskers are 95% intervals over the graded tasks."),
    ("tasks still without a reward count as failures.</li>",
     f"in a run with a count under \"Tasks graded\", {RULE}. A run without a count (every terminus-2 run) is still scored over all 113 tasks, one without a reward counting as a failure.</li>"),
    ("tasks still have no reward and count as failures.", "tasks still have no reward and count as failures, as in every terminus-2 run."),
    ("<li>Infrastructure failures still without a reward after their rerun, or not rerun yet, count as failures:",
     "<li>In terminus-2 runs, infrastructure failures still without a reward after their rerun, or not rerun yet, count as failures:"),
    (", 1 attempt per task. Every run with both scores",
     ", averaged over a run's attempts (the DeepSWE and Terminal-Bench 2.1 leaderboards and columns show the first attempt only). Every run with both scores"),
    (", both run with the Pi agent (Pi 1.10.0), one attempt per task. Terminal-Bench 2.1 is scored",
     ", both run with the Pi agent (Pi 1.10.0). A task's score is its mean over the run's attempts; a repeat counts once at least 110 of the 113, or 85 of the 88, tasks are graded. "
     "The DeepSWE and Terminal-Bench 2.1 leaderboards and columns on this page show the first attempt only, so an index can differ from the mean of those two. Terminal-Bench 2.1 is scored"),
    ("(at least 85 of the 88 tasks scored) is ranked", "(at least 110 of the 113 and 85 of the 88 tasks graded in the first attempt) is ranked"),
    ("50% DeepSWE + 50% Terminal-Bench 2.1, both with Pi. Shown on", "50% DeepSWE + 50% Terminal-Bench 2.1, both with Pi and averaged over a run's attempts, while the DeepSWE and TB 2.1 columns show the first attempt. Shown on"),
    ("one attempt per task so far)", "first attempt)"),
]
# The Pi runs' list of ungraded tasks, now the "Tasks graded" column.
PI_LIST = re.compile(r" With Pi, after the rerun job:[^<]*Every other run is fully scored\.")
PI_LIST_NEW = " For Pi runs see the \"Tasks graded\" column. Every other terminus-2 run is fully scored."

METHOD_MARK = "leave the denominator"
METHOD_NOTES = [
    ('<td class="n">113</td><td class="n">1</td>', '<td class="n">113</td><td class="n">1 to 3</td>'),
    ('<td class="n">88 of 89</td><td class="n">1</td>', '<td class="n">88 of 89</td><td class="n">1 to 3</td>'),
    ("DeepSWE pass rate = tasks passed ÷ 113 × 100. Terminal-Bench 2.1 score = tasks solved ÷ 88 × 100 (the mean of the 0/1 task rewards).",
     "DeepSWE pass rate = tasks passed ÷ tasks graded × 100, of 113 tasks. Terminal-Bench 2.1 score = tasks solved ÷ tasks graded × 100, of 88 tasks. With several attempts, a task counts with its mean over them."),
    ("a run that passes 62 of 113 DeepSWE", "a run with every task graded that passes 62 of 113 DeepSWE"),
    ("With one attempt per task, every task weighs the same within its benchmark.", "However many attempts a run has, every graded task weighs the same within its benchmark."),
    ("<b>Tasks without a reward count as failures.</b> A task that ends without a grade (agent time-out, the model never finishing, a crash) scores 0, as in normal use.",
     "<b>Limits the model runs into count as failures.</b> A task that ends without a grade because the model ran out of time, context or output scores 0, as in normal use."),
    ("Anything still without a reward after the rerun counts as a failure, and the affected tasks are listed in the notes on the main page.",
     "Tasks still without a reward after the rerun are ungraded: they leave the denominator, and the main page shows how many tasks of each run were graded. "
     "Older terminus-2 runs, whose graded tasks were not recorded, still count them as failures."),
    ("for a pass rate over 113 tasks.</li>", "for a pass rate over the graded tasks; with several attempts, the same t interval as Terminal-Bench 2.1.</li>"),
    ("mean ± t × sd / √88 over the per-task rewards", "mean ± t × sd / √n over the n graded tasks' rewards"),
    ("<dt>Attempts</dt><dd>One attempt per task (pass@1).</dd>",
     "<dt>Attempts</dt><dd>One to three per task, averaged per task in the index. A repeat counts once at least 110 of the 113 DeepSWE tasks, or 85 of the 88 Terminal-Bench 2.1 tasks, are graded. The DeepSWE and Terminal-Bench 2.1 leaderboards show the first attempt.</dd>"),
    ("<dd>Pass rate over 113 tasks (95% Wilson interval).</dd>", "<dd>Pass rate over the graded tasks of 113 (95% interval).</dd>"),
    ("<dd>Mean task reward ×100 over 88 tasks (95% t interval).</dd>", "<dd>Mean task reward ×100 over the graded tasks of 88 (95% t interval).</dd>"),
]


def sub1(s, old, new, what):
    if s.count(old) != 1:
        raise SystemExit(f"anchor for {what} found {s.count(old)} times; index.html changed shape, update the patch")
    return s.replace(old, new)


def notes(s, pairs, todo):
    for old, new in pairs:
        if s.count(old) == 1:
            s = s.replace(old, new)
        else:
            todo.append(f"note not found, edit it by hand: {old!r}")
    return s


def patch_methodology(s):
    """(patched methodology.html, things a person has to look at)"""
    if METHOD_MARK in s:
        return s, []
    todo = []
    return notes(s, METHOD_NOTES, todo), todo


def patch(s):
    """(patched page, things a person has to look at)"""
    if MARK in s:
        return s, []
    todo = []
    m = re.findall(r'<th data-field="tb41_col"[^>]*>TB 4\.1</th>', s)
    if len(m) != 1:
        raise SystemExit(f"anchor for the TB 4.1 column found {len(m)} times; index.html changed shape, update the patch")
    s = s.replace(m[0], m[0] + HEADER)
    s = sub1(s, SORT, SORT + HELPERS, "table helpers")
    s = sub1(s, CELL, CELL + "dsGradedText(r), ", "table cells")
    # Cells are filled by position. Find this one by its text's place in the header, so a new column can't shift it.
    s = sub1(s, TITLES, "      { const i = [..." + TH + "].findIndex((h) => h.dataset.field === 'graded_tasks'), c = tr.cells[i]; if (c) { c.title = dsGradedTitle(r); c.style.whiteSpace = 'nowrap'; } }\n"
             + f"      if (r.index_parts) {{ const c = tr.cells[[...{TH}].findIndex((h) => h.dataset.field === 'index_v1')]; if (c) c.title = [c.title, dsIndexTitle(r.index_parts)].filter(Boolean).join('\\n'); }}\n"
             + TITLES, "cell titles")
    s = sub1(s, PARTS_OLD, PARTS_NEW, "the scores behind the index")
    s = sub1(s, TIP_OLD, TIP_NEW, "the index tooltip's DeepSWE count")
    s = sub1(s, TIP_TB_OLD, TIP_TB_NEW, "the index tooltip's Terminal-Bench count")
    spans = set(re.findall(r"c\.colSpan = (\d+)", s))
    if len(spans) != 1:
        raise SystemExit(f"colSpan of the table's group rows: {sorted(spans) or 'not found'}; update the patch")
    s = s.replace(f"c.colSpan = {(n := spans.pop())}", f"c.colSpan = {int(n) + 1}")
    s, n = re.subn(r"\$\{([\w.]+)\.passed\}/\$\{\1\.total\}", r"${\1.passed}/${\1.graded_tasks ?? \1.total}", s)
    if not n:
        todo.append("no `passed/total` text found: check how the page shows DeepSWE pass counts")
    s = notes(s, NOTES, todo)
    s, n = PI_LIST.subn(lambda _: PI_LIST_NEW, s)
    if n != 1:
        todo.append("the Pi runs' list of ungraded tasks was not found, edit that note by hand")
    for i, line in enumerate(s.splitlines(), 1):
        for m in re.finditer(r"[^.<>]*(?:count(?:s|ed|ing)? (?:as failures?|as a failure|as 0|0)|unscored)[^.<>]*", line):
            if RULE not in m[0] and "ran out of time" not in m[0] and "terminus-2" not in m[0]:
                todo.append(f"line {i} may still state the old rule: {m[0].strip()[:200]}")
        if re.search(r"\.passed\s*/\s*[\w.]*\.total\b", line):
            todo.append(f"line {i} computes with passed and total: {line.strip()[:200]}")
    return s, todo


PAGES = {"index.html": patch, "methodology.html": patch_methodology}


def publish(paths, reviewed=False):
    from huggingface_hub import CommitOperationAdd, HfApi, hf_hub_download
    assert SPACE.startswith("OpenEvals/")
    if {os.path.basename(p) for p in paths} != FILES:
        raise SystemExit(f"publish needs {', '.join(sorted(FILES))} together: page and scores have to follow the same rule")
    for p in paths:
        with open(p) as f:
            assert json.load(f)["rows"], f"{p} has no rows"
    api = HfApi()
    for attempt in range(5):
        head = api.space_info(SPACE).sha
        ops = [CommitOperationAdd(path_in_repo=os.path.basename(p), path_or_fileobj=os.fspath(p)) for p in paths]
        todo = []
        for page, fix in PAGES.items():
            with tempfile.TemporaryDirectory() as tmp:
                with open(hf_hub_download(SPACE, page, repo_type="space", revision=head, local_dir=tmp)) as f:
                    src = f.read()
            new, left = fix(src)
            todo += [f"{page}: {t}" for t in left]
            if new != src:
                ops.append(CommitOperationAdd(path_in_repo=page, path_or_fileobj=new.encode()))
        if todo and not reviewed:
            raise SystemExit("not published; look at these first, then pass --reviewed:\n  " + "\n  ".join(todo))
        try:
            info = api.create_commit(repo_id=SPACE, repo_type="space", parent_commit=head, operations=ops,
                                     commit_message="Leave infrastructure failures out of the scores and show the tasks graded")
            print(f"parent {head} -> {info.oid}")
            return
        except Exception as ex:   # HEAD moved: start again from the new HEAD
            print(f"attempt {attempt + 1}: {ex}", file=sys.stderr)
    raise SystemExit("gave up after 5 attempts")


if __name__ == "__main__":
    if len(sys.argv) == 4 and sys.argv[1] == "patch":
        with open(sys.argv[2]) as f:
            src = f.read()
        out, todo = (patch_methodology if 'id="coverage"' in src else patch)(src)
        with open(sys.argv[3], "w") as f:
            f.write(out)
        print("\n".join(["patched"] + todo))
    elif len(sys.argv) > 2 and sys.argv[1] == "publish":
        publish([p for p in sys.argv[2:] if p != "--reviewed"], "--reviewed" in sys.argv)
    else:
        raise SystemExit(__doc__)
