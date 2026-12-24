#!/usr/bin/env python3
"""Show on the Local LLM Leaderboard Space how many tasks of each row were graded, and publish.

A patch at anchors of the current index.html (several sessions edit the page), applied after space_tb_boards.py
and space_table_ctx_tb.py:
  - "All runs" gets a "Tasks graded" column: DeepSWE · TB 2.1 · TB 4.1, e.g. 110/113 · 87/88 · 48/50, a dash
    where the count is unknown or the row has no score on that board; hover a cell for what the rest ended on;
  - pass counts are shown over the graded tasks (63/110, not 63/113), as the pass rate now is;
  - the Terminal-Bench notes say that infrastructure failures are left out instead of counting as failures.
Applying it to a page that already has it changes nothing. The counts come from results.json
(grade_results_json.py) and tb21.json / tb41.json (build_tb_json.py): publish the page together with those files.

    python3 scripts/space_coverage.py patch IN.html OUT.html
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
"""

SORT = "  const dsTableSort = {field: 'pass_rate', dir: -1};\n"
CELL = "r.tb41_col != null ? f1(r.tb41_col) : r.tb41_tb ? 'running' : '—', "
TITLES = "      const url = dsRepoUrl(r);\n"
RULE = "a run out of time, context or output counts as a failure, a task lost to an infrastructure failure is left out"
NOTES = [
    ("so the score is the share of the other 88 tasks solved; tasks without a reward count as failures.",
     f"so the score is the share of the other 88 tasks solved, over the tasks that were graded: {RULE}."),
    ("Whiskers are 95% intervals over the 88 tasks (mean ± t × sd/√88).", "Whiskers are 95% intervals over the n graded tasks (mean ± t × sd/√n)."),
    ("Tasks without a reward count as failures. Whiskers are 95% intervals over the 50 tasks.",
     f"The score is over the tasks that were graded: {RULE}. Whiskers are 95% intervals over the graded tasks."),
]


def sub1(s, old, new, what):
    if s.count(old) != 1:
        raise SystemExit(f"anchor for {what} found {s.count(old)} times; index.html changed shape, update the patch")
    return s.replace(old, new)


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
    s = sub1(s, TITLES, "      { const i = [...tr.closest('table').querySelectorAll('thead th')].findIndex((h) => h.dataset.field === 'graded_tasks'), c = tr.cells[i]; if (c) { c.title = dsGradedTitle(r); c.style.whiteSpace = 'nowrap'; } }\n"
             + TITLES, "cell titles")
    spans = set(re.findall(r"c\.colSpan = (\d+)", s))
    if len(spans) != 1:
        raise SystemExit(f"colSpan of the table's group rows: {sorted(spans) or 'not found'}; update the patch")
    s = s.replace(f"c.colSpan = {(n := spans.pop())}", f"c.colSpan = {int(n) + 1}")
    s, n = re.subn(r"\$\{([\w.]+)\.passed\}/\$\{\1\.total\}", r"${\1.passed}/${\1.graded_tasks ?? \1.total}", s)
    if not n:
        todo.append("no `passed/total` text found: check how the page shows DeepSWE pass counts")
    for old, new in NOTES:
        if s.count(old) == 1:
            s = s.replace(old, new)
        else:
            todo.append(f"note not found, edit it by hand: {old!r}")
    for i, line in enumerate(s.splitlines(), 1):
        for m in re.finditer(r"[^.<>]*(?:count(?:s|ed|ing)? (?:as failures?|as a failure|as 0|0)|unscored)[^.<>]*", line):
            if RULE not in m[0] and "ran out of time" not in m[0]:
                todo.append(f"line {i} may still state the old rule: {m[0].strip()[:200]}")
        if re.search(r"\.total\b", line) and re.search(r"\.passed\b", line) and "graded_tasks" not in line:
            todo.append(f"line {i} computes with passed and total: {line.strip()[:200]}")
    return s, todo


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
        with tempfile.TemporaryDirectory() as tmp:
            with open(hf_hub_download(SPACE, "index.html", repo_type="space", revision=head, local_dir=tmp)) as f:
                src = f.read()
        new, todo = patch(src)
        if todo and not reviewed:
            raise SystemExit("not published; look at these first, then pass --reviewed:\n  " + "\n  ".join(todo))
        ops = [CommitOperationAdd(path_in_repo=os.path.basename(p), path_or_fileobj=os.fspath(p)) for p in paths]
        if new != src:
            ops.append(CommitOperationAdd(path_in_repo="index.html", path_or_fileobj=new.encode()))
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
            out, todo = patch(f.read())
        with open(sys.argv[3], "w") as f:
            f.write(out)
        print("\n".join(["patched"] + todo))
    elif len(sys.argv) > 2 and sys.argv[1] == "publish":
        publish([p for p in sys.argv[2:] if p != "--reviewed"], "--reviewed" in sys.argv)
    else:
        raise SystemExit(__doc__)
