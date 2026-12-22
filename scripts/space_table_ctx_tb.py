"""Add a Context column to the Space's All runs table (index.html). Usage: patch_ctx.py <index.html in> <out>."""
import sys
s = open(sys.argv[1]).read()
def rep(a, b):
    global s
    assert s.count(a) == 1, a[:80]
    s = s.replace(a, b)
rep('''GPU the model was served on, or API for runs through a hosted provider; hover a cell for the full serving setup">Hardware</th>
''', '''GPU the model was served on, or API for runs through a hosted provider; hover a cell for the full serving setup">Hardware</th>
          <th data-field="context_tokens" title="Context window the agent worked in, in tokens. Pi: 262,144, where it compacts the conversation. terminus-2: it summarizes once a request reaches 196,608 input tokens. Self-served models ran with 262,144 tokens of context per request (one llama.cpp slot, vLLM or TabbyAPI sequence)">Context</th>
''')
rep("const {field, dir} = dsTableSort, val = (r) => field === 'serving' ? dsHardware(r.serving) : r[field];",
    "const {field, dir} = dsTableSort, val = (r) => field === 'serving' ? dsHardware(r.serving) : field === 'context_tokens' ? dsCtx(r) : r[field];")
rep("  const dsTableSort = {field: 'pass_rate', dir: -1};\n",
    "  const dsTableSort = {field: 'pass_rate', dir: -1};\n"
    "  // Agent context window per run: Pi compacts at 262,144 tokens (PI_CONTEXT_WINDOW), terminus-2 summarizes at 196,608 input\n"
    "  // tokens (deep_swe.yaml max_input_tokens); a row's own context_tokens wins if set.\n"
    "  const dsCtx = (r) => r.context_tokens ?? (r.harness === 'Pi' ? 262144 : r.harness === 'terminus-2' ? 196608 : null);\n")
rep("[r.model, dsHardware(r.serving), r.file_gb", "[r.model, dsHardware(r.serving), dsCtx(r) == null ? '—' : Math.round(dsCtx(r) / 1000) + 'k', r.file_gb")
rep("tr.cells[1].title = r.serving; tr.cells[1].className = 'ds-hw';",
    "tr.cells[1].title = r.serving; tr.cells[1].className = 'ds-hw';\n"
    "      if (dsCtx(r) != null) tr.cells[2].title = `${d3.format(',')(dsCtx(r))} tokens (${r.harness === 'Pi' ? 'Pi compacts at this size' : r.harness === 'terminus-2' ? 'terminus-2 summarizes at this many input tokens' : 'context window'})`;")
rep("tr.cells[8].title = 'Provisional", "tr.cells[9].title = 'Provisional")
rep("tr.cells[8].style.color", "tr.cells[9].style.color")
rep("tr.cells[7].title = `${r.ple_scored}", "tr.cells[8].title = `${r.ple_scored}")

# TB 2.1 and TB 4.1 scores (TB 4.1: per task the mean over its finished attempts, as on its board), joined to the
# DeepSWE row each TB row links to (deepswe_model), like the index column.
rep("""          tbRows[TB_BOARDS[i]] = (t.rows || []).map(ren).map((x) => { const b = x.deepswe_model && ds.get(x.deepswe_model); return {...(b || {}), ...x, deepswe: b || null}; });
""", """          tbRows[TB_BOARDS[i]] = (t.rows || []).map(ren).map((x) => { const b = x.deepswe_model && ds.get(x.deepswe_model); return {...(b || {}), ...x, deepswe: b || null}; });
          (t.rows || []).map(ren).forEach((x) => { const b = x.deepswe_model && ds.get(x.deepswe_model), k = TB_BOARDS[i]; if (b) Object.assign(b, {[k + '_col']: x[k + '_score'], [k + '_tb']: x}); });
""")
rep("""Shown on the run whose DeepSWE score it uses; 'prov.' = provisional (DeepSWE not yet a Pi run on this board), ranked, will change">Index v0.1</th>
""", """Shown on the run whose DeepSWE score it uses; 'prov.' = provisional (DeepSWE not yet a Pi run on this board), ranked, will change">Index v0.1</th>
          <th data-field="tb21_col" title="Terminal-Bench 2.1 score (Pi, 88 tasks, one attempt per task so far), shown on the run its board row links to; hover a cell for tasks scored">TB 2.1</th>
          <th data-field="tb41_col" title="Terminal-Bench 4.1 score (Pi, 50 tasks): per task the mean over its finished attempts (up to 2), then the mean over the tasks; shown on the run its board row links to; hover a cell for attempts">TB 4.1</th>
""")
rep("r.index_v1 == null ? '—' : f1(r.index_v1) + (r.index_status === 'official' ? '' : ' prov.'), ",
    "r.index_v1 == null ? '—' : f1(r.index_v1) + (r.index_status === 'official' ? '' : ' prov.'), "
    "r.tb21_col != null ? f1(r.tb21_col) : r.tb21_tb ? 'running' : '—', r.tb41_col != null ? f1(r.tb41_col) : r.tb41_tb ? 'running' : '—', ")
rep("      const url = dsRepoUrl(r);\n",
    "      if (r.tb21_tb) tr.cells[10].title = `${r.tb21_tb.tb21_scored} of ${r.tb21_tb.tb21_total} tasks scored` + (r.tb21_col != null && r.tb21_tb.tb21_ci_low != null ? `; 95% interval ${f1(r.tb21_tb.tb21_ci_low)} to ${f1(r.tb21_tb.tb21_ci_high)}` : '');\n"
    "      if (r.tb41_tb) tr.cells[11].title = `${r.tb41_tb.tb41_scored} of ${r.tb41_tb.tb41_total} tasks scored, ${r.tb41_tb.tb41_scored_r2 || 0} with both attempts` + (r.tb41_tb.tb41_r2_running ? ' (attempt 2 running)' : '') + (r.tb41_col != null && r.tb41_tb.tb41_ci_low != null ? `; 95% interval ${f1(r.tb41_tb.tb41_ci_low)} to ${f1(r.tb41_tb.tb41_ci_high)}` : '');\n"
    "      const url = dsRepoUrl(r);\n")

assert s.count("c.colSpan = 14") == 2
s = s.replace("c.colSpan = 14", "c.colSpan = 17")
open(sys.argv[2], "w").write(s)
print("patched")
