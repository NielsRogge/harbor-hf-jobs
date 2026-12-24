"""The graded-count patch on a stand-in page made of the strings the other space_*.py scripts leave on the real one."""
import re
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
import space_coverage as sc  # noqa: E402

PAGE = """<!doctype html><meta charset="utf-8"><title>stand-in</title>
<ul><li>so the score is the share of the other 88 tasks solved; tasks without a reward count as failures. Whiskers are 95% intervals over the 88 tasks (mean ± t × sd/√88).</li>
<li>Tasks without a reward count as failures. Whiskers are 95% intervals over the 50 tasks.</li>
<li>Trials were rerun once; tasks still without a reward count as failures.</li>
<li>API run; 3 tasks still have no reward and count as failures.</li>
<li>Infrastructure failures still without a reward after their rerun, or not rerun yet, count as failures: 1 in A v1.1. With Pi, after the rerun job: 2 in B v1.5. Every other run is fully scored.</li>
<li>Index score, both run with the Pi agent (Pi 1.10.0), one attempt per task. Terminal-Bench 2.1 is scored over 88 tasks. Every run (at least 85 of the 88 tasks scored) is ranked.</li></ul>
<p>Mean of both (88 tasks), 1 attempt per task. Every run with both scores is ranked.</p>
<div class="ds-cardhead"><h2>All runs</h2></div>
<table class="ds-table"><thead><tr><th data-field="model">Model</th><th data-field="pass_rate">DeepSWE</th>
          <th data-field="index_v1" title="50% DeepSWE + 50% Terminal-Bench 2.1, both with Pi. Shown on the run">Index</th>
          <th data-field="tb21_col" title="score (Pi, 88 tasks, one attempt per task so far)">TB 2.1</th>
          <th data-field="tb41_col" title="x">TB 4.1</th>
          <th data-field="license">License</th></tr></thead><tbody></tbody></table>
<script>
  const f1 = (v) => v.toFixed(1), dsRepoUrl = () => null;
  const join = (ir) => ir.forEach((x) => { Object.assign(x.deepswe_row, {index_v1: x.index, index_status: x.status}); });
  const tip = (d, line) => {
        line(`DeepSWE ${f1(d.deepswe)}% (${d.deepswe_passed}/${d.deepswe_total}${d.deepswe_harness === 'Pi' ? '' : ', provisional'})`);
        line(`Terminal-Bench 2.1 ${f1(d.tb21)} (${d.tb21_scored} of ${d.tb21_total} tasks scored)`); };
  const point = (r) => ({passed: +r.passed, total: +r.total});
  const dsTableSort = {field: 'pass_rate', dir: -1};
  const draw = (rows) => { const tb = document.querySelector('tbody');
    const h = tb.insertRow(), c = h.insertCell(); c.colSpan = 6; c.textContent = 'group';
    rows.forEach((r) => {
      const tr = tb.insertRow();
      [r.model, `${f1(r.pass_rate)} (${r.passed}/${r.total})`, r.index_v1, r.tb21_col != null ? f1(r.tb21_col) : r.tb21_tb ? 'running' : '—', r.tb41_col != null ? f1(r.tb41_col) : r.tb41_tb ? 'running' : '—', r.license].forEach((v) => { tr.insertCell().textContent = v; });
      const url = dsRepoUrl(r);
    }); };
</script>
"""


class PatchTest(unittest.TestCase):
    def test_patch(self):
        out, todo = sc.patch(PAGE)
        self.assertEqual(todo, [])
        self.assertIn('<div class="ds-cardhead"><h2>All runs</h2>', out)   # space_ties.py's anchor
        self.assertIn("c.colSpan = 7", out)
        self.assertIn("(${r.passed}/${r.graded_tasks ?? r.total})", out)
        old_rule = [l for l in out.splitlines() if re.search("count as failures|counting as a failure", l)]
        self.assertEqual((len(old_rule), all("terminus-2" in l for l in old_rule)), (3, True))
        self.assertNotIn("With Pi, after the rerun job", out)
        self.assertNotIn("ttempt per task.", out)
        self.assertIn("index_parts: {deepswe: x.deepswe", out)
        self.assertIn("(${dsIndexPart(d, 'tb21')})", out)
        self.assertEqual(sc.patch(out), (out, []))

    def test_methodology(self):
        page = '<h3 id="coverage">x</h3>' + "\n".join(old for old, _ in sc.METHOD_NOTES)
        out, todo = sc.patch_methodology(page)
        self.assertEqual((todo, sc.patch_methodology(out)), ([], (out, [])))
        self.assertNotIn("without a reward count as failures", out)
        self.assertEqual(len(sc.patch_methodology("<p></p>")[1]), len(sc.METHOD_NOTES))

    def test_unknown_notes_are_reported(self):
        page = PAGE.replace("<ul>", "<ul><li>DeepSWE: unscored tasks counted as failures.</li>").replace("over the 50 tasks", "over 50 tasks")
        _, todo = sc.patch(page)
        self.assertEqual(sum("may still state the old rule" in t for t in todo), 2)
        self.assertEqual(sum("note not found" in t for t in todo), 1)

    def test_changed_page_is_refused(self):
        with self.assertRaises(SystemExit):
            sc.patch(PAGE.replace("tb41_col != null", "tb41 != null"))


if __name__ == "__main__":
    unittest.main()
