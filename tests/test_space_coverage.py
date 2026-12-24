"""The graded-count patch on a stand-in page made of the strings the other space_*.py scripts leave on the real one."""
import re
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
import space_coverage as sc  # noqa: E402

PAGE = """<!doctype html><meta charset="utf-8"><title>stand-in</title>
<ul><li>so the score is the share of the other 88 tasks solved; tasks without a reward count as failures. Whiskers are 95% intervals over the 88 tasks (mean ± t × sd/√88).</li>
<li>Tasks without a reward count as failures. Whiskers are 95% intervals over the 50 tasks.</li></ul>
<div class="ds-cardhead"><h2>All runs</h2></div>
<table class="ds-table"><thead><tr><th data-field="model">Model</th><th data-field="pass_rate">DeepSWE</th>
          <th data-field="tb21_col" title="x">TB 2.1</th>
          <th data-field="tb41_col" title="x">TB 4.1</th>
          <th data-field="license">License</th></tr></thead><tbody></tbody></table>
<script>
  const f1 = (v) => v.toFixed(1), dsRepoUrl = () => null;
  const dsTableSort = {field: 'pass_rate', dir: -1};
  const draw = (rows) => { const tb = document.querySelector('tbody');
    const h = tb.insertRow(), c = h.insertCell(); c.colSpan = 5; c.textContent = 'group';
    rows.forEach((r) => {
      const tr = tb.insertRow();
      [r.model, `${f1(r.pass_rate)} (${r.passed}/${r.total})`, r.tb21_col != null ? f1(r.tb21_col) : r.tb21_tb ? 'running' : '—', r.tb41_col != null ? f1(r.tb41_col) : r.tb41_tb ? 'running' : '—', r.license].forEach((v) => { tr.insertCell().textContent = v; });
      const url = dsRepoUrl(r);
    }); };
</script>
"""


class PatchTest(unittest.TestCase):
    def test_patch(self):
        out, todo = sc.patch(PAGE)
        self.assertEqual(todo, [])
        self.assertIn('<div class="ds-cardhead"><h2>All runs</h2>', out)   # space_ties.py's anchor
        self.assertIn("c.colSpan = 6", out)
        self.assertIn("(${r.passed}/${r.graded_tasks ?? r.total})", out)
        self.assertFalse(re.search("count as failures", out))
        self.assertEqual(sc.patch(out), (out, []))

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
