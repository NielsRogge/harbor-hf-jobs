"""methodology.html as one v0.3 document (scripts/space_methodology_v03.py; user 2026-12-31 ~09:35: "It looks like we need
to update the methodology for v0.3, can you do that?"): no v0.2 text outside the version history, every old anchor kept,
idempotent, and the other publish tools leave it alone."""
import re
import unittest
from pathlib import Path

from scripts import space_coverage as cov
from scripts import space_index_v03 as v03
from scripts import space_methodology_v03 as m
from scripts import space_shown_rules as shown

# The go-live page (Space 07abbd13): a v0.3 section stacked on the v0.2 preview document. Its ids, the TOC entry and
# the switch script are what render() has to replace.
OLD_IDS = ["index-v03", "v03-formula", "v03-intervals", "v03-automationbench", "v03-attempts", "v03-kept", "v03-effort",
           "index", "principles", "calculation", "formula", "coverage", "intervals", "provisional", "parameters", "evals",
           "deepswe", "tb21", "additional", "tb41-subset", "shown", "shown-when", "shown-effort", "shown-quants",
           "shown-hidden", "shown-8bit", "shown-attempts", "serving", "metrics", "traces", "history"]
STAND_IN = ("<!DOCTYPE html>\n<html><head><style>:root{}</style></head><body>\n<header>nav</header>\n"
            '<main class="hf-main">\n<h2 id="index">Local AI Intelligence Index <span class="mt-tag">v0.2 preview</span></h2>\n'
            "<p>PLE is not part of v0.2.</p>\n</main>\n" + v03.MARK + "\n<script>\n  // switch\n</script>\n"
            '<p class="ds-foot">foot</p>\n</body>\n</html>\n')


class MethodologyV03Test(unittest.TestCase):
    def test_render(self):
        out = m.render(STAND_IN)
        self.assertEqual(m.problems(out), [])
        self.assertEqual(m.render(out), out)   # idempotent
        self.assertTrue(out.startswith("<!DOCTYPE html>\n<html><head><style>:root{}</style></head><body>\n<header>nav</header>\n"))
        self.assertTrue(out.endswith('</main>\n<p class="ds-foot">foot</p>\n</body>\n</html>\n'))
        self.assertNotIn("// switch", out)
        self.assertEqual(out.count("<main"), 1)
        ids = re.findall(r'\bid="([^"]+)"', out)
        for i in OLD_IDS:
            self.assertIn(i, ids, i)
        self.assertEqual(len(ids), len(set(ids)))

    def test_no_old_version_outside_history(self):
        out = m.main_html()
        before = re.sub(r"<[^>]+>", " ", out[:out.index('<h2 id="history">')])
        self.assertNotIn("v0.2", before)
        self.assertNotIn("v0.1", before)
        self.assertNotIn("data-index-v03", out)
        hist = out[out.index('<h2 id="history">'):]
        for v in ("<td>v0.3</td>", "<td>v0.2 preview</td>", "<td>v0.1 preview</td>"):
            self.assertIn(v, hist)
        self.assertIn('Local AI Intelligence Index <span class="mt-tag mt-v03">v0.3</span>', out)
        self.assertIn("(DeepSWE pass rate + Terminal-Bench 2.1 score + AutomationBench pass rate) / 3", out)
        self.assertNotIn("0.5 × DeepSWE", out)

    def test_problems_flags_the_old_page(self):
        self.assertTrue(m.problems(STAND_IN))
        self.assertIn("v0.1/v0.2 mentioned outside the version history",
                      m.problems(m.render(STAND_IN).replace("<h1>Methodology</h1>", "<h1>Methodology v0.2</h1>")))

    def test_other_tools_leave_it_alone(self):
        out = m.render(STAND_IN)
        self.assertEqual(shown.patch(out), out)
        self.assertEqual(cov.patch_methodology(out), (out, []))
        self.assertIn(v03.MARK, out)   # space_index_v03.check
        with self.assertRaises(SystemExit):
            v03.apply(out, v03.INDEX_EDITS, "methodology.html")   # the old patch path refuses a switched page

    def test_patch_renders_methodology(self):
        import tempfile
        with tempfile.TemporaryDirectory() as t:
            src, dst = Path(t) / "in", Path(t) / "out"
            src.mkdir()
            (src / "index.html").write_text("".join(old + "\n" for old, _ in v03.INDEX_EDITS))
            (src / "methodology.html").write_text(STAND_IN)
            v03.patch(src, dst)
            self.assertEqual((dst / "methodology.html").read_text(), m.render(STAND_IN))
            self.assertEqual(v03.check(dst), 0)

    def test_row_names_match_the_boards(self):
        # the index board's display names (Space index.json at 07abbd13, hidden_rows and rows)
        text = m.main_html()
        for name in ("NemoChonk-Nano-95B-A7B UD-Q4_K_XL (llama.cpp, max)", "Muse-Glimmer-1.5-30B Ora 2.5bpw (llama.cpp, xhigh)",
                     "Muse-Glimmer-1.5-30B Ora 2.5bpw v2 (llama.cpp, xhigh)", "Gemma 4 31B UD-IQ3_XXS (llama.cpp)",
                     "NemoChonk-Nano-95B-A7B GSQ-RCO IQ2_XXS (llama.cpp, max)"):
            self.assertIn(name, text)
        self.assertNotIn("NemoChonk-Nano UD-Q4_K_XL", text)

    def test_tb41_list_is_the_subset_file(self):
        self.assertEqual(m.tb41_list().count("<li><code>"), 50)

    def test_no_pass_rates_or_unreleased_models(self):
        text = re.sub(r"<[^>]+>", " ", m.main_html().replace(m.STYLE, ""))
        for bad in ("confidential", "unreleased"):
            self.assertNotIn(bad, text)
        # percentages only for rules (95%, 5%, 50%, 75%, 20%, 2.5×), never a score
        self.assertEqual(sorted(set(re.findall(r"\d+(?:\.\d+)?%", text)) - {"95%", "97.5%", "5%", "50%", "75%", "20%"}), [])


if __name__ == "__main__":
    unittest.main()
