import json
import re
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
import space_hy41_note as note  # noqa: E402

HTML = '<script>\n  const DS_ROW_NOTES = [[/^Sabi-Noema-1\\.5 Q8_0 \\(llama\\.cpp\\b/, "TB 2.1"]];\n</script>'


def notes(html):
    """[(regex, text)] of the entries the patch adds."""
    line = next(x for x in html.splitlines() if "DS_ROW_NOTES" in x)
    return [(re.compile(r), json.loads(t)) for r, t in re.findall(r'\[/(\^Hy4.*?)/, ("(?:[^"\\]|\\.)*")\]', line)]


class Hy41Note(unittest.TestCase):
    def test_rows(self):
        added = notes(note.patch(HTML))
        self.assertEqual([t for _, t in added], [note.UNCENSORED, note.CAUSE])

        def text(model):
            return next((t for r, t in added if r.search(model)), None)
        self.assertEqual(text("Hy4.1-flash Uncensored AD-Q5_K-Q4_K (llama.cpp, high, Pi)"), note.UNCENSORED)
        self.assertEqual(text("Hy4.1-flash GSQ-RCO IQ2_XXS (llama.cpp, high, Pi)"), note.CAUSE)
        self.assertIsNone(text("Hy4.1-flash INT4 (vLLM, high, Pi)"))

    def test_keeps_other_notes_and_runs_once(self):
        out = note.patch(HTML)
        self.assertIn('[/^Sabi-Noema-1\\.5 Q8_0 \\(llama\\.cpp\\b/, "TB 2.1"]];', out)
        with self.assertRaises(SystemExit):
            note.patch(out)


if __name__ == "__main__":
    unittest.main()
