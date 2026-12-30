import json
import re
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
import space_ora_v2_note as note  # noqa: E402

HTML = '<script>\n  const DS_ROW_NOTES = [[/^Sabi-Noema-1\\.5 Q8_0 \\(llama\\.cpp\\b/, "TB 2.1"]];\n</script>'


def added(html):
    line = next(x for x in html.splitlines() if "DS_ROW_NOTES" in x)
    return [(re.compile(r), json.loads(t)) for r, t in re.findall(r'\[/(\^Muse.*?)/, ("(?:[^"\\]|\\.)*")\]', line)]


class OraV2Note(unittest.TestCase):
    def test_old_row_only(self):
        (rx, text), = added(note.patch(HTML))
        self.assertEqual(text, note.NOTE)
        for name in ("Muse-Glimmer-1.5-30B Ora 2.5bpw (llama.cpp, xhigh)", "Muse Glimmer 1.5 Ora 2.5bpw (llama.cpp, xhigh, Pi)",
                     "Muse Glimmer 1.5 Ora 2.5bpw (llama.cpp, default, Pi)"):
            self.assertTrue(rx.search(name), name)
        for name in ("Muse-Glimmer-1.5-30B Ora 2.5bpw v2 (llama.cpp, xhigh)", "Muse Glimmer 1.5 Ora 2.5bpw v2 (llama.cpp, xhigh, Pi)",
                     "Muse-Glimmer-1.5-30B Ora 3.1bpw (llama.cpp, xhigh)"):
            self.assertIsNone(rx.search(name), name)

    def test_keeps_other_notes_and_runs_once(self):
        out = note.patch(HTML)
        self.assertIn('[/^Sabi-Noema-1\\.5 Q8_0 \\(llama\\.cpp\\b/, "TB 2.1"]];', out)
        with self.assertRaises(SystemExit):
            note.patch(out)

    def test_public_text(self):
        self.assertNotRegex(note.NOTE, r"PR #|user|muse15ora|discussion")


if __name__ == "__main__":
    unittest.main()
