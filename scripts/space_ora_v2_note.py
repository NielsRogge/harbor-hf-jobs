"""Say on the Ora 2.5bpw row which file it was evaluated on: Ora replaced the 2.5bpw GGUF under the same name.

oracomputing/Muse-Glimmer-1.5-30B-Ora-GGUF replaced Muse-Glimmer-1.5-30B-Ora-2.5bpw.gguf with a v2 file on 2026-12-28 (commit
a3a81973, Space discussion #125). The muse15ora-2p5 row was run unpinned; its job logs (MODEL_REVISION) show DeepSWE attempts
1-3, TB 2.1 attempts 1-2, TB 4.1 and AutomationBench attempt 1 on the earlier file (58f7004c) and TB 2.1 attempt 3 and
AutomationBench attempts 2-3 on v2. The row is now pinned to 58f7004c, and the v2 file runs as its own row (muse15ora-2p5v2,
"... Ora 2.5bpw v2"), which this note does not match. Row notes show in the hover cards and the table.
2026-12-30 ~21:40 (user ~21:15): the three v2-file runs moved to the v2 row (runs.TB21_ATTEMPT_RUNS, build_ab_json.ATTEMPT_RUNS),
so the old row is old-file-only: NOTE says so. A page that carries the earlier note (OLD_NOTE, published 2026-12-30 18:38) gets
it replaced; a page without one gets NOTE added.

A patch at an anchor of the current index.html (several sessions edit the page), for the next publish:
    python3 scripts/space_ora_v2_note.py IN.html OUT.html
"""
import json
import sys

from space_bar_logos import apply

# Every board's name of the old row ("Muse-Glimmer-1.5-30B Ora 2.5bpw (llama.cpp, xhigh)" on the index and TB boards, "Muse
# Glimmer 1.5 Ora 2.5bpw (llama.cpp, xhigh, Pi)" on DeepSWE), not the v2 row's ("... Ora 2.5bpw v2 (...").
REGEX = r"/^Muse[- ]Glimmer[- ]1\.5(?:-30B)? Ora 2\.5bpw \(/"
MARK = "[" + REGEX[:12]

OLD_NOTE = ("Evaluated on Ora's earlier 2.5bpw file (repo revision 58f7004c, 2026-12-22). Ora replaced it with a v2 file under "
            "the same name on 2026-12-28, after DeepSWE, the first two TB 2.1 attempts, TB 4.1 and the first AutomationBench "
            "attempt; the third TB 2.1 attempt and AutomationBench attempts 2 and 3 ran on v2. An evaluation of the v2 file is in "
            "progress as its own row (Ora 2.5bpw v2).")
NOTE = ("Evaluated on Ora's earlier 2.5bpw file only (repo revision 58f7004c, 2026-12-22): DeepSWE, two TB 2.1 attempts, TB 4.1 "
        "and one AutomationBench attempt. Ora replaced the file with a v2 under the same name on 2026-12-28; the runs that used "
        "v2 count for its own row (Ora 2.5bpw v2).")

ANCHOR = "  const DS_ROW_NOTES = ["
EDITS = [(ANCHOR, ANCHOR + f"[{REGEX}, {json.dumps(NOTE, ensure_ascii=False)}], ")]


def patch(s):
    new, old = (json.dumps(x, ensure_ascii=False) for x in (NOTE, OLD_NOTE))
    if new in s:
        raise SystemExit("already patched")
    if old in s:
        if s.count(old) != 1:
            raise SystemExit("the earlier note is on the page more than once")
        return s.replace(old, new)
    if MARK in s:
        raise SystemExit("an Ora 2.5bpw note that is neither NOTE nor OLD_NOTE is on the page")
    return apply(s, EDITS)


if __name__ == "__main__":
    src, out = sys.argv[1:]
    with open(src, encoding="utf-8", newline="") as f:
        html = patch(f.read())
    with open(out, "w", encoding="utf-8", newline="") as f:
        f.write(html)
