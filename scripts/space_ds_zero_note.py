"""Row notes on the DeepSWE board for the rows whose DeepSWE score the user set to 0 on 2027-01-01.

User, 2027-01-01 ~14:05: "Just set a score of 0 for those small models, no point in running them on the entire DeepSWE if you
think they'll end up with 0": MiniCPM5-15B-A2.5B Q4_K_M, Spark-X2.6-4B Q4_K_M and Ling-3.0-tiny Q6_K were stopped at about 0%
and their remaining tasks count as failed (scripts/build_leaderboard/runs.py DEEPSWE_ZERO_0101, DEEPSWE_UNGRADED_AS_FAILED);
~16:40 "yes, set Dory 2's DeepSWE to 0 too" added Dory2.0 4B at 4 loops; 2027-01-02 ~10:00 "You can already cancel it's
DeepSWE run, set it to 0" added Gemma 4 12B QAT Q4_0 before it ran (runs.DEEPSWE_ZERO_0102).
The note says so on the DeepSWE row (hover card and table), as Neutrino-2's does. Text and counts come from that table.

A patch at an anchor of the current index.html (several sessions edit the page):
    python3 scripts/space_ds_zero_note.py IN.html OUT.html
"""
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from space_bar_logos import apply  # noqa: E402
from scripts.build_leaderboard.models import describe  # noqa: E402
from scripts.build_leaderboard.runs import DEEPSWE_ZERO_0101, DEEPSWE_ZERO_0102  # noqa: E402

ANCHOR = "  const DS_ROW_NOTES = ["


def note(graded: int, passed: int) -> str:
    return (f"DeepSWE stopped early and set to 0 by the user's decision: a small model at about 0% on its first attempt "
            f"({passed} of {graded} graded tasks passed); the remaining {113 - graded} of the 113 tasks are counted as failed.")


def regex(key: str) -> str:
    """/^<board name up to the engine>\\b/ of the row: matches its DeepSWE name with any effort label and harness."""
    name = describe(key)["model"]
    head = name[:name.index(" (")]
    engine = name[name.index(" (") + 2:].split(",")[0].rstrip(")")
    return f"/^{re.escape(head)} \\({re.escape(engine)}\\b/".replace("\\ ", " ").replace("\\-", "-")


def entries() -> list[tuple[str, str]]:
    return ([(regex(k), note(g, p)) for k, (g, p) in DEEPSWE_ZERO_0101.items()]
            + [(regex(k), "DeepSWE set to 0 by the user's decision before it ran (a small model); all 113 tasks are counted as failed.")
               for k in DEEPSWE_ZERO_0102])


def patch(s: str) -> str:
    """Adds the notes of the rows the page lacks (rows join the table over time), so a page already patched gets the new ones."""
    new = [(r, t) for r, t in entries() if f"[{r}, " not in s]
    if not new:
        raise SystemExit("already patched")
    return apply(s, [(ANCHOR, ANCHOR + "".join(f"[{r}, {json.dumps(t, ensure_ascii=False)}], " for r, t in new))])


if __name__ == "__main__":
    src, out = sys.argv[1:]
    with open(src, encoding="utf-8", newline="") as f:
        html = patch(f.read())
    with open(out, "w", encoding="utf-8", newline="") as f:
        f.write(html)
