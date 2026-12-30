"""Rows hidden from the Local LLM Leaderboard Space's boards: one rule for every board.

User, 2026-12-30 ~08:35 UTC: "Let's also remove any quants that overlap from the TB4.1 leaderboard, only keep the smallest
ones with the best performance"; ~08:45: "I thought we already did this for all the leaderboards, like on TB 2.1 I see there
are many overlapping models too". Until then the tied-quant rule (queue_suites.TIED_1228_ROWS and the other 2026-12-28 lists)
only left rows out of index v0.3 and the queue; the DeepSWE, TB 2.1, TB 4.1 and AutomationBench boards, the v0.2 index and
the charts drawn from them still showed every quant.

The rule, the same on every board, so a model shows the same quants everywhere:
1. The index decision. Every row index v0.3 leaves out (build_index_json.v03_off_rows: the 2026-12-28 pruned, tied, skipped
   and dropped rows and the later user drops, e.g. nemo-q8-gt-max, muse15-q5kxl, muse15-nvfp4 and the 8-bit rows) is hidden,
   and so is an effort twin of such a row (queue_suites.EFFORT_BASE, either direction), except TWIN_KEEP: twins ranked in
   index v0.3 in their own right.
2. The per-board overlap test, for rows the index never ranked (effort extras, the NemoChonk tools-template rows, rows that
   are on one board only): a larger quant of the same model (same fine-tune, reasoning effort and chat template) is hidden
   when the paired bootstrap of harbor_hf.ties over that board's tasks (95% interval, 10,000 draws) puts it no better than,
   or tied with, a smaller shown quant. Rows the index ranks, and the lower-effort row of a quant ranked at its top effort,
   are not retested: they follow the index. Decisions of 2026-12-30 are in BOARD below with their numbers.
API rows, Loyal Puli (its own model, not a quant of Muse's weights) and single-quant models are never hidden by test 2.

Hidden rows keep their data: apply() moves them from `rows` (or `unranked`) to the file's `hidden_rows`, each with
`hidden_reason` and `hidden_from`, and adds a "hidden" meta note; unhide() restores them, for scripts that read a published
file back (grade_results_json, build_index_json --base). Scores are untouched: the v0.2 index keeps its composite, its shown
rows are renumbered 1..n.
"""
from __future__ import annotations

from typing import Callable

TWIN_KEEP = frozenset({"nemo-mxfp4-max"})   # user 2026-12-30 ~07:45: released, ranked in v0.3 (its high row is tied)
ALL = "*"
# Test 2, run 2026-12-30 ~08:50 on the Space files of 8aeb6b90 and the traces then (scratchpad tbprune/perboard2.py).
_TCAP_FP8 = ("ThinkingCap FP8 (high): its xhigh row left v0.3 under the 8-bit policy (user 2026-12-29 ~20:40); "
             "on DeepSWE tied with the smaller ThinkingCap NVFP4 (high), paired diff -2.3, 95% CI [-11.1, +6.5]; "
             "on TB 2.1 +1.1 [-9.2, +11.5]")
BOARD: dict[str, dict[str, str]] = {
    ALL: {"tcap-fp8": _TCAP_FP8},
    "tb41": {"nemo-q8-max": "TB 4.1 overlap test (2026-12-30): NemoChonk UD-Q8_K_XL (max, tools template) is worse than the "
                            "smaller UD-Q4_K_XL (max, tools template), paired diff -10.4, 95% CI [-20.8, -1.0], 48 tasks"},
}
BOARDS = ("deepswe", "tb21", "tb41", "ab", "index", "speed")


def reasons(board: str) -> dict[str, str]:
    """{row key: why it is hidden on `board`}."""
    from scripts.build_index_json import v03_off_rows
    from scripts.queue_suites import EFFORT_BASE
    if board not in BOARDS:
        raise ValueError(f"unknown board {board!r}")
    off = v03_off_rows()
    out = {k: f"left out of index v0.3: {why}" for k, why in off.items()}
    for top, base in EFFORT_BASE.items():
        for k, twin in ((top, base), (base, top)):
            if twin in off and k not in out and k not in TWIN_KEEP:
                out[k] = f"effort twin of {twin}, left out of index v0.3: {off[twin]}"
    out.update(BOARD[ALL])
    out.update(BOARD.get(board, {}))
    return out


def unhide(data: dict) -> dict:
    """Put a published file's hidden rows back where they came from (in place); returns data."""
    for r in data.pop("hidden_rows", []):
        r = dict(r)
        r.pop("hidden_reason", None)
        data.setdefault(r.pop("hidden_from", "rows"), []).append(r)
    data["meta"] = [m for m in data.get("meta", []) if m.get("label") != "hidden"]
    return data


def apply(board: str, data: dict, key_of: Callable[[dict], str | None], lists: tuple[str, ...] = ("rows",)) -> dict:
    """Move the rows of `lists` whose key reasons(board) names to data["hidden_rows"] (in place, idempotent); returns data.
    key_of(row) gives a row's queue key, or None for rows outside the queue (never hidden)."""
    unhide(data)
    why = reasons(board)
    hidden = []
    for name in lists:
        keep = []
        for r in data.get(name, []):
            k = key_of(r)
            if k is not None and k in why:
                hidden.append(dict(r, hidden_reason=why[k], hidden_from=name))
            else:
                keep.append(r)
        if name in data:
            data[name] = keep
    if "rows" in data and any("rank" in r for r in data["rows"]):
        ranked = [r for r in data["rows"] if r.get("rank") is not None]
        for i, r in enumerate(sorted(ranked, key=lambda r: r["rank"]), 1):
            r["rank"] = i
    data["hidden_rows"] = hidden
    data.setdefault("meta", []).append({"label": "hidden", "value": (
        f"{len(hidden)} rows are hidden from this board and listed in hidden_rows with hidden_reason (data kept, scores "
        "unchanged): quants index v0.3 leaves out (tied with or no better than a smaller quant of the same model, pruned, "
        "skipped or dropped) and their effort twins, and on each board a larger quant of the same model that a paired "
        "bootstrap over that board's tasks puts no better than, or tied with, a smaller shown quant. "
        "scripts/build_leaderboard/hidden.py in harbor-hf-jobs.")})
    return data
