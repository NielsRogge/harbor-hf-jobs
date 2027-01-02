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

Two levels (user 2026-12-30 ~09:50: "of the remaining hidden, I feel like it would still be useful for people to be able to
filter them (although they shouldn't be shown by default in the charts)"):
- "filter": left out of the default view of every table and chart; the page's "Show hidden quants" toggle brings them back,
  muted, with their `hidden_label` (short) and `hidden_reason` (full), and never with an index rank.
- "removed": REMOVED below, never on the page, not even behind the toggle (same message: "DeepSeek GSQ-RCO IQ1_S (high) =>
  we can indeed hide that one, since we do everything on highest reasoning effort now"; "GigaChat4 => these models score low
  so yes we can hide them").

Hidden rows keep their data: apply() moves them from `rows` (or `unranked`) to the file's `hidden_rows`, each with
`hidden_reason`, `hidden_label`, `hidden_level` and `hidden_from`, and adds a "hidden" meta note; unhide() restores them,
for scripts that read a published file back (grade_results_json, build_index_json --base). Scores are untouched: the v0.2
index keeps its composite, its shown rows are renumbered 1..n.
"""
from __future__ import annotations

import json
import re
from functools import cache
from pathlib import Path
from typing import Callable

# nemo-mxfp4-max was here from 2026-12-30 ~07:45 (released, ranked in v0.3) until ~13:55 (user: "keep Q4_K_XL and drop MXFP4").
TWIN_KEEP: frozenset[str] = frozenset()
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
# NemoChonk (user 2026-12-30 ~09:50: "check whether Unsloth's quants of NemoChonk aren't lossless versions of Mistral's one => if
# yes we can hide them"). Unsloth's page (unsloth.ai/docs/models/mistral-5-nemochonk, read 2026-12-30): "UD-Q8_K_XL is a
# lossless conversion of the original checkpoint" ("keeps the MXFP4 experts and stores the rest in BF16"), while
# "UD-Q4_K_XL keeps the original MXFP4 experts losslessly and stores the rest in Q8_0" (avg KLD 0.0016 against UD-Q8_K_XL,
# 98.28% top-1): only UD-Q8_K_XL is a lossless copy. Its other rows were already hidden (nemo-q8-gt, nemo-q8-gt-max,
# nemo-q8-max); nemo-q8 (high, tools template, TB 4.1 only) is hidden for it here. The UD-Q4_K_XL rows stay: not lossless,
# and nemo-q4-gt-max was ranked in index v0.2 and v0.3 until the user dropped it (2026-12-31 ~08:20, queue_suites.DROP_1231_ROWS).
LOSSLESS = "lossless copy of Mistral's official MXFP4"
_NEMO_Q8 = (f"{LOSSLESS} checkpoint (mistralai/NemoChonk-Nano-95B-A7B-Preview): Unsloth's UD-Q8_K_XL keeps its MXFP4 experts "
            "and stores the rest in BF16, \"a lossless conversion of the original checkpoint\" (unsloth.ai/docs/models/"
            "mistral-5-nemochonk)")
BOARD[ALL]["nemo-q8"] = _NEMO_Q8
# Gemma 4 31B (user 2026-12-30 ~12:30: "Gemma 4 can be on the plots, you determine whether it should be hidden by default or
# not"): UD-Q4_K_XL is shown; the smaller UD-IQ3_XXS is hidden at the filter level on every board, as decided then. It scores far
# below the Q4_K_XL (TB 2.1 board 28.7 over 87 graded vs 40.9 over 88, the board's 88 tasks; DeepSWE 0.0 over 111 graded) and its traces show quantization damage
# the Q4_K_XL does not (51% failed edits vs 20%, dropped identifier letters; PLAN.md 2026-12-30 11:08). An exception to test 2's
# direction (there the larger quant is hidden): a set decision with a label of its own (REASON_LABELS).
_GEMMA4_IQ3 = ("Lower-scoring smaller quant (TB 2.1 28.7 vs 40.9, DeepSWE 0.0) with signs of quantization damage")
BOARD[ALL]["gemma4-iq3xxs"] = _GEMMA4_IQ3
# Frontier API rows (user 2027-01-02 ~14:35 UTC: benchmark Claude Opus 5.6 and GPT-6.3-Astra "so they can be added to the index
# (and not shown by default)"): proprietary models on their providers' own APIs, a reference point for the local models. Filter
# level on every board: off the default view, back with the page's toggle, never an index rank (so they never push a local
# model down the ranking). As every API row they also stay unticked in the charts (scripts/space_api_off.py).
# docs/LEADERBOARD_RULES.md section 1.
FRONTIER_API_ROWS = ("api-opus56", "api-gpt63astra")
_FRONTIER_API = ("Frontier proprietary model on its provider's own API (user 2027-01-02): a reference point, not a local "
                 "model; hidden by default and not ranked in the index")
for _k in FRONTIER_API_ROWS:
    BOARD[ALL][_k] = _FRONTIER_API
# hidden_reason -> hidden_label for reasons that are a decision of their own (label() would not know their words)
REASON_LABELS = {_GEMMA4_IQ3: "far below the Q4_K_XL", _FRONTIER_API: "frontier API reference"}

# Evidence (user 2026-12-30 ~14:58: "we could still show them (not by default) with the toggle so that people know they aren't
# significantly better and sometimes a lot worse"): for a row index v0.3 leaves out as a tied or dropped quant, the closest
# smaller kept row it is tied with or worse than, and the paired difference (harbor_hf.keep_rule.evidence, written to
# keep_evidence.json by `python -m harbor_hf.keep_rule ... --evidence-out`). The row's hidden_reason starts with the sentence
# (keep_rule.sentence), its label says "tied with a smaller quant" or "worse than a smaller quant", and its hidden_vs holds the
# numbers for the page. Rows without evidence keep their earlier text.
EVIDENCE_FILE = Path(__file__).with_name("keep_evidence.json")


@cache
def evidence() -> dict[str, dict]:
    return json.loads(EVIDENCE_FILE.read_text())["rows"] if EVIDENCE_FILE.exists() else {}


# Lower-effort twins (the user's top-effort rule, 2026-12-30 ~09:50: "we do everything on highest reasoning effort now"; applied
# to every board ~15:05 after PR #352 put every shown row on the charts): on a board, a row is hidden at the filter level when a
# row of the same quant at a HIGHER reasoning effort (harbor_hf.reasoning_effort: same twin_base, effort as received) is shown
# on that board with a score. Where the higher-effort row has no score on a board yet (e.g. TB 4.1 runs still going), the
# lower-effort row stays shown there. API rows and local rows alike. Decided per board file in apply(), from its rows.
EFFORT_ORDER = ("off", "low", "medium", "default", "provider default", "high", "xhigh", "max")
SCORE_FIELDS = ("pass_rate", "tb21_score", "tb41_score", "ab_score", "tok_s", "index")


@cache
def _effort_of(key: str) -> tuple[str, str] | None:
    """(twin group, effort level as received) of a models.yaml row; None if unknown."""
    from harbor_hf import models
    from harbor_hf.reasoning_effort import received, twin_base
    m = models.load().get(key)
    if m is None:
        return None
    lvl = received((m.get("board") or {}).get("base_model"), (m.get("env") or {}).get("REASONING_EFFORT"),
                   api=key.startswith("api-"))
    return (twin_base(key), lvl) if lvl in EFFORT_ORDER else None


# The page builds each index row and its speed figures on the run's DeepSWE row (results.json): a hidden DeepSWE row would take
# a shown index row off the page. So on the DeepSWE and speed boards a lower-effort row the index shows stays shown (e.g. a
# quant whose top-effort TB 2.1 run is still going: index at the lower effort, DeepSWE already at the top one).
INDEX_LINKED = ("deepswe", "speed")
SPACE = "OpenEvals/local-llm-leaderboard"


@cache
def index_shown() -> frozenset[str]:
    """Keys of the index rows the live Space's index.json shows (ranked or unranked, not hidden); empty if it can't be read."""
    try:
        from huggingface_hub import hf_hub_download
        d = json.loads(Path(hf_hub_download(SPACE, "index.json", repo_type="space")).read_text())
    except Exception as ex:  # building without the Space: nothing is kept for the index's sake
        print(f"(hidden.index_shown: could not read {SPACE} index.json: {ex})")
        return frozenset()
    return frozenset(r["key"] for name in ("rows", "unranked") for r in d.get(name, []) if r.get("key"))


def lower_effort(shown: dict[str, dict], keep: frozenset[str] | set[str] = frozenset()) -> dict[str, str]:
    """{row key: hidden_reason} for the shown rows of a board file ({key: row}) that have a higher-effort twin with a score,
    except the keys in `keep`."""
    top: dict[str, str] = {}
    for k, r in shown.items():
        e = _effort_of(k)
        if e and any(r.get(f) is not None for f in SCORE_FIELDS):
            if e[0] not in top or EFFORT_ORDER.index(e[1]) > EFFORT_ORDER.index(top[e[0]]):
                top[e[0]] = e[1]
    out = {}
    for k in shown:
        e = _effort_of(k)
        if k not in keep and e and e[0] in top and EFFORT_ORDER.index(e[1]) < EFFORT_ORDER.index(top[e[0]]):
            out[k] = (f"Ran at {e[1]} reasoning effort; the same quant at {top[e[0]]} has a score on this board, and every model is "
                      "shown at its highest reasoning effort.")
    return out


FILTER, REMOVED_LEVEL = "filter", "removed"
_GIGA = ("removed (user 2026-12-30 ~09:50): GigaChat4 scores low; noncommercial licence, evaluation only")
REMOVED: dict[str, str] = {
    # only the high-effort row: its max twin (dsfgsq-iq1s-max) and every other effort twin stay at the filter level
    "dsfgsq-iq1s": ("removed (user 2026-12-30 ~09:50): DeepSeek-V4.1-Flash GSQ-RCO IQ1_S at high effort; every quant is "
                    "ranked at its highest reasoning effort now"),
    "giga4-q8": _GIGA,
    "giga4-q4km": _GIGA,
}
# Removed on some boards only: {board: {row key: why}}. gemma4-q4kxl (user 2026-12-30 ~12:30, Gemma 4 on the plots; the
# orchestrator's call: "Don't show a DeepSWE score"): its DeepSWE run was stopped early under the low-score rule (1 of 75 passed),
# so the v0.2 index would list it as incomplete with that partial DeepSWE score, and speed.json would give that run's timeouts.
# It stays on the TB 2.1 board (shown) and is left off the index and speed files until it has a full DeepSWE score.
_GEMMA4_Q4_DS = ("removed (2026-12-30) from the index and speed files: Gemma 4 31B UD-Q4_K_XL has no DeepSWE score; its DeepSWE run was stopped "
                 "early under the low-score rule (1 of 75 passed), so it is not in the index")
REMOVED_ON: dict[str, dict[str, str]] = {"index": {"gemma4-q4kxl": _GEMMA4_Q4_DS}, "speed": {"gemma4-q4kxl": _GEMMA4_Q4_DS}}
BOARDS = ("deepswe", "tb21", "tb41", "ab", "index", "speed")


def label(reason: str) -> str:
    """A few words for the page's hidden-row badge, from a hidden_reason."""
    if reason in REASON_LABELS:
        return REASON_LABELS[reason]
    r = reason.lower()
    if r.startswith("ran at ") and " reasoning effort; the same quant at " in r:
        return f"lower effort (ranked at {r.split(' reasoning effort; the same quant at ', 1)[1].split(' ', 1)[0]})"
    if "replaced by its newer file" in r:   # user 2026-12-31 ~08:20 (old Ora 2.5bpw): same size, so not "a smaller quant"
        return "replaced by a newer file"
    if r.startswith("worse than "):
        return "worse than a smaller quant"
    if r.startswith("not better than "):
        return "tied with a smaller quant"
    for words, short in (("removed (", "removed"), (LOSSLESS.lower(), LOSSLESS),
                         ("fine-tune no better than its base model", "no better than its base model"),  # keep rule 2026-12-30
                         ("overlap test", "no better than a smaller quant"),
                         ("tied with the smaller", "tied with a smaller quant"), ("8-bit", "8-bit not better than 4-bit"),
                         ("duplicates", "duplicate of an official release"), ("dropped from v0.3, tied", "tied with a smaller quant"),
                         ("dropped (", "dropped by us"), ("tied (", "tied with a smaller quant"), ("pruned (", "pruned"),
                         ("skipped (", "skipped")):
        if words in r:
            return short + (" (effort twin)" if r.startswith("effort twin") and short != "removed" else "")
    return "hidden"


# The page shows hidden_reason as it is: it carries the reason and the evidence only. Internal notes in the decision texts
# (who decided and when, PR numbers, queue row keys) stay in the code and PLAN.md; public() takes them out of the published
# string. The full text is still what label() and the logic here read.
_INTERNAL = (
    (re.compile(r"\s*\(user \d{4}-\d{2}-\d{2}[^)]*\)"), ""),                      # "(user 2026-12-30 ~09:50)"
    (re.compile(r"\buser \d{4}-\d{2}-\d{2}(?: ~?\d{1,2}:\d{2})?(?: UTC)?:\s*"), ""),  # "user 2026-12-30 ~14:52: "
    (re.compile(r"\s*\(\d{4}-\d{2}-\d{2}\)"), ""),                               # "tied (2026-12-28): " -> "tied: "
    (re.compile(r"\s*\(keep rule\)"), ""),
    (re.compile(r"\s*\(?\bPRs? #\d+(?:[/, ]+#?\d+)*\)?"), ""),
)
_KEY = re.compile(r"(?<![\w.\-/])[a-z0-9][a-z0-9.\-]*[a-z0-9](?![\w\-/])")


@cache
def _index_names() -> dict[str, str]:
    """{row key: run name} from the live Space's index.json (every list) and the keep-rule evidence; empty if unreadable."""
    out = {v["key"]: v["row"] for v in evidence().values() if v.get("key") and v.get("row")}
    try:
        from huggingface_hub import hf_hub_download
        d = json.loads(Path(hf_hub_download(SPACE, "index.json", repo_type="space")).read_text())
    except Exception:
        return out
    for name in ("rows", "unranked", "hidden_rows"):
        for r in d.get(name, []):
            if r.get("key") and r.get("model"):
                out[r["key"]] = r["model"]
    return out


def public(reason: str, names: dict[str, str] | None = None) -> str:
    """hidden_reason as published: `reason` without internal notes (user/date attributions, PR numbers, the keep-rule tag),
    with queue row keys replaced by run names (`names`, else the live index's; a key without a name is left as is)."""
    for rx, sub in _INTERNAL:
        reason = rx.sub(sub, reason)
    nm = names if names is not None else {}
    idx = _index_names()
    reason = _KEY.sub(lambda m: nm.get(m.group(0)) or idx.get(m.group(0)) or m.group(0), reason)
    reason = re.sub(r"\s{2,}", " ", reason).replace(" ,", ",").replace(" ;", ";").replace(" .", ".").strip().rstrip(",;").strip()
    return reason[:1].upper() + reason[1:] if reason else reason


def reasons(board: str) -> dict[str, str]:
    """{row key: why it is hidden on `board`}."""
    from scripts.build_index_json import v03_off_rows
    from scripts.queue_suites import EFFORT_BASE
    if board not in BOARDS:
        raise ValueError(f"unknown board {board!r}")
    from harbor_hf.keep_rule import sentence
    off = v03_off_rows()
    ev = evidence()
    out = {k: (f"{sentence(ev[k])} Left out of index v0.3: {why}" if k in ev else f"left out of index v0.3: {why}")
           for k, why in off.items()}
    for top, base in EFFORT_BASE.items():
        for k, twin in ((top, base), (base, top)):
            if twin in off and k not in out and k not in TWIN_KEEP:
                out[k] = f"effort twin of {twin}, left out of index v0.3: {off[twin]}"
    # the lower-effort row of a left-out top-effort twin that EFFORT_BASE does not list (models.yaml twin suffix, e.g.
    # tcap-nvfp4 of tcap-nvfp4-xhigh, keep rule 2026-12-30)
    from harbor_hf.reasoning_effort import twin_base
    for twin in off:
        k = twin_base(twin)
        if k != twin and k not in out and k not in TWIN_KEEP:
            out[k] = f"effort twin of {twin}, left out of index v0.3: {off[twin]}"
    out.update(BOARD[ALL])
    out.update(BOARD.get(board, {}))
    out.update(REMOVED)
    out.update(REMOVED_ON.get(board, {}))
    return out


def level(key: str, board: str | None = None) -> str:
    """"removed" (never on the page) or "filter" (behind the page's toggle) for a hidden row's key (on `board`: REMOVED_ON)."""
    return REMOVED_LEVEL if key in REMOVED or key in REMOVED_ON.get(board or "", {}) else FILTER


def unhide(data: dict) -> dict:
    """Put a published file's hidden rows back where they came from (in place); returns data."""
    for r in data.pop("hidden_rows", []):
        r = dict(r)
        for f in ("hidden_reason", "hidden_label", "hidden_level", "hidden_vs"):
            r.pop(f, None)
        data.setdefault(r.pop("hidden_from", "rows"), []).append(r)
    data["meta"] = [m for m in data.get("meta", []) if m.get("label") != "hidden"]
    return data


def apply(board: str, data: dict, key_of: Callable[[dict], str | None], lists: tuple[str, ...] = ("rows",),
          index_keys: frozenset[str] | set[str] | None = None) -> dict:
    """Move the rows of `lists` whose key reasons(board) names to data["hidden_rows"] (in place, idempotent); returns data.
    key_of(row) gives a row's queue key, or None for rows outside the queue (never hidden). index_keys: the keys of the index
    rows that will be shown (default: the live Space's, index_shown()); on INDEX_LINKED boards they are never hidden for lower
    effort."""
    unhide(data)
    why = dict(reasons(board))
    shown = {k: r for name in lists for r in data.get(name, []) if (k := key_of(r)) is not None and k not in why}
    keep = frozenset()
    if board in INDEX_LINKED:
        keep = index_shown() if index_keys is None else frozenset(index_keys)
    why.update(lower_effort(shown, keep))
    names = {k: r.get("model") or r.get("name") for name in lists for r in data.get(name, [])
             if (k := key_of(r)) is not None and (r.get("model") or r.get("name"))}
    hidden = []
    for name in lists:
        keep = []
        for r in data.get(name, []):
            k = key_of(r)
            if k is not None and k in why:
                h = dict(r, hidden_reason=public(why[k], names), hidden_label=label(why[k]), hidden_level=level(k, board),
                         hidden_from=name)
                if k in evidence() and not why[k].startswith("effort twin"):
                    h["hidden_vs"] = evidence()[k]
                hidden.append(h)
            else:
                keep.append(r)
        if name in data:
            data[name] = keep
    if "rows" in data and any("rank" in r for r in data["rows"]):
        ranked = [r for r in data["rows"] if r.get("rank") is not None]
        for i, r in enumerate(sorted(ranked, key=lambda r: r["rank"]), 1):
            r["rank"] = i
    data["hidden_rows"] = hidden
    data.setdefault("meta", []).append(meta_note(hidden))
    return data


def meta_note(hidden: list[dict]) -> dict:
    """The "hidden" meta entry for a file's hidden_rows."""
    n_rm = sum(r.get("hidden_level") == REMOVED_LEVEL for r in hidden)
    return {"label": "hidden", "value": (
        f"{len(hidden)} rows are hidden from this board and listed in hidden_rows with hidden_reason (data kept, scores "
        "unchanged): quants index v0.3 leaves out (tied with or no better than a smaller quant of the same model, pruned, "
        "skipped or dropped) and their effort twins, on each board a larger quant of the same model that a paired "
        "bootstrap over that board's tasks puts no better than, or tied with, a smaller shown quant, lossless copies "
        "of an official release, and a smaller quant far below its larger one with signs of quantization damage."
        f" {len(hidden) - n_rm} have hidden_level \"filter\": the page's \"Show hidden quants\" "
        f"toggle shows them, muted and unranked; {n_rm} have hidden_level \"removed\" and are never shown. "
        "scripts/build_leaderboard/hidden.py in harbor-hf-jobs.")}
