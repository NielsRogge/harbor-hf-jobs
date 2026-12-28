"""Write effort_table.json for the eval-jobs-monitor Space: per model repo, the effort a job with no REASONING_EFFORT runs at.

    python scripts/build_monitor_effort.py [OUT]   (default: effort_table.json in the current directory)

Upload it with harbor_hf/monitor_effort.py (as monitor_effort.py) to OpenEvals/eval-jobs-monitor; the Space's Effort column
reads both. Rebuild and re-upload after adding a model to harbor_hf/models.yaml or changing reasoning_effort.LEVELS.

Each repo's base model is REPO_BASE's, else its rows' board base_model, else their board family, else a known base model
whose name is in the repo id. Its label (reasoning_effort.received with no REASONING_EFFORT): the template default for a local server, "none" for
a model whose template has no effort setting (not in LEVELS, or a NO_EFFORT_ROWS row), "default (provider)" for an API row.
A repo whose base model is unknown, or whose rows disagree, gets "?".
"""
from __future__ import annotations

import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from harbor_hf import models, monitor_effort as M, reasoning_effort as R  # noqa: E402


def _norm(s: str) -> str:
    return "".join(ch for ch in s.lower() if ch.isalnum())


# Repos whose models.yaml rows name no base model or family (rows off every board), from the rows' own comments.
REPO_BASE = {
    "LoyalAI/Loyal-Puli-30B": "Muse-Glimmer-1.5-30B",  # puli30b: "Loyal's ternary Muse Glimmer 1.5 checkpoint"
}


def base_of(key: str, row: dict, known: set[str]) -> str | None:
    board = row.get("board") or {}
    repo_id = M.model_repo(row.get("env") or {})[0] or ""
    if repo_id in REPO_BASE:
        return REPO_BASE[repo_id]
    if board.get("base_model"):
        return board["base_model"]
    if board.get("family") in known:
        return board["family"]
    repo = _norm(repo_id)
    hits = sorted((b for b in known if _norm(b) and _norm(b) in repo), key=len, reverse=True)
    return hits[0] if hits else None


def label(base: str | None, api: bool, no_effort_row: bool = False) -> str:
    if base is None:
        return M.UNKNOWN
    if no_effort_row and not api:
        return M.NONE
    got = R.received(base, None, api=api)
    return {"default": M.NONE, R.API_DEFAULT: M.PROVIDER}.get(got, got)


def build(rows: dict[str, dict]) -> dict:
    known = {(r.get("board") or {}).get("base_model") for r in rows.values()} | set(R.LEVELS)
    known.discard(None)
    seen: dict[str, dict[str, set[str]]] = {}
    bases: dict[str, set[str]] = {}
    for key, row in rows.items():
        repo, _ = M.model_repo(row.get("env") or {})
        if not repo:
            continue
        base = base_of(key, row, known)
        no_eff = key in R.NO_EFFORT_ROWS
        s = seen.setdefault(repo, {"local": set(), "api": set()})
        s["local"].add(label(base, False, no_eff))
        s["api"].add(label(base, True, no_eff))
        bases.setdefault(repo, set()).add(base or "?")
    out = {}
    for repo, s in sorted(seen.items()):
        entry = {}
        for kind, labels in s.items():
            sure = labels - {M.UNKNOWN}
            entry[kind] = sure.pop() if len(sure) == 1 else M.UNKNOWN  # rows disagree, or no base model known
        entry["base_model"] = ", ".join(sorted(bases[repo] - {"?"})) or "?"
        out[repo] = entry
    return {"source": "harbor_hf/models.yaml + harbor_hf/reasoning_effort.py (scripts/build_monitor_effort.py)",
            "repos": out}


def main(argv: list[str]) -> None:
    path = argv[1] if len(argv) > 1 else "effort_table.json"
    table = build(models.load())
    with open(path, "w") as f:
        json.dump(table, f, indent=1, sort_keys=True)
        f.write("\n")
    unk = [r for r, e in table["repos"].items() if M.UNKNOWN in (e["local"], e["api"])]
    print(f"{path}: {len(table['repos'])} repos; '?' for {len(unk)}: {', '.join(unk) or '-'}")


if __name__ == "__main__":
    main(sys.argv)
