#!/usr/bin/env python3
"""Rename the boards' rows to the reasoning effort each actually ran at (index v0.2 labels; effort policy 2026-12-27).

    python3 scripts/effort_relabel.py --map                  # print {old name: new name} for every row
    python3 scripts/effort_relabel.py FILE.json ...          # rename rows in Space JSON files, in place
    python3 scripts/effort_relabel.py --version v0.2 FILE.html ...   # "Index v0.1" -> "Index v0.2" in page text

The builders name rows the new way with EFFORT_LABELS=1 (scripts/build_leaderboard/models.py). A Space file that is not
rebuilt from the traces (the DeepSWE board's results.json, which grade_results_json.py only regrades and matches by name;
ties.json, speed.json, ...) still carries the old names: this renames them with the same rule, so every board, the index
and the page's cross-links agree. Every string value or dict key equal to an old name is replaced, and a row dict whose
"model" is renamed gets its "reasoning_effort" field (results.json) set to the level it ran at; nothing else changes.
The map refuses to build if two rows would end up with one name. Writes local files only.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from harbor_hf import models  # noqa: E402
from scripts.build_leaderboard.models import describe, pi_name  # noqa: E402


LEVELS: dict[str, str] = {}  # new name -> the level the row ran at (rename_map fills it)


def rename_map() -> dict[str, str]:
    out: dict[str, str] = {}
    owner: dict[str, str] = {}
    for key in models.load():
        try:
            old, new = describe(key, labels=False), describe(key, labels=True)
        except AssertionError:  # rows without board fields are on no board
            continue
        for n in (new["model"], new["deepswe_model"], pi_name(new["model"])):
            LEVELS[n] = new["reasoning_effort"]
        for a, b in ((old["model"], new["model"]), (old["deepswe_model"], new["deepswe_model"]),
                     (pi_name(old["model"]), pi_name(new["model"]))):
            if a == b:
                owner.setdefault(b, key)
                continue
            if out.get(a, b) != b:
                raise SystemExit(f"{a!r} would become both {out[a]!r} and {b!r}")
            out[a] = b
            owner.setdefault(a, key)
    new_owner: dict[str, str] = {}
    for a, b in out.items():
        k = owner[a]
        if new_owner.setdefault(b, k) != k:
            raise SystemExit(f"two rows would be named {b!r}: {new_owner[b]} and {k}")
    for b, k in new_owner.items():  # a new name must not be another row's current name
        if owner.get(b, k) != k and b not in out:
            raise SystemExit(f"{k} would take {owner[b]}'s name {b!r}")
    return out


def apply(obj, mp: dict[str, str]):
    """(renamed copy, number of renamed strings)."""
    if isinstance(obj, str):
        return (mp[obj], 1) if obj in mp else (obj, 0)
    if isinstance(obj, list):
        res = [apply(x, mp) for x in obj]
        return [x for x, _ in res], sum(n for _, n in res)
    if isinstance(obj, dict):
        out, n = {}, 0
        for k, v in obj.items():
            k2, a = apply(k, mp) if isinstance(k, str) else (k, 0)
            v2, b = apply(v, mp)
            out[k2] = v2
            n += a + b
        if obj.get("model") in mp and "reasoning_effort" in out and LEVELS.get(out["model"]):
            out["reasoning_effort"] = LEVELS[out["model"]]
        return out, n
    return obj, 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("files", nargs="*")
    ap.add_argument("--map", action="store_true", help="print the rename map and exit")
    ap.add_argument("--version", metavar="V", help="HTML files: replace 'Index v0.1' with 'Index V' in their text")
    a = ap.parse_args(argv)
    if a.version:
        for f in a.files:
            p = Path(f)
            t = p.read_text()
            print(f"{f}: {t.count('Index v0.1')} x 'Index v0.1' -> 'Index {a.version}'")
            p.write_text(t.replace("Index v0.1", f"Index {a.version}"))
        return 0
    mp = rename_map()
    if a.map or not a.files:
        print(json.dumps(mp, indent=1, ensure_ascii=False))
        return 0
    for f in a.files:
        p = Path(f)
        data, n = apply(json.loads(p.read_text()), mp)
        p.write_text(json.dumps(data, indent=1, ensure_ascii=False) + "\n")
        print(f"{f}: {n} name(s) renamed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
