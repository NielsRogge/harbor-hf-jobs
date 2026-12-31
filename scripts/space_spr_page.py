#!/usr/bin/env python3
"""Memory-chart, maker and org-name entries on the Local LLM Leaderboard Space's index.html for the six Space-request rows queued
2026-12-31.

User, 2026-12-31 ~15:30 UTC: "models of https://huggingface.co/spaces/OpenEvals/local-llm-leaderboard/discussions?status=open&sort=reactions
(I would only do models with at least 20 likes on the model repo which havent been evaluated yet)" (models.yaml ornith15-q4km,
bonsai25-q20, minicpm5-q4km, sparkx26-q4km, inklingpi-q4kxl, ling3t-q6k; queue_suites SPR_ROWS). Their rows come from the data
files once a check publishes them (runs.SUITE_ROWS["spr-tb21-pi"]). The page needs, before that publish
(scripts/space_memory_check.py fails without them):
- KV_SPLIT entries for the four new base models (scripts/gguf_memory.py presets, f16; Bonsai is Qwen3.8-27B and the pi-adapted
  row Inkling 2 Mini, both already there):
    Qwen3.6-35B-A3B     (Ornith)  10 of 40 layers full attention x 2 KV heads x 256 = 20 KiB/token (5.37 GB at 262k), + Gated
                                  DeltaNet state of 30 layers (0.07 GB)
    MiniCPM5-15B-A2.5B            28 layers x 2 KV heads x 128 = 28 KiB/token (7.52 GB at 262k)
    Spark-X2.6-4B                 9 of 36 layers global x 4 KV heads x 256 = 36 KiB/token (9.66 GB at 262k), + 27 sliding layers
                                  x (512 window + 512 ubatch) x 4 KV heads x 256 (0.11 GB)
    Ling-3.0-tiny                 6 of 24 layers MLA, K-only latent 576 f16 = 6.75 KiB/token (0.91 GB at its 131,072 maximum),
                                  + 18 Kimi Delta Attention layers' state (0.02 GB)
- BASE_MAKER for them (Qwen, OpenBMB, XHToken, inclusionAI) and display names for the new orgs and makers.
Org colours (ORG_COLORS) are not set here: the palette has no free colour at the dE >= 31 the earlier picks used, and other
sessions add orgs at the same time; a new org without a colour takes the page's fallback until the publishing check picks one.
The page is edited by several sessions, so this is a patch of named JS tables in the current index.html: each table must occur
exactly once, and a key already in a table is left as it is (a fully patched page is unchanged).

    python3 scripts/space_spr_page.py patch IN.html OUT.html
"""
import re
import sys

KV_SPLIT = [
    ("Qwen3.6-35B-A3B", "{lin: 5.37, fix: 0.07, at: 262144}",
     "Qwen3.6-35B-A3B (Ornith-1.5-35B-A3B; gguf_memory.py qwen3.6-35b-a3b): 10 of 40 layers full attention x 2 KV heads x 256\n"
     "      // = 20 KiB/token (5.37 GB at 262k), + Gated DeltaNet state of 30 layers (0.07 GB)."),
    ("MiniCPM5-15B-A2.5B", "{lin: 7.52, fix: 0, at: 262144}",
     "MiniCPM5-15B-A2.5B (gguf_memory.py minicpm5-15b-a2.5b): 28 layers x 2 KV heads x 128 = 28 KiB/token (7.52 GB at 262k)."),
    ("Spark-X2.6-4B", "{lin: 9.66, fix: 0.11, at: 262144}",
     "Spark-X2.6-4B (gguf_memory.py spark-x2.6-4b): 9 of 36 layers global x 4 KV heads x 256 = 36 KiB/token (9.66 GB at 262k),\n"
     "      // + 27 sliding layers x (512 window + 512 ubatch) x 4 KV heads x 256 (0.11 GB)."),
    ("Ling-3.0-tiny", "{lin: 0.91, fix: 0.02, at: 131072}",
     "Ling-3.0-tiny (gguf_memory.py ling-3.0-tiny): 6 of 24 layers MLA, K-only latent (512 + 64) f16 = 6.75 KiB/token (0.91 GB at\n"
     "      // its 131,072-token maximum), + the state of 18 Kimi Delta Attention layers (0.02 GB)."),
]
BASE_MAKER = {"Qwen3.6-35B-A3B": "Qwen", "MiniCPM5-15B-A2.5B": "openbmb", "Spark-X2.6-4B": "XHToken", "Ling-3.0-tiny": "inclusionAI"}
MAKER_NAME = {"inclusionAI": "inclusionAI", "openbmb": "OpenBMB"}
ORG_NAME = {"ornith-ai": "Ornith", "prism-ml": "PrismML", "openbmb": "OpenBMB", "XHToken": "XHToken", "netprojects": "NetProjects",
            "bartowski": "bartowski"}


def _js_key(k: str) -> str:
    return k if re.fullmatch(r"[A-Za-z_]\w*", k) else f"'{k}'"


def _table(html: str, start: str) -> tuple[int, int]:
    """(index of the table's opening brace, index of its closing brace) for the one `start` in html."""
    n = html.count(start)
    if n != 1:
        raise SystemExit(f"table found {n} times, expected 1: {start!r}")
    i = html.index(start) + len(start) - 1
    depth = 0
    for j in range(i, len(html)):
        depth += {"{": 1, "}": -1}.get(html[j], 0)
        if depth == 0:
            return i, j
    raise SystemExit(f"unclosed table: {start!r}")


def _has(body: str, key: str) -> bool:
    return re.search(rf"(^|[{{,\s])({re.escape(key)}|'{re.escape(key)}'):", body) is not None


def _add_inline(html: str, start: str, entries: dict) -> str:
    i, j = _table(html, start)
    new = [f"{_js_key(k)}: '{v}'" for k, v in entries.items() if not _has(html[i:j], k)]
    if not new:
        return html
    head = html[:j].rstrip()
    sep = "" if head.endswith(("{", ",")) else ","
    return head + sep + (" " if sep or not head.endswith("{") else "") + ", ".join(new) + html[j:]


def patch(html: str) -> str:
    i, j = _table(html, "const KV_SPLIT = {")
    add = "".join(f"      // {c}\n      '{k}': {v},\n" for k, v, c in KV_SPLIT if not _has(html[i:j], k))
    if add:
        k = html.rindex("\n", i, j) + 1  # the line of the closing brace
        html = html[:k] + add + html[k:]
    html = _add_inline(html, "const BASE_MAKER = {", BASE_MAKER)
    html = _add_inline(html, "const MAKER_NAME = {", MAKER_NAME)
    html = _add_inline(html, "window.dsOrgName = {", ORG_NAME)
    return html


def main(argv: list[str]) -> int:
    if len(argv) != 4 or argv[1] != "patch":
        print(__doc__, file=sys.stderr)
        return 2
    src = open(argv[2], encoding="utf-8").read()
    out = patch(src)
    open(argv[3], "w", encoding="utf-8").write(out)
    print("unchanged (already patched)" if out == src else "patched")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
