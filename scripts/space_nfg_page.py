#!/usr/bin/env python3
"""Memory-chart and maker entries on the Local LLM Leaderboard Space's index.html for the two rows queued 2026-12-30.

User, 2026-12-30 ~17:50 UTC: "We can queue the NemoChonk-Flash and Gemma 4 26B-A4B GGUFs" (models.yaml nemoflash-mxfp4,
gemma426-q4kxl; queue_suites NFG_ROWS). Their rows come from the data files once a check publishes them
(runs.SUITE_ROWS["nfg-tb21-pi"]). The page needs, before that publish (scripts/space_memory_check.py fails without them):
- KV_SPLIT entries for the two new base models (scripts/gguf_memory.py presets, f16, at 262,144 tokens):
    Gemma-4-26B-A4B          5 of 30 layers global x 2 KV heads x 512, K and V cached apart = 20 KiB/token (5.37 GB),
                             + 25 sliding layers x (1,024 window + 512 ubatch) x 8 KV heads x 256 (0.31 GB)
    Mistral-5-Flash-Preview  12 of 92 layers attention x 1 KV head x 256 (K, V) + 8-head indexer keys x 128 = 15 KiB/token
                             (4.03 GB), + the Gated DeltaNet state of 40 linear layers (0.06 GB)
- BASE_MAKER for both (Google; Mistral AI), so their bars take the maker colour in the maker-coloured charts;
- a colour and display name for ggml-org (the Flash GGUF's publisher; no run of its own before): olive gold, picked for
  distance from every ORG_COLORS entry (CIE76 dE >= 31 in light and dark).
The page is edited by several sessions, so this is a patch at anchors of the current index.html; each anchor must occur
exactly once, and a page that already has the patch is left unchanged.

    python3 scripts/space_nfg_page.py patch IN.html OUT.html
"""
import sys

MARK = "'Gemma-4-26B-A4B': 'google'"

EDITS = [
    ("      google: ['#15803D', '#4ADE80'],",
     "      'ggml-org': ['#827A16', '#E8E07C'],       // ggml-org (llama.cpp's own GGUFs, e.g. Mistral 5 Flash MXFP4): olive gold\n"
     "      google: ['#15803D', '#4ADE80'],"),
    ("'Hy4.1-flash': 'tencent', 'Gemma-4-31B': 'google'};",
     "'Hy4.1-flash': 'tencent', 'Gemma-4-31B': 'google',\n"
     "    'Gemma-4-26B-A4B': 'google', 'Mistral-5-Flash-Preview': 'mistralai'};"),
    ("      'Gemma-4-31B': {lin: 21.47, fix: 1.26, at: 262144},\n",
     "      'Gemma-4-31B': {lin: 21.47, fix: 1.26, at: 262144},\n"
     "      // Gemma-4-26B-A4B (scripts/gguf_memory.py gemma-4-26b-a4b): 5 of 30 layers global, 2 KV heads x 512, K and V cached apart\n"
     "      // = 20 KiB/token (5.37 GB at 262k), + 25 sliding layers x (1,024 window + 512 ubatch) x 8 KV heads x 256 (0.31 GB).\n"
     "      'Gemma-4-26B-A4B': {lin: 5.37, fix: 0.31, at: 262144},\n"
     "      // Mistral-5-Flash-Preview (NemoChonk-Flash-422B-A24B; gguf_memory.py nemochonk-flash): 12 of 92 layers attention x 1 KV\n"
     "      // head x 256 + 8-head indexer keys x 128 = 15 KiB/token (4.03 GB at 262k), + Gated DeltaNet state of 40 layers (0.06 GB).\n"
     "      'Mistral-5-Flash-Preview': {lin: 4.03, fix: 0.06, at: 262144},\n"),
    ("mistralai: 'Mistral AI', Jundot: 'Jundot'",
     "mistralai: 'Mistral AI', Jundot: 'Jundot', 'ggml-org': 'ggml-org'"),
]


def patch(html: str) -> str:
    if MARK in html:
        return html
    for old, new in EDITS:
        n = html.count(old)
        if n != 1:
            raise SystemExit(f"anchor found {n} times, expected 1: {old[:80]!r}")
        html = html.replace(old, new)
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
