#!/usr/bin/env python3
"""Gemma 4 31B on the Local LLM Leaderboard Space's index.html, and a real maker colour for Flint v1.1 (Recursive SI).

User, 2026-12-30 ~12:30 UTC: "Gemma 4 can be on the plots, you determine whether it should be hidden by default or not".
Its rows come from the data files (runs.SUITE_ROWS["new1229-tb21-pi"]; gemma4-iq3xxs hidden at the filter level by
scripts/build_leaderboard/hidden.py). The page needs, for its base model Gemma-4-31B:
- a maker: Google (BASE_MAKER, MAKER_NAME) with a colour in ORG_COLORS, so its bars are not grey in the maker-coloured charts;
- its KV cache in KV_SPLIT (scripts/gguf_memory.py preset gemma-4-31b: 10 global layers x 4 KV heads x 512, K and V apart,
  = 80 KiB/token, 21.47 GB at 262,144 tokens, + 50 sliding layers x (1,024 + 512) x 16 x 256 = 1.26 GB), as the memory
  charts and space_memory_check.py read;
- a row note for UD-Q4_K_XL (DS_ROW_NOTES): no DeepSWE score, its run was stopped early under the low-score rule;
- a line under the page's notes with its repo, serving and licence (Apache 2.0).
Flint v1.1's maker (RecursiveSI) had only a stone-grey MAKER_EXTRA colour, outside ORG_COLORS: its AutomationBench bar read as
grey and the board check (fill == dash.colors[maker]) failed. It moves to ORG_COLORS with a pink of its own.
Colours: picked for distance from every ORG_COLORS entry in light and dark (CIE76 ΔE >= 22 for both).

The page is edited by several sessions, so this is a patch at anchors of the current index.html; each anchor must occur
exactly once, and a page that already has the patch is left unchanged.

    python3 scripts/space_gemma4_page.py patch IN.html OUT.html
"""
import sys

MARK = "'Gemma-4-31B': 'google'"

COLORS_ANCHOR = "      FermionResearch: ['#2A6478', '#8CC3D6'],"   # ORG_COLORS' last entry: the new ones go on the lines after it
COLORS_ADD = ("      RecursiveSI: ['#DB2777', '#F472B6'],      // Flint's maker (no run of its own): pink, apart from Loyal's rose and"
              " ukisai's magenta\n"
              "      google: ['#15803D', '#4ADE80'],           // Gemma's maker (no run of its own): Google green, deeper than"
              " Unsloth's emerald\n")
MAKER_EXTRA_OLD = "  const MAKER_EXTRA = {RecursiveSI: ['#57534E', '#D6D3D1']};   // Recursive Superintelligence (Flint): a black-and-white logo"
MAKER_EXTRA_NEW = ("  const MAKER_EXTRA = {};   // RecursiveSI (Flint) and google (Gemma) now have ORG_COLORS entries, so dash.colors"
                   " carries them")
MAKER_NAME_OLD = "  const MAKER_NAME = {RecursiveSI: 'Recursive SI'};"
MAKER_NAME_NEW = "  const MAKER_NAME = {RecursiveSI: 'Recursive SI', google: 'Google'};"
BASE_MAKER_OLD = "'GLM-5.4': 'zai-org', 'Hy4.1-flash': 'tencent'};"
BASE_MAKER_NEW = "'GLM-5.4': 'zai-org', 'Hy4.1-flash': 'tencent', 'Gemma-4-31B': 'google'};"
KV_ANCHOR = "      'Hy4.1-flash': {lin: 5.23, fix: 0.04, at: 262144},\n"
KV_ADD = ("      // Gemma-4-31B (scripts/gguf_memory.py gemma-4-31b): 10 of 60 layers global, 4 KV heads x 512, K and V cached apart\n"
          "      // = 80 KiB/token (21.47 GB at 262k), + 50 sliding layers x (1,024 window + 512 ubatch) x 16 KV heads x 256 (1.26 GB).\n"
          "      'Gemma-4-31B': {lin: 21.47, fix: 1.26, at: 262144},\n")
NOTES_ANCHOR = "  const DS_ROW_NOTES = [["
GEMMA_NOTE = ("DeepSWE run stopped early under the low-score rule (1 of 75 passed); traces show the model rarely runs tests on "
              "DeepSWE")
NOTES_NEW = NOTES_ANCHOR + "/^Gemma 4 31B UD-Q4_K_XL \\(llama\\.cpp\\b/, \"" + GEMMA_NOTE + "\"], ["
LI_ANCHOR = "      <li>Cost leaves out the CPU sandboxes"
LI_ADD = ("      <li>Gemma 4 31B: unsloth/gemma-4-31B-it-GGUF, Unsloth's UD-Q4_K_XL and UD-IQ3_XXS GGUFs of google/gemma-4-31B-it "
          "(Apache 2.0), served with llama.cpp b13119 and the GGUF's own chat template with thinking on (its top setting; Gemma 4 has "
          "no effort levels), the card's sampling (temperature 1.0, top-p 0.95, top-k 64), 262,144-token context, one H200 per job, "
          "4 tasks at a time. The UD-IQ3_XXS is hidden by default (Show hidden quants): it scores far below the UD-Q4_K_XL, with "
          "signs of quantization damage in its traces. The UD-Q4_K_XL's DeepSWE run was stopped early under our low-score rule "
          "(1 of 75 passed): the model rarely runs tests on DeepSWE, so it has no DeepSWE score. Not in the index, "
          "which needs a DeepSWE score.</li>\n")


def patch(html: str) -> str:
    if MARK in html:
        return html
    i = html.find(COLORS_ANCHOR)
    if i < 0 or html.count(COLORS_ANCHOR) != 1:
        raise SystemExit(f"anchor found {html.count(COLORS_ANCHOR)} times, expected 1: {COLORS_ANCHOR!r}")
    eol = html.index("\n", i) + 1
    html = html[:eol] + COLORS_ADD + html[eol:]
    edits = [(MAKER_EXTRA_OLD, MAKER_EXTRA_NEW), (MAKER_NAME_OLD, MAKER_NAME_NEW),
             (BASE_MAKER_OLD, BASE_MAKER_NEW), (KV_ANCHOR, KV_ANCHOR + KV_ADD), (NOTES_ANCHOR, NOTES_NEW),
             (LI_ANCHOR, LI_ADD + LI_ANCHOR)]
    for old, new in edits:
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
