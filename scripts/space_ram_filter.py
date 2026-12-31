#!/usr/bin/env python3
"""Filter runs by VRAM and system RAM together on the Local LLM Leaderboard Space's index.html.

Requested 2026-12-31: filter "8 GB VRAM + 32 GB RAM" and see only the models that fit, from the "With the experts in system
RAM" figures. The run menus' Memory chip "GPU + RAM" compared only the VRAM part, and "Fits in" started at 16 GB. This patch:
- adds 8 and 12 GB to the "Fits in" sizes, labelled "Fits in VRAM (GB)" on the experts-in-RAM chart;
- adds a "System RAM (GB)" row of chips to every run menu that has the GPU + RAM figures. Picking a size switches Memory to
  "GPU + RAM"; switching Memory to another kind clears it;
- with a RAM size chosen, keeps a run when it fits with its experts in system RAM (min_offload_vram_gb and offload_ram_gb), or
  wholly on the GPU (min_vram_gb, with the input tables in the RAM: min_unified_gb - min_vram_gb). Either size may be left out.
The page's context and tables-on-SSD settings apply, as to the other memory filters.

A patch at anchors of the current page; a page that already has it is left unchanged.

    python3 scripts/space_ram_filter.py IN.html OUT.html
"""
import sys

MARK = "ram-filter-1231"
EDITS = (
    ("const MEM_GB = [16, 24, 32, 48, 64, 96];",
     "const MEM_GB = [8, 12, 16, 24, 32, 48, 64, 96], RAM_GB = [16, 32, 48, 64, 96, 128, 192];   // ram-filter-1231"),
    ("precision: new Set(), fits: new Set(), memkind:", "precision: new Set(), fits: new Set(), ram: new Set(), memkind:"),
    ("const memMatch = (st, r) => { if (!st.fits.size) return true; const v =",
     """// GPU + RAM with a system RAM size: the experts in RAM, or the whole model on the GPU (its input tables in RAM), must fit both sizes.
  const ramMatch = (st, r) => { const cap = (s) => (s.size ? Math.max(...[...s].map(Number)) : Infinity), V = cap(st.fits), R = cap(st.ram);
    const ok = (v, m) => v != null && v !== '' && +v <= V && m <= R + 1e-6;
    return r.min_offload_vram_gb != null && (ok(r.min_offload_vram_gb, +r.offload_ram_gb) || ok(r.min_vram_gb, r.min_unified_gb - r.min_vram_gb)); };
  const memMatch = (st, r) => { if (st.ram.size) return ramMatch(st, r); if (!st.fits.size) return true; const v ="""),
    ("['fits', 'Fits in (GB)', MEM_GB.map((v) => String(v))],",
     "['fits', n === 'frontierOff' ? 'Fits in VRAM (GB)' : 'Fits in (GB)', MEM_GB.map((v) => String(v))],\n"
     "      ...(n === 'frontierVram' || n === 'frontierUni' ? [] : [['ram', 'System RAM (GB)', RAM_GB.map((v) => String(v))]]),"),
    ("const SINGLE = {fits: false, memkind: true};", "const SINGLE = {fits: false, ram: false, memkind: true};"),
    ("if (!on || SINGLE[key]) st[key].add(v); }",
     "if (!on || SINGLE[key]) st[key].add(v);\n"
     "            if (key === 'ram' && st.ram.size) st.memkind = new Set(['GPU + RAM']); if (key === 'memkind' && v !== 'GPU + RAM') st.ram.clear(); }"),
    ("st.fits.clear(); st.memkind =", "st.fits.clear(); st.ram.clear(); st.memkind ="),
    ("per the Memory chips) is at most that size; API and vLLM runs drop out.",
     "per the Memory chips) is at most that size; API and vLLM runs drop out. \"System RAM\" adds a second limit for a PC with a "
     "graphics card, e.g. 8 GB VRAM + 32 GB RAM: a run stays if it fits both with its experts in system RAM, or fits wholly on "
     "the GPU. The sizes are what the model needs, so leave room for the operating system and other programs."),
)


def patch(html: str) -> str:
    if MARK in html:
        return html
    for old, new in EDITS:
        if html.count(old) != 1:
            raise SystemExit(f"anchor found {html.count(old)} times, not once: {old[:90]}")
        html = html.replace(old, new)
    return html


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit(__doc__)
    with open(sys.argv[1], encoding="utf-8", newline="") as f:
        page = f.read()
    with open(sys.argv[2], "w", encoding="utf-8", newline="") as f:
        f.write(patch(page))
