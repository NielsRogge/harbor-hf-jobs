"""Correct the KV cache in the leaderboard's memory figures and name its format (Space discussion 83).

llama.cpp's own planner (llama-fit-params b13638, `-c 262144 -np 1`, on the GGUF headers with the weights as sparse zeros)
against what the page counted, GB at 262,144 tokens:
  Inkling 2 Mini      8.8, not 4.4: layers 6-17 run 3 times, each pass with its own cache (48 slots, 8 of them global)
  Qwen4-35B-A3B       6.8, not 5.7: the sparse-attention indexer keys take 512 B per layer and token (f16), not 64
  Qwen3.8-Flash-Next  8.2, not 7.4: the same keys, counted at 256 B
Muse Glimmer 1.5 and Hy4.1-flash agree with the page. The llama.cpp rows' min. VRAM and unified memory go up by the
difference. Qwen4's EXL3 and vLLM rows keep 5.7 GB: how those engines store the indexer keys was not measured.
Hover cards now give the format the figure assumes (F16; vLLM rows: the checkpoint's own).

index.html and results.json must be published in one commit (the page splits a row's figure with its own KV table):
    python3 scripts/space_kv_cache.py IN_DIR OUT_DIR
"""
import json
import sys
from pathlib import Path

from space_bar_logos import apply

MARK = "KV_EXL3"
ADD = {"Inkling 2 Mini": 4.4, "Qwen4-35B-A3B": 1.1, "Qwen3.8-Flash-Next": 0.8}

EDITS = [
    ("""Checked with llama.cpp's llama-fit-params at 32k/131k/262k on Qwen4 and
    // Muse Glimmer 1.5 UD-Q4_K_XL: the KV cache is linear in the context to within 1 MiB, with 60-100 MiB fixed.""",
     """Checked with llama.cpp's llama-fit-params (b13638) at 32k/131k/262k on Qwen4,
    // Qwen3.8-Flash-Next, Inkling 2 Mini (its looped layers keep a cache per pass: 48 slots) and Muse Glimmer 1.5. All f16."""),
    ("'Qwen4-35B-A3B': {lin: 5.6, fix: 0.1, at: 262144}, 'Inkling 2 Mini': {lin: 4.3, fix: 0.1, at: 262144}",
     "'Qwen4-35B-A3B': {lin: 6.7, fix: 0.1, at: 262144}, 'Inkling 2 Mini': {lin: 8.6, fix: 0.2, at: 262144}"),
    ("'Qwen3.8-Flash-Next': {lin: 7.3, fix: 0.1, at: 262144}", "'Qwen3.8-Flash-Next': {lin: 8.1, fix: 0.1, at: 262144}"),
    ("    window.dsMem = {ctx: 262144, ssd: true};",
     """    // EXL3 rows keep the estimate from config.json: how ExLlamaV3 stores Qwen4's indexer keys was not measured.
    const KV_EXL3 = {'Qwen4-35B-A3B': {lin: 5.6, fix: 0.1, at: 262144}};
    const kvSplit = (r) => { const b = memBase(r); return (r.engine === 'TabbyAPI' && KV_EXL3[b]) || KV_SPLIT[b]; };
    // Base models our runs served with another cache format than the F16 the figures assume (harbor_hf/models.yaml).
    const KV_RUN_NOTE = {'GigaChat4-37B-A4B': 'The figure assumes an F16 KV cache; our runs used a smaller Q8_0 one.'};
    window.dsMem = {ctx: 262144, ssd: true};"""),
    ("const k = KV_SPLIT[memBase(r)], d = k ?", "const k = kvSplit(r), d = k ?"),
    ("const mb = memBase(r), k = KV_SPLIT[mb], dr", "const mb = memBase(r), k = kvSplit(r), dr"),
    ("${m.kv_dtype === 'fp8' ? 'FP8 ' : ''}KV cache)", "${m.kv_dtype ? m.kv_dtype.toUpperCase() + ' ' : ''}KV cache)"),
    ("'Context memory (KV cache), ' + tok", "'Context memory (F16 KV cache), ' + tok"),
    ("'Drafter context memory, ' + tok", "'Drafter context memory (F16), ' + tok"),
    ("      return {vram: gb(V), unified: gb(U), segs: segs.map((s) => ({...s, gb: gb(s.v)})), note};",
     "      return {vram: gb(V), unified: gb(U), segs: segs.map((s) => ({...s, gb: gb(s.v)})), "
     "note: [KV_RUN_NOTE[mb], note].filter(Boolean).join(' ')};"),
    ("the same 5.7 GB f16 KV cache and 1.5 GB of buffers",
     "a 5.7 GB f16 KV cache (an estimate; llama.cpp needs 6.8 GB for Qwen4, and we didn't measure ExLlamaV3's) and 1.5 GB of buffers"),
    ("the same KV cache per base model as the GGUF runs (FP8 for NemoChonk MXFP4, as its checkpoint sets)",
     "a KV cache worked out per base model (FP8 for NemoChonk MXFP4, as its checkpoint sets; 5.7 GB for Qwen4, an estimate we "
     "didn't measure on vLLM)"),
    ("(5.7 GB for Qwen4, whose 30 of 40 layers are linear attention; 4.4 GB for Inkling 2 Mini, whose 20 of 24 layers use a "
     "1,024-token window)",
     "(6.8 GB for Qwen4, whose 30 of 40 layers are linear attention; 8.8 GB for Inkling 2 Mini, which runs 12 of its 24 layers "
     "three times, each pass with its own cache; both corrected on 2026-12-29 with llama.cpp's own memory planner, from 5.7 and "
     "4.4 GB)"),
]

# The generator's source, which results.json carries in its meta.
SOURCE_EDITS = [
    ('KV_GB = {"Qwen4-35B-A3B": 5.7, "Inkling 2 Mini": 4.4,',
     '# Corrected 2026-12-29 with llama-fit-params b13638 (scripts/space_kv_cache.py): the indexer keys take 512 B per layer and\n'
     '# token, and Inkling\'s looped layers keep a cache per pass (8 global slots). EXL3 rows keep 5.7 (not measured).\n'
     'KV_GB = {"Qwen4-35B-A3B": 6.8, "Inkling 2 Mini": 8.8,'),
    ('"Qwen3.8-Flash-Next": 7.4,', '"Qwen3.8-Flash-Next": 8.2,'),
    ('vram = g["core"] + KV_GB[base] + OVERHEAD_GB', 'vram = g["core"] + (5.7 if "EXL3-" in key else KV_GB[base]) + OVERHEAD_GB'),
]


def patch(html):
    if MARK in html:
        raise SystemExit("already patched")
    return apply(html, EDITS)


def patch_results(text):
    d = json.loads(text)
    src = next(m for m in d["meta"] if "KV_GB = {" in m["value"])
    src["value"] = apply(src["value"], SOURCE_EDITS)   # fails when already patched
    n = 0
    for r in d["rows"]:
        add = ADD.get(r["base_model"])
        if add and r["engine"] == "llama.cpp" and r.get("min_vram_gb"):
            for f in ("min_vram_gb", "min_unified_gb"):
                r[f] = round(r[f] + add, 1)
            n += 1
    print(f"{n} rows changed")
    return json.dumps(d, indent=1)


if __name__ == "__main__":
    src, out = map(Path, sys.argv[1:])
    new = {"index.html": patch((src / "index.html").read_bytes().decode()),
           "results.json": patch_results((src / "results.json").read_text())}
    for name, text in new.items():
        (out / name).write_bytes(text.encode())
