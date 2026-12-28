#!/usr/bin/env python3
"""Minimum memory of the vLLM rows of the Local LLM Leaderboard (OpenEvals/local-llm-leaderboard): the `vllm_mem` field
the page's "Minimum memory" hover card reads for a vLLM row (index.html dsMemParts).

    python3 scripts/vllm_memory.py RESULTS.json OUT.json   # set vllm_mem on results.json's vLLM rows (nothing else changes)
    python3 scripts/vllm_memory.py --check                 # recount the byte totals below from the Hub's safetensors headers

build_leaderboard.models.describe() sets the field on tb21.json / tb41.json rows; index.json rows take it from their results.json row.
It is a field of its own, not min_vram_gb / min_unified_gb: the memory charts, the "Fits in" filters and the table's memory
columns stay GGUF and EXL3 only, as before.

Worked out as the GGUF rows' figures (the scratchpad's viz/build_rows.py): for one request at 262,144 tokens,
  weights   the checkpoint's safetensors as vLLM loads them (file sizes on the Hub at the revision the runs used, which was
            main; the weights didn't change between the runs), vision encoder included (vLLM loads it, the runs didn't turn
            it off); the MTP head only where the run speculated with it (NemoChonk), otherwise vLLM skips it;
  tables    Qwen4's per-layer n-gram table: vLLM keeps it in pinned system RAM ("weight_device=cpu, pinned=True" in the run
            logs), so it counts toward unified memory only, as llama.cpp's input tables do. Token embeddings are on the GPU;
  KV        the same KV cache and state per base model as its GGUF rows (build_rows.py KV_GB / index.html KV_SPLIT); vLLM's
            cache dtype is the model's bf16 (kv_cache_dtype=auto), as llama.cpp's f16, except NemoChonk: its params.json sets
            fp8_kv_cache and fp8_indexer (vLLM log: kv_cache_dtype=fp8_ds_mla), so its KV and indexer keys take half;
  working   1.5 GB, as for llama.cpp. vLLM itself reserves --gpu-memory-utilization 0.92 of the GPU and fills it with KV
            cache for many requests: these figures are the least memory to load the model and run one request, not that.
A packed checkpoint that the runs unpacked losslessly for vLLM (Loyal Puli 1.5, `packed` in CHECKPOINTS) is counted as the
packed file a local user loads instead, the way its GGUF rows would be: weights = the GGUF's tensors without token_embd,
token embeddings in system RAM (unified memory only, as llama.cpp keeps them), the same KV cache, 1.5 GB of llama.cpp
buffers. Its context is capped at the model's maximum (`max_ctx`), as the page's KV_SPLIT `at` does for Muse Glimmer 30B.
Sizes in GB (1e9 bytes). The page rounds each part to 0.1 GB and adds them up, so its totals match vram_gb / unified_gb.
"""
from __future__ import annotations

import json
import math
import re
import sys
from pathlib import Path

GB = 1e9
OVERHEAD_GB = 1.5
AT = 262144

# Bytes per checkpoint, from the safetensors headers at `rev` (--check recounts them): every *.safetensors file, the token
# embedding, the n-gram table and the MTP head.
CHECKPOINTS = {
    "bottlecapai/ThinkingCap-Qwen4-35B-A3B-FP8": dict(
        rev="4aba5d78d4b4a770c707a12ba125f4205a9b261b", base="Qwen4-35B-A3B",
        files=60_165_540_338, embed=1_017_118_720, ngram=20_480_459_010, mtp=912_139_776),
    # W4A16 compressed-tensors, main as of the req-*-pi runs (2026-12-24, no revision pinned); they left MTP off.
    "bottlecapai/ThinkingCap-Qwen4-35B-A3B-NVFP4": dict(
        rev="e3df35a81e89b0f40a26e5e37b8746d7c1c89984", base="Qwen4-35B-A3B",
        files=45_717_013_418, embed=1_017_118_720, ngram=20_480_459_010, mtp=559_624_704),
    "ukisai/Swift-Qwen4-35B-A3B-FP8": dict(
        rev="b26b57950f05e9163fd106080b3f1fe1cb29b83a", base="Qwen4-35B-A3B",
        files=60_165_729_194, embed=1_017_118_720, ngram=20_480_459_010, mtp=912_139_776),
    "nvidia/Qwen4-35B-NVFP4": dict(
        rev="00b1f612ea8c24739c2fc38d010d92ce54349e22", base="Qwen4-35B-A3B",
        files=46_877_949_588, embed=1_017_118_720, ngram=20_480_459_012, mtp=1_717_249_536),
    "meta-models/Muse-Glimmer-1.5-30B-NVFP4": dict(
        rev="10be8b0abc62ea899ac715f7d9ad29517b203604", base="Muse Glimmer 1.5",
        files=17_401_429_896, embed=756_467_716, ngram=0, mtp=0),
    # Mistral format (consolidated-*.safetensors, --load-format mistral): tok_embeddings, mtp_* tensors.
    "mistralai/NemoChonk-Nano-95B-A7B-Preview": dict(
        rev="001e8a39c5a0559a4da5683056bcc5547f0a2a18", base="NemoChonk-Nano-95B-A7B",
        files=63_290_582_542, embed=1_610_612_736, ngram=0, mtp=1_878_470_656),
    # Packed ternary checkpoint (glimmer-ternary-v1, 6.6 GB of *.st files): VLLM_UNPACK runs the repo's unpack.py, which writes
    # the text model as plain bf16 safetensors, and vLLM loads those (quantization=None, dtype=bfloat16 in the run logs), so
    # the GPU holds the unpacked size: unpack.py asserts 55,709,561,856 bytes over 627 tensors, the 202,048 x 6,656 bf16
    # embedding included (lm_head is untied and counts as weights). Text only: no vision encoder (--language-model-only).
    # The runs loaded nielsr's copy (`src`) at `rev`; its packed files match LoyalAI's, which the board links.
    # The unpack is lossless (Loyal: the 16-bit decode matches the packed model and vLLM token for token), so the scores hold
    # for the packed model, and the board shows the packed local footprint (`packed`): Loyal's TQ1_G GGUF, which keeps the
    # ternary matrices bit for bit (4-bit KV projections exact; output head and embedding Q4_1) and runs on their patched
    # llama.cpp b13449 with CPU and Apple Metal kernels (no CUDA). It is the 6.98 GB packed format as one file with GPU
    # kernels: 7.6 GB, as the GGUF rows count theirs (tensor bytes from the header; token_embd* = `input`, the rest `core`).
    # MLX's puli_mlx.py (2-bit in memory) peaked at 9.6 GB on a short prompt on an M5 Max; this gives 9.6 GB unified at 32k.
    # max_ctx: the model's context (131,072, GGUF context_length), which the runs used too (VLLM_MAX_LEN, PI_CONTEXT_WINDOW).
    "LoyalAI/Loyal-Puli-1.5-30B": dict(
        rev="afd364d368f56e19ed7da748d27979fa8e6dd508", base="Muse Glimmer 1.5", src="nielsr/Loyal-Puli-1.5-30B",
        unpacked=True, text_only=True, files=55_709_561_856, embed=2_689_662_976, ngram=0, mtp=0, max_ctx=131072,
        packed=dict(repo="LoyalAI/Loyal-Puli-1.5-30B-GGUF", rev="1942c4667ec1ac4ba2c64513739f3b99390ab983",
                    file="Loyal-Puli-1.5-30B-TQ1_G.gguf", quant="TQ1_G", size=7_603_581_504,
                    core=6_749_335_552, input=841_070_592, engine="llama.cpp")),
    # Tencent's INT4 checkpoint (INT4 experts, FP8 attention projections), served by Tencent's vLLM image. ngram: the four
    # Engram tables (engram_layer.multi_head_embedding, BF16), which vLLM keeps in host RAM (vLLM recipe), as Qwen4's n-gram
    # table; their small key/value projections stay with the weights. vision: the ViT (vit.*), not loaded (--language-model-
    # only). mtp: the built-in DFly2.1 drafter (model.dfly_layers.*), not loaded: the runs don't speculate (models.yaml). With
    # `spec`, a run that did would count it; it reads the target's KV cache and sparse indices, so it adds no KV cache.
    "tencent/Hy4.1-flash-INT4": dict(
        rev="511b3709fccd1889fbc2f5abb8b957fbdbaf1872", base="Hy4.1-flash", text_only=True,
        files=215_391_813_524, embed=742_391_808, ngram=126_721_231_872, mtp=1_277_709_840, vision=933_258_720),
    # Nanbeige4.3-3B BF16, main as of the nanb-*-pi-nanb43-bf16v runs (2026-12-24/25; vLLM's snapshot path names this
    # revision). Text only, no MTP head; lm_head is untied (counts as weights). Context 262,144 (its config allows 524,288).
    "Nanbeige/Nanbeige4.3-3B": dict(
        rev="1839e48bbb22c1991b1b7ff53122a26d981fc82d", base="Nanbeige4.3-3B", text_only=True,
        files=8_339_624_728, embed=1_020_788_736, ngram=0, mtp=0),
    # Space requests queued 2026-12-28 (models.yaml qwen4sl-nvfp4, qwen4gqx-nvfp4fp8, breadchonk-mxfp4), at the pinned revisions.
    # shardiolabs' ModelOpt NVFP4 (RadixArk repack) and GargantuaLabs' GQX (ModelOpt MIXED_PRECISION NVFP4 + FP8): no MTP run.
    "shardiolabs/Qwen4-35B-A3B-NVFP4": dict(
        rev="220667f9377351cc398e1a98baedcf38fbfb8b20", base="Qwen4-35B-A3B",
        files=46_877_915_780, embed=1_017_118_720, ngram=20_480_459_012, mtp=1_717_249_536),
    "GargantuaLabs/Qwen4-35B-A3B-GQX": dict(
        rev="17662b9a347df48d50e6a1fbae425fa376fc0941", base="Qwen4-35B-A3B",
        files=51_808_899_764, embed=1_017_118_720, ngram=20_480_459_012, mtp=1_717_249_536),
    # NemoChonk fine-tune, Mistral format, served like nemo-mxfp4-max (MTP-3 speculation): same bytes as the base checkpoint.
    "chleba/breadchonk-nano-95b": dict(
        rev="9679b1136a04594f7012672117ee5a6871471b77", base="NemoChonk-Nano-95B-A7B",
        files=63_290_582_542, embed=1_610_612_736, ngram=0, mtp=1_878_470_656),
}

# KV cache and state at 262,144 tokens, GB: `lin` grows with the context, `fix` doesn't (index.html KV_SPLIT, f16 = vLLM's bf16).
KV = {
    "Qwen4-35B-A3B": {"lin": 5.6, "fix": 0.1},
    "Muse Glimmer 1.5": {"lin": 3.5, "fix": 0.1},
    # GGUF (f16): 2.67 = 8 attention layers x 1 KV head x 256 x K,V (2.15 GB) + indexer keys 8 x 128 (0.54 GB); fp8 halves both.
    "NemoChonk-Nano-95B-A7B": {"lin": 1.34, "fix": 0.03},
    # bf16 MLA latent (512 + 64 RoPE) on the 12 sparse-attention layers, 13,824 B/token (3.62 GB), plus their compressed
    # indexer keys (128 dims per 4 tokens, 768 B/token, 0.20 GB); the 30 sliding-window layers keep 512 tokens each (0.02 GB).
    "Hy4.1-flash": {"lin": 3.82, "fix": 0.02},
    # Looped transformer (config.json num_loops 2): its 22 layers run twice, each pass with its own KV cache, so 44 attention
    # layers x 8 KV heads x 128 x K,V x 2 B = 180,224 B/token (47.24 GB at 262k). vLLM's log agrees: 44 attention layers,
    # 116.62 GiB of KV cache = 694,784 tokens (180,227 B/token). No sliding window or recurrent state.
    "Nanbeige4.3-3B": {"lin": 47.24, "fix": 0.0},
}
# The MTP layer's own KV cache when the run speculates with it (NemoChonk params.json "mtp": 1 layer, bf16 KV as its
# fp8_kv_cache is false, fp8 indexer): 1 x 256 x 2 x 2 B + 128 B = 1,152 B/token, 0.30 GB at 262k.
MTP_KV = {"NemoChonk-Nano-95B-A7B": {"lin": 0.30, "fix": 0.0}}

# results.json's vLLM rows have no repo field (but NemoChonk's): their checkpoint by (org, family, quant).
REPO_BY_ROW = {
    ("bottlecapai", "ThinkingCap", "FP8"): "bottlecapai/ThinkingCap-Qwen4-35B-A3B-FP8",
    ("bottlecapai", "ThinkingCap", "NVFP4"): "bottlecapai/ThinkingCap-Qwen4-35B-A3B-NVFP4",
    ("ukisai", "Swift", "FP8"): "ukisai/Swift-Qwen4-35B-A3B-FP8",
    ("nvidia", "Qwen4-35B-A3B", "NVFP4"): "nvidia/Qwen4-35B-NVFP4",
    ("shardiolabs", "Qwen4-35B-A3B", "NVFP4"): "shardiolabs/Qwen4-35B-A3B-NVFP4",
    ("GargantuaLabs", "Qwen4-35B-A3B", "NVFP4+FP8"): "GargantuaLabs/Qwen4-35B-A3B-GQX",
    ("chleba", "breadchonk", "MXFP4"): "chleba/breadchonk-nano-95b",
}


def uses_mtp(vllm_args: str | None) -> bool:
    return bool(re.search(r'"method"\s*:\s*"(mtp|dfly)"', vllm_args or ""))


def tenth(x: float) -> int:
    """x in tenths of a GB, rounded half up as JavaScript's Math.round (the page's rounding)."""
    return math.floor(x * 10 + 0.5)


def memory(repo: str, mtp: bool | None = None) -> dict | None:
    """The vllm_mem field for a run of `repo`; mtp: whether it speculated with the MTP head (default: NemoChonk's runs did)."""
    c = CHECKPOINTS.get(repo)
    if not c:
        return None
    mtp = c.get("spec", c["base"] in MTP_KV) if mtp is None else mtp
    embed, ngram, mtp_w = c["embed"] / GB, c["ngram"] / GB, (c["mtp"] / GB if mtp else 0.0)
    weights = (c["files"] - c["embed"] - c["ngram"] - c["mtp"] - c.get("vision", 0)) / GB
    kv, mkv = KV[c["base"]], (MTP_KV.get(c["base"]) if mtp else None)
    at = min(AT, c.get("max_ctx", AT))
    if at < AT:   # the model's context is shorter: the KV cache at its maximum (the page caps the context selector there)
        kv = {"lin": round(kv["lin"] * at / AT, 3), "fix": kv["fix"]}
    if c.get("packed"):
        return packed_memory(repo, c, kv, at)
    m = {"repo": repo, "revision": c["rev"], "weights_gb": round(weights, 2), "embed_gb": round(embed, 2),
         "ngram_gb": round(ngram, 2), "mtp_gb": round(mtp_w, 2), "kv": dict(kv, at=at), "mtp_kv": dict(mkv, at=at) if mkv else None,
         "kv_dtype": "fp8" if c["base"] == "NemoChonk-Nano-95B-A7B" else "bf16", "work_gb": OVERHEAD_GB}
    if c.get("unpacked"):
        m["unpacked"] = True    # a packed checkpoint that the run unpacked to bf16 before vLLM loaded it
    if c.get("text_only"):
        m["text_only"] = True   # no vision encoder loaded
    v = sum(tenth(x) for x in (m["weights_gb"], m["embed_gb"], m["mtp_gb"], kv["lin"] + kv["fix"], OVERHEAD_GB)) \
        + (tenth(mkv["lin"] + mkv["fix"]) if mkv else 0)
    m["vram_gb"] = v / 10
    m["unified_gb"] = (v + tenth(m["ngram_gb"])) / 10
    return m


def packed_memory(repo: str, c: dict, kv: dict, at: int) -> dict:
    """The packed local footprint, counted as a GGUF row: weights without token_embd on the GPU, token_embd in system RAM
    (unified only), KV cache, 1.5 GB of llama.cpp buffers. `unpacked_gb` keeps what vLLM loaded in our runs."""
    p = c["packed"]
    m = {"repo": repo, "revision": c["rev"], "weights_gb": round(p["core"] / GB, 2), "embed_gb": round(p["input"] / GB, 2),
         "embed_ram": True, "ngram_gb": 0.0, "mtp_gb": 0.0, "kv": dict(kv, at=at), "mtp_kv": None, "kv_dtype": "f16",
         "work_gb": OVERHEAD_GB, "unpacked": True, "unpacked_gb": round(c["files"] / GB, 2), "max_ctx": at,
         "packed": {k: p[k] for k in ("repo", "rev", "file", "quant", "engine")} | {"file_gb": round(p["size"] / GB, 1)}}
    if c.get("text_only"):
        m["text_only"] = True
    v = sum(tenth(x) for x in (m["weights_gb"], kv["lin"] + kv["fix"], OVERHEAD_GB))
    m["vram_gb"] = v / 10
    m["unified_gb"] = (v + tenth(m["embed_gb"])) / 10
    return m


def row_repo(r: dict) -> str | None:
    return r.get("repo") or REPO_BY_ROW.get((r.get("org"), r.get("family"), r.get("quant")))


def apply(rows: list[dict]) -> list[str]:
    """Set vllm_mem on the vLLM rows; returns the rows' names that have no checkpoint figures yet."""
    missing = []
    for r in rows:
        if r.get("engine") != "vLLM":
            continue
        m = memory(row_repo(r) or "")
        if m:
            r["vllm_mem"] = m
        else:
            missing.append(r.get("model"))
    return missing


def check():
    """Recount CHECKPOINTS from the Hub's safetensors headers."""
    import struct
    from huggingface_hub import HfApi, HfFileSystem
    api, fs, ok = HfApi(), HfFileSystem(), True
    for repo, c in CHECKPOINTS.items():
        if c.get("unpacked"):
            ok &= check_unpacked(repo, c)
            if c.get("packed"):
                ok &= check_packed(repo, c["packed"])
            continue
        files = {s.rfilename: s.size for s in api.model_info(repo, revision=c["rev"], files_metadata=True).siblings
                 if s.rfilename.endswith(".safetensors")}
        n = {"files": sum(files.values()), "embed": 0, "ngram": 0, "mtp": 0} | ({"vision": 0} if "vision" in c else {})
        for f in files:
            with fs.open(f"{repo}@{c['rev']}/{f}", "rb", block_size=1 << 20) as fh:
                h = json.loads(fh.read(struct.unpack("<Q", fh.read(8))[0]))
            for t, ti in h.items():
                if t == "__metadata__":
                    continue
                size = ti["data_offsets"][1] - ti["data_offsets"][0]
                if re.match(r"mtp[._]|model\.dfly_layers\.", t):
                    n["mtp"] += size
                elif "ngram_embedding" in t or "ngram_heads" in t or "engram_layer.multi_head_embedding" in t:
                    n["ngram"] += size
                elif "vision" in n and re.match(r"vit\.", t):
                    n["vision"] += size
                elif re.search(r"(^|\.)embed_tokens\.|^tok_embeddings\.", t):
                    n["embed"] += size
        same = all(n[k] == c[k] for k in n)
        ok &= same
        print(("ok  " if same else "DIFF"), repo, {k: (c[k], n[k]) for k in n if n[k] != c[k]} or "")
    return ok


def check_unpacked(repo: str, c: dict) -> bool:
    """A packed checkpoint: the bf16 size its unpack.py asserts, and the embedding as rows x hidden of embedding.st, in bf16."""
    import struct
    from huggingface_hub import HfFileSystem
    fs, src = HfFileSystem(), f"{c.get('src', repo)}@{c['rev']}"
    m = re.search(r"size==(\d+)", fs.read_text(f"{src}/unpack.py"))
    with fs.open(f"{src}/embedding.st", "rb", block_size=1 << 20) as fh:
        h = json.loads(fh.read(struct.unpack("<Q", fh.read(8))[0]))
    q = next(v for k, v in h.items() if k.endswith("embed_tokens.weight.s"))["shape"][0]
    d = next(v for k, v in h.items() if k.endswith("embed_tokens.weight.d"))["shape"][0]
    n = {"files": int(m.group(1)) if m else 0, "embed": q * d * 2, "ngram": 0, "mtp": 0}
    same = all(n[k] == c[k] for k in n)
    print(("ok  " if same else "DIFF"), repo, "(unpacked)", {k: (c[k], n[k]) for k in n if n[k] != c[k]} or "")
    return same


def gguf_tensor_bytes(repo: str, rev: str, file: str) -> tuple[int, dict[str, int]]:
    """(file size, bytes per tensor) from a GGUF's header on the Hub, as the scratchpad's ggufsize.py: each tensor runs to
    the next one's offset (the last to the end of the file)."""
    import struct
    from huggingface_hub import HfFileSystem
    fs = HfFileSystem()
    path = f"{repo}@{rev}/{file}"
    size = fs.info(path)["size"]
    with fs.open(path, "rb", block_size=16 << 20) as fh:
        u32 = lambda: struct.unpack("<I", fh.read(4))[0]
        u64 = lambda: struct.unpack("<Q", fh.read(8))[0]
        string = lambda: fh.read(u64()).decode("utf-8", "replace")
        width = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}

        def skip(t):
            if t == 8:
                string()
            elif t == 9:
                et, n = u32(), u64()
                for _ in range(n):
                    skip(et)
            else:
                fh.read(width[t])
        assert fh.read(4) == b"GGUF"
        u32()
        n_tensors, n_kv = u64(), u64()
        align = 32
        for _ in range(n_kv):
            k, t = string(), u32()
            if k == "general.alignment":
                align = u32()
            else:
                skip(t)
        infos = []
        for _ in range(n_tensors):
            name = string()
            for _ in range(u32()):
                u64()
            u32()
            infos.append((u64(), name))
        data0 = -(-fh.tell() // align) * align
    infos.sort()
    ends = [o for o, _ in infos[1:]] + [size - data0]
    return size, {name: e - o for (o, name), e in zip(infos, ends)}


def check_packed(repo: str, p: dict) -> bool:
    size, t = gguf_tensor_bytes(p["repo"], p["rev"], p["file"])
    inp = sum(b for k, b in t.items() if k.split(".")[0] in ("token_embd", "per_layer_token_embd"))
    n = {"size": size, "input": inp, "core": sum(t.values()) - inp}
    same = all(n[k] == p[k] for k in n)
    print(("ok  " if same else "DIFF"), repo, f"(packed {p['file']})", {k: (p[k], n[k]) for k in n if n[k] != p[k]} or "")
    return same


if __name__ == "__main__":
    if sys.argv[1:] == ["--check"]:
        sys.exit(0 if check() else 1)
    src, out = sys.argv[1:3]
    data = json.loads(Path(src).read_text())
    missing = apply(data["rows"])
    Path(out).write_text(json.dumps(data, indent=1, ensure_ascii=False) + "\n")
    for r in data["rows"]:
        if r.get("vllm_mem"):
            m = r["vllm_mem"]
            print(f"{m['vram_gb']:5.1f} GB VRAM  {m['unified_gb']:5.1f} GB unified  {r['model']}")
    if missing:
        print("no figures (add the checkpoint to CHECKPOINTS):", ", ".join(missing))
