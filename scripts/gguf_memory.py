#!/usr/bin/env python3
"""Minimum memory to serve a GGUF quant with llama.cpp at a given context, from the GGUF headers alone.

Reads only each shard's header (HTTP range requests), so no weights are downloaded. Tensor sizes come
from the data offsets, so any quant type works, including ones newer than the local gguf package.

  python scripts/gguf_memory.py unsloth/Qwen4-35B-A3B-GGUF UD-Q4_K_XL
  python scripts/gguf_memory.py ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF RCO-IQ2_S- --extra ngram/Qwen4-35B-A3B-ngram-BF16.gguf
  python scripts/gguf_memory.py prithivMLmods/Qwen3.8-27B-super-adapter-GGUF .Q4_K_M. --kv qwen3.8-27b-mtp

Reported:
  core        weights llama.cpp offloads to the GPU
  input       token_embd and per_layer_token_embd (Qwen4's n-gram table): llama.cpp keeps these in
              system memory, so they cost VRAM nothing but count on unified memory (Apple Silicon)
  min VRAM    core + KV cache at --ctx tokens for one request + --overhead (compute buffers, CUDA/Metal context)
  min unified min VRAM + input. macOS lets the GPU use about 75% of RAM by default, so a Mac needs about
              a third more RAM than this.

KV presets are f16 KV per token from each model's config.json, plus fixed per-request state:
  qwen4-35b-a3b    10 of 40 layers full attention, 2 KV heads x 256: 20 KiB/token, + sparse-attention
                   indexer keys (5 KiB/token) + Gated DeltaNet state of the 30 linear layers (~0.1 GB)
  inkling-2-mini   looped: layers 6-17 of 24 run 3 times, each pass with its own cache = 48 slots, 8 of them global,
                   8 KV heads x 128: 32 KiB/token, + 40 sliding slots x 1,536 cells
  qwen3.8-27b      16 of 64 layers full attention, 4 KV heads x 256: 64 KiB/token, + DeltaNet state
  qwen3.8-27b-mtp  the same plus the MTP draft layer's KV (4 KiB/token)
  flint-v1.1       14 of 49 layers full attention, 4 KV heads x 128: 28 KiB/token, + 35 sliding layers x 513 tokens
  qwen3.8-flash-next  12 of 48 layers sparse attention, 2 KV heads x 256: 24 KiB/token, + indexer keys (6 KiB/token)
                   + Gated DeltaNet state of the 36 linear layers; its n-gram table is an input tensor
  muse-glimmer-30b 13 of 52 layers global, 2 KV heads x 128: 13 KiB/token (use --ctx 131072, its maximum),
                   + 39 sliding layers x 2,048 tokens
  nanbeige4.3-3b   looped: 22 layers run twice = 44 KV layers x 8 KV heads x 128: 176 KiB/token (47.2 GB at 262k)
  sabi-noema-1.5   Qwen3.8-27B with LoopRes R=2: layers 16-47 run twice with their own KV and DeltaNet state, so
                   16 + 8 = 24 full-attention layers x 4 KV heads x 256: 96 KiB/token (25.8 GB at 262k), + the state of
                   48 + 24 = 72 DeltaNet layers (patched llama.cpp: n_layer_mem() KV layers)
  hy4.1-flash      12 of 42 layers sparse attention, K-only MLA latent (576 f16) + 2 x 128 f16 pooled-indexer keys:
                   19.5 KiB/token (5.27 GB at 262k), + 30 sliding layers x 512 (~0.04 GB): hy41acu-adq5q4's figure
                   (PLAN.md 2026-12-27 21:15). Its Engram table (--ple) stays memory-mapped (not counted).
  gemma-4-31b      10 of 60 layers global, 4 KV heads x 512 (K and V cached apart): 80 KiB/token (21.5 GB at 262k),
                   + 50 sliding layers x (1,024 window + 512 ubatch) x 16 KV heads x 256 (1.26 GB)
  gemma-4-26b-a4b  5 of 30 layers global, 2 KV heads x 512 (K and V cached apart): 20 KiB/token (5.4 GB at 262k),
                   + 25 sliding layers x (1,024 window + 512 ubatch) x 8 KV heads x 256 (0.31 GB)
  nemochonk-flash  NemoChonk-Flash-422B-A24B (params.json): 12 of 92 layers attention, 1 KV head x 256, + sparse-attention
                   indexer keys (128 f16): 15 KiB/token (4.03 GB at 262k), + the Gated DeltaNet state of the 40 linear layers
                   (40 heads x 128 x 64 f32 + conv, ~0.06 GB); NemoChonk-Nano's page figure (2.67 GB, 8 layers) the same way
  nemochonk-nano   NemoChonk-Nano-95B-A7B (config.json text_config): 8 of 40 layers sparse MQA, 1 KV head x 256, + 4-head
                   indexer keys (128 f16): 10 KiB/token (2.68 GB at 262k), + the Gated DeltaNet state of the 32 linear layers
                   (24 heads x 128 x 64 f32 + conv, ~0.03 GB); the page's NemoChonk-Nano figure; also the EXL3 rows' estimate
  qwen3.6-35b-a3b  Qwen3.6-35B-A3B (Ornith-1.5-35B-A3B's GGUF header, qwen35moe): 10 of 40 layers full attention, 2 KV heads x 256:
                   20 KiB/token (5.37 GB at 262k), no sparse-attention indexer, + Gated DeltaNet state of the 30 linear layers
                   (~0.07 GB); its MTP layer is not served
  minicpm5-15b-a2.5b  MiniCPM5-15B-A2.5B (GGUF header, minicpm5_moe): 28 layers, all full attention, 2 KV heads x 128: 28 KiB/token
                   (7.52 GB at 262k)
  spark-x2.6-4b    Spark-X2.6-4B (GGUF header, spark2_5): 9 of 36 layers global, 4 KV heads x 256: 36 KiB/token (9.66 GB at 262k),
                   + 27 sliding layers x (512 window + 512 ubatch) x 4 KV heads x 256 (0.11 GB)
  dory2-4b-loop4   NVIDIA Nemotron Labs Dory2.0 4B at 4 loops with per_loop KV (GGUF metadata): 14 input + 24 recurrent x 4 +
                   14 output = 110 layers, 15 of them attention (1 + 3 x 4 + 2), 8 KV heads x 128: 60 KiB/token (16.1 GB at
                   262k; last_loop would be 6 layers' worth at 4 loops too: 24 KiB/token), + the Gated DeltaProduct state of
                   the 56 GDP layers (96 heads x 64 x 32 f32 + conv over 11,264 channels, ~0.05 GB)
  ling-3.0-tiny    Ling-3.0-tiny (GGUF header, bailingmoe3): 6 of 24 layers MLA, K-only latent (512 + 64 rope, f16): 6.75 KiB/token
                   (0.91 GB at its maximum 131,072 tokens: use --ctx 131072), + the state of the 18 Kimi Delta Attention layers
                   (16 heads x 128 x 128 f32 + conv, ~0.02 GB)
  nemotron-cascade-3  Nemotron-Labs-Cascade-3-30B-A3B (nemotron_h_moe GGUF header): 6 of 52 layers attention, 2 KV heads x 128:
                   6 KiB/token (1.61 GB at 262k; the netprojects card: "1.6 GB for 256K"), + the Mamba-2 state of the 23 SSM
                   layers (4,096 x 128 f32 + conv 3 x 6,144, ~0.05 GB)
  glm-5.3-flash    GLM-5.3-Flash (glm5-next GGUF header): 12 of 46 layers MLA (11 + the MTP layer, counted to be safe), K-only
                   latent 512 f16 (no RoPE dims) + 128 f16 indexer keys: 15 KiB/token (4.03 GB at 262k), + the KDA state of
                   the 34 linear layers (64 heads x 128 x 128 f32 + conv, ~0.15 GB)
  llamAmpere SJ-KVaRN 4/4 presets (4.28 bpw scalar sealed body + F16 sliding window / adaptive Q8_0 tail):
  muse-glimmer-30b-sjkvarn4   13 global layers + 39 F16 SWA layers (4,096 cells): measured 1,118.39 MiB (1.17 GB) at -c 262144 -np 1 on RTX 5090 sm_120
  nemochonk-nano-95b-sjkvarn4 9 attention layers (8 trunk + 1 MTP) x 1 KV head x 256 x 2 x 4.28/8 B/tok + indexer/state (analytical)
  qwen4-35b-a3b-sjkvarn4      10 full-attn layers x 2 KV heads x 256 x 2 x 4.28/8 B/tok + indexer keys + DeltaNet state (analytical)
  inkling-2-mini-sjkvarn4     8 global slots + 48 F16 SWA slots (3,072 cells) + 3.66 MiB RS: measured 2,948.59 MiB (3.09 GB) at -c 262144 -np 1 on RTX 5090 sm_120
The qwen4, flash-next and inkling presets match llama-fit-params b13638 (Space discussion 83). For a new base model, check the
preset the same way: its context figure at `-c 262144 -np 1`, on a sparse file with the GGUF's header, needs no weights.
Use --kv-gb to give the KV cache directly for other models.
"""
import argparse
import collections
import struct

from huggingface_hub import HfApi, get_session, hf_hub_url
from huggingface_hub.utils import build_hf_headers

# (bytes per token, fixed bytes per request)
KV_PRESETS = {
    "qwen4-35b-a3b": (20480 + 10 * 512, 0.07e9),
    "inkling-2-mini": (8 * 8 * 128 * 2 * 2, 40 * 1536 * 8 * 128 * 2 * 2),
    "qwen3.8-27b": (65536, 0.15e9),
    "qwen3.8-27b-mtp": (65536 + 4096, 0.15e9),
    "flint-v1.1": (14 * 4 * 128 * 2 * 2, 35 * 513 * 4 * 128 * 2 * 2),
    "qwen3.8-flash-next": (12 * 2 * 256 * 2 * 2 + 12 * 512, 0.12e9),
    "muse-glimmer-30b": (13 * 2 * 128 * 2 * 2, 39 * 2048 * 2 * 128 * 2 * 2),
    "nanbeige4.3-3b": (2 * 22 * 8 * 128 * 2 * 2, 0),
    "sabi-noema-1.5": (24 * 4 * 256 * 2 * 2, 0.15e9 * 72 / 48),
    "hy4.1-flash": (12 * (576 + 2 * 128) * 2, 0.04e9),
    "gemma-4-31b": (10 * 4 * 512 * 2 * 2, 50 * 1536 * 16 * 256 * 2 * 2),
    "gemma-4-26b-a4b": (5 * 2 * 512 * 2 * 2, 25 * 1536 * 8 * 256 * 2 * 2),
    "nemochonk-flash": (12 * (256 * 2 * 2 + 128 * 2), 40 * (40 * 128 * 64 * 4 + 3 * (40 * 128 * 2 + 40 * 64) * 4)),
    "nemochonk-nano": (8 * (256 * 2 * 2 + 128 * 2), 32 * (24 * 128 * 64 * 4 + 3 * (24 * 128 * 2 + 24 * 64) * 4)),
    "qwen3.6-35b-a3b": (10 * 2 * 256 * 2 * 2, 0.07e9),
    "minicpm5-15b-a2.5b": (28 * 2 * 128 * 2 * 2, 0),
    "spark-x2.6-4b": (9 * 4 * 256 * 2 * 2, 27 * 1024 * 4 * 256 * 2 * 2),
    "dory2-4b-loop4": (15 * 8 * 128 * 2 * 2, 56 * (96 * 64 * 32 * 4 + 3 * (3 * 3072 + 4 * 8 * 64) * 4)),
    "ling-3.0-tiny": (6 * 576 * 2, 18 * (16 * 128 * 128 * 4 + 3 * 3 * 2048 * 4)),
    "nemotron-cascade-3": (6 * 2 * 128 * 2 * 2, 23 * (4096 * 128 * 4 + 3 * (4096 + 2 * 8 * 128) * 4)),
    "glm-5.3-flash": (12 * (512 * 2 + 128 * 2), 34 * (64 * 128 * 128 * 4 + 3 * 3 * 64 * 128 * 4)),
    # llamAmpere SJ-KVaRN 4/4 (4.28 bpw sealed body + F16 SWA + adaptive q8_0 tail/sink).
    # muse-glimmer-30b-sjkvarn4 and inkling-2-mini-sjkvarn4 pinned to measured -c 262144 -np 1 logs on RTX 5090 sm_120.
    "muse-glimmer-30b-sjkvarn4": (int(13 * 2 * 128 * 2 * 4.28 / 8), 239_480_000),
    "nemochonk-nano-95b-sjkvarn4": (int(9 * 1 * 256 * 2 * 4.28 / 8) + 9 * 4 * 128, 80_000_000),
    "qwen4-35b-a3b-sjkvarn4": (int(10 * 2 * 256 * 2 * 4.28 / 8) + 10 * 512, 110_000_000),
    "inkling-2-mini-sjkvarn4": (int(8 * 8 * 128 * 2 * 4.28 / 8), 794_130_000),
}
INPUT_TENSORS = ("token_embd", "per_layer_token_embd")
_FMT = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f", 7: "B", 10: "Q", 11: "q", 12: "d"}


class _Reader:
    def __init__(self, buf):
        self.buf, self.off = buf, 0

    def take(self, fmt):
        (v,) = struct.unpack_from("<" + fmt, self.buf, self.off)
        self.off += struct.calcsize("<" + fmt)
        return v

    def string(self):
        n = self.take("Q")
        s = self.buf[self.off:self.off + n].decode("utf-8", "replace")
        self.off += n
        return s

    def value(self, t):
        if t in _FMT:
            return self.take(_FMT[t])
        if t == 8:
            return self.string()
        if t == 9:
            at, n = self.take("I"), self.take("Q")
            if at == 8:
                for _ in range(n):
                    self.string()
            else:
                self.off += struct.calcsize("<" + _FMT[at]) * n
            return None
        raise ValueError(f"unknown GGUF value type {t}")


def tensor_sizes(url, file_size):
    """[(tensor name, bytes)] for one GGUF file, from its header."""
    n = 8 << 20
    while True:
        r = get_session().get(url, headers={**build_hf_headers(), "Range": f"bytes=0-{n - 1}"}, timeout=120)
        r.raise_for_status()
        try:
            rd = _Reader(r.content)
            if rd.take("I") != 0x46554747:
                raise ValueError(f"{url} is not a GGUF file")
            rd.take("I")
            n_tensors, n_kv = rd.take("Q"), rd.take("Q")
            align = 32
            for _ in range(n_kv):
                key = rd.string()
                v = rd.value(rd.take("I"))
                if key == "general.alignment":
                    align = v
            offsets = []
            for _ in range(n_tensors):
                name = rd.string()
                for _ in range(rd.take("I")):
                    rd.take("Q")
                rd.take("I")
                offsets.append((name, rd.take("Q")))
            data_start = -(-rd.off // align) * align
            offsets.sort(key=lambda x: x[1])
            end = file_size - data_start
            return [(name, (offsets[i + 1][1] if i + 1 < len(offsets) else end) - off)
                    for i, (name, off) in enumerate(offsets)]
        except (struct.error, IndexError):
            n *= 4
            if n > 256 << 20:
                raise


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("repo")
    ap.add_argument("pattern", help="substring that picks the quant's files, e.g. UD-Q4_K_XL, RCO-IQ2_S-, .Q8_0. (not starting with -)")
    ap.add_argument("--extra", action="append", default=[], help="another file of the repo to count (e.g. a shared n-gram shard)")
    ap.add_argument("--kv", default="qwen4-35b-a3b", choices=sorted(KV_PRESETS))
    ap.add_argument("--kv-gb", type=float, help="KV cache in GB, overriding --kv")
    ap.add_argument("--ctx", type=int, default=262144, help="context of the one request (default 262144, as our runs)")
    ap.add_argument("--overhead", type=float, default=1.5, help="GB for compute buffers and runtime (default 1.5)")
    a = ap.parse_args()

    sizes = {s.rfilename: s.size for s in HfApi().model_info(a.repo, files_metadata=True).siblings}
    files = sorted(f for f in sizes if f.endswith(".gguf") and a.pattern in f and "mmproj" not in f.lower())
    files += [f for f in a.extra if f not in files]
    if not files:
        raise SystemExit(f"no .gguf file in {a.repo} matches {a.pattern!r}")
    cat = collections.Counter()
    for f in files:
        for name, nbytes in tensor_sizes(hf_hub_url(a.repo, f), sizes[f]):
            cat["input" if name.split(".")[0] in INPUT_TENSORS else "core"] += nbytes
    if a.kv_gb is not None:
        kv = a.kv_gb
    else:
        per_tok, fixed = KV_PRESETS[a.kv]
        kv = (per_tok * a.ctx + fixed) / 1e9
    core, inp = cat["core"] / 1e9, cat["input"] / 1e9
    vram = core + kv + a.overhead
    print(f"files        {', '.join(files)}")
    print(f"core         {core:.2f} GB")
    print(f"input        {inp:.2f} GB (system memory)")
    print(f"kv           {kv:.2f} GB at {a.ctx:,} tokens")
    print(f"min VRAM     {vram:.1f} GB")
    print(f"min unified  {vram + inp:.1f} GB")


if __name__ == "__main__":
    main()
