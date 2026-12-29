#!/usr/bin/env python3
"""Minimum memory to serve a GGUF (llama.cpp) or safetensors (vLLM) checkpoint at a given context,
from tensor headers alone (HTTP range requests, zero weight downloads).

  python scripts/gguf_memory.py unsloth/Qwen4-35B-A3B-GGUF UD-Q4_K_XL
  python scripts/gguf_memory.py ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF RCO-IQ2_S- --extra ngram/Qwen4-35B-A3B-ngram-BF16.gguf
  python scripts/gguf_memory.py nvidia/Qwen4-35B-NVFP4 --safetensors --kv qwen4-35b-a3b
  python scripts/gguf_memory.py ThalientLabs/DeepSeek-V4.1-Flash-SubFP4 --safetensors --cpu-embed --fp8-lm-head --kv deepseek-v4.1-flash
  python scripts/gguf_memory.py ThalientLabs/Muse-Glimmer-1.5-30B-SubFP4 --safetensors --cpu-embed --kv muse-glimmer-1.5-e8-k4v2

Reported:
  core        weights loaded on the GPU (excluding vision/MTP when text-only, and CPU-offloaded tables)
  input       CPU-offloaded embedding/n-gram/Engram tables (system RAM; counted in unified memory)
  min VRAM    core + KV cache at --ctx tokens for one request + --overhead (compute buffers, CUDA/Metal context)
  min unified min VRAM + input. macOS lets the GPU use about 75% of RAM by default, so a Mac needs about
              a third more RAM than this.

KV presets are f16 KV per token from each model's config.json (or measured compressed MLA for DeepSeek-V4.1),
plus fixed per-request state:
  qwen4-35b-a3b      10 of 40 layers full attention, 2 KV heads x 256: 20 KiB/token, + sparse-attention
                     indexer (~640 B/token) + Gated DeltaNet state of the 30 linear layers (~0.1 GB)
  inkling-2-mini     4 global layers of 24, 8 KV heads x 128: 16 KiB/token, + 20 sliding layers x 1,024 tokens
  qwen3.8-27b        16 of 64 layers full attention, 4 KV heads x 256: 64 KiB/token, + DeltaNet state
  qwen3.8-27b-mtp    the same plus the MTP draft layer's KV (4 KiB/token)
  flint-v1.1         14 of 49 layers full attention, 4 KV heads x 128: 28 KiB/token, + 35 sliding layers x 513 tokens
  qwen3.8-flash-next 12 of 48 layers sparse attention, 2 KV heads x 256: 24 KiB/token, + indexer (3 KiB/token)
                     + Gated DeltaNet state of the 36 linear layers; its n-gram table is an input tensor
  muse-glimmer-30b   13 of 52 layers global, 2 KV heads x 128: 13 KiB/token (use --ctx 131072, its maximum),
                     + 39 sliding layers x 2,048 tokens
  nanbeige4.3-3b     looped: 22 layers run twice = 44 KV layers x 8 KV heads x 128: 176 KiB/token (47.2 GB at 262k)
  sabi-noema-1.5     Qwen3.8-27B with LoopRes R=2: layers 16-47 run twice with their own KV and DeltaNet state, so
                     16 + 8 = 24 full-attention layers x 4 KV heads x 256: 96 KiB/token (25.8 GB at 262k), + the state of
                     48 + 24 = 72 DeltaNet layers (patched llama.cpp: n_layer_mem() KV layers)
  muse-glimmer-1.5         13 of 52 layers global, 2 KV heads x 128: 13 KiB/token (3.5 GB @ 262k), + 39 SWA x 2,048 (0.1 GB)
  muse-glimmer-1.5-e8-k4v2     SubFP4 v0.6.0 E8-KV (106 B/head/tok global + 39 SWA BF16 x 2,048 + 2.38 MB/L side-state): 0.835 GB @ 262k
  muse-glimmer-1.5-e8-k2v2     SubFP4 v0.6.0 E8-KV QJL (84 B/head/tok global + 39 SWA BF16 x 2,048 + 3.43 MB/L side-state): 0.699 GB @ 262k
  muse-glimmer-1.5-e8-k2v2-qjl alias for muse-glimmer-1.5-e8-k2v2 (0.699 GB @ 262k)
  deepseek-v4.1-flash      compressed MLA (ratio 2, 4 KV source layers, 128-tok SWA): ~0.9 GB measured @ 262,144 tokens
Use --kv-gb to give the KV cache directly for other models.
"""
import argparse
import collections
import json
import struct

from huggingface_hub import HfApi, get_session, hf_hub_url
from huggingface_hub.utils import build_hf_headers

# (bytes per token, fixed bytes per request)
KV_PRESETS = {
    "qwen4-35b-a3b": (20480 + 640, 0.1e9),
    "inkling-2-mini": (16384, 20 * 1024 * 8 * 128 * 2 * 2),
    "qwen3.8-27b": (65536, 0.15e9),
    "qwen3.8-27b-mtp": (65536 + 4096, 0.15e9),
    "flint-v1.1": (14 * 4 * 128 * 2 * 2, 35 * 513 * 4 * 128 * 2 * 2),
    "qwen3.8-flash-next": (12 * 2 * 256 * 2 * 2 + 12 * 128 * 2, 0.15e9),
    "muse-glimmer-30b": (13 * 2 * 128 * 2 * 2, 39 * 2048 * 2 * 128 * 2 * 2),
    "nanbeige4.3-3b": (2 * 22 * 8 * 128 * 2 * 2, 0),
    "sabi-noema-1.5": (24 * 4 * 256 * 2 * 2, 0.15e9 * 72 / 48),
    "muse-glimmer-1.5": (13 * 2 * 128 * 2 * 2, 39 * 2048 * 2 * 128 * 2 * 2),
    "muse-glimmer-1.5-e8-k4v2": (13 * 2 * 106, 39 * 2048 * 2 * 128 * 2 * 2 + 13 * 2377728),  # 0.835 GB @ 262,144
    "muse-glimmer-1.5-e8-k2v2": (13 * 2 * 84, 39 * 2048 * 2 * 128 * 2 * 2 + 13 * (2377728 + 1054720)),  # 0.699 GB @ 262,144
    "muse-glimmer-1.5-e8-k2v2-qjl": (13 * 2 * 84, 39 * 2048 * 2 * 128 * 2 * 2 + 13 * (2377728 + 1054720)),  # 0.699 GB @ 262,144
    "deepseek-v4.1-flash": (3320, 0.03e9),  # 0.90 GB @ 262,144 tokens (matches build_rows.py KV_GB)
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


def safetensors_tensor_sizes(url):
    """[(tensor name, bytes, dtype)] for one safetensors shard, via two tiny HTTP range requests."""
    headers = build_hf_headers()
    sess = get_session()
    r0 = sess.get(url, headers={**headers, "Range": "bytes=0-7"}, timeout=120)
    r0.raise_for_status()
    (hdr_len,) = struct.unpack("<Q", r0.content[:8])
    r1 = sess.get(url, headers={**headers, "Range": f"bytes=8-{8 + hdr_len - 1}"}, timeout=120)
    r1.raise_for_status()
    hdr = json.loads(r1.content.decode("utf-8"))
    out = []
    for name, info in hdr.items():
        if name == "__metadata__":
            continue
        o0, o1 = int(info["data_offsets"][0]), int(info["data_offsets"][1])
        out.append((name, o1 - o0, str(info.get("dtype", ""))))
    return out


def classify_safetensor(name, *, include_vision=False, include_mtp=False, cpu_embed=False,
                        offload_engram=True):
    """Classify a safetensors tensor into 'skip', 'input' (CPU/RAM), or 'core' (GPU VRAM)."""
    low = name.lower()
    if not include_vision and (
        low.startswith((
            "vision.", "visual.", "aligner.", "image_", "model.visual.",
            "vision_tower.", "vision_adapter.", "vision_projection.", "multi_modal_projector.",
        ))
        or ".vision_tower." in low
        or ".vision_adapter." in low
        or ".vision_projection." in low
        or ".multi_modal_projector." in low
        or ".visual." in low
    ):
        return "skip"
    if not include_mtp and (low.startswith("mtp.") or ".mtp." in low or ".mtp_block." in low):
        return "skip"
    if offload_engram and (
        ".engram.embed." in low
        or ".engram.embed_tokens." in low
        or "per_layer_token_embd" in low
        or ".ple_embedding." in low
        or ".ngram_embedding." in low
    ):
        return "input"
    if cpu_embed and (
        low in ("embed.weight", "embed_tokens.weight", "model.embed_tokens.weight",
                "language_model.model.embed_tokens.weight")
        or low.endswith(".embed_tokens.weight")
    ):
        return "input"
    return "core"


def _is_lm_head_weight(name):
    low = name.lower()
    return low in ("head.weight", "lm_head.weight", "language_model.lm_head.weight") or low.endswith(".lm_head.weight")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("repo")
    ap.add_argument("pattern", nargs="?", default="",
                    help="substring that picks GGUF files (e.g. UD-Q4_K_XL); omit or pass --safetensors for vLLM repos")
    ap.add_argument("--safetensors", action="store_true",
                    help="compute memory from safetensors shard headers (for vLLM / ExLlamaV3 checkpoints)")
    ap.add_argument("--include-vision", action="store_true", help="include vision tower weights (safetensors)")
    ap.add_argument("--include-mtp", action="store_true", help="include MTP / DSpark draft weights (safetensors)")
    ap.add_argument("--cpu-embed", action="store_true",
                    help="count input token embeddings in system RAM (`--cpu-embed`, matching llama.cpp token_embd)")
    ap.add_argument("--fp8-lm-head", action="store_true",
                    help="account for on-load per-row FP8 E4M3 lm_head quantization (halves BF16 lm_head VRAM)")
    ap.add_argument("--no-engram-offload", action="store_true",
                    help="count Engram / PLE n-gram tables in GPU VRAM instead of system RAM")
    ap.add_argument("--extra", action="append", default=[], help="another file of the repo to count (e.g. a shared n-gram shard)")
    ap.add_argument("--kv", default="qwen4-35b-a3b", choices=sorted(KV_PRESETS))
    ap.add_argument("--kv-gb", type=float, help="KV cache in GB, overriding --kv")
    ap.add_argument("--ctx", type=int, default=262144, help="context of the one request (default 262144, as our runs)")
    ap.add_argument("--overhead", type=float, default=1.5, help="GB for compute buffers and runtime (default 1.5)")
    ap.add_argument("--json", action="store_true", help="emit machine-readable JSON summary for build_rows.py")
    a = ap.parse_args()

    sizes = {s.rfilename: s.size for s in HfApi().model_info(a.repo, files_metadata=True).siblings}
    has_gguf = any(f.endswith(".gguf") for f in sizes)
    use_st = a.safetensors or (not a.pattern and not has_gguf)

    cat = collections.Counter()
    if use_st:
        files = sorted(f for f in sizes if f.endswith(".safetensors") and (not a.pattern or a.pattern in f))
        files += [f for f in a.extra if f not in files]
        if not files:
            raise SystemExit(f"no .safetensors file in {a.repo} matches {a.pattern!r}")
        for f in files:
            for name, nbytes, dtype in safetensors_tensor_sizes(hf_hub_url(a.repo, f)):
                bucket = classify_safetensor(
                    name,
                    include_vision=a.include_vision,
                    include_mtp=a.include_mtp,
                    cpu_embed=a.cpu_embed,
                    offload_engram=not a.no_engram_offload,
                )
                if bucket == "skip":
                    cat["skipped"] += nbytes
                    continue
                if bucket == "core" and a.fp8_lm_head and _is_lm_head_weight(name) and dtype in ("BF16", "F16"):
                    nbytes = nbytes // 2
                cat[bucket] += nbytes
    else:
        if not a.pattern:
            raise SystemExit(f"{a.repo} contains GGUF files; pass a pattern (e.g. UD-Q4_K_XL) or --safetensors")
        files = sorted(f for f in sizes if f.endswith(".gguf") and a.pattern in f and "mmproj" not in f.lower())
        files += [f for f in a.extra if f not in files]
        if not files:
            raise SystemExit(f"no .gguf file in {a.repo} matches {a.pattern!r}")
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
    if a.json:
        print(json.dumps({
            "repo": a.repo,
            "format": "safetensors" if use_st else "gguf",
            "files": len(files),
            "core_gb": round(core, 2),
            "input_gb": round(inp, 2),
            "skipped_gb": round(cat["skipped"] / 1e9, 2),
            "kv_gb": round(kv, 3),
            "overhead_gb": a.overhead,
            "min_vram_gb": round(vram, 2),
            "min_unified_gb": round(vram + inp, 2),
        }, indent=2))
        return
    print(f"files        {len(files)} ({', '.join(files[:4])}{' ...' if len(files) > 4 else ''})")
    print(f"core         {core:.2f} GB")
    print(f"input        {inp:.2f} GB (system memory)")
    if cat["skipped"]:
        print(f"skipped      {cat['skipped'] / 1e9:.2f} GB (vision/MTP excluded)")
    print(f"kv           {kv:.3f} GB at {a.ctx:,} tokens")
    print(f"min VRAM     {vram:.2f} GB")
    print(f"min unified  {vram + inp:.2f} GB")


if __name__ == "__main__":
    main()
