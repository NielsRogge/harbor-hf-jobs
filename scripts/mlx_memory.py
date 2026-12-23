#!/usr/bin/env python3
"""Minimum unified memory to serve an MLX pack with mlx-serve at a given context.

The MLX counterpart of scripts/gguf_memory.py: same discipline (read the real
tensor sizes, not a card's claims), same output conventions, and the same
meaning of "min unified" — the number a Mac's RAM must beat for a serve to be
comfortable rather than swapping.

    python scripts/mlx_memory.py measure <model_dir> --ctx 262144
    python scripts/mlx_memory.py plan mlx-community/Qwen3.8-4B-4bit --ctx 262144
    python scripts/mlx_memory.py measure <model_dir> --ctx 262144 --check --host-gb 96

Reported:

  weights     every safetensors tensor at its stored dtype, exactly as the
              pack ships (a 4-bit pack stays 4-bit: mlx-serve loads weights
              as stored, dequantizing per-slice, not to BF16 up front)
  kv          the KV cache at --ctx tokens, full-attention layers only;
              layers behind a sliding window cap at their window
  overhead    compute buffers and Metal context (default 4.0 GB, as measured
              on M5 Max / M3 Ultra serves; override with --overhead)
  min unified weights + kv + overhead, the whole wired working set

macOS gives the GPU about 75% of RAM by default (the wired limit), so a Mac
needs about a third more RAM than min unified. --check compares the figure
against --host-gb (or the Mac's own hw.memsize when run there) and exits
non-zero when it does not fit; serve_mlx.sh gates on exactly this.

Use `plan` before downloading: it reads file sizes and config.json from the
Hub instead of local headers, so it is a planning bound with the same shape,
not the exact bill `measure` produces after download.
"""
from __future__ import annotations

import argparse
import json
import math
import struct
import subprocess
import sys
from pathlib import Path

WIRED_FRACTION = 0.75  # macOS default iogpu.wired_limit_mb: ~75% of RAM
DEFAULT_OVERHEAD_GB = 4.0


def _dtype_bytes(header: dict) -> int:
    """Bytes per element for a safetensors dtype name."""
    table = {"F64": 8, "F32": 4, "F16": 2, "BF16": 2, "I64": 8, "I32": 4,
             "I16": 2, "I8": 1, "U8": 1, "BOOL": 1,
             "F8_E4M3": 1, "F8_E5M2": 1, "F8_E8M0": 1}
    return table.get(header.get("dtype"), 2)


def weights_from_dir(model_dir: Path) -> tuple[float, list[str]]:
    """Sum every safetensors tensor at its stored width, from the 8-byte
    little-endian header length prefix each file starts with."""
    total_bytes = 0.0
    seen = []
    for path in sorted(model_dir.rglob("*.safetensors")):
        with path.open("rb") as fh:
            (header_len,) = struct.unpack("<Q", fh.read(8))
            header = json.loads(fh.read(header_len))
        for name, meta in header.items():
            if name == "__metadata__":
                continue
            total_bytes += math.prod(meta["shape"]) * _dtype_bytes(meta)
        seen.append(path.name)
    if not seen:
        raise SystemExit(f"{model_dir}: no *.safetensors files")
    return total_bytes / 1e9, seen


def kv_config(model_dir: Path) -> dict:
    config = {}
    for name in ("config.json", "model/config.json"):
        path = model_dir / name
        if path.is_file():
            config = json.loads(path.read_text())
            break
    if not config:
        raise SystemExit(f"{model_dir}: no config.json (serve_mlx.sh downloads it first)")
    layers = int(config.get("num_hidden_layers", 0))
    kv_heads = int(config.get("num_key_value_heads", config.get("num_attention_heads", 0)))
    head_dim = int(config.get("head_dim", 0) or 0)
    if not head_dim:
        hidden = int(config.get("hidden_size", 0))
        heads = int(config.get("num_attention_heads", 1))
        head_dim = hidden // heads if heads else 0
    return {"layers": layers, "kv_heads": kv_heads, "head_dim": head_dim,
            "sliding_window": config.get("sliding_window"),
            "sliding_pattern": config.get("sliding_window_pattern"),
            "hybrid": config.get("hybrid_attention_pattern")
            or config.get("full_attention_layers")}


def kv_gb(cfg: dict, ctx: int, dtype_bytes: int = 2) -> float:
    """KV bytes at --ctx, honoring sliding windows: a layer whose attention
    window is w never holds more than w cached tokens, whatever the context.

    Patterns this repo's models use: a `sliding_window` plus either every
    layer sliding from layer 2 on (the llama.cpp convention), an explicit
    `full_attention_layers` list, or a repeating `sliding_window_pattern`
    such as "LLSSS" (L = full, S = sliding)."""
    per_token = cfg["kv_heads"] * cfg["head_dim"] * 2 * dtype_bytes  # K and V
    window = cfg.get("sliding_window")
    pattern = cfg.get("sliding_pattern")
    full_layers = cfg.get("hybrid")
    layers = cfg["layers"]
    if isinstance(full_layers, str):  # a pattern like "LLSSS"
        full_layers = [i for i, ch in enumerate(full_layers) if ch.upper() == "L"]
    elif full_layers is None and pattern is None:
        # only sliding_window, no pattern: the Gemma convention — layer 0 is
        # full attention, every other layer slides.
        full_layers = [0]
    if full_layers is not None:
        n_full = len(full_layers)
        n_slide = max(layers - n_full, 0)
    elif pattern:
        cycle = [ch.upper() for ch in pattern]
        n_full = sum(cycle[i % len(cycle)] == "L" for i in range(layers))
        n_slide = layers - n_full
    else:
        n_full, n_slide = layers, 0
    full_tokens = ctx
    slide_tokens = min(window, ctx) if window else ctx
    return (n_full * full_tokens + n_slide * slide_tokens) * per_token / 1e9


def plan_repo(repo: str, revision: str | None) -> tuple[float, dict, str]:
    """File sizes and config.json straight from the Hub: a planning bound."""
    try:
        from huggingface_hub import (
            get_hf_file_metadata,
            hf_hub_download,
            hf_hub_url,
            list_repo_files,
        )
    except ImportError:
        raise SystemExit("plan needs huggingface_hub (pip install huggingface_hub)")
    info_kwargs = {"revision": revision} if revision else {}
    files = [f.rfilename if hasattr(f, "rfilename") else f
             for f in list_repo_files(repo, repo_type="model")]
    safetensors = [f for f in files if f.endswith(".safetensors")]
    if not safetensors:
        raise SystemExit(f"{repo}: no *.safetensors files")
    total = 0.0
    for name in safetensors:
        meta = get_hf_file_metadata(hf_hub_url(repo, name, revision=revision))
        total += meta.size
    config_path = hf_hub_download(repo, "config.json", **info_kwargs)
    cfg = kv_config(Path(config_path).parent)
    return total / 1e9, cfg, ", ".join(safetensors[:4]) + (f" +{len(safetensors) - 4} more"
                                                           if len(safetensors) > 4 else "")


def host_unified_gb() -> float:
    """Unified RAM of this machine: hw.memsize on a Mac, /proc/meminfo else."""
    if sys.platform == "darwin":
        out = subprocess.run(["sysctl", "-n", "hw.memsize"], check=False,
                             capture_output=True, text=True)
        return int(out.stdout.strip()) / 1e9
    for line in Path("/proc/meminfo").read_text().splitlines():
        if line.startswith("MemTotal:"):
            return int(line.split()[1]) * 1024 / 1e9
    raise SystemExit("cannot read host memory; pass --host-gb")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0],
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    def common(p):
        p.add_argument("--ctx", type=int, default=262144, help="context tokens (default 262144)")
        p.add_argument("--overhead", type=float, default=DEFAULT_OVERHEAD_GB,
                       help="compute buffers + Metal context, GB")
        p.add_argument("--kv-gb", type=float, help="KV cache GB directly, for other models")
        p.add_argument("--kv-dtype-bytes", type=int, default=2,
                       help="KV cache element width (2 = BF16, the mlx-serve default)")
        p.add_argument("--check", action="store_true",
                       help="exit non-zero when min unified does not fit the host")
        p.add_argument("--host-gb", type=float, help="host unified RAM GB (default: this machine)")

    m = sub.add_parser("measure", help="exact bill from a downloaded model dir")
    m.add_argument("model_dir", type=Path)
    common(m)
    p = sub.add_parser("plan", help="planning bound from Hub file sizes + config.json")
    p.add_argument("repo")
    p.add_argument("--revision", default=None)
    common(p)
    a = ap.parse_args()

    if a.cmd == "measure":
        weights, files = weights_from_dir(a.model_dir)
        cfg = kv_config(a.model_dir)
        where = str(a.model_dir)
        files = ", ".join(files)
    else:
        weights, cfg, _files = plan_repo(a.repo, a.revision)
        where = a.repo
    kv = a.kv_gb if a.kv_gb is not None else kv_gb(cfg, a.ctx, a.kv_dtype_bytes)
    min_unified = weights + kv + a.overhead
    print(f"model        {where}")
    print(f"files        {files}")
    print(f"weights      {weights:.2f} GB")
    print(f"kv           {kv:.2f} GB at {a.ctx:,} tokens")
    print(f"overhead     {a.overhead:.2f} GB")
    print(f"min unified  {min_unified:.1f} GB")
    print(f"MLX_MIN_UNIFIED_GB={min_unified:.2f}")
    if a.check:
        host = a.host_gb if a.host_gb is not None else host_unified_gb()
        wired = host * WIRED_FRACTION
        print(f"host         {host:.1f} GB, wired limit {wired:.1f} GB ({WIRED_FRACTION:.0%})")
        if min_unified > wired:
            print(f"MLX_MEMORY_REFUSE needs {min_unified:.1f} GB > wired {wired:.1f} GB "
                  "(a Mac with about a third more RAM fits; or MLX_ALLOW_OVERSIZE=1)")
            raise SystemExit(1)
        print("MLX_MEMORY_OK")


if __name__ == "__main__":
    main()
