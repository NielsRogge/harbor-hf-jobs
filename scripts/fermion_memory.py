#!/usr/bin/env python3
"""Minimum memory of the `fermion serve` rows of the Local LLM Leaderboard (OpenEvals/local-llm-leaderboard): the
`fermion_mem` field, the counterpart of the vLLM rows' vllm_mem (scripts/vllm_memory.py), with the same keys, so the page
draws both with one hover card and one memory-chart path (index.html dsMemVllm).

    python3 scripts/fermion_memory.py RESULTS.json OUT.json   # set fermion_mem on results.json's fermion rows

build_leaderboard.models.describe() sets the field on tb21.json / tb41.json rows; index.json rows take it from their
results.json row. scripts/space_memory_check.py requires it on every ranked fermion row.

Fermion's weights are a format of its own (no GGUF or safetensors header to count tensors from) and its runtime keeps a
large fixed working set, so the figure is MEASURED, not worked out from the weights plus a 1.5 GB allowance as for the
other engines: the GPU memory in use (nvidia-smi, the server's /health gpu_memory_used_gb) once `fermion serve` had loaded
the model and allocated the cache for ONE conversation at the model's full 131,072-token context with the BF16 cache
(--kv fp16, as our runs), on an RTX PRO 6000: 19.13 GB (fermion-research 0.3.16, 2026-12-24 job; one conversation at a
time was all 0.3.16 served). That is the leaderboard's "one request" minimum. Split for the hover card:
  weights   neutrino-2-server.weights, 4,795,427,584 B (the download; WEIGHTS_MANIFEST.json);
  KV        the server's own kv_bytes for that cache, 4,462,739,456 B (/health; the same on 0.3.16 and 0.3.37), linear in
            the context (`lin`, at 131,072 tokens; fermion doctor agrees: 14.5 GB needed at 131K, 11.2 at 32K, 10.2 at 2K);
  runtime   the rest, 9.8 GB: CUDA context, the runtime's buffers and graphs (measured total - weights - KV).
Cross-checks, all on the same GPU and cache (PLAN.md 2026-12-26): our runs (0.3.37, 4 conversations at once) used 29.36 GB
at start (= about 16.0 GB for one, taking 3 x kv_bytes off) and peaked at 34.7 GiB over the probe; `fermion doctor` 0.3.37
estimates 14.5 GB free memory needed for one 131K conversation (11.3 GB with its 4-bit cache, which our runs did not use).
The measured 19.1 GB is the highest of the one-conversation figures, so the board does not understate it.
The context tops out at 131,072 (config.json max_position_embeddings): the page's 262K view shows the 131K figure and says so,
as for Loyal Puli 1.5 (kv.at, max_ctx). No n-gram table, embeddings in system RAM or MTP head: unified = VRAM.
Licence (Fermion Community 1.1): publishing benchmark results is allowed; publications must name Neutrino-2 and Fermion
Research, so the page credits "Neutrino-2 by Fermion Research" on its rows (index.html DS_ROW_CREDITS).
Sizes in GB (1e9 bytes). The page rounds each part to 0.1 GB and adds them up, so its totals match vram_gb / unified_gb.
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

GB = 1e9

# Per model repo: the measurement and its split (see the docstring).
MEASURED = {
    "FermionResearch/Neutrino-2": dict(
        engine="fermion serve", version="0.3.16", gpu="RTX PRO 6000", measured_gb=19.13, max_ctx=131072,
        weights=4_795_427_584, kv=4_462_739_456, kv_dtype="bf16",
        # the same cache on the version our evals ran: start of the 4-conversation server, and its peak over the probe
        eval_version="0.3.37", start4_gb=29.36, peak4_gib=34.72, doctor_gb=14.5, doctor_4bit_gb=11.3),
}


def tenth(x: float) -> int:
    """x in tenths of a GB, rounded half up as JavaScript's Math.round (the page's rounding)."""
    return math.floor(x * 10 + 0.5)


def memory(repo: str) -> dict | None:
    """The fermion_mem field for a run of `repo` (None when there is no measurement for it yet)."""
    c = MEASURED.get(repo)
    if not c:
        return None
    w, kv = c["weights"] / GB, c["kv"] / GB
    total = tenth(c["measured_gb"])
    work = (total - tenth(w) - tenth(kv)) / 10   # the runtime's share, so the parts add up to the measured total
    m = {"repo": repo, "engine": c["engine"], "measured": True, "version": c["version"], "gpu": c["gpu"],
         "weights_gb": round(w, 2), "embed_gb": 0.0, "ngram_gb": 0.0, "mtp_gb": 0.0,
         "kv": {"lin": round(kv, 2), "fix": 0.0, "at": c["max_ctx"]}, "mtp_kv": None, "kv_dtype": c["kv_dtype"],
         "work_gb": work, "max_ctx": c["max_ctx"], "text_only": True,
         "eval_version": c["eval_version"], "start4_gb": c["start4_gb"], "peak4_gib": c["peak4_gib"],
         "doctor_gb": c["doctor_gb"], "doctor_4bit_gb": c["doctor_4bit_gb"]}
    m["vram_gb"] = m["unified_gb"] = total / 10
    return m


def apply(rows: list[dict]) -> list[str]:
    """Set fermion_mem on the fermion rows; returns the rows' names that have no measurement yet."""
    missing = []
    for r in rows:
        if r.get("engine") != "fermion":
            continue
        m = memory(r.get("repo") or "")
        if m:
            r["fermion_mem"] = m
        else:
            missing.append(r.get("model"))
    return missing


def main(argv: list[str]) -> int:
    if len(argv) != 2:
        print(__doc__)
        return 2
    d = json.loads(Path(argv[0]).read_text())
    missing = apply(d.get("rows", []))
    Path(argv[1]).write_text(json.dumps(d, indent=1, ensure_ascii=False) + "\n")
    for name in missing:
        print("no measurement for", name, file=sys.stderr)
    return 1 if missing else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
