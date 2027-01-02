#!/usr/bin/env python3
"""Memory and KV cache of the Basalt and Strata rows of the Local LLM Leaderboard (OpenEvals/local-llm-leaderboard): the
`engine_mem` field that build_leaderboard.models.describe() sets on their tb21.json / tb41.json rows (engines "basalt" and
"strata").

Both engines load their own pack format (.basalt / .strata: no GGUF or safetensors header to count tensors from), so the
figures are MEASURED on the engine probes (queue_suites engprobe-tb21 / engprobe-tb21r2, 2027-01-01, one RTX PRO 6000 each,
4 slots x 262,144 tokens with the cache held for all of them, as our full runs serve): nvidia-smi once the server had
loaded the model and its cache (`load`), and the highest sample over the probe's 8 TB 2.1 tasks and its tok/s bench
(`peak`). They are 4-slot figures, not the leaderboard's one-request minimum, and the page has no memory path for these
engines yet: scripts/space_memory_check.py fails a ranked basalt / strata row until index.html reads engine_mem (the
memory guard), so the rows can't reach the memory charts with a figure the page doesn't explain.

  basalt-muse15-stq3p50  Basalt v0.12.0: weights on the GPU 14,677,893,120 B (/props gpu_weight_bytes, 0 on the host),
                         int8 KV cache (--kv int8), pool held (--kv-pool full); 14.70 GiB at load, peak 23.86 GiB.
  strata-qwen4-balanced  Strata v0.2.49 (engine 0.1.101): Balanced-v3 pack 24.87 GB + its PLE lookup table in system RAM
                         (not GPU memory), MTP drafter, int8 KV cache (the engine default); 32,375 MiB at load, peak
                         41.72 GiB.
Sizes in GB (1e9 bytes) unless the key says GiB.
"""
from __future__ import annotations

GiB = 2 ** 30
GB = 1e9

MEASURED = {
    "florian862-art/Muse-Glimmer-1.5-30B-STQ-Basalt": dict(
        engine="basalt", version="v0.12.0", gpu="RTX PRO 6000", slots=4, ctx=262144, kv_dtype="int8",
        weights_gb=round(14_677_893_120 / GB, 2), host_gb=0.0, load_gib=14.70, peak_gib=23.86, probe="engprobe-tb21r2"),
    "strata-engine/Qwen4-35B-A3B-Strata": dict(
        engine="strata", version="v0.2.49", gpu="RTX PRO 6000", slots=4, ctx=262144, kv_dtype="int8",
        weights_gb=24.87, host_gb=11.52, load_gib=round(32375 * 2 ** 20 / GiB, 2), peak_gib=41.72, probe="engprobe-tb21"),
}


def memory(repo: str) -> dict | None:
    """The engine_mem field for a run of `repo` (None when there is no measurement for it)."""
    c = MEASURED.get(repo)
    if not c:
        return None
    return {"repo": repo, "measured": True, **c,
            "load_gb": round(c["load_gib"] * GiB / GB, 2), "peak_gb": round(c["peak_gib"] * GiB / GB, 2)}
