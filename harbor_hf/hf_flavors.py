"""HF Jobs hardware in preference order, shared by preflight checks and sandbox creation."""

# (name, vCPU, RAM GB), cheapest first. From `hf jobs hardware`.
_CPU_FLAVORS = [
    ("cpu-basic", 2, 16),
    ("cpu-upgrade", 8, 32),
    ("cpu-xl", 16, 124),
    ("cpu-performance", 32, 256),
]

# (name, vCPU, RAM GB, GPU model, GPU count), cheapest first per model. From `hf jobs hardware`.
_GPU_FLAVORS = [
    ("t4-small", 4, 15, "T4", 1), ("t4-medium", 8, 30, "T4", 1),
    ("l4x1", 8, 30, "L4", 1), ("l4x4", 48, 186, "L4", 4),
    ("a10g-small", 4, 15, "A10G", 1), ("a10g-large", 12, 46, "A10G", 1),
    ("a10g-largex2", 24, 92, "A10G", 2), ("a10g-largex4", 48, 184, "A10G", 4),
    ("l40sx1", 8, 62, "L40S", 1), ("l40sx4", 48, 382, "L40S", 4), ("l40sx8", 192, 1534, "L40S", 8),
    ("a100-large", 12, 142, "A100", 1), ("a100x4", 48, 568, "A100", 4), ("a100x8", 96, 1136, "A100", 8),
    ("rtx-pro-6000", 23, 256, "RTX-PRO-6000", 1), ("rtx-pro-6000x2", 46, 512, "RTX-PRO-6000", 2),
    ("rtx-pro-6000x4", 92, 1024, "RTX-PRO-6000", 4), ("rtx-pro-6000x8", 184, 2048, "RTX-PRO-6000", 8),
    ("h200", 23, 256, "H200", 1), ("h200x2", 46, 512, "H200", 2),
    ("h200x4", 92, 1024, "H200", 4), ("h200x8", 184, 2048, "H200", 8),
]
# A task's gpu_types entry -> the HF GPU models that can stand in for it. HF Jobs has no H100;
# the H200 is the same Hopper chip (sm_90, FP8) with more memory.
_GPU_EQUIVALENTS = {"H100": ("H200",), "A100": ("A100", "H200")}


def cpu_flavor(cpus: float, mem_gb: float) -> str | None:
    """First CPU flavor that satisfies both resource requests."""
    return next((name for name, cores, ram in _CPU_FLAVORS if cores >= cpus and ram >= mem_gb), None)


def gpu_flavor(gpus: int, gpu_types: list[str] | None, cpus: float, mem_gb: float) -> str | None:
    """The cheapest HF Jobs GPU flavor with ``gpus`` GPUs of an accepted model, or None."""
    allowed = None
    if gpu_types:
        allowed = {m for t in gpu_types
                   for m in _GPU_EQUIVALENTS.get(t.upper(), (t.upper(),))}
    fits = [f for f in _GPU_FLAVORS
            if f[4] >= gpus and f[1] >= cpus and f[2] >= mem_gb
            and (allowed is None or f[3] in allowed)]
    # Fewest surplus GPUs first, then the list order (cheapest within a model).
    return min(fits, key=lambda f: f[4])[0] if fits else None
