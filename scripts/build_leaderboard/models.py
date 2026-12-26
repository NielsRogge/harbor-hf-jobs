"""Model names, cross-board links and serving metadata for the Local LLM Leaderboard."""

import re

from harbor_hf import models


def precision(quant):
    q = quant.upper()
    if "FP8" in q:
        return "FP8"
    if "FP4" in q:
        return "FP4"
    for bits in "8654321":
        if f"Q{bits}" in q:
            return f"{bits}-bit"
    return None


def serving(engine, flavor, env):
    n, gpu = re.fullmatch(r"(.+?)(?:x(\d+))?", flavor).groups()
    gpu = gpu or "1"
    gpu_name = {"h200": "H200", "rtx-pro-6000": "RTX PRO 6000"}.get(n, n)
    per_job = f" per job on {gpu}x {gpu_name}" if gpu != "1" else ""
    conc = env.get("N_CONCURRENT", "4")
    if engine == "llama.cpp":
        return f"llama.cpp on {gpu_name}, {conc} slots{per_job}"
    if engine == "vLLM":
        return f"vLLM on {gpu_name}, {conc} at a time{per_job}"
    if engine == "TabbyAPI":
        return f"TabbyAPI (ExLlamaV3) on {gpu_name}, {conc} at a time"
    if engine == "fermion":
        return f"fermion serve on {gpu_name}, {conc} at a time{per_job}"
    prov = env.get("PROVIDER", "")
    return {"primeintellect": "PrimeIntellect via HF router", "modal": "Modal via HF router", "inferact-vllm": "inferact-vllm via HF Inference Providers"}.get(prov, f"{prov} via HF router")


def pi_name(name: str) -> str:
    """The Pi-specific DeepSWE row, even when the default link points to terminus-2."""
    return name if name.endswith(", Pi)") else name[:-1] + ", Pi)"


def describe(key: str, entry: dict | None = None) -> dict:
    """The row's leaderboard fields: names from harbor_hf/models.yaml (`board`), serving from the queue entry."""
    catalog = models.load().get(key, {}).get("env", {})
    env = entry["env"] if entry is not None else catalog
    flavor = entry.get("flavor", "h200") if entry is not None else env.get("JOB_FLAVOR", "h200")
    b = models.board(key)
    if env.get("MODEL_ID"):
        engine, quant = "API", b.get("precision")
    elif env.get("VLLM_MODEL"):
        engine, quant = "vLLM", b.get("quant") or env["VLLM_MODEL"].rsplit("-", 1)[-1]
    elif env.get("EXL3_MODEL"):
        engine, quant = "TabbyAPI", "EXL3"
    elif env.get("FERMION_MODEL"):   # Fermion Research's own format on `fermion serve` (scripts/serve_fermion.sh)
        engine, quant = "fermion", b.get("quant")
    else:
        engine, quant = "llama.cpp", b.get("quant") or env.get("GGUF_QUANT")
    label = b.get("label") or f"{b.get('name')} {quant}"
    # models.yaml first: queue/*.json written before 2026-12-24 say xhigh for rows that Pi ran at high (see tcap-fp8 there).
    default_effort = "max" if "_max.jinja" in env.get("LLAMA_CHAT_TEMPLATE", "") else "default"
    effort = catalog.get("REASONING_EFFORT") or env.get("REASONING_EFFORT") or default_effort
    # A label that already ends in the serving parenthetical, e.g. "... UD-Q8_K_XL (llama.cpp, GGUF template)", is the
    # row's whole name: append nothing (the effort goes inside it when not default) rather than a second "(engine, effort)".
    if label.endswith(")") and label.rsplit("(", 1)[-1].startswith(f"{engine},"):
        model = label if effort == "default" else f"{label[:-1]}, {effort})"
    else:
        model = f"{label} ({engine}, {effort})"
    r = {"model": model, "org": b.get("org"), "family": b.get("family"),
         "base_model": b.get("base_model"), "quant": quant, "engine": engine, "harness": "Pi",
         "reasoning_effort": effort, "precision": b.get("precision") or precision(quant or ""),
         "serving": serving(engine, flavor, env), "repo": b.get("repo") or models.repo(env) or models.repo(catalog)}
    assert all(r[k] for k in ("org", "family", "base_model", "precision", "repo")), \
        f"{key}: add its `board` fields to harbor_hf/models.yaml ({r})"
    # The DeepSWE board's row (results.json "model") of the same quant, where its name isn't this one: its Pi row where that
    # board has the quant with Pi (deepswe_pi), or another name (Muse is "Muse Glimmer 1.5" there, without "-30B").
    r["deepswe_model"] = b.get("deepswe_name") or (pi_name(r["model"]) if b.get("deepswe_pi") else r["model"])
    if engine == "vLLM":  # the page's "Minimum memory" card for a vLLM row (scripts/vllm_memory.py; results.json rows have it too)
        from scripts import vllm_memory
        r["vllm_mem"] = vllm_memory.memory(r["repo"], vllm_memory.uses_mtp(env.get("VLLM_ARGS")))
    if engine == "fermion":  # the same card from a measured figure (scripts/fermion_memory.py)
        from scripts import fermion_memory
        r["fermion_mem"] = fermion_memory.memory(r["repo"])
    return r
