"""Model names, cross-board links and serving metadata for the Local LLM Leaderboard."""

import os
import re

from harbor_hf import models
from harbor_hf import reasoning_effort

# Index v0.2 labels (effort policy, user 2026-12-27): every row names the reasoning effort it actually ran at. Rows without
# REASONING_EFFORT said "default" (and the NemoChonk GGUF-template rows "GGUF template"); with EFFORT_LABELS=1 they name
# their template's default level instead (harbor_hf/reasoning_effort.py LEVELS: Muse / Qwen3.8 xhigh, NemoChonk /
# DeepSeek / Qwen4 / Inkling high), API rows without one "provider default", and rows served with one of our own NemoChonk
# templates (harbor_hf/templates/nemochonk_tools*.jinja) add "tools template". The switch is an environment variable so
# that the publishing check turns it on for every builder at once, together with scripts/effort_relabel.py, which renames
# the same rows in the Space files it does not rebuild (PLAN.md 2026-12-27 21:xx).


def effort_labels() -> bool:
    return os.environ.get("EFFORT_LABELS", "") == "1"


def relabel(name: str, effort: str, tags=()) -> str:
    """A board name with the effort it ran at: "X (llama.cpp, default)" -> "X (llama.cpp, high)", "X (llama.cpp, GGUF
    template, Pi)" -> "X (llama.cpp, high, Pi)"; effort "default" (a template without an effort setting: LFM3, Flint,
    Nanbeige, GigaChat4) drops the word: "X (llama.cpp)". `tags` go before a closing ", Pi"."""
    if not name.endswith(")") or " (" not in name:
        return name
    effort = "" if effort == "default" else effort  # a template with no effort setting: no level in the name
    head, inner = name[:-1].rsplit(" (", 1)
    parts, out = inner.split(", "), []
    for p in parts:
        if p in ("default", "GGUF template"):
            if effort and effort not in out and effort not in parts:
                out.append(effort)
            continue
        out.append(p)
    if effort and effort not in out:
        out.insert(1, effort)
    for t in tags:
        if t not in out:
            out.insert(len(out) - 1 if out[-1] == "Pi" else len(out), t)
    return f"{head} ({', '.join(out)})"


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
    if engine in ("basalt", "strata"):
        return f"{engine} serve on {gpu_name}, {conc} slots{per_job}"
    prov = env.get("PROVIDER", "")
    if prov in ("anthropic", "openai"):  # frontier API rows (harbor_hf/frontier.py): the provider's own API, not the router
        return {"anthropic": "Anthropic API (direct)", "openai": "OpenAI API (direct)"}[prov]
    return {"primeintellect": "PrimeIntellect via HF router", "modal": "Modal via HF router", "inferact-vllm": "inferact-vllm via HF Inference Providers"}.get(prov, f"{prov} via HF router")


def pi_name(name: str) -> str:
    """The Pi-specific DeepSWE row, even when the default link points to terminus-2."""
    return name if name.endswith(", Pi)") else name[:-1] + ", Pi)"


def describe(key: str, entry: dict | None = None, labels: bool | None = None) -> dict:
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
    elif env.get("BASALT_MODEL"):   # Basalt's .basalt pack (scripts/serve_basalt.sh)
        engine, quant = "basalt", b.get("quant")
    elif env.get("STRATA_MODEL"):   # Strata's .strata pack (scripts/serve_strata.sh)
        engine, quant = "strata", b.get("quant")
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
    if b.get("licence"):  # e.g. "proprietary (API)" on the frontier API rows
        r["licence"] = b["licence"]
    # The DeepSWE board's row (results.json "model") of the same quant, where its name isn't this one: its Pi row where that
    # board has the quant with Pi (deepswe_pi), or another name (Muse is "Muse Glimmer 1.5" there, without "-30B").
    r["deepswe_model"] = b.get("deepswe_name") or (pi_name(r["model"]) if b.get("deepswe_pi") else r["model"])
    if labels if labels is not None else effort_labels():
        got = reasoning_effort.received(b.get("base_model"), None if effort == "default" else effort, api=engine == "API")
        tags = ("tools template",) if "harbor_hf/templates/" in env.get("LLAMA_CHAT_TEMPLATE", "") else ()
        r["model"], r["deepswe_model"] = relabel(r["model"], got, tags), relabel(r["deepswe_model"], got, tags)
        r["reasoning_effort"] = got
        top = reasoning_effort.row_top(key, b.get("base_model"))
        if top and got != top:  # ranked provisionally until the row's top-effort rerun lands (scripts/build_index_json.py)
            r["effort_top"] = top
    if engine == "vLLM":  # the page's "Minimum memory" card for a vLLM row (scripts/vllm_memory.py; results.json rows have it too)
        from scripts import vllm_memory
        r["vllm_mem"] = vllm_memory.memory(r["repo"], vllm_memory.uses_mtp(env.get("VLLM_ARGS")))
    if engine == "fermion":  # the same card from a measured figure (scripts/fermion_memory.py)
        from scripts import fermion_memory
        r["fermion_mem"] = fermion_memory.memory(r["repo"])
    if engine in ("basalt", "strata"):  # measured on the engine probes (scripts/engine_memory.py)
        from scripts import engine_memory
        r["engine_mem"] = engine_memory.memory(r["repo"])
    return r
