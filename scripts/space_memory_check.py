#!/usr/bin/env python3
"""Publish guard for the Local LLM Leaderboard (OpenEvals/local-llm-leaderboard): every local row on the index must have
the memory figures the memory charts read, so no eval is left off them (user rule, 2026-12-26: "We should always compute
memory figures so evals get added to the charts").

    python3 scripts/space_memory_check.py DIR            # DIR holds the files about to be published (results.json,
                                                         # index.json, index.html); exit 1 and name the rows if any lack one
    python3 scripts/space_memory_check.py --space [REV]  # the same on the live Space (default: its HEAD)

Run it on the new files before every Space commit that touches results.json, index.json or index.html. What a ranked
index row (index.json `rows`) needs, by the engine of its DeepSWE row in results.json:
  llama.cpp, TabbyAPI  min_vram_gb and min_unified_gb (GGUF header tensor sizes + KV cache, scripts/gguf_memory.py), and
                       its base_model in index.html's KV_SPLIT (or MEM_DRAFT), which scales the KV cache with the chart's
                       context: a new base model needs an entry. llama.cpp rows also need experts_gb (0 for a dense model)
                       for the "experts in system RAM" chart.
  vLLM                 vllm_mem with its KV cache (scripts/vllm_memory.py: add the checkpoint to CHECKPOINTS and its base
                       model to KV).
  fermion              fermion_mem (scripts/fermion_memory.py: a measured figure per model repo in MEASURED).
  basalt, strata       engine_mem (scripts/engine_memory.py, measured on the engine probes) AND an engine_mem path in
                       index.html: the page has none yet (2027-01-02), so these rows fail until it draws them.
  API                  nothing (not on the memory charts).
Any other engine has no memory path on the page yet, so it fails too.
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

SPACE = "OpenEvals/local-llm-leaderboard"
GGUF_ENGINES = ("llama.cpp", "TabbyAPI")


def js_table_keys(html: str, name: str) -> set[str]:
    """The top-level keys of `const NAME = {...};` in index.html (quoted keys, one or more per line)."""
    m = re.search(r"const %s = \{(.*?)\n?\s*\};" % re.escape(name), html, re.S)
    if not m:
        return set()
    body, keys, depth, i = m.group(1), set(), 0, 0
    for tok in re.finditer(r"//[^\n]*|'([^']*)'\s*:|\"([^\"]*)\"\s*:|[{}]", body):
        t = tok.group(0)
        if t.startswith("//"):
            continue
        if t == "{":
            depth += 1
        elif t == "}":
            depth -= 1
        elif depth == 0:
            keys.add(tok.group(1) if tok.group(1) is not None else tok.group(2))
    return keys


def _num(x) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool) and x > 0


def problems(results: dict, index: dict, html: str) -> list[str]:
    """One line per ranked local row that the memory charts would leave out (or draw wrong); [] when all is well."""
    by_model = {r.get("model"): r for r in results.get("rows", [])}
    kv_bases = js_table_keys(html, "KV_SPLIT") | js_table_keys(html, "MEM_DRAFT")
    out = []
    for x in index.get("rows", []):
        name = x.get("deepswe_model")
        r = by_model.get(name)
        if r is None:   # the page drops such a row from every index chart: not a memory problem (see warnings())
            continue
        eng = r.get("engine")
        if eng == "API":
            continue
        if eng == "vLLM":
            m = r.get("vllm_mem") or {}
            if not (m.get("kv") and _num(m.get("vram_gb")) and _num(m.get("unified_gb"))):
                out.append(f"{name}: vLLM row without vllm_mem (add {r.get('repo')} to scripts/vllm_memory.py CHECKPOINTS"
                           f" and its base model {r.get('base_model')!r} to KV, then run it on results.json)")
        elif eng == "fermion":
            m = r.get("fermion_mem") or {}
            if not (m.get("kv") and _num(m.get("vram_gb")) and _num(m.get("unified_gb"))):
                out.append(f"{name}: fermion row without fermion_mem (measure it and add {r.get('repo')} to"
                           " scripts/fermion_memory.py MEASURED, then run it on results.json)")
            if "fermion_mem" not in html:
                out.append(f"{name}: index.html has no fermion_mem path (the memory card and charts would leave it off)")
        elif eng in ("basalt", "strata"):
            m = r.get("engine_mem") or {}
            if not (_num(m.get("load_gb")) and _num(m.get("weights_gb"))):
                out.append(f"{name}: {eng} row without engine_mem (add {r.get('repo')} to scripts/engine_memory.py MEASURED)")
            if "engine_mem" not in html:
                out.append(f"{name}: index.html has no engine_mem path ({eng} rows: the memory card and charts would leave it off)")
        elif eng in GGUF_ENGINES:
            miss = [f for f in ("min_vram_gb", "min_unified_gb") if not _num(r.get(f))]
            if miss:
                out.append(f"{name}: no {' / '.join(miss)} (GGUF header sizes + KV cache, scripts/gguf_memory.py)")
            if r.get("base_model") not in kv_bases:
                out.append(f"{name}: base model {r.get('base_model')!r} has no KV_SPLIT entry in index.html (new base model:"
                           " add its KV cache lin/fix at 262,144 tokens)")
            if eng == "llama.cpp" and not isinstance(r.get("experts_gb"), (int, float)):
                out.append(f"{name}: no experts_gb (sum of the GGUF's *_exps tensors; 0 for a dense model)")
        else:
            out.append(f"{name}: engine {eng!r} has no memory figure path on the page")
    return out


def warnings(results: dict, index: dict) -> list[str]:
    """Ranked index rows whose DeepSWE row is missing from results.json: the page drops them (not a memory figure issue)."""
    have = {r.get("model") for r in results.get("rows", [])}
    return [f"{x.get('deepswe_model')}: index row without a results.json row (the page leaves it off the index)"
            for x in index.get("rows", []) if x.get("deepswe_model") not in have]


def load_dir(d: Path) -> tuple[dict, dict, str]:
    return (json.loads((d / "results.json").read_text()), json.loads((d / "index.json").read_text()),
            (d / "index.html").read_text())


def load_space(revision: str | None = None) -> tuple[dict, dict, str]:
    from huggingface_hub import hf_hub_download
    get = lambda f: Path(hf_hub_download(SPACE, f, repo_type="space", revision=revision)).read_text()
    return json.loads(get("results.json")), json.loads(get("index.json")), get("index.html")


def main(argv: list[str]) -> int:
    if not argv or argv[0] in ("-h", "--help"):
        print(__doc__)
        return 2
    files = load_space(argv[1] if len(argv) > 1 else None) if argv[0] == "--space" else load_dir(Path(argv[0]))
    for line in warnings(*files[:2]):
        print("warning:", line, file=sys.stderr)
    bad = problems(*files)
    for line in bad:
        print("MISSING MEMORY FIGURE:", line, file=sys.stderr)
    if bad:
        print(f"{len(bad)} problem(s): compute the memory figures before publishing (PLAN.md rule 2026-12-26)", file=sys.stderr)
        return 1
    print(f"ok: every ranked local row ({len(files[1].get('rows', []))} index rows) has its memory figures")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
