#!/usr/bin/env python3
"""A Dense / MoE filter in the run menus of the Local LLM Leaderboard Space's index.html.

User, 2027-01-01: "Can you add a filter for dense vs. MoE models to the charts?" Every run menu gets a "Type" row of
chips under Model. The kind goes by base model, so quants, fine-tunes and API runs of a model share it. Checked 2027-01-01 in
each model's config.json / params.json or GGUF header (an expert count means MoE), the queued rows' models included.

A model in neither list is MoE if its name has an active size ("-A3B") or its row an experts size, and dense if that size is 0;
otherwise it has no kind and drops out when either chip is picked. Before publishing a new model, `--check` lists those:

    python3 scripts/space_arch_filter.py IN.html OUT.html
    python3 scripts/space_arch_filter.py --check DIR     # DIR: the Space's *.json files
"""
import json
import re
import sys
from pathlib import Path

MARK = "arch-filter-0101"
# Base-model names as on the boards ("Muse Glimmer 1.5" and "Muse-Glimmer-1.5-30B" are both in use), matched from the start.
DENSE = (r"Gemma-4-31B", r"LFM3-1\.7B", r"Muse[ -]Glimmer[ -]1\.5", r"Nanbeige4\.3-3B", r"Qwen3\.8-27B", r"Spark-?X ?2\.6", r"(Ternary-)?Bonsai[ -]2\.5",
         r"(NVIDIA-)?(Nemotron[ -]Labs[ -])?Dory ?2")
MOE = (r"DeepSeek-V4\.1-Flash", r"Flint v1\.1", r"GLM-5\.3-Flash", r"GLM-5\.4", r"Hy4\.1-flash", r"Inkling 2 Mini", r"Mistral-5-Flash",
       r"Qwen3\.8-Flash-Next", r"(Nemotron[ -]Labs[ -])?Cascade[ -]3", r"Ling-3\.0-tiny")
ACTIVE = r"-A\d+(\.\d+)?B\b"
JS = ("  // arch-filter-0101: dense or mixture-of-experts, by base model (scripts/space_arch_filter.py); null if not known.\n"
      f"  const ARCH_DENSE = /^(?:{'|'.join(DENSE)})/i, ARCH_MOE = /^(?:{'|'.join(MOE)})|{ACTIVE}/i;\n"
      "  const dsArch = (r) => { const b = r.base_model || ''; return ARCH_DENSE.test(b) ? 'Dense' : ARCH_MOE.test(b) ? 'MoE'\n"
      "    : r.experts_gb == null || r.experts_gb === '' ? null : +r.experts_gb > 0 ? 'MoE' : 'Dense'; };\n")
EDITS = (
    ("  const FIELDS = {model: 'base_model', ", JS + "  const FIELDS = {model: 'base_model', arch: dsArch, "),
    ("{off: new Set(), model: new Set(), ", "{off: new Set(), model: new Set(), arch: new Set(), "),
    ("      ['model', 'Model', dsBaseModels(all)],\n",
     "      ['model', 'Model', dsBaseModels(all)],\n      ['arch', 'Type', ['Dense', 'MoE'].filter((v) => all.some((r) => dsArch(r) === v))],\n"),
    ("      <li>Each chart's runs menu can filter by hardware:",
     "      <li>Each chart's runs menu can filter by architecture: dense models use all their weights for every token; mixture-of-experts "
     "(MoE) models use only some of their experts, so they usually run faster for their size. Quants and fine-tunes count as their "
     "base model.</li>\n      <li>Each chart's runs menu can filter by hardware:"),
)


def arch(row: dict) -> str | None:
    """The page's dsArch, for the check."""
    b, e = row.get("base_model") or "", row.get("experts_gb")
    if re.match("|".join(DENSE), b, re.I):
        return "Dense"
    if re.match("|".join(MOE), b, re.I) or re.search(ACTIVE, b, re.I):
        return "MoE"
    return None if e in (None, "") else "MoE" if float(e) > 0 else "Dense"


def unknown(folder: str) -> list[str]:
    out = set()
    for f in Path(folder).glob("*.json"):
        d = json.loads(f.read_text(encoding="utf-8"))
        for k in ("rows", "hidden_rows", "unranked") if isinstance(d, dict) else ():
            out |= {str(r.get("base_model")) for r in d.get(k) or [] if isinstance(r, dict) and r.get("base_model") and not arch(r)}
    return sorted(out)


def patch(html: str) -> str:
    if MARK in html:
        return html
    for old, new in EDITS:
        if html.count(old) != 1:
            raise SystemExit(f"anchor found {html.count(old)} times, not once: {old[:90]}")
        html = html.replace(old, new)
    return html


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit(__doc__)
    if sys.argv[1] == "--check":
        missing = unknown(sys.argv[2])
        print("no Dense / MoE kind: " + ", ".join(missing) if missing else "ok: every model has a kind")
        raise SystemExit(bool(missing))
    with open(sys.argv[1], encoding="utf-8", newline="") as f:
        page = f.read()
    with open(sys.argv[2], "w", encoding="utf-8", newline="") as f:
        f.write(patch(page))
