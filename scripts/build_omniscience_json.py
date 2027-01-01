#!/usr/bin/env python3
"""Build omniscience.json for the Space's two AA-Omniscience cards from the private OpenEvals/aa-omniscience-results.

    python3 scripts/build_omniscience_json.py SPACE_DIR    # SPACE_DIR: the live Space files; writes SPACE_DIR/omniscience.json

Only aggregates are written. To add a model, add its results folder and its name on the index to ROWS. A row needs at least
two complete attempts. All intervals are 95%, over the 300 questions (each question's mean over the attempts).
"""
from __future__ import annotations

import json
import statistics as st
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

REPO, QUESTIONS, ATTEMPTS = "OpenEvals/aa-omniscience-results", 300, 3
ROWS = {
    "GLM-5.4__modal__max": "GLM-5.4 MXFP8 (API, max)",
    "DeepSeek-V4.1-Flash-1214__inferact-vllm__max": "DeepSeek-V4.1-Flash FP8 (API, max)",
    "NemoChonk-Flash-422B-A24B-Preview__mistral__max": "Mistral 5 Flash Preview MXFP4 (API, max)",
    "Qwen4-35B-A3B__primeintellect__xhigh": "Qwen4 FP8 (API, xhigh)",
    "Inkling-2-Mini__primeintellect__xhigh": "Inkling 2 Mini FP4 (API, xhigh)",
    "Muse-Glimmer-1.5-30B__inworld__xhigh": "Muse-Glimmer-1.5-30B (API, xhigh)",
    "Hy4.1-flash__deepinfra__high": "Hy4.1-flash (API, high)",
    "NemoChonk-Nano-95B-A7B-Preview__mistral__max": "NemoChonk-Nano-95B-A7B (API, max)",
    "DeepSeek-V4.1-Flash-1214-GGUF-UD-Q2_K_XL__llama.cpp__max": "DeepSeek-V4.1-Flash UD-Q2_K_XL (llama.cpp, max)",
    "DeepSeek-V4.1-Flash-1214-GGUF-UD-IQ1_S__llama.cpp__max": "DeepSeek-V4.1-Flash UD-IQ1_S (llama.cpp, max)",
    "DeepSeek-V4.1-Flash-1214-GSQ-RCO-GGUF-GSQ-RCO-IQ1_M__llama.cpp__max": "DeepSeek-V4.1-Flash GSQ-RCO IQ1_M (llama.cpp, max)",
    "NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-GGUF-GSQ-RCO-IQ2_XXS__llama.cpp__max": "NemoChonk-Nano-95B-A7B GSQ-RCO IQ2_XXS (llama.cpp, max)",
    "Hy4.1-flash-INT4__vllm__default": "Hy4.1-flash INT4 (vLLM, high)",
    "Hy4.1-flash-Uncensored-GGUF-AD-Q5_K-Q4_K_M__llama.cpp__high": "Hy4.1-flash Uncensored AD-Q5_K-Q4_K (llama.cpp, high)",
    "Muse-Glimmer-1.5-30B-Ora-GGUF-Ora-2.5bpw__llama.cpp__xhigh": "Muse-Glimmer-1.5-30B Ora 2.5bpw v2 (llama.cpp, xhigh)",
    "Muse-Glimmer-1.5-30B-GSQ-RCO-GGUF-GSQ-RCO-IQ3_S__llama.cpp__default": "Muse-Glimmer-1.5-30B GSQ-RCO IQ3_S (llama.cpp, xhigh)",
    "Muse-Glimmer-1.5-30B-Uncensored-GGUF-Uncensored-GSQ-RCO-7950M-IQ2_XXS_S__llama.cpp__default": "Muse-Glimmer-1.5-30B Uncensored GSQ-RCO IQ2_XXS_S (llama.cpp, xhigh)",
    "Qwen3.8-Flash-Next-GGUF-UD-Q4_K_XL__llama.cpp__default": "Qwen3.8-Flash-Next UD-Q4_K_XL (llama.cpp, xhigh)",
    "Qwen4-35B-A3B-GGUF-UD-Q4_K_XL__llama.cpp__xhigh": "Qwen4 UD3.5 Q4_K_XL (llama.cpp, xhigh)",
    "Qwen4-35B-A3B-GGUF-UD-IQ3_S__llama.cpp__xhigh": "Qwen4 UD3.5 IQ3_S (llama.cpp, xhigh)",
    "Qwen4-35B-A3B-GGUF-UD-IQ2_XS__llama.cpp__xhigh": "Qwen4 UD3.5 IQ2_XS (llama.cpp, xhigh)",
    "sabi-noema-1.5-GGUF-Q8_0__llama.cpp__default": "Sabi-Noema-1.5 Q8_0 (llama.cpp, xhigh)",
    "Inkling-2-Mini-GGUF-UD-Q4_K_XL__llama.cpp__xhigh": "Inkling 2 Mini UD-Q4_K_XL (llama.cpp, xhigh)",
    "Nanbeige4.3-3B__vllm__default": "Nanbeige4.3-3B BF16 (vLLM)",
    "flint-v1.1-GGUF-UD-Q4_K_XL__llama.cpp__default": "Flint v1.1 UD-Q4_K_XL (llama.cpp)",
    "Loyal-Puli-1.5-30B__vllm__default": "Loyal Puli 1.5 30B Ternary (vLLM, xhigh)",
    "gemma-4-26B-A4B-it-GGUF-UD-Q4_K_XL__llama.cpp__default": "Gemma 4 26B-A4B UD-Q4_K_XL (llama.cpp)",
    "LFM3-1.7B-GGUF-QAD-Q4_0__llama.cpp__default": "LFM3-1.7B QAD-Q4_0 (llama.cpp)",
    "NemoChonk-Nano-95B-A7B-Preview-exl3__tabbyapi__max__f4660a27": "NemoChonk-Nano-95B-A7B EXL3 3.12bpw (TabbyAPI, max)",
    "NemoChonk-Nano-95B-A7B-Preview-exl3__tabbyapi__max__42409121": "NemoChonk-Nano-95B-A7B EXL3 2.12bpw (TabbyAPI, max)",
    "NemoChonk-Flash-422B-A24B-Preview-GGUF-MXFP4__llama.cpp__max": "Mistral 5 Flash Preview MXFP4 (llama.cpp, max)",
    "Qwen4-35B-NVFP4__vllm__xhigh": "Qwen4 NVFP4 (vLLM, xhigh)",
    "Muse-Glimmer-1.5-30B-NVFP4__vllm__default": "Muse-Glimmer-1.5-30B NVFP4 (vLLM, xhigh)",
    "Muse-Glimmer-1.5-30B-Ora-1.9bpw-OR__tabbyapi__xhigh": "Muse-Glimmer-1.5-30B Ora 1.9bpw-OR (EXL3) (TabbyAPI, xhigh)",
}
# Rows named differently on the index, whose memory figure is the same (same weights, another effort).
MEMORY_ROW = {"Qwen4 NVFP4 (vLLM, xhigh)": "Qwen4 NVFP4 (vLLM, high)"}
# Rows that are not on the index: name prefix -> base model.
BASE = {"NemoChonk-Nano": "NemoChonk-Nano-95B-A7B", "Muse": "Muse-Glimmer-1.5-30B", "Hy4.1": "Hy4.1-flash", "Qwen4": "Qwen4-35B-A3B"}


def half(v: list[float]) -> float:
    return 1.96 * st.stdev(v) / len(v) ** 0.5


def row(model: str, attempts: list[dict], index: dict[str, str]) -> dict:
    """attempts: {question id: grade} per attempt; A correct, B wrong, C partly correct, D not attempted."""
    ids = sorted(attempts[0])
    assert all(sorted(a) == ids for a in attempts), model
    share = lambda f: [100 * st.mean(f(a[i]) for a in attempts) for i in ids]
    net, acc = share(lambda g: (g == "A") - (g == "B")), share(lambda g: g == "A")
    # Hallucination rate: wrong / (wrong + partly + not attempted), with a ratio estimator's interval.
    wrong, missed = [sum(a[i] == "B" for a in attempts) for i in ids], [sum(a[i] != "A" for a in attempts) for i in ids]
    hr = sum(wrong) / sum(missed)
    hh = 1.96 * sum((w - hr * m) ** 2 for w, m in zip(wrong, missed)) ** 0.5 / sum(missed)
    grades = [g for a in attempts for g in a.values()]
    pct = {g: round(100 * grades.count(g) / len(grades), 1) for g in "ABCD"}
    n, a, nh, ah = st.mean(net), st.mean(acc), half(net), half(acc)
    mem = MEMORY_ROW.get(model, model)
    return {"model": model, "base_model": index.get(mem) or next(b for p, b in BASE.items() if model.startswith(p)),
            "halluc": round(100 * hr, 2), "halluc_lo": round(100 * (hr - hh), 2), "halluc_hi": round(100 * (hr + hh), 2),
            "om_index": round(n, 1), "om_half": round(nh, 1), "correct": pct["A"], "wrong": pct["B"], "partial": pct["C"], "abstained": pct["D"],
            "om_lo": round(n - nh, 2), "om_hi": round(n + nh, 2), "acc": round(a, 2), "acc_lo": round(a - ah, 2), "acc_hi": round(a + ah, 2),
            "mem_model": mem if mem in index else None, "attempts": len(attempts), "api": "(API" in model,
            "attempt_index": [round(100 * sum((g == "A") - (g == "B") for g in x.values()) / len(x), 1) for x in attempts]}


def main() -> None:
    from huggingface_hub import hf_hub_download
    from huggingface_hub.errors import EntryNotFoundError

    space = Path(sys.argv[1])
    index = {r["model"]: r["base_model"] for r in json.loads((space / "index.json").read_text())["rows"]}

    def load(key: tuple[str, int]) -> dict:
        try:
            f = hf_hub_download(REPO, f"{key[0]}/attempt-{key[1]}/answers.jsonl", repo_type="dataset", force_download=True)
        except EntryNotFoundError:
            return {}
        return {r["id"]: r["grade"] for r in map(json.loads, open(f)) if "grade" in r}

    with ThreadPoolExecutor(16) as ex:
        got = list(ex.map(load, [(f, k) for f in ROWS for k in range(1, ATTEMPTS + 1)]))
    rows = []
    for n, model in enumerate(ROWS.values()):
        done = [a for a in got[ATTEMPTS * n:ATTEMPTS * (n + 1)] if len(a) == QUESTIONS]
        if len(done) < 2:
            sys.exit(f"{model}: {len(done)} complete attempts, needs 2")
        rows.append(row(model, done, index))
    rows.sort(key=lambda r: -r["om_index"])
    (space / "omniscience.json").write_text(json.dumps({"rows": rows}, indent=1))
    print(f"{len(rows)} rows; index rows without one: {sorted(set(index) - {MEMORY_ROW.get(m, m) for m in ROWS.values()})}")


if __name__ == "__main__":
    main()
