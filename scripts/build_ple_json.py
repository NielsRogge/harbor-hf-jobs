#!/usr/bin/env python3
"""Build ple.json for the Local LLM Leaderboard Space (OpenEvals/local-llm-leaderboard): the PLE score
of each leaderboard row, merged into results.json's rows by model name on the page.

Score: PLE (google/physical-engineerings-last-exam, 29 dev tasks), Pi agent, 1 attempt per task; mean
reward over the scored tasks x100. Per task, the latest scored trial wins, ordered by run name
(timestamp): re-runs of trials without a reward (scripts/ple_rerun_failed.py) or cut short by Pi's
empty-turn bug (scripts/ple_rerun_empty.py) replace the earlier trial. Under MIN_SCORED scored tasks a
row has no score yet (ple_score null; the page shows "running").

Interval: ple_ci_low/ple_ci_high, a 95% t-interval of the mean over the scored tasks
(mean +/- t(0.975, n-1) * sd / sqrt(n) of the per-task rewards), x100.

  python3 scripts/build_ple_json.py OUT.json [RESULTS_DIR]

Without RESULTS_DIR, downloads results/*-pi-*.json from TRACES_REPO (default OpenEvals/ple-harbor-traces).
"""
import datetime, glob, json, os, re, statistics, subprocess, sys, tempfile

REPO = os.environ.get("TRACES_REPO", "OpenEvals/ple-harbor-traces")
assert REPO.startswith("OpenEvals/"), REPO
TOTAL, MIN_SCORED = 29, 27
T975 = {n: t for n, t in zip(range(20, 30), (2.093, 2.086, 2.080, 2.074, 2.069, 2.064, 2.060, 2.056, 2.052, 2.048))}
RUN_RE = r"-pi-\d{8}-\d{6}-[0-9a-f]+"

# Leaderboard row (model name in results.json) -> its PLE runs. An entry is a run-name prefix (every
# `<prefix>-pi-<timestamp>-<id>` run, e.g. the parts and re-runs of a row) or one exact run name, for
# rows that share a prefix (the Qwen4 API rows at default and high effort).
# The (high, Pi) rows were launched at xhigh, which Pi sent as high; the board's terminus-2 rows did run at xhigh.
ROWS = [
    ('Qwen4 Q8_0 (llama.cpp, default)', ['ple-unsloth-Qwen4-35B-A3B-GGUF-Q8_0']),
    ('Qwen4 UD-Q4_K_XL (llama.cpp, default)', ['ple-unsloth-Qwen4-35B-A3B-GGUF-UD-Q4_K_XL']),
    ('Qwen4 UD-Q2_K_XL (llama.cpp, default)', ['ple-unsloth-Qwen4-35B-A3B-GGUF-UD-Q2_K_XL']),
    ('Qwen4 UD-IQ1_S (llama.cpp, default)', ['ple-unsloth-Qwen4-35B-A3B-GGUF-UD-IQ1_S']),
    ('Qwen4 Abliterated UD-Q4_K_XL (llama.cpp, default)', ['ple-SC117-Qwen4-35B-A3B-abliterated-UD-GGUF-UD-Q4_K_XL']),
    ('Qwen4 Abliterated UD-Q2_K_XL (llama.cpp, default)', ['ple-SC117-Qwen4-35B-A3B-abliterated-UD-GGUF-UD-Q2_K_XL']),
    ('Qwen4 ThinkingCap FP8 (vLLM, high, Pi)', ['ple-bottlecapai-ThinkingCap-Qwen4-35B-A3B-FP8']),
    ('Qwen4 ThinkingCap Q8_0 (llama.cpp, default)', ['ple-bottlecapai-ThinkingCap-Qwen4-35B-A3B-GGUF-Q8_0']),
    ('Qwen4 Swift FP8 (vLLM, high, Pi)', ['ple-ukisai-Swift-Qwen4-35B-A3B-FP8']),
    ('Inkling 2 Mini UD-Q8_K_XL (llama.cpp, default)', ['ple-unsloth-Inkling-2-Mini-GGUF-UD-Q8_K_XL']),
    ('Inkling 2 Mini UD-Q4_K_XL (llama.cpp, default)', ['ple-unsloth-Inkling-2-Mini-GGUF-UD-Q4_K_XL']),
    ('Inkling 2 Mini UD-Q2_K_XL (llama.cpp, default)', ['ple-unsloth-Inkling-2-Mini-GGUF-UD-Q2_K_XL']),
    ('Inkling 2 Mini UD-IQ1_S (llama.cpp, default)', ['ple-unsloth-Inkling-2-Mini-GGUF-UD-IQ1_S']),
    ('Qwen4 ThinkingCap Q4_K_M (llama.cpp, default)', ['ple-bottlecapai-ThinkingCap-Qwen4-35B-A3B-GGUF-Q4_K_M']),
    ('Qwen4 Swift Q4_K_XL (llama.cpp, default)', ['ple-ukisai-Swift-Qwen4-35B-A3B-GGUF-Q4_K_XL']),
    ('Flint v1.1 Q8_0 (llama.cpp, default)', ['ple-unsloth-flint-v1.1-GGUF-Q8_0']),
    ('Flint v1.1 UD-Q4_K_XL (llama.cpp, default)', ['ple-unsloth-flint-v1.1-GGUF-UD-Q4_K_XL']),
    ('Flint v1.1 UD-Q2_K_XL (llama.cpp, default)', ['ple-unsloth-flint-v1.1-GGUF-UD-Q2_K_XL']),
    ('Flint v1.1 UD-IQ1_M (llama.cpp, default)', ['ple-unsloth-flint-v1.1-GGUF-UD-IQ1_M']),
    ('Qwen3.8-Flash-Next UD-Q4_K_XL (llama.cpp, default)', ['ple-unsloth-Qwen3.8-Flash-Next-GGUF-UD-Q4_K_XL']),
    ('Qwen3.8-Flash-Next UD-Q2_K_XL (llama.cpp, default)', ['ple-unsloth-Qwen3.8-Flash-Next-GGUF-UD-Q2_K_XL']),
    ('Qwen3.8-Flash-Next UD-IQ1_S (llama.cpp, default)', ['ple-unsloth-Qwen3.8-Flash-Next-GGUF-UD-IQ1_S']),
    ('Qwen4 QUASAR Q8_0 (llama.cpp, default)', ['ple-QUASAR-QAT-Qwen4-35B-A3B-GGUF-Q8_0']),
    ('Qwen4 QUASAR Q4_K_XL (llama.cpp, default)', ['ple-QUASAR-QAT-Qwen4-35B-A3B-GGUF-Q4_K_XL']),
    ('Qwen4 QUASAR Q4_K_M (llama.cpp, default)', ['ple-QUASAR-QAT-Qwen4-35B-A3B-GGUF-Q4_K_M']),
    ('Qwen4 QUASAR Q2_K_XL (llama.cpp, default)', ['ple-QUASAR-QAT-Qwen4-35B-A3B-GGUF-Q2_K_XL']),
    ('Qwen4 QUASAR IQ2_S (llama.cpp, default)', ['ple-QUASAR-QAT-Qwen4-35B-A3B-GGUF-IQ2_S']),
    ('Qwen4 GSQ-RCO IQ3_S (llama.cpp, default)', ['ple-ISTA-DASLab-Qwen4-35B-A3B-GSQ-RCO-GGUF-IQ3_S']),
    ('Qwen4 GSQ-RCO IQ3_XXS (llama.cpp, default)', ['ple-ISTA-DASLab-Qwen4-35B-A3B-GSQ-RCO-GGUF-IQ3_XXS']),
    ('Qwen4 GSQ-RCO Q2_K_XL (llama.cpp, default)', ['ple-ISTA-DASLab-Qwen4-35B-A3B-GSQ-RCO-GGUF-Q2_K_XL']),
    ('Qwen4 GSQ-RCO IQ2_S (llama.cpp, default)', ['ple-ISTA-DASLab-Qwen4-35B-A3B-GSQ-RCO-GGUF-IQ2_S']),
    ('Qwen4 GSQ-RCO Q4_K_S (llama.cpp, default)', ['ple-ISTA-DASLab-Qwen4-35B-A3B-GSQ-RCO-GGUF-Q4_K_S']),
    ('Qwen4 GSQ-RCO Q3_K_XL (llama.cpp, default)', ['ple-ISTA-DASLab-Qwen4-35B-A3B-GSQ-RCO-GGUF-Q3_K_XL']),
    ('Qwen4 GSQ-RCO Q3_K (llama.cpp, default)', ['ple-ISTA-DASLab-Qwen4-35B-A3B-GSQ-RCO-GGUF-Q3_K']),
    ('Qwen4 GSQ-RCO Q3_K_XXS (llama.cpp, default)', ['ple-ISTA-DASLab-Qwen4-35B-A3B-GSQ-RCO-GGUF-Q3_K_XXS']),
    ('Qwen4 QUASAR IQ3_S (llama.cpp, default)', ['ple-QUASAR-QAT-Qwen4-35B-A3B-GGUF-IQ3_S']),
    ('Qwen4 QUASAR IQ1_S (llama.cpp, default)', ['ple-QUASAR-QAT-Qwen4-35B-A3B-GGUF-IQ1_S']),
    ('Qwen3.8-27B super-adapter Q8_0 (llama.cpp, default)', ['ple-prithivMLmods-Qwen3.8-27B-super-adapter-GGUF-Q8_0']),
    ('Qwen3.8-27B super-adapter Q4_K_M (llama.cpp, default)', ['ple-prithivMLmods-Qwen3.8-27B-super-adapter-GGUF-Q4_K_M']),
    ('Qwen4 Unbound Q4_K_M (llama.cpp, default)', ['ple-nokeepai-Qwen4-35B-A3B-Unbound-GGUF-Q4_K_M']),
    ('Qwen4 EXL3 4.04 bpw (TabbyAPI, default)', ['ple-Mia-AiLab-Qwen4-35B-A3B-EXL3-v3-24GB']),
    ('Qwen4 FP8 (API, default)', ['ple-Qwen-Qwen4-35B-A3B-pi-20261218-073758-62cc63']),   # job 6b24e1960b2303e81590d982
    ('Qwen4 FP8 (API, high, Pi)', ['ple-Qwen-Qwen4-35B-A3B-pi-20261218-073824-747579']),     # job 6b24e1970b2303e81590d984
    ('Inkling 2 Mini FP4 (API, default)', ['ple-thinkingmachines-Inkling-2-Mini']),
    ('DeepSeek-V4.1-Flash FP8 (API, default)', ['ple-deepseek-ai-DeepSeek-V4.1-Flash-1214']),
    ('Qwen4 NVFP4 (vLLM, default)', ['ple-nvidia-Qwen4-35B-NVFP4']),
    ('DeepSeek-V4.1-Flash UD-Q2_K_XL (llama.cpp, default, 5× timeout)', ['ple-unsloth-DeepSeek-V4.1-Flash-1214-GGUF-UD-Q2_K_XL']),
    ('DeepSeek-V4.1-Flash UD-IQ2_XXS (llama.cpp, default, 5× timeout)', ['ple-unsloth-DeepSeek-V4.1-Flash-1214-GGUF-UD-IQ2_XXS']),
]


def files_for(d, entries):
    out = []
    for e in entries:
        exact = re.search(RUN_RE + "$", e)
        pat = re.escape(e) + ("" if exact else RUN_RE) + r"\.json"
        out += [f for f in glob.glob(f"{d}/{e}*.json") if re.fullmatch(pat, os.path.basename(f))]
    return sorted(set(out), key=os.path.basename)


def build(d):
    rows = []
    for model, entries in ROWS:
        tasks = {}
        for f in files_for(d, entries):
            for t, v in json.load(open(f))["tasks"].items():
                if v.get("rewards"):
                    tasks[t] = sum(v["rewards"]) / len(v["rewards"])
        xs, n = list(tasks.values()), len(tasks)
        row = {"model": model, "ple_score": None, "ple_scored": n, "ple_total": TOTAL, "ple_run": entries[0]}
        if n >= MIN_SCORED:
            m = sum(xs) / n
            h = T975[n] * statistics.stdev(xs) / n ** 0.5
            row.update(ple_score=round(100 * m, 1), ple_ci_low=round(100 * max(0.0, m - h), 1),
                       ple_ci_high=round(100 * min(1.0, m + h), 1))
        rows.append(row)
    now = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    meta = [
        {"label": "build", "value": f"PLE (google/physical-engineerings-last-exam @ cff3e54, {TOTAL} dev tasks), Pi harness, 1 attempt per task, mean reward over the scored tasks x100; from the results/*-pi-*.json files in {REPO}, each task taking its latest scored run (re-runs of trials without a reward or cut short by Pi's empty-turn bug replace them). A run with fewer than {MIN_SCORED} scored tasks has no score yet (ple_score null). Built by scripts/build_ple_json.py in harbor-hf-jobs."},
        {"label": "interval", "value": "ple_ci_low/ple_ci_high: 95% t-interval of the mean over the scored tasks (mean ± t(0.975, n-1) × sd/√n of the per-task rewards), ×100."},
        {"label": "updated", "value": now},
    ]
    return {"rows": rows, "meta": meta}


if __name__ == "__main__":
    out = sys.argv[1]
    if len(sys.argv) > 2:
        data = build(sys.argv[2])
    else:
        with tempfile.TemporaryDirectory() as tmp:
            subprocess.run(["hf", "download", REPO, "--repo-type", "dataset", "--include", "results/*-pi-*.json",
                            "--local-dir", tmp], check=True, capture_output=True)
            data = build(f"{tmp}/results")
    with open(out, "w") as f:
        json.dump(data, f, indent=1, ensure_ascii=False)
        f.write("\n")
    for r in data["rows"]:
        s = f"{r['ple_score']:5.1f} [{r['ple_ci_low']:4.1f}, {r['ple_ci_high']:4.1f}]" if r["ple_score"] is not None else "  —".ljust(19)
        print(f"{s}  {r['ple_scored']:2d}/{r['ple_total']}  {r['model']}")
