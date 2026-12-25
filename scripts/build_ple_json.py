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

Without RESULTS_DIR, downloads the matching Pi summaries from TRACES_REPO (default OpenEvals/ple-harbor-traces).
"""
import os
import re
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.build_leaderboard.io import Results, updated, write_json  # noqa: E402
from scripts.build_leaderboard.models import describe  # noqa: E402

REPO = os.environ.get("TRACES_REPO", "OpenEvals/ple-harbor-traces")
assert REPO.startswith("OpenEvals/"), REPO
TOTAL, MIN_SCORED = 29, 27
T975 = {n: t for n, t in zip(range(20, 30), (2.093, 2.086, 2.080, 2.074, 2.069, 2.064, 2.060, 2.056, 2.052, 2.048))}
RUN_RE = r"-pi-\d{8}-\d{6}-[0-9a-f]+"

# Catalog key (models.yaml) -> its PLE runs. An entry is a run-name prefix (every
# `<prefix>-pi-<timestamp>-<id>` run, e.g. the parts and re-runs of a row) or one exact run name, for
# rows that share a prefix (the Qwen4 API rows at default and high effort).
# The (high, Pi) rows were launched at xhigh, which Pi sent as high; the board's terminus-2 rows did run at xhigh.
ROWS = [
    ('qwen4-q8', ['ple-unsloth-Qwen4-35B-A3B-GGUF-Q8_0']),
    ('qwen4-q4', ['ple-unsloth-Qwen4-35B-A3B-GGUF-UD-Q4_K_XL']),
    ('qwen4-q2', ['ple-unsloth-Qwen4-35B-A3B-GGUF-UD-Q2_K_XL']),
    ('qwen4-iq1', ['ple-unsloth-Qwen4-35B-A3B-GGUF-UD-IQ1_S']),
    ('ablit-q4', ['ple-SC117-Qwen4-35B-A3B-abliterated-UD-GGUF-UD-Q4_K_XL']),
    ('ablit-q2', ['ple-SC117-Qwen4-35B-A3B-abliterated-UD-GGUF-UD-Q2_K_XL']),
    ('tcap-fp8', ['ple-bottlecapai-ThinkingCap-Qwen4-35B-A3B-FP8']),
    ('tcap-q8', ['ple-bottlecapai-ThinkingCap-Qwen4-35B-A3B-GGUF-Q8_0']),
    ('swift-fp8', ['ple-ukisai-Swift-Qwen4-35B-A3B-FP8']),
    ('inkling-q8', ['ple-unsloth-Inkling-2-Mini-GGUF-UD-Q8_K_XL']),
    ('inkling-q4', ['ple-unsloth-Inkling-2-Mini-GGUF-UD-Q4_K_XL']),
    ('inkling-q2', ['ple-unsloth-Inkling-2-Mini-GGUF-UD-Q2_K_XL']),
    ('inkling-iq1', ['ple-unsloth-Inkling-2-Mini-GGUF-UD-IQ1_S']),
    ('tcap-q4km', ['ple-bottlecapai-ThinkingCap-Qwen4-35B-A3B-GGUF-Q4_K_M']),
    ('swift-q4', ['ple-ukisai-Swift-Qwen4-35B-A3B-GGUF-Q4_K_XL']),
    ('flint-q8', ['ple-unsloth-flint-v1.1-GGUF-Q8_0']),
    ('flint-q4', ['ple-unsloth-flint-v1.1-GGUF-UD-Q4_K_XL']),
    ('flint-q2', ['ple-unsloth-flint-v1.1-GGUF-UD-Q2_K_XL']),
    ('flint-iq1m', ['ple-unsloth-flint-v1.1-GGUF-UD-IQ1_M']),
    ('q38fn-q4', ['ple-unsloth-Qwen3.8-Flash-Next-GGUF-UD-Q4_K_XL']),
    ('q38fn-q2', ['ple-unsloth-Qwen3.8-Flash-Next-GGUF-UD-Q2_K_XL']),
    ('q38fn-iq1', ['ple-unsloth-Qwen3.8-Flash-Next-GGUF-UD-IQ1_S']),
    ('quasar-q8', ['ple-QUASAR-QAT-Qwen4-35B-A3B-GGUF-Q8_0']),
    ('quasar-q4xl', ['ple-QUASAR-QAT-Qwen4-35B-A3B-GGUF-Q4_K_XL']),
    ('quasar-q4km', ['ple-QUASAR-QAT-Qwen4-35B-A3B-GGUF-Q4_K_M']),
    ('quasar-q2kxl', ['ple-QUASAR-QAT-Qwen4-35B-A3B-GGUF-Q2_K_XL']),
    ('quasar-iq2s', ['ple-QUASAR-QAT-Qwen4-35B-A3B-GGUF-IQ2_S']),
    ('gsq-iq3s', ['ple-ISTA-DASLab-Qwen4-35B-A3B-GSQ-RCO-GGUF-IQ3_S']),
    ('gsq-iq3xxs', ['ple-ISTA-DASLab-Qwen4-35B-A3B-GSQ-RCO-GGUF-IQ3_XXS']),
    ('gsq-q2kxl', ['ple-ISTA-DASLab-Qwen4-35B-A3B-GSQ-RCO-GGUF-Q2_K_XL']),
    ('gsq-iq2s', ['ple-ISTA-DASLab-Qwen4-35B-A3B-GSQ-RCO-GGUF-IQ2_S']),
    ('gsq-q4ks', ['ple-ISTA-DASLab-Qwen4-35B-A3B-GSQ-RCO-GGUF-Q4_K_S']),
    ('gsq-q3kxl', ['ple-ISTA-DASLab-Qwen4-35B-A3B-GSQ-RCO-GGUF-Q3_K_XL']),
    ('gsq-q3k', ['ple-ISTA-DASLab-Qwen4-35B-A3B-GSQ-RCO-GGUF-Q3_K']),
    ('gsq-q3kxxs', ['ple-ISTA-DASLab-Qwen4-35B-A3B-GSQ-RCO-GGUF-Q3_K_XXS']),
    ('quasar-iq3s', ['ple-QUASAR-QAT-Qwen4-35B-A3B-GGUF-IQ3_S']),
    ('quasar-iq1s', ['ple-QUASAR-QAT-Qwen4-35B-A3B-GGUF-IQ1_S']),
    ('sa27-q8', ['ple-prithivMLmods-Qwen3.8-27B-super-adapter-GGUF-Q8_0']),
    ('sa27-q4km', ['ple-prithivMLmods-Qwen3.8-27B-super-adapter-GGUF-Q4_K_M']),
    ('unbound-q4km', ['ple-nokeepai-Qwen4-35B-A3B-Unbound-GGUF-Q4_K_M']),
    ('qwen4-exl3', ['ple-Mia-AiLab-Qwen4-35B-A3B-EXL3-v3-24GB']),
    ('api-qwen4', ['ple-Qwen-Qwen4-35B-A3B-pi-20261218-073758-62cc63']),   # job 6b24e1960b2303e81590d982
    ('api-qwen4-xhigh', ['ple-Qwen-Qwen4-35B-A3B-pi-20261218-073824-747579']),     # job 6b24e1970b2303e81590d984
    ('api-inkling', ['ple-thinkingmachines-Inkling-2-Mini']),
    ('api-dsf', ['ple-deepseek-ai-DeepSeek-V4.1-Flash-1214']),
    ('nvfp4', ['ple-nvidia-Qwen4-35B-NVFP4']),
    ('dsf-q2kxl', ['ple-unsloth-DeepSeek-V4.1-Flash-1214-GGUF-UD-Q2_K_XL']),
    ('dsf-iq2xxs', ['ple-unsloth-DeepSeek-V4.1-Flash-1214-GGUF-UD-IQ2_XXS']),
]


def model_name(key: str) -> str:
    """PLE links to the original DeepSWE row for these four historical runs."""
    row = describe(key)
    if key in {"api-qwen4", "api-dsf"}:
        return row["model"]
    if key in {"dsf-q2kxl", "dsf-iq2xxs"}:
        return row["model"][:-1] + ", 5× timeout)"
    return row["deepswe_model"]


def build(d: str | Path | None = None):
    results = Results(REPO, local=Path(d) if d is not None else None)
    # Index timestamped runs once. The two Qwen4 API rows share a prefix and select exact names.
    by_prefix = {}
    for run in results.have:
        if match := re.search(RUN_RE + "$", run):
            by_prefix.setdefault(run[:match.start()], []).append(run)
    plan = []
    for key, entries in ROWS:
        runs = set()
        for entry in entries:
            if re.search(RUN_RE + "$", entry):
                if entry in results.have:
                    runs.add(entry)
            else:
                runs.update(by_prefix.get(entry, []))
        plan.append((key, entries[0], sorted(runs)))
    results.fetch({run for _, _, runs in plan for run in runs})
    rows = []
    for key, prefix, runs in plan:
        tasks = {}
        for run in runs:
            for task, rewards in results.rewards(run).items():
                if rewards:
                    tasks[task] = sum(rewards) / len(rewards)
        xs, n = list(tasks.values()), len(tasks)
        row = {"model": model_name(key), "ple_score": None, "ple_scored": n, "ple_total": TOTAL, "ple_run": prefix}
        if n >= MIN_SCORED:
            m = sum(xs) / n
            h = T975[n] * statistics.stdev(xs) / n ** 0.5
            row.update(ple_score=round(100 * m, 1), ple_ci_low=round(100 * max(0.0, m - h), 1),
                       ple_ci_high=round(100 * min(1.0, m + h), 1))
        rows.append(row)
    meta = [
        {"label": "build", "value": f"PLE (google/physical-engineerings-last-exam @ cff3e54, {TOTAL} dev tasks), Pi harness, 1 attempt per task, mean reward over the scored tasks x100; from the results/*-pi-*.json files in {REPO}, each task taking its latest scored run (re-runs of trials without a reward or cut short by Pi's empty-turn bug replace them). A run with fewer than {MIN_SCORED} scored tasks has no score yet (ple_score null). Built by scripts/build_ple_json.py in harbor-hf-jobs."},
        {"label": "interval", "value": "ple_ci_low/ple_ci_high: 95% t-interval of the mean over the scored tasks (mean ± t(0.975, n-1) × sd/√n of the per-task rewards), ×100."},
        updated(),
    ]
    return {"rows": rows, "meta": meta}


if __name__ == "__main__":
    out = sys.argv[1]
    data = build(sys.argv[2] if len(sys.argv) > 2 else None)
    write_json(out, data)
    for r in data["rows"]:
        s = f"{r['ple_score']:5.1f} [{r['ple_ci_low']:4.1f}, {r['ple_ci_high']:4.1f}]" if r["ple_score"] is not None else "  —".ljust(19)
        print(f"{s}  {r['ple_scored']:2d}/{r['ple_total']}  {r['model']}")
