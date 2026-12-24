#!/usr/bin/env python3
"""Build tb21.json / tb41.json for the Local LLM Leaderboard Space (OpenEvals/local-llm-leaderboard):
the Terminal-Bench 2.1 and Terminal-Bench 4.1 leaderboards (Pi harness), one row per quant.

    python3 scripts/build_tb_json.py tb21 OUT.json [--no-jobs]
    python3 scripts/build_tb_json.py tb41 OUT.json [--no-jobs]

Rows: one per row key of the board's gpu_queue suites (queue/tb21-pi.json, queue/tb41-pi.json, ...),
whose runs are read from results/<run>.json in TRACES_REPO (default OpenEvals/terminal-bench-harbor-traces)
with harbor_hf.scoring. A row's `model` is the board's name for it ("Model Quant (engine, effort)", no
harness suffix: every run here is Pi); `deepswe_model` is the results.json row of the same quant on the
DeepSWE board (its Pi row where there is one), which the page links it to; rows without one (new models)
carry everything the page needs (org, family, quant, engine, precision, serving, repo).

Terminal-Bench 2.1 (terminal-bench-2-1, 89 tasks at 3e235df, Pi 1.10.0, 1 attempt, 2.5x time limits):
  install-windows-3.11 is left out (it could not start before 2026-12-19 10:00 UTC: a sandbox label bug),
  so the score is the mean reward over the other 88 tasks x100, unscored tasks counting 0. Per task the last
  run that scored it wins (tb21-pi-<row>, then its -fix rerun). Under 85 of 88 scored, or with a run still
  going, a row has no score yet (tb21_score null; the page lists it as running).
Terminal-Bench 4.1 (terminal-bench v4.1.0, the 50-task subset, Pi 1.10.0, 1x time limits): two attempts,
  tb41-pv-<row> and tb41-pv2-<row>; per task the mean reward over its finished attempts (1 or 2), then
  the mean over the 50 tasks x100, unscored tasks counting 0. A row is published once its first attempt
  is done (>= 48/50 scored and not running); its score moves as the second attempt lands.
Interval: <board>_ci_low/_ci_high, a 95% t-interval of the mean over the board's tasks
  (mean +/- t(0.975, n-1) * sd / sqrt(n) of the per-task rewards, unscored = 0), x100.

Without --no-jobs, lists the HF Jobs of namespace huggingface (read only, ~2 min) to tell running runs.
"""
import argparse, datetime, json, os, re, statistics, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from harbor_hf import benchmark, scoring  # noqa: E402

REPO = os.environ.get("TRACES_REPO", "OpenEvals/terminal-bench-harbor-traces")
assert REPO.startswith("OpenEvals/"), REPO
SPACE = "OpenEvals/local-llm-leaderboard"
T975 = {87: 1.9876, 49: 2.0096}   # t(0.975, n-1) for n = 88, 50

BOARDS = {
    "tb21": dict(benchmark="terminal-bench-2-1", exclude=["install-windows-3.11"], total=88, min_scored=85,
                 suites=["tb21-pi", "tb21-pi-fix", "tb21-pilot2-pi", "new2-tb21-pi", "nemo-tb21-pi", "mag-tb21-pi",
                            "metanv-tb21-pi", "n3nemo-tb21-pi", "lfm3-tb21-pi", "glm-tb21-pi", "ac2-tb21-pi", "n3-tb21-pi"],
                 runs=lambda k: [f"tb21-pi-{k}", f"tb21-pi-{k}-fix"], r2=None),
    "tb41": dict(benchmark="terminal-bench", subset="terminal-bench-4.1-50.txt", total=50, min_scored=48,
                 # tb41-pv / tb41-pv2: the runs with the unconfined verifier (2026-12-19); tb41-pi / tb41-pi-r2
                 # graded with the confined one (localhost blocked) and are not used.
                 suites=["tb41-pv", "new2-tb41-pi", "nemo-tb41-pi", "nemo-tb41-max", "mag-tb41-pi", "tb41-1m",
                            "n3nemo-tb41-pi"],
                 # tb41-1m: DeepSeek API with a 1M window and 250k max output per response (user, 2026-12-20), 2 attempts
                 runs=lambda k: [f"tb41-pv-{k}"], r2=lambda k: "tb41-1m-api-dsf-2" if k == "api-dsf-1m" else
                 f"nemo-tb41-max2-{k}" if k.endswith("-max") else f"tb41-pv2-{k}"),
}
# Row key prefix -> run-name prefix in the suites that don't use the plain one.
SUITE_PREFIX = {"tb21-pilot2-pi": "tb21-pilot2-pi-", "new2-tb21-pi": "new2-tb21-pi-", "nemo-tb21-pi": "nemo-tb21-pi-",
                "new2-tb41-pi": "new2-tb41-pi-", "nemo-tb41-pi": "nemo-tb41-pi-", "nemo-tb41-max": "nemo-tb41-max-",
                "mag-tb21-pi": "mag-tb21-pi-", "mag-tb41-pi": "mag-tb41-pi-",
                "metanv-tb21-pi": "metanv-tb21-pi-", "n3nemo-tb21-pi": "n3nemo-tb21-pi-", "n3nemo-tb41-pi": "n3nemo-tb41-pi-",
                "lfm3-tb21-pi": "lfm3-tb21-pi-", "glm-tb21-pi": "glm-tb21-pi-", "ac2-tb21-pi": "ac2-tb21-pi-",
                "n3-tb21-pi": "n3-tb21-pi-"}
# Suites whose rows go on the board one by one, as each is published (the others are not reviewed yet).
SUITE_ROWS = {"n3-tb21-pi": {"muse15-q5km"}}

# Weights family by row-key prefix: (name in the row label, org, family, base_model, repo).
FAMILIES = {
    "q38fn": ("Qwen3.8-Flash-Next", "unsloth", "Qwen3.8-Flash-Next", "Qwen3.8-Flash-Next", "unsloth/Qwen3.8-Flash-Next-GGUF"),
    "tcap": ("Qwen4 ThinkingCap", "bottlecapai", "ThinkingCap", "Qwen4-35B-A3B", "bottlecapai/ThinkingCap-Qwen4-35B-A3B-GGUF"),
    "quasar": ("Qwen4 QUASAR", "QUASAR-QAT", "Qwen4-35B-A3B", "Qwen4-35B-A3B", "QUASAR-QAT/Qwen4-35B-A3B-GGUF"),
    "gsq": ("Qwen4 GSQ-RCO", "ISTA-DASLab", "Qwen4-35B-A3B", "Qwen4-35B-A3B", "ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF"),
    "swift": ("Qwen4 Swift", "ukisai", "Swift", "Qwen4-35B-A3B", "ukisai/Swift-Qwen4-35B-A3B-GGUF"),
    "qwen4": ("Qwen4", "unsloth", "Qwen4-35B-A3B", "Qwen4-35B-A3B", "unsloth/Qwen4-35B-A3B-GGUF"),
    "ablit": ("Qwen4 Abliterated", "SC117", "Abliterated Qwen4", "Qwen4-35B-A3B", "SC117/Qwen4-35B-A3B-abliterated-UD-GGUF"),
    "unbound": ("Qwen4 Unbound", "nokeepai", "Unbound", "Qwen4-35B-A3B", "nokeepai/Qwen4-35B-A3B-Unbound-GGUF"),
    "inkling": ("Inkling 2 Mini", "unsloth", "Inkling 2 Mini", "Inkling 2 Mini", "unsloth/Inkling-2-Mini-GGUF"),
    "sa27": ("Qwen3.8-27B super-adapter", "prithivMLmods", "Qwen3.8-27B", "Qwen3.8-27B", "prithivMLmods/Qwen3.8-27B-super-adapter-GGUF"),
    "flint": ("Flint v1.1", "unsloth", "Flint v1.1", "Flint v1.1", "unsloth/flint-v1.1-GGUF"),
    "dsf": ("DeepSeek-V4.1-Flash", "unsloth", "DeepSeek-V4.1-Flash", "DeepSeek-V4.1-Flash", "unsloth/DeepSeek-V4.1-Flash-1214-GGUF"),
    "muse15": ("Muse-Glimmer-1.5-30B", "unsloth", "Muse-Glimmer-1.5-30B", "Muse-Glimmer-1.5-30B", "unsloth/Muse-Glimmer-1.5-30B-GGUF"),
    # Magnitude's QAD quants (IQ3_XXS, IQ2_XXS) of Muse Glimmer 1.5, user 2026-12-21.
    "muse15mag": ("Muse-Glimmer-1.5-30B Magnitude QAD", "magnitudedev", "Muse-Glimmer-1.5-30B", "Muse-Glimmer-1.5-30B", "magnitudedev/Muse-Glimmer-1.5-30B-GGUF"),
    "muse15ac": ("Muse-Glimmer-1.5-30B Uncensored", "AtomicChat", "Muse-Glimmer-1.5-30B Uncensored", "Muse-Glimmer-1.5-30B", "AtomicChat/Muse-Glimmer-1.5-30B-Uncensored-GGUF"),
    "nemo": ("NemoChonk-Nano-95B-A7B", "unsloth", "NemoChonk-Nano-95B-A7B", "NemoChonk-Nano-95B-A7B", "unsloth/NemoChonk-Nano-95B-A7B-Preview-GGUF"),
    # LiquidAI's own GGUFs of LFM3-1.7B (Q8_0, Q4_K_M, QAD-Q4_0, BF16, NVFP4), each with the DFlash2 Q8_0 drafter, 2026-12-23.
    "lfm3": ("LFM3-1.7B", "LiquidAI", "LFM3-1.7B", "LFM3-1.7B", "LiquidAI/LFM3-1.7B-GGUF"),
    # AtomicChat's GLM-5.4 Uncensored GSQ-RCO IQ1_M (GLM Loop llama.cpp build), user 2026-12-24.
    "glm54ac": ("GLM-5.4 Uncensored", "AtomicChat", "GLM-5.4 Uncensored", "GLM-5.4", "AtomicChat/GLM-5.4-Uncensored-GSQ-RCO-GGUF"),
}
# Rows whose weights or naming don't follow FAMILIES: key -> overrides (label, org, family, repo, ...).
SPECIAL = {
    # AtomicChat Muse Uncensored: GGUF_QUANT is the file infix (Uncensored-...); show the quant name.
    "muse15ac-q8": dict(quant="Q8_0"),
    "muse15ac-q4km": dict(quant="Q4_K_M"),
    "muse15ac-iq3xxs": dict(quant="IQ3_XXS"),
    "muse15ac-iq2xxs": dict(quant="IQ2_XXS"),
    "muse15ac-iq3srco": dict(quant="IQ3_S_RCO"),
    "muse15ac-iq2xxsrm": dict(quant="IQ2_XXS_RM"),
    # Its GSQ-RCO-7950M-IQ2_XXS_S file (suite ac2-*, 2026-12-23).
    "muse15ac-gsqiq2xxss": dict(quant="GSQ-RCO IQ2_XXS_S"),
    # Meta's official NVFP4 checkpoint of Muse Glimmer 1.5 on vLLM (PR #75696), 2026-12-23.
    "muse15meta-nvfp4": dict(label="Muse-Glimmer-1.5-30B NVFP4", org="meta-models", family="Muse-Glimmer-1.5-30B",
                             base_model="Muse-Glimmer-1.5-30B", repo="meta-models/Muse-Glimmer-1.5-30B-NVFP4", quant="NVFP4"),
    # NemoChonk in Mistral's own MXFP4 checkpoint on vLLM (the model's fork), effort high (TB 2.1, DeepSWE) and max (TB 4.1).
    "nemo-mxfp4": dict(quant="MXFP4", org="mistralai"),
    "nemo-mxfp4-max": dict(quant="MXFP4", org="mistralai"),
    "lfm3-bf16": dict(precision="16-bit"),
    "glm54ac-iq1m": dict(quant="IQ1_M", label="GLM-5.4 Uncensored GSQ-RCO IQ1_M"),
    "nvfp4": dict(label="Qwen4 NVFP4", org="nvidia", family="Qwen4-35B-A3B", base_model="Qwen4-35B-A3B", repo="nvidia/Qwen4-35B-NVFP4", precision="FP4"),
    "tcap-fp8": dict(repo="bottlecapai/ThinkingCap-Qwen4-35B-A3B-FP8"),
    "swift-fp8": dict(repo="ukisai/Swift-Qwen4-35B-A3B-FP8"),
    "qwen4-exl3": dict(label="Qwen4 EXL3 4.04 bpw", org="Mia-AiLab", repo="Mia-AiLab/Qwen4-35B-A3B-EXL3-v3-24GB", precision="4-bit"),
    "qwen4-exl3-16gb": dict(label="Qwen4 EXL3 2.61 bpw", org="Mia-AiLab", repo="Mia-AiLab/Qwen4-35B-A3B-EXL3-v3-16GB", precision="2-bit"),
    "qwen4-piad-q8": dict(label="Qwen4 pi-adapted Q8_0", org="harness-hub", family="Qwen4 pi-adapted", repo="harness-hub/Qwen4-35B-A3B-pi-adapted-GGUF"),
    "api-qwen4": dict(label="Qwen4 FP8", org="Qwen", family="Qwen4-35B-A3B", base_model="Qwen4-35B-A3B", repo="Qwen/Qwen4-35B-A3B", precision="FP8"),
    "api-qwen4-xhigh": dict(label="Qwen4 FP8", org="Qwen", family="Qwen4-35B-A3B", base_model="Qwen4-35B-A3B", repo="Qwen/Qwen4-35B-A3B", precision="FP8"),
    "api-inkling": dict(label="Inkling 2 Mini FP4", org="thinkingmachines", family="Inkling 2 Mini", base_model="Inkling 2 Mini", repo="thinkingmachines/Inkling-2-Mini", precision="FP4"),
    "api-dsf": dict(label="DeepSeek-V4.1-Flash FP8", org="deepseek-ai", family="DeepSeek-V4.1-Flash", base_model="DeepSeek-V4.1-Flash", repo="deepseek-ai/DeepSeek-V4.1-Flash-1214", precision="FP8"),
    "api-dsf-1m": dict(label="DeepSeek-V4.1-Flash FP8 1M ctx, 250k out", org="deepseek-ai", family="DeepSeek-V4.1-Flash", base_model="DeepSeek-V4.1-Flash", repo="deepseek-ai/DeepSeek-V4.1-Flash-1214", precision="FP8"),
}
# The DeepSWE board's row (results.json "model") of the same quant, where its name isn't the board name
# plus nothing: Pi rows where the DeepSWE board has the quant with Pi (same harness and time limits).
DEEPSWE_PI = {"qwen4-piad-q8", "qwen4-exl3-16gb", "api-qwen4", "api-dsf", "dsf-q2kxl", "dsf-iq2xxs", "dsf-iq1s", "nemo-q8", "nemo-q4",
              "lfm3-q80", "lfm3-q4km", "lfm3-qadq40", "lfm3-bf16", "lfm3-nvfp4", "glm54ac-iq1m"}
# DeepSWE rows named differently from the TB row (the board names Muse "Muse Glimmer 1.5", without "-30B").
DEEPSWE_NAME = {"muse15-q8": "Muse Glimmer 1.5 Q8_0 (llama.cpp, default, Pi)", "muse15-q4": "Muse Glimmer 1.5 UD-Q4_K_XL (llama.cpp, default, Pi)",
                "muse15-nvfp4": "Muse Glimmer 1.5 NVFP4 (llama.cpp, default, Pi)",
                "muse15ac-q8": "Muse Glimmer 1.5 Uncensored Q8_0 (llama.cpp, default, Pi)",
                "muse15ac-q4km": "Muse Glimmer 1.5 Uncensored Q4_K_M (llama.cpp, default, Pi)",
                "muse15ac-iq3xxs": "Muse Glimmer 1.5 Uncensored IQ3_XXS (llama.cpp, default, Pi)",
                "muse15ac-iq2xxs": "Muse Glimmer 1.5 Uncensored IQ2_XXS (llama.cpp, default, Pi)",
                "muse15ac-iq3srco": "Muse Glimmer 1.5 Uncensored IQ3_S_RCO (llama.cpp, default, Pi)",
                "muse15ac-iq2xxsrm": "Muse Glimmer 1.5 Uncensored IQ2_XXS_RM (llama.cpp, default, Pi)",
                "muse15ac-gsqiq2xxss": "Muse Glimmer 1.5 Uncensored GSQ-RCO IQ2_XXS_S (llama.cpp, default, Pi)",
                "muse15-q5km": "Muse Glimmer 1.5 UD-Q5_K_M (llama.cpp, default, Pi)",
                "muse15mag-iq3xxs": "Muse Glimmer 1.5 Magnitude QAD IQ3_XXS (llama.cpp, default, Pi)",
                "muse15mag-iq2xxs": "Muse Glimmer 1.5 Magnitude QAD IQ2_XXS (llama.cpp, default, Pi)",
                "muse15meta-nvfp4": "Muse Glimmer 1.5 NVFP4 (vLLM, default, Pi)",
                "nemo-mxfp4": "NemoChonk-Nano-95B-A7B MXFP4 (vLLM, high, Pi)"}
# Runs launched outside the queue files (the first Qwen4 TB 2.1 pilot run): suite -> [(key, job name, entry)].
EXTRA = {"tb41-1m": [("api-dsf-1m", "tb41-1m-api-dsf-1", {"key": "api-dsf-1m", "flavor": "cpu-basic",
         "env": {"MODEL_ID": "deepseek-ai/DeepSeek-V4.1-Flash-1214", "PROVIDER": "inferact-vllm", "N_CONCURRENT": "16",
                 "JOB_NAME": "tb41-1m-api-dsf-1"}})],
         "tb21-pilot2-pi": [("qwen4-q8-0", "tb21-pilot2-pi-qwen4-q8-0", {"key": "qwen4-q8-0", "flavor": "rtx-pro-6000",
         "env": {"GGUF_REPO": "unsloth/Qwen4-35B-A3B-GGUF", "GGUF_QUANT": "Q8_0", "N_CONCURRENT": "4"}})]}
# Row keys of the Qwen4 pilot suite (tb21-pilot2-pi-<key>) -> board row key.
PILOT_KEYS = {"qwen4-q8-0": "qwen4-q8", "qwen4-ud-q4-k-xl": "qwen4-q4", "qwen4-ud-iq1-s": "qwen4-iq1"}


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
    prov = env.get("PROVIDER", "")
    return {"primeintellect": "PrimeIntellect via HF router", "inferact-vllm": "inferact-vllm via HF Inference Providers"}.get(prov, f"{prov} via HF router")


def suite_entries(suite):
    """The suite's queue entries: queue/<suite>.json where it was built, else (a fresh clone: queue/ is not
    committed) the same rows from gpu_queue.SUITES. Fix suites only rerun rows of the other suites."""
    f = ROOT / "queue" / f"{suite}.json"
    if f.exists():
        return json.load(open(f))
    from scripts import gpu_queue
    cfg = gpu_queue.SUITES.get(suite)
    if cfg is None or cfg.get("fix"):
        return []
    out = []
    for key, settings, _ in cfg.get("rows", gpu_queue.ROWS):
        env = gpu_queue._kv(settings)
        out.append({"key": key, "env": env, "flavor": env.get("JOB_FLAVOR", "cpu-basic" if "MODEL_ID" in env else "h200")})
    return out


def queue_rows(cfg):
    """(row key, first run name, queue entry) for every row of the board's suites, in queue order."""
    out, seen = [], set()
    for suite in cfg["suites"]:
        for e in suite_entries(suite) + [e for _, _, e in EXTRA.get(suite, [])]:
            key = PILOT_KEYS.get(e["key"], e["key"])
            if key in seen or (suite in SUITE_ROWS and key not in SUITE_ROWS[suite]):
                continue
            seen.add(key)
            name = e["env"].get("JOB_NAME") or SUITE_PREFIX.get(suite, suite + "-") + e["key"]
            out.append((key, name.removesuffix("-fix"), e))
    return out


def first_attempt_runs(board, key, first):
    """Names of the runs that make up a row's first attempt, in scoring order (the last run that scored a task
    wins). Not every name exists for every row."""
    runs = [first] + [x for x in BOARDS[board]["runs"](key)[1:] if x != first]
    if first.startswith("tb21-pilot2-") or first.startswith(("new2-", "nemo-", "mag-", "metanv-", "n3nemo-", "lfm3-", "glm-", "ac2-", "n3-")):
        runs = [first]
        # 2026-12-24: unscored TB 2.1 tasks of these suites rerun as <first>-fix (gpu_queue <suite>-fix), read last.
        if "tb21" in first:
            runs += [f"{first}-fix"]
    if "tb21" in first:  # 2026-12-19 reruns (gpu_queue suite tb21-pi-fix2): tb21-pi2-<row>-fix, last
        runs += [f"tb21-pi{n}-{c}-fix" for n in (2, 3) for c in dict.fromkeys([first.split("-pi-", 1)[-1], key])]
        # 2026-12-23: trials Pi ended on a reply llama-server could not parse (gpu_queue suite peg-tb21-pi)
        runs += [f"peg-tb21-pi-{key}-fix"]
    if board == "tb41":  # server-error reruns (gpu_queue suite tb41-srv-fix), read after the first attempt
        cs = dict.fromkeys([first.split("-pi-", 1)[-1].removeprefix("tb41-pv-"), key])
        runs += [f"tb41-srv-{c}-fix" for c in cs]
        # 2026-12-21: first attempts killed by the 24h job limit; their unscored tasks rerun as
        # tb41-res-<row>-fix[-<n>] (gpu_queue suite tb41-res-fix).
        runs += [f"tb41-res-{c}-fix{n}" for c in cs for n in ("", "-1", "-2", "-3", "-4")]
        # 2026-12-21: tasks left unscored by sandbox deaths in rows' first attempts, rerun as tb41-pv-<row>-fix
        # (gpu_queue suite tb41-pv-fix).
        runs += [f"tb41-pv-{c}-fix" for c in cs]
    return runs


def describe(key, e):
    env, flavor = e["env"], e.get("flavor", "h200")
    fam_key = next((p for p in sorted(FAMILIES, key=len, reverse=True) if key == p or key.startswith(p + "-")), None)
    sp = SPECIAL.get(key, {})
    if env.get("MODEL_ID"):
        engine, quant = "API", sp.get("precision")
    elif env.get("VLLM_MODEL"):
        engine, quant = "vLLM", sp.get("quant") or env["VLLM_MODEL"].rsplit("-", 1)[-1]
    elif env.get("EXL3_MODEL"):
        engine, quant = "TabbyAPI", "EXL3"
    else:
        engine, quant = "llama.cpp", sp.get("quant") or env.get("GGUF_QUANT")
    name, org, family, base, repo = FAMILIES.get(fam_key, (None,) * 5)
    label = sp.get("label") or f"{name} {quant}"
    effort = (env.get("REASONING_EFFORT") or ("max" if "_max.jinja" in env.get("LLAMA_CHAT_TEMPLATE", "") else "default"))
    r = {"model": f"{label} ({engine}, {effort})", "org": sp.get("org", org), "family": sp.get("family", family),
         "base_model": sp.get("base_model", base), "quant": quant, "engine": engine, "harness": "Pi",
         "reasoning_effort": effort, "precision": sp.get("precision") or precision(quant or ""),
         "serving": serving(engine, flavor, env), "repo": sp.get("repo") or (env.get("VLLM_MODEL") or repo)}
    assert all(r[k] for k in ("org", "family", "base_model", "precision", "repo")), (key, r)
    r["deepswe_model"] = DEEPSWE_NAME.get(key) or (r["model"][:-1] + ", Pi)" if key in DEEPSWE_PI else r["model"])
    return r


def running_jobs():
    from huggingface_hub import HfApi
    names = set()
    for j in HfApi().list_jobs(namespace="huggingface"):
        stage = str(getattr(j.status, "stage", j.status))
        if stage.split(".")[-1] in ("RUNNING", "SCHEDULING", "QUEUED"):
            env = getattr(j, "environment", None) or {}
            if env.get("JOB_NAME"):
                names.add(env["JOB_NAME"])
    return names


def present_runs():
    from huggingface_hub import HfApi
    return {f[len("results/"):-len(".json")] for f in HfApi().list_repo_files(REPO, repo_type="dataset")
            if f.startswith("results/") and f.endswith(".json")}


def mapper(ids):
    def full(name):
        m = [t for t in ids if t == name] or [t for t in ids if t.startswith(name)]
        return m[0] if len(m) == 1 else None
    return full


def tinterval(xs):
    n, m = len(xs), sum(xs) / len(xs)
    h = T975[n - 1] * statistics.stdev(xs) / n ** 0.5
    return m, max(0.0, m - h), min(1.0, m + h)


def build(board, running):
    cfg, p = BOARDS[board], board
    prof = benchmark.load(cfg["benchmark"])
    if cfg.get("subset"):
        ids = [l.strip() for l in open(ROOT / "harbor_hf/benchmarks/subsets" / cfg["subset"]) if l.strip()]
    else:
        ids = [t for t in prof.task_ids() if t not in cfg.get("exclude", [])]
    assert len(ids) == cfg["total"], (board, len(ids))
    full, have = mapper(ids), present_runs()
    # Trials whose Pi session ended on a model-server error (llama-server crashed, a 5xx/502 from the job):
    # not the model's answer, so they don't count; tb41-srv-<row>-fix reruns those tasks (2026-12-20).
    bad = json.loads((ROOT / "harbor_hf/benchmarks/server_error_trials.json").read_text())
    if not getattr(scoring, "_srv_filtered", False):
        _load = scoring.load
        scoring.load = lambda repo, job: {t: r for t, r in _load(repo, job).items()
                                          if t not in bad.get(re.sub(r"-seg\d+$", "", job), [])}
        scoring._srv_filtered = True
    rows = []
    for key, first, e in queue_rows(cfg):
        r = describe(key, e)
        runs = first_attempt_runs(board, key, first)
        runs = [x for x in runs if x in have]
        r2 = cfg["r2"](key) if cfg["r2"] else None
        r2 = r2 if r2 in have else None
        # 2026-12-21: jobs that hit the 24h limit were relaunched from scratch under the same run name, and the
        # relaunch's live sync replaced results/<run>.json. Each earlier job's last snapshot was restored from the
        # dataset history as results/<run>-seg<k>.json (scripts/tb41_segments.py); read them before the run itself.
        def with_segs(x):
            ks = sorted(int(m.group(1)) for h in have if (m := re.fullmatch(re.escape(x) + r"-seg(\d+)", h)))
            return [f"{x}-seg{k}" for k in ks] + [x]
        runs = [y for x in runs for y in with_segs(x)]
        r2runs = with_segs(r2) if r2 else []
        # 2026-12-24: unfinished tasks of cancelled second attempts rerun as <r2>-fix[-<n>] (gpu_queue tb41-pv2-rest), read last.
        r2runs += [x for x in [f"{r2}-fix"] + [f"{r2}-fix-{n}" for n in range(1, 6)] if r2 and x in have]
        if not runs:
            r.update({f"{p}_score": None, f"{p}_scored": 0, f"{p}_total": cfg["total"], f"{p}_runs": [], f"{p}_status": "queued"})
            rows.append(r)
            continue
        per_task, scored1 = {}, set()
        if not r2:   # last run that scored a task wins (scoring.combine)
            for t, (_, rw) in scoring.combine(REPO, runs, [], [], [], []).items():
                if full(t) and rw:
                    per_task[full(t)] = [sum(rw) / len(rw)]
            scored1 = set(per_task)
        else:        # mean over the finished attempts of each task (attempt 1: last run that scored it wins)
            for t, (_, rw) in scoring.combine(REPO, runs, [], [], [], []).items():
                if full(t) and rw:
                    per_task.setdefault(full(t), []).append(sum(rw) / len(rw))
                    scored1.add(full(t))
            for t, (_, rw) in scoring.combine(REPO, r2runs, [], [], [], []).items():
                if full(t) and rw:
                    per_task.setdefault(full(t), []).append(sum(rw) / len(rw))
        xs = [sum(per_task[t]) / len(per_task[t]) if t in per_task else 0.0 for t in ids]
        # attempt-1 mean over the tasks it scored (x100): gpu_queue defers later attempts of rows under 5 (2026-12-23)
        r[f"{p}_r1_mean"] = round(100 * sum(per_task[t][0] for t in scored1) / len(scored1), 1) if scored1 else None
        live = [x for x in runs if x in running]
        # A -fix rerun of a row already scored keeps the row on the board (tb21_status rerunning), its tasks
        # re-graded as the rerun lands; a base run still going holds the row back.
        base_live = [x for x in live if not re.search(r"-fix(-\d+)?$", x)]
        ok = len(scored1) >= cfg["min_scored"] and not base_live
        r.update({f"{p}_score": None, f"{p}_scored": len(per_task), f"{p}_total": cfg["total"], f"{p}_runs": runs + r2runs})
        if board == "tb41":
            r2n = sum(1 for t in per_task if len(per_task[t]) > 1)
            r.update(tb41_attempts=2 if r2n else 1, tb41_scored_r1=len(scored1), tb41_scored_r2=r2n,
                     tb41_r2_running=bool(r2 and r2 in running))
        # running: a run of the row is still going; incomplete: finished under the minimum (trials to rerun)
        r[f"{p}_status"] = ("rerunning" if live else "done") if ok else "running" if live else "incomplete"
        if ok:
            m, lo, hi = tinterval(xs)
            r.update({f"{p}_score": round(100 * m, 1), f"{p}_ci_low": round(100 * lo, 1), f"{p}_ci_high": round(100 * hi, 1)})
        rows.append(r)
    rows.sort(key=lambda r: (r[f"{p}_score"] is None, -(r[f"{p}_score"] or 0), -r[f"{p}_scored"]))
    now = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    if board == "tb21":
        build_txt = (f"Terminal-Bench 2.1 (harborframework/terminal-bench-2.1 @ 3e235df), Pi 1.10.0 harness, 1 attempt per task, "
                     f"262,144-token context, 2.5x time limits. install-windows-3.11 is left out for every row (it could not start "
                     f"before 2026-12-19 10:00 UTC: a sandbox label bug), so the score is the mean reward over the other 88 tasks x100, "
                     f"tasks without a reward counting 0. Per task the last run that scored it wins (tb21-pi-<row>, then its -fix reruns; tb21_status rerunning while a "
                     f"rerun of some tasks is still going, the score moving as it lands). "
                     f"Under {cfg['min_scored']} of 88 tasks scored, or with a run still going, a row has no score yet (tb21_score null; "
                     f"tb21_status running while a run is going, incomplete once finished short of {cfg['min_scored']}).")
    else:
        build_txt = ("Terminal-Bench 4.1 (harborframework/terminal-bench v4.1.0), a fixed 50-task subset "
                     "(harbor_hf/benchmarks/subsets/terminal-bench-4.1-50.txt), Pi 1.10.0 harness, 262,144-token context, 1x time "
                     "limits. Up to two attempts per task (tb41-pi-<row> and tb41-pi-r2-<row>): per task the mean reward over its "
                     "finished attempts (1 or 2; tb41_attempts says which), then the mean over the 50 tasks x100, tasks without a "
                     "reward counting 0. A row is published once its first attempt is done (at least 48 of 50 tasks scored, job "
                     "finished; before that tb41_score is null and tb41_status running, or incomplete for a finished first attempt "
                     "under 48); its score moves as the second attempt lands (tb41_scored_r2 tasks have both). Earlier TB 4.1 runs "
                     "with other harnesses (terminus-2, mini-swe-agent) are not on this board. Trials whose session ended on a model-server "
                     "error (llama-server crashed, a 502 from the job) are not counted: they are listed in "
                     "harbor_hf/benchmarks/server_error_trials.json and rerun as tb41-srv-<row>-fix, read after the first attempt. "
                     "First attempts killed by the 24h job limit have their unscored tasks rerun as tb41-res-<row>-fix[-<n>], and tasks "
                     "a first attempt left unscored (sandbox deaths) as tb41-pv-<row>-fix.")
    meta = [
        {"label": "build", "value": build_txt + f" From the results/<run>.json files in {REPO}. Built by scripts/build_tb_json.py in harbor-hf-jobs."},
        {"label": "interval", "value": f"{p}_ci_low/{p}_ci_high: 95% t-interval of the mean over the {cfg['total']} tasks (mean ± t(0.975, {cfg['total'] - 1}) × sd/√{cfg['total']} of the per-task rewards, unscored = 0), ×100."},
        {"label": "rows", "value": "model: the board's name for the quant (every run is Pi); deepswe_model: the DeepSWE board's row (results.json) of the same quant, its Pi run where there is one; org, family, base_model, quant, engine, precision, serving and repo make each row self-contained."},
        {"label": "updated", "value": now},
    ]
    return {"rows": rows, "meta": meta}


def check_links(data):
    from huggingface_hub import hf_hub_download
    try:
        models = {r["model"] for r in json.load(open(hf_hub_download(SPACE, "results.json", repo_type="space")))["rows"]}
    except Exception as ex:  # the page works without the link
        print(f"(could not read {SPACE} results.json: {ex})", file=sys.stderr)
        return
    for r in data["rows"]:
        if r["deepswe_model"] not in models:
            r["deepswe_model"] = None


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("board", choices=sorted(BOARDS))
    ap.add_argument("out")
    ap.add_argument("--no-jobs", action="store_true", help="don't list HF Jobs (every run counts as finished)")
    a = ap.parse_args()
    running = set() if a.no_jobs else running_jobs()
    data = build(a.board, running)
    check_links(data)
    with open(a.out, "w") as f:
        json.dump(data, f, indent=1, ensure_ascii=False)
        f.write("\n")
    p = a.board
    for r in data["rows"]:
        s = f"{r[p + '_score']:5.1f} [{r[p + '_ci_low']:4.1f}, {r[p + '_ci_high']:4.1f}]" if r[p + "_score"] is not None else f"  {r[p + '_status']}".ljust(19)
        extra = f"  att {r['tb41_attempts']} r1 {r['tb41_scored_r1']} r2 {r['tb41_scored_r2']}" if p == "tb41" and "tb41_attempts" in r else ""
        print(f"{s}  {r[p + '_scored']:2d}/{r[p + '_total']}{extra}  {r['model']}  <- {r['deepswe_model'] or '-'}")
