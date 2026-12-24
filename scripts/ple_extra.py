#!/usr/bin/env python3
"""PLE + Pi for the Local LLM Leaderboard rows not covered by scripts/ple_quants.sh (PLAN.md step 1):
NVFP4, the API reference rows and the three DeepSeek-V4.1-Flash GGUFs. Serving settings follow
their DeepSWE runs (scripts/queue_suites.py ROWS).

Each row is split into `parts` jobs (one GPU job each; API rows run on cpu-basic). One pass
launches every not-yet-launched part that fits under both caps in AGENTS.md (H200 <= 50,
RTX PRO 6000 <= 15), counting every RUNNING/SCHEDULING job in the namespace (all sessions).
Launched parts are appended to STATE (key job_id).

  STATE=done.txt HF_BILL_TO=huggingface HF_JOBS_NAMESPACE=huggingface \
    TRACES_REPO=OpenEvals/ple-harbor-traces python3 scripts/ple_extra.py [--dry-run] [KEY ...]

Score a split row with `python -m harbor_hf.scoring --benchmark ple <job names of its parts>`.
"""
import json
import os
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CAPS = {"h200": 50, "rtx-pro-6000": 15}
TASKS = ("backfeed-energization-reply,cooling-water-flush-plan,data-center-site-model,data-hall-device-takeoff,"
         "data-hall-mep-routing,data-hall-mep-routing-offset,division-26-specifications,emergency-spillway-check,"
         "engineers-estimate-check,eor-review-corrections,fill-compaction-acceptance,fire-solve-convergence,"
         "fire-test-validation-memo,footing-settlement-verification,foundation-strategy,frame-extension-method,"
         "heat-rejection-life-cycle-cost,landscape-sheet-revision,les-mesh-resolution,lv-cable-sizing,"
         "mv-conveyance-study,permission-to-operate-memo,pre-application-capacity-response,roof-deck-design,"
         "seismic-diaphragm-shear,shoring-design-verification,solar-supplemental-review,"
         "solar-witness-test-package,wind-diaphragm-shear").split(",")
BASE = dict(BENCHMARK="ple", AGENT="pi", N_ATTEMPTS="1", TIMEOUT_MULTIPLIER="2.0", JOB_TIMEOUT="24h")
DSF = dict(GGUF_REPO="unsloth/DeepSeek-V4.1-Flash-1214-GGUF", INTERLEAVED_THINKING="false",
           LLAMA_ARGS="--override-tensor per_layer_token_embd.weight=CPU",
           LLAMA_SAMPLING="--temp 1.0 --top-p 1.0 --top-k 0 --min-p 0.0", N_CONCURRENT="4")
# key, settings, parts. Launch order (a row waiting for its flavor doesn't block another flavor): API rows (no GPU), NVFP4, then the DeepSeek GGUFs (slow:
# 8 parts of ~4 tasks so each job is one round of its 4 llama.cpp slots inside JOB_TIMEOUT).
ROWS = [
    ("api-qwen4", dict(MODEL_ID="Qwen/Qwen4-35B-A3B", PROVIDER="primeintellect", N_CONCURRENT="16"), 1),
    ("api-qwen4-xhigh", dict(MODEL_ID="Qwen/Qwen4-35B-A3B", PROVIDER="primeintellect", REASONING_EFFORT="xhigh",
                             INTERLEAVED_THINKING="true", N_CONCURRENT="16"), 1),
    ("api-inkling", dict(MODEL_ID="thinkingmachines/Inkling-2-Mini", PROVIDER="primeintellect", N_CONCURRENT="16"), 1),
    ("api-dsf", dict(MODEL_ID="deepseek-ai/DeepSeek-V4.1-Flash-1214", PROVIDER="inferact-vllm", N_CONCURRENT="16"), 1),
    ("nvfp4", dict(VLLM_MODEL="nvidia/Qwen4-35B-NVFP4", INTERLEAVED_THINKING="false", N_CONCURRENT="8",
                   JOB_FLAVOR="rtx-pro-6000"), 2),
    ("dsf-iq1s", dict(DSF, GGUF_QUANT="UD-IQ1_S", JOB_FLAVOR="rtx-pro-6000x2"), 8),
    ("dsf-q2kxl", dict(DSF, GGUF_QUANT="UD-Q2_K_XL", JOB_FLAVOR="h200x2"), 8),
    ("dsf-iq2xxs", dict(DSF, GGUF_QUANT="UD-IQ2_XXS", JOB_FLAVOR="h200x2"), 8),
    # Added 2026-12-18, lower priority than the full DeepSWE evals: launched only for flavors named in
    # LOWPRI_OK (e.g. "h200,rtx-pro-6000"; else read from lowpri_ok.txt next to STATE), set once the DeepSWE queue has nothing waiting on that flavor.
    ("pi-adapted-q8", dict(GGUF_REPO="harness-hub/Qwen4-35B-A3B-pi-adapted-GGUF", GGUF_QUANT="Q8_0",
                           N_CONCURRENT="4", JOB_FLAVOR="h200", LOWPRI="1"), 2),
    ("qwen4-exl3-16gb", dict(EXL3_MODEL="Mia-AiLab/Qwen4-35B-A3B-EXL3-v3-16GB", N_CONCURRENT="4",
                             JOB_FLAVOR="rtx-pro-6000", LOWPRI="1"), 2),
]


def gpus(flavor):
    m = re.match(r"(h200|rtx-pro-6000)(?:x(\d+))?$", str(flavor or ""))
    return (m.group(1), int(m.group(2) or 1)) if m else (None, 0)


def used():
    out = subprocess.run(["hf", "jobs", "ps", "--namespace", os.environ["HF_JOBS_NAMESPACE"], "--limit", "0",
                          "--format", "json"], capture_output=True, text=True, check=True).stdout
    c = dict.fromkeys(CAPS, 0)
    for j in json.loads(out):
        kind, n = gpus(j.get("flavor"))
        if kind and str(j.get("status")).upper() in ("RUNNING", "SCHEDULING"):
            c[kind] += n
    return c


def main():
    dry = "--dry-run" in sys.argv
    only = [a for a in sys.argv[1:] if not a.startswith("--")]
    for k in ("HF_BILL_TO", "HF_JOBS_NAMESPACE", "TRACES_REPO", "STATE"):
        if not os.environ.get(k):
            sys.exit(f"{k} not set")
    if not os.environ["TRACES_REPO"].startswith("OpenEvals/"):
        sys.exit("TRACES_REPO must be in OpenEvals/")
    state = Path(os.environ["STATE"])
    done = {l.split()[0] for l in state.read_text().splitlines() if l.strip()} if state.exists() else set()
    okf = state.with_name("lowpri_ok.txt")
    lowpri_ok = os.environ.get("LOWPRI_OK") or (okf.read_text().strip() if okf.exists() else "")
    c = used()
    for key, settings, parts in ROWS:
        if only and key not in only:
            continue
        for i in range(parts):
            pk = key + (f"-{i + 1}" if parts > 1 else "")
            if pk in done:
                continue
            kind, n = gpus(settings.get("JOB_FLAVOR"))
            if settings.get("LOWPRI") and kind not in lowpri_ok.split(","):
                print(f"EXTRA wait {pk}: low priority, {kind} not in LOWPRI_OK")
                break
            if kind and c[kind] + n > CAPS[kind]:
                print(f"EXTRA wait {pk}: {kind} {c[kind]}/{CAPS[kind]} in use, needs {n}")
                break  # this row's later parts wait; other rows (another flavor) may still fit
            tasks = TASKS[i::parts]
            env = dict(os.environ, **BASE, **{k: v for k, v in settings.items() if k != "LOWPRI"},
                       TASKS=",".join(tasks))
            print(f"EXTRA launch {pk} ({len(tasks)} tasks, {settings.get('JOB_FLAVOR', 'cpu-basic')})")
            if dry:
                continue
            r = subprocess.run(["bash", "scripts/launch_job.sh"], cwd=ROOT, env=env, capture_output=True, text=True)
            m = re.search(r"huggingface/([0-9a-f]{24})", r.stdout + r.stderr)
            if not m:
                print(f"EXTRA failed {pk}:\n{(r.stdout + r.stderr)[-1500:]}")
                return
            with state.open("a") as f:
                f.write(f"{pk} {m.group(1)}\n")
            print(f"EXTRA launched {pk} huggingface/{m.group(1)}")
            if kind:
                c[kind] += n


if __name__ == "__main__":
    main()
