#!/usr/bin/env python3
"""Keep the GPU budget busy: launch queued leaderboard runs as H200 / RTX PRO 6000 GPUs free up.

The budget (AGENTS.md) is at most 50 H200 and 15 RTX PRO 6000 GPUs across every running and
scheduling job in the huggingface namespace, whichever session launched them. Every CYCLE seconds
the controller counts GPUs (not jobs) and launches the next queued runs that fit under both caps.
PLAN.md lists what is queued and why.

  scripts/gpu_queue.py build SUITE [ROW ...]  # write queue/<suite>.json: one launch spec per job,
                                              # captured from scripts/launch_job.sh (nothing runs)
  scripts/gpu_queue.py list SUITE             # rows of a suite
  scripts/gpu_queue.py status SUITE...        # launched / pending per queued job
  scripts/gpu_queue.py run SUITE...           # controller loop (DRY_RUN=1: print, launch nothing)
  scripts/gpu_queue.py submit SUITE...        # run the controller itself as a CPU job (72h)

A spec is the exact `hf jobs run` that scripts/launch_job.sh would make (image, command, env,
flavor, labels, exposed port), captured with a stand-in `hf` on PATH, so a queued run is launched
just as by hand, from the committed GIT_REF. Each job carries the label queue=<suite>__<key>; the
controller launches a key again only if its last job ended in ERROR or was cancelled (at most MAX_TRIES
times); before each GPU launch it counts the namespace's GPUs again.
Secrets: only HF_TOKEN goes to the launched jobs (DeepSWE and Terminal-Bench need no other).

Suites:
  deepswe40-pi   DeepSWE, 40-task subset (harbor_hf/benchmarks/subsets/deep-swe-40.txt), Pi,
                 1 attempt, same serving as each row's DeepSWE (terminus-2) run on the leaderboard
  tb41-pi        Terminal-Bench 4.1, 50 HF-runnable tasks (subsets/terminal-bench-4.1-50.txt), Pi (removed from the queue
                 2026-12-18 in favour of TB 2.1; back as non-priority backfill from 2026-12-19)
  tb21-pilot2-pi TB 2.1 pilot: Qwen4 UD-Q4_K_XL and UD-IQ1_S on all 89 tasks, Pi, priority
  ctx-ab-pi2     Pi context-window A/B on Terminal-Bench 4.1: Qwen4 Q8_0 xhigh at 262k vs 1M (cancelled 2026-12-18)
  tb21-pi        TB 2.1 with Pi, all 89 tasks, every leaderboard row except the pilot quants; priority
  deepswe-t2-new DeepSWE all 113 tasks with terminus-2 for the two new models; priority
  deepswe-pi-full  every other row on the rest of the 113 DeepSWE tasks (ROW_TASKS), Pi; new models on all 113
  deepswe-rest-pi  the other 73 DeepSWE tasks (subsets/deep-swe-rest-73.txt), Pi, DeepSeek quants only;
                 priority over the other suites
"""

from __future__ import annotations

import base64
import json
import os
import re
import subprocess
import sys
import tempfile
import time
import zlib
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
QUEUE_DIR = ROOT / "queue"
SUBSETS = ROOT / "harbor_hf" / "benchmarks" / "subsets"
NS = "huggingface"
CAPS = {"h200": int(os.environ.get("H200_CAP", 50)), "rtx-pro-6000": int(os.environ.get("RTX_CAP", 15))}
CYCLE = int(os.environ.get("CYCLE", 180))
MAX_TRIES = int(os.environ.get("MAX_TRIES", 3))
MARGIN = int(os.environ.get("MARGIN", 2))  # GPUs under a cap below which a launch counts the namespace again

GSQ = "GGUF_REPO=ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF GGUF_NGRAM=ngram/Qwen4-35B-A3B-ngram-BF16.gguf"
INK = "GGUF_REPO=unsloth/Inkling-2-Mini-GGUF GGUF_SUBDIR=Mainline_Support"
INK_SAMPLING = "--temp 1.0 --top-p 1.0 --top-k 0 --min-p 0"
DSF = ("GGUF_REPO=unsloth/DeepSeek-V4.1-Flash-1214-GGUF INTERLEAVED_THINKING=false "
       "LLAMA_ARGS=--override-tensor|per_layer_token_embd.weight=CPU")
DSF_SAMPLING = "--temp 1.0 --top-p 1.0 --top-k 0 --min-p 0.0"
MUSE = "GGUF_REPO=unsloth/Muse-Glimmer-1.5-30B-GGUF"
MUSE_SAMPLING = "--temp 1.0 --top-p 0.95"
# NemoChonk needs a newer llama.cpp than the image (b13119: "unknown model architecture: 'nemochonk'"):
# llama.cpp master 28c8a81 built for sm80/90/120, and a chat template that accepts tool results (the
# AtomicChat GGUF's own returned HTTP 400 on them); reasoning effort defaults to high, as in the model card.
NEMO = ("GGUF_REPO=unsloth/NemoChonk-Nano-95B-A7B-Preview-GGUF LLAMA_BUILD_REPO=OpenEvals/llama-cpp-nemochonk-build "
        "LLAMA_BUILD_FILE=llama-server-nemochonk-sm80-90-120.tgz LLAMA_CHAT_TEMPLATE=harbor_hf/templates/nemochonk_tools.jinja")
NEMO_SAMPLING = "--temp 1.0 --top-p 1.0 --min-p 0.005"

# key | settings (space-separated KEY=VALUE; "|" in a value stands for a space) | parts.
# The leaderboard's rows (OpenEvals/local-llm-leaderboard, DeepSWE pass rate in the comment), in
# leaderboard order, with the serving of their DeepSWE runs (as scripts/ple_quants.sh).
# parts: jobs the tasks are split over (one GPU job each); API rows run on cpu-basic.
ROWS: list[tuple[str, str, int]] = [
    ("q38fn-q4", "GGUF_REPO=unsloth/Qwen3.8-Flash-Next-GGUF GGUF_QUANT=UD-Q4_K_XL INTERLEAVED_THINKING=true N_CONCURRENT=4 JOB_FLAVOR=h200", 1),  # 60.2
    ("q38fn-iq1", "GGUF_REPO=unsloth/Qwen3.8-Flash-Next-GGUF GGUF_QUANT=UD-IQ1_S INTERLEAVED_THINKING=true N_CONCURRENT=4 JOB_FLAVOR=h200", 1),   # 60.2
    ("tcap-q8", "GGUF_REPO=bottlecapai/ThinkingCap-Qwen4-35B-A3B-GGUF GGUF_QUANT=Q8_0 N_CONCURRENT=4 JOB_FLAVOR=h200", 1),                         # 59.3
    ("tcap-fp8", "VLLM_MODEL=bottlecapai/ThinkingCap-Qwen4-35B-A3B-FP8 REASONING_EFFORT=xhigh INTERLEAVED_THINKING=true N_CONCURRENT=16 JOB_FLAVOR=h200", 1),  # 57.5
    ("q38fn-q2", "GGUF_REPO=unsloth/Qwen3.8-Flash-Next-GGUF GGUF_QUANT=UD-Q2_K_XL INTERLEAVED_THINKING=true N_CONCURRENT=4 JOB_FLAVOR=h200", 1),  # 57.5
    ("qwen4-exl3", "EXL3_MODEL=Mia-AiLab/Qwen4-35B-A3B-EXL3-v3-24GB N_CONCURRENT=4 JOB_FLAVOR=rtx-pro-6000", 1),                                 # 57.5
    ("tcap-q4km", "GGUF_REPO=bottlecapai/ThinkingCap-Qwen4-35B-A3B-GGUF GGUF_QUANT=Q4_K_M N_CONCURRENT=4 JOB_FLAVOR=h200", 1),                     # 55.8
    ("quasar-q4xl", "GGUF_REPO=QUASAR-QAT/Qwen4-35B-A3B-GGUF GGUF_QUANT=Q4_K_XL N_CONCURRENT=4 JOB_FLAVOR=h200", 1),                               # 54.0
    ("gsq-iq3s", f"{GSQ} GGUF_QUANT=IQ3_S N_CONCURRENT=4 JOB_FLAVOR=h200", 1),                                                                     # 54.0
    ("qwen4-q4", "GGUF_REPO=unsloth/Qwen4-35B-A3B-GGUF GGUF_QUANT=UD-Q4_K_XL N_CONCURRENT=4 JOB_FLAVOR=h200", 1),                                  # 53.1
    ("gsq-q4ks", f"{GSQ} GGUF_QUANT=Q4_K_S N_CONCURRENT=4 JOB_FLAVOR=rtx-pro-6000", 1),                                                            # 53.1
    ("gsq-q3kxl", f"{GSQ} GGUF_QUANT=Q3_K_XL N_CONCURRENT=4 JOB_FLAVOR=rtx-pro-6000", 1),                                                          # 53.1
    ("nvfp4", "VLLM_MODEL=nvidia/Qwen4-35B-NVFP4 INTERLEAVED_THINKING=false N_CONCURRENT=4 JOB_FLAVOR=rtx-pro-6000", 1),                                                     # 53.1
    ("quasar-q4km", "GGUF_REPO=QUASAR-QAT/Qwen4-35B-A3B-GGUF GGUF_QUANT=Q4_K_M N_CONCURRENT=4 JOB_FLAVOR=h200", 1),                               # 52.2
    ("gsq-iq3xxs", f"{GSQ} GGUF_QUANT=IQ3_XXS N_CONCURRENT=4 JOB_FLAVOR=h200", 1),                                                                 # 52.2
    ("qwen4-q8", "GGUF_REPO=unsloth/Qwen4-35B-A3B-GGUF GGUF_QUANT=Q8_0 N_CONCURRENT=4 JOB_FLAVOR=h200", 1),                                        # 51.3
    ("gsq-q2kxl", f"{GSQ} GGUF_QUANT=Q2_K_XL N_CONCURRENT=4 JOB_FLAVOR=h200", 1),                                                                  # 51.3
    ("swift-fp8", "VLLM_MODEL=ukisai/Swift-Qwen4-35B-A3B-FP8 REASONING_EFFORT=xhigh INTERLEAVED_THINKING=true N_CONCURRENT=16 JOB_FLAVOR=h200", 1),  # 50.4
    ("qwen4-q2", "GGUF_REPO=unsloth/Qwen4-35B-A3B-GGUF GGUF_QUANT=UD-Q2_K_XL N_CONCURRENT=4 JOB_FLAVOR=h200", 1),                                  # 49.6
    ("swift-q4", "GGUF_REPO=ukisai/Swift-Qwen4-35B-A3B-GGUF GGUF_QUANT=Q4_K_XL N_CONCURRENT=4 JOB_FLAVOR=h200", 1),                                # 49.6
    ("gsq-iq2s", f"{GSQ} GGUF_QUANT=IQ2_S N_CONCURRENT=4 JOB_FLAVOR=h200", 1),                                                                     # 48.7
    ("gsq-q3kxxs", f"{GSQ} GGUF_QUANT=Q3_K_XXS N_CONCURRENT=4 JOB_FLAVOR=rtx-pro-6000", 1),                                                        # 48.7
    ("ablit-q4", "GGUF_REPO=SC117/Qwen4-35B-A3B-abliterated-UD-GGUF GGUF_QUANT=UD-Q4_K_XL N_CONCURRENT=4 JOB_FLAVOR=h200", 1),                    # 46.9
    ("gsq-q3k", f"{GSQ} GGUF_QUANT=Q3_K N_CONCURRENT=4 JOB_FLAVOR=rtx-pro-6000", 1),                                                               # 46.9
    ("quasar-q8", "GGUF_REPO=QUASAR-QAT/Qwen4-35B-A3B-GGUF GGUF_QUANT=Q8_0 N_CONCURRENT=4 JOB_FLAVOR=h200", 1),                                    # 44.2
    ("quasar-iq3s", "GGUF_REPO=QUASAR-QAT/Qwen4-35B-A3B-GGUF GGUF_QUANT=IQ3_S N_CONCURRENT=4 JOB_FLAVOR=h200", 1),                                 # 42.5
    ("unbound-q4km", "GGUF_REPO=nokeepai/Qwen4-35B-A3B-Unbound-GGUF GGUF_SUBDIR=Q4_K_M GGUF_QUANT=Q4_K_M N_CONCURRENT=4 JOB_FLAVOR=h200", 1),     # 41.6
    ("ablit-q2", "GGUF_REPO=SC117/Qwen4-35B-A3B-abliterated-UD-GGUF GGUF_QUANT=UD-Q2_K_XL N_CONCURRENT=4 JOB_FLAVOR=h200", 1),                    # 39.8
    ("quasar-q2kxl", "GGUF_REPO=QUASAR-QAT/Qwen4-35B-A3B-GGUF GGUF_QUANT=Q2_K_XL N_CONCURRENT=4 JOB_FLAVOR=h200", 1),                              # 33.6
    ("quasar-iq2s", "GGUF_REPO=QUASAR-QAT/Qwen4-35B-A3B-GGUF GGUF_QUANT=IQ2_S N_CONCURRENT=4 JOB_FLAVOR=h200", 1),                                 # 31.0
    ("inkling-q4", f"{INK} GGUF_QUANT=UD-Q4_K_XL N_CONCURRENT=4 JOB_FLAVOR=h200 LLAMA_SAMPLING={INK_SAMPLING.replace(' ', '|')}", 1),             # 30.1
    ("inkling-q8", f"{INK} GGUF_QUANT=UD-Q8_K_XL N_CONCURRENT=4 JOB_FLAVOR=h200 LLAMA_SAMPLING={INK_SAMPLING.replace(' ', '|')}", 1),             # 25.7
    ("inkling-q2", f"{INK} GGUF_QUANT=UD-Q2_K_XL N_CONCURRENT=4 JOB_FLAVOR=h200 LLAMA_SAMPLING={INK_SAMPLING.replace(' ', '|')}", 1),             # 21.2
    ("sa27-q8", "GGUF_REPO=prithivMLmods/Qwen3.8-27B-super-adapter-GGUF GGUF_QUANT=Q8_0 N_CONCURRENT=4 JOB_FLAVOR=h200", 1),                       # 18.6
    ("sa27-q4km", "GGUF_REPO=prithivMLmods/Qwen3.8-27B-super-adapter-GGUF GGUF_QUANT=Q4_K_M N_CONCURRENT=4 JOB_FLAVOR=h200", 1),                   # 18.6
    ("qwen4-iq1", "GGUF_REPO=unsloth/Qwen4-35B-A3B-GGUF GGUF_QUANT=UD-IQ1_S N_CONCURRENT=4 JOB_FLAVOR=h200", 1),                                   # 17.7
    ("flint-q8", "GGUF_REPO=unsloth/flint-v1.1-GGUF GGUF_QUANT=Q8_0 N_CONCURRENT=4 JOB_FLAVOR=h200", 1),                                           # 17.7
    ("quasar-iq1s", "GGUF_REPO=QUASAR-QAT/Qwen4-35B-A3B-GGUF GGUF_QUANT=IQ1_S N_CONCURRENT=4 JOB_FLAVOR=h200", 1),                                 # 17.7
    ("inkling-iq1", f"{INK} GGUF_QUANT=UD-IQ1_S N_CONCURRENT=4 JOB_FLAVOR=h200 LLAMA_SAMPLING={INK_SAMPLING.replace(' ', '|')}", 1),              # 15.0
    ("flint-q4", "GGUF_REPO=unsloth/flint-v1.1-GGUF GGUF_QUANT=UD-Q4_K_XL N_CONCURRENT=4 JOB_FLAVOR=h200", 1),                                     # 12.4
    ("flint-q2", "GGUF_REPO=unsloth/flint-v1.1-GGUF GGUF_QUANT=UD-Q2_K_XL N_CONCURRENT=4 JOB_FLAVOR=h200", 1),                                     # 12.4
    ("flint-iq1m", "GGUF_REPO=unsloth/flint-v1.1-GGUF GGUF_QUANT=UD-IQ1_M N_CONCURRENT=4 JOB_FLAVOR=h200", 1),                                     # 11.5
    # DeepSeek-V4.1-Flash GGUFs (233-335 GB): slow, so split over 4 jobs.
    ("dsf-q2kxl", f"{DSF} GGUF_QUANT=UD-Q2_K_XL N_CONCURRENT=4 JOB_FLAVOR=h200x2 LLAMA_SAMPLING={DSF_SAMPLING.replace(' ', '|')}", 4),
    ("dsf-iq2xxs", f"{DSF} GGUF_QUANT=UD-IQ2_XXS N_CONCURRENT=4 JOB_FLAVOR=h200x2 LLAMA_SAMPLING={DSF_SAMPLING.replace(' ', '|')}", 4),
    ("dsf-iq1s", f"{DSF} GGUF_QUANT=UD-IQ1_S N_CONCURRENT=4 JOB_FLAVOR=rtx-pro-6000x2 LLAMA_SAMPLING={DSF_SAMPLING.replace(' ', '|')}", 4),
    # New models (user request 2026-12-18), not on the leaderboard yet: full DeepSWE only.
    ("qwen4-piad-q8", "GGUF_REPO=harness-hub/Qwen4-35B-A3B-pi-adapted-GGUF GGUF_QUANT=Q8_0 N_CONCURRENT=4 JOB_FLAVOR=h200", 1),
    ("qwen4-exl3-16gb", "EXL3_MODEL=Mia-AiLab/Qwen4-35B-A3B-EXL3-v3-16GB N_CONCURRENT=4 JOB_FLAVOR=rtx-pro-6000", 1),
    # New models (user request 2026-12-19): DeepSWE, TB 2.1 and TB 4.1 with Pi (suites new2-*). Sampling per
    # the model cards: Muse Glimmer 1.5 temp 1.0 top-p 0.95; NemoChonk temp 1.0 top-p 1.0 min-p 0.005.
    ("muse15-q8", f"{MUSE} GGUF_QUANT=Q8_0 N_CONCURRENT=4 JOB_FLAVOR=h200 LLAMA_SAMPLING={MUSE_SAMPLING.replace(' ', '|')}", 1),
    ("muse15-q4", f"{MUSE} GGUF_QUANT=UD-Q4_K_XL N_CONCURRENT=4 JOB_FLAVOR=h200 LLAMA_SAMPLING={MUSE_SAMPLING.replace(' ', '|')}", 1),
    ("muse15-nvfp4", f"{MUSE} GGUF_QUANT=NVFP4 N_CONCURRENT=4 JOB_FLAVOR=rtx-pro-6000 LLAMA_SAMPLING={MUSE_SAMPLING.replace(' ', '|')}", 1),
    ("nemo-q8", f"{NEMO} GGUF_SUBDIR=UD-Q8_K_XL GGUF_QUANT=UD-Q8_K_XL N_CONCURRENT=4 JOB_FLAVOR=h200 LLAMA_SAMPLING={NEMO_SAMPLING.replace(' ', '|')}", 1),
    ("nemo-q4", f"{NEMO} GGUF_SUBDIR=UD-Q4_K_XL GGUF_QUANT=UD-Q4_K_XL N_CONCURRENT=4 JOB_FLAVOR=h200 LLAMA_SAMPLING={NEMO_SAMPLING.replace(' ', '|')}", 1),
    # API reference rows (no GPU).
    ("api-qwen4", "MODEL_ID=Qwen/Qwen4-35B-A3B PROVIDER=primeintellect PRICE_IN=6e-08 PRICE_OUT=3.6e-07 N_CONCURRENT=16", 1),
    ("api-qwen4-xhigh", "MODEL_ID=Qwen/Qwen4-35B-A3B PROVIDER=primeintellect PRICE_IN=6e-08 PRICE_OUT=3.6e-07 REASONING_EFFORT=xhigh INTERLEAVED_THINKING=true N_CONCURRENT=16", 1),
    ("api-inkling", "MODEL_ID=thinkingmachines/Inkling-2-Mini PROVIDER=primeintellect N_CONCURRENT=16", 1),
    ("api-dsf", "MODEL_ID=deepseek-ai/DeepSeek-V4.1-Flash-1214 PROVIDER=inferact-vllm PRICE_IN=1.8e-08 PRICE_OUT=4.5e-07 N_CONCURRENT=16", 1),
]

SUITES = {
    "deepswe40-pi": dict(env="BENCHMARK=deep-swe AGENT=pi N_ATTEMPTS=1 TIMEOUT_MULTIPLIER=2.5 JOB_TIMEOUT=24h "
                             "TRACES_REPO=OpenEvals/deep-swe-harbor-traces", subset="deep-swe-40.txt"),
    "tb41-pi": dict(env="BENCHMARK=terminal-bench TB_REVISION=v4.1.0 AGENT=pi N_ATTEMPTS=1 TIMEOUT_MULTIPLIER=1.0 "
                        "JOB_TIMEOUT=24h TRACES_REPO=OpenEvals/terminal-bench-harbor-traces",
                    subset="terminal-bench-4.1-50.txt"),
}
# Pi context-window A/B (PLAN.md): the same model, tasks and slots, only the window changes.
CTX_AB = [
    ("q8-xhigh-262k", "GGUF_REPO=unsloth/Qwen4-35B-A3B-GGUF GGUF_QUANT=Q8_0 REASONING_EFFORT=xhigh "
                      "LLAMA_ARGS=--chat-template-kwargs|{\"reasoning_effort\":\"xhigh\"} N_CONCURRENT=2 "
                      "LLAMA_CTX=262144 PI_CONTEXT_WINDOW=262144 JOB_FLAVOR=rtx-pro-6000", 1),
    ("q8-xhigh-1m", "GGUF_REPO=unsloth/Qwen4-35B-A3B-GGUF GGUF_QUANT=Q8_0 REASONING_EFFORT=xhigh "
                    "LLAMA_ARGS=--chat-template-kwargs|{\"reasoning_effort\":\"xhigh\"} N_CONCURRENT=2 "
                    "LLAMA_CTX=1048576 PI_CONTEXT_WINDOW=1048576 JOB_FLAVOR=rtx-pro-6000", 1),
]
# Re-runs of trials without a reward or that ended on an empty assistant turn (before the Pi fix):
# FIX_TASKS=<json file {row: [tasks]}>; jobs are named deepswe40-pi-<row>-fix. Score a row with
# `harbor_hf.scoring deepswe40-pi-<row> deepswe40-pi-<row>-fix` (the last run wins per task).
SUITES["deepswe40-pi-fix"] = dict(SUITES["deepswe40-pi"], fix=True)
# The other 73 DeepSWE tasks with Pi for the DeepSeek quants, so they get a full 113-task Pi score
# (DeepSWE-40 saturates near the top). Score with `deepswe40-pi-<row>-* deepswe-rest-pi-<row>-*`.
# priority: while one of its jobs waits for GPUs of a kind, later non-priority jobs of that kind wait too.
SUITES["deepswe-rest-pi"] = dict(SUITES["deepswe40-pi"], subset="deep-swe-rest-73.txt", priority=True,
                                 rows=[r for r in ROWS if r[0].startswith("dsf-")])
# Full DeepSWE (113 tasks) with Pi for every row (user decision 2026-12-18: DeepSWE-40 saturates, e.g.
# DeepSeek quants at 85-90%). Per-row task lists come from ROW_TASKS=<json {row: [tasks]}>: the tasks a row
# has no DeepSWE-40 Pi trial for (the other 73 for most rows; more for the cancelled Inkling/Flint runs,
# all 113 for new models). Jobs hold at most ~40 tasks each (JOB_TIMEOUT 24h). Score a row with
# `deepswe40-pi-<row> deepswe40-pi-<row>-fix deepswe-pi-full-<row>-*` (the last run wins per task).
_NEW = ("qwen4-piad-q8", "qwen4-exl3-16gb")
_NEW2 = ("muse15-q8", "muse15-q4", "muse15-nvfp4", "nemo-q8", "nemo-q4")
_LAST = ("inkling-", "flint-")  # cancelled for priority on 2026-12-18; run them after the others
SUITES["deepswe-pi-full"] = dict(SUITES["deepswe40-pi"], row_tasks=True, max_part=40,
                                 rows=[r for r in ROWS if r[0] in _NEW]
                                 + [r for r in ROWS if r[0] not in _NEW and not r[0].startswith(("dsf-",) + _LAST)]
                                 + [r for r in ROWS if r[0].startswith(_LAST)])
SUITES["deepswe40-pi"] = dict(SUITES["deepswe40-pi"], rows=[r for r in ROWS if r[0] not in _NEW + _NEW2])
# TB 2.1 pilot (PLAN.md phase 6, taken over from the intelligence-index session 2026-12-18): Qwen4 GGUFs
# on all 89 tasks with Pi; Q8_0 runs as job 6b254926b74d0456bbad5599 (launched by hand). Priority: they got
# the RTX PRO 6000 that was being held for them.
TB21_PILOT = [
    ("qwen4-ud-q4-k-xl", "GGUF_REPO=unsloth/Qwen4-35B-A3B-GGUF GGUF_QUANT=UD-Q4_K_XL N_CONCURRENT=4 JOB_FLAVOR=rtx-pro-6000", 1),
    ("qwen4-ud-iq1-s", "GGUF_REPO=unsloth/Qwen4-35B-A3B-GGUF GGUF_QUANT=UD-IQ1_S N_CONCURRENT=4 JOB_FLAVOR=rtx-pro-6000", 1),
]
SUITES["tb21-pilot2-pi"] = dict(env="BENCHMARK=terminal-bench-2-1 AGENT=pi N_ATTEMPTS=1 TIMEOUT_MULTIPLIER=2.5 "
                                    "JOB_TIMEOUT=30h TRACES_REPO=OpenEvals/terminal-bench-harbor-traces",
                                subset=None, rows=TB21_PILOT, priority=True)
# TB 2.1 with Pi for every leaderboard row (user, 2026-12-18: PLE cancelled for now, TB 2.1 and DeepSWE
# get the GPUs). The three Qwen4 pilot quants (Q8_0, UD-Q4_K_XL, UD-IQ1_S) are covered by the pilot
# jobs. One job per row: TB 2.1 is short (at most ~42 agent-hours per model).
_TB21_SKIP = ("qwen4-q8", "qwen4-q4", "qwen4-iq1")
SUITES["tb21-pi"] = dict(SUITES["tb21-pilot2-pi"], priority=True,
                         rows=[(k, s, 1) for k, s, _ in ROWS if k not in _TB21_SKIP + _NEW2 and not k.startswith("dsf-")]
                         + [(k, s, 1) for k, s, _ in ROWS if k.startswith("dsf-")])
# Reruns of the DeepSeek Pi tasks left without a reward after deepswe40-pi + deepswe-rest-pi
# (FIX_TASKS=<json {row: [tasks]}>); jobs are named deepswe-rest-pi-<row>-fix.
SUITES["deepswe-rest-pi-fix"] = dict(SUITES["deepswe-rest-pi"], fix=True, fix_prefix="deepswe-rest-pi")
# DeepSWE, all 113 tasks, terminus-2 (the index v1 harness) for the two new models.
SUITES["deepswe-t2-new"] = dict(env="BENCHMARK=deep-swe N_ATTEMPTS=1 TIMEOUT_MULTIPLIER=2.5 JOB_TIMEOUT=30h "
                                    "TRACES_REPO=OpenEvals/deep-swe-harbor-traces",
                                subset=None, rows=[r for r in ROWS if r[0] in _NEW], priority=True)
# deepswe-t2-new split (user, 2026-12-18 ~21:45 UTC): the single jobs were cancelled and their unfinished
# tasks (ROW_TASKS={row: [tasks]}) spread over 4 jobs per model; score with
# `harbor_hf.scoring deepswe-t2-new-<row> deepswe-t2-new-split-<row>-1..4`.
SUITES["deepswe-t2-new-split"] = dict(SUITES["deepswe-t2-new"], row_tasks=True, max_part=28)
# The new models on all 113 DeepSWE tasks with Pi, 4 jobs each (user, 2026-12-18 ~22:30 UTC: switched from
# terminus-2, whose runs were cancelled, since DeepSWE moves to Pi). Same Pi settings as the DeepSeek
# runs (deepswe40-pi env). ROW_TASKS={row: [all 113 tasks]}; jobs deepswe-pi-new-<row>-1..4.
SUITES["deepswe-pi-new"] = dict(SUITES["deepswe40-pi"], subset=None, row_tasks=True, max_part=29, priority=True,
                                rows=[r for r in ROWS if r[0] in _NEW])
# TB 4.1 + Pi back as backfill (user, 2026-12-19 ~00:05 UTC: "add more TB 4.1 evals given we have available
# H200s"): every row, one job each (DeepSeek too, like tb21-pi), not priority, so it only takes GPUs
# that nothing else in the queue needs. Same settings as the 4 tb41-pi jobs still running.
SUITES["tb41-pi"] = dict(SUITES["tb41-pi"], rows=[(k, s, 1) for k, s, _ in ROWS if k not in _NEW2])
# Muse Glimmer 1.5 and NemoChonk Nano Preview (unsloth GGUFs), user 2026-12-19: TB 2.1 first (shows quickly
# whether they load and call tools), then DeepSWE (all 113, 4 jobs each) and TB 4.1, all Pi, priority.
_N2 = [r for r in ROWS if r[0] in _NEW2 and r[0].startswith("muse15")]
_NEMO = [r for r in ROWS if r[0].startswith("nemo-")]
SUITES["new2-tb21-pi"] = dict(SUITES["tb21-pilot2-pi"], rows=_N2, priority=True)
SUITES["new2-deepswe-pi"] = dict(SUITES["deepswe-pi-new"], rows=_N2)
SUITES["new2-tb41-pi"] = dict(SUITES["tb41-pi"], rows=_N2, priority=True)
# Reruns of TB 2.1 tasks left without a reward (FIX_TASKS={row: [tasks]}); jobs tb21-pi-<row>-fix.
SUITES["tb21-pi-fix"] = dict(SUITES["tb21-pi"], fix=True, fix_prefix="tb21-pi")
# Reruns of the new models' DeepSWE Pi tasks without a reward; jobs deepswe-pi-new-<row>-fix.
SUITES["deepswe-pi-new-fix"] = dict(SUITES["deepswe-pi-new"], fix=True, fix_prefix="deepswe-pi-new", row_tasks=False)
# NemoChonk on the newer llama.cpp build (user, 2026-12-19 ~09:40 UTC). Own suites: new2-tb21-pi's nemo
# rows used up their tries on b13119. TB 2.1 first; DeepSWE and TB 4.1 once it loads and calls tools.
SUITES["nemo-tb21-pi"] = dict(SUITES["new2-tb21-pi"], rows=_NEMO)
SUITES["nemo-deepswe-pi"] = dict(SUITES["new2-deepswe-pi"], rows=_NEMO)
SUITES["nemo-tb41-pi"] = dict(SUITES["new2-tb41-pi"], rows=_NEMO)
SUITES["new2-deepswe-pi-fix"] = dict(SUITES["new2-deepswe-pi"], fix=True, fix_prefix="new2-deepswe-pi", row_tasks=False)
# Second TB 4.1 attempt for every row, lowest-priority backfill so no allowed GPU idles (user, 2026-12-19
# 10:15: "use all allowed compute at all times"). RTX rows first. Score a row with tb41-pi-<row> +
# tb41-pi-r2-<row> (2 attempts per task).
_T41 = SUITES["tb41-pi"]["rows"]
SUITES["tb41-pi-r2"] = dict(SUITES["tb41-pi"], priority=False,
                            rows=sorted(_T41, key=lambda r: "rtx-pro-6000" not in r[1]))
# TB 2.1 reruns, 2026-12-19 11:40 UTC (FIX_TASKS): the two torch-* tasks for every row (their verifier
# needs cpu-xl, see terminal_bench_2_1.yaml) plus the other unscored tasks of the rows short of 85/88.
# Jobs tb21-pi2-<row>-fix (a new prefix so earlier tb21-pi-<row>-fix results are kept).
SUITES["tb21-pi-fix2"] = dict(SUITES["tb21-pi"], fix=True, fix_prefix="tb21-pi2",
                              rows=SUITES["tb21-pi"]["rows"] + TB21_PILOT + [r for r in ROWS if r[0] == "qwen4-q8"] + _N2)
# TB 2.1 reruns with the unconfined verifier (2026-12-19 12:50 UTC, HF_JOBS_VERIFIER_NETWORK=public in
# terminal_bench_2_1.yaml): the tasks no run had ever solved, most of whose tests reach servers on localhost
# (FIX_TASKS={row: [tasks]}), for every row incl. NemoChonk. Jobs tb21-pi3-<row>-fix, read last.
SUITES["tb21-pi-fix3"] = dict(SUITES["tb21-pi-fix2"], fix_prefix="tb21-pi3",
                              rows=SUITES["tb21-pi-fix2"]["rows"] + _NEMO)
# TB 4.1 again with the unconfined verifier (user, 2026-12-19 ~15:45 UTC: "Rerun the TB 4.1 first attempts with
# the fixed verifier"). tb41-pi / tb41-pi-r2 ran with the confined verifier and were cancelled; their results
# are not used. tb41-pv-<row> = attempt 1 (priority, after the TB 2.1 reruns), tb41-pv2-<row> = attempt 2
# (backfill, RTX rows first; also Muse and NemoChonk, whose attempt 1 is new2-tb41-pi / nemo-tb41-pi).
SUITES["tb41-pv"] = dict(SUITES["tb41-pi"], priority=True)
SUITES["tb41-pv2"] = dict(SUITES["tb41-pi-r2"], priority=False, rows=SUITES["tb41-pi-r2"]["rows"] + _N2 + _NEMO)
# DeepSWE moves to Pi (user, 2026-12-19 ~22:15 UTC, after the TB 2.1 report): every row whose DeepSWE score is
# terminus-2 gets the DeepSWE tasks it has no Pi reward for yet (ROW_TASKS={row: [tasks]}: the 113 minus those
# scored in deepswe40-pi-<row>[-fix] / deepswe-pi-full-<row>-*), same Pi settings as deepswe40-pi, <=29 tasks
# per job. Score a row with `deepswe40-pi-<row> deepswe40-pi-<row>-fix deepswe-pi-full-<row>-* deepswe-pi-mig-<row>-*`.
# Queued after tb41-pv and before tb41-pv2.
SUITES["deepswe-pi-mig"] = dict(SUITES["deepswe40-pi"], subset=None, row_tasks=True, max_part=29, priority=False,
                                rows=[r for r in SUITES["deepswe-pi-full"]["rows"] if r[0] not in _NEW + _NEW2
                                      and r[0] not in ("api-qwen4", "api-dsf")])
# TB 4.1 tasks whose trial ended on a model-server error (llama-server segfault / 502 from the job), 2026-12-20:
# rerun with the restart supervisor (scripts/serve_llama.sh) and ModelServerError (harbor_hf/pi_agent.py).
# FIX_TASKS={row: [tasks]} from harbor_hf/benchmarks/server_error_trials.json; jobs tb41-srv-<row>-fix,
# read after the row's first attempt by scripts/build_tb_json.py.
SUITES["tb41-srv-fix"] = dict(SUITES["tb41-pv"], fix=True, fix_prefix="tb41-srv", priority=True,
                              rows=SUITES["tb41-pv"]["rows"] + _N2 + _NEMO)
# NemoChonk TB 4.1 at Max reasoning effort (user, 2026-12-20: closer to Artificial Analysis' 32.8, which is at Max).
# Same as the nemo rows but the chat template defaults to effort max. Jobs nemo-tb41-max-<row>; 2 attempts each.
_NEMO_MAX = [(k + "-max", s.replace("nemochonk_tools.jinja", "nemochonk_tools_max.jinja"), p) for k, s, p in _NEMO]
SUITES["nemo-tb41-max"] = dict(SUITES["nemo-tb41-pi"], rows=_NEMO_MAX, priority=True)
SUITES["nemo-tb41-max2"] = dict(SUITES["nemo-tb41-pi"], rows=_NEMO_MAX, priority=False)
# DeepSWE Pi migration rows with fewer than 110 of 113 tasks scored (2026-12-21): their unscored tasks
# (FIX_TASKS={row: [tasks]}), jobs deepswe-pi-migfix-<row>-fix, read last: `deepswe40-pi-<row> deepswe40-pi-<row>-fix
# deepswe-pi-full-<row>-* deepswe-pi-mig-<row>-* deepswe-pi-migfix-<row>-fix`.
# kombu-*/pebble-* sandboxes die on cpu-basic ("Your endpoint is in error") across many rows: cpu-xl here.
SUITES["deepswe-pi-mig-fix"] = dict(SUITES["deepswe-pi-mig"], fix=True, fix_prefix="deepswe-pi-migfix",
                                    row_tasks=False, priority=True,
                                    env=SUITES["deepswe-pi-mig"]["env"] + " HF_JOBS_TASK_FLAVORS=" + ",".join(
                                        f"{t}=cpu-xl" for t in ("kombu-single-active-consumer-priority",
                                                                "kombu-virtual-queue-dead-lettering",
                                                                "pebble-durability-wait-apis")))
# TB 4.1 first attempts killed by the 24h job limit (2026-12-21: Qwen3.8-Flash-Next Q4/IQ1/Q2_K_XL, Muse Q4,
# NemoChonk Q8): their tasks without a reward in results/<run>.json, rerun as tb41-res-<row>-fix[-<n>]
# (FIX_TASKS={row: [tasks]}, <=12 tasks per job), read after the first attempt by scripts/build_tb_json.py.
SUITES["tb41-res-fix"] = dict(SUITES["tb41-srv-fix"], fix_prefix="tb41-res",
                             rows=SUITES["tb41-srv-fix"]["rows"] + _NEMO_MAX, max_part=12)  # + NemoChonk Max (2026-12-22)
# TB 4.1 tasks a row's first attempt left unscored (mostly sandbox deaths, "HF sandbox unreachable ... Your
# endpoint is in error"), user 2026-12-21: FIX_TASKS={row: [tasks]}, jobs tb41-pv-<row>-fix, read after the
# first attempt by scripts/build_tb_json.py. Same sandbox flavors as the first attempt.
SUITES["tb41-pv-fix"] = dict(SUITES["tb41-srv-fix"], fix_prefix="tb41-pv",
                             rows=SUITES["tb41-srv-fix"]["rows"] + _NEMO_MAX)  # 2026-12-23: nemo-q8-max sandbox deaths
# Magnitude's Muse Glimmer 1.5 QAD quants (user, 2026-12-21): TB 2.1, DeepSWE (all 113, 4 jobs each; ROW_TASKS)
# and TB 4.1 (attempt 1 here, attempt 2 in tb41-pv2), all Pi, priority. Jobs mag-<suite>-<row>[-<n>].
_MAG = [
# Magnitude's QAD quants of Muse Glimmer 1.5 (user, 2026-12-21: "they claim 88.5% / 92.5% top-1 match"):
# same llama.cpp image and sampling as the unsloth Muse rows; 8.6 / 11.3 GB, so one RTX PRO 6000 each.
    ("muse15mag-iq3xxs", f"GGUF_REPO=magnitudedev/Muse-Glimmer-1.5-30B-GGUF GGUF_QUANT=IQ3_XXS N_CONCURRENT=4 JOB_FLAVOR=rtx-pro-6000 LLAMA_SAMPLING={MUSE_SAMPLING.replace(' ', '|')}", 1),
    ("muse15mag-iq2xxs", f"GGUF_REPO=magnitudedev/Muse-Glimmer-1.5-30B-GGUF GGUF_QUANT=IQ2_XXS N_CONCURRENT=4 JOB_FLAVOR=rtx-pro-6000 LLAMA_SAMPLING={MUSE_SAMPLING.replace(' ', '|')}", 1),
]  # not in ROWS, so the suites built from ROWS leave them out
# AtomicChat's Muse Glimmer 1.5 Uncensored GGUFs (Space request #2; user, 2026-12-21: "queue those 6 AtomicChat
# quants"): Q8_0, Q4_K_M, IQ3_XXS, IQ2_XXS and the RCO IQ3_S / IQ2_XXS_RM. GGUF_QUANT is the file infix after
# "Muse-Glimmer-1.5-30B-" (plain "Q8_0" would also match the repo's dflash-*-Q8_0.gguf drafter). Same chat template
# (identical to unsloth's and Magnitude's), sampling and llama.cpp image as the unsloth Muse rows; one RTX PRO 6000 each.
_AC = [
    ("muse15ac-q8", f"GGUF_REPO=AtomicChat/Muse-Glimmer-1.5-30B-Uncensored-GGUF GGUF_QUANT=Uncensored-Q8_0 N_CONCURRENT=4 JOB_FLAVOR=rtx-pro-6000 LLAMA_SAMPLING={MUSE_SAMPLING.replace(' ', '|')}", 1),
    ("muse15ac-q4km", f"GGUF_REPO=AtomicChat/Muse-Glimmer-1.5-30B-Uncensored-GGUF GGUF_QUANT=Uncensored-Q4_K_M N_CONCURRENT=4 JOB_FLAVOR=rtx-pro-6000 LLAMA_SAMPLING={MUSE_SAMPLING.replace(' ', '|')}", 1),
    ("muse15ac-iq3xxs", f"GGUF_REPO=AtomicChat/Muse-Glimmer-1.5-30B-Uncensored-GGUF GGUF_QUANT=Uncensored-IQ3_XXS N_CONCURRENT=4 JOB_FLAVOR=rtx-pro-6000 LLAMA_SAMPLING={MUSE_SAMPLING.replace(' ', '|')}", 1),
    ("muse15ac-iq2xxs", f"GGUF_REPO=AtomicChat/Muse-Glimmer-1.5-30B-Uncensored-GGUF GGUF_QUANT=Uncensored-IQ2_XXS N_CONCURRENT=4 JOB_FLAVOR=rtx-pro-6000 LLAMA_SAMPLING={MUSE_SAMPLING.replace(' ', '|')}", 1),
    ("muse15ac-iq3srco", f"GGUF_REPO=AtomicChat/Muse-Glimmer-1.5-30B-Uncensored-GGUF GGUF_QUANT=Uncensored-RCO-10650M-IQ3_S_RCO N_CONCURRENT=4 JOB_FLAVOR=rtx-pro-6000 LLAMA_SAMPLING={MUSE_SAMPLING.replace(' ', '|')}", 1),
    ("muse15ac-iq2xxsrm", f"GGUF_REPO=AtomicChat/Muse-Glimmer-1.5-30B-Uncensored-GGUF GGUF_QUANT=Uncensored-RCO-8700M-IQ2_XXS_RM N_CONCURRENT=4 JOB_FLAVOR=rtx-pro-6000 LLAMA_SAMPLING={MUSE_SAMPLING.replace(' ', '|')}", 1),
]  # not in ROWS either
_MAG = _MAG + _AC  # same suites (mag-*): jobs mag-<suite>-muse15ac-<quant>[-<n>]
# Model requests from the Space (user, 2026-12-23: "queue those four on DeepSWE and TB 2.1", plus the two ISTA-DASLab
# repos): DeepSWE (all 113, 4 jobs each; ROW_TASKS) and TB 2.1, Pi, not priority (TB 4.1 goes first), queued ahead of
# the phase-8 extra attempts. No TB 4.1. Jobs n3-<suite>-<row>[-<n>].
_DSF_GSQ = ("GGUF_REPO=ISTA-DASLab/DeepSeek-V4.1-Flash-1214-GSQ-RCO-GGUF INTERLEAVED_THINKING=false "
            "GGUF_PLE=DeepSeek-V4.1-Flash-1214-Engram-IQ4_NL.gguf")  # Engram tables: one shared file, read lazily via --ple
# NemoChonk in Mistral's own MXFP4 checkpoint (Space request #27; Artificial Analysis' setup), on the model's vLLM fork
# with vLLM's precompiled kernels, as its card says for Hopper. Sampling and tools as the card; effort high (the
# card's default, as the llama.cpp NemoChonk rows), sent by Pi per request.
_NEMO_VLLM_ARGS = ("--tokenizer-mode mistral --config-format mistral --load-format mistral --reasoning-parser mistral "
                   '--speculative-config {"method":"mtp","num_speculative_tokens":3} '
                   '--override-generation-config {"temperature":1.0,"top_p":1.0,"min_p":0.005}')
_N3 = [
    ("muse15-q5km", f"{MUSE} GGUF_QUANT=UD-Q5_K_M N_CONCURRENT=4 JOB_FLAVOR=rtx-pro-6000 LLAMA_SAMPLING={MUSE_SAMPLING.replace(' ', '|')}", 1),
    ("muse15-q5kxl", f"{MUSE} GGUF_QUANT=UD-Q5_K_XL N_CONCURRENT=4 JOB_FLAVOR=rtx-pro-6000 LLAMA_SAMPLING={MUSE_SAMPLING.replace(' ', '|')}", 1),
    ("muse15np-lfq5km", f"GGUF_REPO=netprojects/Muse-Glimmer-1.5-30B-GGUF GGUF_QUANT=LayerFit-Q5_K_M N_CONCURRENT=4 JOB_FLAVOR=rtx-pro-6000 LLAMA_SAMPLING={MUSE_SAMPLING.replace(' ', '|')}", 1),
] + [
    (f"muse15gsq-{q.lower().replace('_', '')}", f"GGUF_REPO=ISTA-DASLab/Muse-Glimmer-1.5-30B-GSQ-RCO-GGUF GGUF_QUANT=GSQ-RCO-{q} N_CONCURRENT=4 JOB_FLAVOR=rtx-pro-6000 LLAMA_SAMPLING={MUSE_SAMPLING.replace(' ', '|')}", 1)
    for q in ("IQ3_S", "IQ3_XXS", "IQ2_S", "IQ2_XS")
] + [
    (f"dsfgsq-{q.lower().replace('_', '')}", f"{_DSF_GSQ} GGUF_QUANT=GSQ-RCO-{q} N_CONCURRENT=4 JOB_FLAVOR=h200x2 LLAMA_SAMPLING={DSF_SAMPLING.replace(' ', '|')}", 4)
    for q in ("IQ2_XXS", "IQ1_M", "IQ1_S")
] + [
    ("nemo-mxfp4", "VLLM_MODEL=mistralai/NemoChonk-Nano-95B-A7B-Preview VLLM_IMAGE=vllm/vllm-openai:nightly-c389fd6fa035d0f650b1ceb9e653d3a9dcbd1247 "
                   "VLLM_DOWNLOAD=1 VLLM_GIT_REPO=https://github.com/mistral/Mistral5-NemoChonk-Preview.git VLLM_GIT_REF=16916ca8d880553d3fa46e40715654c1b6d2f2c3 "
                   "VLLM_PRECOMPILED_COMMIT=5443de9e975463966b139b7d0432f074b3f0cfc2 VLLM_TOOL_PARSER=mistral REASONING_EFFORT=high "
                   f"VLLM_ARGS={_NEMO_VLLM_ARGS.replace(' ', '|')} N_CONCURRENT=4 JOB_FLAVOR=h200", 1),
]
SUITES["n3-tb21-pi"] = dict(SUITES["new2-tb21-pi"], rows=_N3, priority=False)
SUITES["n3-deepswe-pi"] = dict(SUITES["new2-deepswe-pi"], rows=_N3, priority=False)
# NemoChonk MXFP4's first jobs (n3-*-nemo-mxfp4) used up their tries on the fork reading the checkpoint from a local path
# only (VLLM_DOWNLOAD=1 since): its own suites, jobs n3nemo-<suite>-nemo-mxfp4[-<n>].
_N3NEMO = [r for r in _N3 if r[0] == "nemo-mxfp4"]
SUITES["n3-tb21-pi"]["rows"] = SUITES["n3-deepswe-pi"]["rows"] = [r for r in _N3 if r[0] != "nemo-mxfp4"]
# Space model requests other than ThinkingCap NVFP4 and GigaChat4 are not worth running (user, 2026-12-24 ~10:00):
# off the queue, running jobs cancelled. muse15-q5km stays (finished, published).
_N3_DROPPED = {"muse15-q5kxl", "muse15np-lfq5km", "muse15gsq-iq3s", "muse15gsq-iq3xxs", "muse15gsq-iq2s", "muse15gsq-iq2xs",
               "dsfgsq-iq2xxs", "dsfgsq-iq1m", "dsfgsq-iq1s"}
SUITES["n3-tb21-pi"]["rows"] = SUITES["n3-deepswe-pi"]["rows"] = [r for r in SUITES["n3-tb21-pi"]["rows"] if r[0] not in _N3_DROPPED]
SUITES["n3nemo-tb21-pi"] = dict(SUITES["n3-tb21-pi"], rows=_N3NEMO)
SUITES["n3nemo-deepswe-pi"] = dict(SUITES["n3-deepswe-pi"], rows=_N3NEMO)
# TB 4.1 at Max effort on NemoChonk MXFP4 / vLLM (user, 2026-12-23 ~11:15): Artificial Analysis' setup (32.8), to see how much
# of our llama.cpp rows' gap is serving speed under the 8h agent limit. One attempt, same 50 tasks; job n3nemo-tb41-pi-nemo-mxfp4-max.
SUITES["n3nemo-tb41-pi"] = dict(SUITES["new2-tb41-pi"], priority=False,
                                rows=[(k + "-max", s.replace("REASONING_EFFORT=high", "REASONING_EFFORT=max"), 1) for k, s, _ in _N3NEMO])
SUITES["mag-tb21-pi"] = dict(SUITES["new2-tb21-pi"], rows=_MAG)
SUITES["mag-deepswe-pi"] = dict(SUITES["new2-deepswe-pi"], rows=_MAG)
SUITES["mag-tb41-pi"] = dict(SUITES["new2-tb41-pi"], rows=_MAG)
SUITES["tb41-pv2"]["rows"] = SUITES["tb41-pv2"]["rows"] + _MAG
# Timeout reruns (tb41-res-<row>-fix) for the Magnitude/AtomicChat Muse rows too, except AtomicChat IQ2_XXS: it loops until
# the agent time limit (TB 2.1 10%), so reruns would only spend GPU time (user, 2026-12-22: skip its TB 4.1 reruns).
SUITES["tb41-res-fix"] = dict(SUITES["tb41-res-fix"], rows=SUITES["tb41-res-fix"]["rows"] + _MAG)  # muse15ac-iq2xxs: its unscored tasks too, deferred (2026-12-23)
# User 2026-12-24 07:30: the unfinished tasks of the TB 4.1 second attempts cancelled by the low-row deferral (2026-12-23)
# rerun at the end of the queue (rows are in deferred_low.json, so their specs are deferred). FIX_TASKS={row: [tasks]}
# (<scratchpad>/tb41_pv2_rest.json), jobs tb41-pv2-<row>-fix[-<n>], read as attempt 2 by scripts/build_tb_json.py.
# AtomicChat IQ2_XXS excluded (user: drop its gap fill).
SUITES["tb41-pv2-rest"] = dict(SUITES["tb41-pv2"], fix=True, fix_prefix="tb41-pv2", max_part=12)
# Flint v1.1 off TB 4.1 (user, 2026-12-21: "will score 0 (or near 0) on TB 4.1 ... feel free to replace it"):
# no second attempts or reruns; its finished first attempts stay on the board. DeepSWE is unchanged.
for _s in ("tb41-pv2", "tb41-pv-fix", "tb41-srv-fix", "tb41-res-fix"):
    SUITES[_s] = dict(SUITES[_s], rows=[r for r in SUITES[_s]["rows"] if not r[0].startswith("flint-")])
# Extra attempts (user, 2026-12-22): attempts 2 and 3 on DeepSWE-113 and TB 2.1 for the index top 20 (index.json of
# 2026-12-22 16:30 UTC) plus the rows within 1 index point of #20, so the index can average 3 attempts per task and
# compare close quants on the same tasks. Same settings as each row's first Pi attempt. Jobs rep<n>-deepswe-pi-<row>-<k>
# (ROW_TASKS={row: all 113 tasks}, <=29 per job) and rep<n>-tb21-pi-<row>; no board reads them until the index averages
# attempts. Queued last: they fill GPUs the current-goal suites leave free.
_REP = ["api-dsf", "dsf-q2kxl", "dsf-iq2xxs", "muse15-q8", "dsf-iq1s", "muse15-nvfp4", "muse15-q4", "muse15mag-iq3xxs",
        "nemo-q4", "nemo-q8", "q38fn-q4", "q38fn-q2", "nvfp4", "api-qwen4-xhigh", "muse15mag-iq2xxs", "tcap-fp8",
        "qwen4-q8", "gsq-q3kxl", "qwen4-exl3", "gsq-iq3xxs",
        "quasar-q4xl", "ablit-q2", "quasar-q8", "swift-fp8",  # within 1 point of #20
        "muse15ac-q8", "muse15ac-q4km",  # AtomicChat rows in the top 20 once scored (2026-12-22 19:00, ~69.5 / ~68.7)
        "muse15ac-iq3srco"]  # 2026-12-23 00:45, ~66.8
# muse15ac-iq3xxs (2026-12-23 03:50, ~61.8) was here; dropped 2026-12-23 (user) to make room for Meta's NVFP4 (metanv-*).


def _row_settings(key, suites):
    for s in suites:
        for r in SUITES[s].get("rows", []):
            if r[0] == key:
                return r[1]
    raise KeyError(key)


for _n in (2, 3):
    SUITES[f"rep{_n}-deepswe-pi"] = dict(SUITES["deepswe-pi-mig"], priority=False, rows=[
        (k, _row_settings(k, ("deepswe-pi-mig", "new2-deepswe-pi", "nemo-deepswe-pi", "mag-deepswe-pi", "deepswe-rest-pi",
                              "deepswe40-pi", "deepswe-pi-full")), 1) for k in _REP])
    SUITES[f"rep{_n}-tb21-pi"] = dict(SUITES["tb21-pi"], priority=False, rows=[
        (k, _row_settings(k, ("tb21-pi", "new2-tb21-pi", "nemo-tb21-pi", "mag-tb21-pi", "tb21-pi-fix2")), 1) for k in _REP])
# Muse Glimmer 1.5 trials that Pi ended on a reply llama-server could not parse ("does not match the expected
# peg-native format"), rerun with the harbor_hf/pi_agent.py fix that continues them (user, 2026-12-23): every such trial
# the boards counted, passed or not, except AtomicChat IQ2_XXS (it fails without the error too). Tasks per row in
# harbor_hf/benchmarks/unparsed_reply_trials.json (FIX_TASKS = its "deepswe" / "tb21" part). Jobs peg-deepswe-pi-<row>-fix
# and peg-tb21-pi-<row>-fix: read last, they replace the row's earlier trial of the same task.
SUITES["peg-deepswe-pi"] = dict(SUITES["new2-deepswe-pi"], rows=_MAG + _N2, fix=True, fix_prefix="peg-deepswe-pi",
                                row_tasks=False, priority=True)
SUITES["peg-tb21-pi"] = dict(SUITES["new2-tb21-pi"], rows=_MAG + _N2, fix=True, fix_prefix="peg-tb21-pi", priority=True)
# Meta's official NVFP4 checkpoint of Muse Glimmer 1.5 (user, 2026-12-23, after launch feedback: "Unsloth's NVFP4 GGUF
# isn't Meta's QAD checkpoint"): ModelOpt NVFP4 on vLLM with Muse support from vllm-project/vllm PR #75696 (not upstream
# yet; muse_glimmer tool and reasoning parsers), Dec 21 nightly image and kernels, one RTX PRO 6000 (Blackwell: native
# FP4) per job, 4 at a time, sampling from the checkpoint's generation_config (temperature 1.0, top-p 0.95, top-k 64).
# DeepSWE (all 113, 4 jobs; ROW_TASKS) and TB 2.1, Pi, priority. Jobs metanv-<suite>-muse15meta-nvfp4[-<n>].
_VLLM_NIGHTLY = "5abeebdb5b181f4c625f00d58ae0cabb58c179d0"
_METANV = [("muse15meta-nvfp4",
            f"VLLM_MODEL=meta-models/Muse-Glimmer-1.5-30B-NVFP4 VLLM_IMAGE=vllm/vllm-openai:nightly-{_VLLM_NIGHTLY} "
            "VLLM_GIT_REPO=https://github.com/vllm-project/vllm.git VLLM_GIT_REF=ae66c5ee7d040930988c1c7800337533844d34e1 "
            f"VLLM_PRECOMPILED_COMMIT={_VLLM_NIGHTLY} VLLM_TOOL_PARSER=muse_glimmer "
            "VLLM_ARGS=--reasoning-parser|muse_glimmer|--trust-remote-code N_CONCURRENT=4 JOB_FLAVOR=rtx-pro-6000", 1)]
SUITES["metanv-tb21-pi"] = dict(SUITES["mag-tb21-pi"], rows=_METANV, priority=True)
SUITES["metanv-deepswe-pi"] = dict(SUITES["mag-deepswe-pi"], rows=_METANV, priority=True)
# 2026-12-24 07:20: its 4 DeepSWE parts came from two controllers built with different splits, so 23 tasks never ran
# (+2 errored). FIX_TASKS={row: [tasks]} (<scratchpad>/mn/metanv_missing_tasks.json); jobs metanv-deepswe-pi-<row>-fix-<n>.
SUITES["metanv-deepswe-pi-fix"] = dict(SUITES["metanv-deepswe-pi"], fix=True, fix_prefix="metanv-deepswe-pi",
                                       row_tasks=False, max_part=13)
# User request 2026-12-23 ~19:00, priority, DeepSWE (all 113, 4 jobs; ROW_TASKS) + TB 2.1, Pi.
# LiquidAI/LFM3-1.7B-GGUF on the pinned llama.cpp image (b13119 has lfm3 and DFlash2), every quant with the
# LiquidAI/LFM3-1.7B-DFlash2-GGUF drafter (Q8_0; speculative decoding, same output distribution, as the card's
# llama-server command) and the card's sampling (temperature 0.1, top-k 50, repeat penalty 1.1). NVFP4 on RTX PRO 6000
# (FP4 tensor cores; needs b12088+), the rest on H200. 8 tasks at a time (user, 21:50: trials end fast and the GPU
# sat idle waiting on sandboxes at 4). Jobs lfm3-<suite>-<row>[-<n>].
_LFM3_SAMPLING = "--temp 0.1 --top-k 50 --repeat-penalty 1.1"
_LFM3_DRAFT = ("GGUF_DRAFT_REPO=LiquidAI/LFM3-1.7B-DFlash2-GGUF GGUF_DRAFT=LFM3-1.7B-DFlash2-Q8_0.gguf "
               "LLAMA_ARGS=--spec-type|draft-dflash2|--spec-draft-n-max|15|-fa|on")
_LFM3 = [(f"lfm3-{q.lower().replace('_', '').replace('-', '')}",
          f"GGUF_REPO=LiquidAI/LFM3-1.7B-GGUF GGUF_QUANT={q} {_LFM3_DRAFT} N_CONCURRENT=8 JOB_FLAVOR={fl} "
          f"LLAMA_SAMPLING={_LFM3_SAMPLING.replace(' ', '|')}", 1)
         for q, fl in (("Q8_0", "h200"), ("Q4_K_M", "h200"), ("QAD-Q4_0", "h200"), ("BF16", "h200"), ("NVFP4", "rtx-pro-6000"))]
# FermionResearch/Neutrino-2 (Inkling-2-Mini compressed to 4.8 GB, Fermion's own weight format) on `fermion serve` from
# the fermion-research package (scripts/serve_fermion.sh), RTX PRO 6000, its full 131K context, effort high.
_NEUTRINO = [("neutrino2", "FERMION_MODEL=neutrino-2 FERMION_REPO=FermionResearch/Neutrino-2 REASONING_EFFORT=high "
                           "PI_CONTEXT_WINDOW=131072 N_CONCURRENT=4 JOB_FLAVOR=rtx-pro-6000", 1)]
# Neutrino-2 off the queue (2026-12-24 00:45): 14/18 TB 2.1 trials ended in Pi's "Body Timeout Error" (fermion serve sent
# no bytes for 5 min at effort high, 4 requests per GPU): a broken eval, not the model's level. Re-add once fixed.
SUITES["lfm3-tb21-pi"] = dict(SUITES["mag-tb21-pi"], rows=_LFM3, priority=True)
SUITES["lfm3-deepswe-pi"] = dict(SUITES["mag-deepswe-pi"], rows=_LFM3, priority=True)
# AtomicChat's GLM-5.4 Uncensored GSQ-RCO IQ1_M (user, 2026-12-24 ~09:40: "queue ... (1-bit version) ... at the top of
# the queue"; released 2026-12-23; GLM-5.4 License, Z.AI). 185 GB in 5 parts. Needs llama.cpp with GLM Loop support
# (PR #35707, not in b13119): AtomicChat's tested commit AtomicBot-ai/llama.cpp 2f8813f, built into private
# OpenEvals/llama-cpp-glm54-build. Embedded chat template (--jinja), generation_config sampling (temperature 1.0,
# top-p 0.95). MLA cache ~25 GB per 262k slot, so 4 slots on h200x4. DeepSWE (all 113, 4 jobs; ROW_TASKS) and TB 2.1,
# Pi, priority, submitted first. Jobs glm-<suite>-glm54ac-iq1m[-<n>].
_GLM = [("glm54ac-iq1m", "GGUF_REPO=AtomicChat/GLM-5.4-Uncensored-GSQ-RCO-GGUF GGUF_QUANT=GSQ-RCO-IQ1_M "
         "LLAMA_BUILD_REPO=OpenEvals/llama-cpp-glm54-build LLAMA_BUILD_FILE=llama-server-glm54-2f8813f-sm80-90-120.tgz "
         "N_CONCURRENT=4 JOB_FLAVOR=h200x4 LLAMA_SAMPLING=--temp|1.0|--top-p|0.95", 1)]
SUITES["glm-tb21-pi"] = dict(SUITES["mag-tb21-pi"], rows=_GLM, priority=True)
SUITES["glm-deepswe-pi"] = dict(SUITES["mag-deepswe-pi"], rows=_GLM, priority=True)
# The two Space model requests worth running (user, 2026-12-24 ~10:00): ThinkingCap's NVFP4 build on vLLM (W4A16
# compressed-tensors, tested by bottlecapai on RTX PRO 6000; effort and thinking as tcap-fp8) and GigaChat4 37B-A4B
# (arch gigachat4: GatedDeltaNet + DSA, llama.cpp PR #32767 head b7d68b6e built into OpenEvals/llama-cpp-gigachat4-build;
# the card's server flags: q8_0 KV cache, --reasoning-format deepseek; reasoning on is the template's default;
# temperature 1.0, top_p 0.95 as the card's evals; MTP drafting left off). Noncommercial licence (evals only).
_GIGA = ("GGUF_REPO=ai-sage/GigaChat4-37B-A4B-GGUF LLAMA_BUILD_REPO=OpenEvals/llama-cpp-gigachat4-build "
         "LLAMA_BUILD_FILE=llama-server-gigachat4-b7d68b6-sm80-90-120.tgz LLAMA_SAMPLING=--temp|1.0|--top-p|0.95 "
         "LLAMA_ARGS=-ctk|q8_0|-ctv|q8_0|--reasoning-format|deepseek N_CONCURRENT=4 JOB_FLAVOR=rtx-pro-6000")
_REQ = [("tcap-nvfp4", "VLLM_MODEL=bottlecapai/ThinkingCap-Qwen4-35B-A3B-NVFP4 REASONING_EFFORT=xhigh INTERLEAVED_THINKING=true "
                       "N_CONCURRENT=4 JOB_FLAVOR=rtx-pro-6000", 1),
        ("giga4-q8", f"{_GIGA} GGUF_QUANT=Q8_0", 1),
        ("giga4-q4km", f"{_GIGA} GGUF_QUANT=Q4_K_M", 1)]
SUITES["req-tb21-pi"] = dict(SUITES["mag-tb21-pi"], rows=_REQ, priority=True)
SUITES["req-deepswe-pi"] = dict(SUITES["mag-deepswe-pi"], rows=_REQ, priority=True)
# 2026-12-24: LFM3 Q8_0 TB 2.1 scored 84/88 (board minimum 85): rerun its 4 unscored tasks. FIX_TASKS={row: [tasks]}
# (<scratchpad>/lfm3_tb21_fix.json); job lfm3-tb21-pi-<row>-fix, read last by build_tb_json.py.
SUITES["lfm3-tb21-pi-fix"] = dict(SUITES["lfm3-tb21-pi"], fix=True, fix_prefix="lfm3-tb21-pi")
# Loyal's ternary Muse Glimmer 1.5 checkpoint, at its first (Apache 2.0) upload, pinned in scripts/serve_vllm.sh
# (user, 2026-12-24): reruns ora-puli-deepswe-pi__puli30b-*, which failed on the README checksum; same for TB 2.1.
_PULI = [("puli30b", f"VLLM_MODEL=LoyalAI/Loyal-Puli-30B VLLM_IMAGE=vllm/vllm-openai:nightly-{_VLLM_NIGHTLY} "
          "VLLM_GIT_REPO=https://github.com/vllm-project/vllm.git VLLM_GIT_REF=ae66c5ee7d040930988c1c7800337533844d34e1 "
          f"VLLM_PRECOMPILED_COMMIT={_VLLM_NIGHTLY} VLLM_TOOL_PARSER=muse_glimmer "
          "VLLM_ARGS=--reasoning-parser|muse_glimmer|--language-model-only|--middleware|puli_credit.Credit "
          "PI_CONTEXT_WINDOW=131072 VLLM_MAX_LEN=131072 N_CONCURRENT=4 JOB_FLAVOR=h200", 1)]
SUITES["puli-deepswe-pi"] = dict(SUITES["mag-deepswe-pi"], rows=_PULI, priority=True)
SUITES["puli-tb21-pi"] = dict(SUITES["mag-tb21-pi"], rows=_PULI, priority=True)
# AtomicChat's newer 7.95 GB GSQ-RCO IQ2_XXS_S, which its card recommends over the plain IQ2_XXS that loops in our setup
# (user, 2026-12-23): DeepSWE-113 (4 jobs, ROW_TASKS) and TB 2.1 with Pi, same settings as the other AtomicChat rows.
_AC2 = [("muse15ac-gsqiq2xxss", _AC[0][1].replace("Uncensored-Q8_0", "Uncensored-GSQ-RCO-7950M-IQ2_XXS_S"), 1)]
SUITES["ac2-tb21-pi"] = dict(SUITES["mag-tb21-pi"], rows=_AC2)
SUITES["ac2-deepswe-pi"] = dict(SUITES["mag-deepswe-pi"], rows=_AC2)
SUITES["ctx-ab-pi2"] = dict(env=SUITES["tb41-pi"]["env"], subset="terminal-bench-4.1-50.txt", rows=CTX_AB)


def _kv(s: str) -> dict[str, str]:
    out = {}
    for tok in s.split():
        k, v = tok.split("=", 1)
        out[k] = v.replace("|", " ")
    return out


def gpus(flavor: str | None) -> tuple[str | None, int]:
    m = re.match(r"(h200|rtx-pro-6000)(?:x(\d+))?$", str(flavor or ""))
    return (m.group(1), int(m.group(2) or 1)) if m else (None, 0)


# ---------------------------------------------------------------- build (local, no jobs run)

FAKE_HF = r"""#!/usr/bin/env python3
import json, os, sys
a = sys.argv[1:]
if a[:2] != ["jobs", "run"]:
    sys.exit(0)
a = a[2:]; spec = {"env": {}, "labels": {}, "expose": []}; pos = []; i = 0
while i < len(a):
    x = a[i]
    if x == "--detach": i += 1; continue
    if x in ("--flavor", "--timeout", "--namespace"): spec[x[2:]] = a[i + 1]; i += 2; continue
    if x == "--label": k, v = a[i + 1].split("=", 1); spec["labels"][k] = v; i += 2; continue
    if x == "--expose": spec["expose"].append(int(a[i + 1])); i += 2; continue
    if x == "--secrets-file":
        spec["secrets"] = sorted(l.split("=", 1)[0] for l in open(a[i + 1]) if "=" in l); i += 2; continue
    if x in ("-e", "--env"): k, v = a[i + 1].split("=", 1); spec["env"][k] = v; i += 2; continue
    if x == "--env-file":
        for l in open(a[i + 1]).read().splitlines():
            if "=" in l and not l.startswith("#"):
                k, v = l.split("=", 1); spec["env"][k] = v
        i += 2; continue
    pos = a[i:]; break
spec["image"], spec["command"] = pos[0], pos[1:]
with open(os.environ["GPU_QUEUE_CAPTURE"], "a") as f:
    f.write(json.dumps(spec) + "\n")
print("captured huggingface/000000000000000000000000")
"""


# Rows under 5% on a benchmark's first attempt: their remaining jobs on it go to the end of the queue (user, 2026-12-23).
DEFERRED = json.loads((ROOT / "harbor_hf/benchmarks/deferred_low.json").read_text())


def _bench(cfg: dict) -> str | None:
    return "tb41" if str(cfg.get("subset") or "").startswith("terminal-bench-4.1") else None


def build(suite: str, only: list[str]) -> None:
    cfg = SUITES[suite]
    rows = cfg.get("rows", ROWS)
    # subset None: the profile's default tasks (all of them); TASKS is not set.
    tasks = [t for t in (SUBSETS / cfg["subset"]).read_text().split() if t] if cfg.get("subset") else None
    fix = json.loads(Path(os.environ["FIX_TASKS"]).read_text()) if cfg.get("fix") else None
    row_tasks = json.loads(Path(os.environ["ROW_TASKS"]).read_text()) if cfg.get("row_tasks") else None
    if row_tasks is not None:
        rows = [(k, s, max(p, -(-len(row_tasks[k]) // cfg["max_part"]))) for k, s, p in rows if row_tasks.get(k)]
        # FINE_ROWS={suite: [row, ...]}: rows with no job launched yet, split into jobs of at most FINE_PART (15) tasks
        # so a job's last stragglers hold a GPU for less time (user, 2026-12-23 22:00). Only for rows not started: the
        # parts' task sets change with the count.
        fine = json.loads(Path(os.environ["FINE_ROWS"]).read_text()).get(suite, []) if os.environ.get("FINE_ROWS") else []
        rows = [(k, s, max(p, -(-len(row_tasks[k]) // int(os.environ.get("FINE_PART", 15)))) if k in fine else p)
                for k, s, p in rows]
    if fix is not None:  # max_part: split a long rerun list over several jobs (-fix-<n>)
        rows = [(k, s, -(-len(fix[k]) // cfg["max_part"]) if cfg.get("max_part") else 1) for k, s, _ in rows if fix.get(k)]
    specs = []
    with tempfile.TemporaryDirectory() as tmp:
        (Path(tmp) / "hf").write_text(FAKE_HF)
        os.chmod(Path(tmp) / "hf", 0o755)
        cap = Path(tmp) / "cap.jsonl"
        for key, settings, parts in rows:
            if only and key not in only:
                continue
            for i in range(parts):
                src = fix[key] if fix is not None else (row_tasks[key] if row_tasks is not None else tasks)
                part = src if src is None or parts == 1 else src[i::parts]
                base = {k: os.environ[k] for k in ("HOME", "HF_HOME", "HF_TOKEN") if k in os.environ}
                env = dict(base, **_kv(cfg["env"]), **_kv(settings), **({"TASKS": ",".join(part)} if part is not None else {}),
                           JOB_NAME=(f"{cfg.get('fix_prefix', 'deepswe40-pi')}-{key}-fix" if fix is not None else
                                     f"{suite}-{key}") + (f"-{i + 1}" if parts > 1 else ""),
                           HF_BILL_TO="huggingface", HF_JOBS_NAMESPACE=NS,
                           PATH=f"{tmp}:{os.environ['PATH']}", GPU_QUEUE_CAPTURE=str(cap))
                assert env["TRACES_REPO"].startswith("OpenEvals/"), env["TRACES_REPO"]
                cap.write_text("")
                r = subprocess.run(["bash", "scripts/launch_job.sh"], cwd=ROOT, env=env,
                                   capture_output=True, text=True)
                lines = cap.read_text().splitlines()
                if r.returncode or len(lines) != 1:
                    sys.exit(f"{key}: launch_job.sh failed\n{r.stdout[-2000:]}\n{r.stderr[-2000:]}")
                spec = json.loads(lines[0])
                spec["key"] = key + (f"-{i + 1}" if parts > 1 else "")
                spec["labels"]["queue"] = f"{suite}__{spec['key']}"
                spec["priority"] = bool(cfg.get("priority"))
                spec["defer"] = key in DEFERRED.get(_bench(cfg), {})
                specs.append(spec)
                print(spec["key"], spec.get("flavor"), len(part) if part is not None else "all", "tasks")
    QUEUE_DIR.mkdir(exist_ok=True)
    out = QUEUE_DIR / f"{suite}.json"
    old = json.loads(out.read_text()) if out.exists() and only else []
    keep = [s for s in old if s["key"] not in {s2["key"] for s2 in specs}]
    out.write_text(json.dumps(keep + specs, indent=1))
    print("wrote", out, len(keep + specs), "specs")


# ---------------------------------------------------------------- controller

def _api():
    from huggingface_hub import HfApi
    return HfApi()


def say(*a):
    print(time.strftime("%Y-%m-%d %H:%M:%S"), *a, flush=True)


def load(suites: list[str]) -> list[dict]:
    if os.environ.get("QUEUE_B64"):  # in the controller job: specs without the code archive
        allq = json.loads(zlib.decompress(base64.b64decode(os.environ["QUEUE_B64"])))
        code = {k: v for k, v in os.environ.items() if k.startswith("CODE_B64_")}
        out = [s for name in suites for s in allq[name]]
        for s in out:
            s["env"].update(code)
        return out
    return [s for name in suites for s in json.loads((QUEUE_DIR / f"{name}.json").read_text())]


def snapshot(api):
    jobs = list(api.list_jobs(namespace=NS))
    used = {"h200": 0, "rtx-pro-6000": 0}
    by_queue: dict[str, list] = {}
    for j in jobs:
        q = (j.labels or {}).get("queue")
        if q:
            by_queue.setdefault(q, []).append(j)
        if j.status.stage in ("RUNNING", "SCHEDULING") and counts_toward_caps(j):
            kind, n = gpus(j.flavor)
            if kind:
                used[kind] += n
    return used, by_queue


def counts_toward_caps(job) -> bool:
    # Jobs labelled project=farm don't count toward our GPU caps (user, 2026-12-24 08:40).
    return (job.labels or {}).get("project") != "farm"


def live_gpus(api) -> dict[str, int]:
    """GPUs of the running and scheduling jobs only: ~1 s, where snapshot() lists every past job (~2 min)."""
    used = {k: 0 for k in CAPS}
    for j in api.list_jobs(namespace=NS, status=["RUNNING", "SCHEDULING"]):
        if not counts_toward_caps(j):
            continue
        kind, n = gpus(j.flavor)
        if kind:
            used[kind] += n
    return used


YIELDED: set[str] = set()  # jobs this controller cancelled right after launch to stay under a cap: not tries


def state_of(spec, by_queue) -> str:
    js = sorted((j for j in by_queue.get(spec["labels"]["queue"], []) if j.id not in YIELDED), key=lambda j: j.created_at)
    if not js:
        return "pending"
    last = js[-1].status.stage
    if last in ("RUNNING", "SCHEDULING"):
        return "live"
    # A job killed by the job time limit is not relaunched: a relaunch reruns every task under the same run
    # name and its live sync overwrites the partial results/<run>.json (2026-12-21). Rerun the unscored tasks
    # with a fix suite instead (e.g. tb41-res-fix).
    # Any timeout in the key's history ends it (a later cancelled relaunch must not be relaunched either).
    if any(j.status.stage == "ERROR" and "timeout" in str(getattr(j.status, "message", "") or "").lower() for j in js):
        return "timeout"
    if last == "CANCELED" and spec.get("defer"):
        # Deferred row (DEFERRED) whose job we cancelled to free GPUs (2026-12-23): a relaunch would rerun every task
        # and overwrite the partial results, so it ends here; a first attempt's unscored tasks rerun as a deferred
        # tb41-res-<row>-fix, a later attempt's unfinished tasks keep the earlier attempts only (as after a timeout).
        return "canceled"
    if last in ("ERROR", "CANCELED") and len(js) < MAX_TRIES:  # cancelled: e.g. to get back under a cap
        return "pending"  # relaunch
    return last.lower()


def launch(api, spec) -> str:
    j = api.run_job(image=spec["image"], command=spec["command"], env=spec["env"],
                    secrets={"HF_TOKEN": os.environ["HF_TOKEN"]}, flavor=spec.get("flavor"),
                    timeout=spec.get("timeout", "24h"), labels=spec["labels"],
                    expose=spec.get("expose") or None, namespace=NS)
    return j.id


def cycle(api, specs, dry=False) -> bool:
    used, by_queue = snapshot(api)
    states = {s["labels"]["queue"]: state_of(s, by_queue) for s in specs}
    pending = [s for s in specs if states[s["labels"]["queue"]] == "pending"]
    say(f"H200 {used['h200']}/{CAPS['h200']}  RTX {used['rtx-pro-6000']}/{CAPS['rtx-pro-6000']}  "
        f"queue: {sum(v == 'live' for v in states.values())} live, {len(pending)} pending, "
        f"{sum(v not in ('live', 'pending') for v in states.values())} ended")
    reserved = set()  # GPU kinds a waiting priority job holds back from non-priority jobs
    # Deferred specs (rows under 5% on that benchmark, DEFERRED) go last, and only onto GPU kinds no other spec waits for.
    pending = [s for s in pending if not s.get("defer")] + [s for s in pending if s.get("defer")]
    waiting = {gpus(s.get("flavor"))[0] for s in pending if not s.get("defer")}
    for s in pending:
        kind, n = gpus(s.get("flavor"))
        if kind in reserved and not s.get("priority"):
            continue
        if s.get("defer") and kind in waiting:
            continue
        if kind and used[kind] + n > CAPS[kind]:
            if s.get("priority"):
                reserved.add(kind)
            continue  # a smaller job further down may still fit
        if kind and not dry and used[kind] + n > CAPS[kind] - MARGIN:
            # Near a cap: other controllers and sessions launch into the same caps, so count again right before launching.
            used[kind] = live_gpus(api)[kind]
            if used[kind] + n > CAPS[kind]:
                if s.get("priority"):
                    reserved.add(kind)
                continue
        if dry:
            say("DRY launch", s["labels"]["queue"], s.get("flavor"))
        else:
            jid = launch(api, s)
            say("launched", s["labels"]["queue"], s.get("flavor"), jid)
            if kind and used[kind] + n > CAPS[kind] - MARGIN:
                # Someone else may have launched in the same seconds: never stay over a cap, give our GPUs back.
                time.sleep(5)
                now = live_gpus(api)[kind]
                if now > CAPS[kind]:
                    api.cancel_job(job_id=jid, namespace=NS)
                    YIELDED.add(jid)
                    say("over the cap, cancelled our launch", kind, f"{now}/{CAPS[kind]}", jid)
                    reserved.add(kind)
                    continue
        if kind:
            used[kind] += n
    return bool(pending) or any(v == "live" for v in states.values())


def main() -> None:
    cmd, args = sys.argv[1], sys.argv[2:]
    if cmd == "build":
        build(args[0], args[1:])
    elif cmd == "list":
        for k, s, p in SUITES[args[0]].get("rows", ROWS):
            print(k, p, s)
    elif cmd == "status":
        api = _api()
        _, by_queue = snapshot(api)
        for s in load(args):
            js = sorted(by_queue.get(s["labels"]["queue"], []), key=lambda j: j.created_at)
            print(f"{s['labels']['queue']:40s} {state_of(s, by_queue):10s} {s.get('flavor'):16s} "
                  + " ".join(f"{j.id}:{j.status.stage}" for j in js))
    elif cmd == "run":
        api = _api()
        dry = bool(os.environ.get("DRY_RUN"))
        specs = load(args)
        while cycle(api, specs, dry) and not dry:
            time.sleep(CYCLE)
        say("queue done" if not dry else "dry run done")
    elif cmd == "submit":
        api = _api()
        allq = {name: json.loads((QUEUE_DIR / f"{name}.json").read_text()) for name in args}
        # Jobs refuse a request over ~256 KiB (2026-12-22: "request entity too large" at 275 KB), so send only the
        # specs still to launch or running: finished, timed-out and given-up keys are never launched again anyway.
        _, by_queue = snapshot(api)
        allq = {name: [s for s in q if state_of(s, by_queue) in ("pending", "live")] for name, q in allq.items()}
        # One code archive (same GIT_REF) for every spec, sent once: Jobs refuses an env var over 128 KiB.
        codes = {json.dumps({k: v for k, v in s["env"].items() if k.startswith("CODE_B64_")}, sort_keys=True)
                 for q in allq.values() for s in q}
        assert len(codes) == 1, "specs built from different commits: rebuild them"
        shared = json.loads(codes.pop())
        for q in allq.values():
            for s in q:
                s["env"] = {k: v for k, v in s["env"].items() if not k.startswith("CODE_B64_")}
        packed = base64.b64encode(zlib.compress(json.dumps(allq).encode(), 9)).decode()
        assert len(packed) < 120_000, len(packed)
        print("specs to send:", {name: len(q) for name, q in allq.items()})
        # The controller runs scripts/gpu_queue.py from the specs' own code archive (same GIT_REF), not a second
        # copy: with both, the request reached Jobs' ~256 KiB limit (2026-12-23).
        j = api.run_job(image="python:3.12", flavor="cpu-basic", timeout="72h", namespace=NS,
                        command=["bash", "-c", "pip -q install huggingface_hub && mkdir -p /code && "
                                 "for i in $(seq 0 99); do v=CODE_B64_$i; [ -n \"${!v:-}\" ] || break; printf '%s' \"${!v}\"; done"
                                 " | base64 -d | tar -xJ -C /code "
                                 f"&& python -u /code/scripts/gpu_queue.py run {' '.join(args)}"],
                        env={**shared, "QUEUE_B64": packed,
                             "H200_CAP": str(CAPS["h200"]), "RTX_CAP": str(CAPS["rtx-pro-6000"]), "CYCLE": str(CYCLE)},
                        secrets={"HF_TOKEN": os.environ["HF_TOKEN"]},
                        labels={"gpu-queue-controller": "1", "queue-suites": "_".join(args)[:100]})
        print("controller job", j.id)
    else:
        sys.exit(__doc__)


if __name__ == "__main__":
    main()
