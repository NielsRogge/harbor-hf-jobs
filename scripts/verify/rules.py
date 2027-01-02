"""The standing rules the verify checks apply, in one place (sources: PLAN.md and AGENTS.md; .claude/skills/verify/RULES.md).

Every value here is a rule the user set or a fact about the benchmarks; change it here when the user changes the rule,
and cite the PLAN.md entry next to it. Environment variables named VERIFY_* override the ones that drift often.
"""
from __future__ import annotations

import json
import os
import re
from pathlib import Path

NS = "huggingface"
# 2026-12-28 (user: "Straight to main"): every PR goes into main; the integration branch was retired at 63f8ab15.
WORK_BRANCH = os.environ.get("VERIFY_WORK_BRANCH", "main")
SPACE = "OpenEvals/local-llm-leaderboard"
SPACE_STATIC = "https://openevals-local-llm-leaderboard.static.hf.space/"

# --- 1. GPUs (PLAN.md "Compute rule"; AGENTS.md "Compute and billing") ----------------------------------------------
CAPS = {"h200": 50, "rtx-pro-6000": 15}          # count GPUs, not jobs; RUNNING + SCHEDULING; project=farm excluded
CPU_BUILD_FLAVORS = ("cpu-performance", "cpu-xl")  # llama.cpp / vLLM builds run on CPU (PLAN 2026-12-25 21:25)
# The consolidated controller's fixed sources (PLAN 2026-12-23 21:38 onwards): peg/ac2, ora-puli, puli15 TB 2.1; the
# fourth is our own dry source, which changes at every swap.
FIXED_SOURCES = {
    "6b2be735b24e6835cb61c852": "peg/ac2",
    "6b2c399f1ba84414f28d12b1": "ora-puli",
    "6b2d55f0b24e6835cb64cf85": "puli15 TB 2.1",
}
if os.environ.get("VERIFY_FIXED_SOURCES"):  # "id:name,id:name"
    FIXED_SOURCES = dict(x.split(":", 1) for x in os.environ["VERIFY_FIXED_SOURCES"].split(","))
N_SOURCES = 4
# Diagnostic suites: runs no board or index reads (PerceptionBench pilot, user 2026-12-31 ~08:50 UTC: "Fifth code source, at
# the front of the queue"). One extra dry source may carry them, and only them, at its own GIT_REF (1.3: N_SOURCES + 1 then).
# The worth-running and queue-order checks (2.1, 2.2, 2.7, 2.8) skip their specs; their results go to private OpenEvals
# datasets, never to a board. Scored nowhere in this repo.
DIAGNOSTIC_SUITES = r"^(pb|om|hle)-"  # hle-: HLE-Diamond pilot (user 2027-01-01); om-: AA-Omniscience on the Qwen4 quants (user 2026-12-31)
N_DIAGNOSTIC_SOURCES = 1  # at most this many extra dry sources, each with diagnostic suites only
QUEUE_DEPTH_H = 8.0  # hours of launchable work per GPU kind at the full cap (PLAN 2026-12-27 09:08 "QUEUE DEPTH")
# Approved fillers when the queue runs dry (AGENTS.md "Use all allowed compute"; PLAN 2026-12-25 22:00, 2026-12-27 09:08).
FILLERS = (
    "2nd/3rd attempts (DeepSWE-113 + TB 2.1) for index top-30 rows that lack them (REPEAT_TOP30*, scripts/queue_suites.py)",
    "TB 4.1 first attempts for index rows with TB 2.1 >= 20% and no TB 4.1 run (gap-tb41-pi / gap2-tb41-pi)",
    "fix suites for unscored tasks (24 h limits, sandbox deaths, verifier timeouts)",
    "TB 4.1 2nd/3rd attempts (rep2-tb41-pi / rep3-tb41-pi) for rows shown by default (3-attempt board, user 2026-12-30 ~22:15)",
    "missing benchmark/quant pairs of rows already on the boards",
    "AutomationBench with Pi (ab-pi-top30) for top-30 rows without it",
)
# Idle rule (PLAN 2026-12-27 01:55, refining the 2026-12-26 22:24 overnight sweep).
IDLE_WINDOW_MIN = 45
AGENT_GRACE_MIN = 30
SERVER_GRACE_MIN = 20  # a job younger than this may still be loading its model
BUSY_SHARE_WARN = 0.45  # 60-80% is normal for agentic evals (PLAN 2026-12-26 19:42); flag only a much lower share

# --- 2. Worth running (PLAN 2026-12-23 15:00 / 16:10, 2026-12-24 09:10, 2026-12-25 20:10 / 20:40) ----------------------
LOW_SCORE = 0.05          # mean reward under 5%
FIRST_ATTEMPT_FRACTION = 0.5  # ... once half of the benchmark's tasks are scored (first attempts)
LATER_ATTEMPT_MIN_TASKS = 25  # ... after 25+ scored tasks (later attempts)
SMALL_MODEL_GB = 16.0     # weights <= ~16 GB: small model, its first attempt runs to the end
BENCH_TASKS = {"deep-swe": 113, "terminal-bench-2-1": 88, "terminal-bench": 50}
TOP_N = 30                # repeats and AutomationBench only for the live index top 30
TOP_MARGIN = 5            # ranks 31-35 keep repeats already queued (INFO); >= 36: pending repeats FAIL (PLAN 2026-12-27 12:04)
#   Repeats for a row near the cutoff are what decide whether it belongs in the top 30, so a row that slipped to 31-35
#   after its repeats were queued keeps them. New repeats are still queued only for the top 30; verify can't tell a new
#   pending spec from one queued while the row was in, so the margin is by rank alone.
# v0.3 preview top-30 rows given repeats on 2026-12-29 ~22:30 (= scripts/queue_suites.py REPEAT_TOP30_V03 + tcap-nvfp4-xhigh;
# tests/test_top30_filler_1229.py keeps them equal).
V03_TOP30_FILL = ("hy41acu-adq5q4", "swift-fp8-xhigh", "qwen4ud35-q4kxl", "tcap-nvfp4-xhigh", "qwen4ud35-iq3s",
                  "muse15ac-iq2xxsrm", "qwen4ud35-iq2xs", "muse15ac-gsqiq2xxss", "nanb43-bf16v", "flint-q4", "puli15")
# 3-attempt coverage of the rows shown by default (user 2026-12-30 ~22:15; scripts/queue_suites.py COV3_*; tests keep these equal
# to the suites' rows): the rows added 2026-12-30, and every row with TB 4.1 attempts 2-3 queued.
COV3_NEW_ROWS = ("nemoflash-mxfp4", "gemma426-q4kxl", "muse15ora-2p5v2", "hy41gsq-iq2xxs", "hy41gsq-iq2s", "muse15ora-1p9or",
                 "nemoexl3-2p12", "nemoexl3-3p12", "gemma426qat-q4kxl",  # these three: user 2026-12-31 ~13:15
                 # Space requests with >= 20 likes (user 2026-12-31 ~15:30; scripts/queue_suites.py SPR_ROWS)
                 "ornith15-q4km", "bonsai25-q20", "minicpm5-q4km", "sparkx26-q4km", "ling3t-q6k",
                 "cascade3-lfq4kxl", "glm53f-q2kxl",  # these two: user 2026-12-31 ~15:15
                 "dory2-4b-bf16-loop4",  # user 2026-12-31 ~14:50
                 "qwen4ora-3p5",  # user 2026-12-31 ~17:45: "add Ora 3.5bpw only"
                 "qwen4ora-2p6v2")  # user 2027-01-01 ~20:30: "add Ora's v2 2.6bpw as a new row"
COV3_TB41_ROWS = ("dsf-q2kxl-max", "dsfgsq-iq1m-max", "dsf-iq1s-max", "hy41acu-adq5q4", "nanb43-bf16v",  # nemo-q4-gt-max: user drop 12-31
                  "puli15", "qwen4ud35-iq3s", "qwen4ud35-iq2xs", "muse15ac-gsqiq2xxss", "nemogsq-iq2xxs-max", *COV3_NEW_ROWS)
# TB 4.1 specs of these rows may be queued before their TB 2.1 score exists (2.3: INFO while none exists; the 20% rule applies
# once it does). Their per-row GPU-hours above GPU_HOURS_ASK are user-approved (2.7: INFO).
COV3_TB41_EARLY = {k: "3-attempt coverage, user 2026-12-30 ~22:15" for k in COV3_NEW_ROWS + ("nemogsq-iq2xxs-max",)}
GPU_HOURS_APPROVED = {k: "3-attempt coverage of rows shown by default: user 2026-12-30 ~22:15" for k in COV3_TB41_ROWS}
# Exceptions to the top-30 rule, by suite: rows the user approved outside the top 30 (verify 2.2 shows them as INFO).
TOP30_EXCEPTIONS = {
    # AutomationBench for the index-vs-VRAM Pareto frontier rows outside the top 30 (user, 2026-12-27 ~13:40: "yes, queue
    # them"; scripts/queue_suites.py AB_FRONTIER). LFM3 1.7B (also on the frontier) is not approved. The suite's Ora rows
    # (muse15ora-3p1 / -2p5, added ~14:05) are top-30 rows and pass by rank, so they are not listed here.
    "ab-pi-frontier": ("puli15", "muse15ac-gsqiq2xxss", "muse15mag-iq2xxs", "muse15ac-iq2xxsrm"),
    # AutomationBench for every other RANKED local index row (user, 2026-12-27 ~19:50: "AutomationBench for the remaining
    # rows, then new models"; scripts/queue_suites.py AB_REST). "*" = any row ranked on the live index; an unranked row
    # (or one that drops off the ranking) is not excepted.
    "ab-pi-rest": "*",
    # Effort reruns (user, 2026-12-27 ~20:45; scripts/queue_suites.py EFFORT_FAMILIES): one attempt at the model's top
    # reasoning effort for every ranked row of NemoChonk, DeepSeek-V4.1-Flash, Qwen4 and Inkling 2 Mini. Their rows are
    # effort twins (<row>-max / -xhigh, api-qwen4-xhigh2): excepted when the BASE row is ranked on the live index.
    "effort-nemo-deepswe-pi": "*", "effort-nemo-tb21-pi": "*", "effort-dsf-deepswe-pi": "*", "effort-dsf-tb21-pi": "*",
    "effort-qwen4-deepswe-pi": "*", "effort-qwen4-tb21-pi": "*",
    "effort-inkling-deepswe-pi": "*", "effort-inkling-tb21-pi": "*",
    # Attempts 2 and 3 on DeepSWE / TB 2.1 at the top effort (user, 2026-12-28 ~13:35: "we want repeated attempts of models
    # on DeepSWE + TB 2.1 before we want repeated attempts on AutomationBench"; scripts/queue_suites.py REPEAT_TOP30_EFF):
    # effort twins whose BASE row is in the live top 30 ("top30-twin"; not every ranked row).
    "rep2top-deepswe-pi": "top30-twin", "rep2top-tb21-pi": "top30-twin",
    "rep3top-deepswe-pi": "top30-twin", "rep3top-tb21-pi": "top30-twin",
    # Index v0.3 top-30 filler (2026-12-29 ~22:30, autonomous overnight fill within FILLERS #1; scripts/queue_suites.py
    # REPEAT_TOP30_V03): DeepSWE / TB 2.1 attempts 2 and 3 for kept local rows in the v0.3 preview's top 30 with one attempt,
    # plus ThinkingCap NVFP4 xhigh's 3rd (#20 on v0.3). The live index is still v0.2, which ranks them below 30.
    **{f"rep{a}-{b}-pi": V03_TOP30_FILL for a in (2, 3) for b in ("deepswe", "tb21")},
    # 2026-12-30 ~19:40 queue filler (user ~17:40, rows shown by default; scripts/queue_suites.py FILL_1230_REP / _TB21):
    # DeepSWE / TB 2.1 attempts 2 and 3 for v0.3-ranked rows below the live v0.2 top 30 (Sabi-Noema 1.5 Q8_0 #20, LFM3-1.7B
    # QAD-Q4_0 #27 on the v0.3 preview, TB 2.1 only).
    **{f"rep{a}fill-deepswe-pi": ("sabi15-q8",) for a in (2, 3)},
    **{f"rep{a}fill-tb21-pi": ("sabi15-q8", "lfm3-qadq40") for a in (2, 3)},
    # 2026-12-30 ~21:40 (user ~21:15, provisional rows; scripts/queue_suites.py PROV_1230_*): the top-effort twins of the
    # provisional v0.3-ranked rows nvfp4 (#17) and inkling-q4 (#22): nvfp4-xhigh's DeepSWE attempt-1 fix (5 tasks) and both
    # twins' DeepSWE / TB 2.1 attempts 2-3. The twins replace their high rows in the ranking once published.
    "prov1230-deepswe-pi-a1": ("nvfp4-xhigh",),
    **{f"rep{a}prov-{b}-pi": ("nvfp4-xhigh", "inkling-q4-xhigh") for a in (2, 3) for b in ("deepswe", "tb21")},
    # 2026-12-30 ~22:15 (user: "Yes, queue it all including the Qwen4 repeats"; scripts/queue_suites.py COV3_*): three
    # attempts on all four benchmarks for every row shown by default. DeepSWE / TB 2.1 / AutomationBench attempts 2-3 of the
    # rows added 2026-12-30 (unranked until their attempt 1 lands), TB 4.1 attempts 2-3 (rows in COV3_TB41_ROWS), and the Qwen4
    # API repeats (CPU, launched by hand).
    **{f"rep{a}cov3-{b}-pi": COV3_NEW_ROWS for a in (2, 3) for b in ("deepswe", "tb21")},
    **{f"ab-pi-rep{a}cov3": COV3_NEW_ROWS for a in (2, 3)},
    **{f"rep{a}cov3gsq-{b}-pi": COV3_NEW_ROWS for a in (2, 3) for b in ("deepswe", "tb21")},
    **{f"ab-pi-rep{a}cov3gsq": COV3_NEW_ROWS for a in (2, 3)},
    **{f"rep{a}cov3-tb41-pi": COV3_TB41_ROWS for a in (2, 3)},
    **{f"rep{a}apiq4-{b}-pi": ("api-qwen4-xhigh2",) for a in (2, 3) for b in ("deepswe", "tb21")},
    "rep2cov3-deepswe-pi-fix": ("hy41acu-adq5q4", "puli15"),  # DeepSWE attempt-2 fixes (108 and 109 of 113 graded)
    # DeepSWE fixes of kept rows' short attempts (2026-12-31 00:38 check; scripts/queue_suites.py DS_FIX_1231).
    "ora2-deepswe-pi-fix": ("muse15ora-2p5v2",), "rep3kept-deepswe-pi-fix": ("flint-q4",), "rep2kept-deepswe-pi-fix": ("nanb43-bf16v",),
    # nemoflash-mxfp4's DeepSWE attempt-1 fix (109 of 113 graded; scripts/queue_suites.py DS_FIX_1231B).
    "nfg-deepswe-pi-fix": ("nemoflash-mxfp4",),
    # DeepSWE fixes of kept rows' short repeat attempts (2026-12-31 21:38 check; scripts/queue_suites.py DS_FIX_1231C).
    "rep2prov-deepswe-pi-fix": ("inkling-q4-xhigh",), "rep3prov-deepswe-pi-fix": ("inkling-q4-xhigh",),
    "rep3ud35-deepswe-pi-fix": ("qwen4ud35-iq3s",),
    # TB 2.1 fixes of kept rows' short later attempts (2026-12-31 03:38 check; scripts/queue_suites.py TB21_FIX_1231).
    "rep2kept-tb21-pi-fix": ("flint-q4", "qwen4ud35-iq3s"), "rep3kept-tb21-pi-fix": ("lfm3-qadq40",),
    # Fixes of four short attempts (2027-01-01 06:38 check; scripts/queue_suites.py DS_FIX_0101 / TB21_FIX_0101).
    "spr-deepswe-pi-fix": ("ornith15-q4km",), "rep3nfg-deepswe-pi-fix": ("nemoflash-mxfp4",),
    "rep3nanb-deepswe-pi-fix": ("nanb43-bf16v",), "rep3gsq-tb21-pi-fix": ("muse15ac-gsqiq2xxss",),
    # glm53f-q2kxl's DeepSWE attempt-1 fix (2027-01-01 ~14:00; scripts/queue_suites.py DS_FIX_0101B).
    "c3g-deepswe-pi-fix": ("glm53f-q2kxl",),
    # cascade3-lfq4kxl's DeepSWE attempt-3 fix (2027-01-02; scripts/queue_suites.py DS_FIX_0102).
    "rep3c3-deepswe-pi-fix": ("cascade3-lfq4kxl",),
    # api-dsf-max's DeepSWE rerun of the 105 tasks lost to provider 429s (2026-12-27 21:38 check).
    "effort-dsf-deepswe-pi-fix": "*",
    "effort-dsf-tb21-pi-fix": "*",
    # nemo-q4-gt-max's TB 2.1 rerun of the 4 tasks lost to the 02:31 llama-server segfault (2026-12-28 06:08 verify).
    "effort-nemo-tb21-pi-fix": "*",
    # nemo-q8-gt-max's DeepSWE rerun of the 5 tasks lost to a sandbox death and the 04:35 llama-server segfault (2026-12-28).
    "effort-nemo-deepswe-pi-fix": "*",
    # swift-fp8-xhigh's DeepSWE rerun of the 4 tasks lost to sandbox deaths (2026-12-28 18:38 check).
    "effort-qwen4-deepswe-pi-fix2": "*",
    # AutomationBench into the index (user, 2026-12-28 ~12:05; scripts/queue_suites.py AB_IDX_TOP / AB_EFF): top-effort reruns of
    # the rows that ran at high, and attempts 2 and 3, for every ranked row (twins excepted when their base row is ranked).
    "ab-pi-eff": "*", "ab-pi-rep2": "*", "ab-pi-rep3": "*",
    # The same attempts run per domain (2026-12-30 ~08:30, user ~08:05 "Ok"; scripts/queue_suites.py AB_DOMAIN_FIX /
    # AB_SPLIT_ROWS): one-domain fix jobs of running repeats, and the split new attempts 2-3 (ab-pi-rep<n>-split).
    "ab-pi-rep2-fix": "*", "ab-pi-rep3-fix": "*", "ab-pi-rep2-split": "*", "ab-pi-rep3-split": "*",
    # AutomationBench for the ranked API rows (user, 2026-12-28 ~19:15: "yes we can queue CPU jobs for the API ones (you have
    # my OK)"; scripts/queue_suites.py AB_API): attempt 1 at the ranked effort.
    "ab-pi-api": "*",
    # Mistral 5 Flash Preview API row (user request 2026-12-29 ~18:45: "launch a CPU (API) eval"; scripts/queue_suites.py
    # NFP_ROWS): AutomationBench attempt 1 with its first DeepSWE / TB 2.1 attempts, before it is ranked. CPU only.
    "ab-pi-nfp": ("api-nemoflash-preview",),
    # Its attempts 2 and 3 (user, 2026-12-29 ~19:20: "Yes, run attempts 2 and 3"; scripts/queue_suites.py rep<n>nfp-*,
    # ab-pi-rep<n>nfp): DeepSWE, TB 2.1 and AutomationBench, before the row is ranked. CPU only.
    **{s: ("api-nemoflash-preview",) for a in (2, 3)
       for s in (f"rep{a}nfp-deepswe-pi", f"rep{a}nfp-tb21-pi", f"ab-pi-rep{a}nfp")},
    # Their fix runs (2026-12-29 21:38 check: trials lost to an npm 404 at Pi install; attempt 1's 4 unscored DeepSWE tasks).
    "nfp-deepswe-pi-fix": ("api-nemoflash-preview",),
    **{f"rep{a}nfp-{b}-pi-fix": ("api-nemoflash-preview",) for a in (2, 3) for b in ("deepswe", "tb21")},
    # TB 4.1 first attempts for ranked rows with TB 2.1 >= 20% and none yet (2026-12-28 coverage matrix).
    "gap3-tb41-pi": "*",
    # TB 4.1 attempts 2 and 3 of dsfgsq-iq1m, whose max twin is ranked in the top 30 (2026-12-29 15:38 check, H200 filler in
    # the TB 4.1 stage; scripts/queue_suites.py REPEAT_TB41_FILL): a lower-effort row whose top-effort twin is in the top 30.
    "rep2b-tb41-pi": "top30-base", "rep3b-tb41-pi": "top30-base",
    # TB 4.1 attempts 1-3 for the top API rows at top effort (user, 2026-12-30 ~08:15: "can we benchmark the top API models we
    # have on TB 4.1 too?"; scripts/queue_suites.py APITOP_TB41 / APITOP_TB41_REPS). CPU only.
    "apitop-tb41-pi": ("api-dsf-max", "api-nemoflash-preview", "api-qwen4-xhigh2"),
    **{f"rep{a}apitop-tb41-pi": ("api-dsf-max", "api-nemoflash-preview", "api-glm54", "api-qwen4-xhigh2") for a in (2, 3)},
    # Inkling 2 Mini API's TB 4.1 attempt 3 (user 2027-01-01 ~12:15: "run Inkling attempt 3 only"; cap $60). CPU only.
    "rep3apiink-tb41-pi": ("api-inkling",),
    # TB 4.1 output-cap reruns (user 2027-01-01 ~16:15: "I would only do capped-run reruns on Terminal-Bench 4.1 (skip
    # GLM-5.4)"; scripts/queue_suites.py CAPFIX_TB41_TASKS): the capped trials of these rows' 32k attempts, once each at 128k.
    "capfix-tb41-a1": ("qwen4ud35-iq2xs", "dsf-iq1s", "dsfgsq-iq1m"),
    "capfix-tb41-a2": ("dsfgsq-iq1m",), "capfix-tb41-a3": ("dsfgsq-iq1m",),
    **{f"capfix-tb41-api-a{a}": ("api-dsf-max",) for a in (1, 2, 3)},  # CPU only
}
# New request rows with AutomationBench queued in ab-pi-rest before they are ranked (scripts/queue_suites.py AB_REST_REQUESTS).
AB_REST_REQUESTS = {
    "hy41acu-adq5q4": "AtomicChat Hy4.1-flash Uncensored: user request 2026-12-27 ~21:15 (DeepSWE + TB 2.1 + AutomationBench)",
}
# Unsloth Dynamic v3.5 Qwen4 rows (user request 2026-12-28 ~17:40; scripts/queue_suites.py UD35_ROWS): AutomationBench
# attempts 1-3 (ab-pi-ud35, ab-pi-rep2, ab-pi-rep3) and the TB 4.1 first attempt (ud35-tb41-pi) are user-approved while they
# are unranked or below the top 30 (2.2), and TB 4.1 is queued before their TB 2.1 score exists (2.3: INFO, not WARN, while
# none exists; the 20% rule applies once it does).
UD35_ROWS = {k: "Unsloth Dynamic v3.5 Qwen4 quant: user request 2026-12-28 ~17:40"
             for k in ("qwen4ud35-iq2xs", "qwen4ud35-iq3s", "qwen4ud35-q4kxl")}
UD35_SUITES = ("ab-pi-ud35", "ab-pi-rep2", "ab-pi-rep3", "ud35-tb41-pi")
# New rows of 2026-12-29 (user request ~18:15: ISTA-DASLab Hy4.1-flash GSQ-RCO and Unsloth Gemma 4 31B quants, "after everything
# queued now"; scripts/queue_suites.py NEW1229_ROWS): their AutomationBench attempt 1 (ab-pi-new1229) is user-approved while
# they are unranked (2.2). Their tiers (new1229, cov3gsq, tb41-gsq) are the last in QUEUE_ORDER.
NEW1229_ROWS = {k: "new row: user request 2026-12-29 ~18:15" for k in ("hy41gsq-iq2xxs", "hy41gsq-iq2s", "gemma4-q4kxl",
                                                                        "gemma4-iq3xxs")}
NEW1229_SUITES = ("ab-pi-new1229",)
# Ora 2.5bpw v2 (user request 2026-12-30 ~17:30, Space discussion #125; scripts/queue_suites.py ORA2_ROWS): its AutomationBench
# attempt 1 (ab-pi-ora2) is user-approved while it is unranked (2.2). Tier "ora2" comes right after "ud35" in QUEUE_ORDER.
ORA2_ROWS = {"muse15ora-2p5v2": "Ora 2.5bpw v2 (file replaced 2026-12-28): user request 2026-12-30 ~17:30, discussion #125",
             # Ora 1.9bpw-OR EXL3 (scripts/queue_suites.py ORA19_ROWS): its attempt 1 (ab-pi-ora19) too, tier "ora2".
             "muse15ora-1p9or": "Ora 1.9bpw-OR EXL3: user request 2026-12-30, TabbyAPI build approved 2026-12-31 ~08:30"}
ORA2_SUITES = ("ab-pi-ora2", "ab-pi-ora19")
# Two new local rows (user request 2026-12-30 ~17:50: "We can queue the NemoChonk-Flash and Gemma 4 26B-A4B GGUFs";
# scripts/queue_suites.py NFG_ROWS): their AutomationBench attempt 1 (ab-pi-nfg) is user-approved while they are unranked
# (2.2). Tier "nfg" comes right after "ora2" in QUEUE_ORDER.
NFG_ROWS = {k: "new row: user request 2026-12-30 ~17:50" for k in ("nemoflash-mxfp4", "gemma426-q4kxl")}
NFG_SUITES = ("ab-pi-nfg",)
# Three more new rows in tier "nfg" (user, 2026-12-31 ~13:15: "yes, add both sizes and the Gemma QAT"; scripts/queue_suites.py
# NGQ_ROWS): turboderp's NemoChonk-Nano EXL3 2.12 / 3.12 bpw on TabbyAPI and Unsloth's Gemma 4 26B-A4B QAT UD-Q4_K_XL. Their
# AutomationBench attempt 1 (ab-pi-ngq) is user-approved while they are unranked (2.2), as ab-pi-nfg's.
NFG_ROWS.update({k: "new row: user request 2026-12-31 ~13:15" for k in ("nemoexl3-2p12", "nemoexl3-3p12", "gemma426qat-q4kxl")})
NFG_SUITES = ("ab-pi-nfg", "ab-pi-ngq")
# Five Space-request rows in tier "nfg" after the ngq suites (user, 2026-12-31 ~15:30: "models of
# https://huggingface.co/spaces/OpenEvals/local-llm-leaderboard/discussions?status=open&sort=reactions (I would only do models
# with at least 20 likes on the model repo which havent been evaluated yet)"; an exception to "no new model rows" for these
# rows only; scripts/queue_suites.py SPR_ROWS). Their AutomationBench attempt 1 (ab-pi-spr) is user-approved while unranked (2.2).
SPR_ROWS = ("ornith15-q4km", "bonsai25-q20", "minicpm5-q4km", "sparkx26-q4km", "ling3t-q6k")
NFG_ROWS.update({k: "new row: user request 2026-12-31 ~15:30 (Space requests, >= 20 likes)" for k in SPR_ROWS})
NFG_SUITES = ("ab-pi-nfg", "ab-pi-ngq", "ab-pi-spr")
# Two more new rows in tier "nfg" (user, 2026-12-31 ~15:15: "netprojects/Nemotron-Labs-Cascade-3-30B-A3B-GGUF",
# "unsloth/GLM-5.3-Flash-GGUF"; scripts/queue_suites.py C3G_ROWS): NetProjects' LayerFit-Q4_K_XL of Nemotron Labs Cascade 3
# 30B-A3B and Unsloth's UD-Q2_K_XL of GLM-5.3-Flash. Their AutomationBench attempt 1 (ab-pi-c3g) is user-approved while they
# are unranked (2.2), as ab-pi-ngq's.
NFG_ROWS.update({k: "new row: user request 2026-12-31 ~15:15" for k in ("cascade3-lfq4kxl", "glm53f-q2kxl")})
NFG_SUITES = ("ab-pi-nfg", "ab-pi-ngq", "ab-pi-spr", "ab-pi-c3g")
# One more new row in tier "nfg" after the c3g suites (user, 2026-12-31 ~14:50: "yes, build the fork and add Dory at 4 loops";
# scripts/queue_suites.py DORY_ROWS): NVIDIA Nemotron Labs Dory2.0 4B BF16 at 4 loops on the card's llama.cpp fork. Its
# AutomationBench attempt 1 (ab-pi-dory) is user-approved while it is unranked (2.2), as ab-pi-nfg's.
NFG_ROWS.update({"dory2-4b-bf16-loop4": "new row: user request 2026-12-31 ~14:50"})
NFG_SUITES = ("ab-pi-nfg", "ab-pi-ngq", "ab-pi-spr", "ab-pi-c3g", "ab-pi-dory")
# One more in tier "nfg" after the dory suites (user, 2026-12-31 ~17:45: "Skip the forks and uncensored, add Ora 3.5bpw only";
# scripts/queue_suites.py O35_ROWS): Ora's Qwen4 3.5bpw v2 GGUF, a 2026-12-28 request row switched back on. Its AutomationBench
# attempt 1 (ab-pi-o35) is user-approved while it is unranked (2.2), as ab-pi-nfg's.
NFG_ROWS.update({"qwen4ora-3p5": "new row: user request 2026-12-31 ~17:45"})
NFG_SUITES = ("ab-pi-nfg", "ab-pi-ngq", "ab-pi-spr", "ab-pi-c3g", "ab-pi-dory", "ab-pi-o35")
# And one after the o35 suites (user, 2027-01-01 ~20:30: "yes, add Ora's v2 2.6bpw as a new row"; scripts/queue_suites.py
# O26_ROWS): Ora's Qwen4 2.6bpw v2 GGUF, served as qwen4ora-3p5. Its AutomationBench attempt 1 (ab-pi-o26) is user-approved
# while it is unranked (2.2), as ab-pi-nfg's.
NFG_ROWS.update({"qwen4ora-2p6v2": "new row: user request 2027-01-01 ~20:30"})
NFG_SUITES = ("ab-pi-nfg", "ab-pi-ngq", "ab-pi-spr", "ab-pi-c3g", "ab-pi-dory", "ab-pi-o35", "ab-pi-o26")
# Basalt and Strata as full rows (coordinator 2027-01-02, on the user's "Do what you think is best" after the engine probes;
# scripts/queue_suites.py BSL_ROWS / STR_ROWS): their AutomationBench attempt 1 (ab-pi-bsl, ab-pi-str) is approved while they
# are unranked (2.2). Basalt's first attempts are in tier "nfg" after the o26 suites, Strata's in tier "strata", last.
NFG_ROWS.update({"basalt-muse15-stq3p50": "new row: Basalt full row, coordinator 2027-01-02 (user delegated)",
                 "strata-qwen4-balanced": "new row: Strata full row, coordinator 2027-01-02 (user delegated)"})
NFG_SUITES = ("ab-pi-nfg", "ab-pi-ngq", "ab-pi-spr", "ab-pi-c3g", "ab-pi-dory", "ab-pi-o35", "ab-pi-o26", "ab-pi-bsl", "ab-pi-str")
# Gemma 4 12B QAT, Google's official Q4_0 GGUF (user, 2027-01-02 ~09:45: "Lets use Googles one"; scripts/queue_suites.py
# G12Q_ROWS): its AutomationBench attempt 1 (ab-pi-g12q) is user-approved while it is unranked (2.2). Its first attempts are in
# tier "nfg" after the bsl suites; its TB 4.1 (g12q-tb41-pi) in "tb41", off (G12Q_TB41_GATE, OFF_KEYS) until TB 2.1 >= 20%.
NFG_ROWS.update({"gemma412qat-q40": "new row: user request 2027-01-02 ~09:45"})
NFG_SUITES = NFG_SUITES + ("ab-pi-g12q",)
# Hy4.1-flash Uncensored's AutomationBench attempts 2 and 3 (user, 2026-12-30 ~07:45: "Yes to all"; scripts/queue_suites.py
# AB_REP_1230_ROWS): user-approved while the row is outside the live top 30 (v0.2 #32; v0.3 preview #16) (2.2).
AB_REP_1230_ROWS = {"hy41acu-adq5q4": "AutomationBench attempts 2-3: user approval 2026-12-30 ~07:45 (v0.3 top 30)"}
AB_REP_1230_SUITES = ("ab-pi-rep2", "ab-pi-rep3", "ab-pi-rep2-split", "ab-pi-rep3-split")  # -split: per domain
TB41_MIN_TB21 = 20.0      # TB 4.1 only for rows with TB 2.1 >= 20%
N_CONCURRENT = 4          # every Harbor eval job (user 2026-12-26 19:42)
AB_SLOTS = 6              # AutomationBench: 6 domains x 1 task (scripts/queue_suites.py AB_SLOTS)
# API requests per CPU job by provider, where a row's spec sets more than N_CONCURRENT (no GPU slots involved):
# primeintellect 6 (user 2026-12-30 ~09:55, DeepSeek API TB 4.1 via primeintellect: queue_suites.APITOP_TB41_PROVIDER, the
# AutomationBench API specs' 6 requests per job)
API_PROVIDER_SLOTS = {"primeintellect": "6"}
# AA-Omniscience on the index's local quants (queue suite om-index, scripts/queue_suites.py _om): text-only short answers, so
# more slots with less context each (llama.cpp 12 x LLAMA_CTX 81,920; vLLM 16). User approval 2026-12-31 ~17:20 UTC ("yes,
# queue the om-index jobs", answering a question that named 12-16 concurrent requests per job). These suites only (2.5).
# om-index2 (user 2027-01-01 ~11:30, the ranked local rows om-index leaves out) has the same terms; its TabbyAPI (EXL3) rows get
# llama.cpp's 12 x 81,920 (TABBY_CTX), as TabbyAPI also allocates its KV cache up front.
# om-index3 / om-hidden (user 2027-01-02 ~12:45, the 8 ranked rows without a score and 4 hidden rows) have the same terms.
OM_INDEX_SUITES = ("om-index", "om-index2", "om-index3", "om-hidden")
OM_INDEX_SLOTS = {"llama.cpp": "12", "vllm": "16", "tabbyapi": "12"}
GPU_HOURS_ASK = 300       # more than ~300 GPU-h of queued work for one row needs the user (H200-h)
PROBE_TOK_S = 20.0        # a new engine must serve >= ~20 tok/s per request at 4 in flight

# Rows that must not run, beyond the repo's OFF_KEYS / OFF_QUEUE (scripts/queue_suites.py). Regex on the row key.
OFF_ROWS = {
    r"^glm54ac-iq1m$": "GLM-5.4 Uncensored IQ1_M: user, 2026-12-24 14:25 (leave off the queue)",
    r"^muse15np-lfq5km$": "netprojects Muse LayerFit-Q5_K_M: user, 2026-12-24 10:25 (off the queue)",
    r"^hy41ag-": "AngelSlim Hy4.1 GGUF: wait for merged llama.cpp support (user, 2026-12-27 09:20)",
    # User 2026-12-28 ~12:05: "We should also stop adding more models, like https://huggingface.co/chleba/breadchonk-nano-95b
    # (absolutely no need to evaluate that one)": the 2026-12-28 request rows are off (scripts/queue_suites.py RQ_1228_OFF).
    r"^breadchonk-": "breadchonk-nano-95b: dropped by the user (2026-12-28 ~12:05, no need to evaluate it)",
    # qwen4ora-3p5 is back on (user 2026-12-31 ~17:45: "add Ora 3.5bpw only"; queue_suites.RQ_1228_BACK).
    r"^(sabi15-q4km|muse15hadrian-iq3s|qwen4sl-nvfp4|qwen4gqx-nvfp4fp8)$":
        "2026-12-28 request rows: off, no new models (user 2026-12-28 ~12:05)",
}
OFF_KEYS_EXTRA = {
    r"^ora-puli-(tb21|deepswe)-pi__puli30b": "Loyal-Puli-30B later revision (No Anthropic Licence): never relaunch",
    r"^n2-deepswe-pi__": "Neutrino-2 DeepSWE stopped by the user (2026-12-27 09:20)",
    # user 2027-01-01 ~14:05 ("Just set a score of 0 for those small models"): DeepSWE stopped, scored 0 for the rest
    r"^(spr|rep2cov3|rep3cov3)-deepswe-pi__(minicpm5-q4km|sparkx26-q4km|ling3t-q6k)-": "DeepSWE stopped and set to 0 by the user (2027-01-01 ~14:05)",
    # user 2027-01-01 ~16:40 ("yes, set Dory 2's DeepSWE to 0 too"): the same for Dory2.0 4B at 4 loops
    r"^(dory|rep2cov3|rep3cov3)-deepswe-pi__dory2-4b-bf16-loop4-": "DeepSWE stopped and set to 0 by the user (2027-01-01 ~16:40)",
    # coordinator 2027-01-02 (user delegated): Ling-3.0-tiny's AutomationBench set to 0 and stopped (runs.AB_ZERO_0102)
    r"^ab-pi-rep[23]cov3__ling3t-q6k$": "AutomationBench stopped and set to 0 (2027-01-02)",
    # user 2027-01-02 ~10:00 ("You can already cancel it's DeepSWE run, set it to 0"): Gemma 4 12B QAT, before it ran
    r"^(g12q|rep2cov3|rep3cov3)-deepswe-pi__gemma412qat-q40-": "DeepSWE set to 0 by the user before it ran (2027-01-02 ~10:00)",
    r"^ab-top30__": "AutomationBench runs with Pi only (ab-pi-top30); auto-bench is off (user 2026-12-26 11:01)",
    # AtomicChat's unedited Hy4.1 GGUF and AngelSlim's on b13681: comparison probes (hy41ac-probe) only (2026-12-27 ~21:15)
    r"^(?!hy41ac-probe__).+__hy41(ac|agb)-": "Hy4.1 b13681 comparison rows: probe only, full runs need the user (2026-12-27)",
}
LICENCE_NOTES = {
    r"^puli30b": "Loyal-Puli-30B 1.0: never publish (licence)",
    r"^giga4-": "GigaChat4: noncommercial licence, evaluation only",
    r"^neutrino2": "Neutrino-2: Fermion Community 1.1, evaluation for 30 days from 2026-12-23 (until 2027-01-22)",
    # Engine rows (2027-01-02): the engine's licence and the weights' licence apart.
    r"^basalt-muse15-": "Basalt engine MIT; Muse-Glimmer-1.5-30B weights Apache 2.0 with Meta's Muse Glimmer Usage Policy "
                        "(prohibited uses; no clause against evaluation or publishing results)",
    r"^strata-qwen4-": "Strata engine MIT; Qwen4-35B-A3B weights Apache 2.0",
}
NEUTRINO_EVAL_UNTIL = "2027-01-22"

# Queue order (user, 2026-12-28 ~12:05: "we need to evaluate all existing models on the benchmarks we have, ensure we can
# include AutomationBench in the index. That should be our main priority right now"; ~13:35: "given that the index will consist
# of DeepSWE, TB 2.1 and AutomationBench, I'd move TB 4.1 evals to the last in the priority list" and "we want repeated attempts
# of models on DeepSWE + TB 2.1 before we want repeated attempts on AutomationBench (and TB 4.1 lastly)"): fix suites (TB 4.1
# fixes excepted), AutomationBench coverage at top effort (ab-pi-top30 / -frontier / -rest), ab-pi-eff, the effort reruns
# (effort-nemo, -dsf, -qwen4, -inkling; DeepSWE + TB 2.1), the index repeats on DeepSWE + TB 2.1 (rep2/rep3-deepswe and -tb21,
# rep{2,3}top-* at top effort), AutomationBench attempts 2 and 3, then ALL TB 4.1 (gaps, repeats, fixes, any TB 4.1 run), then
# the rest (requests: rq-*, incl. the CPU-only api-dsf-max repeats).
_TOP10_0101 = ("(dsf-q2kxl-max|dsf-iq1s-max|nemoflash-mxfp4|nemoexl3-3p12|nemoexl3-2p12|nemogsq-iq2xxs-max|hy41f-int4|muse15ora-2p5v2"
               "|muse15gsq-iq3s|muse15meta-nvfp4)")  # = queue_suites.TOP10_0101_ROWS (tests/test_queue_order_tb41_0101.py)
_LOW_0101 = "(gemma426-q4kxl|gemma426qat-q4kxl|ornith15-q4km|bonsai25-q20|minicpm5-q4km|sparkx26-q4km|ling3t-q6k)"  # LOW_0101_ROWS
QUEUE_ORDER = (("fix", r"^(?!.*tb41).*(-fix(\d*)$|-fix-)"), ("ud35", r"^(ud35-(deepswe|tb21)-pi|ab-pi-ud35)$"),
               ("ora2", r"^(ora(2|19)-(deepswe|tb21)-pi|ab-pi-ora(2|19))$"),
               ("nfg", r"^((nfg|ngq|spr|c3g|dory|o35|o26|bsl|g12q)-(deepswe|tb21)-pi|ab-pi-(nfg|ngq|spr|c3g|dory|o35|o26|bsl|g12q))$"),
               ("ab-coverage", r"^ab-pi-(top30|frontier|rest|api)$"),
               ("ab-effort", r"^ab-pi-eff$"), ("ab-rep2", r"^ab-pi-rep2(-split)?$"), ("ab-rep3", r"^ab-pi-rep3(-split)?$"),
               ("effort-nemo", r"^effort-nemo-"), ("effort-dsf", r"^effort-dsf-"),
               ("effort-qwen4", r"^effort-qwen4-"), ("effort-inkling", r"^effort-inkling-"),
               ("index-repeats", r"^rep[23](top)?-(deepswe|tb21)-pi$"), ("tb41", r"^(?!fill1230-|cov3-|rep[23]cov3-|str-).*tb41"),
               ("requests", r"^rq-"),
               ("fill1230", r"^(rep[23]fill-(deepswe|tb21)-pi|fill1230-tb41-pi)$"),
               ("prov1230", r"^(prov1230-deepswe-pi-a1|rep[23]prov-(deepswe|tb21)-pi)$"),
               ("cov3a", rf"^(rep[23]cov3-(deepswe|tb21)-pi|ab-pi-rep[23]cov3)__(?!{_LOW_0101}(-\d+)?$)"),
               ("tb41-top", rf"^((cov3-tb41-pi|rep[23]cov3-tb41-pi)__{_TOP10_0101}$|cov3-tb41-pi-fix2?__.*)"),
               ("cov3a-low", r"^(rep[23]cov3-(deepswe|tb21)-pi|ab-pi-rep[23]cov3)__"),
               ("cov3b", r"^(cov3-tb41-pi(-fix2?)?|cov3-tb41-pv2-fix|rep[23]cov3-tb41-pi)__(?!hy41gsq-)"),
               ("new1229", r"^(new1229-(deepswe|tb21)-pi|ab-pi-new1229)$"),
               ("cov3gsq", r"^(rep[23]cov3gsq-(deepswe|tb21)-pi|ab-pi-rep[23]cov3gsq)$"),
               ("tb41-gsq", r"^(cov3-tb41-pi|rep[23]cov3-tb41-pi)__hy41gsq-"),
               ("strata", r"^(str-(deepswe|tb21|tb41)-pi|ab-pi-str)$"))
# 2027-01-02 (coordinator, on the user's "Do what you think is best"): Basalt's first attempts (bsl-*, basalt-muse15-stq3p50)
# in "nfg" after the o26 suites, so after the live high set and ahead of the low rows; its TB 4.1 (bsl-tb41-pi, once TB 2.1
# >= 20%) in "tb41". Strata (str-*, strata-qwen4-balanced) in "strata", the last tier: after new1229 and the Hy4.1 GSQ tiers,
# TB 4.1 included (the "tb41" pattern leaves str- out).
# 2027-01-02 ~09:45 (user: "Lets use Googles one"): Gemma 4 12B QAT Q4_0's first attempts (g12q-*, gemma412qat-q40) in "nfg"
# after the bsl suites (submit order), so after the live high set and Basalt, ahead of the low rows and the repeats; its TB 4.1
# (g12q-tb41-pi, once TB 2.1 >= 20%) in "tb41".
# 2027-01-01 ~15:05 (user: "yes, move Hy4.1 GSQ last and reorder TB 4.1"): patterns with "__" match the whole queue label
# (<suite>__<key>, logic.queue_category), so one suite can sit in two tiers by row (gpu_queue.py submit <suite>@<view>,
# queue_suites.QUEUE_VIEWS). After the ranked rows' repeats (cov3a, incl. the live-high Cascade 3 / Dory 2 / Ora 3.5bpw):
# "tb41-top", TB 4.1 of the 10 best-ranked local rows of the live index (queue_suites.TOP10_0101_ROWS) and the two TB 4.1
# fixes of such rows (cov3-tb41-pi-fix / -fix2); "cov3a-low", the repeats of rows unranked or ranked below the top ~20
# (LOW_0101_ROWS); "cov3b", the other TB 4.1; then the Hy4.1-flash GSQ-RCO tier last, after all TB 4.1 (12-29 order): "new1229",
# "cov3gsq" and "tb41-gsq" (their TB 4.1). A bare suite name gets its tier for a key outside every row list.
# "cov3a" / "cov3gsq" / "cov3b" (user 2026-12-30 ~22:15, "Yes, queue it all"; scripts/queue_suites.py COV3_*): three attempts on
# all four benchmarks for every row shown by default. cov3a: DeepSWE / TB 2.1 / AutomationBench attempts 2-3 of the rows added
# 2026-12-30, right after "prov1230" and before "new1229"; cov3gsq: the same for the Hy4.1-flash GSQ-RCO rows, right after their
# attempt 1 ("new1229"); cov3b: TB 4.1 (attempt 1 of the rows without one, attempts 2-3, two short attempt-3 fixes), last. Its
# DeepSWE attempt-2 fixes (rep2cov3-deepswe-pi-fix) are in "fix".
# "fill1230" (2026-12-30 ~19:40 queue filler, user ~17:40: fill the GPUs with useful work for rows shown by default;
# scripts/queue_suites.py FILL_1230_*): DeepSWE / TB 2.1 attempts 2-3 and TB 4.1 attempt 1 of ranked rows that lacked them,
# after everything queued then (TB 4.1 stage, requests) and before "new1229". Its TB 4.1 suite (fill1230-tb41-pi) is not in
# the "tb41" tier.
# "prov1230" (user 2026-12-30 ~21:15, provisional rows; scripts/queue_suites.py PROV_1230_*): the top-effort twins' attempt-1 fix
# and DeepSWE / TB 2.1 attempts 2-3, right after "fill1230" and before "new1229".
# "ora2" (user, 2026-12-30 ~17:30: "Run the Ora 2.5bpw v2 rerun for #125"): muse15ora-2p5v2's DeepSWE + TB 2.1 first attempts
# and AutomationBench attempt 1, right after "ud35" and ahead of AutomationBench coverage, ab-pi-eff and ab-pi-rep2/3 (the
# AutomationBench attempts already running keep their GPUs).
# "nfg" (user, 2026-12-30 ~17:50: "We can queue the NemoChonk-Flash and Gemma 4 26B-A4B GGUFs"): nemoflash-mxfp4 and
# gemma426-q4kxl's DeepSWE + TB 2.1 first attempts and AutomationBench attempt 1, right after "ora2" (after the running v0.3
# AutomationBench attempts, the fix suites and the Ora v2 rerun), ahead of AutomationBench coverage, ab-pi-eff, ab-pi-rep2/3,
# the effort reruns, repeats and all TB 4.1. In the same tier, after the nfg suites (submit order), the first attempts of the
# rows added 2026-12-31 ~13:15 (ngq-*: nemoexl3-2p12, nemoexl3-3p12, gemma426qat-q4kxl; user "yes, add both sizes and the Gemma
# QAT"); their attempts 2-3 and TB 4.1 are in "cov3a" / "cov3b". After those, the first attempts of the five Space-request rows
# (spr-*, user 2026-12-31 ~15:30, SPR_ROWS); their attempts 2-3 and TB 4.1 are in "cov3a" / "cov3b" too.
# After the spr suites, the first attempts of the rows added 2026-12-31 ~15:15 (c3g-*: cascade3-lfq4kxl, glm53f-q2kxl; user
# "Ok some more requests"); their attempts 2-3 and TB 4.1 likewise in "cov3a" / "cov3b". After those (submit order), the first
# attempts of dory2-4b-bf16-loop4 (dory-*; user 2026-12-31 ~14:50: "yes, build the fork and add Dory at 4 loops"), the same way.
# After those, the first attempts of qwen4ora-3p5 (o35-*; user 2026-12-31 ~17:45: "add Ora 3.5bpw only"), the same way.
# After those, the first attempts of qwen4ora-2p6v2 (o26-*; user 2027-01-01 ~20:30: "add Ora's v2 2.6bpw as a new row"), the same
# way.
# "new1229" (user, 2026-12-29 ~18:15: "Note: these should go after everything queued now"): the Hy4.1-flash GSQ-RCO and Gemma 4
# 31B rows' DeepSWE + TB 2.1 first attempts and AutomationBench attempt 1, after the requests and after all TB 4.1. Their probe
# suite (n1229-probe, priority) is in no tier, like the earlier probes.
# 2026-12-29 ~17:15 (user, "Option 2 sounds good"): AutomationBench attempts 2 and 3 (ab-pi-rep2, then ab-pi-rep3) now launch
# right after ab-pi-eff, BEFORE the effort reruns and the DeepSWE + TB 2.1 repeats, so most kept rows reach 3 AutomationBench
# attempts by ~Dec 31; DeepSeek IQ1_S's max row (its effort reruns and repeats) waits and stays provisional at launch. Applied
# live as priority overrides on the ab-pi-rep2/3 specs (queue_control.py priority), and in the rebuild's submit order.
# (effort-* order among themselves: user, 2026-12-27 ~20:45.)
# "ud35" (user, 2026-12-28 ~17:40, Unsloth Dynamic v3.5 Qwen4 quants): their DeepSWE + TB 2.1 first attempts, then their
# AutomationBench attempt 1 (ab-pi-ud35), right after the fix suites; their ab-pi-rep2/3 specs sit in those stages and their
# TB 4.1 (ud35-tb41-pi) in the TB 4.1 stage.
# "ab-coverage" includes ab-pi-api (user, 2026-12-28 ~19:15: AutomationBench for the ranked API rows, CPU only); their attempts 2
# and 3 go in ab-pi-rep2 / ab-pi-rep3 once approved.

# --- Reasoning effort (index v0.2; user 2026-12-27 ~20:45): each model ranked at the HIGHEST effort its developer officially
# supports, every quant of a model at the same level. Per base model (models.yaml board base_model); the same table as
# harbor_hf/reasoning_effort.py LEVELS (tests/test_reasoning_effort.py keeps them equal). Models without an effort setting
# in their template (LFM3, Flint, Nanbeige, GigaChat4; Gemma 4, whose top setting is thinking on) are not listed and not
# checked (3.10); nor are rows in harbor_hf/reasoning_effort.py NO_EFFORT_ROWS (neutrino2, user 2026-12-28: Neutrino-2 has no
# effort setting; not provisional).
TOP_EFFORT = {
    "Qwen4-35B-A3B": "xhigh", "Inkling 2 Mini": "xhigh", "NemoChonk-Nano-95B-A7B": "max", "DeepSeek-V4.1-Flash": "max",
    "Muse-Glimmer-1.5-30B": "xhigh", "Qwen3.8-Flash-Next": "xhigh", "Qwen3.8-27B": "xhigh", "Hy4.1-flash": "high",
    "GLM-5.4": "max", "Mistral-5-Flash-Preview": "max",
    "Spark-X2.6-4B": "high",  # efforts off / low / high, high the default (sparkx26-q4km, 2026-12-31)
    "GLM-5.3-Flash": "max",  # low / high / max, max the default (glm53f-q2kxl, 2026-12-31)
}
# Effort twin -> base row: harbor_hf/reasoning_effort.py twin_base (a twin key is its base row's key + -max / -xhigh).

# --- 3. Setup (engine per row: PLAN 2026-12-25 21:00, 2026-12-26 22:45, 2026-12-26 19:40, 2026-12-26 ~12:00) ----------
# Card-mandated builds: (row regex, env key, required substring, why). A job of such a row without it runs a stock build.
ENGINE_RULES = (
    (r"^sabi15-", "LLAMA_BUILD_FILE", "loopres-cbe28bb", "Sabi-Noema 1.5 needs llama.cpp cbe28bb3c + the card's LoopRes patch"),
    (r"^hy41ag-", "LLAMA_BUILD_FILE", "hy41flash-6234f7e", "AngelSlim Hy4.1 GGUF needs llama.cpp PR #32517 (head 6234f7e)"),
    (r"^hy41(acu?|agb|gsq)-", "LLAMA_BUILD_FILE", "b13681-1d113fe",
     "Hy4.1 GGUFs on upstream llama.cpp b13681 (1d113fe; AtomicChat's tested build), not the image's b13119"),
    (r"^puli15", "VLLM_GIT_REF", "ae66c5e", "Puli 1.5 needs the patched vLLM (PR #75696) with Loyal's unpack/middleware"),
    (r"^puli15", "VLLM_UNPACK", "1", "Puli 1.5 packed weights need Loyal's unpack (VLLM_UNPACK=1)"),
    (r"^muse15meta-nvfp4", "VLLM_GIT_REF", "ae66c5e", "Meta Muse NVFP4 needs vLLM PR #75696 (muse_glimmer parsers)"),
    (r"^nemo(-q\d-gt|gsq-)", "LLAMA_BUILD_REPO", "llama-cpp-nemochonk-build", "NemoChonk needs the newer llama.cpp build"),
    (r"^nemoflash-", "LLAMA_BUILD_REPO", "llama-cpp-nemochonk-build",
     "NemoChonk-Flash GGUF needs llama.cpp PRs #35028 + #35052 (the NemoChonk build, b13464), not the image's b13119"),
    (r"^nemoflash-", "LLAMA_BUILD_FILE", "28c8a81-li8head",
     "NemoChonk-Flash's 8-head lightning indexer needs the patched b13464 build (else CPU fallback, ~3 tok/s)"),
    (r"^glm54", "LLAMA_BUILD_REPO", "llama-cpp-glm54-build", "GLM-5.4 GGUF needs llama.cpp with GLM Loop (PR #35707)"),
    (r"^giga4-", "LLAMA_BUILD_REPO", "llama-cpp-gigachat4-build", "GigaChat4 needs its llama.cpp build"),
    (r"^muse15ora-1p9or", "EXL3_WHEEL", "/v1.7.6/", "Ora 1.9bpw-OR's EXL3 file is quantization_config 1.7.6: ExLlamaV3 1.7.6"),
    (r"^muse15ora-1p9or", "EXL3_SUBDIR", "exllamav3", "Ora 1.9bpw-OR: ExLlamaV3 reads only the exllamav3/ checkpoint"),
    (r"^nemoexl3-", "EXL3_WHEEL", "/v1.7.6/",
     "NemoChonk-Nano EXL3: ExLlamaV3 gained NemoChonk after the v1.7.4 tag (first release 1.7.5); the row pins 1.7.6"),
    # NVIDIA Nemotron Labs Dory2.0 4B (user 2026-12-31 ~14:50: "build the fork and add Dory at 4 loops"): the dory2 arch exists
    # only in the card's fork (shan18/llama.cpp nemotron-academia, pinned c7a2009584dc; upstream PR #32766 open)
    (r"^dory2-", "LLAMA_BUILD_REPO", "OpenEvals/llama-cpp-dory2-build",
     "Dory2.0 needs the card's llama.cpp fork (no dory2 arch in the image's b13119)"),
    (r"^dory2-", "LLAMA_BUILD_FILE", "dory2-c7a2009-",
     "Dory2.0: the fork at the card's pinned commit c7a2009584dce855eb7dece379010e89f1ceb521"),
    (r"^dory2-.*-loop4$", "LLAMA_ARGS", "--override-kv dory2.num_loops=int:4,dory2.recurrent_kv_cache_mode=str:per_loop",
     "Dory2.0 loop4 rows: 4 loops with per_loop KV (user; the card's agentic setting)"),
    (r"^dory2-", "LLAMA_ARGS", "--reasoning on", "Dory2.0: the card's --reasoning on"),
    (r"^dory2-", "LLAMA_SAMPLING", "--temp 1.0 --top-p 0.95 --top-k 0 --min-p 0 --repeat-penalty 1",
     "Dory2.0: the card's sampling (temp 1.0, top-p 0.95, top-k 0, min-p 0, repeat penalty 1)"),
    (r"^nemoexl3-", "TABBY_REF", "263a74089a418e02405573278d215287511dbe5d",
     "NemoChonk-Nano EXL3: TabbyAPI 263a7408 (pins exllamav3 1.7.6, Mistral tool format and [THINK] tags auto-detected)"),
    # Space requests 2026-12-31 (models.yaml): Ling-3.0-tiny's context limit is 131,072 tokens; MiniCPM5's template thinks
    # only with enable_thinking=true (the card's evaluations are in think mode)
    (r"^ling3t-", "PI_CONTEXT_WINDOW", "131072", "Ling-3.0-tiny: Pi's window matches the server's 131,072 tokens"),
    (r"^minicpm5-", "LLAMA_ARGS", '"enable_thinking":true', "MiniCPM5: think mode (the template writes <think> only when asked)"),
)
# (row regex, env key, largest value, why): the key must be set (the engine default is larger) and at most this value.
# Ling-3.0-tiny: 131,072 per slot in models.yaml; om-index3 serves it 12 x 81,920 (queue_suites._om_fill).
ENGINE_CTX_MAX = (
    (r"^ling3t-", "LLAMA_CTX", 131072, "Ling-3.0-tiny: 131,072-token context limit (max_position_embeddings)"),
)
# (row regex, env key, regex that must NOT match, why)
ENGINE_FORBID = (
    (r"^hy41f-", "VLLM_ARGS", r"speculative|dfly", "Hy4.1 INT4 runs on vLLM with DFly speculation off (engine dies at startup)"),
    # user 2026-12-31: no MTP drafter, so the QAT row compares with every other row (the repo ships mtp-*.gguf)
    (r"^gemma426qat-", "GGUF_DRAFT", r".", "Gemma 4 26B-A4B QAT runs without the repo's MTP drafter, as every other row"),
    (r"^gemma426qat-", "LLAMA_ARGS", r"spec-type|draft", "Gemma 4 26B-A4B QAT runs without speculative decoding"),
    (r"^gemma412qat-", "GGUF_DRAFT", r".", "Gemma 4 12B QAT runs without an MTP drafter, as every other row"),
    (r"^gemma412qat-", "LLAMA_ARGS", r"spec-type|draft", "Gemma 4 12B QAT runs without speculative decoding"),
    (r"^dory2-", "LLAMA_ARGS", r"last_loop|spec-type|draft", "Dory2.0 rows: per_loop KV, no speculative decoding"),
    # user 2026-12-31: only Bonsai's stock-llama.cpp Q2_0 is approved; PTQ1_0 / PQ2_0 need the PrismML fork (not approved)
    (r"^bonsai25-", "GGUF_QUANT", r"PTQ1_0|PQ2_0", "Ternary Bonsai: only Q2_0 (stock llama.cpp) is approved, not the fork's packings"),
    (r"^bonsai25-", "LLAMA_BUILD_REPO", r".", "Ternary Bonsai Q2_0 runs on the image's stock llama.cpp b13119 (>= b11556)"),
    # 2026-12-31 ~15:15: GLM-5.3-Flash's GGUF has an MTP layer and the repo a vision projector; served as text only, no drafting
    (r"^glm53f-", "LLAMA_ARGS", r"spec-type|draft|mmproj", "GLM-5.3-Flash runs without speculative decoding or vision"),
    (r"^glm53f-", "GGUF_MMPROJ", r".", "GLM-5.3-Flash runs text only (no vision projector), as every other row"),
)
FERMION = {"version": "0.3.37", "FERMION_TOOL_ARGS_REPAIR": "0", "FERMION_TOOL_LOOP_CUT": "0"}
# Env keys that pin the engine; a running job should match models.yaml on these (drift = WARN).
ENGINE_KEYS = ("GGUF_REPO", "GGUF_QUANT", "GGUF_REVISION", "LLAMA_BUILD_REPO", "LLAMA_BUILD_FILE", "LLAMA_CHAT_TEMPLATE",
               "LLAMA_SAMPLING", "VLLM_MODEL", "VLLM_REVISION", "VLLM_IMAGE", "VLLM_GIT_REF", "VLLM_ARGS", "VLLM_TOOL_PARSER",
               "EXL3_MODEL", "EXL3_REVISION", "EXL3_SUBDIR", "EXL3_WHEEL", "TABBY_REF", "TABBY_SAMPLING", "FERMION_MODEL",
               "FERMION_VERSION", "REASONING_EFFORT", "REASONING_HISTORY")
SAMPLING_RE = r"--temp\b|temperature|LLAMA_SAMPLING|top_p|--top-p"
# Rows that set no sampling flags, whose engine default was checked against the model card (verify 3.3 accepts them;
# models.yaml has no sampling field, so each row there carries a comment pointing here). Pi sends no sampling
# parameters, so the server default is what runs. vLLM rows: no --generation-config / --override-generation-config in
# VLLM_ARGS, so vLLM's default `--generation-config auto` applies the repo's generation_config.json. llama.cpp rows: no
# LLAMA_SAMPLING, so scripts/serve_llama.sh passes its default flags (Qwen's thinking-mode recommendation).
# Checked 2026-12-27 12:04 (PLAN.md). row -> (engine source, what it applies; the card's recommendation)
SAMPLING_CHECKED = {
    "puli15": ("generation_config", "temp 1.0, top_p 0.95, top_k 64 (unpack.py copies generation_config.json); card: the same"),
    # Checked 2026-12-28 21:38 check: bottlecapai ThinkingCap FP8 @ 4aba5d78 generation_config.json, no VLLM_ARGS override.
    "tcap-fp8-xhigh": ("generation_config", "temp 1.0, top_p 0.95, top_k 20 (min_p 0, vLLM default); main card: temp 1.0, "
                       "top_p 0.95, top_k 20, min_p 0.0"),
    "tcap-nvfp4-xhigh": ("generation_config", "temp 1.0, top_p 0.95, top_k 20, min_p 0 (vLLM default); main card: temp 1.0, "
                         "top_p 0.95, top_k 20, min_p 0.0"),
    **{k: ("serve_llama", "--temp 1.0 --top-p 0.95 --top-k 20 --min-p 0 --presence-penalty 0 --repeat-penalty 1.0; card "
           "(thinking mode): the same") for k in ("q38fn-q4", "q38fn-iq1", "q38fn-q2")},
    # Checked 2026-12-27 night (PLAN.md; cards at the repos' current heads, as these rows pin no GGUF_REVISION). The
    # serve_llama flags are on the command line, so they win over any sampling defaults embedded in the GGUF.
    **{k: ("serve_llama", "--temp 1.0 --top-p 0.95 --top-k 20 --min-p 0 --presence-penalty 0 --repeat-penalty 1.0; "
           "unsloth Qwen4 card (thinking mode): the same") for k in ("qwen4-q4", "qwen4-q2")},
    **{k: ("serve_llama", "--temp 1.0 --top-p 0.95 --top-k 20 (+ min_p 0, presence 0, repeat 1.0); QUASAR card: Qwen4 "
           "recommended temp 1.0, top_p 0.95, top_k 20") for k in ("quasar-q4km", "quasar-q4xl", "quasar-q8")},
    **{k: ("serve_llama", "--temp 1.0 --top-p 0.95 --top-k 20 (+ min_p 0, presence 0, repeat 1.0); GSQ-RCO card: the "
           "GGUFs embed Qwen4's thinking-mode defaults temp 1.0, top-p 0.95, top-k 20") for k in ("gsq-iq3s", "gsq-iq3xxs",
                                                                                                    "gsq-q2kxl")},
    **{k: ("serve_llama", "--temp 1.0 --top-p 0.95 --top-k 20 --min-p 0 --presence-penalty 0 --repeat-penalty 1.0; "
           "abliterated card recommends none (base unsloth/Qwen4 thinking mode: the same)") for k in ("ablit-q4", "ablit-q2")},
    # Checked 2026-12-29 03:38 check: nvidia/Qwen4-35B-NVFP4 @ 00b1f612 generation_config.json (temperature 1.0, top_p 0.95,
    # top_k 20), no VLLM_ARGS override; its card benchmarks with the same at reasoning_effort=xhigh.
    "nvfp4-xhigh": ("generation_config", "temp 1.0, top_p 0.95, top_k 20 (vLLM --generation-config auto); card: benchmarked "
                    "with temperature=1.0, top_p=0.95, top_k=20 at xhigh"),
    "muse15meta-nvfp4": ("generation_config", "temp 1.0, top_p 0.95, top_k 64 (vLLM --generation-config auto); card: "
                         "the same"),
    # Checked 2026-12-28 00:20 (GGUF repo @ 0b8f56d3: "Use the sampling settings from the main model card").
    "tcap-q4km-xhigh": ("serve_llama", "--temp 1.0 --top-p 0.95 --top-k 20 --min-p 0 (+ presence 0, repeat 1.0); "
                        "ThinkingCap main card: temp 1.0, top_p 0.95, top_k 20, min_p 0.0"),
    # Checked 2026-12-28 00:50 against the cards at the repos' current heads (these rows pin no GGUF_REVISION): effort twins
    # served like their base rows, and sabi15-q8's AutomationBench run.
    "tcap-q8-xhigh": ("serve_llama", "--temp 1.0 --top-p 0.95 --top-k 20 --min-p 0 (+ presence 0, repeat 1.0); "
                      "ThinkingCap GGUF card @ 0b8f56d3 defers to the main card: temp 1.0, top_p 0.95, top_k 20, min_p 0.0"),
    **{k: ("serve_llama", "--temp 1.0 --top-p 0.95 --top-k 20 (+ min_p 0, presence 0, repeat 1.0); QUASAR card @ 894b53b5: "
           "Qwen4 recommended temp 1.0, top_p 0.95, top_k 20") for k in ("quasar-iq3s-xhigh", "quasar-iq2s-xhigh", "quasar-q8-xhigh")},
    "gsq-iq2s-xhigh": ("serve_llama", "--temp 1.0 --top-p 0.95 --top-k 20 (+ min_p 0, presence 0, repeat 1.0); GSQ-RCO card "
                       "@ 5b8788d1: the GGUFs embed Qwen4's thinking-mode defaults temp 1.0, top-p 0.95, top-k 20"),
    "swift-q4-xhigh": ("serve_llama", "--temp 1.0 --top-p 0.95 --top-k 20 --min-p 0 --presence-penalty 0 --repeat-penalty 1.0; "
                       "Swift GGUF card @ 13978aa0: the same"),
    "qwen4-piad-q8-xhigh": ("serve_llama", "--temp 1.0 --top-p 0.95 --top-k 20 (+ min_p 0, presence 0, repeat 1.0); pi-adapted "
                            "card @ 11626771: temperature 1.0 under the pi harness, nothing else (base Qwen4 thinking mode)"),
    "sabi15-q8": ("serve_llama", "--temp 1.0 --top-p 0.95 --top-k 20 (+ min_p 0, presence 0, repeat 1.0); Sabi-Noema card "
                  "@ 87a26989: temperature 1.0, top_p 0.95, top_k 20"),
    # Checked 2026-12-28 03:20 against the cards at the repos' current heads (these rows pin no GGUF_REVISION).
    "quasar-q2kxl-xhigh": ("serve_llama", "--temp 1.0 --top-p 0.95 --top-k 20 (+ min_p 0, presence 0, repeat 1.0); QUASAR card "
                           "@ 894b53b5: Qwen4 recommended temp 1.0, top_p 0.95, top_k 20"),
    "qwen4-iq1-xhigh": ("serve_llama", "--temp 1.0 --top-p 0.95 --top-k 20 --min-p 0 --presence-penalty 0 --repeat-penalty 1.0; "
                        "unsloth Qwen4 card @ 3260a77d (thinking mode): the same"),
    "flint-q4": ("serve_llama", "--temp 1.0 --top-p 0.95 --top-k 20 (+ min_p 0, presence 0, repeat 1.0); Flint v1.1 GGUF card "
                 "@ 3a53d35c: temperature 1.0, top-p 0.95, top-k 20"),
    # Checked 2026-12-28 05:20: same repos as flint-q4 / quasar-q2kxl-xhigh, heads unchanged (3a53d35c, 894b53b5).
    **{k: ("serve_llama", "--temp 1.0 --top-p 0.95 --top-k 20 (+ min_p 0, presence 0, repeat 1.0); Flint v1.1 GGUF card "
                          "@ 3a53d35c: temperature 1.0, top-p 0.95, top-k 20") for k in ("flint-q8", "flint-q2", "flint-iq1m")},
    "quasar-iq1s-xhigh": ("serve_llama", "--temp 1.0 --top-p 0.95 --top-k 20 (+ min_p 0, presence 0, repeat 1.0); QUASAR card "
                          "@ 894b53b5: Qwen4 recommended temp 1.0, top_p 0.95, top_k 20"),
    # Checked 2026-12-28 06:20 against the cards at the repos' current heads (effort twins served like their base rows).
    "qwen4-q8-xhigh": ("serve_llama", "--temp 1.0 --top-p 0.95 --top-k 20 --min-p 0 --presence-penalty 0 --repeat-penalty 1.0; "
                       "unsloth Qwen4 card @ 3260a77d (thinking mode): the same"),
    "gsq-iq3xxs-xhigh": ("serve_llama", "--temp 1.0 --top-p 0.95 --top-k 20 (+ min_p 0, presence 0, repeat 1.0); GSQ-RCO card "
                         "@ 5b8788d1: the GGUFs embed Qwen4's thinking-mode defaults temp 1.0, top-p 0.95, top-k 20"),
    "ablit-q2-xhigh": ("serve_llama", "--temp 1.0 --top-p 0.95 --top-k 20 --min-p 0 --presence-penalty 0 --repeat-penalty 1.0; "
                       "abliterated card @ f0341d18 recommends none (base unsloth/Qwen4 thinking mode: the same)"),
    # Checked 2026-12-28 07:00: same repo and head as quasar-q8-xhigh (894b53b5).
    "quasar-q4xl-xhigh": ("serve_llama", "--temp 1.0 --top-p 0.95 --top-k 20 (+ min_p 0, presence 0, repeat 1.0); QUASAR card "
                          "@ 894b53b5: Qwen4 recommended temp 1.0, top_p 0.95, top_k 20"),
    # Checked 2026-12-28 08:20 against the cards at the repos' current heads (effort twins served like their base rows).
    **{k: ("serve_llama", "--temp 1.0 --top-p 0.95 --top-k 20 --min-p 0 --presence-penalty 0 --repeat-penalty 1.0; "
           "unsloth Qwen4 card @ 3260a77d (thinking mode): the same") for k in ("qwen4-q4-xhigh", "qwen4-q2-xhigh")},
    **{k: ("serve_llama", "--temp 1.0 --top-p 0.95 --top-k 20 (+ min_p 0, presence 0, repeat 1.0); GSQ-RCO card "
           "@ 5b8788d1: the GGUFs embed Qwen4's thinking-mode defaults temp 1.0, top-p 0.95, top-k 20")
       for k in ("gsq-iq3s-xhigh", "gsq-q2kxl-xhigh")},
    "quasar-q4km-xhigh": ("serve_llama", "--temp 1.0 --top-p 0.95 --top-k 20 (+ min_p 0, presence 0, repeat 1.0); QUASAR card "
                          "@ 894b53b5: Qwen4 recommended temp 1.0, top_p 0.95, top_k 20"),
    "ablit-q4-xhigh": ("serve_llama", "--temp 1.0 --top-p 0.95 --top-k 20 --min-p 0 --presence-penalty 0 --repeat-penalty 1.0; "
                       "abliterated card @ f0341d18 recommends none (base unsloth/Qwen4 thinking mode: the same)"),
    "swift-fp8-xhigh": ("generation_config", "temp 1.0, top_p 0.95, top_k 20 (vLLM default from generation_config.json @ "
                        "b26b5795); card: temperature 1.0, top_p 0.95, top_k 20, min_p 0.0, presence 0, repetition 1.0"),
    # Space requests queued 2026-12-28 (models.yaml RQ_1228 rows; cards at the pinned revisions). muse15hadrian-iq3s
    # (LLAMA_SAMPLING "--temp 1.0 --top-p 0.95", the Muse rows' flags; its GGUF embeds top_k 64 = the card) and
    # breadchonk-mxfp4 (VLLM_ARGS --override-generation-config, as nemo-mxfp4-max) set their own flags.
    "sabi15-q4km": ("serve_llama", "--temp 1.0 --top-p 0.95 --top-k 20 (+ min_p 0, presence 0, repeat 1.0); Sabi-Noema card "
                    "@ 87a26989: temperature 1.0, top_p 0.95, top_k 20 (the Q4_K_M GGUF embeds the same)"),
    "qwen4ora-3p5": ("serve_llama", "--temp 1.0 --top-p 0.95 --top-k 20 --min-p 0 --presence-penalty 0 --repeat-penalty 1.0; "
                     "Ora Qwen4 card @ fda3c7a7 (v2; @ 9ec7eff2 the same): --temp 1.0 --top-p 0.95 --top-k 20 --min-p 0.0 "
                     "--presence-penalty 0.0"),
    # Strata sets no sampling of its own (no flag in serve_strata.sh): the engine's default, read from /props in the probe
    # (engprobe-tb21, 2027-01-01), is Qwen4's card setting for thinking mode.
    "strata-qwen4-balanced": ("strata", "temperature 1.0, top_p 0.95, top_k 20 (Strata v0.2.49 /props); Qwen4-35B-A3B card, "
                              "thinking mode: temperature=1.0, top_p=0.95, top_k=20, min_p=0"),
    "qwen4ora-2p6v2": ("serve_llama", "--temp 1.0 --top-p 0.95 --top-k 20 --min-p 0 --presence-penalty 0 --repeat-penalty 1.0; "
                       "Ora Qwen4 card @ fda3c7a7 (one card for both files): --temp 1.0 --top-p 0.95 --top-k 20 --min-p 0.0 "
                       "--presence-penalty 0.0"),
    "qwen4sl-nvfp4": ("generation_config", "temp 1.0, top_p 0.95, top_k 20 (vLLM default from generation_config.json @ "
                      "220667f9); card: none of its own (base Qwen4 thinking mode: the same)"),
    # Unsloth Dynamic v3.5 Qwen4 quants (models.yaml qwen4ud35-*; card @ b068eecc: thinking mode temperature=1.0, top_p=0.95,
    # top_k=20, min_p=0.0, presence_penalty=0.0, repetition_penalty=1.0, unchanged by the v3.5 update).
    **{k: ("serve_llama", "--temp 1.0 --top-p 0.95 --top-k 20 --min-p 0 --presence-penalty 0 --repeat-penalty 1.0; Unsloth "
                          "Qwen4 card @ b068eecc thinking mode: the same") for k in ("qwen4ud35-iq2xs", "qwen4ud35-iq3s", "qwen4ud35-q4kxl")},
    "qwen4gqx-nvfp4fp8": ("generation_config", "temp 1.0, top_p 0.95, top_k 20 (vLLM default from generation_config.json @ "
                          "17662b9a); card: no sampling flags in its vllm serve command (base Qwen4 thinking mode: the same)"),
}
# Code markers that must be in a running job's GIT_REF: (file, marker, applies-to predicate name, why, severity)
CODE_MARKERS = (
    ("harbor_hf/pi_config.py", "PI_BASH_TIMEOUT_S", "pi", "Pi bash calls stop after PI_BASH_TIMEOUT_S=1800 (from 2026-12-27 09:26)", "WARN"),
    ("evals/api/ab_pi.py", "maxRetries", "ab", "AutomationBench Pi retries provider 429s", "FAIL"),
    ("evals/api/ab_pi.py", "AB_PI_STRING_ARGS", "ab_vllm", "vLLM parsers that decode all args need AB_PI_STRING_ARGS (PR #143)", "FAIL"),
    ("scripts/launch_job.sh", "GGUF_REVISION", "gguf", "launch_job.sh passes GGUF_REVISION through (PR #144)", "FAIL"),
    ("harbor_hf/hub_retry.py", "Retry-After", "any", "final uploads retry Hub 429s (PR #85)", "WARN"),
)
BASH_TIMEOUT_S = "1800"
ARCHIVE_BUDGET = 200_000     # base64 chars (tests/test_job_archive.py)
REQUEST_LIMIT = 255_000      # bytes of controller env (gpu_queue.py submit)

# --- benchmarks: agent limits per task (seconds, before TIMEOUT_MULTIPLIER) ----------------------------------------------
_LIMITS = json.loads((Path(__file__).with_name("agent_limits.json")).read_text())


def agent_limit(bench: str, task: str | None = None) -> float | None:
    """The task's agent timeout in seconds (before TIMEOUT_MULTIPLIER); None for a benchmark without one (AutomationBench)."""
    b = _LIMITS.get(bench)
    if not b:
        return None
    return float((b.get("tasks") or {}).get(task, b["default"]) if task else b["default"])


def max_agent_limit(bench: str, tasks=None) -> float | None:
    b = _LIMITS.get(bench)
    if not b:
        return None
    pool = list(tasks) if tasks else list((b.get("tasks") or {})) + [None]
    return max(agent_limit(bench, t) for t in pool) if pool else float(b["default"])


# Rough wall hours per task-round (one round = N_CONCURRENT tasks at once), for queue-depth and GPU-hour estimates only.
ROUND_H = {"deep-swe": 1.2, "terminal-bench-2-1": 0.6, "terminal-bench": 1.8, "automationbench": 0.35}
DEFAULT_TASKS = {"deep-swe": 113, "terminal-bench-2-1": 89, "terminal-bench": 50, "automationbench": 300}


def matches(table, key: str):
    """(pattern, why) pairs of a {regex: why} table that match key."""
    return [(p, why) for p, why in table.items() if re.search(p, key)]
