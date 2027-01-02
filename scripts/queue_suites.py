"""Leaderboard evaluation suites and their ordered model rows."""

import re

from harbor_hf import models

# The models themselves (repo, quant, serving settings, sampling, GPU) are in harbor_hf/models.yaml. Here: which rows run
# in which suite. A suite's rows are (key, settings, parts), from models.rows("<key>", ...).
# The leaderboard's rows, in the order of their DeepSWE pass rate when the queue was made, then newer ones.
ROWS: list[tuple[str, str, int]] = models.rows(
    "q38fn-q4", "q38fn-iq1", "tcap-q8", "tcap-fp8", "q38fn-q2", "qwen4-exl3", "tcap-q4km", "quasar-q4xl", "gsq-iq3s",
    "qwen4-q4", "gsq-q4ks", "gsq-q3kxl", "nvfp4", "quasar-q4km", "gsq-iq3xxs", "qwen4-q8", "gsq-q2kxl", "swift-fp8",
    "qwen4-q2", "swift-q4", "gsq-iq2s", "gsq-q3kxxs", "ablit-q4", "gsq-q3k", "quasar-q8", "quasar-iq3s",
    "unbound-q4km", "ablit-q2", "quasar-q2kxl", "quasar-iq2s", "inkling-q4", "inkling-q8", "inkling-q2", "sa27-q8",
    "sa27-q4km", "qwen4-iq1", "flint-q8", "quasar-iq1s", "inkling-iq1", "flint-q4", "flint-q2", "flint-iq1m",
    "dsf-q2kxl", "dsf-iq2xxs", "dsf-iq1s", "qwen4-piad-q8", "qwen4-exl3-16gb", "muse15-q8", "muse15-q4",
    "muse15-nvfp4", "nemo-q8", "nemo-q4", "api-qwen4", "api-qwen4-xhigh", "api-inkling", "api-dsf",
)

SUITES = {
    "deepswe40-pi": dict(env="BENCHMARK=deep-swe AGENT=pi N_ATTEMPTS=1 TIMEOUT_MULTIPLIER=2.5 JOB_TIMEOUT=24h "
                             "TRACES_REPO=OpenEvals/deep-swe-harbor-traces", subset="deep-swe-40.txt"),
    # PI_MAX_TOKENS: Pi's output cap per model call, 131072 for every TB 4.1 spec built from 2027-01-01 (user, ~15:50 UTC:
    # "ok, raise the output cap to 128k"; 21 of 147 DSF API "max" trials had ended on length-cut replies at 32768, the
    # default every other benchmark keeps). Every TB 4.1 suite below copies this env; scripts/queue_build.py fits the
    # value to the row's per-slot serving context (fit_pi_max_tokens).
    "tb41-pi": dict(env="BENCHMARK=terminal-bench TB_REVISION=v4.1.0 AGENT=pi N_ATTEMPTS=1 TIMEOUT_MULTIPLIER=1.0 "
                        "JOB_TIMEOUT=24h TRACES_REPO=OpenEvals/terminal-bench-harbor-traces PI_MAX_TOKENS=131072",
                    subset="terminal-bench-4.1-50.txt"),
}
# Pi context-window A/B (PLAN.md): the same model, tasks and slots, only the window changes.
CTX_AB = models.rows("q8-xhigh-262k", "q8-xhigh-1m")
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
TB21_PILOT = models.rows("qwen4-ud-q4-k-xl", "qwen4-ud-iq1-s")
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
_NEMO_MAX = models.rows("nemo-q8-max", "nemo-q4-max")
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
_MAG = models.rows("muse15mag-iq3xxs", "muse15mag-iq2xxs")  # not in ROWS, so the suites built from ROWS leave them out
# AtomicChat's Muse Glimmer 1.5 Uncensored GGUFs (Space request #2; user, 2026-12-21: "queue those 6 AtomicChat quants").
_AC = models.rows("muse15ac-q8", "muse15ac-q4km", "muse15ac-iq3xxs", "muse15ac-iq2xxs", "muse15ac-iq3srco", "muse15ac-iq2xxsrm")  # not in ROWS either
_MAG = _MAG + _AC  # same suites (mag-*): jobs mag-<suite>-muse15ac-<quant>[-<n>]
# Model requests from the Space (user, 2026-12-23: "queue those four on DeepSWE and TB 2.1", plus the two ISTA-DASLab
# repos): DeepSWE (all 113, 4 jobs each; ROW_TASKS) and TB 2.1, Pi, not priority (TB 4.1 goes first), queued ahead of
# the phase-8 extra attempts. No TB 4.1. Jobs n3-<suite>-<row>[-<n>].
_N3 = models.rows(
    "muse15-q5km", "muse15-q5kxl", "muse15np-lfq5km", "muse15gsq-iq3s", "muse15gsq-iq3xxs", "muse15gsq-iq2s",
    "muse15gsq-iq2xs", "dsfgsq-iq2xxs", "dsfgsq-iq1m", "dsfgsq-iq1s", "nemo-mxfp4",
)
SUITES["n3-tb21-pi"] = dict(SUITES["new2-tb21-pi"], rows=_N3, priority=False)
SUITES["n3-deepswe-pi"] = dict(SUITES["new2-deepswe-pi"], rows=_N3, priority=False)
# NemoChonk MXFP4's first jobs (n3-*-nemo-mxfp4) used up their tries on the fork reading the checkpoint from a local path
# only (VLLM_DOWNLOAD=1 since): its own suites, jobs n3nemo-<suite>-nemo-mxfp4[-<n>].
_N3NEMO = [r for r in _N3 if r[0] == "nemo-mxfp4"]
SUITES["n3-tb21-pi"]["rows"] = SUITES["n3-deepswe-pi"]["rows"] = [r for r in _N3 if r[0] != "nemo-mxfp4"]
# netprojects Muse LayerFit-Q5_K_M is off the queue (user, 2026-12-24 ~10:00); its running jobs were cancelled.
# (The other n3 rows were dropped by mistake at 10:17 and restored at ~10:25.)
_N3_DROPPED = {"muse15np-lfq5km"}
SUITES["n3-tb21-pi"]["rows"] = SUITES["n3-deepswe-pi"]["rows"] = [r for r in SUITES["n3-tb21-pi"]["rows"] if r[0] not in _N3_DROPPED]
SUITES["n3nemo-tb21-pi"] = dict(SUITES["n3-tb21-pi"], rows=_N3NEMO)
SUITES["n3nemo-deepswe-pi"] = dict(SUITES["n3-deepswe-pi"], rows=_N3NEMO)
# TB 4.1 at Max effort on NemoChonk MXFP4 / vLLM (user, 2026-12-23 ~11:15): Artificial Analysis' setup (32.8), to see how much
# of our llama.cpp rows' gap is serving speed under the 8h agent limit. One attempt, same 50 tasks; job n3nemo-tb41-pi-nemo-mxfp4-max.
SUITES["n3nemo-tb41-pi"] = dict(SUITES["new2-tb41-pi"], priority=False,
                                rows=models.rows("nemo-mxfp4-max"))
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
REPEAT_ROWS = ["api-dsf", "dsf-q2kxl", "dsf-iq2xxs", "muse15-q8", "dsf-iq1s", "muse15-nvfp4", "muse15-q4", "muse15mag-iq3xxs",
        "q38fn-q4", "q38fn-q2", "nvfp4", "api-qwen4-xhigh", "muse15mag-iq2xxs", "tcap-fp8",
        "qwen4-q8", "gsq-q3kxl", "qwen4-exl3", "gsq-iq3xxs",
        "quasar-q4xl", "ablit-q2", "quasar-q8", "swift-fp8",  # within 1 point of #20
        "muse15ac-q8", "muse15ac-q4km",  # AtomicChat rows in the top 20 once scored (2026-12-22 19:00, ~69.5 / ~68.7)
        "muse15ac-iq3srco"]  # 2026-12-23 00:45, ~66.8
# nemo-q4 and nemo-q8 were here; dropped 2026-12-24 16:30: their chat template (harbor_hf/templates/nemochonk_tools.jinja)
# drops the model's earlier reasoning from every request, so more attempts with it only repeat a broken eval. Their
# finished repeats stay readable; the rows get rerun with the GGUF's own template if the nemotpl A/B confirms it.
# muse15ac-iq3xxs (2026-12-23 03:50, ~61.8) was here; dropped 2026-12-23 (user) to make room for Meta's NVFP4 (metanv-*).
# Index top 30 (user, 2026-12-25 ~20:40: "I would only queue second and third attempts for the current top 30 on the
# index"; Space index.json of the 18:38 publish): the top-30 rows not above, in index order. Each gets attempts 2 and 3 on
# both benchmarks with the settings of its first attempt (NemoChonk -gt rows with the GGUF's own template, ThinkingCap at
# real xhigh, GLM-5.4 on a cpu-basic orchestrator); their first-attempt suites take models.yaml's settings unchanged and
# are defined further down, so the settings come from models.rows. No new repeats for rows outside the top 30.
REPEAT_TOP30 = ["dsfgsq-iq2xxs", "nemo-q4-gt", "nemo-mxfp4", "muse15-q5km", "nemo-q8-gt", "muse15-q5kxl", "dsfgsq-iq1m",
                "muse15gsq-iq3s", "muse15meta-nvfp4", "muse15gsq-iq3xxs", "muse15gsq-iq2xs", "muse15gsq-iq2s", "api-glm54",
                "dsfgsq-iq1s", "muse15ac-iq3xxs", "tcap-nvfp4-xhigh"]
# Rows that entered the index top 30 since (Space index.json of 2026-12-27 07:13, overnight queue fill-up within the same
# approval): attempts 2 and 3 on both benchmarks, first-attempt settings (rq-* / hy41-* suites, models.rows). Index order
# after the rows the overnight brief named first (Muse 1.5 Ora 3.1/2.5bpw, NemoChonk GSQ-RCO IQ3_XXS/IQ2_S/IQ2_XS).
REPEAT_TOP30_B = ["muse15ora-3p1", "muse15ora-2p5", "nemogsq-iq3xxs", "nemogsq-iq2s", "nemogsq-iq2xs", "nemogsq-iq3s",
                  "hy41f-int4", "nemogsq-iq2xxs"]
# Index v0.3 top-30 filler (2026-12-29 ~22:30, user asleep: "make autonomous decisions"; standing rule to keep the GPUs full
# with approved work, verify FILLERS #1). Kept local rows ranked in the v0.3 preview's top 30 (21:38 check,
# <scratchpad>/c2138_1229/preview/index.json) with only their first DeepSWE-113 / TB 2.1 attempt: attempts 2 and 3 on both,
# with exactly their first attempt's models.yaml settings (engine, build, effort, N_CONCURRENT, flavor); the suite envs of
# their first-attempt suites (rq-, ud35-, mag-/peg-, ac2-, effort-qwen4-, nanb-, puli15-) equal rep2's. The ud35 rows stay
# pinned to GGUF revision b068eecc as their attempt 1. v0.3 rank order. Left out: API rows (paid); nemo-mxfp4-max (tied,
# TIED_1228: Unsloth's UD-Q4_K_XL is its lossless version); the provisional rows ranked at high until their xhigh rerun lands
# (nvfp4, qwen4-piad-q8, inkling-q4: high repeats would become unranked extras). swift-fp8-xhigh is an 8-bit row kept by the
# 8-bit policy (EIGHTBIT_ROWS_1229), not a new one. tcap-nvfp4-xhigh (#20, two attempts) gets its 3rd back below (OFF_KEYS).
# The live v0.2 index ranks these rows below 30, so verify 2.2 excepts them (rules.TOP30_EXCEPTIONS, "v03-top30").
REPEAT_TOP30_V03 = ["hy41acu-adq5q4", "swift-fp8-xhigh", "qwen4ud35-q4kxl", "qwen4ud35-iq3s", "muse15ac-iq2xxsrm",
                    "qwen4ud35-iq2xs", "muse15ac-gsqiq2xxss", "nanb43-bf16v", "flint-q4", "puli15"]
REPEAT_TOP30 = REPEAT_TOP30 + REPEAT_TOP30_B + REPEAT_TOP30_V03
_TOP30_SETTINGS = {k: s for k, s, _ in models.rows(*REPEAT_TOP30)}
REPEAT_ROWS = REPEAT_ROWS + REPEAT_TOP30
# Their TB 2.1 first attempt (n3-tb21-pi, parts 4 from models.yaml, no task subset) ran all 88 tasks in each of its 4
# jobs, so these rows already have 4 full TB 2.1 attempts' worth of trials: DeepSWE repeats only.
_TB21_HAS_REPEATS = ("dsfgsq-iq2xxs", "dsfgsq-iq1m", "dsfgsq-iq1s")


def _row_settings(key, suites):
    if key in _TOP30_SETTINGS:
        return _TOP30_SETTINGS[key]
    for s in suites:
        for r in SUITES[s].get("rows", []):
            if r[0] == key:
                return r[1]
    raise KeyError(key)


for _n in (2, 3):
    SUITES[f"rep{_n}-deepswe-pi"] = dict(SUITES["deepswe-pi-mig"], priority=False, rows=[
        (k, _row_settings(k, ("deepswe-pi-mig", "new2-deepswe-pi", "nemo-deepswe-pi", "mag-deepswe-pi", "deepswe-rest-pi",
                              "deepswe40-pi", "deepswe-pi-full")), 1) for k in REPEAT_ROWS])
    SUITES[f"rep{_n}-tb21-pi"] = dict(SUITES["tb21-pi"], priority=False, rows=[
        (k, _row_settings(k, ("tb21-pi", "new2-tb21-pi", "nemo-tb21-pi", "mag-tb21-pi", "tb21-pi-fix2")), 1) for k in REPEAT_ROWS
        if k not in _TB21_HAS_REPEATS])
# Muse Glimmer 1.5 trials that Pi ended on a reply llama-server could not parse ("does not match the expected
# peg-native format"), rerun with the harbor_hf/pi_agent.py fix that continues them (user, 2026-12-23): every such trial
# the boards counted, passed or not, except AtomicChat IQ2_XXS (it fails without the error too). Tasks per row in
# harbor_hf/benchmarks/unparsed_reply_trials.json (FIX_TASKS = its "deepswe" / "tb21" part). Jobs peg-deepswe-pi-<row>-fix
# and peg-tb21-pi-<row>-fix: read last, they replace the row's earlier trial of the same task.
SUITES["peg-deepswe-pi"] = dict(SUITES["new2-deepswe-pi"], rows=_MAG + _N2, fix=True, fix_prefix="peg-deepswe-pi",
                                row_tasks=False, priority=True)
SUITES["peg-tb21-pi"] = dict(SUITES["new2-tb21-pi"], rows=_MAG + _N2, fix=True, fix_prefix="peg-tb21-pi", priority=True)
# Meta's official NVFP4 checkpoint of Muse Glimmer 1.5 (user, 2026-12-23, after launch feedback: "Unsloth's NVFP4 GGUF
# isn't Meta's QAD checkpoint"). DeepSWE (all 113, 4 jobs; ROW_TASKS) and TB 2.1, Pi, priority. Jobs
# metanv-<suite>-muse15meta-nvfp4[-<n>].
_METANV = models.rows("muse15meta-nvfp4")
SUITES["metanv-tb21-pi"] = dict(SUITES["mag-tb21-pi"], rows=_METANV, priority=True)
SUITES["metanv-deepswe-pi"] = dict(SUITES["mag-deepswe-pi"], rows=_METANV, priority=True)
# 2026-12-24 07:20: its 4 DeepSWE parts came from two controllers built with different splits, so 23 tasks never ran
# (+2 errored). FIX_TASKS={row: [tasks]} (<scratchpad>/mn/metanv_missing_tasks.json); jobs metanv-deepswe-pi-<row>-fix-<n>.
SUITES["metanv-deepswe-pi-fix"] = dict(SUITES["metanv-deepswe-pi"], fix=True, fix_prefix="metanv-deepswe-pi",
                                       row_tasks=False, max_part=13)
# User request 2026-12-23 ~19:00, priority, DeepSWE (all 113, 4 jobs; ROW_TASKS) + TB 2.1, Pi.
# LiquidAI/LFM3-1.7B-GGUF, every quant. Jobs lfm3-<suite>-<row>[-<n>].
_LFM3 = models.rows("lfm3-q80", "lfm3-q4km", "lfm3-qadq40", "lfm3-bf16", "lfm3-nvfp4")
# Neutrino-2 (row neutrino2) off the queue (2026-12-24 00:45): a broken eval, see models.yaml. Probe of the fix: n2-probe;
# full first attempts n2-deepswe-pi / n2-tb21-pi (2026-12-26, below n2-probe).
SUITES["lfm3-tb21-pi"] = dict(SUITES["mag-tb21-pi"], rows=_LFM3, priority=True)
SUITES["lfm3-deepswe-pi"] = dict(SUITES["mag-deepswe-pi"], rows=_LFM3, priority=True)
# AtomicChat's GLM-5.4 Uncensored GSQ-RCO IQ1_M (user, 2026-12-24 ~09:40: "queue ... (1-bit version) ... at the top of
# the queue"). DeepSWE (all 113, 4 jobs; ROW_TASKS) and TB 2.1, Pi, priority, submitted first. Jobs glm-<suite>-glm54ac-iq1m[-<n>].
_GLM = models.rows("glm54ac-iq1m")
SUITES["glm-tb21-pi"] = dict(SUITES["mag-tb21-pi"], rows=_GLM, priority=True)
SUITES["glm-deepswe-pi"] = dict(SUITES["mag-deepswe-pi"], rows=_GLM, priority=True)
# The two Space model requests worth running (user, 2026-12-24 ~10:00): ThinkingCap's NVFP4 build and GigaChat4 37B-A4B.
_REQ = models.rows("tcap-nvfp4", "giga4-q8", "giga4-q4km")
SUITES["req-tb21-pi"] = dict(SUITES["mag-tb21-pi"], rows=_REQ, priority=True)
SUITES["req-deepswe-pi"] = dict(SUITES["mag-deepswe-pi"], rows=_REQ, priority=True)
# ThinkingCap at real xhigh (user, 2026-12-24): Pi sent high for xhigh until PR #66, so their earlier runs are high. DeepSWE
# (all 113, 4 jobs each; ROW_TASKS) and TB 2.1. Build only from a commit with that fix. Jobs xh-<suite>-<row>[-<n>].
_XH = models.rows("tcap-nvfp4-xhigh", "tcap-fp8-xhigh")
SUITES["xh-tb21-pi"] = dict(SUITES["mag-tb21-pi"], rows=_XH, priority=True)
SUITES["xh-deepswe-pi"] = dict(SUITES["mag-deepswe-pi"], rows=_XH, priority=True)
# 2026-12-24: LFM3 Q8_0 TB 2.1 scored 84/88 (board minimum 85): rerun its 4 unscored tasks. FIX_TASKS={row: [tasks]}
# (<scratchpad>/lfm3_tb21_fix.json); job lfm3-tb21-pi-<row>-fix, read last by build_tb_json.py.
SUITES["lfm3-tb21-pi-fix"] = dict(SUITES["lfm3-tb21-pi"], fix=True, fix_prefix="lfm3-tb21-pi")
# Loyal Puli 30B at its first (Apache 2.0) upload (user, 2026-12-24): reruns ora-puli-deepswe-pi__puli30b-*, which failed
# on the README checksum; same for TB 2.1.
_PULI = models.rows("puli30b")
SUITES["puli-deepswe-pi"] = dict(SUITES["mag-deepswe-pi"], rows=_PULI, priority=True)
SUITES["puli-tb21-pi"] = dict(SUITES["mag-tb21-pi"], rows=_PULI, priority=True)
# Loyal Puli 1.5 30B (user, 2026-12-24; permission: see models.yaml). TB 2.1 first; DeepSWE (all 113, 4 jobs; ROW_TASKS) only
# once TB 2.1 solves something: Puli 30B had solved nothing on either when its jobs were cancelled. Jobs puli15-<suite>-puli15[-<n>].
_PULI15 = models.rows("puli15")
SUITES["puli15-tb21-pi"] = dict(SUITES["mag-tb21-pi"], rows=_PULI15, priority=True)
SUITES["puli15-deepswe-pi"] = dict(SUITES["mag-deepswe-pi"], rows=_PULI15, priority=True)
# 2026-12-25 ~08:50 (user "Yes sounds good"): Puli 1.5's DeepSWE first attempt was stopped at 66 of 113 scored under the
# under-5% rule (01:15); small models are exempt now, so its 47 unscored tasks run here to rank it and put it on the memory
# charts. FIX_TASKS={"puli15": [47 tasks]}; jobs puli15-deepswe-pi-puli15-fix-<n>.
SUITES["puli15-deepswe-pi-fix"] = dict(SUITES["puli15-deepswe-pi"], fix=True, fix_prefix="puli15-deepswe-pi",
                                       row_tasks=False, max_part=12)
# 2026-12-25 ~16:30: the fix runs left Puli at 109 of 113 graded, 4 trials lost to sandbox deaths ("Your endpoint is in
# error"); 110 are needed to rank. FIX_TASKS={"puli15": [4 tasks]}: one job, puli15-deepswe-pi-puli15-fix-5, read after
# fix-1..4. pebble-durability-wait-apis dies on cpu-basic in about half of all runs (6 of 6 graded on cpu-xl in
# deepswe-pi-mig-fix) and dateutil-rfc5545-timezone-interop died in both Puli runs: cpu-xl for those two.
SUITES["puli15-deepswe-pi-fix2"] = dict(SUITES["puli15-deepswe-pi-fix"], max_part=4, fix_part=5,
                                        env=SUITES["puli15-deepswe-pi"]["env"] + " HF_JOBS_TASK_FLAVORS=" + ",".join(
                                            f"{t}=cpu-xl" for t in ("pebble-durability-wait-apis",
                                                                    "dateutil-rfc5545-timezone-interop")))
# AtomicChat's newer 7.95 GB GSQ-RCO IQ2_XXS_S, which its card recommends over the plain IQ2_XXS that loops in our setup
# (user, 2026-12-23): DeepSWE-113 (4 jobs, ROW_TASKS) and TB 2.1 with Pi, same settings as the other AtomicChat rows.
_AC2 = models.rows("muse15ac-gsqiq2xxss")
SUITES["ac2-tb21-pi"] = dict(SUITES["mag-tb21-pi"], rows=_AC2)
SUITES["ac2-deepswe-pi"] = dict(SUITES["mag-deepswe-pi"], rows=_AC2)
# GLM-5.4 through HF Inference Providers (Modal), user 2026-12-24: "a GLM-5.4 API test just to see how well it does".
# DeepSWE (all 113, 4 jobs; ROW_TASKS) and TB 2.1, Pi, priority. CPU orchestrators: no GPU cap. Jobs apiglm-<suite>-api-glm54[-<n>].
_APIGLM = models.rows("api-glm54")
SUITES["apiglm-tb21-pi"] = dict(SUITES["mag-tb21-pi"], rows=_APIGLM, priority=True)
SUITES["apiglm-deepswe-pi"] = dict(SUITES["mag-deepswe-pi"], rows=_APIGLM, priority=True)
# NemoChonk chat-template A/B (2026-12-24): nemo-q8 served with the GGUF's own template (keeps earlier reasoning as
# [THINK]...[/THINK]) instead of nemochonk_tools.jinja (drops it), on the 29 DeepSWE tasks of n3nemo-deepswe-pi-nemo-mxfp4-1
# (MXFP4 22/29, nemo-q8 15/28 there). ROW_TASKS={"nemo-q8-tpl": [29 tasks]}: one job, nemotpl-deepswe-pi-nemo-q8-tpl.
# Diagnostic: no board or index reads it. kombu-* sandboxes die on cpu-basic (see deepswe-pi-mig-fix): cpu-xl.
SUITES["nemotpl-deepswe-pi"] = dict(SUITES["nemo-deepswe-pi"], rows=models.rows("nemo-q8-tpl"), priority=True, diagnostic=True,
                                    env=SUITES["nemo-deepswe-pi"]["env"]
                                    + " HF_JOBS_TASK_FLAVORS=kombu-single-active-consumer-priority=cpu-xl")
# Nanbeige4.3-3B, Nanbeige's own GGUFs, every quant (user, 2026-12-24 ~16:05: "at the top of the queue", with Loyal Puli 30B):
# DeepSWE (all 113, 4 jobs each; ROW_TASKS) and TB 2.1 first, Pi, priority, submitted right after nemotpl-deepswe-pi; TB 4.1
# later. Jobs nanb-<suite>-nanb43-<quant>[-<n>].
# 2026-12-24 ~20:30 (user "Yes sounds good"): llama.cpp serves this arch at 6-8 tok/s per request, so DeepSWE trials would
# hit the agent time limit. BF16 moves to vLLM (nanb43-bf16v replaces nanb43-bf16 on both boards); the GGUF quants' DeepSWE
# runs are paused until a faster llama.cpp setup is found (their TB 2.1 runs stay).
_NANB = models.rows("nanb43-q4km", "nanb43-q6k", "nanb43-q8", "nanb43-bf16v")
SUITES["nanb-tb21-pi"] = dict(SUITES["mag-tb21-pi"], rows=_NANB, priority=True)
# 2026-12-24 ~21:05 (user): the Q8_0 and Q4_K_M DeepSWE runs resume with an f16 KV cache (models.yaml); Q6_K stays last.
SUITES["nanb-deepswe-pi"] = dict(SUITES["mag-deepswe-pi"], rows=models.rows("nanb43-bf16v", "nanb43-q8", "nanb43-q4km"), priority=True)
# 2026-12-25 ~22:15 (overnight decision): Nanbeige BF16 (vLLM) DeepSWE ended at 107 of 113 graded, 6 trials lost to sandbox
# deaths ("Your endpoint is in error"). FIX_TASKS={"nanb43-bf16v": [6 tasks]}, cpu-xl sandboxes; one job,
# nanb-deepswe-pi-nanb43-bf16v-fix, read after the row's 4 parts (runs.py). Same serving settings as its first attempt.
SUITES["nanb-deepswe-pi-fix"] = dict(SUITES["nanb-deepswe-pi"], rows=models.rows("nanb43-bf16v"), fix=True,
                                     fix_prefix="nanb-deepswe-pi", row_tasks=False, max_part=13,
                                     env=SUITES["nanb-deepswe-pi"]["env"] + " HF_JOBS_TASK_FLAVORS=" + ",".join(
                                         f"{t}=cpu-xl" for t in ("expr-try-catch-errors", "tengo-destructuring-bindings",
                                                                 "vulture-persistent-analysis-cache",
                                                                 "ipython-session-bundle-replay",
                                                                 "kombu-virtual-queue-dead-lettering",
                                                                 "termenv-preserve-ansi-resets")))
# 2026-12-26 ~01:30 (overnight decision): Nanbeige Q4_K_M (llama.cpp, RTX PRO 6000) DeepSWE: all 4 parts hit the 24h job
# limit (12-25 23:35 to 12-26 01:18) with about 60 of 113 tasks graded. Its ungraded tasks (never started, or lost to sandbox
# deaths) rerun with the same serving: FIX_TASKS={"nanb43-q4km": [...]}, at most 10 tasks per job so a part ends well inside
# 24h (~1 task/h per part at 4 slots); jobs nanb-deepswe-pi-nanb43-q4km-fix-<n>, read after the row's parts (runs.py).
# The tasks that lost a sandbox here or in other rows' runs go on cpu-xl sandboxes.
SUITES["nanbq4-deepswe-pi-fix"] = dict(SUITES["nanb-deepswe-pi"], rows=models.rows("nanb43-q4km"), fix=True,
                                       fix_prefix="nanb-deepswe-pi", row_tasks=False, max_part=10,
                                       env=SUITES["nanb-deepswe-pi"]["env"] + " HF_JOBS_TASK_FLAVORS=" + ",".join(
                                           f"{t}=cpu-xl" for t in ("dasel-html-document-format",
                                                                   "onedump-dump-encryption-pipeline",
                                                                   "httpx-multipart-response-parsing",
                                                                   "httpx-streaming-json-iteration",
                                                                   "scriggo-method-declarations",
                                                                   "kombu-single-active-consumer-priority",
                                                                   "kombu-virtual-queue-dead-lettering",
                                                                   "tengo-destructuring-bindings",
                                                                   "vulture-persistent-analysis-cache")))
# 2026-12-24 ~22:20 (user "Yes to both"): Nanbeige Q4_K_M's TB 2.1 run (nanb-tb21-pi, quantized KV at 262k, ~4.4 tok/s per
# request on the RTX) is cancelled and rerun with the f16 KV setup under its own suite, so its job name and traces differ.
# 2026-12-25 ~01:00 (overnight decision, user "make your own recommended decisions"): Nanbeige Q8_0's TB 2.1 job (quantized
# KV at 262k, ~18 tok/s per request) had 20 agent timeouts in 38 trials: it moves here too and reruns with f16 KV.
SUITES["nanb-tb21-pi"] = dict(SUITES["nanb-tb21-pi"], rows=[r for r in SUITES["nanb-tb21-pi"]["rows"] if r[0] not in ("nanb43-q4km", "nanb43-q8")])
SUITES["nanbf16-tb21-pi"] = dict(SUITES["mag-tb21-pi"], rows=models.rows("nanb43-q4km", "nanb43-q8"), priority=True)
# Same message: both Unsloth NemoChonk quants rerun with the GGUF's own chat template (rows nemo-*-gt, models.yaml) on
# DeepSWE (113 tasks, 4 jobs each; ROW_TASKS), TB 2.1 (priority) and TB 4.1 (after the priority work).
_NEMOGT = models.rows("nemo-q8-gt", "nemo-q4-gt")
SUITES["nemogt-deepswe-pi"] = dict(SUITES["nemo-deepswe-pi"], rows=_NEMOGT, priority=True,
                                   env=SUITES["nemo-deepswe-pi"]["env"]
                                   + " HF_JOBS_TASK_FLAVORS=kombu-single-active-consumer-priority=cpu-xl")
# 2026-12-25 07:30 (overnight decision): nemo-q4-gt DeepSWE ended at 109 of 113 graded (4 infrastructure errors), one short
# of the 110 needed to rank. FIX_TASKS={"nemo-q4-gt": [4 tasks]}; job nemogt-deepswe-pi-nemo-q4-gt-fix-1.
SUITES["nemogt-deepswe-pi-fix"] = dict(SUITES["nemogt-deepswe-pi"], fix=True, fix_prefix="nemogt-deepswe-pi",
                                       row_tasks=False, max_part=13,
                                       env=SUITES["nemo-deepswe-pi"]["env"] + " HF_JOBS_TASK_FLAVORS="
                                       "kombu-single-active-consumer-priority=cpu-xl,kombu-virtual-queue-dead-lettering=cpu-xl")
SUITES["nemogt-tb21-pi"] = dict(SUITES["nemo-tb21-pi"], rows=_NEMOGT, priority=True)
# 2026-12-25 ~22:00 (overnight decision): Qwen3.8-Flash-Next UD-Q2_K_XL's 3rd DeepSWE attempt ended at 108 of 113 scored,
# under the 110 a repeat needs: 4 sandbox deaths ("Your endpoint is in error") and 1 verifier timeout (pwntools). FIX_TASKS=
# {"q38fn-q2": [5 tasks]}, all on cpu-xl sandboxes; one job, rep3-deepswe-pi-q38fn-q2-fix, read after the rep3 parts (runs.py).
# 2026-12-26 ~09:50: NemoChonk UD-Q4_K_XL (GGUF template)'s 3rd DeepSWE attempt ended at 109 of 113 graded: in part 4, three
# trials ended on llama-server's 503 "Loading model" (koota, prometheus, sql-formatter) and one on a sandbox death (pebble).
# Same suite, FIX_TASKS += {"nemo-q4-gt": [4 tasks]} (q38fn-q2's fix job already ran): job rep3-deepswe-pi-nemo-q4-gt-fix, one H200.
# 2026-12-26 ~18:50: DeepSeek GSQ-RCO IQ2_XXS's 3rd attempt ended at 112 of 113 graded (part 6: koota-query-predicates
# VerifierTimeoutError; sqlite-utils-safe-import-checkpoints was graded 0 after an agent time-out). FIX_TASKS +=
# {"dsfgsq-iq2xxs": ["koota-query-predicates"]} (the other two rows' fix jobs already ran): job
# rep3-deepswe-pi-dsfgsq-iq2xxs-fix, served as the row (two H200s).
# 2026-12-27 ~16:10 (scheduled check): Hy4.1-flash INT4's 3rd attempt ended at 108 of 113 graded (pebble-durability-wait-apis,
# kombu-single-active-consumer-priority, koota-composite-trait-aspects, pwntools-tube-multiplexing, termenv-preserve-ansi-resets
# ungraded): + hy41f-int4, job rep3-deepswe-pi-hy41f-int4-fix, same serving as the row (vLLM, one H200).
SUITES["rep3-deepswe-pi-fix"] = dict(SUITES["rep3-deepswe-pi"], fix=True, fix_prefix="rep3-deepswe-pi", row_tasks=False,
                                     max_part=13, priority=True,
                                     rows=[r for r in SUITES["rep3-deepswe-pi"]["rows"]
                                           if r[0] in ("q38fn-q2", "nemo-q4-gt", "dsfgsq-iq2xxs", "hy41f-int4")],
                                     env=SUITES["rep3-deepswe-pi"]["env"] + " HF_JOBS_TASK_FLAVORS=" + ",".join(
                                         f"{t}=cpu-xl" for t in ("kombu-single-active-consumer-priority",
                                                                 "kombu-virtual-queue-dead-lettering",
                                                                 "onedump-dump-encryption-pipeline",
                                                                 "pebble-durability-wait-apis", "pwntools-tube-multiplexing")))
# 2026-12-26 ~04:10 (overnight decision): NemoChonk MXFP4's 2nd DeepSWE attempt ended at 109 of 113 graded, one under the 110
# a repeat needs: 3 sandbox deaths ("Your endpoint is in error": kombu x2, pebble) and 1 verifier timeout (langchain).
# FIX_TASKS={"nemo-mxfp4": [4 tasks]}, all on cpu-xl sandboxes; one job, rep2-deepswe-pi-nemo-mxfp4-fix, read after the rep2
# parts (runs.py). Same serving settings as its first attempt (vLLM, effort high, one H200).
# 2026-12-27 ~00:55 idle sweep: + muse15-q5km (3 tasks of parts 5 and 6, plus part 6's pwntools verifier timeout, on cpu-xl) and muse15-q5kxl (1 task of part 1), whose parts sat
# idle on those tasks (OFF_KEYS); jobs rep2-deepswe-pi-<row>-fix, same serving as the rows.
# 2026-12-27 ~07:30 (overnight decision): Muse 1.5 NVFP4 (vLLM)'s 2nd DeepSWE attempt ended at 109 of 113 graded, one under
# the 110 a repeat needs (expr-try-catch-errors, gql-incremental-graphql-delivery, koota-composite-trait-aspects,
# pwntools-tube-multiplexing ungraded): + muse15meta-nvfp4, job rep2-deepswe-pi-muse15meta-nvfp4-fix, same serving as the row.
# 2026-12-27 ~08:20 (overnight decision): ThinkingCap NVFP4 xhigh's 2nd DeepSWE attempt ended at 109 of 113 graded, one under
# the 110 a repeat needs (3 sandbox deaths: kombu-single-active-consumer-priority, scriggo-method-declarations,
# pebble-durability-wait-apis; 1 verifier timeout: koota-composite-trait-aspects): + tcap-nvfp4-xhigh,
# job rep2-deepswe-pi-tcap-nvfp4-xhigh-fix, same serving as the row.
# 2026-12-27 ~16:10 (scheduled check): Hy4.1-flash INT4's 2nd attempt ended at 108 of 113 graded (anko-default-function-arguments,
# pebble-durability-wait-apis, kombu-single-active-consumer-priority, kombu-virtual-queue-dead-lettering,
# pwntools-tube-multiplexing ungraded): + hy41f-int4, job rep2-deepswe-pi-hy41f-int4-fix, same serving as the row.
SUITES["rep2-deepswe-pi-fix"] = dict(SUITES["rep2-deepswe-pi"], fix=True, fix_prefix="rep2-deepswe-pi", row_tasks=False,
                                     max_part=13, priority=True,
                                     rows=[r for r in SUITES["rep2-deepswe-pi"]["rows"]
                                           if r[0] in ("nemo-mxfp4", "nemo-q8-gt", "muse15-q5km", "muse15-q5kxl",
                                                       "muse15meta-nvfp4", "tcap-nvfp4-xhigh", "hy41f-int4")],
                                     env=SUITES["rep2-deepswe-pi"]["env"] + " HF_JOBS_TASK_FLAVORS=" + ",".join(
                                         f"{t}=cpu-xl" for t in ("kombu-single-active-consumer-priority",
                                                                 "kombu-virtual-queue-dead-lettering",
                                                                 "pebble-durability-wait-apis", "langchain-request-coalescing",
                                                                 "gql-incremental-graphql-delivery",
                                                                 "pwntools-tube-multiplexing")))
# 2026-12-26 ~07:00 (overnight decision): NemoChonk UD-Q8_K_XL (GGUF template)'s 2nd DeepSWE attempt ended at 109 of 113
# graded: sandbox deaths (kombu x2 never ran, pebble "HF sandbox unreachable") and a verifier timeout (gql). Same suite,
# FIX_TASKS += {"nemo-q8-gt": [4 tasks]} (nemo-mxfp4's fix job already ran): job rep2-deepswe-pi-nemo-q8-gt-fix, one H200.
# 2026-12-26 ~01:30 (overnight decision): GLM-5.4's 2nd and 3rd DeepSWE attempts (16 jobs at once, 16 requests each on Modal)
# lost 28 and 38 trials to provider 429s: Pi's last reply was the 429 error, so the verifier graded unfinished work as 0
# (the other trials pass at 57% / 55%, as attempt 1's 55.5%). Those trials are listed in benchmarks/server_error_trials.json
# (ungraded) and rerun here at 4 requests per job: jobs rep<n>-deepswe-pi-api-glm54-fix-<k>, read after the attempt's parts.
for _a in (2, 3):
    SUITES[f"rep{_a}glm-deepswe-pi-fix"] = dict(
        SUITES[f"rep{_a}-deepswe-pi"], fix=True, fix_prefix=f"rep{_a}-deepswe-pi", row_tasks=False, max_part=10, priority=True,
        rows=[(k, s.replace("N_CONCURRENT=16", "N_CONCURRENT=4"), p) for k, s, p in SUITES[f"rep{_a}-deepswe-pi"]["rows"]
              if k == "api-glm54"])
# 2026-12-26 ~07:00 (overnight decision): after its fix jobs GLM-5.4's 3rd attempt has 108 of 113 graded (2 under the 110):
# 2 sandbox deaths (geo, scc) and 3 tasks no job ran (kombu x2, sqlfmt). FIX_TASKS={"api-glm54": [5 tasks]}, one job numbered
# after the first fix's parts: rep3-deepswe-pi-api-glm54-fix-5 (cpu-basic orchestrator, 4 requests, kombu on cpu-xl).
SUITES["rep3glm-deepswe-pi-fix2"] = dict(SUITES["rep3glm-deepswe-pi-fix"], fix_part=5,
                                         env=SUITES["rep3glm-deepswe-pi-fix"]["env"] + " HF_JOBS_TASK_FLAVORS=" + ",".join(
                                             f"{t}=cpu-xl" for t in ("kombu-single-active-consumer-priority",
                                                                     "kombu-virtual-queue-dead-lettering")))
SUITES["nemogt-tb41-pi"] = dict(SUITES["nemo-tb41-pi"], rows=_NEMOGT, priority=False)
# Tencent Hy4.1-flash INT4 on vLLM (user, 2026-12-25 ~10:40): DeepSWE (all 113, 4 jobs; ROW_TASKS), TB 2.1 and TB 4.1, Pi,
# priority. One H200 per job (the Engram tables stay in host RAM; probe: 6.4 x 262k of KV cache). Jobs hy41-<suite>-hy41f-int4[-<n>].
_HY41 = models.rows("hy41f-int4")
SUITES["hy41-deepswe-pi"] = dict(SUITES["mag-deepswe-pi"], rows=_HY41, priority=True)
SUITES["hy41-tb21-pi"] = dict(SUITES["mag-tb21-pi"], rows=_HY41, priority=True)
SUITES["hy41-tb41-pi"] = dict(SUITES["mag-tb41-pi"], rows=_HY41, priority=True)
# TB 4.1 first attempts for the rows that have none yet, only where the row's TB 2.1 score is at least 20% (user,
# 2026-12-25 ~20:10): index rows in index order, one job each (parts 1, like tb41-pv), same serving settings as the
# row's TB 2.1 run (models.yaml; ThinkingCap xhigh rows at real xhigh, NemoChonk MXFP4 at high, GLM-5.4 API on a
# cpu-basic orchestrator). Not priority. Flint stays off TB 4.1; LFM3 (all under 20%) is left out. Jobs gap-tb41-pi-<row>.
SUITES["gap-tb41-pi"] = dict(SUITES["mag-tb41-pi"], priority=False, rows=[(k, s, 1) for k, s, _ in models.rows(
    "dsfgsq-iq2xxs", "nemo-mxfp4", "muse15-q5km", "muse15-q5kxl", "dsfgsq-iq1m", "muse15gsq-iq3s", "muse15meta-nvfp4",
    "muse15gsq-iq3xxs", "muse15gsq-iq2xs", "muse15gsq-iq2s", "api-glm54", "dsfgsq-iq1s", "tcap-nvfp4-xhigh",
    "tcap-fp8-xhigh", "tcap-nvfp4", "muse15ac-gsqiq2xxss", "puli15")])
# 2026-12-26 ~07:00 (overnight decision): the gap runs of GLM-5.4 (API) and ThinkingCap FP8 xhigh ended at 47 of 50 scored, one
# under the board's 48: sandbox deaths ("HF sandbox unreachable", one missing reward file). FIX_TASKS={row: [3 tasks]}, jobs
# tb41-pv-<row>-fix, read after the first attempt (runs.py first_attempt_runs, as the tb41-pv-fix reruns). Same serving.
# 2026-12-26 21:38 check: Puli 1.5's gap run (gap-tb41-pi-puli15) hit the 24h job limit at 32 of 50 scored (16 tasks never
# started, 2 lost to "HF sandbox unreachable"); small model (7.6 GB), so it runs to the end: those 18 tasks rerun as
# tb41-pv-puli15-fix (FIX_TASKS += "puli15"), same serving (one H200).
# 2026-12-27 00:08 idle sweep (overnight decision): gap-tb41-pi-muse15gsq-iq3s (49/50 scored) and -muse15meta-nvfp4 (46/50:
# 3 "HF sandbox unreachable") sat on their last task, wdm-design, with 0 model requests for 70+ min (all other slots empty),
# ~20h into their 24h limit. Both taken off the queue (OFF_KEYS) and cancelled, results kept; their unscored tasks rerun as
# tb41-pv-<row>-fix (FIX_TASKS += both rows), same serving (one RTX PRO 6000 each).
SUITES["gap-tb41-pi-fix"] = dict(SUITES["gap-tb41-pi"], fix=True, fix_prefix="tb41-pv", priority=True)
# 2026-12-27 ~11:30 (first verify run): the gap runs of DeepSeek-V4.1-Flash GSQ-RCO IQ1_S and IQ1_M (gap-tb41-pi-dsfgsq-iq1s
# / -iq1m, h200x2) hit the 24h job limit at 23 and 28 of 50 scored, with no fix run (TB 2.1 67.0% / 75.0%, so TB 4.1 applies).
# Their unscored tasks (27 / 22) rerun like the other first attempts killed by the job limit (tb41-res-fix): split into
# jobs of <=12 tasks, since one job did about 23-28 tasks in 24h. FIX_TASKS={row: [tasks]}; jobs tb41-res-<row>-fix-<n>,
# read after the first attempt (runs.py first_attempt_runs). Same serving as the gap rows (models.yaml), priority.
SUITES["gap-tb41-res-fix"] = dict(SUITES["gap-tb41-pi-fix"], fix_prefix="tb41-res", max_part=12)
# 2026-12-27 17:08 check: part 1 of the IQ1_M rerun (tb41-res-dsfgsq-iq1m-fix-1) ended with 4 of its 11 tasks on a model-server
# error (llama-server segfault at 15:00, then 503 "Loading model"), so the row can reach at most 46 of 50 scored, under the
# board's 48. Those 4 tasks rerun as part 3 (FIX_TASKS={"dsfgsq-iq1m": [4 tasks]}): job tb41-res-dsfgsq-iq1m-fix-3, read after
# parts 1-2 (runs.py first_attempt_runs reads tb41-res-<row>-fix-1..4). Same serving (h200x2), priority.
SUITES["gap-tb41-res-fix2"] = dict(SUITES["gap-tb41-res-fix"], fix_part=3)
# 2026-12-27 (standing rule "Jobs that hit their 24 h limit: queue their unscored tasks as a fix suite"): three top-30 first
# attempts ended short of the board's 48 of 50 scored with no TB 4.1 fix (verify 1.6 had matched them to DeepSWE fixes).
# Own suites and FIX_TASKS files, so the earlier fix suites' specs are unchanged. All read after the first attempt (runs.py
# first_attempt_runs: tb41-res-<row>-fix[-<n>], tb41-pv-<row>-fix), same serving as the row's first attempt, priority:
# - nemogt-tb41-pi-nemo-q8-gt hit the 24h limit at 41/50 (6 tasks never finished, 3 "HF sandbox unreachable"):
#   nemogt-tb41-res-fix, FIX_TASKS={"nemo-q8-gt": [9 tasks]}, job tb41-res-nemo-q8-gt-fix (one H200, llama.cpp, the GGUF's own
#   chat template; 44 tasks finished in 24h, so 9 fit one job).
# - gap-tb41-pi-dsfgsq-iq2xxs hit the 24h limit at 38/50 (11 never finished, cad-model RewardFileNotFoundError):
#   late-tb41-res-fix (= gap-tb41-res-fix), FIX_TASKS={"dsfgsq-iq2xxs": [12 tasks]}, job tb41-res-dsfgsq-iq2xxs-fix (h200x2;
#   39 tasks finished in 24h, so 12 fit one job).
# - gap-tb41-pi-muse15gsq-iq2s ended at 45/50 graded (2 "HF sandbox unreachable", 3 ModelServerError 502): late-tb41-pv-fix
#   (= gap-tb41-pi-fix), FIX_TASKS={"muse15gsq-iq2s": [5 tasks]}, job tb41-pv-muse15gsq-iq2s-fix (one RTX PRO 6000). Its
#   retro-console-soc AgentTimeoutError is graded 0 (the model ran out of time) and is not rerun.
# Once each row is at >= 48/50 its TB 4.1 attempts 2 and 3 (rep2-tb41-pi / rep3-tb41-pi) can follow, as REPEAT_TB41_B.
SUITES["nemogt-tb41-res-fix"] = dict(SUITES["nemogt-tb41-pi"], fix=True, fix_prefix="tb41-res", priority=True, max_part=12)
SUITES["late-tb41-res-fix"] = dict(SUITES["gap-tb41-res-fix"])
SUITES["late-tb41-pv-fix"] = dict(SUITES["gap-tb41-pi-fix"])
# 2026-12-26 ~09:50: Hy4.1-flash INT4's TB 4.1 run (hy41-tb41-pi) ended at 46 of 50 scored, two under the board's 48: sandbox
# deaths ("HF sandbox unreachable" x2, a missing reward file) and an environment build that failed (atrx-vep-crispr's Dockerfile
# replay). FIX_TASKS={"hy41f-int4": [4 tasks]}, job tb41-pv-hy41f-int4-fix (one H200, vLLM, as the row), read after the first
# attempt (runs.py first_attempt_runs).
SUITES["hy41-tb41-pi-fix"] = dict(SUITES["hy41-tb41-pi"], fix=True, fix_prefix="tb41-pv", priority=True)
# 2026-12-26 ~18:50: after that rerun 47 of 50 are scored, still one under the board's 48: retro-console-soc and
# vf2-speedup-networkx lost to "HF sandbox unreachable" and cad-model to RewardFileNotFoundError in BOTH runs. A second rerun
# of those 3 (FIX_TASKS={"hy41f-int4": [3 tasks]}): job tb41-pv-hy41f-int4-fix-2 (fix_part=2), read after the first rerun
# (runs.py first_attempt_runs reads tb41-pv-<row>-fix-<n>). Same serving (one H200, vLLM), priority.
SUITES["hy41-tb41-pi-fix2"] = dict(SUITES["hy41-tb41-pi-fix"], fix_part=2)
# Same message: the unranked Nanbeige4.3-3B rows with TB 2.1 >= 20% (BF16 on vLLM; Q8_0 and Q4_K_M with the f16 KV
# setup of nanbf16-tb21-pi), deferred: they launch only on GPUs nothing else waits for. Jobs gapnanb-tb41-pi-<row>.
SUITES["gapnanb-tb41-pi"] = dict(SUITES["mag-tb41-pi"], priority=False, defer=True,
                                 rows=models.rows("nanb43-bf16v", "nanb43-q8", "nanb43-q4km"))
# 2026-12-29 15:38 check (H200 1-GPU gap): H200 sat at 49/50 from 15:02 because the only H200 specs waiting were h200x2, and the
# only 1-GPU H200 specs were deferred, so gpu_queue.cycle() skipped them (a deferred spec only takes a GPU kind nothing else
# waits for). Nanbeige4.3-3B BF16 is the kept Nanbeige row (user, 12-29: "keep BF16"; its GGUF quants are pruned, so their specs
# here are off), TB 2.1 47.1% (>= 20%), and was deferred by design, not by the low-score rule: no longer deferred. It stays
# in the TB 4.1 stage (not priority), so it only takes an H200 that the h200x2 specs ahead of it cannot use.
SUITES["gapnanb-tb41-pi"]["defer"] = False
# TB 4.1 first attempts for the rows that entered the index top 30 since (REPEAT_TOP30_B) and have no TB 4.1 run yet (user,
# 2026-12-27 ~09:55: "queue them ahead of the 3rd attempts"); all have TB 2.1 >= 20%. Hy4.1-flash INT4 is left out (its
# hy41-tb41-pi run is on the board). Same terms as gap-tb41-pi (models.yaml settings, one job each, not priority);
# submitted after the rep2 suites and before the rep3 ones, so they launch ahead of the 3rd attempts. Jobs gap2-tb41-pi-<row>.
SUITES["gap2-tb41-pi"] = dict(SUITES["gap-tb41-pi"], rows=[(k, s, 1) for k, s, _ in models.rows(
    "muse15ora-3p1", "muse15ora-2p5", "nemogsq-iq3xxs", "nemogsq-iq2s", "nemogsq-iq2xs", "nemogsq-iq3s", "nemogsq-iq2xxs")])
# 2026-12-28 15:38 check: three gap2 first attempts hit the 24 h job limit short of the board's 48 of 50 scored: NemoChonk GSQ-RCO
# IQ2_XS (6b311f9b, 46), IQ2_XXS (6b31221e, 46) and IQ2_S (6b311d57, 42). Their unscored tasks (never run, sandbox deaths, 503
# while loading) rerun with the row's serving: FIX_TASKS <scratchpad>/gap2_tb41_res_fix.json (4 / 4 / 8 tasks), jobs
# tb41-res-<row>-fix, read after the first attempt (runs.first_attempt_runs). TB 4.1 stage (rules.QUEUE_ORDER: TB 4.1 fixes
# after the index work), so not priority; submitted first among the TB 4.1 suites. Fix suites are exempt from TIED_1228.
SUITES["gap2-tb41-res-fix"] = dict(SUITES["gap2-tb41-pi"], fix=True, fix_prefix="tb41-res", priority=False, max_part=12)
# Space model requests #63 and #68 (user, 2026-12-25 ~21:00: "Queue #63 and #68"): first attempts on DeepSWE (all 113, 4 jobs
# each; ROW_TASKS) and TB 2.1 with Pi, not priority (like the current first attempts), submitted ahead of the top-30 repeats.
# ISTA-DASLab NemoChonk GSQ-RCO IQ3_S / IQ2_XXS and Ora Computing's Qwen4 2.6bpw, all on rtx-pro-6000. TB 4.1 only if TB 2.1
# >= 20%. Jobs rq-<suite>-<row>[-<n>].
# 2026-12-25 ~22:30 (overnight decision, pre-approved by the user if the #82 probe was clean): Sabi-Noema-1.5 Q8_0 (sabicap,
# LoopRes R=2, patched llama.cpp) joins them after the probe (sabi-probe) came back clean, on one H200 per job.
# 2026-12-26 ~11:10 (user: "can we queue ...NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-GGUF (other quants)?"): the repo's other three
# builds, IQ3_XXS / IQ2_S / IQ2_XS, join as first attempts with the same spec as nemogsq-iq3s / -iq2xxs (one RTX PRO 6000,
# 4 DeepSWE jobs each; TB 4.1 only if TB 2.1 >= 20%). They follow the fix suites and AutomationBench with Pi, ahead of the
# repeats (submit order).
# 2026-12-26 ~12:40 (user): Ora's Muse-Glimmer-1.5-30B 3.1bpw / 2.5bpw (muse15ora-*), same terms.
_RQ = models.rows("nemogsq-iq3s", "nemogsq-iq2xxs", "qwen4ora-2p6", "sabi15-q8", "nemogsq-iq3xxs", "nemogsq-iq2s", "nemogsq-iq2xs",
                  "muse15ora-3p1", "muse15ora-2p5")
# 2026-12-28 (user: "Yeah you can", the seven requests of the 2026-12-28 discussion review), same terms (requests tier; DeepSWE
# all 113 in 4 jobs, ROW_TASKS; TB 4.1 only if TB 2.1 >= 20%; AutomationBench later): #82 Sabi-Noema-1.5 Q4_K_M (H200), #96
# Ora Qwen4 3.5bpw, #58 Hadrian Muse 1.5 Compact-IQ3_S, #77 shardiolabs Qwen4 NVFP4, #87 GQX Qwen4 NVFP4+FP8 (RTX PRO 6000;
# GQX gated on rq-probe, RQ_PROBE_GATE below) and #105 breadchonk-nano-95b MXFP4 (H200), each at its model's top effort
# (models.yaml). Each shares a sibling row's probe (same engine, base model and template) except GQX. #24 (RedHatAI NVFP4) is
# not queued: its repo's chat template is not Qwen4's (models.yaml).
RQ_1228 = ("sabi15-q4km", "qwen4ora-3p5", "muse15hadrian-iq3s", "qwen4sl-nvfp4", "qwen4gqx-nvfp4fp8", "breadchonk-mxfp4")
# Back on (user, 2026-12-31 ~17:45: "Skip the forks and uncensored, add Ora 3.5bpw only"; for this row only): qwen4ora-3p5 runs
# as its own first attempts in tier "nfg" (the o35 suites below), so it leaves the rq-* suites and RQ_1228_OFF. The other five
# RQ_1228 rows stay off.
RQ_1228_BACK = ("qwen4ora-3p5",)
_RQ += models.rows(*(r for r in RQ_1228 if r not in RQ_1228_BACK))
# 2026-12-27 ~21:15 (user: "Can you queue these too?"): AtomicChat's Hy4.1-flash Uncensored AD-Q5_K-Q4_K on upstream llama.cpp
# b13681 (models.yaml hy41acu-adq5q4), one H200 per job: DeepSWE in 8 parts of <= 15 tasks (the 220B row serves ~2.3 of 4 slots
# on long tasks, so smaller parts finish inside the 24 h limit) and TB 2.1. Gated on its probe (hy41ac-probe below): while
# HY41ACU_PROBE_GATE is True the specs are built "off" (OFF_KEYS) and never launch. TB 4.1 follows only if TB 2.1 >= 20%.
HY41ACU = "hy41acu-adq5q4"
# Probe passed 2026-12-27 22:54 (hy41ac-probe-hy41acu-adq5q4, PLAN.md): 29.2 tok/s per request at 4 (16k; 15.3 at 64k), 29-39
# in the agent run, both preflights keep / high, 8/8 TB 2.1 (the INT4 row's 8/8). Gate open: the full runs launch.
HY41ACU_PROBE_GATE = False
SUITES["rq-tb21-pi"] = dict(SUITES["mag-tb21-pi"], rows=_RQ + models.rows(HY41ACU), priority=False)
SUITES["rq-deepswe-pi"] = dict(SUITES["mag-deepswe-pi"], rows=_RQ + [(k, s, 8) for k, s, _ in models.rows(HY41ACU)],
                               priority=False)
# 2026-12-26 ~07:00 (overnight decision): NemoChonk GSQ-RCO IQ3_S's DeepSWE run ended at 109 of 113 graded (kombu x2, pebble
# and termenv: sandbox deaths, no reward). FIX_TASKS={"nemogsq-iq3s": [4 tasks]} on cpu-xl sandboxes, priority: one job,
# rq-deepswe-pi-nemogsq-iq3s-fix (rtx-pro-6000 as the row), read after the row's parts (runs.py DEEPSWE_ATTEMPT1).
SUITES["rq-deepswe-pi-fix"] = dict(SUITES["rq-deepswe-pi"], fix=True, fix_prefix="rq-deepswe-pi", row_tasks=False,
                                   max_part=13, priority=True,
                                   env=SUITES["rq-deepswe-pi"]["env"] + " HF_JOBS_TASK_FLAVORS=" + ",".join(
                                       f"{t}=cpu-xl" for t in ("kombu-single-active-consumer-priority",
                                                               "kombu-virtual-queue-dead-lettering",
                                                               "pebble-durability-wait-apis", "termenv-preserve-ansi-resets",
                                                               "gql-incremental-graphql-delivery", "langchain-request-coalescing",
                                                               "pwntools-tube-multiplexing")))
# 2026-12-27 00:38 check: NemoChonk GSQ-RCO IQ2_XS's DeepSWE first attempt ended at 109 of 113 graded (gql, langchain and pwntools:
# verifier timeouts; kombu-single-active-consumer-priority: sandbox death), under the 110 a row needs to rank. FIX_TASKS +=
# {"nemogsq-iq2xs": [those 4]}, on cpu-xl sandboxes: job rq-deepswe-pi-nemogsq-iq2xs-fix (rtx-pro-6000 as the row).
# Space request #82, Sabi-Noema-1.5 (LoopRes R=2 on a patched llama.cpp): a probe, not an eval (user, 2026-12-25 ~21:00:
# "probe #82"). One RTX PRO 6000 job, priority, diagnostic (no board reads it): bench_llama.py at 1 and 4 concurrent requests
# before the run (LLAMA_PREBENCH_ARGS), then 8 TB 2.1 tasks with Pi at 4 slots (reasoning-history preflight, tool calls,
# LLAMA_METRICS per-request speed). Job sabi-probe-sabi15-q8-128k.
SABI_PROBE_TASKS = ("fix-git", "regex-log", "log-summary-date-ranges", "openssl-selfsigned-cert", "prove-plus-comm",
                    "sqlite-with-gcov", "cancel-async-tasks", "git-multibranch")
SUITES["sabi-probe"] = dict(SUITES["mag-tb21-pi"], priority=True, diagnostic=True,
                           env=SUITES["mag-tb21-pi"]["env"].replace("JOB_TIMEOUT=30h", "JOB_TIMEOUT=10h"), rows=[
    (k, s + " TASKS=" + ",".join(SABI_PROBE_TASKS)
     + " LLAMA_PREBENCH_ARGS=--concurrency|1,4|--contexts|16000,64000|--n-predict|256", p)
    for k, s, p in models.rows("sabi15-q8-128k")])
# Neutrino-2 probe (2026-12-26, after the 2026-12-24 Body Timeout Errors; user: "needs a working fix first"): the row on
# fermion-research 0.3.37 (4 conversations decoded at once, SSE keep-alives; scripts/serve_fermion.sh), the same 8 TB 2.1
# tasks as sabi-probe on one RTX PRO 6000, bench_openai.py --chat at 1 and 4 requests first (FERMION_PREBENCH_ARGS) and
# the job's peak GPU memory. Priority, diagnostic (no board reads it). Job n2-probe-neutrino2.
SUITES["n2-probe"] = dict(SUITES["sabi-probe"], rows=[
    (k, s + " TASKS=" + ",".join(SABI_PROBE_TASKS)
     + " FERMION_PREBENCH_ARGS=--concurrency|1,4|--contexts|16000,64000|--n-predict|512", p)
    for k, s, p in models.rows("neutrino2")])
# Neutrino-2 full first attempts (user, 2026-12-26: evaluate FermionResearch/Neutrino-2, queued once the probe is clean; the
# probe was: 7/8 TB 2.1, no Body Timeout Errors, no empty or unparsed replies). The probe's settings unchanged (models.yaml
# neutrino2: fermion-research 0.3.37, BF16 cache, --parallel 4 = N_CONCURRENT, effort high, 131K context, stuck detector and
# both tool-call rewrites off; serve_fermion.sh defaults), one RTX PRO 6000 per job. DeepSWE (all 113, 4 jobs; ROW_TASKS) and
# TB 2.1, not priority: submitted with the rq rows, after the fix suites and AutomationBench with Pi, ahead of the repeats.
# TB 4.1 only if TB 2.1 >= 20%. Jobs n2-<suite>-neutrino2[-<n>].
# AngelSlim Hy4.1-flash GGUF (user, 2026-12-26 ~20:30: "queue AngelSlim/Hy4.1-flash-GGUF"; llama.cpp PR #32517 build, see
# models.yaml): a probe before any eval, like sabi-probe: Q4_K_M on one H200 (97.8 GiB of weights on the GPU, the 59 GiB Engram
# table read lazily from host RAM), bench_llama.py at 1 and 4 requests first, then the 8 TB 2.1 tasks of sabi-probe with Pi.
# Pass: loads, preflight keep, no empty/unparsed replies, a sane score next to the INT4 row, >= ~20 tok/s per request at 4.
# Priority, diagnostic. Job hy41ag-probe-hy41ag-q4km.
SUITES["hy41ag-probe"] = dict(SUITES["sabi-probe"], rows=[
    (k, s + " TASKS=" + ",".join(SABI_PROBE_TASKS)
     + " LLAMA_PREBENCH_ARGS=--concurrency|1,4|--contexts|16000,64000|--n-predict|256", p)
    for k, s, p in models.rows("hy41ag-q4km")])
# Hy4.1-flash GGUFs on UPSTREAM llama.cpp b13681 (user, 2026-12-27 ~21:15: "Can you queue these too?" AtomicChat's uncensored
# build; models.yaml): one probe job per row on one H200, as hy41ag-probe (bench_llama.py at 1 and 4 requests, then the same 8
# TB 2.1 tasks with Pi, reasoning-history and effort preflights). Rows: AtomicChat's uncensored AD-Q5_K-Q4_K (gates its full
# runs, rq-* above), AtomicChat's unedited build of the same quant (like-for-like comparison) and AngelSlim's Q4_K_M (the
# hy41ag-q4km files) on b13681 instead of PR #32517. Pass: loads, preflights keep, no empty/unparsed replies, a sane score next
# to the INT4 row, >= ~20 tok/s per request at 4. Only the uncensored row may go on to full runs; the other two are for the
# user (AngelSlim stays on hold). Priority, diagnostic. Jobs hy41ac-probe-<row>.
SUITES["hy41ac-probe"] = dict(SUITES["hy41ag-probe"], rows=[
    (k, s + " TASKS=" + ",".join(SABI_PROBE_TASKS)
     + " LLAMA_PREBENCH_ARGS=--concurrency|1,4|--contexts|16000,64000|--n-predict|256", p)
    for k, s, p in models.rows(HY41ACU, "hy41ac-adq5q4", "hy41agb-q4km")])
# GQX probe (2026-12-28; models.yaml qwen4gqx-nvfp4fp8): its ModelOpt MIXED_PRECISION checkpoint (NVFP4 + FP8) is a format no
# row of ours has loaded. As sabi-probe: one RTX PRO 6000, bench_openai.py at 1 and 4 requests first (VLLM_PREBENCH_ARGS), then
# the same 8 TB 2.1 tasks with Pi (reasoning-history and effort preflights). Pass: loads, preflights keep / xhigh, no empty or
# unparsed replies, a sane score next to nvfp4-xhigh, >= ~20 tok/s per request at 4. Priority, diagnostic. Job
# rq-probe-qwen4gqx-nvfp4fp8. Its full runs (rq-*) stay off while RQ_PROBE_GATE is True.
SUITES["rq-probe"] = dict(SUITES["sabi-probe"], rows=[
    (k, s + " TASKS=" + ",".join(SABI_PROBE_TASKS)
     + " VLLM_PREBENCH_ARGS=--concurrency|1,4|--contexts|16000,64000|--n-predict|256", p)
    for k, s, p in models.rows("qwen4gqx-nvfp4fp8")])
RQ_PROBE_GATE = True
RQ_GATED = ("qwen4gqx-nvfp4fp8",)
# Engine probes (user 2027-01-01 ~20:15: "go ahead with the Basalt and Strata quick test"): Basalt (Muse Glimmer 1.5 STQ
# 3.50bpw) and Strata (Qwen4-35B-A3B Balanced), new engines (models.yaml basalt-muse15-stq3p50, strata-qwen4-balanced). As
# the earlier probes: one RTX PRO 6000 job each, bench_openai.py --chat at 1 and 4 requests first (*_PREBENCH_ARGS; the
# engines have no way to ban the end of sequence on /v1/completions), then the 8 TB 2.1 tasks of sabi-probe with Pi at 4
# slots, peak GPU memory in the log. Priority, diagnostic: no board or index reads it (runs.SUITE_ROWS has no entry), and
# no full runs follow without the user. Jobs engprobe-tb21-<row>.
ENGPROBE_ROWS = ("basalt-muse15-stq3p50", "strata-qwen4-balanced")
SUITES["engprobe-tb21"] = dict(SUITES["sabi-probe"], rows=[
    (k, s + " TASKS=" + ",".join(SABI_PROBE_TASKS)
     + f" {'BASALT' if k.startswith('basalt') else 'STRATA'}_PREBENCH_ARGS=--concurrency|1,4|--contexts|16000,64000|--n-predict|512", p)
    for k, s, p in models.rows(*ENGPROBE_ROWS)])
# The probes' specs stay as they ran (2027-01-02): the full rows' later settings (BASALT_SAMPLING, the same as the serve
# script's default, and BASALT_ANSWER_ROOM) are left out of them.
_PROBE_ONLY = ("BASALT_SAMPLING=", "BASALT_ANSWER_ROOM=")
SUITES["engprobe-tb21"]["rows"] = [(k, " ".join(t for t in s.split() if not t.startswith(_PROBE_ONLY)), 1)
                                   for k, s, _ in SUITES["engprobe-tb21"]["rows"]]
# engprobe-tb21r2: the same 2 specs again after the relay-host fix (PR #509). engprobe-tb21's TB 2.1 part scored 0/8 for both:
# every agent request came through <job>--8080.hf.jobs and the servers' DNS-rebinding check refused it. Priority, diagnostic.
SUITES["engprobe-tb21r2"] = dict(SUITES["engprobe-tb21"])
# Off the queue (user, 2026-12-28 ~12:05: stop adding models; OFF_KEYS below): every RQ_1228 spec and the GQX probe.
RQ_1228_OFF = (*(k for r in RQ_1228 if r not in RQ_1228_BACK  # qwen4ora-3p5: user 12-31: add Ora 3.5bpw
                 for k in (f"rq-tb21-pi__{r}", *(f"rq-deepswe-pi__{r}-{i}" for i in range(1, 5)))),
               "rq-probe__qwen4gqx-nvfp4fp8")
_N2 = models.rows("neutrino2")
SUITES["n2-tb21-pi"] = dict(SUITES["mag-tb21-pi"], rows=_N2, priority=False)
SUITES["n2-deepswe-pi"] = dict(SUITES["mag-deepswe-pi"], rows=_N2, priority=False)
SUITES["ctx-ab-pi2"] = dict(env=SUITES["tb41-pi"]["env"], subset="terminal-bench-4.1-50.txt", rows=CTX_AB)
# AutomationBench probe on our own serving (user, 2026-12-25 ~20:10: a candidate third index benchmark; probe only, no
# board reads it). The fixed 300-task subset of evals/api/run.py (same digest, scoring and checks as the API rows in
# OpenEvals/automationbench-results), run by evals/api/local.py against the row's server, served exactly as for Pi. One
# job per row; results in the private OpenEvals/automationbench-local-results (TRACES_REPO). A small vLLM row, a mid
# llama.cpp row (both fit an RTX PRO 6000) and a large llama.cpp row on 2 H200s. Jobs ab-probe-<row>.
AB_PROBE_RTX = ("nanb43-bf16v", "qwen4-q8")
SUITES["ab-probe"] = dict(env="BENCHMARK=automationbench JOB_TIMEOUT=48h TRACES_REPO=OpenEvals/automationbench-local-results",
                          subset=None, priority=True, diagnostic=True,
                          rows=[(k, s + " JOB_FLAVOR=rtx-pro-6000" if k in AB_PROBE_RTX else s, 1)
                                for k, s, _ in models.rows("nanb43-bf16v", "qwen4-q8", "dsf-q2kxl")])
# AutomationBench for the index top 30 (user, 2026-12-26 ~07:30: "Sounds good"; Space index.json of the 06:38 publish, ranks
# 1-30), each row at its DEFAULT reasoning effort, as in the Pi evals (user 2026-12-25 21:30): models.yaml's settings = the
# row's first Pi attempt (flavor, serving, REASONING_EFFORT only where the Pi spec sets one: NemoChonk MXFP4 high). Same
# 300-task subset as ab-probe, results in the private OpenEvals/automationbench-local-results, jobs ab-top30-<row>. Left out:
# dsf-q2kxl (#1: its ab-probe run counts). API rows (DeepSeek on inferact-vllm, GLM-5.4 on Modal) go through the HF router
# from a cpu-basic orchestrator like their Pi runs; OpenEvals/automationbench-results only has them at high/max effort, so
# they run here at default effort with 6 requests at once (1 per domain; the GLM DeepSWE repeats hit Modal 429s at 16 x 16).
# The 2-GPU DeepSeek rows serve 6 llama.cpp slots (one per domain) instead of 4: a slot's KV + compressed state at 262,144
# tokens is 0.87 GB (PLAN.md, 2026-12-18), so 2 more slots add ~1.7 GB to 124-201 GB of weights on 192 / 282 GB.
# Order (user, 2026-12-26 ~07:30 / ~07:40): API rows, RTX PRO 6000 rows, then one-H200 rows, then the 2-GPU DeepSeek rows
# (dsf-iq1s on rtx-pro-6000x2 ends the RTX part); normal priority, submitted ahead of the rep2/rep3 repeats.
AB_TOP30 = ["api-dsf", "dsf-iq2xxs", "dsf-iq1s", "nemo-q4-gt", "dsfgsq-iq2xxs", "muse15-q8", "nemo-mxfp4", "muse15-q5km",
            "nemo-q8-gt", "muse15-nvfp4", "muse15-q5kxl", "dsfgsq-iq1m", "muse15gsq-iq3s", "muse15meta-nvfp4", "hy41f-int4",
            "muse15gsq-iq3xxs", "muse15gsq-iq2xs", "muse15ac-q4km", "muse15-q4", "muse15ac-q8", "nemogsq-iq2xxs",
            "muse15mag-iq3xxs", "muse15ac-iq3srco", "api-glm54", "q38fn-q4", "muse15gsq-iq2s", "dsfgsq-iq1s",
            "muse15ac-iq3xxs", "q38fn-q2"]  # index order, without dsf-q2kxl (#1)
AB_SLOTS = 6


def _ab_order(row):
    flavor = dict(t.split("=", 1) for t in row[1].split()).get("JOB_FLAVOR", "cpu-basic")
    return ("cpu-basic", "rtx-pro-6000", "rtx-pro-6000x2", "h200", "h200x2").index(flavor)


def _ab_settings(key, settings):
    env = dict(t.split("=", 1) for t in settings.split())
    if key.startswith("api-") or env.get("JOB_FLAVOR", "").endswith("x2") and key.startswith(("dsf-", "dsfgsq-", "nemoflash-")):
        return settings + f" N_CONCURRENT={AB_SLOTS}"
    return settings


SUITES["ab-top30"] = dict(SUITES["ab-probe"], priority=False, diagnostic=False, rows=sorted(
    [(k, _ab_settings(k, s), 1) for k, s, _ in models.rows(*AB_TOP30)], key=_ab_order))
# PAUSED (user, 2026-12-26 ~10:00: until it is decided whether AutomationBench runs with Pi instead of its own auto-bench
# harness, "run more repeated attempts of models on DeepSWE and TB 2.1 and 4.1"): the ab-top30 rows below had launched by
# then and keep running (their results stay as the auto-bench reference; a failed one is relaunched as before); every other
# ab-top30 row is built "off" (OFF_KEYS below), so the queue never launches it. To resume: AB_TOP30_HOLD = False, rebuild
# ab-top30 and swap the controller. The ab-probe jobs are not affected.
AB_TOP30_HOLD = True
AB_TOP30_LAUNCHED = ("api-dsf", "api-glm54", "nemo-q4-gt", "muse15-q8", "nemo-mxfp4", "nemo-q8-gt", "hy41f-int4", "muse15-q4",
                     "q38fn-q4", "q38fn-q2", "dsf-iq2xxs", "muse15-q5km")
AB_TOP30_PAUSED = tuple(k for k in AB_TOP30 if k not in AB_TOP30_LAUNCHED) if AB_TOP30_HOLD else ()
# Third TB 4.1 attempt for the index top 30 (user, 2026-12-26 ~10:00, same message; Space index.json of 2026-12-26, the same
# rows as ab-top30 + dsf-q2kxl): rows whose first TB 4.1 attempt is on the TB 4.1 board with a score. Each already has its
# second attempt (tb41-pv2-<row>, 2026-12-21..23), so this is attempt 3: jobs rep3-tb41-pi-<row>, read as attempt 3 by
# scripts/build_tb_json.py (runs.py BOARDS["tb41"]["repeats"]). Same settings, serving and flavor as the row's first attempt
# (tb41-pv, new2-tb41-pi or mag-tb41-pi), except JOB_TIMEOUT=48h: first attempts often hit the 24h job limit and needed
# tb41-res fix reruns (agent time limits per task are unchanged, 1x). Not priority; submitted after the DeepSWE / TB 2.1
# repeats. Left out: rows whose first attempt is not on the board yet (gap-tb41-pi / nemogt-tb41-pi, running or unpublished;
# hy41f-int4; nemogsq-iq2xxs, not queued) and muse15mag-iq3xxs (first attempt incomplete at 47/50: a repeat can't give it a
# score). API row api-dsf: one cpu-basic job at its first attempt's request concurrency (inferact-vllm, no 429s on its TB 4.1
# runs); api-glm54's first attempt is not on the board.
REPEAT_TB41 = ["dsf-q2kxl", "api-dsf", "dsf-iq2xxs", "dsf-iq1s", "muse15-q8", "muse15-nvfp4", "muse15ac-q4km", "muse15-q4",
               "muse15ac-q8", "muse15ac-iq3srco", "q38fn-q4", "muse15ac-iq3xxs", "q38fn-q2"]  # index order
_TB41_FIRST = ("tb41-pv", "new2-tb41-pi", "mag-tb41-pi")
SUITES["rep3-tb41-pi"] = dict(SUITES["tb41-pv"], priority=False, env=SUITES["tb41-pv"]["env"].replace(
    "JOB_TIMEOUT=24h", "JOB_TIMEOUT=48h"), rows=[(k, _row_settings(k, _TB41_FIRST), 1) for k in REPEAT_TB41])
# 2026-12-26 12:40 check: api-dsf's attempt 3 (rep3-tb41-pi-api-dsf, 16 requests on inferact-vllm, 11:05-12:50) ended 46 of
# its first 49 trials on provider 429s (admission_queue_full, upstream shared pool) after Pi's default retries; the verifier
# graded the unfinished work 0 (4.1% vs 43% on attempts 1-2). The whole run is in benchmarks/server_error_trials.json
# (ungraded) and reruns here at 4 requests, as GLM-5.4's 429 reruns: FIX_TASKS={"api-dsf": [all 50]}, job
# rep3-tb41-pi-api-dsf-fix (cpu-basic orchestrator), read as attempt 3 by scripts/build_tb_json.py. Same model, provider,
# effort and time limits. pi_agent.py now fails a trial that ends on a 429 (ModelServerError: rerun, else ungraded).
SUITES["rep3-tb41-pi-fix"] = dict(SUITES["rep3-tb41-pi"], fix=True, fix_prefix="rep3-tb41-pi", priority=True,
                                  rows=[(k, s.replace("N_CONCURRENT=16", "N_CONCURRENT=4"), p)
                                        for k, s, p in SUITES["rep3-tb41-pi"]["rows"] if k == "api-dsf"])
# 2026-12-26 21:38 check: the rerun above scored 48 of its first 49; sound-change-cascade ended on an inferact 429 again
# (ModelServerError, ungraded). A second rerun of it (FIX_TASKS={"api-dsf": ["sound-change-cascade"]}): job
# rep3-tb41-pi-api-dsf-fix-2 (fix_part=2), read after rep3-tb41-pi-api-dsf-fix by scripts/build_tb_json.py. Same serving.
SUITES["rep3-tb41-pi-fix2"] = dict(SUITES["rep3-tb41-pi-fix"], fix_part=2)
# TB 4.1 2nd and 3rd attempts for the index top-30 rows whose first TB 4.1 attempt is complete on the board (>= 48 of 50
# scored) and that have no 2nd/3rd attempt yet (user-approved queue filler, 2026-12-27 18:38 check; Space index.json / tb41.json
# @ 830f34d5, all with TB 2.1 >= 20%). Same settings, serving and flavor as the row's first attempt (nemogt-tb41-pi, gap-tb41-pi,
# hy41-tb41-pi; NemoChonk -gt, NemoChonk MXFP4 and Hy4.1-flash INT4 on one H200, the Muse rows on one RTX PRO 6000), one job
# per attempt like the first, JOB_TIMEOUT=48h as rep3-tb41-pi (agent limits per task unchanged). These rows have no tb41-pv2 run,
# so attempt 2 is rep2-tb41-pi-<row> and attempt 3 rep3-tb41-pi-<row> (scripts/build_tb_json.py, runs.py BOARDS["tb41"]
# ["repeats"]). Not priority: rep2-tb41-pi is submitted with the rep2 suites, the attempt-3 rows go at the end of rep3-tb41-pi.
# Left out: first attempts short of 48 scored (nemo-q8-gt 41/50 and dsfgsq-iq2xxs 38/50 after the 24h limit, muse15gsq-iq2s
# 44/50) and dsfgsq-iq1m (its tb41-res fix parts are still running).
REPEAT_TB41_B = ["nemo-q4-gt", "nemo-mxfp4", "muse15-q5km", "muse15-q5kxl", "muse15gsq-iq3s", "hy41f-int4", "muse15meta-nvfp4",
                 "muse15gsq-iq3xxs", "muse15gsq-iq2xs"]  # index order
_TB41_FIRST_B = ("nemogt-tb41-pi", "gap-tb41-pi", "hy41-tb41-pi")


def _first_tb41_settings(key):
    return next(s for suite in _TB41_FIRST_B for k, s, _ in SUITES[suite]["rows"] if k == key)


SUITES["rep2-tb41-pi"] = dict(SUITES["rep3-tb41-pi"], rows=[(k, _first_tb41_settings(k), 1) for k in REPEAT_TB41_B])
SUITES["rep3-tb41-pi"] = dict(SUITES["rep3-tb41-pi"], rows=SUITES["rep3-tb41-pi"]["rows"] + SUITES["rep2-tb41-pi"]["rows"])
# AutomationBench with Pi (user, 2026-12-26: "I'd prefer to run AutomationBench with pi too"): a diagnostic probe of
# evals/api/ab_pi.py (AGENT=pi), qwen4-q8 on one RTX PRO 6000 as its ab-probe auto-bench run (53.0% in 3.07 h), the same
# subset, serving and 50-response cap, Pi's compaction at the row's context. Job ab-pi-probe-qwen4-q8, results next to the
# auto-bench runs in the private OpenEvals/automationbench-local-results.
SUITES["ab-pi-probe"] = dict(SUITES["ab-probe"], env=SUITES["ab-probe"]["env"] + " AGENT=pi",
                             rows=[r for r in SUITES["ab-probe"]["rows"] if r[0] == "qwen4-q8"])
# AutomationBench for the index top 30 with Pi (user, 2026-12-26 ~11:00: "I want to use Pi for them"; AutomationBench runs
# with Pi only). The ab-top30 rows plus dsf-q2kxl (#1: its ab-probe run was auto-bench), same settings, serving, order and
# slots, AGENT=pi. Normal priority, submitted ahead of the rep2/rep3 repeats. Jobs ab-pi-top30-<row>.
SUITES["ab-pi-top30"] = dict(SUITES["ab-top30"], env=SUITES["ab-probe"]["env"] + " AGENT=pi", rows=sorted(
    [(k, _ab_settings(k, s), 1) for k, s, _ in models.rows("dsf-q2kxl", *AB_TOP30)], key=_ab_order))
# 2026-12-26 13:00: ab-pi-top30-api-dsf finished 300/300 at 61.0%, but 11 tasks ended on provider 429s (inferact-vllm
# admission_queue_full) after Pi's old 3 short retries (10 scored 0). Only those 11 rerun, on the PR #135 retries, in a new
# folder: FIX_TASKS={"api-dsf": [11 tasks]}, job ab-pi-top30-api-dsf-fix (cpu-basic, TASKS -> evals/api/local.py). The
# original folder is kept; evals/api/ab_merge.py puts the fix run's task results in place of the originals' (as DeepSWE's
# -fix runs) and writes <fix>/attempt-1/merged-summary.json. Same model, provider, effort, slots.
SUITES["ab-pi-top30-fix"] = dict(SUITES["ab-pi-top30"], fix=True, fix_prefix="ab-pi-top30", priority=True,
                                 rows=[r for r in SUITES["ab-pi-top30"]["rows"] if r[0] == "api-dsf"])
# 2026-12-26 ~19:30: ab-pi-top30-muse15meta-nvfp4 (Meta's NVFP4 on vLLM) scored 13/77 with 60 of 77 tasks at the 50-step
# cap: vLLM's muse_glimmer tool parser JSON-decodes every argument, so api_fetch's params/body (JSON text by schema) reached
# Pi as objects and failed validation on every call that had them; Pi skips the step budget's hook for calls that fail
# validation (steps up to 84). Held (OFF_KEYS) and cancelled, results kept. It reruns from scratch in a new folder with
# ab_pi.py restoring string arguments for that parser (DECODE_ALL_PARSERS): job ab-pi-top30-r2-muse15meta-nvfp4, same
# settings, serving, flavor and slots as its ab-pi-top30 spec.
SUITES["ab-pi-top30-r2"] = dict(SUITES["ab-pi-top30"], priority=True,
                                rows=[r for r in SUITES["ab-pi-top30"]["rows"] if r[0] == "muse15meta-nvfp4"])
# AutomationBench with Pi for the index-vs-VRAM Pareto frontier rows outside the index top 30 (user, 2026-12-27 ~13:40:
# "yes, queue them and keep tonight's publish"; live Space index.json/memory of the 12:56 publish). LFM3 1.7B (two
# frontier rows) is left out (user agreed: too small to score). Same terms as ab-pi-top30 (AGENT=pi, the 300-task subset,
# the 50-response cap, string arguments where the vLLM tool parser needs them, private OpenEvals/automationbench-local-results),
# each row on its own engine, build and flavor from models.yaml = its index runs (Puli 1.5: the patched vLLM on one H200;
# the Muse GGUFs: one RTX PRO 6000). Normal priority, submitted after rep2/gap2-tb41 and ahead of the rep3 specs.
# The AutomationBench board's first publish does not wait for these rows (scripts/build_ab_json.py reads ab-pi-top30
# and the probe only). Jobs ab-pi-frontier-<row>.
# 2026-12-27 ~14:05 (user: "Yeah"): the two top-30 frontier rows with no AutomationBench run (AB_TOP30 predates them),
# Ora 3.1bpw (#10) and Ora 2.5bpw (#15), join here, on their index serving (one RTX PRO 6000 each). They are not in
# AB_TOP30, so the board's first publish (31 rows) does not wait for them either.
AB_FRONTIER = ["puli15", "muse15ac-gsqiq2xxss", "muse15mag-iq2xxs", "muse15ac-iq2xxsrm",  # by minimum VRAM
               "muse15ora-2p5", "muse15ora-3p1"]
SUITES["ab-pi-frontier"] = dict(SUITES["ab-pi-top30"], rows=sorted(
    [(k, _ab_settings(k, s), 1) for k, s, _ in models.rows(*AB_FRONTIER)], key=_ab_order))
# AutomationBench with Pi for every other RANKED local index row (user, 2026-12-27 ~19:50: "AutomationBench for the remaining
# rows, then new models"; considering AutomationBench for the index, which needs a score for every row). Live Space
# index.json of 2026-12-27 evening (99 ranked rows), minus the rows already in ab-pi-top30 (30 + the ab-pi-probe row) or
# ab-pi-frontier (6), minus the API rows (api-qwen4-xhigh, api-qwen4, api-inkling: provider cost, asked separately).
# Low scorers are included (LFM3 1.7B, Puli-class rows) so every ranked row gets a score. Not here: unranked rows
# (Neutrino-2, GigaChat4, glm54ac-iq1m, nanb43-q6k) and rows off the queue (OFF_KEYS / licence holds; OFF_QUEUE: the
# ranked Qwen3.8-27B super-adapter rows sa27-q8 / sa27-q4km, user 2026-12-25 "model is no longer relevant"). Same terms as
# ab-pi-frontier: the ab-pi-top30 AutomationBench terms (AGENT=pi, the 300-task subset, the 50-response cap, string
# arguments where the vLLM tool parser needs them, private OpenEvals/automationbench-local-results, JOB_TIMEOUT 48h, not
# priority), each row on its index serving from models.yaml (engine, build, flavor, slots, card patches; checked equal to
# its Pi DeepSWE / TB 2.1 specs), N_CONCURRENT = the row's server slots. Submitted LAST (after rep3 and the other
# end-of-queue suites), so the repeats and TB 4.1 attempts go first. The AutomationBench board's first publish does not
# wait for these rows (scripts/build_ab_json.py reads ab-pi-top30 and the probe only). Jobs ab-pi-rest-<row>.
# Effort reruns (user, 2026-12-27 ~20:45, "yes to all three, go ahead"; index v0.2): every model is ranked at the HIGHEST
# reasoning effort its developer officially supports, every quant at the same level. The rows below ran DeepSWE and TB 2.1 at
# high (their template's default, or REASONING_EFFORT=high) and get one new attempt each at the top level: their models.yaml
# twins <row>-max / <row>-xhigh (the base row with REASONING_EFFORT changed, nothing else). Specs are the rows' Pi DeepSWE /
# TB 2.1 specs (rep2-deepswe-pi / rep2-tb21-pi: all 113 DeepSWE tasks in ceil(113/29) = 4 jobs, ROW_TASKS; all 88 TB 2.1
# tasks in one job) with only REASONING_EFFORT, job names and GIT_REF different. Each job checks at start-up that the
# served prompt carries the level (harbor_hf/reasoning_effort.py, REASONING_EFFORT_MODE fail). Not priority; submitted
# effort-nemo before ab-pi-rest, then effort-dsf, effort-qwen4, effort-inkling (verify QUEUE_ORDER). Jobs
# effort-<family>-<bench>-pi-<row>[-<n>]. The old high rows stay on the boards as unranked extras once these land.
# - NemoChonk at max: nemo-mxfp4-max (vLLM; models.yaml since 12-26) first, then the other 7 rows.
# - DeepSeek-V4.1-Flash at max ("xhigh" maps to 75 = high in its template; only max gives 100); api-dsf-max ~$25.
# - Qwen4 and its fine-tunes at xhigh: the 31 GPU rows in index order. tcap-fp8 / tcap-nvfp4 are left out (their xhigh
#   twins tcap-fp8-xhigh / tcap-nvfp4-xhigh already ran); qwen4-exl3 rows: TabbyAPI passes reasoning_effort to the template
#   (pinned 9c601088, checked in its source) and the preflight confirms it live. api-qwen4-xhigh2 is Qwen4 at real xhigh
#   (api-qwen4 and api-qwen4-xhigh both ran at high), ~$20.
# - Inkling 2 Mini at xhigh (0.99; high = 0.9). api-inkling-xhigh was built "off" (~$85-110 for both benchmarks, its
#   DeepSWE run cost $44.43 at high, above the ~$100 per row the user allowed without asking); turned ON by the user on
#   2026-12-27 ~21:45 ("yes queue Inkling API"), at effort-inkling's usual place in the order.
EFFORT_FAMILIES = {
    "nemo": ["nemo-mxfp4-max", "nemo-q4-gt-max", "nemo-q8-gt-max", "nemogsq-iq2xs-max", "nemogsq-iq3s-max",
             "nemogsq-iq3xxs-max", "nemogsq-iq2xxs-max", "nemogsq-iq2s-max"],
    "dsf": ["api-dsf-max", "dsf-q2kxl-max", "dsf-iq2xxs-max", "dsf-iq1s-max", "dsfgsq-iq2xxs-max", "dsfgsq-iq1m-max",
            "dsfgsq-iq1s-max"],
    "qwen4": ["api-qwen4-xhigh2"] + [f"{k}-xhigh" for k in (
        "nvfp4", "quasar-q8", "qwen4-q8", "qwen4-exl3", "gsq-iq3xxs", "ablit-q2", "gsq-q3kxl", "quasar-q4xl", "gsq-iq3s",
        "swift-fp8", "quasar-q4km", "ablit-q4", "qwen4-q4", "gsq-q4ks", "qwen4ora-2p6", "qwen4-exl3-16gb", "qwen4-q2",
        "gsq-q3k", "gsq-q2kxl", "tcap-q4km", "quasar-iq3s", "tcap-q8", "qwen4-piad-q8", "swift-q4", "quasar-iq2s",
        "gsq-iq2s", "unbound-q4km", "gsq-q3kxxs", "quasar-q2kxl", "qwen4-iq1", "quasar-iq1s")],  # index order
    "inkling": ["api-inkling-xhigh", "inkling-q4-xhigh", "inkling-q8-xhigh", "inkling-q2-xhigh", "inkling-iq1-xhigh"],
}
EFFORT_OFF = ()  # none: api-inkling-xhigh turned on by the user (2026-12-27 ~21:45)
# Effort twin -> base row (the model's earlier, lower-effort row).
EFFORT_BASE = {k: {"api-qwen4-xhigh2": "api-qwen4"}.get(k, k.rsplit("-", 1)[0])
               for ks in EFFORT_FAMILIES.values() for k in ks}
for _f, _keys in EFFORT_FAMILIES.items():
    _rows = [(k, s, 1) for k, s, _ in models.rows(*_keys)]
    SUITES[f"effort-{_f}-deepswe-pi"] = dict(SUITES["rep2-deepswe-pi"], priority=False, rows=_rows)
    SUITES[f"effort-{_f}-tb21-pi"] = dict(SUITES["rep2-tb21-pi"], priority=False, rows=_rows)
EFFORT_SUITES = tuple(f"effort-{f}-{b}-pi" for f in EFFORT_FAMILIES for b in ("tb21", "deepswe"))
# 2026-12-27 21:38 check: api-dsf-max's four DeepSWE parts (effort-dsf-deepswe-pi-api-dsf-max-1..4, 16 requests each on
# inferact-vllm, launched together with its TB 2.1 job at 21:25) ended within 5-10 min: 105 of 113 trials stopped on provider
# 429s ("temporarily rate-limited upstream"; ModelServerError, ungraded), 8 graded. The 105 rerun here at 4 requests per job,
# as the earlier api-dsf 429 reruns (rep3-tb41-pi-fix): FIX_TASKS={"api-dsf-max": [105 tasks]}, 2 jobs
# effort-dsf-deepswe-pi-api-dsf-max-fix-1/-2 (cpu-basic), read after the parts (runs.DEEPSWE_ATTEMPT1). Same model, provider,
# effort (max) and time limits; priority (fix tier).
SUITES["effort-dsf-deepswe-pi-fix"] = dict(SUITES["effort-dsf-deepswe-pi"], fix=True, fix_prefix="effort-dsf-deepswe-pi",
                                           row_tasks=False, max_part=53, priority=True,
                                           rows=[(k, s.replace("N_CONCURRENT=16", "N_CONCURRENT=4"), p)
                                                 for k, s, p in SUITES["effort-dsf-deepswe-pi"]["rows"] if k == "api-dsf-max"])
# Same check: api-dsf-max's TB 2.1 job (16 requests) finished 88/88 with 67 graded; 21 trials ended on the same provider
# 429s (ungraded), below the 85 the board needs. They rerun at 4 requests: FIX_TASKS={"api-dsf-max": [21 tasks]}, one job
# effort-dsf-tb21-pi-api-dsf-max-fix (cpu-basic), read last (runs.first_attempt_runs). Priority (fix tier).
# 2026-12-30 09:38 check: dsf-iq1s-max's TB 2.1 job (effort-dsf-tb21-pi-dsf-iq1s-max, 2x RTX PRO 6000, ended 12-29) has 69 of 88
# scored: 19 trials stopped on "Preinstalling pi@1.10.0 failed" (npm ETARGET / registry errors; ungraded), below the 85 its max
# row needs to rank. They rerun with the row's own spec (same GGUF, build, serving, effort max, flavor, N_CONCURRENT):
# FIX_TASKS += {"dsf-iq1s-max": [19 tasks]}, one job effort-dsf-tb21-pi-dsf-iq1s-max-fix, read last (runs.first_attempt_runs).
SUITES["effort-dsf-tb21-pi-fix"] = dict(SUITES["effort-dsf-tb21-pi"], fix=True, fix_prefix="effort-dsf-tb21-pi", priority=True,
                                        rows=[(k, s.replace("N_CONCURRENT=16", "N_CONCURRENT=4"), p)
                                              for k, s, p in SUITES["effort-dsf-tb21-pi"]["rows"]
                                              if k in ("api-dsf-max", "dsf-iq1s-max")])
# 2026-12-28 00:38 check: api-qwen4-xhigh2's DeepSWE parts (effort-qwen4-deepswe-pi-api-qwen4-xhigh2-1..4) ended with 108 of
# 113 graded: 4 trials lost to "HF sandbox unreachable ... Your endpoint is in error" and 1 to a verifier timeout (4,500 s),
# below the 110 the board needs. The 5 rerun here: FIX_TASKS={"api-qwen4-xhigh2": [5 tasks]}, one job
# effort-qwen4-deepswe-pi-api-qwen4-xhigh2-fix (cpu-basic), read after the parts (runs.DEEPSWE_ATTEMPT1). Same model, provider,
# effort (xhigh), requests and time limits; priority (fix tier).
SUITES["effort-qwen4-deepswe-pi-fix"] = dict(SUITES["effort-qwen4-deepswe-pi"], fix=True, fix_prefix="effort-qwen4-deepswe-pi",
                                             row_tasks=False, max_part=53, priority=True,
                                             rows=[(k, s, p) for k, s, p in SUITES["effort-qwen4-deepswe-pi"]["rows"]
                                                   if k == "api-qwen4-xhigh2"])
# 2026-12-28 06:08 verify: nemo-q4-gt-max's TB 2.1 job (effort-nemo-tb21-pi-nemo-q4-gt-max, 6b318301) ended with 84 of the
# 88 board tasks scored: llama-server (b13119, max effort) segfaulted at 02:31 and 4 trials ended on ModelServerError ("503
# Loading model") while it restarted, below the 85 the board needs. The 4 rerun here: FIX_TASKS={"nemo-q4-gt-max": [4 tasks]},
# one job effort-nemo-tb21-pi-nemo-q4-gt-max-fix (one H200, same serving, effort and time limits), read last
# (runs.first_attempt_runs). Priority (fix tier).
SUITES["effort-nemo-tb21-pi-fix"] = dict(SUITES["effort-nemo-tb21-pi"], fix=True, fix_prefix="effort-nemo-tb21-pi", priority=True,
                                         rows=[(k, s, p) for k, s, p in SUITES["effort-nemo-tb21-pi"]["rows"]
                                               if k == "nemo-q4-gt-max"])
# 2026-12-28 ~11:10 (helper for the 09:38 check's NEXT CHECK note): nemo-q8-gt-max's DeepSWE parts 1-4
# (effort-nemo-deepswe-pi-nemo-q8-gt-max-1..4) all ended with 108 of 113 scored: pebble-durability-wait-apis (part 1, sandbox
# death) and the 4 trials of part 2 that ended on ModelServerError while llama-server restarted after its 04:35 segfault
# (numba-stencil-boundary-modes, pest-character-class-coalescing, pwntools-tube-multiplexing,
# returns-validated-error-accumulation), below the 110 the board needs. The 5 rerun here: FIX_TASKS={"nemo-q8-gt-max": [5
# tasks]}, one job effort-nemo-deepswe-pi-nemo-q8-gt-max-fix (one H200, same serving, effort and time limits; pebble and
# pwntools on cpu-xl sandboxes as in rq-deepswe-pi-fix), read after the parts (runs.DEEPSWE_ATTEMPT1). Priority (fix tier).
SUITES["effort-nemo-deepswe-pi-fix"] = dict(SUITES["effort-nemo-deepswe-pi"], fix=True, fix_prefix="effort-nemo-deepswe-pi",
                                            row_tasks=False, max_part=53, priority=True,
                                            env=SUITES["effort-nemo-deepswe-pi"]["env"] + " HF_JOBS_TASK_FLAVORS="
                                            "pebble-durability-wait-apis=cpu-xl,pwntools-tube-multiplexing=cpu-xl",
                                            rows=[(k, s, p) for k, s, p in SUITES["effort-nemo-deepswe-pi"]["rows"]
                                                  if k == "nemo-q8-gt-max"])
# 2026-12-28 18:38 check: swift-fp8-xhigh's DeepSWE parts (effort-qwen4-deepswe-pi-swift-fp8-xhigh-1..4) ended with 109 of 113
# graded, below the 110 the board needs: 4 trials lost to sandbox deaths ("HF sandbox unreachable ... Your endpoint is in error"
# for anko-default-function-arguments, kombu-virtual-queue-dead-lettering, pebble-durability-wait-apis; a 502 from the sandbox
# API for superjson-error-stack-serialization). The 4 rerun here: FIX_TASKS={"swift-fp8-xhigh": [4 tasks]}, one job
# effort-qwen4-deepswe-pi-swift-fp8-xhigh-fix (one H200, the row's vLLM serving, effort and time limits; all 4 on cpu-xl
# sandboxes as in rq-deepswe-pi-fix), read after the parts (runs.DEEPSWE_ATTEMPT1). Own suite, so the api-qwen4-xhigh2 fix
# spec is unchanged. Priority (fix tier).
SUITES["effort-qwen4-deepswe-pi-fix2"] = dict(SUITES["effort-qwen4-deepswe-pi"], fix=True, fix_prefix="effort-qwen4-deepswe-pi",
                                              row_tasks=False, max_part=53, priority=True,
                                              env=SUITES["effort-qwen4-deepswe-pi"]["env"] + " HF_JOBS_TASK_FLAVORS=" + ",".join(
                                                  f"{t}=cpu-xl" for t in ("anko-default-function-arguments",
                                                                          "kombu-virtual-queue-dead-lettering",
                                                                          "pebble-durability-wait-apis",
                                                                          "superjson-error-stack-serialization")),
                                              rows=[(k, s, p) for k, s, p in SUITES["effort-qwen4-deepswe-pi"]["rows"]
                                                    if k == "swift-fp8-xhigh"])
# 2026-12-28 (user: "Yes, sounds good"): api-dsf-max (#2, 78.9, 1 attempt) vs dsf-q2kxl (#1, 81.4, 3 attempts) is not
# separated by a paired test (index-level difference +2.4, 95% bootstrap [-2.9, +7.8], p = 0.39; PLAN.md), so api-dsf-max gets
# its 2nd and 3rd attempts on DeepSWE-113 and TB 2.1 (~$50 of provider cost). Same model, provider, effort (max) and time
# limits as effort-dsf-*-pi, cpu-basic orchestrator and sandboxes, but 4 requests per job (16 hit provider 429s) and DeepSWE
# in 2 parts of <= 57 tasks (ROW_TASKS effort/row_tasks_effort.json) to keep the total load near the fix runs' that worked.
# Requests tier (rq-), not priority. Jobs keep the names the boards read for repeats (job_prefix):
# rep<n>-deepswe-pi-api-dsf-max-1/-2 and rep<n>-tb21-pi-api-dsf-max.
for _a in (2, 3):
    for _b in ("deepswe", "tb21"):
        SUITES[f"rq-rep{_a}dsf-{_b}-pi"] = dict(
            SUITES[f"effort-dsf-{_b}-pi"], priority=False, job_prefix=f"rep{_a}-{_b}-pi",
            **({"max_part": 57} if _b == "deepswe" else {}),
            rows=[(k, s.replace("N_CONCURRENT=16", "N_CONCURRENT=4"), p)
                  for k, s, p in SUITES[f"effort-dsf-{_b}-pi"]["rows"] if k == "api-dsf-max"])
# Index repeats at top effort (user, 2026-12-28 ~13:35: "we want repeated attempts of models on DeepSWE + TB 2.1 before we want
# repeated attempts on AutomationBench (and TB 4.1 lastly)"; approved filler): every kept index top-30 row with fewer than 3
# attempts on DeepSWE or TB 2.1 at the effort it will be ranked at. Those are the effort twins: the 11 provisional top-30 rows
# (ranked at high until their max rerun in effort-nemo / effort-dsf lands, after which they have 1 attempt) and the two NemoChonk
# rows already ranked at max with 1 attempt. Each gets attempts 2 and 3 on DeepSWE-113 and TB 2.1 with exactly its effort
# rerun's spec (models.yaml twin, top effort; DeepSWE parts from ROW_TASKS effort/row_tasks_effort.json), queued after the
# effort reruns. Jobs keep the names the boards read for repeats (job_prefix): rep<n>-deepswe-pi-<twin>-<part>,
# rep<n>-tb21-pi-<twin>. The other top-30 rows have their 3 attempts done, running or queued (rep2/rep3-*); api-dsf-max's are
# rq-rep{2,3}dsf (CPU only). Index order.
REPEAT_TOP30_EFF = ["dsf-q2kxl-max", "dsf-iq1s-max", "dsf-iq2xxs-max", "nemo-q4-gt-max", "dsfgsq-iq2xxs-max", "nemo-mxfp4-max",
                    "nemo-q8-gt-max", "nemogsq-iq3s-max", "nemogsq-iq2xs-max", "nemogsq-iq3xxs-max", "dsfgsq-iq1m-max",
                    "nemogsq-iq2s-max", "nemogsq-iq2xxs-max"]
for _a in (2, 3):
    for _b in ("tb21", "deepswe"):
        _eff = {k: (s, p) for f in ("nemo", "dsf") for k, s, p in SUITES[f"effort-{f}-{_b}-pi"]["rows"]}
        SUITES[f"rep{_a}top-{_b}-pi"] = dict(SUITES[f"effort-nemo-{_b}-pi"], priority=False, job_prefix=f"rep{_a}-{_b}-pi",
                                             rows=[(k, *_eff[k]) for k in REPEAT_TOP30_EFF])
# 2026-12-29 00:38 check: nemo-q4-gt-max's 2nd TB 2.1 attempt (rep2-tb21-pi-nemo-q4-gt-max) ended with 67 of 88 scored: 22
# trials failed "Preinstalling pi@1.10.0" on an npm registry 404 (~19:59 UTC 12-28, transient; later trials installed fine),
# below the 85 the board needs. The 22 rerun as rep2-tb21-pi-nemo-q4-gt-max-fix (read after the attempt), same serving and
# effort as the attempt (rep2top-tb21-pi), FIX_TASKS <scratchpad>/rep2top_tb21_fix.json. Fix tier (priority).
SUITES["rep2top-tb21-pi-fix"] = dict(SUITES["rep2top-tb21-pi"], fix=True, fix_prefix="rep2-tb21-pi", priority=True,
                                     rows=[r for r in SUITES["rep2top-tb21-pi"]["rows"] if r[0] == "nemo-q4-gt-max"])
# 2026-12-29 02:08 check: the same npm 404 hit nemo-q4-gt-max's 3rd TB 2.1 attempt (rep3-tb21-pi-nemo-q4-gt-max): it ended with
# 77 of 88 scored, 11 trials lost to "Preinstalling pi@1.10.0" ETARGET. The 11 rerun as rep3-tb21-pi-nemo-q4-gt-max-fix (read
# after the attempt), same serving and effort as the attempt (rep3top-tb21-pi), FIX_TASKS <scratchpad>/rep3top_tb21_fix.json.
SUITES["rep3top-tb21-pi-fix"] = dict(SUITES["rep3top-tb21-pi"], fix=True, fix_prefix="rep3-tb21-pi", priority=True,
                                     rows=[r for r in SUITES["rep3top-tb21-pi"]["rows"] if r[0] == "nemo-q4-gt-max"])
# 2026-12-29 06:38 check: the same npm ETARGET/404 on "Preinstalling pi@1.10.0" (12-28 ~19:59 UTC) also hit DeepSWE and TB 2.1
# jobs of kept rows that were running then; their logs show the lost trials (plus a few sandbox deaths and verifier timeouts in
# the same jobs). Each row's unscored tasks rerun once, same serving, effort and time limits as the run they complete, read
# after it (runs.DEEPSWE_ATTEMPT1 / rep<a>-deepswe-pi-<row>-fix / <first>-fix for TB 2.1); fix tier (priority). FIX_TASKS
# <scratchpad>/pi1228_{rep2_deepswe,rep3_deepswe,effort_deepswe,effort_tb21}_fix.json, keyed by row:
#   DeepSWE attempt 2 of nemo-q4-gt-max: 86 of 113 graded -> 27 tasks (rep2-deepswe-pi-nemo-q4-gt-max-fix)
#   DeepSWE attempt 3 of nemo-q4-gt-max: 75 of 113 graded -> 38 tasks (rep3-deepswe-pi-nemo-q4-gt-max-fix)
#   effort DeepSWE: dsf-q2kxl-max 20, inkling-q4-xhigh 37 (parts 1, 3, 4; part 2 still running), nemogsq-iq2xxs-max 13
#     (parts 1-3; part 4 still running), qwen4-piad-q8-xhigh 14
#   effort TB 2.1: nemogsq-iq2xxs-max 81/88 scored -> 8 tasks, qwen4-piad-q8-xhigh 78/88 -> 11 tasks
# Rows that are pruned, tied, skipped or dropped (PRUNED_1228 etc.) lost trials too but get no fix (no new work for them).
# The api-qwen4/swift/nemo-q8 fix suites of these families are unchanged: these are new suites with their own rows.
PI1228_FIX = {
    "rep2top-deepswe-pi-fix": ("rep2top-deepswe-pi", "rep2-deepswe-pi", ("nemo-q4-gt-max",)),
    "rep3top-deepswe-pi-fix": ("rep3top-deepswe-pi", "rep3-deepswe-pi", ("nemo-q4-gt-max",)),
    "effort-dsf-deepswe-pi-fix2": ("effort-dsf-deepswe-pi", "effort-dsf-deepswe-pi", ("dsf-q2kxl-max",)),
    "effort-inkling-deepswe-pi-fix": ("effort-inkling-deepswe-pi", "effort-inkling-deepswe-pi", ("inkling-q4-xhigh",)),
    "effort-nemo-deepswe-pi-fix2": ("effort-nemo-deepswe-pi", "effort-nemo-deepswe-pi", ("nemogsq-iq2xxs-max",)),
    "effort-qwen4-deepswe-pi-fix3": ("effort-qwen4-deepswe-pi", "effort-qwen4-deepswe-pi", ("qwen4-piad-q8-xhigh",)),
    "effort-nemo-tb21-pi-fix2": ("effort-nemo-tb21-pi", "effort-nemo-tb21-pi", ("nemogsq-iq2xxs-max",)),
    "effort-qwen4-tb21-pi-fix": ("effort-qwen4-tb21-pi", "effort-qwen4-tb21-pi", ("qwen4-piad-q8-xhigh",)),
}
for _s, (_base, _prefix, _keys) in PI1228_FIX.items():
    SUITES[_s] = dict(SUITES[_base], fix=True, fix_prefix=_prefix, row_tasks=False, max_part=53, priority=True,
                      rows=[r for r in SUITES[_base]["rows"] if r[0] in _keys])
    assert [r[0] for r in SUITES[_s]["rows"]] == list(_keys), _s
# 2026-12-29 18:38 check (queued ~20:45): dsf-q2kxl-max's 2nd DeepSWE attempt (rep2-deepswe-pi-dsf-q2kxl-max-1..4) ended at 109
# of 113 scored, under the 110 an attempt needs to count: koota-composite-trait-aspects and pwntools-tube-multiplexing (verifier
# timeout after 4500 s; cpu-xl sandboxes, as in rq-deepswe-pi-fix), pest-character-class-coalescing and
# sqlfmt-create-table-ddl-formatting (sandbox 503). The 4 rerun as rep2-deepswe-pi-dsf-q2kxl-max-fix (one job, h200x2 as the
# row, same serving and max effort), read after the parts; FIX_TASKS <scratchpad>/dsf_q2kxl_rep2_deepswe_fix.json. Fix tier
# (priority). A kept row (#2 on v0.3): standing autonomy. nemo-q8-gt-max had the same 109/113 but is dropped: no fix.
SUITES["rep2top-deepswe-pi-fix2"] = dict(SUITES["rep2top-deepswe-pi"], fix=True, fix_prefix="rep2-deepswe-pi", row_tasks=False,
                                         max_part=53, priority=True,
                                         rows=[r for r in SUITES["rep2top-deepswe-pi"]["rows"] if r[0] == "dsf-q2kxl-max"],
                                         env=SUITES["rep2top-deepswe-pi"]["env"] + " HF_JOBS_TASK_FLAVORS=" + ",".join(
                                             f"{t}=cpu-xl" for t in ("koota-composite-trait-aspects",
                                                                     "pwntools-tube-multiplexing")))
# 2026-12-28 12:38 check: api-dsf-max's repeat parts launched 11:56 on code before PR #222 (Pi's provider-429 retries) and lost
# about half their trials to upstream 429s (ungraded). The tasks the finished parts left unscored rerun on current code, as the
# boards read them: rep2-deepswe-pi-api-dsf-max-fix (attempt 2, part 1: 30 tasks, FIX_TASKS rep2dsf_deepswe_fix.json) and
# rep3-deepswe-pi-api-dsf-max-fix (attempt 3, part 2: 29 tasks, rep3dsf_deepswe_fix.json); cpu-basic, 4 requests. ONE job at a
# time against the provider's rate limit: the rep3 fix is held (RQ_REP_DSF_SERIAL, OFF_KEYS) until the rep2 fix has ended; the
# next check turns it on. The still-running parts' unscored tasks follow later as -fix-2 (fix_part=2). Fix tier (priority).
for _a in (2, 3):
    SUITES[f"rq-rep{_a}dsf-deepswe-pi-fix"] = dict(SUITES[f"rq-rep{_a}dsf-deepswe-pi"], fix=True, fix_prefix=f"rep{_a}-deepswe-pi",
                                                  row_tasks=False, max_part=57, priority=True)
# 15:38 check: the rep2 fix (30/30 scored) has ended, so the rep3 fix is released (RQ_REP_DSF_SERIAL False).
RQ_REP_DSF_SERIAL = False
# 2026-12-28 15:38 check: all six repeat parts and the rep2 fix have ended. The unscored tasks of the four other parts (provider 429s)
# rerun as the boards read them, ONE job at a time (provider rate limit; total repeat spend kept under ~$70): attempt 2 DeepSWE
# part 2 (25 tasks, job rep2-deepswe-pi-api-dsf-max-fix-2, fix_part=2), attempt 2 TB 2.1 (19, rep2-tb21-pi-api-dsf-max-fix),
# attempt 3 DeepSWE part 1 (29, rep3-deepswe-pi-api-dsf-max-fix-2), attempt 3 TB 2.1 (19, rep3-tb21-pi-api-dsf-max-fix);
# cpu-basic, 4 requests, fix tier. FIX_TASKS <scratchpad>/rep{2,3}dsf_{deepswe_fix2,tb21_fix}.json. All four are held
# (RQ_REP_DSF_HELD, OFF_KEYS); each later check releases the next in this order once the running api-dsf-max fix has ended.
for _a in (2, 3):
    SUITES[f"rq-rep{_a}dsf-deepswe-pi-fix2"] = dict(SUITES[f"rq-rep{_a}dsf-deepswe-pi-fix"], fix_part=2)
    SUITES[f"rq-rep{_a}dsf-tb21-pi-fix"] = dict(SUITES[f"rq-rep{_a}dsf-tb21-pi"], fix=True, fix_prefix=f"rep{_a}-tb21-pi",
                                               row_tasks=False, priority=True)
# 2026-12-28 18:38 check: the attempt-3 DeepSWE fix (rq-rep3dsf-deepswe-pi-fix) has ended, so the first held fix (attempt 2
# DeepSWE part 2, rep2-deepswe-pi-api-dsf-max-fix-2) is released; the other three stay held, released one per check.
# 2026-12-28 21:38 check: that fix (rep2-deepswe-pi-api-dsf-max-fix-2) ended with 20 of 25 tasks scored (4 trials lost to the
# npm ETARGET Pi install failure, 1 verifier timeout), leaving attempt 2 at 108/113 graded. Per the $250 plan an incomplete fix
# gets its own fix before the next held key: the 5 tasks rerun as rep2-deepswe-pi-api-dsf-max-fix-3 (fix_part=3, read after
# -fix-2; FIX_TASKS <scratchpad>/rep2dsf_deepswe_fix3.json), on inferact-vllm, cpu-basic, fix tier. The other three stay held.
SUITES["rq-rep2dsf-deepswe-pi-fix3"] = dict(SUITES["rq-rep2dsf-deepswe-pi-fix"], fix_part=3)
# 2026-12-29 00:38 check: fix-3 ended COMPLETED with 5/5 scored (attempt 2 DeepSWE 113/113) and inferact-vllm has no running job,
# so its next held key is released: attempt 2 TB 2.1 (19 tasks, rep2-tb21-pi-api-dsf-max-fix). Plan spend $127.37 (spend.py).
# 2026-12-29 03:38 check: that fix ended COMPLETED with 19/19 scored (attempt 2 of api-dsf-max is complete on both boards) and
# inferact-vllm has no running job, so its next held key is released: attempt 3 DeepSWE part 1 (29 tasks,
# rep3-deepswe-pi-api-dsf-max-fix-2). Plan spend $165.78 (spend.py).
# 2026-12-29 06:38 check: that fix ended COMPLETED with 29/29 scored and inferact-vllm has no running job, so its last held key
# is released: attempt 3 TB 2.1 (19 tasks, rep3-tb21-pi-api-dsf-max-fix). Plan spend $195.99 (spend.py).
RQ_REP_DSF_RELEASED = ("rq-rep2dsf-deepswe-pi-fix2__api-dsf-max-2", "rq-rep2dsf-deepswe-pi-fix3__api-dsf-max-3",
                       "rq-rep2dsf-tb21-pi-fix__api-dsf-max", "rq-rep3dsf-deepswe-pi-fix2__api-dsf-max-2",
                       "rq-rep3dsf-tb21-pi-fix__api-dsf-max")
RQ_REP_DSF_HELD = ()
AB_REST = ["nemogsq-iq2xs", "nemogsq-iq3s", "nemogsq-iq3xxs", "nemogsq-iq2s", "nvfp4", "quasar-q8", "tcap-fp8-xhigh",
           "tcap-nvfp4-xhigh", "tcap-nvfp4", "qwen4-exl3", "gsq-iq3xxs", "ablit-q2", "tcap-fp8", "gsq-q3kxl", "quasar-q4xl",
           "gsq-iq3s", "swift-fp8", "quasar-q4km", "ablit-q4", "qwen4-q4", "gsq-q4ks", "qwen4ora-2p6", "qwen4-exl3-16gb",
           "qwen4-q2", "gsq-q3k", "gsq-q2kxl", "tcap-q4km", "quasar-iq3s", "tcap-q8", "q38fn-iq1", "qwen4-piad-q8",
           "swift-q4", "quasar-iq2s", "gsq-iq2s", "sabi15-q8", "unbound-q4km", "gsq-q3kxxs", "quasar-q2kxl",
           "inkling-q4", "inkling-q8", "qwen4-iq1", "inkling-q2", "flint-q4", "inkling-iq1", "quasar-iq1s",
           "nanb43-bf16v", "flint-q8", "flint-q2", "nanb43-q8", "flint-iq1m", "nanb43-q4km", "lfm3-q80", "muse15ac-iq2xxs",
           "lfm3-bf16", "lfm3-qadq40", "lfm3-nvfp4", "lfm3-q4km"]  # index order
# AutomationBench follows the effort policy (user, 2026-12-27 ~20:45; supersedes the 2026-12-25 default-effort decision for
# new runs): each ab-pi-rest row not launched by then runs as its top-effort twin (models.yaml <row>-max / <row>-xhigh:
# NemoChonk GSQ max, Qwen4 family and Inkling xhigh). The rows below had launched at high (their template default) and keep
# running unchanged; tcap-fp8-xhigh already ran at xhigh. tcap-nvfp4 (high, not launched) is dropped: its xhigh twin
# tcap-nvfp4-xhigh is in the list. Muse, Qwen3.8 (q38fn), Sabi, Flint, Nanbeige and LFM3 rows are unchanged (at their top
# level or without an effort setting). API rows (user, same message): api-qwen4-xhigh2 (Qwen4 at real xhigh; api-qwen4 and
# api-qwen4-xhigh both ran at high, so this one AutomationBench run stands for both) and api-inkling-xhigh, ~$2-10 each.
AB_REST_LAUNCHED_HIGH = ("quasar-q8", "gsq-iq3xxs", "ablit-q2", "tcap-fp8", "quasar-q4xl", "gsq-iq3s",
                         # launched 20:57-21:06, while the switch was being merged (PR #182)
                         "swift-fp8", "ablit-q4", "quasar-q4km", "qwen4-q4", "qwen4-q2",
                         # ran at high; kept (user, 2026-12-27 ~21:55), so its queued xhigh twin is dropped
                         "gsq-q2kxl")
# AutomationBench rows that ran or launched at high stay as they are, with no reruns at top effort (user, 2026-12-27
# ~21:45: "keep the AutomationBench high rows"); their boards label them "high" (EFFORT_LABELS=1; api-dsf sent no effort:
# "provider default"). ab-pi-top30 and the ab-pi-probe row; ab-pi-rest's are AB_REST_LAUNCHED_HIGH.
AB_KEPT_HIGH = {"ab-pi-top30": ("api-dsf", "nemogsq-iq2xxs", "dsf-iq1s", "nemo-q4-gt", "nemo-mxfp4", "nemo-q8-gt", "dsf-q2kxl",
                                "dsf-iq2xxs", "dsfgsq-iq2xxs", "dsfgsq-iq1m", "dsfgsq-iq1s"),
                "ab-pi-probe": ("qwen4-q8",)}
AB_REST_DROPPED = ("tcap-nvfp4",)
AB_REST_EFFORT = {k: t for t, k in EFFORT_BASE.items()
                  if k in AB_REST and k not in AB_REST_LAUNCHED_HIGH and not k.startswith("api-")}
AB_REST = [AB_REST_EFFORT.get(k, k) for k in AB_REST if k not in AB_REST_DROPPED] + ["api-qwen4-xhigh2", "api-inkling-xhigh"]
# New request rows (user, 2026-12-27 ~21:15, AtomicChat Hy4.1-flash Uncensored: "AutomationBench (Pi, top effort) in
# ab-pi-rest"): at Hy4.1's top level (high), queued with their first attempts; verify 2.2 excepts them (rules.AB_REST_REQUESTS)
# until they are ranked. Held by the same probe gate as their rq-* specs.
AB_REST_REQUESTS = (HY41ACU,)
AB_REST += list(AB_REST_REQUESTS)
# 2026-12-28 ~12:05 (user: AutomationBench into the index is the main priority): ab-pi-rest runs in index order (AB_REST is
# index order), so the highest-ranked rows without an AutomationBench score go first; it was sorted by flavor before.
SUITES["ab-pi-rest"] = dict(SUITES["ab-pi-top30"], rows=[(k, _ab_settings(k, s), 1) for k, s, _ in models.rows(*AB_REST)])
# 2026-12-30 (kept ranked row, timed-out run: fix suite): ab-pi-rest-sabi15-q8 (job 6b31c15c, ~5.5 tok/s per request) hit its
# 48 h job limit at ~01:54 with only operations finished (50/300 in the dataset): run.py uploads a domain only once all 50 of its
# tasks are done, so the ~200 tasks done in the other five domains were lost with the job. The five missing domains rerun as
# five fix jobs, one domain each (FIX_TASKS={"sabi15-q8": [250 tasks]}, listed domain-interleaved so that queue_build's
# selected[i::5] split gives part i exactly one domain): jobs ab-pi-rest-sabi15-q8-fix-1..5. One domain per job keeps the 6
# requests in flight of the original run (local.py: per-domain concurrency = 6 // domains) on the same serving, build, effort,
# flavor and N_CONCURRENT; ~50 tasks at the original pace (~250 tasks in 48 h) is ~10 h, so JOB_TIMEOUT=24h. Fix tier,
# priority. scripts/build_ab_json.py (FIX_RUNS) adds their tasks to the original's 50 (ab_merge.merge add_missing).
SUITES["ab-pi-rest-fix"] = dict(SUITES["ab-pi-rest"], fix=True, fix_prefix="ab-pi-rest", priority=True, max_part=50,
                                env=SUITES["ab-pi-rest"]["env"].replace("JOB_TIMEOUT=48h", "JOB_TIMEOUT=24h"),
                                rows=[r for r in SUITES["ab-pi-rest"]["rows"] if r[0] == "sabi15-q8"])
# AutomationBench into the index (user, 2026-12-28 ~12:05: "We should also stop adding more models ... we need to evaluate all
# existing models on the benchmarks we have, ensure we can include AutomationBench in the index. That should be our main
# priority right now"). The 00:38 analysis: every ranked row needs AutomationBench at its TOP effort (index v0.2 policy), 300/300,
# with 2-3 attempts (top-30 reliability ~0.5 with one). Same terms as ab-pi-rest (AGENT=pi, the 300-task subset, the 50-response
# cap, string arguments where the vLLM tool parser needs them, private OpenEvals/automationbench-local-results, JOB_TIMEOUT 48h,
# not priority), each row on its index serving at top effort: the models.yaml effort twin (<row>-max / -xhigh) for a
# provisional row, else the row itself. Slots as ab-pi-top30 (_ab_settings). Rows in live index order (index.json @ 2026-12-28
# 12:03). Left out: unbound-q4km (its xhigh twin is held off every board for the user), sa27-* (OFF_QUEUE), neutrino2 (DeepSWE
# stopped by the user; AutomationBench for it is the user's call), and API rows (provider cost: api-dsf-max at max ~$15-20,
# api-glm54 ~$54 per attempt, api-qwen4-xhigh2 / api-inkling-xhigh cost not recorded; each needs the user above ~$10).
# - ab-pi-eff: top-effort reruns of the rows whose AutomationBench ran at high (AB_KEPT_HIGH, AB_REST_LAUNCHED_HIGH; tcap-fp8 is
#   unranked and its xhigh twin already ran). Supersedes "keep the AutomationBench high rows" (2026-12-27 ~21:45) for the
#   index: those high runs stay as unranked extras. Jobs ab-pi-eff-<twin>.
# - ab-pi-rep2 / ab-pi-rep3: AutomationBench attempts 2 and 3 for every ranked row (same spec as its top-effort attempt 1).
#   Jobs ab-pi-rep2-<row> / ab-pi-rep3-<row>.
AB_IDX_TOP = ["dsf-q2kxl-max", "dsf-iq1s-max", "dsf-iq2xxs-max", "nemo-q4-gt-max", "dsfgsq-iq2xxs-max", "nemo-mxfp4-max",
              "nemo-q8-gt-max", "muse15-q8", "nemogsq-iq3s-max", "muse15-q5km", "muse15-q5kxl", "muse15-nvfp4",
              "nemogsq-iq2xs-max", "nemogsq-iq3xxs-max", "muse15ora-2p5", "dsfgsq-iq1m-max", "muse15ora-3p1", "muse15gsq-iq3s",
              "muse15meta-nvfp4", "muse15ac-q8", "hy41f-int4", "muse15ac-q4km", "muse15-q4", "muse15gsq-iq3xxs",
              "nemogsq-iq2s-max", "nemogsq-iq2xxs-max", "muse15mag-iq3xxs", "muse15gsq-iq2xs", "muse15gsq-iq2s",
              "muse15ac-iq3srco", "q38fn-q4", "q38fn-q2", "dsfgsq-iq1s-max", "muse15ac-iq3xxs", "nvfp4-xhigh", "quasar-q8-xhigh",
              "qwen4-q8-xhigh", "muse15ac-iq2xxsrm", "tcap-fp8-xhigh", "tcap-nvfp4-xhigh", "qwen4-exl3-xhigh", "gsq-iq3xxs-xhigh",
              "ablit-q2-xhigh", "gsq-q3kxl-xhigh", "muse15mag-iq2xxs", "quasar-q4xl-xhigh", "gsq-iq3s-xhigh", "swift-fp8-xhigh",
              "quasar-q4km-xhigh", "ablit-q4-xhigh", "qwen4-q4-xhigh", "gsq-q4ks-xhigh", "qwen4ora-2p6-xhigh",
              "qwen4-exl3-16gb-xhigh", "qwen4-q2-xhigh", "gsq-q3k-xhigh", "gsq-q2kxl-xhigh", "tcap-q4km-xhigh",
              "quasar-iq3s-xhigh", "tcap-q8-xhigh", "q38fn-iq1", "qwen4-piad-q8-xhigh", "swift-q4-xhigh", "quasar-iq2s-xhigh",
              "gsq-iq2s-xhigh", "sabi15-q8", "gsq-q3kxxs-xhigh", "quasar-q2kxl-xhigh", "inkling-q4-xhigh", "inkling-q8-xhigh",
              "muse15ac-gsqiq2xxss", "qwen4-iq1-xhigh", "inkling-q2-xhigh", "flint-q4", "inkling-iq1-xhigh",
              "quasar-iq1s-xhigh", "nanb43-bf16v", "flint-q8", "flint-q2", "nanb43-q8", "flint-iq1m", "nanb43-q4km", "puli15",
              "lfm3-q80", "muse15ac-iq2xxs", "lfm3-bf16", "lfm3-qadq40", "lfm3-nvfp4", "lfm3-q4km"]  # live index order, top effort
_AB_HIGH = set(AB_KEPT_HIGH["ab-pi-top30"]) | set(AB_KEPT_HIGH["ab-pi-probe"]) | set(AB_REST_LAUNCHED_HIGH)
AB_EFF = [k for k in AB_IDX_TOP if EFFORT_BASE.get(k) in _AB_HIGH]
SUITES["ab-pi-eff"] = dict(SUITES["ab-pi-rest"], rows=[(k, _ab_settings(k, s), 1) for k, s, _ in models.rows(*AB_EFF)])
for _a in (2, 3):
    SUITES[f"ab-pi-rep{_a}"] = dict(SUITES["ab-pi-rest"], rows=[(k, _ab_settings(k, s), 1)
                                                               for k, s, _ in models.rows(*AB_IDX_TOP)])
# 2026-12-30 ~07:45 UTC (user: "Yes to all", to queuing Hy4.1-flash Uncensored's AutomationBench attempts 2 and 3):
# hy41acu-adq5q4 (v0.3 #16, live v0.2 #32; one AutomationBench attempt, ab-pi-rest-hy41acu-adq5q4, ~27 h) gets attempts 2 and 3
# in ab-pi-rep2 / ab-pi-rep3 with its attempt 1's spec (same serving, build, effort, flavor and N_CONCURRENT). It is not in
# AB_IDX_TOP (the 2026-12-28 snapshot ranked it outside the list), so its ab-pi-rest row is appended. verify 2.2 excepts it
# (rules.AB_REP_1230_ROWS) while it is outside the live top 30. Jobs ab-pi-rep2-hy41acu-adq5q4 / ab-pi-rep3-hy41acu-adq5q4.
AB_REP_1230_ROWS = (HY41ACU,)
for _a in (2, 3):
    SUITES[f"ab-pi-rep{_a}"]["rows"] = SUITES[f"ab-pi-rep{_a}"]["rows"] + [
        r for r in SUITES["ab-pi-rest"]["rows"] if r[0] in AB_REP_1230_ROWS]
# 2026-12-30 ~07:30 (kept ranked row, at-risk run: fix suite): ab-pi-rep3__dsfgsq-iq1m-max (job 6b33ecf5, 48 h limit 17:25
# 12-31) had its hr domain at 15/50 at 07:23 (one task at a time, ~0.9-1.2 h each) while its other five domains finish in time:
# run.py uploads a domain only once all 50 of its tasks are done, so a timeout would lose hr and leave attempt 3 at 250/300.
# All 50 hr tasks (FIX_TASKS={"dsfgsq-iq1m-max": [50 hr tasks]}: the finished ones too, since they are lost with the domain if
# the job times out) rerun now, in parallel, as one job, ab-pi-rep3-dsfgsq-iq1m-max-fix: the ab-pi-rep3 spec (same serving,
# build, effort, flavor and N_CONCURRENT), one domain so 6 tasks at once, JOB_TIMEOUT=24h, fix tier, priority. The original
# runs on; build_ab_json.FIX_RUNS (attempt 3) adds the fix's hr only if the original's is missing (its results win).
SUITES["ab-pi-rep3-fix"] = dict(SUITES["ab-pi-rep3"], fix=True, fix_prefix="ab-pi-rep3", priority=True, max_part=50,
                                env=SUITES["ab-pi-rep3"]["env"].replace("JOB_TIMEOUT=48h", "JOB_TIMEOUT=24h"),
                                rows=[r for r in SUITES["ab-pi-rep3"]["rows"] if r[0] == "dsfgsq-iq1m-max"])
# 2026-12-30 ~07:45 (user: "Yes to all"): Sabi-Noema 1.5 Q8_0's AutomationBench attempts 2 and 3 (ab-pi-rep2 job 6b32de4d, 48 h
# limit ~22:10 12-30; ab-pi-rep3 job 6b3320ef, ~02:54 12-31) cannot finish every domain in time, and run.py uploads a domain only
# at 50/50. Every task they finish is rebuilt from the job log (scripts/ab_from_log.py: <run>-joblog, source "job-log"); only the
# tasks that never ran rerun here, one job per domain (split_domains: queue_build.plan_parts), as ab-pi-rest-fix: the row's
# ab-pi-rep<n> spec (same serving, build, effort, h200, N_CONCURRENT), JOB_TIMEOUT=24h, fix tier, priority. Jobs
# ab-pi-rep<n>-sabi15-q8-fix[-<k>], named in the joblog's summary.json (fix_runs), which build_ab_json.fix_runs reads.
# FIX_TASKS comes from ab_from_log.py's fix_tasks.json (ab-pi-rep3-fix's also keeps dsfgsq-iq1m-max's hr: an hr-only fix is
# one job, ab-pi-rep3-dsfgsq-iq1m-max-fix, as before).
SUITES["ab-pi-rep2-fix"] = dict(SUITES["ab-pi-rep2"], fix=True, fix_prefix="ab-pi-rep2", priority=True, max_part=50,
                                split_domains=True, env=SUITES["ab-pi-rep2"]["env"].replace("JOB_TIMEOUT=48h", "JOB_TIMEOUT=24h"),
                                rows=[r for r in SUITES["ab-pi-rep2"]["rows"] if r[0] == "sabi15-q8"])
SUITES["ab-pi-rep3-fix"].update(split_domains=True, rows=SUITES["ab-pi-rep3-fix"]["rows"]
                                + [r for r in SUITES["ab-pi-rep3"]["rows"] if r[0] == "sabi15-q8"])
# 2026-12-30 ~08:30 (user ~08:05 "Ok", to splitting the slow AutomationBench attempts so index v0.3 is ready around Dec 31
# midday): an AutomationBench job runs its 6 domains one task at a time and uploads a domain only once all 50 of its tasks are
# done, so an attempt takes 30-48 h. From each running repeat's per-domain pace at ~08:15 (TASK lines of its job log), these
# domains would finish after ~06:00 12-31: ab-pi-rep2__dsfgsq-iq1m-max hr (18/50, ~12:00 12-31; job 6b33e2d5) and
# ab-pi-rep3__dsf-iq1s-max hr (16/50, ~13:00) and sales (19/50, ~06:15; job 6b34010c). Each reruns as one job per domain (the
# ab-pi-rest-fix pattern, PR #323: 6 tasks at once), with its attempt's spec (same serving, build, effort, flavor and
# N_CONCURRENT), JOB_TIMEOUT=24h, fix tier, priority. All 50 tasks of the domain, not only the unfinished ones: a domain's done
# tasks are uploaded only with the whole domain, so they are lost if the original misses its limit. The originals run on;
# build_ab_json.FIX_RUNS adds a fix's domain only where the original's is missing (the original wins when both finish).
# Jobs ab-pi-rep2-dsfgsq-iq1m-max-fix, ab-pi-rep3-dsf-iq1s-max-fix-1 (hr) / -2 (sales); ab-pi-rep3-dsfgsq-iq1m-max-fix is
# unchanged (same tasks, same spec).
AB_DOMAIN_FIX = {2: ("dsfgsq-iq1m-max",), 3: ("dsfgsq-iq1m-max", "dsf-iq1s-max")}
# Added to the two fix suites (sabi15-q8's job-log fix runs above; split_domains: one job per domain); their FIX_TASKS files
# ($S/ab_rep2_fix.json / ab_rep3_fix.json) carry these rows' tasks next to Sabi's.
for _a, _rows in AB_DOMAIN_FIX.items():
    _have = {r[0] for r in SUITES[f"ab-pi-rep{_a}-fix"]["rows"]}
    SUITES[f"ab-pi-rep{_a}-fix"]["rows"] = SUITES[f"ab-pi-rep{_a}-fix"]["rows"] + [
        r for r in SUITES[f"ab-pi-rep{_a}"]["rows"] if r[0] in _rows and r[0] not in _have]
# The new attempts 2 and 3 of nemo-mxfp4-max and hy41acu-adq5q4 (user 2026-12-30 ~07:45, PR #329) had not started: each runs
# as 6 jobs, one domain each (FIX_TASKS = the 300 tasks; split_domains), instead of one
# 300-task job (~27 h for hy41acu's attempt 1): ~5-8 h each, same total GPU-hours. Same spec as the ab-pi-rep2/rep3 row
# (serving, build, effort, flavor, N_CONCURRENT), JOB_TIMEOUT=24h, in the ab-rep2 / ab-rep3 tier (not priority), each right
# after its suite. Their ab-pi-rep2/rep3 specs are off (AB_SPLIT_OFF; held by the stop list from ~08:20 until this swap).
# Jobs ab-pi-rep<n>-split-<row>-fix-1..6; build_ab_json.FIX_RUNS makes them the whole attempt (no base run).
AB_SPLIT_ROWS = (HY41ACU, "nemo-mxfp4-max")
AB_SPLIT_OFF = tuple(f"ab-pi-rep{a}__{k}" for a in (2, 3) for k in AB_SPLIT_ROWS)
for _a in (2, 3):
    SUITES[f"ab-pi-rep{_a}-split"] = dict(SUITES[f"ab-pi-rep{_a}"], fix=True, fix_prefix=f"ab-pi-rep{_a}-split", max_part=50,
                                          split_domains=True,
                                          env=SUITES[f"ab-pi-rep{_a}"]["env"].replace("JOB_TIMEOUT=48h", "JOB_TIMEOUT=24h"),
                                          rows=[r for r in SUITES[f"ab-pi-rep{_a}"]["rows"] if r[0] in AB_SPLIT_ROWS])
# TB 4.1 first attempts for ranked rows with TB 2.1 >= 20% and no TB 4.1 run (2026-12-28 coverage matrix; same terms as
# gap2-tb41-pi, at top effort): Qwen4 Ora 2.6bpw (xhigh twin) and Sabi-Noema 1.5 Q8_0. Jobs gap3-tb41-pi-<row>.
SUITES["gap3-tb41-pi"] = dict(SUITES["gap2-tb41-pi"], rows=[(k, s, 1) for k, s, _ in models.rows("qwen4ora-2p6-xhigh", "sabi15-q8")])
# Hy4.1-flash Uncensored (user-requested, kept by the 2026-12-28 pruning): its TB 2.1 is well above 20% (82 scored), so its
# TB 4.1 first attempt goes in the TB 4.1 stage (last in the order, user 2026-12-28 ~13:35), same serving as its TB 2.1 run.
# Job gap3-tb41-pi-hy41acu-adq5q4.
SUITES["gap3-tb41-pi"]["rows"] += [(k, s, 1) for k, s, _ in models.rows(HY41ACU)]
# Unsloth Dynamic v3.5 Qwen4 quants (user, 2026-12-28 ~17:40: "For Qwen4, Unsloth just published better quants ... I'd definitely
# include some as for a lot of people, Qwen4 is the best local model as it is faster (MoE)"; overrides "no new models" for
# these rows only). models.yaml qwen4ud35-* (UD-IQ2_XS / UD-IQ3_S / UD-Q4_K_XL at b068eecc, xhigh, one RTX PRO 6000 each).
# Tier "ud35" (rules.QUEUE_ORDER): right after the fix suites, before AutomationBench coverage: DeepSWE (all 113 in 4 parts,
# ROW_TASKS) and TB 2.1 first attempts, then AutomationBench attempt 1 (ab-pi-ud35); AutomationBench attempts 2 and 3 in
# ab-pi-rep2 / ab-pi-rep3; TB 4.1 attempt 1 in the TB 4.1 stage (ud35-tb41-pi, last). DeepSWE / TB 2.1 attempts 2 and 3
# only if a row reaches the top 30 (the scheduled checks queue them). No separate probe: same engine (image b13119), GGUF
# architecture, tensor types and chat template as the qwen4-* Unsloth rows, whose runs serve as its probe (as for
# qwen4ora-3p5); the TB 2.1 jobs run bench_llama.py at 1 and 4 requests first (LLAMA_PREBENCH_ARGS) for the speed figure,
# and the effort and reasoning-history preflights run in FAIL mode. Jobs ud35-{deepswe,tb21,tb41}-pi-<row>[-<n>],
# ab-pi-ud35-<row>, ab-pi-rep{2,3}-<row>. Never pruned, tied or skipped (kept by the user's request).
UD35_ROWS = ("qwen4ud35-iq2xs", "qwen4ud35-iq3s", "qwen4ud35-q4kxl")
_UD35 = models.rows(*UD35_ROWS)
UD35_PREBENCH = " LLAMA_PREBENCH_ARGS=--concurrency|1,4|--contexts|16000,64000|--n-predict|256"
SUITES["ud35-deepswe-pi"] = dict(SUITES["mag-deepswe-pi"], rows=_UD35, priority=False)
SUITES["ud35-tb21-pi"] = dict(SUITES["mag-tb21-pi"], rows=[(k, s + UD35_PREBENCH, p) for k, s, p in _UD35], priority=False)
SUITES["ab-pi-ud35"] = dict(SUITES["ab-pi-rest"], rows=[(k, _ab_settings(k, s), 1) for k, s, _ in _UD35])
for _a in (2, 3):
    SUITES[f"ab-pi-rep{_a}"]["rows"] = SUITES[f"ab-pi-rep{_a}"]["rows"] + SUITES["ab-pi-ud35"]["rows"]
SUITES["ud35-tb41-pi"] = dict(SUITES["gap3-tb41-pi"], rows=[(k, s, 1) for k, s, _ in _UD35])
UD35_SUITES = ("ud35-deepswe-pi", "ud35-tb21-pi", "ab-pi-ud35", "ud35-tb41-pi")
# 2026-12-29 12:38 check: qwen4ud35-iq3s's DeepSWE first attempt (ud35-deepswe-pi-qwen4ud35-iq3s-1..4) ended at 109 of 113
# graded, under the 110 a row needs: kombu-single-active-consumer-priority, kombu-virtual-queue-dead-lettering and
# pebble-durability-wait-apis (no trial: the sandbox deaths seen on these tasks before, so cpu-xl sandboxes as in
# rq-deepswe-pi-fix) and yaegi-go-embed-directives (no trial). The 4 rerun as ud35-deepswe-pi-qwen4ud35-iq3s-fix (one job,
# RTX PRO 6000 as the row, same serving and effort), read after the parts (runs.DEEPSWE_ATTEMPT1 "ud35"), FIX_TASKS
# <scratchpad>/ud35_deepswe_fix.json. Fix tier (priority).
SUITES["ud35-deepswe-pi-fix"] = dict(SUITES["ud35-deepswe-pi"], fix=True, fix_prefix="ud35-deepswe-pi", row_tasks=False,
                                     max_part=53, priority=True,
                                     rows=[r for r in SUITES["ud35-deepswe-pi"]["rows"] if r[0] == "qwen4ud35-iq3s"],
                                     env=SUITES["ud35-deepswe-pi"]["env"] + " HF_JOBS_TASK_FLAVORS=" + ",".join(
                                         f"{t}=cpu-xl" for t in ("kombu-single-active-consumer-priority",
                                                                 "kombu-virtual-queue-dead-lettering",
                                                                 "pebble-durability-wait-apis")))
# New rows (user, 2026-12-29 ~18:15: "As for new models, I'd like to queue: * 1 or 2 quants of
# https://huggingface.co/ISTA-DASLab/Hy4.1-flash-GSQ-RCO-GGUF * 2 Gemma 4 quants based on https://unsloth.ai/docs/models/gemma-4
# Note: these should go after everything queued now"; overrides "no new models" for these rows only). models.yaml
# hy41gsq-iq2xxs / -iq2s (ISTA-DASLab GSQ-RCO IQ2_XXS / IQ2_S at 3391f588, upstream llama.cpp b13681, effort high, one RTX PRO
# 6000 each) and gemma4-q4kxl / -iq3xxs (Unsloth Gemma 4 31B UD-Q4_K_XL / UD-IQ3_XXS at c1ac76e9, image b13119, thinking on,
# one H200 each). Tier "new1229" (rules.QUEUE_ORDER): LAST, after the requests and after all TB 4.1: DeepSWE (all 113, ROW_TASKS;
# Hy4.1 in 8 parts of <= 15 tasks as hy41acu-adq5q4, which serves ~2.3 of 4 slots on long tasks; Gemma in 4) and TB 2.1 first
# attempts (bench_llama.py at 1 and 4 requests first, for the speed figure), then AutomationBench attempt 1 (ab-pi-new1229).
# TB 4.1 only once a row's TB 2.1 is >= 20% (a later check adds it in the TB 4.1 stage); attempts 2-3 only for the top 30.
# Probe first (n1229-probe: one job per row on its row's flavor, bench_llama.py at 1 and 4 requests, then the 8 sabi-probe TB 2.1
# tasks with Pi; priority, diagnostic, its suite outside every tier). The full-run specs were held by stop-list entries until
# the probes passed. Jobs new1229-{deepswe,tb21}-pi-<row>[-<n>], ab-pi-new1229-<row>, n1229-probe-<row>. Never pruned, tied
# or skipped (kept by the user's request).
NEW1229_ROWS = ("hy41gsq-iq2xxs", "hy41gsq-iq2s", "gemma4-q4kxl", "gemma4-iq3xxs")
NEW1229_PARTS = {"hy41gsq-iq2xxs": 8, "hy41gsq-iq2s": 8}
_NEW1229 = [(k, s, NEW1229_PARTS.get(k, p)) for k, s, p in models.rows(*NEW1229_ROWS)]
NEW1229_PREBENCH = " LLAMA_PREBENCH_ARGS=--concurrency|1,4|--contexts|16000,64000|--n-predict|256"
SUITES["n1229-probe"] = dict(SUITES["sabi-probe"], rows=[
    (k, s + " TASKS=" + ",".join(SABI_PROBE_TASKS) + NEW1229_PREBENCH, 1) for k, s, _ in _NEW1229])
SUITES["new1229-deepswe-pi"] = dict(SUITES["mag-deepswe-pi"], rows=_NEW1229, priority=False)
SUITES["new1229-tb21-pi"] = dict(SUITES["mag-tb21-pi"], rows=[(k, s + NEW1229_PREBENCH, 1) for k, s, _ in _NEW1229],
                                 priority=False)
SUITES["ab-pi-new1229"] = dict(SUITES["ab-pi-rest"], rows=[(k, _ab_settings(k, s), 1) for k, s, _ in _NEW1229])
NEW1229_SUITES = ("new1229-deepswe-pi", "new1229-tb21-pi", "ab-pi-new1229")
# Ora's 2.5bpw v2 (Space discussion #125; user, 2026-12-30 ~17:30: "Run the Ora 2.5bpw v2 rerun for #125"; overrides "no new
# models" for this row only). Ora replaced Muse-Glimmer-1.5-30B-Ora-2.5bpw.gguf under the same name on 2026-12-28 10:09
# (a3a81973), so muse15ora-2p5 (now pinned to 58f7004c) no longer matches what people download. models.yaml muse15ora-2p5v2: the
# v2 file at a3a81973, same engine, sampling, slots and flavor as muse15ora-2p5, at xhigh (Muse's top level, its template's
# default). Tier "ora2" (rules.QUEUE_ORDER): right after "ud35", before AutomationBench coverage (so ahead of ab-pi-eff and
# ab-pi-rep2/3; the running v0.3 AutomationBench attempts and the fix suites keep their GPUs): the v0.3 index benchmarks'
# first attempts, DeepSWE (all 113 in 4 parts, ROW_TASKS, as the old row's rq-deepswe-pi) and TB 2.1 (bench_llama.py at 1 and
# 4 requests first, for the speed figure), and AutomationBench attempt 1 with Pi (ab-pi-ora2). No TB 4.1, no attempts 2-3
# without the user. No probe: same engine, architecture, tensor types and chat template as the old file (check_template
# --row: keep). Jobs ora2-{deepswe,tb21}-pi-<row>[-<n>], ab-pi-ora2-<row>. Never pruned, tied or skipped (user request).
# On the boards only once published (runs.SUITE_ROWS["ora2-tb21-pi"]); replacing muse15ora-2p5 in v0.3 is the user's call.
ORA2_ROWS = ("muse15ora-2p5v2",)
_ORA2 = [(k, s, 4) for k, s, _ in models.rows(*ORA2_ROWS)]
ORA2_PREBENCH = " LLAMA_PREBENCH_ARGS=--concurrency|1,4|--contexts|16000,64000|--n-predict|256"
SUITES["ora2-deepswe-pi"] = dict(SUITES["mag-deepswe-pi"], rows=_ORA2, priority=False)
SUITES["ora2-tb21-pi"] = dict(SUITES["mag-tb21-pi"], rows=[(k, s + ORA2_PREBENCH, 1) for k, s, _ in _ORA2], priority=False)
SUITES["ab-pi-ora2"] = dict(SUITES["ab-pi-rest"], rows=[(k, _ab_settings(k, s), 1) for k, s, _ in _ORA2])
ORA2_SUITES = ("ora2-deepswe-pi", "ora2-tb21-pi", "ab-pi-ora2")
# Two new local rows (user, 2026-12-30 ~17:50: "We can queue the NemoChonk-Flash and Gemma 4 26B-A4B GGUFs"; overrides "no new
# models" for these rows only). models.yaml nemoflash-mxfp4: ggml-org's MXFP4 GGUF of Mistral 5 Flash Preview
# (NemoChonk-Flash-422B-A24B, Space discussion #70) at 0ae3ff01, the NemoChonk llama.cpp build (b13464), effort max (its top
# level, as api-nemoflash-preview), h200x2; gemma426-q4kxl: Unsloth's UD-Q4_K_XL of Gemma 4 26B-A4B at c099eb48, served as
# gemma4-q4kxl (image b13119, thinking on), one RTX PRO 6000. Tier "nfg" (rules.QUEUE_ORDER): right after "ora2", before
# AutomationBench coverage, ab-pi-eff and ab-pi-rep2/3, the effort reruns, repeats and all TB 4.1 (the running v0.3
# AutomationBench attempts, the fix suites and the Ora v2 rerun go first): the v0.3 index benchmarks' first attempts, DeepSWE
# (all 113 in 4 parts, ROW_TASKS) and TB 2.1 (bench_llama.py at 1 and 4 requests first, for the speed figure), and
# AutomationBench attempt 1 with Pi (ab-pi-nfg; 6 requests for the 2-GPU row, as the DeepSeek rows, _ab_settings). No TB 4.1,
# no attempts 2-3 without the user. No probe: both architectures already run on the same builds (NemoChonk on the b13464
# build: the nemo-*-gt and nemogsq rows; Gemma 4 on the image's b13119: gemma4-q4kxl), check_template --row passes (keep /
# tool-turns, as mistral_common and google's template), and the reasoning-history and effort preflights stop a job before
# Harbor on a mismatch. Jobs nfg-{deepswe,tb21}-pi-<row>[-<n>], ab-pi-nfg-<row>. Never pruned, tied or skipped (user
# request). On the boards only once published (runs.SUITE_ROWS["nfg-tb21-pi"]).
NFG_ROWS = ("nemoflash-mxfp4", "gemma426-q4kxl")
_NFG = [(k, s, 4) for k, s, _ in models.rows(*NFG_ROWS)]
NFG_PREBENCH = " LLAMA_PREBENCH_ARGS=--concurrency|1,4|--contexts|16000,64000|--n-predict|256"
SUITES["nfg-deepswe-pi"] = dict(SUITES["mag-deepswe-pi"], rows=_NFG, priority=False)
SUITES["nfg-tb21-pi"] = dict(SUITES["mag-tb21-pi"], rows=[(k, s + NFG_PREBENCH, 1) for k, s, _ in _NFG], priority=False)
SUITES["ab-pi-nfg"] = dict(SUITES["ab-pi-rest"], rows=[(k, _ab_settings(k, s), 1) for k, s, _ in _NFG])
NFG_SUITES = ("nfg-deepswe-pi", "nfg-tb21-pi", "ab-pi-nfg")
# Ora's Muse-Glimmer-1.5-30B 1.9bpw-OR (user: queue it 2026-12-30; 2026-12-31 ~08:30 "Yes" to a newer TabbyAPI build for its EXL3
# file; overrides "no new models" for this row only). models.yaml muse15ora-1p9or: the repo's exllamav3/ checkpoint (Ora's EXL3
# export, not the benchmarked ora-vllm one) at 8131e6af on ExLlamaV3 1.7.6 behind TabbyAPI 263a7408 (scripts/serve_tabby.sh
# EXL3_SUBDIR / EXL3_WHEEL / TABBY_REF), xhigh, one RTX PRO 6000, 4 slots. Probe first (ora19-probe: one job, bench_openai.py at
# 1 and 4 requests, then the 8 sabi-probe TB 2.1 tasks with Pi; priority, diagnostic, in no tier). Then, in tier "ora2" (after
# the Ora v2 suites), attempt 1 of the v0.3 index benchmarks: DeepSWE (all 113 in 4 parts, ROW_TASKS), TB 2.1 and
# AutomationBench with Pi. No TB 2.1 speed prebench: bench_llama.py is llama.cpp's (speed.json reads Pi's own timings). Attempts
# 2-3 and TB 4.1 are in the cov3 suites below (3 attempts for rows shown by default, PR #389). Jobs ora19-{deepswe,tb21}-pi-<row>
# [-<n>], ab-pi-ora19-<row>. On the boards only once published (runs.SUITE_ROWS["ora19-tb21-pi"]).
ORA19_ROWS = ("muse15ora-1p9or",)
_ORA19 = [(k, s, 4) for k, s, _ in models.rows(*ORA19_ROWS)]
SUITES["ora19-probe"] = dict(SUITES["sabi-probe"], rows=[
    (k, s + " TASKS=" + ",".join(SABI_PROBE_TASKS) + " TABBY_PREBENCH_ARGS=--concurrency|1,4|--contexts|16000,64000|--n-predict|256",
     1) for k, s, _ in _ORA19])
SUITES["ora19-deepswe-pi"] = dict(SUITES["mag-deepswe-pi"], rows=_ORA19, priority=False)
SUITES["ora19-tb21-pi"] = dict(SUITES["mag-tb21-pi"], rows=[(k, s, 1) for k, s, _ in _ORA19], priority=False)
SUITES["ab-pi-ora19"] = dict(SUITES["ab-pi-rest"], rows=[(k, _ab_settings(k, s), 1) for k, s, _ in _ORA19])
ORA19_SUITES = ("ora19-deepswe-pi", "ora19-tb21-pi", "ab-pi-ora19")
# Three new rows (user, 2026-12-31 ~13:15: "yes, add both sizes and the Gemma QAT"; overrides "no new models" for these rows
# only). models.yaml nemoexl3-2p12 / nemoexl3-3p12: turboderp's EXL3 quants of NemoChonk-Nano-95B-A7B (branches sc_2.12bpw at
# 42409121, sc_3.12bpw at f4660a27; the branch's own "updated" chat template) on ExLlamaV3 1.7.6 behind TabbyAPI 263a7408
# (serve_tabby.sh, as muse15ora-1p9or), effort max, the card's sampling, one RTX PRO 6000 each; gemma426qat-q4kxl: Unsloth's
# UD-Q4_K_XL of Google's QAT Gemma 4 26B-A4B at 7b92b5b2, served exactly as gemma426-q4kxl (image b13119, thinking on,
# tool-turns, no MTP drafter), one RTX PRO 6000. Probe first (ngq-probe: one job per row, the server's speed at 1 and 4 requests
# (bench_openai.py on TabbyAPI, bench_llama.py on llama.cpp), then the 8 sabi-probe TB 2.1 tasks with Pi; priority, diagnostic,
# in no tier). Then, in tier "nfg" right after the nfg suites (rules.QUEUE_ORDER), attempt 1 of the v0.3 index benchmarks:
# DeepSWE (all 113 in 4 parts, ROW_TASKS), TB 2.1 (the Gemma row with bench_llama.py first, for the speed figure; the EXL3 rows
# without, as ora19-tb21-pi) and AutomationBench with Pi. Attempts 2-3 and TB 4.1 are in the cov3 suites below (3 attempts for
# rows shown by default, PR #389), except gemma426qat-q4kxl's DeepSWE attempts 2-3, which are deferred (DEFER_KEYS, as
# gemma426-q4kxl's: user 12-30 "I'm pretty sure Gemma 4 is just bad at DeepSWE"). Jobs ngq-{deepswe,tb21}-pi-<row>[-<n>],
# ab-pi-ngq-<row>. On the boards only once published (runs.SUITE_ROWS["ngq-tb21-pi"]).
NGQ_EXL3_ROWS = ("nemoexl3-2p12", "nemoexl3-3p12")
NGQ_ROWS = (*NGQ_EXL3_ROWS, "gemma426qat-q4kxl")
_NGQ = [(k, s, 4) for k, s, _ in models.rows(*NGQ_ROWS)]
_NGQ_PREBENCH = "|".join(("--concurrency", "1,4", "--contexts", "16000,64000", "--n-predict", "256"))
SUITES["ngq-probe"] = dict(SUITES["sabi-probe"], rows=[
    (k, s + " TASKS=" + ",".join(SABI_PROBE_TASKS)
     + (" TABBY_PREBENCH_ARGS=" if k in NGQ_EXL3_ROWS else " LLAMA_PREBENCH_ARGS=") + _NGQ_PREBENCH, 1) for k, s, _ in _NGQ])
SUITES["ngq-deepswe-pi"] = dict(SUITES["mag-deepswe-pi"], rows=_NGQ, priority=False)
SUITES["ngq-tb21-pi"] = dict(SUITES["mag-tb21-pi"], priority=False, rows=[
    (k, s + ("" if k in NGQ_EXL3_ROWS else NFG_PREBENCH), 1) for k, s, _ in _NGQ])
SUITES["ab-pi-ngq"] = dict(SUITES["ab-pi-rest"], rows=[(k, _ab_settings(k, s), 1) for k, s, _ in _NGQ])
NGQ_SUITES = ("ngq-deepswe-pi", "ngq-tb21-pi", "ab-pi-ngq")
# Five Space-request rows (user, 2026-12-31 ~15:30: "models of
# https://huggingface.co/spaces/OpenEvals/local-llm-leaderboard/discussions?status=open&sort=reactions (I would only do models
# with at least 20 likes on the model repo which havent been evaluated yet)"; the user's exception to "no new model rows" for
# these rows only). models.yaml ornith15-q4km (Ornith-1.5-35B-A3B Q4_K_M, #89), bonsai25-q20 (Ternary Bonsai 2.5 27B Q2_0, #97:
# the requested PTQ1_0 needs the PrismML fork and is NOT approved), minicpm5-q4km (MiniCPM5-15B-A2.5B Q4_K_M, #33),
# sparkx26-q4km (Spark-X2.6-4B Q4_K_M, #144) and ling3t-q6k (Ling-3.0-tiny Q6_K, #121; 4 x 131,072 tokens). Each on llama.cpp
# image b13119, one RTX PRO 6000, revision pinned. Probe first (spr-probe: one job per row, bench_llama.py at 1 and 4 requests,
# then the 8 sabi-probe TB 2.1 tasks with Pi; priority, diagnostic, in no tier). Then, in tier "nfg" right after the ngq suites
# (rules.QUEUE_ORDER), attempt 1 of DeepSWE (all 113 in 4 parts, ROW_TASKS), TB 2.1 (bench_llama.py first, for the speed
# figure) and AutomationBench with Pi. Attempts 2-3 and TB 4.1 x3 are in the cov3 suites below (COV3_NEW_A["spr"]). Jobs
# spr-{deepswe,tb21}-pi-<row>[-<n>], ab-pi-spr-<row>. On the boards only once published (runs.SUITE_ROWS["spr-tb21-pi"]).
SPR_ROWS = ("ornith15-q4km", "bonsai25-q20", "minicpm5-q4km", "sparkx26-q4km", "ling3t-q6k")
_SPR = [(k, s, 4) for k, s, _ in models.rows(*SPR_ROWS)]
SUITES["spr-probe"] = dict(SUITES["sabi-probe"], rows=[
    (k, s + " TASKS=" + ",".join(SABI_PROBE_TASKS) + " LLAMA_PREBENCH_ARGS=" + _NGQ_PREBENCH, 1) for k, s, _ in _SPR])
SUITES["spr-deepswe-pi"] = dict(SUITES["mag-deepswe-pi"], rows=_SPR, priority=False)
SUITES["spr-tb21-pi"] = dict(SUITES["mag-tb21-pi"], priority=False, rows=[(k, s + NFG_PREBENCH, 1) for k, s, _ in _SPR])
SUITES["ab-pi-spr"] = dict(SUITES["ab-pi-rest"], rows=[(k, _ab_settings(k, s), 1) for k, s, _ in _SPR])
SPR_SUITES = ("spr-deepswe-pi", "spr-tb21-pi", "ab-pi-spr")
# Two new rows (user, 2026-12-31 ~15:15: "netprojects/Nemotron-Labs-Cascade-3-30B-A3B-GGUF" and "unsloth/GLM-5.3-Flash-GGUF";
# new requests, overriding "no new models" for these rows only). models.yaml cascade3-lfq4kxl: NetProjects' LayerFit-Q4_K_XL GGUF
# of NVIDIA's Nemotron-Labs-Cascade-3-30B-A3B (hybrid Mamba-2 + MoE + attention) at 6f642970, image b13119, the card's settings
# (temp 1.0 / top_p 0.95, thinking on, earlier reasoning kept), one RTX PRO 6000; glm53f-q2kxl: Unsloth's UD-Q2_K_XL of Z.ai's
# GLM-5.3-Flash at a38483c8 (4 shards, 108.7 GB), image b13119, effort max, one H200 (fits with ~20 GB to spare at 4 x 262k;
# models.yaml). Probe first (c3g-probe: one job per row, bench_llama.py at 1 and 4 requests, then the 8 sabi-probe TB 2.1 tasks
# with Pi; priority, diagnostic, in no tier). Then, in tier "nfg" after the ngq and spr suites (rules.QUEUE_ORDER), attempt 1 of the
# v0.3 index benchmarks: DeepSWE (all 113 in 4 parts, ROW_TASKS), TB 2.1 (with bench_llama.py first, for the speed figure) and
# AutomationBench with Pi. Attempts 2-3 and TB 4.1 attempts 1-3 are in the cov3 suites below (COV3_NEW_A["c3g"]). Jobs
# c3g-{deepswe,tb21}-pi-<row>[-<n>], ab-pi-c3g-<row>. On the boards only once published (runs.SUITE_ROWS["c3g-tb21-pi"]).
C3G_ROWS = ("cascade3-lfq4kxl", "glm53f-q2kxl")
_C3G = [(k, s, 4) for k, s, _ in models.rows(*C3G_ROWS)]
SUITES["c3g-probe"] = dict(SUITES["sabi-probe"], rows=[
    (k, s + " TASKS=" + ",".join(SABI_PROBE_TASKS) + " LLAMA_PREBENCH_ARGS=" + _NGQ_PREBENCH, 1) for k, s, _ in _C3G])
SUITES["c3g-deepswe-pi"] = dict(SUITES["mag-deepswe-pi"], rows=_C3G, priority=False)
SUITES["c3g-tb21-pi"] = dict(SUITES["mag-tb21-pi"], priority=False, rows=[(k, s + NFG_PREBENCH, 1) for k, s, _ in _C3G])
SUITES["ab-pi-c3g"] = dict(SUITES["ab-pi-rest"], rows=[(k, _ab_settings(k, s), 1) for k, s, _ in _C3G])
C3G_SUITES = ("c3g-deepswe-pi", "c3g-tb21-pi", "ab-pi-c3g")
# NVIDIA Nemotron Labs Dory2.0 4B BF16 at 4 loops (user, 2026-12-31 ~14:40: "Also add ... Dory2.0-4B-GGUF to the queue so it can
# appear on the index"; ~14:50: "yes, build the fork and add Dory at 4 loops"; overrides "no new models" for this row only).
# models.yaml dory2-4b-bf16-loop4: nvidia's BF16 GGUF at 6bdd1322 on the card's llama.cpp fork (shan18/llama.cpp
# nemotron-academia at c7a20095, private build OpenEvals/llama-cpp-dory2-build), 4 loops with per_loop KV, the card's flags
# and sampling, 4 slots x 262,144, one RTX PRO 6000. Probe first (dory-probe: bench_llama.py at 1 and 4 requests, then the 8
# sabi-probe TB 2.1 tasks with Pi; priority, diagnostic, in no tier; job 6b3688e8 scored 6/8). Then, in tier "nfg" after the
# nfg, ngq, spr and c3g suites (rules.QUEUE_ORDER), attempt 1 of the v0.3 index benchmarks: DeepSWE (all 113 in 4 parts,
# ROW_TASKS), TB 2.1 (bench_llama.py first, for the speed figure) and AutomationBench with Pi. Attempts 2-3 and TB 4.1 x3 are in
# the cov3 suites below (COV3_NEW_A["dory"]). Jobs dory-{deepswe,tb21}-pi-<row>[-<n>], ab-pi-dory-<row>. On the boards only
# once published (runs.SUITE_ROWS["dory-tb21-pi"]).
DORY_ROWS = ("dory2-4b-bf16-loop4",)
_DORY = [(k, s, 4) for k, s, _ in models.rows(*DORY_ROWS)]
SUITES["dory-probe"] = dict(SUITES["sabi-probe"], rows=[
    (k, s + " TASKS=" + ",".join(SABI_PROBE_TASKS) + NFG_PREBENCH, 1) for k, s, _ in _DORY])
SUITES["dory-deepswe-pi"] = dict(SUITES["mag-deepswe-pi"], rows=_DORY, priority=False)
SUITES["dory-tb21-pi"] = dict(SUITES["mag-tb21-pi"], priority=False, rows=[(k, s + NFG_PREBENCH, 1) for k, s, _ in _DORY])
SUITES["ab-pi-dory"] = dict(SUITES["ab-pi-rest"], rows=[(k, _ab_settings(k, s), 1) for k, s, _ in _DORY])
DORY_SUITES = ("dory-deepswe-pi", "dory-tb21-pi", "ab-pi-dory")
# Ora's Qwen4-35B-A3B 3.5bpw GGUF (Space discussion #96; user, 2026-12-31 ~17:45: "Skip the forks and uncensored, add Ora 3.5bpw
# only"; overrides "no new models" for this row only; a 2026-12-28 request row, switched off that day before any run).
# models.yaml qwen4ora-3p5: the v2 3.5bpw file (Ora replaced v1 on 2026-12-31 10:40), pinned at fda3c7a7, served as the ranked
# Ora 2.6bpw row (the image's llama.cpp, the GGUF's own template sha1 475a3f0b, serve_llama sampling), effort xhigh, one RTX
# PRO 6000 (min VRAM 23.5 GB at 262k). Probe first (o35-probe: bench_llama.py at 1 and 4 requests, then the 8 sabi-probe TB 2.1
# tasks with Pi; priority, diagnostic, in no tier), as the v2 file is new. Then, in tier "nfg" after the dory suites
# (rules.QUEUE_ORDER), attempt 1 of DeepSWE (all 113 in 4 parts, ROW_TASKS), TB 2.1 (bench_llama.py first, for the speed figure)
# and AutomationBench with Pi. Attempts 2-3 and TB 4.1 x3 are in the cov3 suites below (COV3_NEW_A["o35"]). Jobs
# o35-{deepswe,tb21}-pi-<row>[-<n>], ab-pi-o35-<row>. On the boards only once published (runs.SUITE_ROWS["o35-tb21-pi"]).
O35_ROWS = RQ_1228_BACK
_O35 = [(k, s, 4) for k, s, _ in models.rows(*O35_ROWS)]
SUITES["o35-probe"] = dict(SUITES["sabi-probe"], rows=[
    (k, s + " TASKS=" + ",".join(SABI_PROBE_TASKS) + NFG_PREBENCH, 1) for k, s, _ in _O35])
SUITES["o35-deepswe-pi"] = dict(SUITES["mag-deepswe-pi"], rows=_O35, priority=False)
SUITES["o35-tb21-pi"] = dict(SUITES["mag-tb21-pi"], priority=False, rows=[(k, s + NFG_PREBENCH, 1) for k, s, _ in _O35])
SUITES["ab-pi-o35"] = dict(SUITES["ab-pi-rest"], rows=[(k, _ab_settings(k, s), 1) for k, s, _ in _O35])
O35_SUITES = ("o35-deepswe-pi", "o35-tb21-pi", "ab-pi-o35")
# Ora's Qwen4-35B-A3B 2.6bpw v2 GGUF as a new row (Space discussion #68; user, 2027-01-01 ~20:30: "yes, add Ora's v2 2.6bpw as a
# new row"). models.yaml qwen4ora-2p6v2: the v2 2.6bpw file (Ora replaced v1 under the same name on 2026-12-31 10:40; the ranked
# qwen4ora-2p6 rows stay pinned to v1), pinned at the repo head fda3c7a7 like qwen4ora-3p5, and served exactly as that row (the
# image's llama.cpp, the GGUF's own template sha1 475a3f0b, serve_llama sampling, xhigh, history keep, 4 slots, one RTX PRO 6000;
# min VRAM 19.9 GB at 262k, the 11.81 GB n-gram shard in system RAM). Probe first (o26-probe, as o35-probe: bench_llama.py at 1
# and 4 requests, then the 8 sabi-probe TB 2.1 tasks with Pi; priority, diagnostic, in no tier), as the v2 file is new. Then,
# in tier "nfg" after the o35 suites (rules.QUEUE_ORDER), attempt 1 of DeepSWE (all 113 in 4 parts, ROW_TASKS), TB 2.1
# (bench_llama.py first) and AutomationBench with Pi; attempts 2-3 and TB 4.1 x3 in the cov3 suites below (COV3_NEW_A["o26"]).
# Jobs o26-{deepswe,tb21}-pi-<row>[-<n>], ab-pi-o26-<row>. On the boards only once published (runs.SUITE_ROWS["o26-tb21-pi"]).
O26_ROWS = ("qwen4ora-2p6v2",)
_O26 = [(k, s, 4) for k, s, _ in models.rows(*O26_ROWS)]
SUITES["o26-probe"] = dict(SUITES["sabi-probe"], rows=[
    (k, s + " TASKS=" + ",".join(SABI_PROBE_TASKS) + NFG_PREBENCH, 1) for k, s, _ in _O26])
SUITES["o26-deepswe-pi"] = dict(SUITES["mag-deepswe-pi"], rows=_O26, priority=False)
SUITES["o26-tb21-pi"] = dict(SUITES["mag-tb21-pi"], priority=False, rows=[(k, s + NFG_PREBENCH, 1) for k, s, _ in _O26])
SUITES["ab-pi-o26"] = dict(SUITES["ab-pi-rest"], rows=[(k, _ab_settings(k, s), 1) for k, s, _ in _O26])
O26_SUITES = ("o26-deepswe-pi", "o26-tb21-pi", "ab-pi-o26")
# Basalt and Strata as full rows (coordinator 2027-01-02, on the user's "Do what you think is best" after the engine probes:
# engprobe-tb21r2 8/8 for Basalt). models.yaml basalt-muse15-stq3p50 (Muse-Glimmer-1.5-30B STQ 3.50bpw on Basalt v0.12.0) and
# strata-qwen4-balanced (Qwen4-35B-A3B Balanced on Strata v0.2.49), served as in the probes (one RTX PRO 6000, 4 slots x
# 262,144, xhigh, history keep, the relay host allowed) except Basalt's thinking budget, now off (--answer-room 0; Strata's
# answer_room was already off). Attempt 1 of DeepSWE (all 113 in 4 parts, ROW_TASKS), TB 2.1 (the engine's bench_openai.py
# --chat prebench at 1 and 4 requests first, as the probe) and AutomationBench, with Pi, not priority. Then TB 4.1 attempt 1
# (131072 per call), only once the row's TB 2.1 attempt 1 is >= 20%: BSL_TB41_GATE / STR_TB41_GATE keep it off (OFF_KEYS)
# until a rebuild opens the gate, and the swap that first builds these suites does not submit it. Attempts 2-3 are a later
# decision. Queue position: Basalt's in tier "nfg" after the o26 suites (behind the live high set, ahead of the low rows);
# Strata's in tier "strata", last (after new1229, cov3gsq and the Hy4.1 GSQ TB 4.1; the deferred HLE repeats still go after
# every spec). Jobs bsl-{deepswe,tb21}-pi-<row>[-<n>], ab-pi-bsl-<row>, bsl-tb41-pi-<row>; str-* the same. On the boards only
# once published (runs.SUITE_ROWS); memory / KV in scripts/engine_memory.py.
BSL_ROWS = ("basalt-muse15-stq3p50",)
STR_ROWS = ("strata-qwen4-balanced",)
_ENG_PREBENCH = "_PREBENCH_ARGS=--concurrency|1,4|--contexts|16000,64000|--n-predict|512"
_BSL = [(k, s, 4) for k, s, _ in models.rows(*BSL_ROWS)]
_STR = [(k, s, 4) for k, s, _ in models.rows(*STR_ROWS)]
for _p, _rows, _eng in (("bsl", _BSL, "BASALT"), ("str", _STR, "STRATA")):
    SUITES[f"{_p}-deepswe-pi"] = dict(SUITES["mag-deepswe-pi"], rows=_rows, priority=False)
    SUITES[f"{_p}-tb21-pi"] = dict(SUITES["mag-tb21-pi"], priority=False, rows=[(k, f"{s} {_eng}{_ENG_PREBENCH}", 1) for k, s, _ in _rows])
    SUITES[f"ab-pi-{_p}"] = dict(SUITES["ab-pi-rest"], rows=[(k, _ab_settings(k, s), 1) for k, s, _ in _rows])
BSL_SUITES = ("bsl-deepswe-pi", "bsl-tb21-pi", "ab-pi-bsl")
STR_SUITES = ("str-deepswe-pi", "str-tb21-pi", "ab-pi-str")
# TB 4.1 gates: True until the row's TB 2.1 attempt 1 is >= 20% (set False in the rebuild that adds bsl-tb41-pi / str-tb41-pi
# to the swap's submit list).
BSL_TB41_GATE = True
STR_TB41_GATE = True
# Gemma 4 12B QAT, Google's official Q4_0 GGUF (user, 2027-01-02 ~09:45: "Lets use Googles one"; a new request, an exception to
# "no new rows" for this row only). models.yaml gemma412qat-q40: google/gemma-4-12B-it-qat-q4_0-gguf at 29d09777, served as the
# other Gemma 4 rows (image b13119, the GGUF's own template, thinking on, tool-turns, the card's sampling, 4 slots x 262,144,
# one RTX PRO 6000; min VRAM 12.4 GB at 262k). No probe: the gemma4 architecture already runs on the same image (gemma4-q4kxl,
# gemma426-q4kxl, gemma426qat-q4kxl; "New engines get a probe first" is for new engines, and nfg's Gemma row skipped it too),
# check_template --row passes (tool-turns, as google/gemma-4-12B-it's template with preserve_thinking), and the reasoning-history
# preflight stops a job before Harbor on a mismatch. Attempt 1 of DeepSWE (all 113 in 4 parts, ROW_TASKS), TB 2.1
# (bench_llama.py at 1 and 4 requests first, for the speed figure) and AutomationBench, with Pi, not priority. Then TB 4.1
# attempt 1 (131072 per call) only once its TB 2.1 attempt 1 is >= 20%: G12Q_TB41_GATE keeps it off (OFF_KEYS) until a rebuild
# opens it. Attempts 2-3 are a later decision. A small model (6.98 GB file): if DeepSWE reads ~0% at >= 50% scored, the
# operator applies the user's zero rule (as Dory 2 and the Gemma 4 rows). Queue position: tier "nfg" after the bsl suites, so
# after the live high set (PRIO_0101_ROWS) and Basalt, ahead of the low rows, AutomationBench coverage, the repeats and all TB 4.1.
# Jobs g12q-{deepswe,tb21}-pi-<row>[-<n>], ab-pi-g12q-<row>, g12q-tb41-pi-<row>. On the boards only once published
# (runs.SUITE_ROWS["g12q-tb21-pi"] / ["g12q-tb41-pi"]).
G12Q_ROWS = ("gemma412qat-q40",)
_G12Q = [(k, s, 4) for k, s, _ in models.rows(*G12Q_ROWS)]
SUITES["g12q-deepswe-pi"] = dict(SUITES["mag-deepswe-pi"], rows=_G12Q, priority=False)
SUITES["g12q-tb21-pi"] = dict(SUITES["mag-tb21-pi"], priority=False, rows=[(k, s + NFG_PREBENCH, 1) for k, s, _ in _G12Q])
SUITES["ab-pi-g12q"] = dict(SUITES["ab-pi-rest"], rows=[(k, _ab_settings(k, s), 1) for k, s, _ in _G12Q])
# User 2027-01-02 ~10:00 ("You can already cancel it's DeepSWE run, set it to 0"): Gemma 4 12B QAT's DeepSWE is set to 0
# without a run (runs.DEEPSWE_ZERO_0102); g12q-deepswe-pi stays defined but is never submitted (its 4 parts in OFF_KEYS).
G12Q_SUITES = ("g12q-tb21-pi", "ab-pi-g12q")
G12Q_TB41_GATE = True  # True until its TB 2.1 attempt 1 is >= 20% (set False in the rebuild that submits g12q-tb41-pi)
# Its vision projector (same repo and commit), for an HLE run with images later (HLE is for ranked rows; not queued now).
G12Q_HLE_MMPROJ = ("GGUF_MMPROJ_REPO=google/gemma-4-12B-it-qat-q4_0-gguf GGUF_MMPROJ_REVISION=29d097773436b69ff9feafd636ab4cf873786537 "
                   "GGUF_MMPROJ=mmproj-gemma-4-12b-it-qat-q4_0.gguf")
# 2026-12-29 15:38 check: H200 filler in the TB 4.1 stage (last in rules.QUEUE_ORDER; TB 4.1 is not in the index) while the
# H200 queue is short (2.8 h of pending work at 15:39) and one H200 sat idle (the 12:38 check's proposed filler, approved):
# - NemoChonk UD-Q4_K_XL at max (nemo-q4-gt-max, ranked at max; TB 2.1 87.5%) has no TB 4.1 run at max yet: a first attempt in
#   gap3-tb41-pi, same terms (one H200 as its TB 2.1 / DeepSWE specs). Job gap3-tb41-pi-nemo-q4-gt-max.
# - DeepSeek-V4.1-Flash GSQ-RCO IQ1_M (dsfgsq-iq1m; TB 2.1 75.0%; its TB 4.1 attempt 1 is complete, 48 of 50 scored after the
#   tb41-res fixes): TB 4.1 attempts 2 and 3 with its first attempt's settings (h200x2, as gap-tb41-pi), JOB_TIMEOUT 48h as
#   rep3-tb41-pi. Own suites (rep2b-/rep3b-tb41-pi), so rep2-/rep3-tb41-pi keep their specs; jobs keep the names the TB 4.1
#   board reads for attempts 2 and 3 (job_prefix): rep2-tb41-pi-dsfgsq-iq1m, rep3-tb41-pi-dsfgsq-iq1m. Its max twin is ranked
#   (#18); these are the high row's TB 4.1 repeats, like its attempt 1 (verify 2.2: rules.TOP30_EXCEPTIONS "top30-base").
SUITES["gap3-tb41-pi"]["rows"] += [(k, s, 1) for k, s, _ in models.rows("nemo-q4-gt-max")]
# 2026-12-30 05:08 check: Hy4.1-flash Uncensored's TB 4.1 first attempt (gap3-tb41-pi-hy41acu-adq5q4, 6b3336e6) hit the 24 h job
# limit with 17 of 50 tasks scored (the row serves ~2.3 of 4 slots on long tasks). Its 33 unscored tasks (never run, plus 2
# RuntimeError trials) rerun with the row's serving as gap2-tb41-res-fix did: FIX_TASKS <scratchpad>/gap3_tb41_res_fix.json,
# 3 parts of <= 12 (max_part), jobs tb41-res-hy41acu-adq5q4-fix-1..3 (one H200 each, as the row), read after the first attempt
# (runs.first_attempt_runs). TB 4.1 stage (rules.QUEUE_ORDER), so not priority: after the index work and AutomationBench.
SUITES["gap3-tb41-res-fix"] = dict(SUITES["gap3-tb41-pi"], fix=True, fix_prefix="tb41-res", priority=False, max_part=12,
                                   rows=[r for r in SUITES["gap3-tb41-pi"]["rows"] if r[0] == HY41ACU])
# 2026-12-30 17:08 verify (1.6): two more TB 4.1 first attempts hit the 24 h job limit with no fix: NemoChonk UD-Q4_K_XL at max
# (gap3-tb41-pi-nemo-q4-gt-max, 6b33df28: 38 of 50 scored, 11 never run + cad-model RewardFileNotFoundError) and Nanbeige4.3-3B
# BF16 (gapnanb-tb41-pi-nanb43-bf16v, 6b33e701: 21 of 50 scored, 28 never run + 1 "HF sandbox unreachable"; a small model, so it
# runs to the end under the low-score rule). Both kept rows. Their 12 / 29 unscored tasks rerun with each row's first-attempt
# serving (both suites are mag-tb41-pi with priority off, so only the rows differ): FIX_TASKS <scratchpad>/gap4_tb41_res_fix.json,
# parts of <= 12 (max_part), jobs tb41-res-nemo-q4-gt-max-fix and tb41-res-nanb43-bf16v-fix-1..3 (one H200 each), read after the
# first attempt (runs.first_attempt_runs). TB 4.1 stage (rules.QUEUE_ORDER), not priority, submitted right after gap3-tb41-res-fix.
SUITES["gap4-tb41-res-fix"] = dict(SUITES["gap3-tb41-res-fix"], rows=(
    [r for r in SUITES["gap3-tb41-pi"]["rows"] if r[0] == "nemo-q4-gt-max"]
    + [(k, s, 1) for k, s, _ in SUITES["gapnanb-tb41-pi"]["rows"] if k == "nanb43-bf16v"]))
# 2026-12-31 ~00:20 (verify 1.6): Qwen4 UD-IQ2_XS's TB 4.1 first attempt (ud35-tb41-pi-qwen4ud35-iq2xs, 6b343e45) hit the 24 h job
# limit at 46 of 50 scored, with no fix. Its 4 unscored tasks rerun with the row's first-attempt serving: FIX_TASKS
# <scratchpad>/cov3/ud35_tb41_res_fix.json, job tb41-res-qwen4ud35-iq2xs-fix (read after the first attempt, runs.first_attempt_runs).
# TB 4.1 stage (rules.QUEUE_ORDER), not priority, submitted right after gap4-tb41-res-fix.
SUITES["ud35-tb41-res-fix"] = dict(SUITES["ud35-tb41-pi"], fix=True, fix_prefix="tb41-res", priority=False, max_part=12,
                                   rows=[r for r in SUITES["ud35-tb41-pi"]["rows"] if r[0] == "qwen4ud35-iq2xs"])
# 2027-01-01 ~12:00 (verify 1.6): the same for Qwen4 UD-IQ3_S (ud35-tb41-pi-qwen4ud35-iq3s, 6b3640a1): 24 h job limit at 11:46 with
# 48 of 50 scored, 1 errored (layout-config-recreation2: sandbox OOMKilled) and 1 never run (wdm-design). Those 2 rerun with the
# row's first-attempt serving: FIX_TASKS <scratchpad>/hlep/ud35b_tb41_res_fix.json, job tb41-res-qwen4ud35-iq3s-fix (read after
# the first attempt, runs.first_attempt_runs). TB 4.1 stage (rules.QUEUE_ORDER), not priority, submitted right after
# ud35-tb41-res-fix.
SUITES["ud35b-tb41-res-fix"] = dict(SUITES["ud35-tb41-res-fix"],
                                    rows=[r for r in SUITES["ud35-tb41-pi"]["rows"] if r[0] == "qwen4ud35-iq3s"])
# 2027-01-02 (coordinator): Hy4.1-flash Uncensored's TB 4.1 attempt 1 (gap3-tb41-pi-hy41acu-adq5q4 + tb41-res-hy41acu-adq5q4-fix-1..3)
# ended at 46 of 50 scored; the 4 unscored tasks are infrastructure errors in the res fixes (interleaved-vigenere, sglang-qwen-burst:
# sandbox OOMKilled; uefi-bootkit: sandbox evicted over 50G ephemeral storage; ontology-kg-querying: the Pi preinstall's npm ETARGET).
# They rerun with the row's first-attempt serving (gap3-tb41-res-fix's row), PI_MAX_TOKENS from the current tb41-pi env (131072,
# fitted to the slot by queue_build.fit_pi_max_tokens): FIX_TASKS <scratchpad>/hyfix/hy41acu_tb41_res_fix4.json, job
# tb41-res-hy41acu-adq5q4-fix-4 (fix_part 4: read after fix-1..3, runs.first_attempt_runs). TB 4.1 stage (rules.QUEUE_ORDER), not
# priority, submitted right after ud35b-tb41-res-fix.
SUITES["hy41acu-tb41-res-fix"] = dict(SUITES["gap3-tb41-res-fix"], fix_part=4)
REPEAT_TB41_FILL = ["dsfgsq-iq1m"]
for _a in (2, 3):
    SUITES[f"rep{_a}b-tb41-pi"] = dict(SUITES["rep2-tb41-pi"], job_prefix=f"rep{_a}-tb41-pi",
                                       rows=[(k, _first_tb41_settings(k), 1) for k in REPEAT_TB41_FILL])
# AutomationBench for the ranked API rows (user, 2026-12-28 ~19:15: "yes we can queue CPU jobs for the API ones (you have my
# OK)"): AutomationBench joins the index with equal weight, so every ranked API row needs it at its ranked effort, 3 attempts,
# like the kept local rows. Ranked API rows of the live index.json (12-28 evening): api-dsf-max #2 (max), api-glm54 #31 (max,
# the router's default), api-qwen4-xhigh2 #35 (xhigh), api-inkling-xhigh #68 (xhigh). Attempt 1 exists at the ranked effort for
# api-glm54 (ab-pi-top30, no effort sent = max), api-qwen4-xhigh2 and api-inkling-xhigh (ab-pi-rest, xhigh); api-dsf's
# ab-pi-top30 run sent no effort ("provider default"), so api-dsf-max needs all three. Same terms as ab-pi-rest (AGENT=pi, the
# 300-task subset, the 50-response cap, private OpenEvals/automationbench-local-results, JOB_TIMEOUT 48h, not priority), cpu-basic
# orchestrator, the row's provider and effort from models.yaml (= its DeepSWE / TB 2.1 specs), 6 requests (_ab_settings, as
# the earlier API AutomationBench runs). Cost (router list prices of 12-28 x the earlier API AutomationBench runs' tokens) is
# above the $400 the user's OK covers without asking for all attempts, so only attempt 1 is queued: ab-pi-api (stage
# ab-coverage, jobs ab-pi-api-<row>). Attempts 2 and 3 (AB_API_REPS) join ab-pi-rep2 / ab-pi-rep3 (jobs ab-pi-rep{2,3}-<row>)
# once the user approves the estimate (AB_API_REPS_APPROVED). ONE job per provider at a time: the controller has no
# per-provider limit and api-dsf-max's repeats lost half their trials to provider 429s with 4 jobs in parallel, so a spec waits
# in AB_API_HELD (OFF_KEYS) while another job on its provider (inferact-vllm: the held rq-rep*dsf fixes) runs; a check
# releases it when its provider is free, before the remaining held api-dsf-max fixes (AutomationBench coverage first).
AB_API = ["api-dsf-max"]
AB_API_REPS = ["api-dsf-max", "api-glm54", "api-qwen4-xhigh2", "api-inkling-xhigh"]  # index order
# 2026-12-28 ~19:55 (user: "yes go ahead with the $250 plan"; about $250 more at router list prices, on top of the ~$200 spent
# on api-dsf-max's repeats): (a) api-dsf-max's three held DeepSWE / TB 2.1 repeat fixes stay on inferact-vllm (comparable with
# its other attempts), released one at a time (RQ_REP_DSF_HELD); (b) api-dsf-max's AutomationBench attempts 1-3 run on
# primeintellect, not inferact-vllm (same model, REASONING_EFFORT=max; router list $0.12 in / $0.0024 cached / $0.48 out per M
# vs inferact-vllm's $0.90 / $0.085 / $3.65): AB_API_PROVIDER overrides PROVIDER and PRICE_IN/PRICE_OUT in those AutomationBench
# specs only (job env PROVIDER, the run's summary.json "provider"/"model"; the boards note "AutomationBench via Prime
# Intellect"); the row's DeepSWE / TB specs keep inferact-vllm; (c) AutomationBench attempts 2-3 for api-glm54 (modal),
# api-qwen4-xhigh2 and api-inkling-xhigh (primeintellect) are approved (AB_API_REPS_APPROVED).
AB_API_PROVIDER = {"api-dsf-max": {"PROVIDER": "primeintellect", "PRICE_IN": "1.2e-07", "PRICE_OUT": "4.8e-07"}}


def _ab_api_settings(key, settings):
    over = AB_API_PROVIDER.get(key, {})
    toks = [t for t in _ab_settings(key, settings).split() if t.split("=", 1)[0] not in over]
    return " ".join(toks + [f"{k}={v}" for k, v in over.items()])


AB_API_REPS_APPROVED = True
SUITES["ab-pi-api"] = dict(SUITES["ab-pi-rest"], rows=[(k, _ab_api_settings(k, s), 1) for k, s, _ in models.rows(*AB_API)])
if AB_API_REPS_APPROVED:  # before the ud35 rows, which stay last
    for _a in (2, 3):
        _r, _n = SUITES[f"ab-pi-rep{_a}"]["rows"], len(SUITES["ab-pi-ud35"]["rows"])
        assert _r[-_n:] == SUITES["ab-pi-ud35"]["rows"]
        SUITES[f"ab-pi-rep{_a}"]["rows"] = _r[:-_n] + [(k, _ab_api_settings(k, s), 1) for k, s, _ in models.rows(*AB_API_REPS)] + _r[-_n:]
# ONE running job per provider (the controller has no per-provider limit): every API AutomationBench spec but the first of each
# provider is held (OFF_KEYS) and each scheduled check releases the next of a provider once that provider's job has ended
# (PLAN.md 2026-12-28 ~20:30 note: order, conditions, $300 budget guard). Release order per provider:
#   primeintellect: ab-pi-api__api-dsf-max, ab-pi-rep2__api-dsf-max, ab-pi-rep3__api-dsf-max, ab-pi-rep2__api-qwen4-xhigh2,
#                   ab-pi-rep3__api-qwen4-xhigh2, ab-pi-rep2__api-inkling-xhigh, ab-pi-rep3__api-inkling-xhigh
#   modal:          ab-pi-rep2__api-glm54, ab-pi-rep3__api-glm54
#   inferact-vllm:  RQ_REP_DSF_HELD (above), in its order
# 20:30: primeintellect and modal had no running job, so the first of each is released (AB_API_RELEASED).
AB_API_ORDER = {"primeintellect": ("ab-pi-api__api-dsf-max", "ab-pi-rep2__api-dsf-max", "ab-pi-rep3__api-dsf-max",
                                   "ab-pi-rep2__api-qwen4-xhigh2", "ab-pi-rep3__api-qwen4-xhigh2",
                                   "ab-pi-rep2__api-inkling-xhigh", "ab-pi-rep3__api-inkling-xhigh"),
                "modal": ("ab-pi-rep2__api-glm54", "ab-pi-rep3__api-glm54")}
# 2026-12-28 21:38 check: ab-pi-rep2__api-glm54 ended COMPLETED with 300/300 tasks ($52.87 at list), so modal's next key is
# released. Finished keys move to AB_API_DONE: they stay on (their jobs ended COMPLETED, so the controller never relaunches
# them) and count as released for the order. primeintellect's ab-pi-api__api-dsf-max is still running.
# Later in the same check (~23:15): ab-pi-api__api-dsf-max (300/300, $15.27) and ab-pi-rep3__api-glm54 (300/300, $54.78) ended
# COMPLETED, so primeintellect's next key is released; modal's two approved attempts are done. Plan spend $122.93 + the
# api-dsf-max fix-3 (spend.py).
# 2026-12-29 00:38 check (~01:40): ab-pi-rep2__api-dsf-max ended COMPLETED with 300/300 tasks ($15.30 at list), so
# primeintellect's next key is released. Plan spend $143.72 (spend.py).
# 2026-12-29 03:38 check: ab-pi-rep3__api-dsf-max ended COMPLETED with 300/300 tasks ($15.30 at list; api-dsf-max's three
# AutomationBench attempts are done), so primeintellect's next key is released: api-qwen4-xhigh2 attempt 2. Plan spend $165.78.
# 2026-12-29 06:38 check: ab-pi-rep2__api-qwen4-xhigh2 ended COMPLETED with 300/300 tasks ($1.97 at list), so primeintellect's
# next key is released: api-qwen4-xhigh2 attempt 3. Plan spend $195.99.
# 2026-12-29 09:38 check: ab-pi-rep3__api-qwen4-xhigh2 ended COMPLETED with 300/300 tasks ($1.90 at list), so primeintellect's
# next key is released: api-inkling-xhigh attempt 2. Plan spend $203.78.
# 2026-12-29 12:38 check: ab-pi-rep2__api-inkling-xhigh ended COMPLETED 300/300 ($3.59) -> AB_API_DONE; primeintellect had no
# running job, so its last held key, ab-pi-rep3__api-inkling-xhigh, is released (spend.py rc 0, $207.38). Nothing is held now.
AB_API_DONE = ("ab-pi-rep2__api-glm54", "ab-pi-api__api-dsf-max", "ab-pi-rep3__api-glm54", "ab-pi-rep2__api-dsf-max",
               "ab-pi-rep3__api-dsf-max", "ab-pi-rep2__api-qwen4-xhigh2", "ab-pi-rep3__api-qwen4-xhigh2",
               "ab-pi-rep2__api-inkling-xhigh")
AB_API_RELEASED = ("ab-pi-rep3__api-inkling-xhigh",)
AB_API_HELD = tuple(k for ks in AB_API_ORDER.values() for k in ks if k not in AB_API_RELEASED + AB_API_DONE)
# Mistral 5 Flash Preview through HF Inference Providers (user, 2026-12-29 ~18:45: "launch a CPU (API) eval"; models.yaml
# api-nemoflash-preview, Mistral, effort max). An exception to "no new rows" and to the $250 plan, for this row only. DeepSWE
# (all 113, 4 parts, ROW_TASKS) and TB 2.1 with Pi, as apiglm-*, and AutomationBench attempt 1 as ab-pi-api (6 requests).
# cpu-basic orchestrators, launched by hand from the built specs (gpu_queue.launch on queue/<suite>.json), NOT in any controller's
# queue: no GPU, so the caps are unaffected. Jobs nfp-{deepswe,tb21}-pi-api-nemoflash-preview[-<n>] and
# ab-pi-nfp-api-nemoflash-preview. No board lists these suites yet: the row joins the boards once its runs are complete.
NFP_ROWS = models.rows("api-nemoflash-preview")
SUITES["nfp-tb21-pi"] = dict(SUITES["mag-tb21-pi"], rows=NFP_ROWS, priority=False)
SUITES["nfp-deepswe-pi"] = dict(SUITES["mag-deepswe-pi"], rows=NFP_ROWS, priority=False)
SUITES["ab-pi-nfp"] = dict(SUITES["ab-pi-rest"], rows=[(k, _ab_api_settings(k, s), 1) for k, s, _ in NFP_ROWS])
# Frontier API rows (user, 2027-01-02 ~14:35 UTC: benchmark Claude Opus 5.6 and GPT-6.3-Astra as CPU jobs, added to the index
# and hidden by default; models.yaml api-opus56 / api-gpt63astra, harbor_hf/frontier.py). DeepSWE (all 113, 4 parts, ROW_TASKS)
# and TB 2.1 with Pi as nfp-*, AutomationBench attempt 1 as ab-pi-nfp, and a 2-task TB 2.1 smoke test to run first. OFF: the
# rows are in OFF_QUEUE, so every spec is "off" and no controller ever launches one; gpu_queue / consolidate_queue carry only
# HF_TOKEN, while these jobs need the provider's key (a per-job secret) and a spend cap (MAX_USD): they are launched by hand
# only, with scripts/frontier_api.py (dry run by default; a launch needs the user's go-ahead). Each job has its own hard cap.
# Jobs fapi-{deepswe,tb21}-pi-<row>[-<n>], ab-pi-fapi-<row>, fapi-smoke-tb21-pi-<row>. N_CONCURRENT 8 per job (models.yaml).
FRONTIER_API = ("api-opus56", "api-gpt63astra")
FRONTIER_ROWS = models.rows(*FRONTIER_API)
# Two short TB 2.1 tasks that every API row so far solved (api-dsf, api-glm54: fix-git, openssl-selfsigned-cert).
FRONTIER_SMOKE_TASKS = ("fix-git", "openssl-selfsigned-cert")
SUITES["fapi-tb21-pi"] = dict(SUITES["mag-tb21-pi"], rows=FRONTIER_ROWS, priority=False)
SUITES["fapi-deepswe-pi"] = dict(SUITES["mag-deepswe-pi"], rows=FRONTIER_ROWS, priority=False)
SUITES["ab-pi-fapi"] = dict(SUITES["ab-pi-rest"], rows=[(k, _ab_api_settings(k, s), 1) for k, s, _ in FRONTIER_ROWS],
                            priority=False)
SUITES["fapi-smoke-tb21-pi"] = dict(SUITES["mag-tb21-pi"], priority=False, diagnostic=True,
                                    env=SUITES["mag-tb21-pi"]["env"].replace("JOB_TIMEOUT=30h", "JOB_TIMEOUT=4h")
                                    + " TASKS=" + ",".join(FRONTIER_SMOKE_TASKS),
                                    rows=FRONTIER_ROWS)
FRONTIER_API_SUITES = ("fapi-smoke-tb21-pi", "fapi-tb21-pi", "fapi-deepswe-pi", "ab-pi-fapi")
# Attempts 2 and 3 of the same row (user, 2026-12-29 ~19:20: "Yes, run attempts 2 and 3", before the Dec 31 index launch; est.
# $40-140 more). Same specs as attempt 1 (DeepSWE all 113 in 4 parts, ROW_TASKS; TB 2.1; AutomationBench 300 at 6 requests),
# cpu-basic, launched by hand, NOT in any controller's queue. Jobs keep the names the boards and the index read as attempts 2
# and 3 (job_prefix): rep<n>-deepswe-pi-api-nemoflash-preview-1..4, rep<n>-tb21-pi-api-nemoflash-preview and
# ab-pi-rep<n>-api-nemoflash-preview. Provider load: attempt 1 ran 86 requests at once with no 429s, so attempt 2 keeps 16
# requests per job; attempt 3's DeepSWE / TB 2.1 jobs run at 8 to keep the total near the load seen to work.
for _a, _nc in ((2, 16), (3, 8)):
    for _b in ("deepswe", "tb21"):
        SUITES[f"rep{_a}nfp-{_b}-pi"] = dict(SUITES[f"nfp-{_b}-pi"], job_prefix=f"rep{_a}-{_b}-pi",
                                            rows=[(k, s.replace("N_CONCURRENT=16", f"N_CONCURRENT={_nc}"), p)
                                                  for k, s, p in SUITES[f"nfp-{_b}-pi"]["rows"]])
    SUITES[f"ab-pi-rep{_a}nfp"] = dict(SUITES["ab-pi-nfp"], job_prefix=f"ab-pi-rep{_a}")
# Fix runs for the same row (2026-12-29 21:38 check): npm served a 404 for a just-published @aws-sdk tarball between ~19:59 and
# ~20:18 UTC, so every Pi install in a sandbox started then failed (trials without a reward). Lost: attempt 2 DeepSWE 45 tasks,
# TB 2.1 53; attempt 3 DeepSWE all 113, TB 2.1 54. Attempt 1's DeepSWE has 109/113 (sandbox deaths / verifier timeouts before
# the npm error): its 4 tasks rerun too. FIX_TASKS={"api-nemoflash-preview": [tasks]}, one file per suite. Jobs are named as the
# boards and the index read them, after the attempt's own runs: nfp-deepswe-pi-<row>-fix, rep<n>-deepswe-pi-<row>-fix[-<k>],
# rep<n>-tb21-pi-<row>-fix. Same settings as the attempt (cpu-basic, launched by hand, not in any controller's queue).
SUITES["nfp-deepswe-pi-fix"] = dict(SUITES["nfp-deepswe-pi"], fix=True, fix_prefix="nfp-deepswe-pi", row_tasks=False,
                                   max_part=29)
for _a in (2, 3):
    SUITES[f"rep{_a}nfp-deepswe-pi-fix"] = dict(SUITES[f"rep{_a}nfp-deepswe-pi"], fix=True, fix_prefix=f"rep{_a}-deepswe-pi",
                                               row_tasks=False, max_part=29)
    SUITES[f"rep{_a}nfp-tb21-pi-fix"] = dict(SUITES[f"rep{_a}nfp-tb21-pi"], fix=True, fix_prefix=f"rep{_a}-tb21-pi")
# TB 4.1 for the top API rows at their top effort (user, 2026-12-30 ~08:15: "can we benchmark the top API models we have on TB
# 4.1 too?"). TB 4.1 is not in index v0.3: these are board rows only. Three attempts each, as the index's benchmarks. Rows:
# api-dsf-max (DeepSeek API, max), api-nemoflash-preview (Mistral 5 Flash Preview, max), api-glm54 (GLM-5.4, max: attempt 1 is
# gap-tb41-pi-api-glm54, on the board) and api-qwen4-xhigh2 (Qwen4 API, xhigh). Inkling (index #52) is left out. Same model,
# provider, prices and effort as the rows' ranked TB 2.1 / DeepSWE specs (models.yaml); requests per job as there: 16, except
# api-dsf-max at 4 (its TB 2.1 / DeepSWE repeats and fixes; 16 hit inferact-vllm 429s). TB 4.1 terms as rep3-tb41-pi (the
# 50-task subset, Pi, 1x agent limits, JOB_TIMEOUT 48h). cpu-basic orchestrators, launched by hand from the built specs
# (gpu_queue.launch on queue/<suite>.json), NOT in any controller's queue: no GPU. Mistral's guardrail refusals on security tasks
# count as model failures (as on TB 2.1). Jobs: apitop-tb41-pi-<row> (attempt 1), rep<n>-tb41-pi-<row> (attempts 2-3, read by
# scripts/build_tb_json.py through runs.BOARDS["tb41"]["repeats"]). Budget: $200 for the request at router list prices, so
# rows go only as far as the measured spend allows (PLAN.md 2026-12-30 ~08:30).
APITOP_TB41 = ["api-dsf-max", "api-nemoflash-preview", "api-qwen4-xhigh2"]  # attempt 1 (index order)
APITOP_TB41_REPS = ["api-dsf-max", "api-nemoflash-preview", "api-glm54", "api-qwen4-xhigh2"]  # attempts 2-3 (index order)
APITOP_TB41_NC = {"api-dsf-max": 4}
# 2026-12-30 ~09:55 UTC (user: "yes we can run DeepSeek API on TB 4.1 via primeintellect"): api-dsf-max's TB 4.1 attempts 1-3
# run on primeintellect, as its AutomationBench attempts (AB_API_PROVIDER: same model, REASONING_EFFORT=max, router list
# $0.12 in / $0.0024 cached / $0.48 out per M, ~$13 per attempt vs ~$110-150 on inferact-vllm), with the AutomationBench
# specs' 6 requests per job (_ab_settings) instead of inferact-vllm's 4. Its DeepSWE / TB 2.1 specs keep inferact-vllm; the
# TB 4.1 board's serving field reads PROVIDER from these specs ("PrimeIntellect via HF router"), as the AutomationBench board
# notes "via Prime Intellect". $60 cap for the three attempts (attempts 2-3 after measuring ~10 tasks of attempt 1).
APITOP_TB41_PROVIDER = {"api-dsf-max": dict(AB_API_PROVIDER["api-dsf-max"], N_CONCURRENT="6")}


def _apitop_settings(key, settings):
    nc = APITOP_TB41_NC.get(key)
    settings = re.sub(r"N_CONCURRENT=\d+", f"N_CONCURRENT={nc}", settings) if nc else settings
    over = APITOP_TB41_PROVIDER.get(key, {})
    toks = [t for t in settings.split() if t.split("=", 1)[0] not in over]
    return " ".join(toks + [f"{k}={v}" for k, v in over.items()])


SUITES["apitop-tb41-pi"] = dict(SUITES["rep3-tb41-pi"], priority=False,
                                rows=[(k, _apitop_settings(k, s), 1) for k, s, _ in models.rows(*APITOP_TB41)])
for _a in (2, 3):
    SUITES[f"rep{_a}apitop-tb41-pi"] = dict(SUITES["apitop-tb41-pi"], job_prefix=f"rep{_a}-tb41-pi",
                                           rows=[(k, _apitop_settings(k, s), 1) for k, s, _ in models.rows(*APITOP_TB41_REPS)])
# 2026-12-30 (user ~17:20: "Yes, launch the Qwen4 fix", budget ~$0.70, ~$1.50 max): api-qwen4-xhigh2's attempt 1
# (apitop-tb41-pi-api-qwen4-xhigh2) lost trials to sandbox OOM kills (exit 137), so it ended under the board's 48 of 50 scored.
# Its tasks with no scored trial rerun here: FIX_TASKS={"api-qwen4-xhigh2": [tasks]}, job tb41-pv-api-qwen4-xhigh2-fix
# (cpu-basic orchestrator, not in any controller's queue), read after attempt 1 by runs.first_attempt_runs (tb41-pv-<row>-fix).
# Same model, provider, effort, requests and TB 4.1 terms as attempt 1 (the apitop-tb41-pi spec).
SUITES["apitop-tb41-pi-fix"] = dict(SUITES["apitop-tb41-pi"], fix=True, fix_prefix="tb41-pv", priority=True,
                                    rows=[r for r in SUITES["apitop-tb41-pi"]["rows"] if r[0] == "api-qwen4-xhigh2"])
# 2026-12-30 ~19:40 queue filler (user ~17:40: fill the GPUs with useful work, only for rows shown by default; standing rule
# "use all allowed compute", rules.FILLERS #1 and #2). After the 19:12 swap the queue held H200 3.1 h / combined 12.3 h at the
# caps. Ranked rows of the v0.3 preview (<scratchpad>/c1838_1230/preview/index.json, 27 ranked; the boards show them by default)
# missing attempts with none running or queued:
# - DeepSWE-113 + TB 2.1 attempts 2 and 3 (FILL_1230_REP): Sabi-Noema 1.5 Q8_0 (#20, 1 attempt each; ranked since its
#   AutomationBench attempt 1 landed 12-30, after REPEAT_TOP30_V03 was set). Exactly its first attempt's spec (rq-deepswe-pi /
#   rq-tb21-pi: models.yaml, LoopRes build, one H200); DeepSWE all 113 tasks in 4 parts (ROW_TASKS <scratchpad>/
#   row_tasks_fill1230.json).
# - TB 2.1 attempts 2 and 3 only (FILL_1230_TB21): LFM3-1.7B QAD-Q4_0 (#27, TB 2.1 8.1%; its DeepSWE is 0.0%, so no DeepSWE
#   repeats under the low-score rule). Its first attempt's spec (lfm3-tb21-pi: one H200, N_CONCURRENT 8, DFlash2 draft).
# - TB 4.1 attempt 1 at the ranked effort (FILL_1230_TB41): the three DeepSeek-V4.1-Flash max rows (TB 2.1 78-86%, >= 20%), which
#   have TB 4.1 only at high, as gap3-tb41-pi did for nemo-q4-gt-max (2026-12-29 15:38). Their effort-dsf-tb21-pi spec
#   (models.yaml: h200x2, dsf-iq1s-max rtx-pro-6000x2), TB 4.1 terms of rep3-tb41-pi (50-task subset, JOB_TIMEOUT 48h: the high
#   rows' first attempts ran past 24 h). Jobs gap3-tb41-pi-<row> (job_prefix), so the TB 4.1 board reads them as attempt 1.
# Left out: API rows (paid: api-qwen4-xhigh2, api-inkling-xhigh); provisional rows ranked at high until their xhigh rerun lands
# (nvfp4, inkling-q4, as REPEAT_TOP30_V03); Puli 1.5 (DeepSWE 3.5%, its attempt 2 ended 109/113: no Puli work while under 5%);
# LFM3 DeepSWE (0.0%); TB 4.1 for rows deferred by the low-score rule (sabi15-q8, qwen4ud35-q4kxl) or under 20% TB 2.1 (LFM3);
# hidden rows (PRUNED/TIED/SKIP/DROP_1228, KEEP_1230 drops, lower-effort twins). AutomationBench: every ranked row has attempts
# 2-3 done or running. Tier "fill1230" (rules.QUEUE_ORDER): after everything queued at 19:40 (TB 4.1 stage, requests), before
# "new1229". Jobs keep the names the boards read for repeats (job_prefix): rep<n>-deepswe-pi-<row>-<k>, rep<n>-tb21-pi-<row>.
FILL_1230_REP = ["sabi15-q8"]
FILL_1230_TB21 = ["lfm3-qadq40"]
FILL_1230_TB41 = ["dsf-q2kxl-max", "dsfgsq-iq1m-max", "dsf-iq1s-max"]  # H200 rows first
for _a in (2, 3):
    SUITES[f"rep{_a}fill-deepswe-pi"] = dict(SUITES[f"rep{_a}-deepswe-pi"], priority=False, job_prefix=f"rep{_a}-deepswe-pi",
                                             rows=[(k, s, 1) for k, s, _ in models.rows(*FILL_1230_REP)])
    SUITES[f"rep{_a}fill-tb21-pi"] = dict(SUITES[f"rep{_a}-tb21-pi"], priority=False, job_prefix=f"rep{_a}-tb21-pi",
                                          rows=[(k, s, 1) for k, s, _ in models.rows(*FILL_1230_REP, *FILL_1230_TB21)])
SUITES["fill1230-tb41-pi"] = dict(SUITES["rep3-tb41-pi"], priority=False, job_prefix="gap3-tb41-pi",
                                  rows=[(k, s, 1) for k, s, _ in models.rows(*FILL_1230_TB41)])
FILL_1230_SUITES = ("rep2fill-deepswe-pi", "rep2fill-tb21-pi", "rep3fill-deepswe-pi", "rep3fill-tb21-pi", "fill1230-tb41-pi")
# 2026-12-30 ~21:40 (user ~21:15 "Yes to both": repeats for the three provisional ranked rows; coordinator, from the 21:08
# verify 3.10: they are provisional because they are ranked BELOW their model's top effort, so the work goes to their top-effort
# twins, which then replace them in the ranking). Provisional rows of the v0.3 preview and their twins (models.yaml, effort
# reruns of 12-27): nemogsq-iq2xxs (#11) -> nemogsq-iq2xxs-max, nvfp4 (#17) -> nvfp4-xhigh, inkling-q4 (#22) -> inkling-q4-xhigh.
# Their AutomationBench already ran at the top effort (3 attempts each). Graded coverage at the twins' effort (traces at 21:30):
# - nemogsq-iq2xxs-max: DeepSWE 112 / 112 / 110, TB 2.1 88 / 88 / 87: three attempts each, nothing to queue (it is only waiting
#   for runs.SUITE_ROWS["effort-nemo-tb21-pi"], added in the same PR).
# - nvfp4-xhigh: DeepSWE attempt 1 108/113 graded (5 infra errors, below the 110 minimum), TB 2.1 88: the 5 tasks rerun with its
#   attempt-1 spec (PROV_1230_DEEPSWE_FIX, FIX_TASKS <scratchpad>/prov1230/nvfp4x_deepswe_fix.json, job
#   effort-qwen4-deepswe-pi-nvfp4-xhigh-fix, read after the parts by runs.DEEPSWE_ATTEMPT1), plus DeepSWE / TB 2.1 attempts 2-3.
# - inkling-q4-xhigh: DeepSWE 110, TB 2.1 88 (attempt 1 complete): DeepSWE / TB 2.1 attempts 2-3.
# Exactly the twins' attempt-1 specs (effort-qwen4 / effort-inkling rows: models.yaml twin at xhigh; nvfp4-xhigh vLLM on one RTX
# PRO 6000, inkling-q4-xhigh llama.cpp on one H200), DeepSWE all 113 tasks in 4 parts (ROW_TASKS <scratchpad>/
# row_tasks_prov1230.json). Tier "prov1230" (rules.QUEUE_ORDER): right after "fill1230", before "new1229"; not priority. Jobs keep
# the names the boards read (job_prefix): rep<n>-deepswe-pi-<twin>-<k>, rep<n>-tb21-pi-<twin>.
PROV_1230_ROWS = {"nemogsq-iq2xxs": "nemogsq-iq2xxs-max", "nvfp4": "nvfp4-xhigh", "inkling-q4": "inkling-q4-xhigh"}
PROV_1230_REP = ["nvfp4-xhigh", "inkling-q4-xhigh"]
_PROV_EFF = {k: (s, p) for f in ("qwen4", "inkling") for k, s, p in SUITES[f"effort-{f}-deepswe-pi"]["rows"]}
# The fix's 5 tasks ended on sandbox deaths (infra errors): cpu-xl sandboxes, as effort-qwen4-deepswe-pi-fix2 / rq-deepswe-pi-fix.
PROV_1230_FIX_TASKS = ("expr-try-catch-errors", "geo-shapeindex-serialization", "kombu-single-active-consumer-priority",
                       "kombu-virtual-queue-dead-lettering", "pebble-durability-wait-apis")
SUITES["prov1230-deepswe-pi-a1"] = dict(SUITES["effort-qwen4-deepswe-pi"], fix=True, fix_prefix="effort-qwen4-deepswe-pi",
                                        row_tasks=False, max_part=53, priority=False,
                                        env=SUITES["effort-qwen4-deepswe-pi"]["env"] + " HF_JOBS_TASK_FLAVORS=" + ",".join(
                                            f"{t}=cpu-xl" for t in PROV_1230_FIX_TASKS),
                                        rows=[r for r in SUITES["effort-qwen4-deepswe-pi"]["rows"] if r[0] == "nvfp4-xhigh"])
for _a in (2, 3):
    SUITES[f"rep{_a}prov-deepswe-pi"] = dict(SUITES[f"rep{_a}-deepswe-pi"], priority=False, job_prefix=f"rep{_a}-deepswe-pi",
                                             rows=[(k, *_PROV_EFF[k]) for k in PROV_1230_REP])
    SUITES[f"rep{_a}prov-tb21-pi"] = dict(SUITES[f"rep{_a}-tb21-pi"], priority=False, job_prefix=f"rep{_a}-tb21-pi",
                                          rows=[(k, *_PROV_EFF[k]) for k in PROV_1230_REP])
PROV_1230_SUITES = ("prov1230-deepswe-pi-a1", "rep2prov-deepswe-pi", "rep2prov-tb21-pi", "rep3prov-deepswe-pi",
                    "rep3prov-tb21-pi")
# 2026-12-30 ~22:15 (user: "Yes, queue it all including the Qwen4 repeats"): three attempts on DeepSWE, TB 2.1, TB 4.1 and
# AutomationBench for every row shown by default (coverage matrix <scratchpad>/coverage_1230/matrix.md, 21:50; rows deferred by
# the low-score rule stay out, docs/LEADERBOARD_RULES.md section 8). TB 4.1 becomes a 3-attempt board for every row shown by
# default (rules section 1, user-approved here). Every spec copies its row's attempt-1 spec on that benchmark (same model file,
# revision, engine, effort, flavor, N_CONCURRENT); jobs keep the names the boards read (job_prefix / fix_prefix).
# Tier "cov3a" (rules.QUEUE_ORDER; right after "prov1230", before "new1229"): DeepSWE (all 113, ROW_TASKS
# <scratchpad>/cov3/row_tasks_cov3.json) / TB 2.1 / AutomationBench attempts 2-3 of the rows added 2026-12-30: NemoChonk-Flash
# MXFP4 and Gemma 4 26B-A4B (attempt 1 in "nfg"), Ora 2.5bpw v2 (DeepSWE 2-3 and TB 2.1 3: its TB 2.1 1-2 and AutomationBench 1-3
# are mapped or queued, runs.TB21_ATTEMPT_RUNS / build_ab_json.ATTEMPT_RUNS). NemoChonk GSQ-RCO IQ2_XXS max is complete on
# DeepSWE / TB 2.1; the nvfp4-xhigh / inkling-q4-xhigh repeats are in "prov1230".
# Tier "cov3gsq" (right after "new1229"): the same for the two Hy4.1-flash GSQ-RCO rows, whose attempt 1 is in "new1229" (the
# queue has no "after job X" dependency: attempts 2-3 launch after the attempt-1 specs; the scheduled checks defer low scorers).
# Fix tier: DeepSWE attempt 2 of hy41acu-adq5q4 (108/113 graded: 5 tasks) and puli15 (109/113: 4 tasks; no attempt 3, which stays
# deferred), jobs rep2-deepswe-pi-<row>-fix (FIX_TASKS <scratchpad>/cov3/ds_fix.json), as rep2-deepswe-pi-fix.
# Tier "cov3b" (last, after "cov3gsq"): TB 4.1 at each row's top effort, TB 4.1 terms of rep3-tb41-pi (50-task subset, 48 h):
# - attempt 1 (cov3-tb41-pi, jobs cov3-tb41-pi-<row>; on the board, gated by runs.SUITE_ROWS): NemoChonk GSQ-RCO IQ2_XXS max and
#   the new rows (their TB 2.1 attempt-1 settings, without the speed prebench). The 20% TB 2.1 rule still applies: a new row
#   under 20% has its TB 4.1 specs taken off by the check that sees its TB 2.1 score (verify 2.3 is INFO until then).
# - attempts 2-3 (rep{2,3}cov3-tb41-pi, jobs rep<n>-tb41-pi-<row>): the rows above, the three DeepSeek-V4.1-Flash max rows
#   (attempt 1 in fill1230-tb41-pi), nemo-q4-gt-max, hy41acu-adq5q4, qwen4ud35-iq3s / -iq2xs, muse15ac-gsqiq2xxss,
#   nanb43-bf16v and puli15, each with its attempt-1 TB 4.1 settings.
# - fixes of two short attempt 3s (cov3-tb41-pi-fix, jobs rep3-tb41-pi-<row>-fix, FIX_TASKS <scratchpad>/cov3/tb41_fix.json):
#   muse15meta-nvfp4 (46/50: 4 tasks), hy41f-int4 (47/50: 3 tasks).
# Left out (rules): TB 4.1 of rows deferred low (q38fn-q4, qwen4ud35-q4kxl, sabi15-q8, flint-q4) or whose high twin is
# (nvfp4-xhigh, inkling-q4-xhigh); LFM3 (TB 2.1 < 20%, DeepSWE 0.0%); gemma4-q4kxl (charts only); paid API rows other than the
# Qwen4 API repeats below.
# muse15ora-1p9or (Ora 1.9bpw-OR EXL3, 2026-12-31): attempts 2-3 on DeepSWE / TB 2.1 / AutomationBench (cov3a, its attempt-1
# specs) and TB 4.1 attempts 1-3 (cov3b, its TB 2.1 attempt-1 settings), added to the suites below (COV3_NEW_A["ora19"]).
# Qwen4 (API, xhigh) repeats (paid, user-approved, ~$26, cap $40): CPU jobs launched by hand outside every controller, as
# apitop-tb41-pi-fix (PR #371): rep{2,3}apiq4-deepswe-pi (all 113 in 4 parts, jobs rep<n>-deepswe-pi-api-qwen4-xhigh2-<k>),
# rep{2,3}apiq4-tb21-pi (jobs rep<n>-tb21-pi-api-qwen4-xhigh2) and apiq4-tb41-pi-fix (its TB 4.1 attempt 3: 46/50 graded, 4
# tasks, job rep3-tb41-pi-api-qwen4-xhigh2-fix), with its attempt-1 specs (primeintellect, xhigh, 16 requests).
# nemoexl3-2p12, nemoexl3-3p12, gemma426qat-q4kxl (2026-12-31 ~13:15): attempts 2-3 on DeepSWE / TB 2.1 / AutomationBench
# (cov3a, their attempt-1 specs; gemma426qat-q4kxl's DeepSWE parts deferred, DEFER_KEYS) and TB 4.1 attempts 1-3 (cov3b, their
# TB 2.1 attempt-1 settings without the speed prebench), added to the suites below (COV3_NEW_A["ngq"]).
# cascade3-lfq4kxl, glm53f-q2kxl (2026-12-31 ~15:15): the same, COV3_NEW_A["c3g"] (attempts 2-3 in cov3a, TB 4.1 1-3 in cov3b).
# The five Space-request rows (SPR_ROWS, 2026-12-31 ~15:30): the same, COV3_NEW_A["spr"].
COV3_NEW_A = {"nfg": ["nemoflash-mxfp4", "gemma426-q4kxl"], "ora2": ["muse15ora-2p5v2"], "ora19": list(ORA19_ROWS),
              "ngq": list(NGQ_ROWS), "spr": list(SPR_ROWS),
              "c3g": list(C3G_ROWS),
              "dory": list(DORY_ROWS),  # dory2-4b-bf16-loop4 (2026-12-31 ~14:50): the same
              "o35": list(O35_ROWS),  # qwen4ora-3p5 (2026-12-31 ~17:45): the same
              "o26": list(O26_ROWS)}  # qwen4ora-2p6v2 (2027-01-01 ~20:30): the same
COV3_NEW_GSQ = ["hy41gsq-iq2xxs", "hy41gsq-iq2s"]
_COV3_BASE = {k: (s, p) for k, s, p in _NFG + _ORA2 + _NEW1229 + _ORA19 + _NGQ + _SPR + _C3G + _DORY + _O35 + _O26}
for _a in (2, 3):
    SUITES[f"rep{_a}cov3-deepswe-pi"] = dict(SUITES["nfg-deepswe-pi"], job_prefix=f"rep{_a}-deepswe-pi",
                                             rows=[(k, *_COV3_BASE[k]) for k in COV3_NEW_A["nfg"] + COV3_NEW_A["ora2"]
                                                   + COV3_NEW_A["ora19"] + COV3_NEW_A["ngq"] + COV3_NEW_A["spr"] + COV3_NEW_A["c3g"]
                                                   + COV3_NEW_A["dory"] + COV3_NEW_A["o35"] + COV3_NEW_A["o26"]])
    SUITES[f"rep{_a}cov3-tb21-pi"] = dict(SUITES["nfg-tb21-pi"], job_prefix=f"rep{_a}-tb21-pi",
                                          rows=[(k, _COV3_BASE[k][0], 1) for k in COV3_NEW_A["nfg"] + (
                                              COV3_NEW_A["ora2"] if _a == 3 else []) + COV3_NEW_A["ora19"]
                                                + COV3_NEW_A["ngq"] + COV3_NEW_A["spr"] + COV3_NEW_A["c3g"]
                                                   + COV3_NEW_A["dory"] + COV3_NEW_A["o35"] + COV3_NEW_A["o26"]])
    SUITES[f"ab-pi-rep{_a}cov3"] = dict(SUITES["ab-pi-nfg"], job_prefix=f"ab-pi-rep{_a}",
                                        rows=SUITES["ab-pi-nfg"]["rows"] + SUITES["ab-pi-ora19"]["rows"]
                                        + SUITES["ab-pi-ngq"]["rows"] + SUITES["ab-pi-spr"]["rows"]
                                        + SUITES["ab-pi-c3g"]["rows"] + SUITES["ab-pi-dory"]["rows"]
                                        + SUITES["ab-pi-o35"]["rows"] + SUITES["ab-pi-o26"]["rows"])
    SUITES[f"rep{_a}cov3gsq-deepswe-pi"] = dict(SUITES["new1229-deepswe-pi"], job_prefix=f"rep{_a}-deepswe-pi",
                                                rows=[(k, *_COV3_BASE[k]) for k in COV3_NEW_GSQ])
    SUITES[f"rep{_a}cov3gsq-tb21-pi"] = dict(SUITES["new1229-tb21-pi"], job_prefix=f"rep{_a}-tb21-pi",
                                             rows=[(k, _COV3_BASE[k][0], 1) for k in COV3_NEW_GSQ])
    SUITES[f"ab-pi-rep{_a}cov3gsq"] = dict(SUITES["ab-pi-new1229"], job_prefix=f"ab-pi-rep{_a}",
                                           rows=[r for r in SUITES["ab-pi-new1229"]["rows"] if r[0] in COV3_NEW_GSQ])
COV3_DS_FIX = ("hy41acu-adq5q4", "puli15")
SUITES["rep2cov3-deepswe-pi-fix"] = dict(SUITES["rep2-deepswe-pi-fix"],
                                     rows=[r for r in SUITES["rep2-deepswe-pi"]["rows"] if r[0] in COV3_DS_FIX])
# TB 4.1: each row's attempt-1 TB 4.1 settings (the suite that ran it), or for rows without one their TB 2.1 attempt-1 settings.
COV3_TB41_A1 = ["nemogsq-iq2xxs-max", "muse15ora-2p5v2", "nemoflash-mxfp4", "gemma426-q4kxl", *COV3_NEW_GSQ, *ORA19_ROWS,
                *NGQ_ROWS, *SPR_ROWS, *C3G_ROWS, *DORY_ROWS, *O35_ROWS, *O26_ROWS]
# nemo-q4-gt-max left these suites 2026-12-31 ~08:20 (user drop, DROP_1231_ROWS; stop-list entry "row nemo-q4-gt-max"); its
# rep2cov3 / rep3cov3 TB 4.1 jobs running then (6b35f69b, 6b360b8a) were left to finish.
COV3_TB41_REP = ["dsf-q2kxl-max", "dsfgsq-iq1m-max", "dsf-iq1s-max", "hy41acu-adq5q4", "nanb43-bf16v",
                 "puli15", "qwen4ud35-iq3s", "qwen4ud35-iq2xs", "muse15ac-gsqiq2xxss", *COV3_TB41_A1]
COV3_TB41_FIX = ("muse15meta-nvfp4", "hy41f-int4")
_COV3_TB41 = {k: s for suite in ("fill1230-tb41-pi", "gap3-tb41-pi", "ud35-tb41-pi", "gap-tb41-pi", "gapnanb-tb41-pi")
              for k, s, _ in SUITES[suite]["rows"]}
_COV3_TB41.update({k: s for k, s, _ in SUITES["effort-nemo-tb21-pi"]["rows"] if k == "nemogsq-iq2xxs-max"})
_COV3_TB41.update({k: s for k, (s, _) in _COV3_BASE.items() if k in COV3_TB41_A1})
SUITES["cov3-tb41-pi"] = dict(SUITES["rep3-tb41-pi"], priority=False, rows=[(k, _COV3_TB41[k], 1) for k in COV3_TB41_A1])
# Basalt / Strata TB 4.1 attempt 1 (BSL_TB41_GATE / STR_TB41_GATE above): cov3-tb41-pi's terms with the row's TB 2.1
# serving (no prebench). Jobs bsl-tb41-pi-<row>, str-tb41-pi-<row>.
SUITES["bsl-tb41-pi"] = dict(SUITES["cov3-tb41-pi"], rows=[(k, s, 1) for k, s, _ in _BSL])
SUITES["str-tb41-pi"] = dict(SUITES["cov3-tb41-pi"], rows=[(k, s, 1) for k, s, _ in _STR])
# Gemma 4 12B QAT TB 4.1 attempt 1 (G12Q_TB41_GATE above), the same terms. Job g12q-tb41-pi-<row>.
SUITES["g12q-tb41-pi"] = dict(SUITES["cov3-tb41-pi"], rows=[(k, s, 1) for k, s, _ in _G12Q])
for _a in (2, 3):
    SUITES[f"rep{_a}cov3-tb41-pi"] = dict(SUITES["rep3-tb41-pi"], priority=False, job_prefix=f"rep{_a}-tb41-pi",
                                          rows=[(k, _COV3_TB41[k], 1) for k in COV3_TB41_REP])
SUITES["cov3-tb41-pi-fix"] = dict(SUITES["rep3-tb41-pi"], fix=True, fix_prefix="rep3-tb41-pi", priority=False,
                                  rows=[r for r in SUITES["rep3-tb41-pi"]["rows"] if r[0] in COV3_TB41_FIX])
COV3_SUITES_A = ("rep2cov3-deepswe-pi", "rep2cov3-tb21-pi", "ab-pi-rep2cov3", "rep3cov3-deepswe-pi", "rep3cov3-tb21-pi",
                 "ab-pi-rep3cov3")
COV3_SUITES_GSQ = ("rep2cov3gsq-deepswe-pi", "rep2cov3gsq-tb21-pi", "ab-pi-rep2cov3gsq", "rep3cov3gsq-deepswe-pi",
                   "rep3cov3gsq-tb21-pi", "ab-pi-rep3cov3gsq")
# 2026-12-30 ~23:10 (PR #387: TB 4.1 attempts 2-3 count only with >= 48 of 50 scored, as attempt 1): fixes of finished short
# attempt 2s on rows shown by default. cov3-tb41-pi-fix2: hy41f-int4 (rep2-tb41-pi-hy41f-int4 45/50; job
# rep2-tb41-pi-hy41f-int4-fix); cov3-tb41-pv2-fix: q38fn-q4 (its attempt 2 is tb41-pv2-q38fn-q4, 45/50; job tb41-pv2-q38fn-q4-fix,
# read after it by build_tb_json). q38fn-q4 is in deferred_low.json for TB 4.1, so its fix is built deferred (launches only when
# nothing else of its GPU kind waits); the deferral stands. FIX_TASKS <scratchpad>/cov3/tb41_fix2.json.
COV3_TB41_FIX2 = ("hy41f-int4",)
COV3_TB41_PV2_FIX = ("q38fn-q4",)
SUITES["cov3-tb41-pi-fix2"] = dict(SUITES["rep2-tb41-pi"], fix=True, fix_prefix="rep2-tb41-pi", priority=False,
                                   rows=[r for r in SUITES["rep2-tb41-pi"]["rows"] if r[0] in COV3_TB41_FIX2])
SUITES["cov3-tb41-pv2-fix"] = dict(SUITES["tb41-pv2"], fix=True, fix_prefix="tb41-pv2", priority=False,
                                   rows=[r for r in SUITES["tb41-pv2"]["rows"] if r[0] in COV3_TB41_PV2_FIX])
COV3_SUITES_B = ("cov3-tb41-pi-fix", "cov3-tb41-pi", "rep2cov3-tb41-pi", "rep3cov3-tb41-pi")
COV3_SUITES_B2 = ("cov3-tb41-pi-fix2", "cov3-tb41-pv2-fix")
COV3_SUITES = ("rep2cov3-deepswe-pi-fix",) + COV3_SUITES_A + COV3_SUITES_GSQ + COV3_SUITES_B
# 2026-12-31 ~01:40 (00:38 check): DeepSWE fixes of three kept rows' short attempts (fix tier, priority, same serving as the
# attempt they complete). FIX_TASKS <scratchpad>/nffix/ds_fix_1231.json; the tasks known for sandbox deaths on cpu-xl sandboxes.
#   ora2-deepswe-pi-fix: muse15ora-2p5v2 attempt 1 (ora2-deepswe-pi, 109/113, 4 tasks; blocks publishing the row), job
#     ora2-deepswe-pi-muse15ora-2p5v2-fix (runs.DEEPSWE_ATTEMPT1 "ora2", read after the parts);
#   rep3kept-deepswe-pi-fix: flint-q4 attempt 3 (rep3-deepswe-pi, 106/113, 7 tasks), job rep3-deepswe-pi-flint-q4-fix;
#   rep2kept-deepswe-pi-fix: nanb43-bf16v attempt 2 (rep2-deepswe-pi, 105/113, 8 tasks), job rep2-deepswe-pi-nanb43-bf16v-fix.
DS_FIX_1231_CPUXL = ("kombu-single-active-consumer-priority", "kombu-virtual-queue-dead-lettering", "pebble-durability-wait-apis",
                     "onedump-dump-encryption-pipeline", "pwntools-tube-multiplexing", "langchain-request-coalescing",
                     "gql-incremental-graphql-delivery")
DS_FIX_1231 = {"ora2-deepswe-pi-fix": ("ora2-deepswe-pi", "muse15ora-2p5v2"),
               "rep3kept-deepswe-pi-fix": ("rep3-deepswe-pi", "flint-q4"),
               "rep2kept-deepswe-pi-fix": ("rep2-deepswe-pi", "nanb43-bf16v")}
for _s, (_base, _row) in DS_FIX_1231.items():
    _env = " ".join(t for t in SUITES[_base]["env"].split() if not t.startswith("HF_JOBS_TASK_FLAVORS="))
    SUITES[_s] = dict(SUITES[_base], fix=True, fix_prefix=_base, row_tasks=False, max_part=53, priority=True,
                      rows=[r for r in SUITES[_base]["rows"] if r[0] == _row],
                      env=_env + " HF_JOBS_TASK_FLAVORS=" + ",".join(f"{t}=cpu-xl" for t in DS_FIX_1231_CPUXL))
# 2026-12-31 ~20:00 (orchestrator): nemoflash-mxfp4's DeepSWE attempt 1 (nfg-deepswe-pi, all 4 parts ended) graded 109 of 113,
# below the 110 needed to publish the row. Unscored: kombu-single-active-consumer-priority (sandbox OOMKilled),
# langchain-request-coalescing (verifier timeout), pebble-durability-wait-apis and skrub-duration-encoding (sandbox ConnectTimeout).
# nfg-deepswe-pi-fix reruns those 4 (FIX_TASKS <scratchpad>/nffix2/ds_fix_nfg.json) in the fix tier, priority, with attempt 1's
# serving (the row's li8head build, xhigh, 4 slots) and DS_FIX_1231's cpu-xl sandboxes; one job, nfg-deepswe-pi-nemoflash-mxfp4-fix,
# read after the parts (runs.DEEPSWE_ATTEMPT1 "nfg").
DS_FIX_1231B = {"nfg-deepswe-pi-fix": ("nfg-deepswe-pi", "nemoflash-mxfp4")}
DS_FIX_NFG_TASKS = ("kombu-single-active-consumer-priority", "langchain-request-coalescing", "pebble-durability-wait-apis",
                    "skrub-duration-encoding")
for _s, (_base, _row) in DS_FIX_1231B.items():
    _env = " ".join(t for t in SUITES[_base]["env"].split() if not t.startswith("HF_JOBS_TASK_FLAVORS="))
    SUITES[_s] = dict(SUITES[_base], fix=True, fix_prefix=_base, row_tasks=False, max_part=53, priority=True,
                      rows=[r for r in SUITES[_base]["rows"] if r[0] == _row],
                      env=_env + " HF_JOBS_TASK_FLAVORS=" + ",".join(f"{t}=cpu-xl" for t in DS_FIX_1231_CPUXL))
# 2026-12-31 ~22:30 (21:38 check gaps): DeepSWE fixes of three kept rows' short repeat attempts, every unscored task lost to infra
# (fix tier, priority, the serving of the attempt they complete). FIX_TASKS <scratchpad>/kfx/ds_fix_<suite>.json; jobs
# rep<a>-deepswe-pi-<row>-fix, which runs.deepswe_runs reads as part of attempt <a> only:
#   rep2prov-deepswe-pi-fix: inkling-q4-xhigh attempt 2 (rep2prov-deepswe-pi, 109/113): gql-incremental-graphql-delivery (verifier
#     timeout), kombu-single-active-consumer-priority, kombu-virtual-queue-dead-lettering, pebble-durability-wait-apis (sandbox OOM);
#   rep3prov-deepswe-pi-fix: inkling-q4-xhigh attempt 3 (rep3prov-deepswe-pi, 108/113): actionlint-action-pinning-lint and
#     httpx-deterministic-cookie-store (sandbox API 503), csstree-shorthand-expansion-compression (sandbox ConnectTimeout),
#     kombu-virtual-queue-dead-lettering and python-statemachine-state-data-scoping (sandbox OOM);
#   rep3ud35-deepswe-pi-fix: qwen4ud35-iq3s attempt 3 (rep3-deepswe-pi, 109/113): kombu-single-active-consumer-priority,
#     kombu-virtual-queue-dead-lettering, pebble-durability-wait-apis (sandbox OOM).
# The sandbox-death tasks run on cpu-xl sandboxes (DS_FIX_1231_CPUXL plus python-statemachine-state-data-scoping).
DS_FIX_1231C_CPUXL = DS_FIX_1231_CPUXL + ("python-statemachine-state-data-scoping",)
DS_FIX_1231C = {"rep2prov-deepswe-pi-fix": ("rep2prov-deepswe-pi", "inkling-q4-xhigh"),
                "rep3prov-deepswe-pi-fix": ("rep3prov-deepswe-pi", "inkling-q4-xhigh"),
                "rep3ud35-deepswe-pi-fix": ("rep3-deepswe-pi", "qwen4ud35-iq3s")}
DS_FIX_1231C_TASKS = {
    "rep2prov-deepswe-pi-fix": ("gql-incremental-graphql-delivery", "kombu-single-active-consumer-priority",
                                "kombu-virtual-queue-dead-lettering", "pebble-durability-wait-apis"),
    "rep3prov-deepswe-pi-fix": ("actionlint-action-pinning-lint", "csstree-shorthand-expansion-compression",
                                "httpx-deterministic-cookie-store", "kombu-virtual-queue-dead-lettering",
                                "python-statemachine-state-data-scoping"),
    "rep3ud35-deepswe-pi-fix": ("kombu-single-active-consumer-priority", "kombu-virtual-queue-dead-lettering",
                                "pebble-durability-wait-apis")}
for _s, (_base, _row) in DS_FIX_1231C.items():
    _env = " ".join(t for t in SUITES[_base]["env"].split() if not t.startswith("HF_JOBS_TASK_FLAVORS="))
    _cfg = {k: v for k, v in SUITES[_base].items() if k != "job_prefix"}
    SUITES[_s] = dict(_cfg, fix=True, fix_prefix=SUITES[_base].get("job_prefix", _base), row_tasks=False, max_part=53,
                      priority=True, rows=[r for r in SUITES[_base]["rows"] if r[0] == _row],
                      env=_env + " HF_JOBS_TASK_FLAVORS=" + ",".join(f"{t}=cpu-xl" for t in DS_FIX_1231C_CPUXL))
# 2026-12-31 ~04:40 (03:38 check): TB 2.1 fixes of three kept rows' short later attempts (fix tier, priority, same serving as the
# attempt they complete). FIX_TASKS <scratchpad>/tb21g/tb21_fix_1231.json, keyed by row; jobs rep<a>-tb21-pi-<row>-fix, which
# runs.tb21_runs reads after that attempt's run (attempt <a> only):
#   rep2kept-tb21-pi-fix: flint-q4 attempt 2 (rep2-tb21-pi, 84/88, 4 tasks), qwen4ud35-iq3s attempt 2 (rep2-tb21-pi, 83/88, 5 tasks);
#   rep3kept-tb21-pi-fix: lfm3-qadq40 attempt 3 (rep3fill-tb21-pi, job rep3-tb21-pi-lfm3-qadq40, 82/88, 6 tasks).
TB21_FIX_1231 = {"rep2kept-tb21-pi-fix": ("rep2-tb21-pi", 2, ("flint-q4", "qwen4ud35-iq3s")),
                 "rep3kept-tb21-pi-fix": ("rep3fill-tb21-pi", 3, ("lfm3-qadq40",))}
for _s, (_base, _a, _rows) in TB21_FIX_1231.items():
    SUITES[_s] = dict(SUITES[_base], fix=True, fix_prefix=f"rep{_a}-tb21-pi", priority=True,
                      rows=[r for r in SUITES[_base]["rows"] if r[0] in _rows])
# 2027-01-01 ~07:45 (06:38 check): fixes of four attempts that ended short with every part done, every unscored task an infra loss
# (trace results; agent timeouts already score 0). Fix tier, priority, the serving of the attempt they complete; jobs
# <attempt's job prefix>-<row>-fix, which runs.deepswe_runs / runs.tb21_runs read as part of that attempt only.
# FIX_TASKS <scratchpad>/ofx/fix_<suite>.json ({row: tasks}):
#   spr-deepswe-pi-fix: ornith15-q4km attempt 1 (spr-deepswe-pi, 108/113): geo-shapeindex-serialization, kombu-single-active-consumer-
#     priority, pebble-durability-wait-apis, ytt-jsonpath-query-api (sandbox OOMKilled), koota-composite-trait-aspects (verifier timeout);
#   rep3nfg-deepswe-pi-fix: nemoflash-mxfp4 attempt 3 (rep3cov3-deepswe-pi, 109/113): kombu-single-active-consumer-priority (OOMKilled),
#     gql-incremental-graphql-delivery and koota-composite-trait-aspects (verifier timeout), boa-hierarchical-evaluation-cancellation
#     (no trial result);
#   rep3nanb-deepswe-pi-fix: nanb43-bf16v attempt 3 (rep3-deepswe-pi, 109/113): expr-try-catch-errors, go-genai-streamed-function-args,
#     pebble-durability-wait-apis, yaegi-go-embed-directives (OOMKilled);
#   rep3gsq-tb21-pi-fix: muse15ac-gsqiq2xxss attempt 3 (rep3-tb21-pi, 84/88): db-wal-recovery (server connection refused),
#     feal-differential-cryptanalysis (verifier timeout), gpt2-codegolf and regex-chess (sandbox OOMKilled).
# The DeepSWE fixes run every task on cpu-xl sandboxes (DS_FIX_1231C_CPUXL plus this check's tasks), the TB 2.1 fix its two OOM
# tasks.
DS_FIX_0101 = {"spr-deepswe-pi-fix": ("spr-deepswe-pi", "ornith15-q4km"),
               "rep3nfg-deepswe-pi-fix": ("rep3cov3-deepswe-pi", "nemoflash-mxfp4"),
               "rep3nanb-deepswe-pi-fix": ("rep3-deepswe-pi", "nanb43-bf16v")}
DS_FIX_0101_TASKS = {
    "spr-deepswe-pi-fix": ("geo-shapeindex-serialization", "kombu-single-active-consumer-priority", "koota-composite-trait-aspects",
                           "pebble-durability-wait-apis", "ytt-jsonpath-query-api"),
    "rep3nfg-deepswe-pi-fix": ("boa-hierarchical-evaluation-cancellation", "gql-incremental-graphql-delivery",
                               "kombu-single-active-consumer-priority", "koota-composite-trait-aspects"),
    "rep3nanb-deepswe-pi-fix": ("expr-try-catch-errors", "go-genai-streamed-function-args", "pebble-durability-wait-apis",
                                "yaegi-go-embed-directives")}
DS_FIX_0101_CPUXL = tuple(dict.fromkeys(DS_FIX_1231C_CPUXL + tuple(t for v in DS_FIX_0101_TASKS.values() for t in v)))
for _s, (_base, _row) in DS_FIX_0101.items():
    _env = " ".join(t for t in SUITES[_base]["env"].split() if not t.startswith("HF_JOBS_TASK_FLAVORS="))
    _cfg = {k: v for k, v in SUITES[_base].items() if k != "job_prefix"}
    SUITES[_s] = dict(_cfg, fix=True, fix_prefix=SUITES[_base].get("job_prefix", _base), row_tasks=False, max_part=53,
                      priority=True, rows=[r for r in SUITES[_base]["rows"] if r[0] == _row],
                      env=_env + " HF_JOBS_TASK_FLAVORS=" + ",".join(f"{t}=cpu-xl" for t in DS_FIX_0101_CPUXL))
# 2027-01-01 ~14:00 (orchestrator, kept row short): GLM-5.3-Flash UD-Q2_K_XL's DeepSWE attempt 1 (c3g-deepswe-pi, every part ended)
# graded 109 of 113, one short of the 110 needed. c3g-deepswe-pi-fix reruns its 4 unscored tasks (FIX_TASKS
# <scratchpad>/hlep/fix_c3g-deepswe-pi-fix.json) like DS_FIX_0101: fix tier, priority, attempt 1's serving, every task on cpu-xl
# sandboxes; one job, c3g-deepswe-pi-glm53f-q2kxl-fix, read as part of attempt 1. Its own cpu-xl list, so DS_FIX_0101's specs keep theirs.
DS_FIX_0101B = {"c3g-deepswe-pi-fix": ("c3g-deepswe-pi", "glm53f-q2kxl")}
DS_FIX_0101B_TASKS = {"c3g-deepswe-pi-fix": ("kombu-single-active-consumer-priority", "kombu-virtual-queue-dead-lettering",
                                             "pebble-durability-wait-apis", "task-task-graph-export")}
DS_FIX_0101B_CPUXL = tuple(dict.fromkeys(DS_FIX_0101_CPUXL + tuple(t for v in DS_FIX_0101B_TASKS.values() for t in v)))
for _s, (_base, _row) in DS_FIX_0101B.items():
    _env = " ".join(t for t in SUITES[_base]["env"].split() if not t.startswith("HF_JOBS_TASK_FLAVORS="))
    _cfg = {k: v for k, v in SUITES[_base].items() if k != "job_prefix"}
    SUITES[_s] = dict(_cfg, fix=True, fix_prefix=SUITES[_base].get("job_prefix", _base), row_tasks=False, max_part=53,
                      priority=True, rows=[r for r in SUITES[_base]["rows"] if r[0] == _row],
                      env=_env + " HF_JOBS_TASK_FLAVORS=" + ",".join(f"{t}=cpu-xl" for t in DS_FIX_0101B_CPUXL))
# 2027-01-02 (coordinator): Cascade 3 LayerFit-Q4_K_XL's DeepSWE attempt 3 (rep3cov3-deepswe-pi, jobs rep3-deepswe-pi-cascade3-lfq4kxl-1..4,
# every part ended) graded 109 of 113, one short of the 110 needed. rep3c3-deepswe-pi-fix reruns its 4 unscored tasks, all lost to
# sandbox OOMKills (expr-try-catch-errors, kombu-single-active-consumer-priority, kombu-virtual-queue-dead-lettering,
# pebble-durability-wait-apis; FIX_TASKS <scratchpad>/c3fix/fix_rep3c3-deepswe-pi-fix.json) like DS_FIX_0101B: fix tier, priority
# (cascade3-lfq4kxl is a priority row, PRIO_0101_ROWS), attempt 3's serving, every task on cpu-xl sandboxes (all four are already in
# DS_FIX_0101B_CPUXL); one job, rep3-deepswe-pi-cascade3-lfq4kxl-fix, read as part of attempt 3 only (runs.deepswe_runs).
DS_FIX_0102 = {"rep3c3-deepswe-pi-fix": ("rep3cov3-deepswe-pi", "cascade3-lfq4kxl")}
DS_FIX_0102_TASKS = {"rep3c3-deepswe-pi-fix": ("expr-try-catch-errors", "kombu-single-active-consumer-priority",
                                               "kombu-virtual-queue-dead-lettering", "pebble-durability-wait-apis")}
assert all(t in DS_FIX_0101B_CPUXL for v in DS_FIX_0102_TASKS.values() for t in v)
for _s, (_base, _row) in DS_FIX_0102.items():
    _env = " ".join(t for t in SUITES[_base]["env"].split() if not t.startswith("HF_JOBS_TASK_FLAVORS="))
    _cfg = {k: v for k, v in SUITES[_base].items() if k != "job_prefix"}
    SUITES[_s] = dict(_cfg, fix=True, fix_prefix=SUITES[_base].get("job_prefix", _base), row_tasks=False, max_part=53,
                      priority=True, rows=[r for r in SUITES[_base]["rows"] if r[0] == _row],
                      env=_env + " HF_JOBS_TASK_FLAVORS=" + ",".join(f"{t}=cpu-xl" for t in DS_FIX_0101B_CPUXL))
TB21_FIX_0101 = {"rep3gsq-tb21-pi-fix": ("rep3-tb21-pi", 3, ("muse15ac-gsqiq2xxss",))}
TB21_FIX_0101_TASKS = ("db-wal-recovery", "feal-differential-cryptanalysis", "gpt2-codegolf", "regex-chess")
TB21_FIX_0101_CPUXL = ("gpt2-codegolf", "regex-chess")
for _s, (_base, _a, _rows) in TB21_FIX_0101.items():
    _env = " ".join(t for t in SUITES[_base]["env"].split() if not t.startswith("HF_JOBS_TASK_FLAVORS="))
    SUITES[_s] = dict(SUITES[_base], fix=True, fix_prefix=f"rep{_a}-tb21-pi", priority=True,
                      rows=[r for r in SUITES[_base]["rows"] if r[0] in _rows],
                      env=_env + " HF_JOBS_TASK_FLAVORS=" + ",".join(f"{t}=cpu-xl" for t in TB21_FIX_0101_CPUXL))
# Qwen4 (API, xhigh) attempts 2-3 and its TB 4.1 attempt-3 fix: launched by hand (gpu_queue.launch), never submitted.
COV3_API = "api-qwen4-xhigh2"
for _a in (2, 3):
    SUITES[f"rep{_a}apiq4-deepswe-pi"] = dict(SUITES["effort-qwen4-deepswe-pi"], job_prefix=f"rep{_a}-deepswe-pi",
                                              rows=[r for r in SUITES["effort-qwen4-deepswe-pi"]["rows"] if r[0] == COV3_API])
    SUITES[f"rep{_a}apiq4-tb21-pi"] = dict(SUITES["effort-qwen4-tb21-pi"], job_prefix=f"rep{_a}-tb21-pi",
                                           rows=[r for r in SUITES["effort-qwen4-tb21-pi"]["rows"] if r[0] == COV3_API])
SUITES["apiq4-tb41-pi-fix"] = dict(SUITES["rep3apitop-tb41-pi"], fix=True, fix_prefix="rep3-tb41-pi", priority=False,
                                   rows=[r for r in SUITES["rep3apitop-tb41-pi"]["rows"] if r[0] == COV3_API])
# Its TB 4.1 attempt 2 (rep2-tb41-pi-api-qwen4-xhigh2) has 47 of 50 scored: short under PR #387's rule; fix of the 3 tasks
# (job rep2-tb41-pi-api-qwen4-xhigh2-fix), within the Qwen4 repeats' approved cap.
SUITES["apiq4-tb41-pi-fix2"] = dict(SUITES["rep2apitop-tb41-pi"], fix=True, fix_prefix="rep2-tb41-pi", priority=False,
                                    rows=[r for r in SUITES["rep2apitop-tb41-pi"]["rows"] if r[0] == COV3_API])
COV3_API_SUITES = ("rep2apiq4-deepswe-pi", "rep3apiq4-deepswe-pi", "rep2apiq4-tb21-pi", "rep3apiq4-tb21-pi", "apiq4-tb41-pi-fix",
                   "apiq4-tb41-pi-fix2")
# Inkling 2 Mini (API, provider default effort) TB 4.1 attempt 3 (paid; user 2027-01-01 ~12:15 UTC: "run Inkling attempt 3
# only"; projected ~$29-51 from attempts 1-2, spend cap $60). Job rep3-tb41-pi-api-inkling, read as attempt 3 by
# scripts/build_tb_json.py (runs.BOARDS["tb41"]["repeats"]) after tb41-pv-api-inkling and tb41-pv2-api-inkling. Same spec as
# those two (tb41-pv row: primeintellect, no REASONING_EFFORT, 16 requests; 50-task subset, Pi, JOB_TIMEOUT 24h). CPU job
# launched by hand (cpu-basic orchestrator), never in any controller's submission, as COV3_API_SUITES.
SUITES["rep3apiink-tb41-pi"] = dict(SUITES["tb41-pv"], priority=False, job_prefix="rep3-tb41-pi",
                                    rows=[r for r in SUITES["tb41-pv"]["rows"] if r[0] == "api-inkling"])
# TB 4.1 output-cap reruns (user 2027-01-01 ~16:15 UTC: "I would only do capped-run reruns on Terminal-Bench 4.1 (skip GLM-5.4),
# no need to do it for DeepSWE and Terminal-Bench 2.1"). Trials of the 32k runs whose session ended on a length-cut reply (Pi's
# stopReason "length" at the 32,768 cap; for runs without an archive, a final reply of >= 40k characters with no tool call) rerun
# once at 131,072 (PI_MAX_TOKENS, the tb41-pi env), for the (attempt, task) the board counts, with the row's serving for that
# attempt: DeepSeek-V4.1-Flash API max (21), Qwen4 UD3.5 IQ2_XS (21), DeepSeek-V4.1-Flash UD-IQ1_S high (6: its other 10 capped
# traces are 4 earlier-segment duplicates of the same tasks and 6 in attempt 2, tb41-pv2-dsf-iq1s, 30 of 50 scored, which the
# board does not count) and GSQ-RCO IQ1_M high (14). Jobs capfix-tb41-a<n>-<row>-fix[-<k>], read by scripts/build_tb_json.py
# last in attempt <n>: a task the rerun grades REPLACES that attempt's capped trial; an ungraded rerun leaves the original 0.
# Local rows (capfix-tb41-a<n>): TB 4.1 stage (rules.QUEUE_ORDER "tb41"), not priority, as the tb41-res fix suites, <= 12 tasks
# per job. The API row (capfix-tb41-api-a<n>, jobs named like the local ones): cpu-basic orchestrators launched by hand, never in
# any controller's submission (as COV3_API_SUITES); paid, $40 cap. FIX_TASKS = {row: CAPFIX_TB41_TASKS[attempt][row]}.
CAPFIX_TB41_TASKS = {
    1: {"api-dsf-max": ("cad-model", "freecad-platform-drawing", "layout-config-recreation", "photonic-waveguide-routing",
                        "production-planning", "retro-console-soc", "session-window-debug", "vllm-deepseek-streaming"),
        "qwen4ud35-iq2xs": ("coq-block-bound", "foodstuff-beta-activity", "freecad-spring-clip", "html-js-filter",
                            "interleaved-vigenere", "ks-solver-cpp", "music-harmony", "ontology-kg-querying",
                            "photonic-waveguide-routing", "pretrain-shard-corruption", "production-planning",
                            "protein-autointerp-disulfide", "rs-archive-clone", "satb-audio-transcription", "session-window-debug",
                            "shadow-relay", "sound-change-cascade", "takens-embedding-lean", "uefi-bootkit", "vf2-speedup-networkx",
                            "wal-recovery-ordering"),
        "dsf-iq1s": ("ks-solver-cpp", "music-harmony", "photonic-waveguide-routing", "protein-autointerp-disulfide",
                     "retro-console-soc", "session-window-debug"),
        "dsfgsq-iq1m": ("ks-solver-cpp", "photonic-waveguide-routing", "production-planning", "session-window-debug")},
    2: {"api-dsf-max": ("cad-model", "ks-solver-cpp", "music-harmony", "photonic-waveguide-routing", "pretrain-shard-corruption",
                        "retro-console-soc", "sglang-qwen-burst"),
        "dsfgsq-iq1m": ("ks-solver-cpp", "layout-config-recreation", "music-harmony", "photonic-waveguide-routing",
                        "retro-console-soc", "session-window-debug")},
    3: {"api-dsf-max": ("cad-model", "freecad-platform-drawing", "interleaved-vigenere", "layout-config-recreation", "music-harmony",
                        "photonic-waveguide-routing"),
        "dsfgsq-iq1m": ("music-harmony", "photonic-waveguide-routing", "production-planning", "protein-autointerp-disulfide")}}
CAPFIX_TB41_DATE = "2027-01-01"
# Where each (attempt, row) took its serving: the suite of that attempt's job (attempt 1 of the local rows: ud35-tb41-pi, tb41-pv,
# gap-tb41-pi; attempts 2-3 of dsfgsq-iq1m: rep{2,3}b-tb41-pi; the API row: apitop-tb41-pi, rep{2,3}apitop-tb41-pi).
_CAPFIX_SRC = {1: {"qwen4ud35-iq2xs": "ud35-tb41-pi", "dsf-iq1s": "tb41-pv", "dsfgsq-iq1m": "gap-tb41-pi",
                   "api-dsf-max": "apitop-tb41-pi"},
               2: {"dsfgsq-iq1m": "rep2b-tb41-pi", "api-dsf-max": "rep2apitop-tb41-pi"},
               3: {"dsfgsq-iq1m": "rep3b-tb41-pi", "api-dsf-max": "rep3apitop-tb41-pi"}}
CAPFIX_TB41_LOCAL = tuple(f"capfix-tb41-a{_a}" for _a in CAPFIX_TB41_TASKS)
CAPFIX_TB41_API = tuple(f"capfix-tb41-api-a{_a}" for _a in CAPFIX_TB41_TASKS)


def _capfix_row(attempt: int, row: str) -> tuple:
    return next(r for r in SUITES[_CAPFIX_SRC[attempt][row]]["rows"] if r[0] == row)


for _a in CAPFIX_TB41_TASKS:
    _local = [k for k in CAPFIX_TB41_TASKS[_a] if not k.startswith("api-")]
    _base = {k: v for k, v in SUITES[_CAPFIX_SRC[_a][_local[0]]].items() if k != "job_prefix"}
    SUITES[f"capfix-tb41-a{_a}"] = dict(_base, fix=True, fix_prefix=f"capfix-tb41-a{_a}", priority=False, max_part=12,
                                        rows=[_capfix_row(_a, k) for k in _local])
    _base = {k: v for k, v in SUITES[_CAPFIX_SRC[_a]["api-dsf-max"]].items() if k != "job_prefix"}
    SUITES[f"capfix-tb41-api-a{_a}"] = dict(_base, fix=True, fix_prefix=f"capfix-tb41-a{_a}", priority=False, max_part=12,
                                            rows=[_capfix_row(_a, "api-dsf-max")])
# Pruned to the index's useful rows (user, 2026-12-28 ~13:10: "I'm also wondering, we probably don't need to include every single
# quant, we can throw away low performing ones/not close to Pareto frontier from it"; ~13:15: "You can drop GigaChat4 and
# Neutrino-2. I hope also Nambeige is included"). Rule (live index.json @ 12:09): a ranked local row stays in the coverage push
# if (a) it is in the index top 30, (b) it is within 5 index points of the page's index-vs-minimum-memory frontier (VRAM or
# unified, local runs only), (c) it is the best row of its model (results.json family), (d) it is within 5 points of the
# index-vs-time or index-vs-cost frontier, or (e) the user asked for it (Puli 1.5, Hy4.1 Uncensored); GigaChat4 and Neutrino-2
# are dropped by the user. The same rows drop at 3 and at 5 points. Every dropped row's PENDING specs of the push (AutomationBench
# attempts 1-3 and top-effort reruns, the effort reruns, TB 4.1 gaps) are off; jobs already running finish; fix suites and
# published scores are untouched. GigaChat4 and Neutrino-2 had nothing pending. To reverse: empty PRUNED_1228_ROWS, rebuild, swap.
# 2026-12-29 ~20:40 (user: "go with your 8-bit suggestion", to: "v0.3: swap ThinkingCap FP8 for ThinkingCap NVFP4 and re-queue
# NVFP4's AutomationBench repeats"): tcap-nvfp4-xhigh (pruned here on 12-28) is back in: it takes tcap-fp8-xhigh's place in
# index v0.3 (live v0.2: FP8 61.70 [54.8, 68.4], NVFP4 61.60 [55.8, 67.4]). Its pending AutomationBench attempts 2 and 3
# (ab-pi-rep2/rep3, one RTX PRO 6000 each) are on again (STOP_1229 below emptied).
PRUNED_1228_ROWS = ("q38fn-q2", "dsfgsq-iq1s", "quasar-q8", "qwen4-q8", "qwen4-exl3", "gsq-iq3xxs", "gsq-q3kxl",
                    "quasar-q4xl", "gsq-iq3s", "quasar-q4km", "ablit-q4", "qwen4-q4", "gsq-q4ks", "qwen4ora-2p6", "qwen4-exl3-16gb",
                    "qwen4-q2", "gsq-q3k", "gsq-q2kxl", "tcap-q4km", "quasar-iq3s", "tcap-q8", "q38fn-iq1", "swift-q4", "quasar-iq2s",
                    "gsq-iq2s", "gsq-q3kxxs", "sa27-q8", "quasar-q2kxl", "inkling-q8", "sa27-q4km", "qwen4-iq1", "inkling-q2",
                    "inkling-iq1", "quasar-iq1s", "flint-q8", "flint-q2", "nanb43-q8", "flint-iq1m", "nanb43-q4km", "neutrino2",
                    "muse15ac-iq2xxs", "lfm3-bf16", "giga4-q8", "giga4-q4km")  # live index order; then GigaChat4 (unranked)
_PR_Q4 = ("ablit-q4", "gsq-iq2s", "gsq-iq3s", "gsq-iq3xxs", "gsq-q2kxl", "gsq-q3k", "gsq-q3kxl", "gsq-q3kxxs", "gsq-q4ks", "quasar-iq1s",
          "quasar-iq2s", "quasar-iq3s", "quasar-q2kxl", "quasar-q4km", "quasar-q4xl", "qwen4-exl3-16gb", "qwen4-exl3", "qwen4-iq1",
          "qwen4-q2", "qwen4-q4", "qwen4-q8", "qwen4ora-2p6", "swift-q4", "tcap-q4km", "tcap-q8")
_PR_AB = (*(f"{k}-xhigh" for k in (*_PR_Q4, "quasar-q8", "inkling-iq1", "inkling-q2", "inkling-q8")), "dsfgsq-iq1s-max",
          "flint-iq1m", "flint-q2", "flint-q8", "lfm3-bf16", "muse15ac-iq2xxs", "nanb43-q4km", "nanb43-q8", "q38fn-iq1", "q38fn-q2")
# Pending at the prune (queue snapshot 2026-12-28 ~12:50); keys that were running or done are left out, so they finish as they are.
_PR_PENDING = {
    "ab-pi-eff": [f"{k}-xhigh" for k in ("ablit-q4", "gsq-iq3s", "gsq-iq3xxs", "gsq-q2kxl", "quasar-q4km", "quasar-q4xl", "quasar-q8",
                                          "qwen4-q2", "qwen4-q4", "qwen4-q8")] + ["dsfgsq-iq1s-max"],
    "ab-pi-rep2": list(_PR_AB), "ab-pi-rep3": list(_PR_AB),
    "ab-pi-rest": [f"{k}-xhigh" for k in ("gsq-q3k", "gsq-q3kxl", "gsq-q3kxxs", "gsq-q4ks", "qwen4-exl3-16gb", "qwen4-exl3",
                                           "qwen4ora-2p6")] + ["muse15ac-iq2xxs", "nanb43-q4km"],
    "effort-dsf-deepswe-pi": [f"dsfgsq-iq1s-max-{i}" for i in range(1, 5)], "effort-dsf-tb21-pi": ["dsfgsq-iq1s-max"],
    "effort-inkling-deepswe-pi": [f"{k}-xhigh-{i}" for k in ("inkling-iq1", "inkling-q2", "inkling-q8") for i in range(1, 5)],
    "effort-inkling-tb21-pi": [f"{k}-xhigh" for k in ("inkling-iq1", "inkling-q2", "inkling-q8")],
    "effort-qwen4-deepswe-pi": [f"{k}-xhigh-{i}" for k in _PR_Q4 for i in range(1, 5)],
    "effort-qwen4-tb21-pi": [f"{k}-xhigh" for k in ("gsq-q3k", "gsq-q3kxl", "gsq-q3kxxs", "gsq-q4ks", "qwen4-exl3-16gb", "qwen4-exl3",
                                                     "qwen4ora-2p6")],
    "gap3-tb41-pi": ["qwen4ora-2p6-xhigh"], "gapnanb-tb41-pi": ["nanb43-q8", "nanb43-q4km"]}
PRUNED_1228 = tuple(f"{s}__{k}" for s, ks in _PR_PENDING.items() for k in ks if PRUNED_1228_ROWS)
# Tied quants (user, 2026-12-28 ~14:40: "yes, apply the tied-quant rule"). Within a base model, when a smaller quant (less
# minimum memory: VRAM, unified for MLX-only rows) is statistically tied with or better than a larger one, only the smaller one
# gets new work. Test: paired bootstrap 95% CI of the index difference larger - smaller over the tasks both graded (each task
# averaged over the attempts each row has), live index.json @ 2026-12-28 13:00 and the traces as of ~14:45; the larger row is
# dominated when the CI includes 0 or lies below it, compared at the same reasoning effort (two high rows awaiting their
# top-effort rerun: a provisional comparison; a top-effort row against a high one: undecided, nothing dropped). Never dropped:
# the best row of its model (the 2026-12-28 rule (c)), the user-requested rows (Puli 1.5, Hy4.1 Uncensored, Nanbeige bf16v),
# rows on the memory frontier. Dominated rows get no effort rerun, no repeat, no AutomationBench of any attempt and no TB 4.1:
# their PENDING specs below are off; running jobs finish; fix suites and published scores are untouched. Pairs, differences
# and CIs: scratchpad tiedquant_1228.csv (PLAN.md 2026-12-28 ~15:00). To reverse: empty TIED_1228_ROWS, rebuild, swap.
# A row counts as dominated only by a smaller row that is itself KEPT (fixed point over the kept set). Correction 2026-12-28
# ~15:40: nemogsq-iq3s was dropped for a tie with nemogsq-iq3xxs, itself dropped; against the kept nemogsq-iq2xxs it is
# better (+4.43, 95% CI [0.59, 8.37]), so it is kept and its pending work is back on (20 tied rows).
# Lab diversity (user, 2026-12-28 ~16:05: "But if they are tied, just choose some. Diversity is nice so all labs can share and
# compare their results"; ~16:10: "18 is too much, just ensure we get the reduced queue of models + diversity"; ~16:15: "Hmm
# Unsloth told me their quant is lossless version of the MXFP4 of Mistral so probably no need to queue it. Also let's skip
# Magnitudes one"). Every quantizer counts as a lab. The kept set is the reduced set above plus one quant for a lab left with
# no kept quant of a base model: only Meta's official Muse NVFP4 (vLLM) comes back (muse15meta-nvfp4, the only Meta quant).
# Mistral's MXFP4 (nemo-mxfp4) stays tied (Unsloth's UD-Q4_K_XL is its lossless version); Magnitude gets nothing (SKIP_1228
# below). nemogsq-iq3s goes back off (ISTA-DASLab is represented on NemoChonk by nemogsq-iq2xxs): its 16 pending specs of the
# correction are off again; its two running effort-rerun jobs (TB 2.1, DeepSWE part 1) finish.
# 2026-12-28 ~17:25: those two jobs were cancelled (with DeepSWE parts 2-4 off its top-effort twin could never be completed), so
# their two specs are off too (the controller retries a cancelled job with tries left): every nemogsq-iq3s effort spec is off.
# 8-bit policy (user, 2026-12-29 ~20:40: "go with your 8-bit suggestion", to: "Policy: no new 8-bit quants from here on. v0.3:
# swap ThinkingCap FP8 for ThinkingCap NVFP4 and re-queue NVFP4's AutomationBench repeats. Drop LFM3 Q8_0. Keep Qwen4 Swift
# FP8, Qwen4 pi-adapted Q8_0 and Sabi-Noema Q8_0 for now, since they're those fine-tunes' only rows. Existing 8-bit scores stay
# on the v0.2 board"). No 8-bit quant (Q8_* / FP8 / INT8) of a local model scored meaningfully above its 4-bit-or-lower sibling
# (ThinkingCap FP8 xhigh 61.70 vs NVFP4 61.60 on v0.2; LFM3 Q8_0 10.17 vs QAD-Q4_0 8.93 in the v0.3 preview).
# - NO_NEW_8BIT: no new 8-bit local row is added or queued. EIGHTBIT_ROWS_1229 are the 8-bit rows of models.yaml at the
#   decision (API rows are not quants and are exempt); tests/test_8bit_policy.py fails, and verify 2.4 WARNs, on any other.
# - EIGHTBIT_1229_ROWS: the two 8-bit rows that leave index v0.3 (TIED_1228_ROWS + TIED_REASON below); their v0.2 rows stay.
NO_NEW_8BIT = True
EIGHTBIT_ROWS_1229 = frozenset((
    "tcap-q8", "tcap-fp8", "tcap-fp8-xhigh", "quasar-q8", "qwen4-q8", "swift-fp8", "inkling-q8", "sa27-q8", "flint-q8",
    "qwen4-piad-q8", "muse15-q8", "nemo-q8", "nemo-q8-tpl", "nemo-q8-gt", "nemo-q8-max", "muse15ac-q8", "lfm3-q80", "giga4-q8",
    "nanb43-q8", "q8-xhigh-262k", "q8-xhigh-1m", "sabi15-q8-128k", "sabi15-q8", "nemo-q8-gt-max", "quasar-q8-xhigh",
    "qwen4-q8-xhigh", "swift-fp8-xhigh", "tcap-q8-xhigh", "qwen4-piad-q8-xhigh", "inkling-q8-xhigh"))
EIGHTBIT_1229_ROWS = ("tcap-fp8-xhigh", "lfm3-q80")
_8BIT_RE = re.compile(r"(?i)(?<![a-z0-9])(q8|fp8|int8|w8a8|8-?bit|8\.0bpw)(?![0-9])")


def is_8bit(key: str, env: dict) -> bool:
    """A local row served from an 8-bit quant: GGUF Q8_* (incl. UD-Q8_K_XL), FP8 / INT8 / W8A8 / 8-bit / 8.0bpw checkpoints."""
    if key.startswith("api-"):
        return False
    return bool(_8BIT_RE.search(" ".join(str(env.get(k, "")) for k in (
        "GGUF_QUANT", "VLLM_MODEL", "EXL3_MODEL", "FERMION_MODEL", "MODEL_ID"))))


def new_8bit_rows(m: dict) -> list[str]:
    """models.yaml rows that break NO_NEW_8BIT: 8-bit local rows not in EIGHTBIT_ROWS_1229."""
    return sorted(k for k, v in m.items() if is_8bit(k, v.get("env", {})) and k not in EIGHTBIT_ROWS_1229) if NO_NEW_8BIT else []


# Keep rule (user 2026-12-30 ~13:55: "Yes, keep Q4_K_XL and drop MXFP4" for NemoChonk; ~14:00: "If there are any other such
# quants currently kept that can be dropped, let's do it. Update the rules of what to keep vs what to hide based on this"; ~14:52:
# "Yes you can apply them"). harbor_hf/keep_rule.py states the rule and computes its candidates (docs/LEADERBOARD_RULES.md, section 4); it never
# drops a row by itself. This first batch was computed on the private v0.3 preview of 2026-12-30 ~13:42 (paired task bootstrap
# over DeepSWE, TB 2.1 and AutomationBench, 95% interval of the larger row minus the smaller one, index points). Rows that are
# not quants (fine-tunes) are dropped by the fine-tune clause: no better than a smaller kept quant of their base model. Kept as
# exceptions although flagged: dsf-q2kxl-max (launch condition b), muse15meta-nvfp4 and the three qwen4ud35 rows (user-requested),
# hy41acu-adq5q4 and puli15 (user-requested). muse15ac-gsqiq2xxss stays as the smallest Muse Uncensored quant (memory frontier).
# Their pending specs are off (KEEP_1230 below); nothing of them was running, so nothing was cancelled. Their twins at a lower
# effort are hidden with them (build_leaderboard.hidden: effort twins).
KEEP_1230_ROWS = ("nemo-mxfp4-max", "muse15-q5km", "muse15gsq-iq2xs", "qwen4-piad-q8", "muse15ac-iq2xxsrm", "swift-fp8-xhigh",
                  "tcap-nvfp4-xhigh")
_K30 = "user 2026-12-30 ~14:52: dropped from v0.3"
_FT30 = f"{_K30}, a fine-tune no better than its base model"
# The numbers behind each drop (smaller row, sizes, paired difference and interval) are not written here: the boards read them
# from scripts/build_leaderboard/keep_evidence.json, written by `python -m harbor_hf.keep_rule ... --evidence-out`.
KEEP_1230_REASON = {k: (f"{_FT30} (keep rule)" if k in ("qwen4-piad-q8", "muse15ac-iq2xxsrm", "swift-fp8-xhigh", "tcap-nvfp4-xhigh")
                        else f"{_K30}, tied with or worse than a smaller kept quant of the same model (keep rule)")
                    for k in KEEP_1230_ROWS}
KEEP_1230_REASON["nemo-mxfp4-max"] = KEEP_1230_REASON["nemo-mxfp4-max"].replace("~14:52", "~13:55")
# User 2026-12-31 ~08:20, at the v0.3 launch: "Hide the old Ora row and drop NemoChonk Q4". Like the keep rule's drops
# (KEEP_1230_ROWS): left out of v0.3, filter-hidden on every board with hidden_vs evidence (keep_evidence.json), published
# scores kept behind "Show hidden quants". Pending specs off through the stop list ("row <key>", ACK by controller 6b35e881,
# 2026-12-31 ~08:25); running jobs left to finish. Evidence (paired task bootstrap over DeepSWE, TB 2.1 and AutomationBench,
# 95% interval, hidden row minus kept row; keep_evidence.json, from the v0.3 build of 2026-12-31 ~08:30, AB rev 87c8950c):
# - muse15ora-2p5 (old Ora 2.5bpw file, pinned 58f7004c, no longer downloadable): muse15ora-2p5v2 replaces it, same 8.88 GB,
#   index -1.1 [-4.1, +1.9] (06:38 preview: v2 minus old +0.15 [-3.27, +3.47]). keep_rule.evidence finds no smaller row for
#   it (same size, v2 counts as the larger), so this entry is keep_rule.paired(old, v2) in the evidence format.
# - nemo-q4-gt-max (NemoChonk UD-Q4_K_XL, gt, max, 53.4 GB): nemogsq-iq2xxs-max (GSQ-RCO IQ2_XXS, max, 28.1 GB) is kept,
#   index +2.3 [-0.5, +5.1] (keep_rule --evidence-out --drop).
DROP_1231_ROWS = ("muse15ora-2p5", "nemo-q4-gt-max")
_U31 = "user 2026-12-31 ~08:20: dropped from v0.3"
DROP_1231_REASON = {"muse15ora-2p5": f"{_U31}, replaced by its newer file (muse15ora-2p5v2, same size; this file is no longer downloadable)",
                    "nemo-q4-gt-max": f"{_U31}, tied with the smaller nemogsq-iq2xxs-max (keep rule)"}
TIED_1228_ROWS = ("dsf-iq2xxs", "dsfgsq-iq2xxs", "nemo-mxfp4", "nemo-q8-gt", "muse15-q8", "nemogsq-iq3s", "nemogsq-iq2xs",
                  "nemogsq-iq3xxs", "muse15ora-3p1", "muse15ac-q8", "muse15ac-q4km", "muse15-q4",
                  "muse15gsq-iq3xxs", "nemogsq-iq2s", "muse15mag-iq3xxs", "muse15gsq-iq2s", "muse15ac-iq3srco", "muse15ac-iq3xxs",
                  "lfm3-nvfp4", "lfm3-q4km",  # live index order (nemo-mxfp4: ranked as its -max twin)
                  "muse15-q5kxl",  # user 2026-12-29 ~17:20: dropped from v0.3, tied with muse15-q5km
                  "nemo-q8-gt-max",  # user 2026-12-29 ~19:45: dropped from v0.3, tied with nemo-mxfp4-max
                  "muse15-nvfp4",  # user 2026-12-29 ~21:45: dropped from v0.3, duplicates Meta's NVFP4 (muse15meta-nvfp4)
                  *EIGHTBIT_1229_ROWS,  # user 2026-12-29 ~20:40: 8-bit rows replaced by a 4-bit sibling in v0.3
                  *KEEP_1230_ROWS,  # user 2026-12-30 ~13:55 / ~14:52: the keep rule's first batch (harbor_hf/keep_rule.py)
                  *DROP_1231_ROWS)  # user 2026-12-31 ~08:20: old Ora 2.5bpw and NemoChonk Q4 max, at the v0.3 launch
# tcap-fp8-xhigh / lfm3-q80 (EIGHTBIT_1229_ROWS, above TIED_1228_ROWS) are not tied by the test: they leave v0.3 by the
# 8-bit policy, each with its own reason. All their specs had finished at the decision (AutomationBench 3 x 300/300, DeepSWE +
# TB 2.1 attempt 1, TB 4.1), so no key of theirs is in _TD_PENDING; listing them here keeps any later spec of theirs off
# (verify 2.2 FAILs a pending one) and the auto-rerun skip list covers them.
# A tied row's own "left out" reason in index v0.3 (build_index_json.v03_off_rows), where it differs from the 2026-12-28 rule.
# muse15-q5kxl (user 2026-12-29 ~17:20, "Yeah we can drop it"): tied with the smaller muse15-q5km (Dec-28 paired diff +0.31,
# 95% CI -2.89..3.49), no longer Muse's best row nor on the frontier; Muse's best row is now muse15-q5km.
# nemo-q8-gt-max (user 2026-12-29 ~19:45, "drop NemoChonk Q8 max"): tied with the smaller nemo-mxfp4-max (+0.15, 95% CI
# -5.0..5.5). Its base nemo-q8-gt was already tied; the -max twin is listed itself because v0.3 ranks it under its own key.
# muse15-nvfp4 (user 2026-12-29 ~21:45, "I would also drop one the Muse NVFP4 duplicates (Unsloth one is a lossless
# version)"): Unsloth's NVFP4 GGUF (llama.cpp) is a lossless conversion of Meta's official NVFP4 checkpoint, so it duplicates
# muse15meta-nvfp4 (vLLM), which stays as Muse's NVFP4 row. Not a statistical tie: a duplicate, so its own reason below.
TIED_REASON = {"muse15-q5kxl": "user 2026-12-29 ~17:20: dropped from v0.3, tied with muse15-q5km",
               "nemo-q8-gt-max": "user 2026-12-29 ~19:45: dropped from v0.3, tied with nemo-mxfp4-max",
               "muse15-nvfp4": "user 2026-12-29 ~21:45: dropped from v0.3, duplicates Meta's official NVFP4 (muse15meta-nvfp4, kept)",
               "tcap-fp8-xhigh": "user 2026-12-29 ~20:40: 8-bit not better than 4-bit; replaced by NVFP4 in v0.3",
               "lfm3-q80": "user 2026-12-29 ~20:40: 8-bit not better than 4-bit; QAD-Q4_0 kept", **KEEP_1230_REASON, **DROP_1231_REASON}
# Pending at the rule (controller 6b326756, queue snapshot 2026-12-28 ~14:50); running or finished keys are left out.
# nemogsq-iq3s's keys (16) added back 2026-12-28 ~16:20 from controller 6b3282f3 (pending there); muse15meta-nvfp4's 3 removed.
# nemogsq-iq3s's two effort-rerun keys (TB 2.1, DeepSWE part 1) added 2026-12-28 ~17:30, after their jobs were cancelled.
_TD_PENDING = {
    "ab-pi-eff": ["dsfgsq-iq2xxs-max", "dsf-iq2xxs-max"],
    "effort-dsf-tb21-pi": ["dsfgsq-iq2xxs-max"],
    "effort-dsf-deepswe-pi": ["dsfgsq-iq2xxs-max-1", "dsfgsq-iq2xxs-max-2", "dsfgsq-iq2xxs-max-3", "dsfgsq-iq2xxs-max-4",
        "dsf-iq2xxs-max-1", "dsf-iq2xxs-max-2", "dsf-iq2xxs-max-3", "dsf-iq2xxs-max-4"],
    "effort-nemo-tb21-pi": ["nemogsq-iq2xs-max", "nemogsq-iq3xxs-max", "nemogsq-iq2s-max", "nemogsq-iq3s-max"],
    "effort-nemo-deepswe-pi": ["nemogsq-iq2xs-max-1", "nemogsq-iq2xs-max-2", "nemogsq-iq2xs-max-3", "nemogsq-iq2xs-max-4",
        "nemogsq-iq3xxs-max-1", "nemogsq-iq3xxs-max-2", "nemogsq-iq3xxs-max-3", "nemogsq-iq3xxs-max-4", "nemogsq-iq2s-max-1",
        "nemogsq-iq2s-max-2", "nemogsq-iq2s-max-3", "nemogsq-iq2s-max-4", "nemogsq-iq3s-max-1", "nemogsq-iq3s-max-2",
        "nemogsq-iq3s-max-3", "nemogsq-iq3s-max-4"],
    "rep3-tb21-pi": ["nemogsq-iq2xs", "muse15ora-3p1", "nemogsq-iq3xxs", "nemogsq-iq2s", "nemogsq-iq3s"],
    "rep2top-tb21-pi": ["nemo-q8-gt-max", "dsfgsq-iq2xxs-max", "nemo-mxfp4-max", "nemogsq-iq2xs-max", "dsf-iq2xxs-max",
        "nemogsq-iq3xxs-max", "nemogsq-iq2s-max", "nemogsq-iq3s-max"],
    "rep2top-deepswe-pi": ["nemo-q8-gt-max-1", "nemo-q8-gt-max-2", "nemo-q8-gt-max-3", "nemo-q8-gt-max-4",
        "dsfgsq-iq2xxs-max-1", "dsfgsq-iq2xxs-max-2", "dsfgsq-iq2xxs-max-3", "dsfgsq-iq2xxs-max-4", "nemo-mxfp4-max-1",
        "nemo-mxfp4-max-2", "nemo-mxfp4-max-3", "nemo-mxfp4-max-4", "nemogsq-iq2xs-max-1", "nemogsq-iq2xs-max-2",
        "nemogsq-iq2xs-max-3", "nemogsq-iq2xs-max-4", "dsf-iq2xxs-max-1", "dsf-iq2xxs-max-2", "dsf-iq2xxs-max-3",
        "dsf-iq2xxs-max-4", "nemogsq-iq3xxs-max-1", "nemogsq-iq3xxs-max-2", "nemogsq-iq3xxs-max-3", "nemogsq-iq3xxs-max-4",
        "nemogsq-iq2s-max-1", "nemogsq-iq2s-max-2", "nemogsq-iq2s-max-3", "nemogsq-iq2s-max-4", "nemogsq-iq3s-max-1",
        "nemogsq-iq3s-max-2", "nemogsq-iq3s-max-3", "nemogsq-iq3s-max-4"],
    "rep3top-tb21-pi": ["nemo-q8-gt-max", "dsfgsq-iq2xxs-max", "nemo-mxfp4-max", "nemogsq-iq2xs-max", "dsf-iq2xxs-max",
        "nemogsq-iq3xxs-max", "nemogsq-iq2s-max", "nemogsq-iq3s-max"],
    "rep3top-deepswe-pi": ["nemo-q8-gt-max-1", "nemo-q8-gt-max-2", "nemo-q8-gt-max-3", "nemo-q8-gt-max-4",
        "dsfgsq-iq2xxs-max-1", "dsfgsq-iq2xxs-max-2", "dsfgsq-iq2xxs-max-3", "dsfgsq-iq2xxs-max-4", "nemo-mxfp4-max-1",
        "nemo-mxfp4-max-2", "nemo-mxfp4-max-3", "nemo-mxfp4-max-4", "nemogsq-iq2xs-max-1", "nemogsq-iq2xs-max-2",
        "nemogsq-iq2xs-max-3", "nemogsq-iq2xs-max-4", "dsf-iq2xxs-max-1", "dsf-iq2xxs-max-2", "dsf-iq2xxs-max-3",
        "dsf-iq2xxs-max-4", "nemogsq-iq3xxs-max-1", "nemogsq-iq3xxs-max-2", "nemogsq-iq3xxs-max-3", "nemogsq-iq3xxs-max-4",
        "nemogsq-iq2s-max-1", "nemogsq-iq2s-max-2", "nemogsq-iq2s-max-3", "nemogsq-iq2s-max-4", "nemogsq-iq3s-max-1",
        "nemogsq-iq3s-max-2", "nemogsq-iq3s-max-3", "nemogsq-iq3s-max-4"],
    "ab-pi-rep2": ["nemo-q8-gt-max", "dsfgsq-iq2xxs-max", "nemo-mxfp4-max", "nemogsq-iq2xs-max", "muse15ora-3p1",
        "muse15gsq-iq3xxs", "muse15gsq-iq2s", "lfm3-q4km", "lfm3-nvfp4", "muse15-q8", "muse15-q4", "dsf-iq2xxs-max",
        "muse15mag-iq3xxs", "muse15ac-q4km", "muse15ac-iq3srco", "muse15ac-q8", "muse15ac-iq3xxs", "nemogsq-iq3xxs-max",
        "nemogsq-iq2s-max", "nemogsq-iq3s-max"],
    "ab-pi-rep3": ["nemo-q8-gt-max", "dsfgsq-iq2xxs-max", "nemo-mxfp4-max", "nemogsq-iq2xs-max", "muse15ora-3p1",
        "muse15gsq-iq3xxs", "muse15gsq-iq2s", "lfm3-q4km", "lfm3-nvfp4", "muse15-q8", "muse15-q4", "dsf-iq2xxs-max",
        "muse15mag-iq3xxs", "muse15ac-q4km", "muse15ac-iq3srco", "muse15ac-q8", "muse15ac-iq3xxs", "nemogsq-iq3xxs-max",
        "nemogsq-iq2s-max", "nemogsq-iq3s-max"],
    "rep3-tb41-pi": ["muse15gsq-iq3xxs", "muse15ac-q4km", "muse15ac-iq3srco", "muse15ac-q8", "muse15-q5kxl"],
}
# muse15-q5kxl (2026-12-29 ~17:20, controller 6b33dc14): ab-pi-rep3 and rep3-tb41-pi were pending, ab-pi-rep2's running job
# (6b33bf62) was cancelled (the controller would retry it), so all three are off; folds stop-list entry "row muse15-q5kxl".
_TD_PENDING["ab-pi-rep2"].append("muse15-q5kxl")
_TD_PENDING["ab-pi-rep3"].append("muse15-q5kxl")
# muse15-nvfp4 (2026-12-29 ~21:45, controller 6b341e43): rep3-tb41-pi was pending, ab-pi-rep3's running job (6b33fad3) was
# cancelled (the controller would retry it); its other specs had finished. Folds stop-list entry "row muse15-nvfp4".
_TD_PENDING["ab-pi-rep3"].append("muse15-nvfp4")
_TD_PENDING["rep3-tb41-pi"].append("muse15-nvfp4")
# 2026-12-29 ~07:20 UTC (user: "yes, queue the NemoChonk Q8 max attempts"; deferred 2026-12-28: "We can queue that later
# yes"): nemo-q8-gt-max (#4, 77.8, 1 attempt) gets its 2nd and 3rd attempts on DeepSWE-113 (parts 1-4) and TB 2.1 despite its
# base nemo-q8-gt being tied. This user approval overrides the tie for these 10 repeat specs only (REPEAT_TOP30_EFF tier, same
# spec and H200 serving as nemo-q4-gt-max's repeats); its AutomationBench repeats and TB 4.1 stay off, as does every other
# tied row's work.
# 2026-12-29 ~19:45 (user: "drop NemoChonk Q8 max"): the release is withdrawn, so those 10 specs are tied (off) again.
# Attempt 2 and attempt 3's TB 2.1 and DeepSWE part 1 had finished; parts 2-4 of attempt 3 were running and are left to finish
# (not cancelled). No DeepSWE fix is made for attempt 2. Folds stop-list entry "row nemo-q8-gt-max" (rev 124bd81e).
# 2026-12-30 ~07:45 UTC (user: "Yes to all", to queuing NemoChonk MXFP4 max's attempts 2 and 3 on all three benchmarks):
# nemo-mxfp4-max (v0.3 #5, one attempt; ranked under its own key, so it stays in v0.3 although its base nemo-mxfp4 is tied)
# gets its 2nd and 3rd attempts on DeepSWE-113 (parts 1-4), TB 2.1 and AutomationBench. The user dropped nemo-q8-gt-max for
# this row (2026-12-29 ~19:45). This approval overrides the tie for these 12 specs only: DeepSWE / TB 2.1 in the index-repeats
# tier (rep{2,3}top-*, same spec and H200 serving as its attempt 1), AutomationBench in the ab-rep2 / ab-rep3 tiers.
# 2026-12-30 ~13:55 (user: "Yes, keep Q4_K_XL and drop MXFP4"): the release is withdrawn (KEEP_1230_ROWS). Its AutomationBench
# attempts 2-3 had finished (ab-pi-rep<n>-split); the 10 DeepSWE / TB 2.1 repeat specs had not started and are tied (off) again.
TIED_1228_RELEASED = ()
# KEEP_1230_ROWS' specs pending at the decision (controller 6b34ddac, ~13:55), folding stop-list entries "row <key>" for each.
# Fix suites stay exempt from TIED_1228 (test_tied_1228): muse15ac-iq2xxsrm's deferred TB 4.1 timeout rerun is in KEEP_1230_FIX_OFF.
_TD_PENDING["rep2-tb21-pi"] = ["swift-fp8-xhigh", "muse15ac-iq2xxsrm"]
_TD_PENDING["rep3-tb21-pi"] += ["tcap-nvfp4-xhigh", "swift-fp8-xhigh", "muse15ac-iq2xxsrm"]
_TD_PENDING["rep3-deepswe-pi"] = ([f"tcap-nvfp4-xhigh-{i}" for i in range(1, 9)] + [f"swift-fp8-xhigh-{i}" for i in range(1, 5)]
                                  + [f"muse15ac-iq2xxsrm-{i}" for i in range(1, 5)])
_TD_PENDING["rep3-tb41-pi"] += ["muse15-q5km", "muse15gsq-iq2xs"]
KEEP_1230_FIX_OFF = ("tb41-res-fix__muse15ac-iq2xxsrm",)
TIED_1228 = tuple(k for k in (f"{s}__{k}" for s, ks in _TD_PENDING.items() for k in ks if TIED_1228_ROWS)
                  if k not in TIED_1228_RELEASED)
# Magnitude's quants get no new work (user, 2026-12-28 ~16:15: "Also let's skip Magnitudes one"): muse15mag-iq3xxs is tied
# (above); muse15mag-iq2xxs's pending AutomationBench attempts 2-3 are off here. Published scores stay. To reverse: empty
# SKIP_1228_ROWS, rebuild, swap.
SKIP_1228_ROWS = ("muse15mag-iq2xxs",)
SKIP_1228 = tuple(k for k in ("ab-pi-rep2__muse15mag-iq2xxs", "ab-pi-rep3__muse15mag-iq2xxs") if SKIP_1228_ROWS)
# AutomationBench runs with Pi ONLY (user, 2026-12-26 ~11:00: "Wait so we're still running AutomationBench with the custom
# harness? I want to use Pi for them"): every spec of the auto-bench suites (ab-probe, ab-top30: BENCHMARK=automationbench
# without AGENT=pi, evals/api/local.py) is built "off", so the queue never launches or relaunches one; their running jobs
# were cancelled. Finished auto-bench results (ab-top30 api-glm54 55.67%, ab-probe qwen4-q8 53.0%) stay in the private
# OpenEvals/automationbench-local-results as reference only. ab-pi-probe (AGENT=pi) and later Pi suites are not affected.
AB_AUTOBENCH_SUITES = ("ab-probe", "ab-top30")
AB_AUTOBENCH_OFF = tuple(f"{s}__{k}" for s in AB_AUTOBENCH_SUITES for k, _, _ in SUITES[s]["rows"])
# Rows at the end of the queue, not dropped: in every suite they come last and their specs are deferred and not
# priority (scripts/queue_build.py), so they launch only when nothing else waits for that GPU kind. Submit the suites
# holding them last.
# - Nanbeige4.3-3B Q6_K (user, 2026-12-24 ~17:00: "Let's skip the Q6_K one for now (push that towards the end of the
#   queue)"): the other three Nanbeige quants stay priority.
LAST_ROWS = ("nanb43-q6k",)
# Off the queue: their specs are still built (marked "off") so the leaderboard builders keep reading their rows and
# published results, but scripts/gpu_queue.py never launches them. Qwen3.8-27B super-adapter (sa27-*): user,
# 2026-12-25 ~10:00, "remove them from the queue (model is no longer relevant)".
# 2026-12-28 ~18:15 (user: "Don't evaluate Puli 1.0, drop it from the queue"): Loyal-Puli-30B 1.0 (puli30b) and the Nanbeige
# Q6_K row the pruning missed (nanb43-q6k: unranked, only deferred by LAST_ROWS; its Q8_0 / Q4_K_M siblings were pruned and only
# BF16 is kept) are off. puli30b's own suites (puli-*-pi) are not submitted; its consolidated ora-puli-* keys come from another
# source controller's immutable queue (scripts/consolidate_queue.py has no override) and have used their MAX_TRIES.
# 2026-12-28 ~19:25 (user: "yes drop both and cancel their jobs"): two Qwen4 fine-tunes that score no better than the Unsloth
# quants get no new work of any kind, as PRUNED_1228 (published scores stay on the boards): nokeepai's Unbound Q4_K_M
# (unbound-q4km, unbound-q4km-xhigh; the xhigh twin stays off every board, build_ab_json.HOLD_ROWS) and SC117's abliterated UD
# quants (ablit-q2, ablit-q4 and their -xhigh twins). They join OFF_QUEUE, so every spec of every suite (effort-qwen4, repeats,
# rep*top, ab-pi-*, TB 4.1 and fix suites) is built off and the auto-rerun skip list covers them; their running jobs were
# cancelled. To reverse: empty DROP_1228_ROWS, rebuild, swap.
DROP_1228_ROWS = ("unbound-q4km", "ablit-q2", "ablit-q4")
# FRONTIER_API (2027-01-02): the frontier API rows, launched by hand only (scripts/frontier_api.py), never by a controller.
OFF_QUEUE = ("sa27-", "puli30b", "nanb43-q6k", *DROP_1228_ROWS, *FRONTIER_API)
# Exact queue keys ("<suite>__<spec key>") off the queue, for one suite of a row whose other suites stay queued.
# 3rd TB 2.1 attempts of rows outside the index top 30, queued before the top-30 rule (user, 2026-12-25 ~22:00: "Yes").
# rep3-tb21-pi__qwen4-q8 (also outside the top 30) finished all 88 tasks and uploaded its archive, but its job ended in
# ERROR on a failed final results sync (Hub 429), so the queue would rerun it from scratch.
# nanbf16-tb21-pi__nanb43-q8 / __nanb43-q4km (2026-12-26 ~01:30, overnight decision): both TB 2.1 runs finished all 88 tasks
# and uploaded their archives (22:10 / 22:14 on 12-25), but their jobs then ended in ERROR (exit 1), so the queue relaunched
# them from scratch and the reruns' live syncs overwrote results/<run>.json. Reruns cancelled; results restored from the archives.
# Stop list rev 142dd43e (2026-12-29, ACKed): the AutomationBench repeats of the pruned ThinkingCap NVFP4 xhigh row slipped past
# _PR_PENDING (they were queued after the 12-28 prune snapshot). Taken off live with the stop list; folded here at the next rebuild.
# 2026-12-29 ~20:40 (user: "go with your 8-bit suggestion", to: "swap ThinkingCap FP8 for ThinkingCap NVFP4 and re-queue NVFP4's
# AutomationBench repeats"): emptied, so ab-pi-rep2/rep3__tcap-nvfp4-xhigh are on again (its attempt 1, ab-pi-rest, is 300/300).
STOP_1229 = ()
OFF_KEYS = ("rep3-tb21-pi__gsq-q3kxl", "rep3-tb21-pi__muse15mag-iq2xxs", "rep3-tb21-pi__qwen4-exl3",
            "rep3-tb21-pi__qwen4-q8", "nanbf16-tb21-pi__nanb43-q8", "nanbf16-tb21-pi__nanb43-q4km",
            *(f"ab-top30__{k}" for k in AB_TOP30_PAUSED),  # AutomationBench top 30 paused (2026-12-26, see AB_TOP30_HOLD)
            "ab-pi-top30__muse15meta-nvfp4",  # string arguments decoded by vLLM's tool parser: reruns as ab-pi-top30-r2
            # 2026-12-27 ~00:55 idle sweep: DeepSWE parts on their last task(s) with every slot empty and no model requests
            # for 70-105 min (past the 75-min verifier limit for most); cancelled, results kept, unscored tasks rerun as
            # rep2-deepswe-pi-<row>-fix / rq-deepswe-pi-<row>-fix (FIX_TASKS += muse15-q5km, muse15-q5kxl, muse15ora-3p1).
            "rep2-deepswe-pi__muse15-q5km-5", "rep2-deepswe-pi__muse15-q5km-6", "rep2-deepswe-pi__muse15-q5kxl-1",
            "rq-deepswe-pi__muse15ora-3p1-1", "rq-deepswe-pi__muse15ora-3p1-4",
            "gap-tb41-pi__muse15gsq-iq3s", "gap-tb41-pi__muse15meta-nvfp4",  # idle on wdm-design: tb41-pv-<row>-fix
            # 2026-12-27 ~09:20 (user: "Yes cancel it"): Neutrino-2's DeepSWE parts stopped early, 0 of 35 finished trials
            # passed, every one ran to the agent limit repeating identical tool calls. Cancelled, traces kept, row unranked.
            # n2-tb21-pi runs to the end.
            *(f"n2-deepswe-pi__neutrino2-{i}" for i in (1, 2, 3, 4)),
            # 2026-12-27 ~10:20 (09:38 check, idle rule): the 2nd TB 2.1 attempt of Muse 1.5 NVFP4 (vLLM) finished all 88
            # trials at 09:33 and its live sync uploaded results/<run>.json (88 finished, 87 scored), then the job sat 45+ min
            # with no requests and no final upload. Cancelled; a relaunch would rerun all 88 and overwrite those results.
            "rep2-tb21-pi__muse15meta-nvfp4",
            # 2026-12-27 ~11:30 (first verify run, top-30 rule): rows that fell out of the index top 30 (live index.json of
            # the 10:02 publish: Qwen4 NVFP4 (vLLM) #37, ThinkingCap NVFP4 xhigh #42). Their pending 3rd attempts are taken
            # off; their earlier attempts stay on the boards. Nothing was running, so nothing was cancelled.
            # 2026-12-29 ~22:30 (v0.3 top-30 filler, REPEAT_TOP30_V03): ThinkingCap NVFP4 xhigh is #20 on the v0.3 preview with
            # two attempts, so its 3rd TB 2.1 / DeepSWE attempt is back on. Qwen4 NVFP4 (#18) stays off: it is provisional (high)
            # until its xhigh rerun lands.
            "rep3-tb21-pi__nvfp4",
            # 2026-12-27 ~11:45 (user: "Ok"): the TB 4.1 2nd-attempt remainders of two rows outside the index top 30
            # (Uncensored IQ2_XXS_RM #40, Qwen4 PIAD Q8_0 #68), queued before the top-30 rule, are dropped. Neither was running.
            "tb41-pv2-rest__qwen4-piad-q8", "tb41-pv2-rest__muse15ac-iq2xxsrm-1", "tb41-pv2-rest__muse15ac-iq2xxsrm-2",
            # 2026-12-27 18:38 check (verify 2.2, top-30 rule with the #31-35 margin): Muse 1.5 Uncensored IQ3_XXS fell to #36 in
            # the 18:38 publish (Space b0427e0f; DeepSWE attempt 3 ended, 64.2 -> 63.7). Its pending 3rd TB 2.1 / TB 4.1 attempts are
            # taken off; nothing of them was running. Its earlier attempts stay on the boards.
            "rep3-tb21-pi__muse15ac-iq3xxs", "rep3-tb41-pi__muse15ac-iq3xxs",
            # effort API rows over ~$100 held for the user (none now; DeepSWE: 4 parts of the 113 tasks)
            *(f"effort-inkling-{b}-pi__{k}{p}" for k in EFFORT_OFF
              for b, parts in (("tb21", ("",)), ("deepswe", ("-1", "-2", "-3", "-4"))) for p in parts),
            *AB_AUTOBENCH_OFF,
            # 2026-12-27 22:10: AngelSlim's GGUF does not load on upstream b13681 ("tensor 'per_layer_token_embd.weight' of type
            # f8_e4m3 requires a weight scale, but 'per_layer_token_embd.scale' is missing ... re-convert"): it only runs on
            # PR #32517. Its probe spec is taken off (the controller kept relaunching the failed job).
            "hy41ac-probe__hy41agb-q4km",
            # Hy4.1-flash Uncensored full runs wait for their probe (HY41ACU_PROBE_GATE, above).
            *((f"rq-tb21-pi__{HY41ACU}", *(f"rq-deepswe-pi__{HY41ACU}-{i}" for i in range(1, 9)), f"ab-pi-rest__{HY41ACU}")
              if HY41ACU_PROBE_GATE else ()),
            # 2026-12-28 ~12:05 (user: "We should also stop adding more models, like .../chleba/breadchonk-nano-95b (absolutely no
            # need to evaluate that one) ... That should be our main priority right now"): the six RQ_1228 rows and GQX's probe
            # are off the queue. None had started a full run; the probe had just completed. Rows stay in models.yaml.
            *RQ_1228_OFF,
            # GQX full runs wait for rq-probe (RQ_PROBE_GATE, above).
            *((k for r in RQ_GATED for k in (f"rq-tb21-pi__{r}", *(f"rq-deepswe-pi__{r}-{i}" for i in range(1, 5))))
              if RQ_PROBE_GATE else ()),
            # 2026-12-28 ~13:10 (user: "...we can throw away low performing ones/not close to Pareto frontier from it"): rows off
            # the Pareto frontiers and outside the top 30 leave the coverage push (PRUNED_1228 above).
            *PRUNED_1228,
            # 2026-12-28 ~14:40 (user: "yes, apply the tied-quant rule"): larger quants tied with a smaller one of the same
            # model get no new work (TIED_1228 above).
            *TIED_1228,
            # 2026-12-28 ~16:15 (user: "Also let's skip Magnitudes one"): Magnitude's IQ2_XXS gets no new work (SKIP_1228 above).
            *SKIP_1228,
            # one api-dsf-max repeat fix at a time (provider rate limit): rep3's waits for rep2's (RQ_REP_DSF_SERIAL)
            *(("rq-rep3dsf-deepswe-pi-fix__api-dsf-max",) if RQ_REP_DSF_SERIAL else ()),
            # the four later api-dsf-max repeat fixes wait their turn (RQ_REP_DSF_HELD, above)
            *RQ_REP_DSF_HELD,
            # AutomationBench API specs wait their provider's turn (AB_API_HELD, above; one running job per provider)
            *AB_API_HELD,
            # stop list rev 142dd43e, folded at the 2026-12-29 09:38 check (STOP_1229)
            *STOP_1229,
            # nemo-mxfp4-max / hy41acu-adq5q4 AutomationBench attempts 2-3 run per domain (ab-pi-rep<n>-split, AB_SPLIT_ROWS)
            *AB_SPLIT_OFF,
            # the keep rule's first batch (2026-12-30, KEEP_1230_ROWS): a deferred fix rerun of a dropped row
            *KEEP_1230_FIX_OFF,
            # stop-list key (verify 12-30 12:08, rule 2.1): Qwen4 UD3.5 Q4_K_XL's TB 4.1 first attempt scored 3.8% over 26 of 50
            # tasks; deferred (deferred_low.json) and folded here at the 2026-12-30 ~14:00 rebuild (PR #347 had left it on the list)
            "ud35-tb41-pi__qwen4ud35-q4kxl",
            # stop-list key (verify 12-30 17:09, rule 2.2): dsf-iq1s (high) is hidden since dsf-iq1s-max ranked (15:38), so its
            # pending TB 4.1 attempt 3 is off under the top-30 rule; folded here at the 2026-12-30 ~18:30 rebuild (nfg).
            "rep3-tb41-pi__dsf-iq1s",
            # stop-list prefix (verify 12-30 21:08, rule 2.1, later-attempt low score): Puli 1.5's DeepSWE attempt 3 scored 0.0%
            # over 50 of 113 tasks; deferred, its 4 parts cancelled, and folded here at the 2026-12-30 ~21:40 rebuild (prov1230).
            # No Puli repeats.
            *(f"rep3-deepswe-pi__puli15-{i}" for i in (1, 2, 3, 4)),
            # stop-list key (verify 12-31 20:08, rule 2.1, later-attempt low score): Puli 1.5's TB 4.1 attempt 2 scored 4.0% over 25
            # of 50 tasks; taken off and its job cancelled by the 20:08 check, folded here at the 2026-12-31 ~22:30 rebuild (kfx).
            # Its TB 4.1 attempt 3 (rep3cov3-tb41-pi__puli15, running then) is left as it is.
            "rep2cov3-tb41-pi__puli15",
            # stop-list keys (user 2026-12-31 ~22:30: "stop the Gemma QAT DeepSWE run"): Gemma 4 26B-A4B QAT UD-Q4_K_XL's DeepSWE
            # attempt 1 shows a genuine model weakness (stale-edit loops); the user waived the small-model exemption for this run.
            # Part 1 was cancelled, part 3 had finished its trials and was left to upload; folded here at the ~23:00 rebuild (kfx).
            # Its TB 2.1, AutomationBench and TB 4.1 specs continue; its DeepSWE attempts 2-3 stay deferred (DEFER_KEYS).
            *(f"ngq-deepswe-pi__gemma426qat-q4kxl-{i}" for i in (1, 2, 3, 4)),
            # stop-list key (verify 2027-01-01 00:08, rule 2.1, later-attempt low score): Puli 1.5's TB 4.1 attempt 3 scored 3.7% over
            # 27 of 50 tasks; taken off and its job cancelled by that check, folded here at the 2027-01-01 ~08:00 rebuild (ofx).
            "rep3cov3-tb41-pi__puli15",
            # stop-list key (verify 2027-01-01 09:15, rule 2.1, later-attempt low score): Nanbeige 4.3 3B BF16's TB 4.1 attempt 2
            # scored 3.6% over 28 of 50 tasks; taken off by that check, folded here at the 2027-01-01 ~12:00 rebuild (omp).
            "rep2cov3-tb41-pi__nanb43-bf16v",
            # user 2026-12-31 ~22:30: "stop the Gemma QAT DeepSWE run": its attempt 1 is off above (ngq-deepswe-pi); its attempts 2-3
            # (cov3a), deferred until now (DEFER_KEYS), could still launch onto idle H200s, so they are off too (2027-01-01 ~14:00).
            *(f"rep{a}cov3-deepswe-pi__gemma426qat-q4kxl-{i}" for a in (2, 3) for i in (1, 2, 3, 4)),
            # stop-list keys (user 2027-01-01 ~14:05: "Just set a score of 0 for those small models, no point in running them on
            # the entire DeepSWE if you think they'll end up with 0"): MiniCPM5-15B-A2.5B Q4_K_M, Spark-X2.6-4B Q4_K_M and
            # Ling-3.0-tiny Q6_K, small models whose DeepSWE attempt 1 the small-model exemption kept running at about 0%. Every
            # DeepSWE spec of theirs (attempt 1 and the cov3a attempts 2-3) is off for good; the running attempt-1 parts were
            # cancelled (results kept) and the rows' remaining DeepSWE tasks count 0 (runs.DEEPSWE_UNGRADED_AS_FAILED). Their TB
            # 2.1, AutomationBench and TB 4.1 specs continue.
            *(f"{s}-deepswe-pi__{k}-{i}" for k in ("minicpm5-q4km", "sparkx26-q4km", "ling3t-q6k")
              for s in ("spr", "rep2cov3", "rep3cov3") for i in (1, 2, 3, 4)),
            # stop-list keys (user 2027-01-01 ~16:40: "yes, set Dory 2's DeepSWE to 0 too"): Dory2.0 4B at 4 loops, the same as
            # the three above (attempt 1 at 0 passed); its running attempt-1 and attempt-2 parts were cancelled (results kept).
            # Its TB 2.1, AutomationBench and TB 4.1 specs continue.
            *(f"{s}-deepswe-pi__dory2-4b-bf16-loop4-{i}" for s in ("dory", "rep2cov3", "rep3cov3") for i in (1, 2, 3, 4)),
            # Basalt / Strata TB 4.1 waits for the row's TB 2.1 attempt 1 (>= 20%; BSL_TB41_GATE / STR_TB41_GATE)
            *((f"bsl-tb41-pi__{k}" for k in BSL_ROWS) if BSL_TB41_GATE else ()),
            *((f"str-tb41-pi__{k}" for k in STR_ROWS) if STR_TB41_GATE else ()),
            # Gemma 4 12B QAT TB 4.1 waits for its TB 2.1 attempt 1 (>= 20%; G12Q_TB41_GATE)
            *((f"g12q-tb41-pi__{k}" for k in G12Q_ROWS) if G12Q_TB41_GATE else ()),
            # Gemma 4 12B QAT's DeepSWE set to 0 by the user before it ran (2027-01-02 ~10:00; runs.DEEPSWE_ZERO_0102)
            *(f"g12q-deepswe-pi__{k}-{n}" for k in G12Q_ROWS for n in (1, 2, 3, 4)),
            # stop-list keys (coordinator 2027-01-02, on the user's "Do what you think is best"): Ling-3.0-tiny Q6_K's
            # AutomationBench is set to 0 and stopped, as its DeepSWE above (runs.AB_ZERO_0102): its attempt 1 (ab-pi-spr) is
            # complete; attempts 2-3 never started. Its TB 2.1 and TB 4.1 specs continue.
            *(f"ab-pi-rep{a}cov3__ling3t-q6k" for a in (2, 3)))
# PerceptionBench on the Qwen4 quants (user, 2026-12-30: "yes, queue the 1,000 subset on the Qwen4 quants"): do its scores
# separate quants of one model? The first 1,000 questions of evals/perceptionbench/run.py's fixed order, 1 attempt, xhigh like
# the API run, images through the repo's F16 projector. Rows as in models.yaml, but on H200 (short queue; about 4 GPU-hours
# each). Results: private OpenEvals/perceptionbench-results. Not part of the index. --image-*-tokens: the model's own
# limits (preprocessor_config.json: 65,536 to 16,777,216 px, / 32x32), as on the API; llama.cpp's defaults shrink the images of
# 169 questions to ~2k tokens and leave tiny ones smaller.
SUITES["pb-qwen4"] = dict(env="BENCHMARK=perceptionbench LIMIT=1000 JOB_TIMEOUT=12h GGUF_MMPROJ=mmproj-F16.gguf "
                              "LLAMA_ARGS=--image-min-tokens|64|--image-max-tokens|16384 "
                              "TRACES_REPO=OpenEvals/perceptionbench-results",
                          subset=None, priority=False, diagnostic=True,
                          rows=[(k, s.replace("JOB_FLAVOR=rtx-pro-6000", "JOB_FLAVOR=h200"), 1) for k, s, _ in _UD35])
# AA-Omniscience-Public v1.1 on the same Qwen4 quants (user, 2026-12-31: "yes, queue the Omniscience test"): do its scores
# separate quants of one model? All 300 questions of evals/omniscience/run.py, 3 attempts, xhigh, text only, on H200 (about 1-2
# GPU-hours each). Results: private OpenEvals/aa-omniscience-results. Not part of the index.
SUITES["om-qwen4"] = dict(env="BENCHMARK=omniscience N_ATTEMPTS=3 JOB_TIMEOUT=8h TRACES_REPO=OpenEvals/aa-omniscience-results",
                          subset=None, priority=False, diagnostic=True, rows=SUITES["pb-qwen4"]["rows"])
# The same for the other quants on the index (user, 2026-12-31: "first evaluate the top ranked quants (currently shown on the
# index) on OmniScience before publishing"): the 19 local rows of the live index besides om-qwen4's, by rank. nvfp4 is ranked at
# high; here it runs at xhigh (nvfp4-xhigh), its top effort. Text only with short answers, so more slots with less context each
# (llama.cpp: 12 x 81,920, no more memory than 4 x 262,144). H200, whose queue is short, except NVFP4 rows (Blackwell only).
# TabbyAPI (EXL3) allocates its KV cache up front as TABBY_CTX x slots, like llama.cpp, so EXL3 rows get the llama.cpp terms
# (12 x 81,920 instead of the 4 x 262,144 their models.yaml entries run with); the om-index rows have no EXL3 row (om-index2 has 3).
def _om(key: str, settings: str) -> str:
    slots = ("N_CONCURRENT=12 LLAMA_CTX=81920" if "GGUF_REPO=" in settings
             else "N_CONCURRENT=12 TABBY_CTX=81920" if "EXL3_MODEL=" in settings else "N_CONCURRENT=16")
    settings = re.sub(r"\bN_CONCURRENT=\d+", slots, settings)
    return settings if "nvfp4" in key else settings.replace("JOB_FLAVOR=rtx-pro-6000", "JOB_FLAVOR=h200")


SUITES["om-index"] = dict(SUITES["om-qwen4"], env=SUITES["om-qwen4"]["env"].replace("JOB_TIMEOUT=8h", "JOB_TIMEOUT=24h"),
                          rows=[(k, _om(k, s), 1) for k, s, _ in models.rows(
                              "dsf-q2kxl-max", "dsf-iq1s-max", "nemogsq-iq2xxs-max", "hy41f-int4", "muse15ora-2p5v2",
                              "muse15gsq-iq3s", "muse15meta-nvfp4", "dsfgsq-iq1m-max", "hy41acu-adq5q4", "q38fn-q4",
                              "nvfp4-xhigh", "sabi15-q8", "muse15ac-gsqiq2xxss", "inkling-q4-xhigh", "nanb43-bf16v", "flint-q4",
                              "puli15", "gemma426-q4kxl", "lfm3-qadq40")])
# The ranked local rows om-qwen4 / om-index leave out (user, 2027-01-01 ~11:30: "I think we can evaluate all top ranked models on
# Omniscience and potentially include it in the index. Is that queued yet?"; whether Omniscience joins the index is NOT decided,
# so these runs stay diagnostic, off every board and out of the index): nemoflash-mxfp4 (#2, h200x2 as in models.yaml),
# nemoexl3-3p12 (#6), nemoexl3-2p12 (#7) and muse15ora-1p9or (#14) (TabbyAPI EXL3 on one H200: 12 x TABBY_CTX 81,920, see _om).
# om-index's terms (_om, direct setup without Pi, 3 attempts, JOB_TIMEOUT 24h, private OpenEvals/aa-omniscience-results);
# submitted right after om-index.
SUITES["om-index2"] = dict(SUITES["om-index"], rows=[(k, _om(k, s), 1) for k, s, _ in models.rows(
    "nemoflash-mxfp4", "nemoexl3-3p12", "nemoexl3-2p12", "muse15ora-1p9or")])
# The rest, 3 attempts each (user, 2027-01-02 ~12:45, "Yes" to "Should I queue AA-Omniscience with 3 attempts for all 12 rows,
# or only the 8 ranked ones?"). Diagnostic only: off every board, out of the index, the keep rule unchanged. om-index's terms
# (_om, direct setup without Pi, JOB_TIMEOUT 24h, private OpenEvals/aa-omniscience-results), each row's models.yaml engine,
# build, template and sampling. Rows with an effort setting at their top level (rules.TOP_EFFORT), set explicitly so results
# folders don't end in __default (OM_FILL_EFFORT); the others have none (Cascade 3, Ornith 1.5, MiniCPM5, Dory 2, Ling-3.0).
# - om-index3: the ranked rows without an Omniscience score. Submitted after the new user rows (ab-pi-g12q).
# - om-hidden: hidden rows the keep rule dropped, after om-index3. New work for them is an exception the user approved for this
#   suite only. DeepSeek UD-IQ2_XXS runs at max (dsf-iq2xxs-max, its models.yaml effort twin), to compare with dsf-iq1s-max
#   (om-index); it is not a new board row.
# Slots: 12 x 81,920 on every row (983,040 tokens of KV, no more than the 4 x 262,144 = 1,048,576 the rows run with), all on
# H200 (none is NVFP4; rtx-pro-6000 rows move to h200, dsf-iq2xxs-max keeps h200x2). KV + state at 12 x 81,920
# (scripts/gguf_memory.py presets): glm53f-q2kxl 15.1 GB MLA + 1.8 GB KDA state (12 x 0.15 GB) + 108.3 GB weights ~ 125 GB +
# buffers of the H200's 150.7 GB (at 4 x 262k: 16.7 GB); dory2 (fork c7a2009, 4 loops per_loop) 60.4 GB + 0.6 GB state + 8.2 GB
# weights ~ 69 GB (at 4 x 262k: 64.6 GB on an RTX PRO 6000); cascade3 (hybrid Mamba-2) 6.0 GB + 0.6 GB state + 22.8 GB ~ 30 GB;
# ling3t 6.8 GB + 0.2 GB + 6.8 GB ~ 14 GB (81,920 is within its 131,072-token limit; its models.yaml LLAMA_CTX 131072 is
# replaced). No row needs fewer slots.
OM_FILL_EFFORT = {"sparkx26-q4km": "high", "muse15ora-3p1": "xhigh", "muse15gsq-iq3xxs": "xhigh"}


def _om_fill(key: str, settings: str) -> str:
    settings = _om(key, re.sub(r" ?\bLLAMA_CTX=\d+", "", settings))
    return f"{settings} REASONING_EFFORT={OM_FILL_EFFORT[key]}" if key in OM_FILL_EFFORT else settings


# Row order: glm53f, PRIO_0101_ROWS, then SPR_ROWS (the user's 2027-01-01 ~11:30 priority, as _prio_first keeps it).
OM_INDEX3_ROWS = ("glm53f-q2kxl", "cascade3-lfq4kxl", "dory2-4b-bf16-loop4", "qwen4ora-3p5", "ornith15-q4km",
                  "minicpm5-q4km", "sparkx26-q4km", "ling3t-q6k")
OM_HIDDEN_ROWS = ("nemo-q4-gt-max", "muse15ora-3p1", "muse15gsq-iq3xxs", "dsf-iq2xxs-max")
SUITES["om-index3"] = dict(SUITES["om-index"], rows=[(k, _om_fill(k, s), 1) for r in OM_INDEX3_ROWS
                                                     for k, s, _ in models.rows(r)])
SUITES["om-hidden"] = dict(SUITES["om-index"], rows=[(k, _om_fill(k, s), 1) for r in OM_HIDDEN_ROWS
                                                     for k, s, _ in models.rows(r)])
# HLE-Diamond pilot (user, 2027-01-01: "Yes please. Also I don't want you to use a text-only version, multimodal models should
# get rewarded"): does it separate quants of one model, and quants from the API? The first 300 questions of evals/hle/run.py's
# fixed order, 27% with an image, 1 attempt at top effort, 4 slots, H200 (about 7 GPU-hours per Qwen4 quant, 12-16 for
# NemoChonk-Nano). Results: private OpenEvals/hle-diamond-results. Not part of the index. Qwen4's --image-*-tokens: see pb-qwen4.
SUITES["hle-pilot"] = dict(env="BENCHMARK=hle LIMIT=300 JOB_TIMEOUT=24h TRACES_REPO=OpenEvals/hle-diamond-results",
                           subset=None, priority=False, diagnostic=True,
                           rows=[(k, s.replace("JOB_FLAVOR=rtx-pro-6000", "JOB_FLAVOR=h200") + (
                               " GGUF_MMPROJ=mmproj-NemoChonk-Nano-95B-A7B-Preview-BF16.gguf" if k.startswith("nemo") else
                               " GGUF_MMPROJ=mmproj-F16.gguf LLAMA_ARGS=--image-min-tokens|64|--image-max-tokens|16384"), 1)
                                 for k, s, _ in [*_UD35, *models.rows("nemogsq-iq2xxs-max")]])
# HLE-Diamond on the other ranked local rows of the live index (user, 2027-01-01 ~16:40: "Why is there no dedicated H200 work?
# ... omniscience + HLE diamond for all top ranked models"; ~17:05: "yes, turn on vision for all 7"): hle-pilot's terms (the
# first 300 questions, 1 attempt, direct setup without Pi, JOB_TIMEOUT 24h, private OpenEvals/hle-diamond-results, the row's
# models.yaml slots), on H200 only (h200x2 rows keep 2 GPUs). Diagnostic: off every board, not in the index. Images are sent to
# every model that can read them; each serve script checks at start that the server does (scripts/vision_check.py):
# - llama.cpp: the row's own repo's projector (GGUF_MMPROJ; a repo without one takes the same base model's from another repo,
#   GGUF_MMPROJ_REPO at a pinned revision: ggml-org's Muse-Glimmer-1.5-30B projector, byte-identical to the one AtomicChat
#   ships with its Muse quants; ISTA-DASLab's Hy4.1-flash projector, converted for upstream llama.cpp like b13681, which
#   hy41acu-adq5q4 runs; AtomicChat's edit left Hy4.1-flash's vision tower as Tencent's);
# - TabbyAPI (EXL3): TABBY_VISION=1 (ExLlamaV3 1.7.6 has NemoChonk's vision tower; the quants ship it);
# - vLLM: hy41f-int4 without --language-model-only.
# Text-only models: HLE_NO_IMAGES=1 (image questions count as wrong, evals/hle/run.py --no-images).
# Rows with an effort setting run at their top level (reasoning_effort.LEVELS), set explicitly so results folders don't end in
# __default. Not here: hle-pilot's rows; the NVFP4 rows (Blackwell only); muse15ora-1p9or (its EXL3 quant has no vision tower)
# and puli15 (LoyalAI left the vision parts out), whose vision can't be turned on.
_HLE_MUSE_MMPROJ = ("GGUF_MMPROJ_REPO=ggml-org/Muse-Glimmer-1.5-30B-GGUF "
                    "GGUF_MMPROJ_REVISION=4d7120d7c9272fb8b6a99856c30d1a551dcbc2aa GGUF_MMPROJ=mmproj-Muse-Glimmer-1.5-30B-BF16.gguf")
_HLE_HY_MMPROJ = ("GGUF_MMPROJ_REPO=ISTA-DASLab/Hy4.1-flash-GSQ-RCO-GGUF "
                  "GGUF_MMPROJ_REVISION=3391f58804da748d8eb037a9c9be68d99726088e GGUF_MMPROJ=mmproj-Hy4.1-flash-BF16.gguf")
HLE_INDEX_EXTRA = {
    "dsf-q2kxl-max": "GGUF_MMPROJ=mmproj-F16.gguf",
    "nemoflash-mxfp4": "GGUF_MMPROJ=mmproj-NemoChonk-Flash-422B-A24B-Preview-Q8_0.gguf",
    "dsf-iq1s-max": "GGUF_MMPROJ=mmproj-F16.gguf",
    "nemoexl3-3p12": "TABBY_VISION=1",
    "nemoexl3-2p12": "TABBY_VISION=1",
    "hy41f-int4": "REASONING_EFFORT=high",
    "muse15ora-2p5v2": _HLE_MUSE_MMPROJ,
    "muse15gsq-iq3s": "GGUF_MMPROJ=mmproj-Muse-Glimmer-1.5-30B-BF16.gguf REASONING_EFFORT=xhigh",
    "dsfgsq-iq1m-max": "GGUF_MMPROJ=mmproj-DeepSeek-V4.1-Flash-1214-BF16.gguf",
    # text only (coordinator 2027-01-02, user delegated): see HLE_HY_TEXT below. Its first attempt's projector settings are
    # _HLE_HY_MMPROJ (hle-probe keeps them).
    "hy41acu-adq5q4": "HLE_NO_IMAGES=1 HLE_RUN_TAG=txt",
    "q38fn-q4": "GGUF_MMPROJ=mmproj-F16.gguf REASONING_EFFORT=xhigh",
    "sabi15-q8": "GGUF_MMPROJ=mmproj-sabi-noema-1.5-F16.gguf",
    "muse15ac-gsqiq2xxss": "GGUF_MMPROJ=mmproj-Muse-Glimmer-1.5-30B-Uncensored-F16.gguf REASONING_EFFORT=xhigh",
    "inkling-q4-xhigh": "GGUF_MMPROJ=mmproj-F16.gguf",
    "nanb43-bf16v": "HLE_NO_IMAGES=1",
    "flint-q4": "HLE_NO_IMAGES=1",
    "gemma426-q4kxl": "GGUF_MMPROJ=mmproj-F16.gguf",
    "lfm3-qadq40": "HLE_NO_IMAGES=1",
}


def _hle_index(key: str, settings: str) -> str:
    settings = settings.replace("JOB_FLAVOR=rtx-pro-6000", "JOB_FLAVOR=h200")
    if key == "hy41f-int4":
        settings = settings.replace("|--language-model-only", "")
    return f"{settings} {HLE_INDEX_EXTRA[key]}"


SUITES["hle-index"] = dict(SUITES["hle-pilot"], rows=[(k, _hle_index(k, s), 1) for k, s, _ in models.rows(*HLE_INDEX_EXTRA)])
# The four ranked rows hle-index leaves out (user, 2027-01-01 ~17:25: "yes, add both text-only and the NVFP4 rows on RTX"), on
# hle-index's terms, each row's models.yaml settings and slots:
# - muse15ora-1p9or (TabbyAPI EXL3, H200): text only, its EXL3 quant has no vision tower;
# - puli15 (vLLM, H200): text only, LoyalAI left the vision parts out (--language-model-only stays); answers capped at 120,000
#   tokens for its 131,072 context;
# - muse15meta-nvfp4 and nvfp4-xhigh (vLLM NVFP4, Blackwell only): on RTX PRO 6000 as in models.yaml, with images. Both
#   checkpoints ship the vision weights (model.safetensors.index.json: Meta's model.vision_tower / vision_adapter /
#   vision_projection; NVIDIA's model.visual), and neither row runs vLLM with --language-model-only.
# Muse-Glimmer rows without an effort get xhigh, their top level (and template default), set explicitly.
HLE_INDEX2_EXTRA = {
    "muse15ora-1p9or": "HLE_NO_IMAGES=1",
    "puli15": "HLE_NO_IMAGES=1 HLE_MAX_TOKENS=120000 REASONING_EFFORT=xhigh",
    "muse15meta-nvfp4": "REASONING_EFFORT=xhigh",
    "nvfp4-xhigh": "",
}


def _hle_index2(key: str, settings: str) -> str:
    if "nvfp4" not in key:
        settings = settings.replace("JOB_FLAVOR=rtx-pro-6000", "JOB_FLAVOR=h200")
    return f"{settings} {HLE_INDEX2_EXTRA[key]}".strip()


SUITES["hle-index2"] = dict(SUITES["hle-pilot"], rows=[(k, _hle_index2(k, s), 1)
                                                        for k, s, _ in models.rows(*HLE_INDEX2_EXTRA)])
# HLE-Diamond attempts 2 and 3 on the ranked local rows (user, 2027-01-01 ~22:05: "Ideally we have HLE Diamond + TB 4.1 for all
# ranked rows (3 attempts), next to the existing benchmarks"): hle-rep2 / hle-rep3, each row with its attempt-1 spec's settings
# (hle-pilot, hle-index, hle-index2 or hle-index-fix: same model file, engine, vision, effort, slots, flavor, terms) plus HLE_ATTEMPT=<n>, which
# gives the attempt its own results folder (<run>__a<n>, evals/hle/run.py --attempt); without it a repeat would resume from
# attempt 1's answers. Diagnostic like attempt 1: off every board, not in the index. Submitted after hle-index2, so every row's
# attempt 1 launches first. The hle-pilot rows count as attempt 1: they run at a commit with PR #494 (8347f92), the same 300
# questions, max tokens and image handling as hle-index.
# The three Muse-Glimmer 1.5 llama.cpp rows (HLE_MUSE_ROWS): their hle-index attempt 1 exited at start, 3 times each (job logs
# 2027-01-01 21:07-22:06: "load_hparams: unknown projector type: muse-glimmer-1.5"). The pinned image's llama.cpp (b13119) predates
# the Glimmer 1.5 projector, added in b13489 (llama.cpp PR #35153, the one ggml-org's GGUF card names). Their HLE specs only
# (HLE_MUSE_BUILD) run OpenEvals/llama-cpp-b13681-build (b13681, which hy41acu-adq5q4 runs; its mtmd has "muse-glimmer-1.5" and
# its Muse Glimmer chat parser); their DeepSWE / TB / AutomationBench specs keep the image. Same GGUF-embedded template
# (scripts/check_template.py --row: keep, as expected, for all three); the job's reasoning-effort preflight and image check run
# against the real server first. Attempt 1 is hle-index-fix (new queue labels, so the 3 ERRORs of hle-index__<row> don't count;
# those hle-index specs stay as they are and don't relaunch). Every other HLE GGUF projector (deepseek41v, qwen3vl_merger,
# inkling2v, gemma4v, pixtral, hy_v4_flash) is in its row's build.
HLE_MUSE_ROWS = ("muse15ora-2p5v2", "muse15gsq-iq3s", "muse15ac-gsqiq2xxss")
HLE_MUSE_BUILD = "LLAMA_BUILD_REPO=OpenEvals/llama-cpp-b13681-build LLAMA_BUILD_FILE=llama-server-b13681-1d113fe-sm80-90-120.tgz"
SUITES["hle-index-fix"] = dict(SUITES["hle-pilot"], rows=[(k, f"{s} {HLE_MUSE_BUILD}", 1) for k, s, _ in SUITES["hle-index"]["rows"]
                                                          if k in HLE_MUSE_ROWS])
# Held: hy41acu-adq5q4's HLE attempts 2-3 (coordinator, 2027-01-01 ~22:55). Its attempt 1 (hle-index, job 6b381735, stop-listed and
# cancelled) lost 17 of its first 20 answers to "Context size has been exceeded" (all 8 tries, at the start of each request) and
# 2+ image questions to "failed to process mtmd chunk". Its per-slot context is not the cause: hy_v4_flash runs one unified KV
# pool (4 x 262144 = 1048576 tokens) and 4 requests of <= 131072 new tokens plus a short prompt fit in it; the same GGUF answered
# 900 text-only Omniscience questions at 12 slots without this error. Suspect: the ISTA-DASLab projector with concurrent image
# requests on the unified cache under b13681. hle-probe (below) tests that; no repeat is built until it is solved.
# 2027-01-02 (coordinator, on the user's "Do what you think is best"): hy41acu-adq5q4 (AtomicChat's Hy4.1-flash Uncensored
# AD-Q5_K-Q4_K_M GGUF) runs HLE text only, as hle-probe's -txt4 did: no projector, 4 slots, image questions not sent and graded
# wrong (evals/hle/run.py --no-images; summary.json no_images / not_sent / image_questions), so its score is out of all 300. In
# a new folder (HLE_RUN_TAG=txt: <run>__txt, attempts 2-3 <run>__a<n>__txt): the old attempt-1 folder keeps the 7 answers of the
# projector run, which are neither resumed from nor deleted. Same queue key hle-index__hy41acu-adq5q4 (1 of 3 tries used), and
# the attempts 2-3 are built again, on the same text-only terms.
HLE_HY_TEXT = "HLE_NO_IMAGES=1 HLE_RUN_TAG=txt"
HLE_REP_HELD = ()
HLE_REP_ROWS = [(k, s) for suite in ("hle-pilot", "hle-index", "hle-index2", "hle-index-fix") for k, s, _ in SUITES[suite]["rows"]
                if (suite == "hle-index-fix" or k not in HLE_MUSE_ROWS) and k not in HLE_REP_HELD]
for _a in (2, 3):
    # defer (coordinator, 2027-01-01 ~23:50): HLE is not in the index, so its repeats are filler. They launch only onto GPUs that
    # no other spec waits for, after every deferred index spec too (deferred specs go in request order, and these come last).
    # fill (coordinator ~23:55): the RTX spill onto H200 waits for them, so H200s left by index work run HLE, not spilled RTX work.
    SUITES[f"hle-rep{_a}"] = dict(SUITES["hle-pilot"], defer=True, fill=True, rows=[(k, f"{s} HLE_ATTEMPT={_a}", 1) for k, s in HLE_REP_ROWS])
# hle-probe (coordinator, 2027-01-01 ~22:55; diagnostic, no board reads it): hy41acu-adq5q4's HLE failure above, on its attempt-1
# settings (b13681, same GGUF, flavor and max tokens) with one change each, in their own results folders (HLE_RUN_TAG: <run>__<tag>),
# so they neither resume from nor overwrite a real attempt. -mm1: the projector at 1 slot and 1 request, the first 20 questions of
# the fixed order (the failed job's first 20; ~5 are image questions, 27% of the set). -txt4: 4 slots and 4 requests as before, without the
# projector, text questions only (the first 10; their ~3 image questions are not sent). Production concurrency of no row changes.
def _hle_probe(settings: str, drop: tuple[str, ...], add: str) -> str:
    return " ".join([t for t in settings.split() if t.split("=", 1)[0] not in drop] + add.split())


# the probes ran on the row's attempt-1 settings, with the projector (_HLE_HY_MMPROJ), not its text-only ones
_HY = dict((k, s) for k, s, _ in SUITES["hle-index"]["rows"])["hy41acu-adq5q4"].replace(f" {HLE_HY_TEXT}", f" {_HLE_HY_MMPROJ}")
_MM = ("GGUF_MMPROJ", "GGUF_MMPROJ_REPO", "GGUF_MMPROJ_REVISION")
SUITES["hle-probe"] = dict(SUITES["hle-pilot"], priority=True, diagnostic=True, env=_hle_probe(SUITES["hle-pilot"]["env"], ("LIMIT",), ""), rows=[
    ("hy41acu-adq5q4-mm1", _hle_probe(_HY, ("N_CONCURRENT",), "N_CONCURRENT=1 LLAMA_PARALLEL=1 LIMIT=20 HLE_RUN_TAG=probe-mm1"), 1),
    ("hy41acu-adq5q4-txt4", _hle_probe(_HY, _MM, "HLE_NO_IMAGES=1 LIMIT=10 HLE_RUN_TAG=probe-txt4"), 1),
])
# Specs deferred by queue key (spec "defer": they launch only onto GPUs that no other spec waits for, like deferred_low.json rows),
# with the reason. 2026-12-31 ~04:40: Gemma 4 26B-A4B UD-Q4_K_XL's DeepSWE attempts 2-3 (cov3a). Its attempt 1 sat at 0 of 69
# scored and both Gemma 4 31B quants score ~0 on DeepSWE; user 12-30 ~22:30: "I'm pretty sure Gemma 4 is just bad at DeepSWE so I
# wouldn't waste another run on it." The small-model exemption (weights <= ~16 GB; verify reads 16.0 GB for this file) kept the
# low-score rule from deferring them. Its attempt 1 (nfg-deepswe-pi), TB 2.1, AutomationBench and TB 4.1 specs are unchanged.
# 2026-12-31 ~13:15: the same for Gemma 4 26B-A4B QAT UD-Q4_K_XL (gemma426qat-q4kxl, user: "I'm pretty sure Gemma 4 is just bad at
# DeepSWE so I wouldn't waste another run on it"): DeepSWE attempt 1 only; its attempts 2-3 (cov3a) are deferred.
DEFER_KEYS = {f"rep{_a}cov3-deepswe-pi__{_k}-{_i}": "Gemma 4 bad at DeepSWE: user 2026-12-30 ~22:30"
              for _k in ("gemma426-q4kxl",) for _a in (2, 3) for _i in (1, 2, 3, 4)}
# 2027-01-01 ~14:00: the QAT row's attempts 2-3 moved from here to OFF_KEYS (user: "stop the Gemma QAT DeepSWE run").
# Priority (user, 2027-01-01 ~11:30: "Cascade 3, Dory 2 and Qwen4 Ora 3.5bpw. Are all higher priority than Ornith 1.5, Bonsai 2.5,
# MiniCPM5, SparkX 26 and Ling3T."): in every suite that holds both, the PRIO_0101_ROWS move up to just before the first SPR_ROWS
# row (the cov3a / cov3b repeats and TB 4.1); every other row keeps its place. Their attempt-1 suites (c3g / dory / o35, tier
# "nfg") already come before every pending spr spec; across suites of one tier the operator sets the rest live (queue_control.py
# priority).
PRIO_0101_ROWS = ("cascade3-lfq4kxl", "dory2-4b-bf16-loop4", "qwen4ora-3p5")


def _prio_first(rows: list, first: tuple, before: tuple) -> list:
    keys = [r[0] for r in rows]
    if not (set(keys) & set(first) and set(keys) & set(before)):
        return rows
    up = [r for r in rows if r[0] in first]
    rest = [r for r in rows if r[0] not in first]
    i = next(n for n, r in enumerate(rest) if r[0] in before)
    return rest[:i] + up + rest[i:]


for _s, _c in list(SUITES.items()):
    if "rows" in _c:
        SUITES[_s] = dict(_c, rows=_prio_first(_c["rows"], PRIO_0101_ROWS, SPR_ROWS))
# Submit views (user, 2027-01-01 ~15:05: "yes, move Hy4.1 GSQ last and reorder TB 4.1"): `gpu_queue.py submit <suite>@<view>`
# sends the part of a suite's built file whose rows are in QUEUE_VIEWS[view], at that place in the submit list; the plain <suite>
# submitted with it keeps the other rows. Queue labels, job names and specs stay those of the suite, so a view only moves specs in
# the launch order (verify rules.QUEUE_ORDER tiers "cov3a-low", "tb41-top", "tb41-gsq"):
# - top10: the 10 best-ranked local rows of the live index (2027-01-01 ~15:10): their TB 4.1 (cov3-tb41-pi, rep2/3cov3-tb41-pi)
#   comes right after the ranked rows' DeepSWE / TB 2.1 / AutomationBench repeats (cov3a) and before ...
# - low: ... the repeats of the rows unranked or ranked below the top ~20 (cov3a-low); the other TB 4.1 follows them (cov3b);
# - gsq: the Hy4.1-flash GSQ-RCO rows' TB 4.1, last, after their attempts on the other benchmarks (new1229, cov3gsq), which now
#   come after all other TB 4.1 (the 12-29 order: "... > all TB 4.1 > rest > new tier").
TOP10_0101_ROWS = ("dsf-q2kxl-max", "dsf-iq1s-max", "nemoflash-mxfp4", "nemoexl3-3p12", "nemoexl3-2p12", "nemogsq-iq2xxs-max",
                   "hy41f-int4", "muse15ora-2p5v2", "muse15gsq-iq3s", "muse15meta-nvfp4")
LOW_0101_ROWS = ("gemma426-q4kxl", "gemma426qat-q4kxl", "ornith15-q4km", "bonsai25-q20", "minicpm5-q4km", "sparkx26-q4km",
                 "ling3t-q6k")
QUEUE_VIEWS = {"top10": TOP10_0101_ROWS, "low": LOW_0101_ROWS, "gsq": tuple(COV3_NEW_GSQ)}
for _s, _c in list(SUITES.items()):
    _r = _c.get("rows", ROWS)
    if any(k.startswith(LAST_ROWS) for k, _, _ in _r):
        SUITES[_s] = dict(_c, rows=[r for r in _r if not r[0].startswith(LAST_ROWS)] + [r for r in _r if r[0].startswith(LAST_ROWS)])


def parse_settings(s: str) -> dict[str, str]:
    out = {}
    for tok in s.split():
        k, v = tok.split("=", 1)
        out[k] = v.replace("|", " ")
    return out
