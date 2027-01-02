"""Select DeepSWE and Terminal-Bench runs in scoring order for the boards and index."""

import json
import re
from pathlib import Path

from harbor_hf import models
from harbor_hf.run_index import RunIndex

ROOT = Path(__file__).resolve().parents[2]

BOARDS = {
    "tb21": dict(benchmark="terminal-bench-2-1", exclude=["install-windows-3.11"], total=88, min_scored=85,
                 suites=["tb21-pi", "tb21-pi-fix", "tb21-pilot2-pi", "new2-tb21-pi", "nemo-tb21-pi", "mag-tb21-pi",
                            "metanv-tb21-pi", "n3nemo-tb21-pi", "lfm3-tb21-pi", "glm-tb21-pi", "ac2-tb21-pi", "n3-tb21-pi",
                            "apiglm-tb21-pi", "xh-tb21-pi", "nanb-tb21-pi", "req-tb21-pi", "nanbf16-tb21-pi", "nemogt-tb21-pi", "puli15-tb21-pi", "hy41-tb21-pi", "rq-tb21-pi", "n2-tb21-pi",
                            # Effort reruns at each model's top level (2026-12-27; queue_suites EFFORT_FAMILIES): rows
                            # <row>-max / <row>-xhigh, gated by SUITE_ROWS until published. The index then ranks them in
                            # place of their base rows (scripts/build_index_json.py supersede).
                            "effort-nemo-tb21-pi", "effort-dsf-tb21-pi", "effort-qwen4-tb21-pi", "effort-inkling-tb21-pi",
                            # Unsloth Dynamic v3.5 Qwen4 quants (user, 2026-12-28 ~17:40): gated by SUITE_ROWS until published.
                            "ud35-tb21-pi",
                            # New rows of 2026-12-29 (user, ~18:15: Hy4.1-flash GSQ-RCO, Gemma 4 31B): gated by SUITE_ROWS.
                            "new1229-tb21-pi",
                            # Ora 2.5bpw v2 (muse15ora-2p5v2; Space discussion #125, user 2026-12-30 ~17:30): gated by SUITE_ROWS.
                            "ora2-tb21-pi",
                            # Ora 1.9bpw-OR EXL3 (muse15ora-1p9or; user 2026-12-30, TabbyAPI build approved 2026-12-31 ~08:30):
                            # gated by SUITE_ROWS.
                            "ora19-tb21-pi",
                            # NemoChonk-Flash MXFP4 and Gemma 4 26B-A4B (nemoflash-mxfp4, gemma426-q4kxl; user 2026-12-30 ~17:50):
                            # gated by SUITE_ROWS.
                            "nfg-tb21-pi",
                            # NemoChonk-Nano EXL3 2.12 / 3.12 bpw and Gemma 4 26B-A4B QAT (nemoexl3-2p12, nemoexl3-3p12,
                            # gemma426qat-q4kxl; user 2026-12-31 ~13:15): gated by SUITE_ROWS.
                            "ngq-tb21-pi",
                            # Five Space-request rows (ornith15-q4km, bonsai25-q20, minicpm5-q4km, sparkx26-q4km,
                            # ling3t-q6k; user 2026-12-31 ~15:30): gated by SUITE_ROWS.
                            "spr-tb21-pi",
                            # Nemotron Labs Cascade 3 LayerFit-Q4_K_XL and GLM-5.3-Flash UD-Q2_K_XL (cascade3-lfq4kxl, glm53f-q2kxl;
                            # user 2026-12-31 ~15:15): gated by SUITE_ROWS.
                            "c3g-tb21-pi",
                            # NVIDIA Nemotron Labs Dory2.0 4B BF16 at 4 loops (dory2-4b-bf16-loop4; user 2026-12-31 ~14:50): gated
                            # by SUITE_ROWS.
                            "dory-tb21-pi",
                            # Ora Qwen4 3.5bpw v2 (qwen4ora-3p5; user 2026-12-31 ~17:45): gated by SUITE_ROWS.
                            "o35-tb21-pi",
                            # Ora Qwen4 2.6bpw v2 (qwen4ora-2p6v2; user 2027-01-01 ~20:30): gated by SUITE_ROWS.
                            "o26-tb21-pi",
                            # Basalt Muse-Glimmer-1.5-30B STQ and Strata Qwen4-35B-A3B Balanced (basalt-muse15-stq3p50,
                            # strata-qwen4-balanced; full rows 2027-01-02): gated by SUITE_ROWS.
                            "bsl-tb21-pi", "str-tb21-pi",
                            # Gemma 4 12B QAT Q4_0, Google's GGUF (gemma412qat-q40; user 2027-01-02 ~09:45): gated by SUITE_ROWS.
                            "g12q-tb21-pi",
                            # Mistral 5 Flash Preview through the API (api-nemoflash-preview, user 2026-12-29 ~18:45; PR #300):
                            # gated by SUITE_ROWS until its runs are complete and published.
                            "nfp-tb21-pi",
                            # Frontier API rows (api-opus56, api-gpt63astra; user 2027-01-02 ~14:35): hidden by default
                            # (hidden.FRONTIER_API_ROWS); gated by SUITE_ROWS until a check publishes them.
                            "fapi-tb21-pi"],
                 runs=lambda k: [f"tb21-pi-{k}", f"tb21-pi-{k}-fix"], r2=None,
                 # Rows a rerun replaced on this board (and in the index, which reads this board's rows): NemoChonk Unsloth
                 # quants rerun with the GGUF's own chat template (nemo-q8-gt / nemo-q4-gt, published 2026-12-25); the
                 # earlier runs used a template that dropped earlier reasoning.
                 retired={"nemo-q8", "nemo-q4"}),
    "tb41": dict(benchmark="terminal-bench", subset="terminal-bench-4.1-50.txt", total=50, min_scored=48,
                 # tb41-pv / tb41-pv2: the runs with the unconfined verifier (2026-12-19); tb41-pi / tb41-pi-r2
                 # graded with the confined one (localhost blocked) and are not used.
                 suites=["tb41-pv", "new2-tb41-pi", "nemo-tb41-pi", "nemo-tb41-max", "mag-tb41-pi", "tb41-1m",
                            "n3nemo-tb41-pi", "nemogt-tb41-pi", "hy41-tb41-pi", "gap-tb41-pi", "gapnanb-tb41-pi", "gap2-tb41-pi",
                            "gap3-tb41-pi", "ud35-tb41-pi",
                            # Top API rows at top effort (user, 2026-12-30 ~08:15; queue_suites APITOP_TB41): attempt 1
                            # apitop-tb41-pi-<row>, attempts 2-3 rep<n>-tb41-pi-<row>. Gated by SUITE_ROWS until complete.
                            "apitop-tb41-pi",
                            # TB 4.1 attempt 1 at max for the three DeepSeek-V4.1-Flash max rows (queue_suites FILL_1230_TB41; jobs
                            # gap3-tb41-pi-<row>) and, from the 3-attempt coverage of 2026-12-30 (user ~22:15; queue_suites
                            # COV3_TB41_A1), NemoChonk GSQ-RCO IQ2_XXS max and the rows added 2026-12-30 (jobs cov3-tb41-pi-<row>).
                            # Attempts 2-3 are rep<n>-tb41-pi-<row>. Gated by SUITE_ROWS until each row's attempt 1 is complete.
                            "fill1230-tb41-pi", "cov3-tb41-pi",
                            # Basalt / Strata TB 4.1 attempt 1 (queue_suites BSL_TB41_GATE / STR_TB41_GATE): gated by SUITE_ROWS.
                            "bsl-tb41-pi", "str-tb41-pi",
                            # Gemma 4 12B QAT TB 4.1 attempt 1 (queue_suites G12Q_TB41_GATE): gated by SUITE_ROWS.
                            "g12q-tb41-pi"],
                 # tb41-1m: DeepSeek API with a 1M window and 250k max output per response (user, 2026-12-20), 2 attempts
                 runs=lambda k: [f"tb41-pv-{k}"], r2=lambda k: "tb41-1m-api-dsf-2" if k == "api-dsf-1m" else
                 f"nemo-tb41-max2-{k}" if k.endswith("-max") else f"tb41-pv2-{k}",
                 # Later attempts (gpu_queue suites rep<n>-tb41-pi, 2026-12-26): attempt n reads rep<n>-tb41-pi-<row>, then its
                 # -fix[-<k>] reruns. Attempt 2 is the r2 run above where the row has one (every row queued so far).
                 repeats=lambda k, n: f"rep{n}-tb41-pi-{k}", max_attempts=3),
}
# Suites whose rows go on the board one by one, as each is published (the others are not reviewed yet).
SUITE_ROWS = {"n3-tb21-pi": {"muse15-q5km", "muse15-q5kxl", "muse15gsq-iq3s", "muse15gsq-iq3xxs", "muse15gsq-iq2s", "muse15gsq-iq2xs",
                              "dsfgsq-iq1m", "dsfgsq-iq1s", "dsfgsq-iq2xxs"},
              "req-tb21-pi": {"tcap-nvfp4", "giga4-q8", "giga4-q4km"},
              "puli15-tb21-pi": {"puli15"},  # Loyal Puli 1.5: its TB 2.1 run ended 2026-12-25 ~12:50 UTC
              # Hy4.1-flash INT4: TB 2.1 ended 2026-12-25 (archive uploaded 22:12); TB 4.1 (tb41-pv-hy41f-int4, 46/50, and its
              # rerun tb41-pv-hy41f-int4-fix) ended 2026-12-26 by 15:38 UTC
              "hy41-tb21-pi": {"hy41f-int4"}, "hy41-tb41-pi": {"hy41f-int4"},
              # Space requests #63 / #68 / #82 (2026-12-25)
              # (NemoChonk GSQ-RCO IQ3_S / IQ2_XXS: TB 2.1 ended 2026-12-26 02:20-03:05 UTC; Qwen4 Ora 2.6bpw ~07:52, 88/88;
              # Sabi-Noema-1.5 Q8_0 (#82): published 2026-12-26 15:38 check; NemoChonk GSQ-RCO IQ3_XXS / IQ2_S / IQ2_XS (queued
              # 2026-12-26 ~11:10): TB 2.1 ended 15:57-17:27 UTC, 88/88 each, their DeepSWE parts still running)
              "rq-tb21-pi": {"nemogsq-iq3s", "nemogsq-iq2xxs", "qwen4ora-2p6", "sabi15-q8", "nemogsq-iq3xxs", "nemogsq-iq2s",
                             "nemogsq-iq2xs", "muse15ora-3p1", "muse15ora-2p5",  # Muse 1.5 Ora: TB 2.1 ended 2026-12-27 before 03:38 UTC
                             # AtomicChat Hy4.1-flash Uncensored: TB 2.1 88/88 (ended 12-28), DeepSWE 8 parts + rq-deepswe-pi-fix
                             # (ended 12-28 ~18:30); published at the 2026-12-29 03:38 check.
                             "hy41acu-adq5q4"},
              # Neutrino-2 (queued 2026-12-26 ~11:40): its TB 2.1 run (n2-tb21-pi-neutrino2) ended 2026-12-27 by 18:38 UTC
              # (87 of 88 scored); published at the 18:38 check. Its DeepSWE run was stopped early (user, 09:20): unranked.
              "n2-tb21-pi": {"neutrino2"},
              # Effort reruns (2026-12-27): rows go on the board as each is published. DeepSeek API at max (api-dsf-max;
              # TB 2.1 + its 429 fix ended 23:40, DeepSWE parts + fixes 00:11) and Qwen4 API at xhigh (api-qwen4-xhigh2;
              # DeepSWE 22:50, TB 2.1 00:47): published at the 2026-12-28 00:38 check. NemoChonk MXFP4 at max (nemo-mxfp4-max;
              # DeepSWE parts ended 01:22, 110/113 graded; TB 2.1 01:29) and Inkling API at xhigh (api-inkling-xhigh; DeepSWE
              # 23:02, 111/113; TB 2.1 01:46): published at the 2026-12-28 03:38 check. NemoChonk UD-Q4_K_XL at max
              # (nemo-q4-gt-max; TB 2.1 88/88 after effort-nemo-tb21-pi-fix, DeepSWE parts ended by 08:08, 110/113 graded):
              # published at the 2026-12-28 09:38 check. NemoChonk UD-Q8_K_XL at max (nemo-q8-gt-max; TB 2.1 89/89, DeepSWE parts
              # + effort-nemo-deepswe-pi-fix 113/113 graded): published at the 2026-12-28 15:38 check.
              # 2026-12-30 ~21:40 (user ~21:15, provisional rows; queue_suites PROV_1230_ROWS): NemoChonk GSQ-RCO IQ2_XXS at max
              # (nemogsq-iq2xxs-max; DeepSWE 112/112/110 graded, TB 2.1 88/88/87 over three attempts, AutomationBench 3 at max) was
              # never added: it joins here and replaces the provisional nemogsq-iq2xxs (high) when the next check publishes.
              "effort-nemo-tb21-pi": {"nemo-mxfp4-max", "nemo-q4-gt-max", "nemo-q8-gt-max", "nemogsq-iq2xxs-max"},
              # DeepSeek GSQ-RCO IQ1_M at max (dsfgsq-iq1m-max; TB 2.1 run launched 12-28 17:48, 86/88 scored; DeepSWE parts ended by
              # the 12-29 12:38 check, 113/113 graded): published at that check.
              # DeepSeek UD-Q2_K_XL at max (dsf-q2kxl-max; TB 2.1 run ended 12-28, DeepSWE parts + effort-dsf-deepswe-pi-dsf-q2kxl-max-fix
              # 111/113 graded, the fix ended 12-29 ~16:40): published at the 2026-12-29 18:38 check.
              # DeepSeek UD-IQ1_S at max (dsf-iq1s-max; DeepSWE parts effort-dsf-deepswe-pi-dsf-iq1s-max-1..4 ended 12-30 by 09:05,
              # 112/113 graded): published at the 2026-12-30 09:38 check.
              "effort-dsf-tb21-pi": {"api-dsf-max", "dsfgsq-iq1m-max", "dsf-q2kxl-max", "dsf-iq1s-max"},
              # Qwen4 Swift FP8 at xhigh (swift-fp8-xhigh; TB 2.1 ended 12-28, DeepSWE parts + effort-qwen4-deepswe-pi-fix2 111/113
              # graded, the fix ended 20:18): published at the 2026-12-28 21:38 check.
              # 2026-12-30 ~21:40 (user ~21:15, provisional rows; queue_suites PROV_1230_ROWS): Inkling 2 Mini UD-Q4_K_XL at xhigh
              # (inkling-q4-xhigh; attempt 1 DeepSWE 110/113 graded, TB 2.1 88/88; attempts 2-3 queued as rep{2,3}prov-*) joins and
              # replaces the provisional inkling-q4 (high) when the next check publishes. Qwen4 NVFP4 at xhigh (nvfp4-xhigh) waits
              # for its DeepSWE attempt-1 fix (108/113 graded; prov1230-deepswe-pi-a1): the check that sees >= 110 adds it.
              "effort-qwen4-tb21-pi": {"api-qwen4-xhigh2", "swift-fp8-xhigh"},
              "effort-inkling-tb21-pi": {"api-inkling-xhigh", "inkling-q4-xhigh"},
              # Unsloth Dynamic v3.5 Qwen4 quants (queued 2026-12-28 ~18:00, user request): rows join as each is published.
              # UD-IQ2_XS: TB 2.1 ended 2026-12-29 ~12:00 (89/89 scored), DeepSWE 110/113 graded: published at the 12:38 check.
              # UD-IQ3_S (DeepSWE 111/113 graded with ud35-deepswe-pi-qwen4ud35-iq3s-fix, ended ~14:35) and UD-Q4_K_XL (DeepSWE
              # 112/113): TB 2.1 ended by 14:08; published at the 15:38 check.
              # TB 4.1 attempt 1: UD-IQ2_XS joins at the 2026-12-31 15:38 check (ud35-tb41-pi cut at 46/50 by the 24 h limit, its
              # 4 unscored tasks rerun as tb41-res-qwen4ud35-iq2xs-fix, ended 15:33: 50/50 scored).
              # UD-IQ3_S: its attempt 1 (ud35-tb41-pi-qwen4ud35-iq3s) hit the 24 h limit 2027-01-01 11:46, its unscored tasks rerun
              # as tb41-res-qwen4ud35-iq3s-fix (ud35b-tb41-res-fix); listed from the 2027-01-01 15:38 check so the board reads both
              # (running / incomplete until >= 48/50 scored, like any first attempt).
              "ud35-tb21-pi": {"qwen4ud35-iq2xs", "qwen4ud35-iq3s", "qwen4ud35-q4kxl"},
              "ud35-tb41-pi": {"qwen4ud35-iq2xs", "qwen4ud35-iq3s"},
              # TB 4.1 attempt 1 of the DeepSeek max rows (fill1230) and of the 3-attempt coverage rows (cov3, 2026-12-30 ~22:15):
              # a check adds each row once its attempt 1 has >= 48/50 scored and ended. Added at the 2027-01-02 09:38 check:
              # dsf-q2kxl-max (gap3-tb41-pi, 50/50; attempt 2 also complete), dsfgsq-iq1m-max (gap3-tb41-pi, 50/50) and
              # nemoflash-mxfp4 (cov3-tb41-pi, 48/50). Each replaces its model's lower-effort row on the board (effort policy).
              "fill1230-tb41-pi": {"dsf-q2kxl-max", "dsfgsq-iq1m-max"}, "cov3-tb41-pi": {"nemoflash-mxfp4"},
              # New rows of 2026-12-29 (queued ~18:30, user request): rows join as each is published. Gemma 4 31B (user
              # 2026-12-30 ~12:30: "Gemma 4 can be on the plots"): TB 2.1 ended 12-29 (board: UD-Q4_K_XL 40.9, 88/88; UD-IQ3_XXS 28.7, 87/88);
              # gemma4-iq3xxs is hidden at the filter level (hidden.py); published at the 2026-12-30 12:38 check.
              "new1229-tb21-pi": {"gemma4-q4kxl", "gemma4-iq3xxs"},
              # Ora 2.5bpw v2 (muse15ora-2p5v2, queued 2026-12-30 ~17:45, user request, Space discussion #125): joins when a check
              # publishes it (DeepSWE >= 110/113 graded, TB 2.1 >= 85/88 scored). Published at the 2026-12-31 03:38 check:
              # DeepSWE attempt 1 113/113 graded with ora2-deepswe-pi-muse15ora-2p5v2-fix (PR #397); TB 2.1 attempt 1 is
              # rep3-tb21-pi-muse15ora-2p5 (TB21_ATTEMPT_RUNS).
              "ora2-tb21-pi": {"muse15ora-2p5v2"},
              # Ora 1.9bpw-OR EXL3 (muse15ora-1p9or, queued 2026-12-31 after its probe): joins when a check publishes it
              # (DeepSWE >= 110/113 graded, TB 2.1 >= 85/88 scored). Published at the 2026-12-31 18:38 check: DeepSWE attempt 1
              # 111/113 graded (ora19-deepswe-pi-muse15ora-1p9or-1..4), TB 2.1 attempt 1 88/88 scored (ora19-tb21-pi-muse15ora-1p9or).
              "ora19-tb21-pi": {"muse15ora-1p9or"},
              # NemoChonk-Flash MXFP4 (nemoflash-mxfp4) and Gemma 4 26B-A4B UD-Q4_K_XL (gemma426-q4kxl), queued 2026-12-30 ~18:30
              # (user ~17:50): join when a check publishes them (DeepSWE >= 110/113 graded, TB 2.1 >= 85/88 scored).
              # gemma426-q4kxl published at the 2026-12-31 12:38 check: DeepSWE attempt 1 112/113 graded
              # (nfg-deepswe-pi-gemma426-q4kxl-1..4), TB 2.1 attempt 1 89/89 scored (nfg-tb21-pi-gemma426-q4kxl).
              # nemoflash-mxfp4 published at the 2027-01-01 00:38 check: DeepSWE attempt 1 113/113 graded
              # (nfg-deepswe-pi-nemoflash-mxfp4-1..4 + nfg-deepswe-pi-nemoflash-mxfp4-fix), TB 2.1 attempt 1 complete
              # (nfg-tb21-pi-nemoflash-mxfp4); its AutomationBench attempt 1 is still running, so the index lists it unranked.
              "nfg-tb21-pi": {"gemma426-q4kxl", "nemoflash-mxfp4"},
              # NemoChonk-Nano EXL3 2.12 / 3.12 bpw and Gemma 4 26B-A4B QAT UD-Q4_K_XL, queued 2026-12-31 after their probes (user
              # ~13:15): join when a check publishes them (DeepSWE >= 110/113 graded, TB 2.1 >= 85/88 scored).
              # nemoexl3-2p12 and nemoexl3-3p12 published at the 2027-01-01 03:38 check: DeepSWE attempt 1 110/113 and 111/113
              # graded (ngq-deepswe-pi-nemoexl3-<row>-1..4), TB 2.1 attempt 1 complete (ngq-tb21-pi-nemoexl3-<row>, ended 01:30 and
              # 03:30). gemma426qat-q4kxl (DeepSWE attempt 1 stopped by the user: no index entry) joins the TB boards once its TB 2.1 ends.
              # gemma426qat-q4kxl published on the TB 2.1 board at the 2027-01-01 06:38 check (ngq-tb21-pi-gemma426qat-q4kxl ended;
              # no DeepSWE attempt, so no index entry).
              "ngq-tb21-pi": {"nemoexl3-2p12", "nemoexl3-3p12", "gemma426qat-q4kxl"},
              # The five Space-request rows, queued 2026-12-31 after their probes (user ~15:30): join when a check publishes them
              # (DeepSWE >= 110/113 graded, TB 2.1 >= 85/88 scored). ornith15-q4km's DeepSWE attempt 1 is published at the 2027-01-01
              # 12:38 check (spr-deepswe-pi-ornith15-q4km-1..4 + -fix, 112/113 graded); it needs this entry for its DeepSWE row's runs.
              # Its TB 2.1 row joins that board once spr-tb21-pi-ornith15-q4km ends (the check's board filter keeps unfinished rows off).
              # minicpm5-q4km, sparkx26-q4km, ling3t-q6k (2027-01-01 ~14:05): DeepSWE stopped and set to 0 by the user
              # (DEEPSWE_UNGRADED_AS_FAILED below), so their DeepSWE rows are complete by that rule and join now; their TB 2.1
              # rows join that board once their spr-tb21-pi runs end (the check's board filter), the index once AB is in.
              # bonsai25-q20 (2027-01-02 00:38 check): DeepSWE attempt 1 (spr-deepswe-pi-bonsai25-q20-1..4, ended 2027-01-01 by
              # 12:48) is 112/113 graded and its TB 2.1 run (spr-tb21-pi-bonsai25-q20) ended 23:35: both boards now, the index once
              # AutomationBench is in.
              "spr-tb21-pi": {"ornith15-q4km", "minicpm5-q4km", "sparkx26-q4km", "ling3t-q6k", "bonsai25-q20"},
              # Nemotron Labs Cascade 3 30B-A3B LayerFit-Q4_K_XL and GLM-5.3-Flash UD-Q2_K_XL, queued 2026-12-31 after their probes
              # (user ~15:15): join when a check publishes them (DeepSWE >= 110/113 graded, TB 2.1 >= 85/88 scored).
              # glm53f-q2kxl published on the TB 2.1 board at the 2027-01-01 12:38 check (c3g-tb21-pi-glm53f-q2kxl ended 09:00). Its
              # DeepSWE attempt 1 was 109/113 graded (4 tasks unscored) until its fix (c3g-deepswe-pi-glm53f-q2kxl-fix, ended
              # 2027-01-01 19:18): 111/113, so its DeepSWE row joins at the 21:38 check. cascade3-lfq4kxl's DeepSWE attempt 1
              # (c3g-deepswe-pi-cascade3-lfq4kxl-1..4, the last part ended 19:10) is 111/113 graded: it joins at the same check and
              # needs this entry for its DeepSWE row's runs. Its TB 2.1 row joins that board once c3g-tb21-pi-cascade3-lfq4kxl
              # ends (the check's board filter keeps unfinished rows off), the index once TB 2.1 and AutomationBench are complete.
              "c3g-tb21-pi": {"glm53f-q2kxl", "cascade3-lfq4kxl"},
              # NVIDIA Nemotron Labs Dory2.0 4B BF16 at 4 loops, queued 2026-12-31 after its probe (user ~14:50): joins when a check
              # publishes it (DeepSWE >= 110/113 graded, TB 2.1 >= 85/88 scored). Its DeepSWE was stopped and set to 0 by the user
              # (2027-01-01 ~16:40, DEEPSWE_UNGRADED_AS_FAILED below), so its DeepSWE row is complete by that rule and joins now; its
              # TB 2.1 row joins that board once dory-tb21-pi ends (the check's board filter), the index once AB is in.
              "dory-tb21-pi": {"dory2-4b-bf16-loop4"},
              # Ora Qwen4 3.5bpw v2, queued 2026-12-31 after its probe (user ~17:45): joins when a check publishes it
              # (DeepSWE >= 110/113 graded, TB 2.1 >= 85/88 scored). Its DeepSWE attempt 1 (o35-deepswe-pi-qwen4ora-3p5-1..4,
              # ended 2027-01-01 by 19:42) is 112/113 graded: it joins the DeepSWE board at the 21:38 check and needs this entry
              # for its runs. Its TB 2.1 row joins that board once o35-tb21-pi-qwen4ora-3p5 ends (the check's board filter).
              "o35-tb21-pi": {"qwen4ora-3p5"},
              # Ora Qwen4 2.6bpw v2, queued 2027-01-01 (user ~20:30): joins when a check publishes it (DeepSWE >= 110/113
              # graded, TB 2.1 >= 85/88 scored). Its DeepSWE attempt 1 (o26-deepswe-pi-qwen4ora-2p6v2-1..4, ended 2027-01-02 by
              # 08:45) is 111/113 graded: it joins the DeepSWE board at the 09:38 check and needs this entry for its runs. Its TB 2.1
              # row joins that board once o26-tb21-pi-qwen4ora-2p6v2 ends (the check's board filter), the index once TB 2.1 and
              # AutomationBench are complete.
              "o26-tb21-pi": {"qwen4ora-2p6v2"},
              # Basalt / Strata full rows, queued 2027-01-02 (coordinator, user delegated): each joins when a check publishes
              # it (DeepSWE >= 110/113 graded, TB 2.1 >= 85/88 scored); TB 4.1 once its attempt 1 is complete (>= 48/50).
              "bsl-tb21-pi": set(), "str-tb21-pi": set(), "bsl-tb41-pi": set(), "str-tb41-pi": set(),
              # Gemma 4 12B QAT Q4_0 (gemma412qat-q40), queued 2027-01-02 (user ~09:45): joins when a check publishes it (DeepSWE
              # >= 110/113 graded, TB 2.1 >= 85/88 scored); TB 4.1 once its attempt 1 is complete (>= 48/50).
              "g12q-tb21-pi": set(), "g12q-tb41-pi": set(),
              # Mistral 5 Flash Preview (api-nemoflash-preview): CPU API runs launched 12-29 ~18:50. Attempt 1 complete at the
              # 2026-12-29 21:38 check (TB 2.1 89/89 scored; DeepSWE >= 110/113 graded with nfp-deepswe-pi-...-fix;
              # AutomationBench 300/300): published then. Attempts 2-3 count as their runs and fixes complete (index rules).
              "nfp-tb21-pi": {"api-nemoflash-preview"},
              # Frontier API rows (Claude Opus 5.6, GPT-6.3-Astra; user 2027-01-02 ~14:35), launched by hand
              # (scripts/frontier_api.py): each joins, hidden by default, when a check publishes it (DeepSWE >= 110/113
              # graded, TB 2.1 >= 85/88 scored).
              "fapi-tb21-pi": set(),
              # TB 4.1 for the top API rows at top effort (user, 2026-12-30 ~08:15; CPU runs launched by hand): a row joins
              # once its first attempt is complete (>= 48/50 scored) and published by a check. api-glm54's attempt 1 is
              # gap-tb41-pi (already on the board); its attempts 2-3 are read as rep<n>-tb41-pi-api-glm54.
              # DeepSeek API at max (attempt 1 49/50 scored, ended 12-30) and Mistral 5 Flash Preview (48/50 scored, ended
              # 12-30): published at the 2026-12-30 15:38 check. Qwen4 API at xhigh: attempt 1 ended at 46/50 scored (4 sandbox
              # OOM kills); its fix tb41-pv-api-qwen4-xhigh2-fix (queue_suites apitop-tb41-pi-fix) brought it to >= 48.
              "apitop-tb41-pi": {"api-dsf-max", "api-nemoflash-preview", "api-qwen4-xhigh2"}}

# Rows whose DeepSWE tasks left ungraded count as failed (0), so their DeepSWE score is over all 113 tasks: {row key: why}.
# Read by scripts/build_index_json.py (such a row is ranked: its DeepSWE coverage is complete by this rule, so the 110-task
# minimum does not apply; TB 2.1's still does; rank_exception says why) and scripts/grade_results_json.py (the DeepSWE
# board row). A user decision per row, never a default.
# neutrino2 (user, 2026-12-28: "Give it a score of 0 and include it in the index"): its DeepSWE run was stopped early by
# the user's decision on 2026-12-27 with 52 of 113 tasks graded, none passed; n2-deepswe is off the queue for good.
# minicpm5-q4km, sparkx26-q4km, ling3t-q6k (user, 2027-01-01 ~14:05: "Just set a score of 0 for those small models, no point
# in running them on the entire DeepSWE if you think they'll end up with 0"): small models (weights <= ~16 GB) whose attempt 1
# ran on under the small-model exemption at about 0%. Their attempt-1 parts were stopped and cancelled at ~14:20 (stop list,
# then queue_suites.OFF_KEYS, with their DeepSWE attempts 2-3); two trials passed before the stop, so those rows score 1 of 113.
# dory2-4b-bf16-loop4 (user, 2027-01-01 ~16:40: "yes, set Dory 2's DeepSWE to 0 too"): the same, for Dory2.0 4B at 4 loops;
# its attempt-1 and attempt-2 parts were stopped and cancelled at ~17:25 (its partial attempt 2, 21 graded, is too short to count).
# build_index_json gives these rows a DeepSWE run-to-run interval of zero width: the score is set by this decision, not
# measured over full attempts (their task-sampling interval, Wilson over 113, stays in deepswe_task_ci_*).
DEEPSWE_ZERO_0101 = {
    "minicpm5-q4km": (71, 1),   # (tasks graded, passed) when the run was stopped
    "sparkx26-q4km": (62, 1),
    "ling3t-q6k": (95, 0),
    "dory2-4b-bf16-loop4": (47, 0),   # attempt 1 when its parts were cancelled (2027-01-01 ~17:25)
}
# gemma412qat-q40 (user, 2027-01-02 ~10:00: "You can already cancel it's DeepSWE run, set it to 0"): Gemma 4 12B QAT Q4_0, a
# small model (6.98 GB file) like the Gemma 4 rows above; its DeepSWE is set to 0 before any task ran (g12q-deepswe-pi never
# submitted: queue_suites.OFF_KEYS), so all 113 tasks count as failed.
DEEPSWE_ZERO_0102: dict[str, str] = {
    "gemma412qat-q40": "DeepSWE set to 0 by the user (2027-01-02) before it ran: a small model; all 113 tasks are counted "
                       "as failed.",
}
DEEPSWE_UNGRADED_AS_FAILED: dict[str, str] = {
    "neutrino2": "DeepSWE scored 0: the run was stopped early at 52 of 113 tasks graded with 0 passed; the remaining "
                 "61 tasks are counted as failed.",
    **{k: f"DeepSWE stopped early and set to 0 by the user (2027-01-01): a small model at about 0%, stopped at {g} of 113 "
          f"tasks graded with {p} passed; the remaining {113 - g} tasks are counted as failed."
       for k, (g, p) in DEEPSWE_ZERO_0101.items()},
    **DEEPSWE_ZERO_0102,
}

# AutomationBench set to 0 and stopped (coordinator 2027-01-02, on the user's "Do what you think is best"; the AB counterpart
# of DEEPSWE_ZERO_0101): ling3t-q6k, a small model (Ling-3.0-tiny Q6_K) whose attempt 1 finished all 300 tasks.
# Its attempts 2-3 (ab-pi-rep2cov3 / ab-pi-rep3cov3) were stop-listed before they started, then put in queue_suites.OFF_KEYS.
# build_index_json sets its index AB score to 0.0 with a run-to-run interval of zero width (the score is set by this decision,
# not measured over full attempts) and keeps its AB attempts out of the pooled run-to-run sd; the AB board shows the measured
# attempt as it is. Reason per row, shown with the score (index.json ab_zero).
AB_ZERO_0102: dict[str, str] = {
    "ling3t-q6k": "AutomationBench set to 0 and stopped (2027-01-02): a small model; attempt 1 complete, attempts 2-3 not run.",
}

COUNTS = ("A trial without a reward counts 0 if the model ran out of time, context or output; after an infrastructure "
          "failure (sandbox, model server, verifier) the task is ungraded and left out of the mean.")
# Runs launched outside the queue files (the first Qwen4 TB 2.1 pilot run): suite -> [(key, job name, entry)].
EXTRA = {"tb41-1m": [("api-dsf-1m", "tb41-1m-api-dsf-1", {"key": "api-dsf-1m", "flavor": "cpu-basic",
         "env": {"MODEL_ID": "deepseek-ai/DeepSeek-V4.1-Flash-1214", "PROVIDER": "inferact-vllm", "N_CONCURRENT": "16",
                 "JOB_NAME": "tb41-1m-api-dsf-1"}})],
         "tb21-pilot2-pi": [("qwen4-q8-0", "tb21-pilot2-pi-qwen4-q8-0", {"key": "qwen4-q8-0", "flavor": "rtx-pro-6000",
         "env": {"GGUF_REPO": "unsloth/Qwen4-35B-A3B-GGUF", "GGUF_QUANT": "Q8_0", "N_CONCURRENT": "4"}})]}
# Row keys of the Qwen4 pilot suite (tb21-pilot2-pi-<key>) -> board row key.
PILOT_KEYS = {"qwen4-q8-0": "qwen4-q8", "qwen4-ud-q4-k-xl": "qwen4-q4", "qwen4-ud-iq1-s": "qwen4-iq1"}


def suite_entries(suite):
    """The suite's queue entries: queue/<suite>.json where it was built, else (a fresh clone: queue/ is not
    committed) the same rows from queue_suites.SUITES. Fix suites only rerun rows of the other suites.
    A row split over parts (models.yaml `parts`) gives one entry per part, keys <row>-1..<parts>, as the queue file
    has them (queue_build.plan_parts); queue_rows folds them back into one row that reads every part. Without this a
    fresh clone read the DeepSeek GSQ-RCO rows of n3-tb21-pi as one run that does not exist (TB 2.1 0/88, 2026-12-28)."""
    f = ROOT / "queue" / f"{suite}.json"
    if f.exists():
        return json.loads(f.read_text())
    from scripts import queue_suites
    cfg = queue_suites.SUITES.get(suite)
    if cfg is None or cfg.get("fix"):
        return []
    out = []
    for key, settings, parts in cfg.get("rows", queue_suites.ROWS):
        env = queue_suites.parse_settings(settings)
        if cfg.get("job_prefix") and parts == 1:  # jobs named as another suite's (queue_build.plan_parts): fill1230-tb41-pi
            env = dict(env, JOB_NAME=f"{cfg['job_prefix']}-{key}")
        flavor = env.get("JOB_FLAVOR", "cpu-basic" if "MODEL_ID" in env else "h200")
        for i in range(parts):
            out.append({"key": key + (f"-{i + 1}" if parts > 1 else ""), "env": env, "flavor": flavor})
    return out


# Rows whose run was split over parts (models.yaml `parts`, e.g. the DeepSeek GSQ-RCO rows of n3-tb21-pi: queue keys
# <row>-1..4, jobs <suite>-<row>-1..4): row key -> number of parts. queue_rows fills it; first_attempt_runs reads all parts.
PARTED = {}


def queue_rows(cfg):
    """(row key, first run name, queue entry) for every row of the board's suites, in queue order. A row split over
    parts is one row; its first run name is then the job name without the part number. Rows in the board's `retired`
    set are left out."""
    out, seen = [], set()
    for suite in cfg["suites"]:
        for e in suite_entries(suite) + [e for _, _, e in EXTRA.get(suite, [])]:
            key = PILOT_KEYS.get(e["key"], e["key"])
            m = re.match(r"(.+)-(\d+)$", key)
            parts = models.load().get(m.group(1), {}).get("parts", 1) if m else 1
            if parts > 1:
                key = m.group(1)
                if not (suite in SUITE_ROWS and key not in SUITE_ROWS[suite]):
                    PARTED[key] = parts
            if key in seen or key in cfg.get("retired", ()) or (suite in SUITE_ROWS and key not in SUITE_ROWS[suite]):
                continue
            seen.add(key)
            name = e["env"].get("JOB_NAME") or f"{suite}-{e['key']}"
            name = name.removesuffix("-fix")
            out.append((key, name[:-len(m.group(2)) - 1] if parts > 1 else name, e))
    return out


# TB 2.1 runs moved between rows, by attempt: {row key: {attempt: [run names, in scoring order]}}; an attempt not listed is read
# as usual, an empty list reads nothing. 2026-12-30 ~21:40 (user ~21:15, "Yes to both"; Space discussion #125): job logs show
# that the old Ora 2.5bpw row's TB 2.1 attempt 3 (rep3-tb21-pi-muse15ora-2p5, job 6b3343a3, 12-29 05:22) downloaded the v2 file
# (a3a81973), not the 58f7004c file the row is pinned to. It moves to muse15ora-2p5v2 as that row's attempt 1; the v2 row's own
# ora2-tb21-pi run becomes its attempt 2, and a later rep3-tb21-pi-muse15ora-2p5v2 its attempt 3. The old row keeps attempts 1-2.
# The AutomationBench counterpart is build_ab_json.ATTEMPT_RUNS.
TB21_ATTEMPT_RUNS = {
    "muse15ora-2p5": {3: []},
    "muse15ora-2p5v2": {1: ["rep3-tb21-pi-muse15ora-2p5", "rep3-tb21-pi-muse15ora-2p5-fix"],
                        2: ["ora2-tb21-pi-muse15ora-2p5v2", "ora2-tb21-pi-muse15ora-2p5v2-fix"],
                        3: ["rep3-tb21-pi-muse15ora-2p5v2", "rep3-tb21-pi-muse15ora-2p5v2-fix"]},
}


def first_attempt_runs(board, key, first):
    """Names of the runs that make up a row's first attempt, in scoring order (the last run that scored a task
    wins). Not every name exists for every row."""
    if board == "tb21" and 1 in TB21_ATTEMPT_RUNS.get(key, {}):
        return list(TB21_ATTEMPT_RUNS[key][1])
    runs = [first] + [x for x in BOARDS[board]["runs"](key)[1:] if x != first]
    if first.startswith("tb21-pilot2-") or first.startswith(("new2-", "nemo-", "mag-", "metanv-", "n3nemo-", "lfm3-", "glm-", "ac2-", "n3-", "apiglm-", "xh-", "nanb-", "req-", "puli15-", "hy41-", "rq-", "effort-", "ud35-", "new1229-", "nfp-", "ora2-", "nfg-", "ora19-", "ngq-", "spr-", "c3g-", "dory-", "o35-", "o26-", "bsl-", "str-", "g12q-", "fapi-")):
        firsts = [f"{first}-{i}" for i in range(1, PARTED[key] + 1)] if key in PARTED else [first]
        runs = list(firsts)
        # 2026-12-24: unscored TB 2.1 tasks of these suites rerun as <first>-fix (gpu_queue <suite>-fix), read last.
        if "tb21" in first:
            runs += [f"{x}-fix" for x in firsts]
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
        # (gpu_queue suite tb41-pv-fix); a second rerun of the tasks still unscored is tb41-pv-<row>-fix-2, read after it
        # (gpu_queue suite hy41-tb41-pi-fix2, 2026-12-26), and so on.
        runs += [f"tb41-pv-{c}-fix{n}" for c in cs for n in ("", "-2", "-3")]
    return runs


# Runs of a row's first DeepSWE attempt, in scoring order (PLAN.md: "Always score with the explicit documented run
# order"; alphabetical order lets an older deepswe40-pi result win). {k} is the row key; [n] an optional -<part>.
DEEPSWE_ATTEMPT1 = [
    "deepswe40-pi-{k}[n]", "deepswe40-pi-{k}-fix",
    "deepswe-rest-pi-{k}[n]", "deepswe-rest-pi-{k}-fix",
    "deepswe-pi-full-{k}[n]",
    "deepswe-pi-new-{k}[n]", "deepswe-pi-new-{k}-fix",
    "new2-deepswe-pi-{k}[n]", "new2-deepswe-pi-{k}-fix",
    *(f"{s}-deepswe-pi-{{k}}{x}" for s in ("nemo", "mag", "n3", "n3nemo", "metanv", "lfm3", "ac2", "glm", "req", "puli", "puli15", "apiglm", "xh", "nanb", "nemogt", "hy41", "rq", "n2",
                                                 "effort-nemo", "effort-dsf", "effort-qwen4", "effort-inkling", "ud35", "new1229", "nfp", "ora2", "nfg", "ora19", "ngq", "spr", "c3g", "dory", "o35", "o26", "bsl", "str", "g12q", "fapi")
      for x in ("[n]", "-fix[n]")),
    "deepswe-pi-mig-{k}[n]", "deepswe-pi-migfix-{k}-fix[n]",
    "peg-deepswe-pi-{k}-fix[n]",  # reruns of trials cut short by an unparsable reply: replace the earlier trial
]


# Each run is followed by the automatic reruns of its crashed tasks, <run>-auto<n> (scripts/auto_rerun.py).
def deepswe_runs(key: str, attempt: int, runs: RunIndex) -> list[str]:
    if attempt == 1:
        return runs.with_reruns(runs.expand(DEEPSWE_ATTEMPT1, key))
    return runs.with_reruns(runs.expand([f"rep{attempt}-deepswe-pi-{{k}}[n]", f"rep{attempt}-deepswe-pi-{{k}}-fix[n]"], key))


def tb21_runs(key: str, first: str, attempt: int, runs: RunIndex) -> list[str]:
    if attempt != 1 and attempt in TB21_ATTEMPT_RUNS.get(key, {}):
        return runs.with_reruns([x for x in TB21_ATTEMPT_RUNS[key][attempt] if x in runs.names])
    if attempt == 1:
        return runs.with_reruns([x for x in first_attempt_runs("tb21", key, first) if x in runs.names])
    return runs.with_reruns(runs.expand([f"rep{attempt}-tb21-pi-{{k}}[n]", f"rep{attempt}-tb21-pi-{{k}}-fix[n]"], key))
