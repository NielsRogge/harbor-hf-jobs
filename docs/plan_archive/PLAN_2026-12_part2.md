# PLAN.md archive, part 2: notes from 2026-12-28 ~13:45 UTC to 2026-12-30 ~05:30 UTC

Moved verbatim from PLAN.md on 2026-12-30, when PLAN.md was pruned (user, 2026-12-30: "We probably need to prune the
PLAN.md as it becomes too long"). Nothing below was edited; timestamps in code comments ("PLAN.md 2026-12-27 ...")
refer to these notes. Current rules: [../LEADERBOARD_RULES.md](../LEADERBOARD_RULES.md). Current state and newer notes:
[../../PLAN.md](../../PLAN.md).

---

### 2026-12-28 ~13:45 UTC: quant pruning, queue order (TB 4.1 last), top-effort repeats (controller 6b326756)
USER (~13:10): "I'm also wondering, we probably don't need to include every single quant, we can throw away low performing
ones/not close to Pareto frontier from it". (~13:15): "You can drop GigaChat4 and Neutrino-2. I hope also Nambeige is
included". (~13:35): "given that the index will consist of DeepSWE, TB 2.1 and AutomationBench, I'd move TB 4.1 evals to the
last in the priority list" and "we want repeated attempts of models on DeepSWE + TB 2.1 before we want repeated attempts on
AutomationBench (and TB 4.1 lastly)".
RULE (local ranked rows; API rows are reference only, no GPU runs): keep a row if (a) live top 30; (b) on or within 5 index
points of the index-vs-min-memory frontier (VRAM, unified for MLX; the page's stair frontier); (c) best row of its base model;
(d) within 5 points of the index-vs-agent-time or -cost frontier; (e) user-requested (Pulsar 1.5, Hy4.1 Uncensored). Scored
at the published (top-effort where it exists) index @ Space 857a7361, re-checked @ a3bde20b: same result at 3 and at 5 points:
93 local rows, 50 kept, 43 dropped (+ GigaChat4 x2 unranked) - applied at 5. User: GigaChat4 and Neutrino-2 dropped whatever
the rule says; Nanbeige4.3 bf16 kept (c), its AB attempt 1 running, attempts 2/3 queued; its Q8/Q4 rows dropped.
Per-row table: scratchpad pruned_1228.csv. Nearest dropped rows are 10.6-12.8 points off every frontier.
APPLIED (PR #227): scripts/queue_suites.py PRUNED_1228_ROWS (45) / PRUNED_1228 (228 PENDING specs: ab-pi-rest 9, ab-pi-eff
11, ab-pi-rep2/3 39+39, effort reruns 127, TB 4.1 gaps 3) in OFF_KEYS. Nothing cancelled: 30 running jobs of dropped rows
(ab-pi-rest 8, effort-qwen4-tb21 21, quasar-q8-xhigh DeepSWE 4 parts... see verify 2.4 INFO) finish; their DeepSWE twin parts
are pruned, so Qwen4-family twins stay provisional at high. Nothing removed from the Space. Est. saved ~2,610 H200-h + ~1,040
RTX-h (verify logic.spec_gpu_hours).
ORDER (PR #228, rules.QUEUE_ORDER, check 2.8): fixes (not TB 4.1) > AB coverage > ab-pi-eff > effort nemo/dsf/qwen4/inkling >
DeepSWE+TB 2.1 repeats (rep2/rep3 + new rep{2,3}top) > ab-pi-rep2 > ab-pi-rep3 > all TB 4.1 > rq-*. rep{2,3}top-{deepswe,
tb21}-pi: attempts 2 and 3 at the top effort for the 13 top-30 rows ranked by their effort twin (job names rep{n}-<bench>-pi-*;
~1,070 H200-h + ~680 RTX-h). Verify 2.2 accepts them only for top-30 base rows (PR #232).
12:38 CHECK ITEMS (PR #231): rq-rep2dsf-deepswe-pi-fix (30 unscored DeepSWE tasks, cpu-basic) launched 13:44 as
rep2-deepswe-pi-api-dsf-max-fix; rq-rep3dsf-deepswe-pi-fix (29 tasks) held by RQ_REP_DSF_SERIAL until it ends (one at a time;
~$4-6 each). Hy4.1 Uncensored TB 4.1 in gap3-tb41-pi (TB 4.1 stage); gap3-tb41-pi added to the TB 4.1 board suites.
nemo-q8-gt-max DeepSWE fix still first (running). gap2 nemogsq-iq2xs fix left for the 15:38 check.
SWAP: controller 6b326756de475a52db2f14f9 (dry 6b32672716600d2fc6ed0df5) replaced 6b3255bcde475a52db2ef327: READY 436 specs,
Sources retired, one controller, request ~186 KiB. After: H200 50/50, RTX 15/15, no other GPU flavors. verify worth: FAIL 0.
REMAINING (pending + half of live, GPU-h H200 / RTX): AB coverage 132/85, ab-eff 231/59, effort 693/389, index repeats
1,069/805, ab-rep2 529/648, ab-rep3 529/648, TB 4.1 141/367. ETAs (65 GPUs with RTX spill onto H200): AB attempt 1 for all
kept rows ~Dec 29 evening (last ab-pi-eff jobs launch within hours, ~24 h each); DeepSWE/TB 2.1 at 3 attempts for the top 30
~Dec 30-31; AB at 3 attempts ~Jan 1; TB 4.1 after.

### 2026-12-28 ~14:30 UTC: automatic reruns of crashed tasks merged OFF (PR #235, supersedes #93)

The user approved (~14:10): merge #93 with the feature switched off. #235 is #93 rebased by hand onto this branch. Nothing
changed in the running controller (6b326756) or the queue, and `AUTO_RERUN` is not set anywhere. Turning it on is **the
user's call**: at a controller handoff, `AUTO_RERUN=1 python scripts/consolidate_queue.py stage ...`, previewed first with
`python scripts/gpu_queue.py reruns CONTROLLER_ID` (docs/QUEUE_HANDOFF.md). With it on, ungraded tasks of ended jobs rerun
as `<job>-auto1`, then `-auto2`, and the builders read `-auto<n>` after the run. Safeguards (user-agreed):
(a) never a spec that costs money, i.e. an API row served by an inference provider (PROVIDER / OpenRouter / router env, a
non-local *BASE_URL, an api- key, or cpu-basic with no GPU); (b) never a spec that is off or held (OFF_KEYS incl. PRUNED_1228
and RQ_REP_DSF_SERIAL, PRUNED_1228_ROWS, RQ_1228, breadchonk, OFF_QUEUE, HOLD_ROWS unbound-q4km-xhigh), sent as
AUTO_RERUN_SKIP; no list, no reruns. Each rerun launches at its parent's queue position (TB 4.1 stays last) under the GPU caps.
Preview at merge (launched nothing): 3 reruns (gap2-tb41-pi nemogsq-iq2s 8 tasks, rq-tb21-pi hy41acu-adq5q4 1, ora-puli-tb21-pi
muse15ora-31bpw qemu-startup), 5 Puli 30B jobs HELD (no task finished), 1 skipped by (b) (ab-pi-rest__inkling-q8-xhigh).

### 2026-12-28 ~15:05 UTC: tied quants get no new work (TIED_1228, PR #238; controller 6b3279fa)
USER (~14:40, after the question about re-evaluating NemoChonk GSQ-RCO IQ2_S vs IQ2_XXS when they score the same): "yes,
apply the tied-quant rule".
RULE: for each pair of kept local ranked rows of one base model (across engines) where S needs less minimum memory than L
(VRAM; unified for MLX-only rows), L is DOMINATED when the bootstrap 95% CI (10k resamples of tasks) of the paired index
difference L - S over the tasks both graded (each task averaged over the attempts each row has; graded as build_index_json)
includes 0 or lies below it. Same effort only: two high rows awaiting their top-effort rerun = "provisional comparison"; a
top-effort row vs a high row = undecided, nothing dropped. Never dropped: best row of its model (rule (c) of the 13:45
pruning, results.json family), user-requested rows (Puli 1.5, Hy4.1 Uncensored, Nanbeige bf16v), rows on the memory frontier.
Data: live index.json (13:00) + traces as of ~14:45. 265 pairs: 98 dominated, 31 tied but L kept (exception), 125 L better,
11 undecided. Per-pair table: scratchpad tiedquant_1228.csv.
DROPPED (21 rows; nearest smaller quant that ties it, L - S [95% CI]):
- DeepSeek-V4.1-Flash (provisional, high): UD-IQ2_XXS by GSQ IQ2_XXS +1.26 [-2.84, 5.44]; GSQ IQ2_XXS by UD-IQ1_S -1.60
  [-5.36, 2.13].
- NemoChonk-Nano (provisional, high): UD-Q8_K_XL by GSQ IQ3_S +0.23 [-3.33, 3.70]; GSQ IQ3_S by IQ3_XXS +1.14 [-2.28, 4.55];
  IQ3_XXS by IQ2_S +3.34 [-0.30, 7.08]; IQ2_S by IQ2_XS -3.50 [-7.57, 0.49]; IQ2_XS by IQ2_XXS +3.46 [-0.28, 7.21]. At max:
  MXFP4 (vLLM) by UD-Q4_K_XL -0.09 [-5.68, 5.42]. GSQ IQ2_XXS keeps the family's GSQ max rerun.
- Muse Glimmer 1.5 (xhigh): Q8_0 by UD-Q5_K_XL -0.60 [-4.38, 3.15]; UD-Q4_K_XL by GSQ IQ3_S -2.06 [-5.50, 1.41]; meta NVFP4
  (vLLM) by AtomicChat Q4_K_M +1.61 [-2.17, 5.44]; AtomicChat Q8_0 by UD-Q5_K_XL -4.57 [-8.15, -1.03]; AtomicChat Q4_K_M by
  UD-Q4_K_XL +0.07 [-3.33, 3.48]; AtomicChat IQ3_S_RCO by GSQ IQ3_XXS -2.87 [-6.30, 0.60]; AtomicChat IQ3_XXS by Magnitude
  IQ3_XXS -6.20 [-10.12, -2.43]; Magnitude IQ3_XXS by AtomicChat IQ3_S_RCO +1.31 [-2.48, 5.01]; GSQ IQ3_XXS by GSQ IQ2_S +1.89
  [-1.84, 5.59]; GSQ IQ2_S by Ora 2.5bpw -3.57 [-7.76, 0.59]; Ora 3.1bpw by GSQ IQ3_XXS +1.46 [-2.09, 5.12].
- LFM3-1.7B: NVFP4 by Q4_K_M +1.18 [-1.18, 3.53]; Q4_K_M by QAD-Q4_0 -1.19 [-4.17, 1.79].
KEPT where tied: best rows (Muse UD-Q5_K_XL, LFM3 Q8_0, the Qwen4 fine-tune families' only rows), memory-frontier rows (Muse
UD-Q5_K_M, NVFP4, GSQ IQ3_S, Ora 2.5bpw, AtomicChat IQ2_XXS_RM). DeepSeek GSQ IQ1_M stays (nothing smaller kept ties it).
UNDECIDED (top effort vs high, nothing dropped by these pairs): NemoChonk UD-Q4_K_XL max and MXFP4 max vs the high UD-Q8_K_XL
and GSQ IQ3_S / IQ3_XXS / IQ2_XS rows; ThinkingCap FP8 xhigh vs Qwen4 NVFP4 / Abliterated Q2 / pi-adapted Q8. Caveat: the
NemoChonk UD-Q8_K_XL max rerun (DeepSWE fix running) was dropped on its high comparison; re-test once it is ranked if wanted.
APPLIED (PR #238): scripts/queue_suites.py TIED_1228_ROWS (21) / TIED_1228 (163 PENDING specs: ab-pi-eff 2, effort-dsf 9,
effort-nemo 20, rep3-tb21 5, rep{2,3}top 80, ab-pi-rep2/3 21+21, rep3-tb41 5) in OFF_KEYS; in the auto-rerun skip list
(AUTO_RERUN stays off); verify 2.2 / 2.4 / 2.8 report them. Nothing cancelled (running jobs finish); fix suites and published
scores untouched; nothing changed on the Space. Est. saved ~1,180 H200-h + ~1,420 RTX-h (verify logic.spec_gpu_hours).
To reverse: empty TIED_1228_ROWS, rebuild, swap.
SWAP (scratchpad swap_tied1228.sh + _run; legacy checks run on a view with the 163 tied specs on, then the built files are
restored and checked off): controller 6b3279fa16600d2fc6ed36ee (dry 6b3279cc16600d2fc6ed36b8) replaced 6b326756de475a52db2f14f9:
READY 260 specs, Sources retired, one controller, request ~170 KiB. After: H200 50/50, RTX 15/15, no other GPU flavors.
REMAINING (pending + half of live, GPU-h H200 / RTX): AB coverage 96/67, ab-eff 121/47, effort 526/188, index repeats
486/326, ab-rep2 350/323, ab-rep3 350/323, TB 4.1 141/215. ETAs (65 GPUs, RTX spill onto H200): AB attempt 1 for all kept
rows ~Dec 29 late to Dec 30 morning (3 ab-pi-eff pending, ~24-35 h jobs); DeepSWE/TB 2.1 at 3 attempts for the top 30
~Dec 30; AB at 3 attempts ~Dec 31; TB 4.1 after.

### 2026-12-28 ~15:40 UTC: tied-quant correction: nemogsq-iq3s kept (PR #240; controller 6b3282f3)
MISTAKE (chain domination): NemoChonk GSQ IQ3_S was dropped for a tie with GSQ IQ3_XXS, itself dropped. Against the only kept
smaller GSQ-RCO quant, GSQ IQ2_XXS, it is significantly better: +4.43 [0.59, 8.37]. Rule fixed: L counts as dominated only by a
smaller row in the FINAL kept set (analysis settles rows in ascending min memory; checked as a fixed point, plain iteration
agrees). Same bootstrap and numbers; re-run drops exactly the other 20 rows (each tied with or worse than a kept smaller row).
Per-pair table with S_kept / L_kept columns: scratchpad tiedquant_1228.csv.
APPLIED (PR #240): TIED_1228_ROWS 20, TIED_1228 145 specs. nemogsq-iq3s's 18 pending specs back on: effort-nemo-tb21-pi -max,
effort-nemo-deepswe-pi -max-1..4, rep3-tb21-pi, rep2top/rep3top TB 2.1 -max and DeepSWE -max-1..4, ab-pi-rep2/3 -max (its
TB 4.1 had finished).
SWAP (scratchpad swap_tiedfix1228.sh + _run): controller 6b3282f3de475a52db2f4dec (dry 6b3282c516600d2fc6ed4aae) replaced
6b3279fa16600d2fc6ed36ee: READY 273 specs, Sources retired, one controller, request ~170 KiB. After: H200 50/50, RTX 15/15,
no other GPU flavors.

### 2026-12-28 15:38 UTC check (helper; published ~17:20)
PUBLISHED (Space d23f7975, parent 2ab90c4f; index.html and methodology.html unchanged):
- nemo-q8-gt-max is ranked #4 at 77.8. DeepSWE 68.1 (113/113 graded, 4 parts + fix); TB 2.1 87.5 (88/88).
  - It replaces its high row (was #10 at 75.4), which is now an unranked extra.
  - PR #246 added it to SUITE_ROWS effort-nemo-tb21-pi; viz key PI-NEMO-GT-Q8-MAX.
- TB 2.1 attempt 3 finished for four Muse rows:
  - meta-nvfp4: 71.4 to 72.95
  - gsq-iq3xxs: 70.85 to 71.45
  - gsq-iq2xs: 69.8 to 70.05
  - gsq-iq2s: 69.3 to 69.5
- Every other row moves only in rank. api-dsf-max keeps its live row until its repeats are complete.
- TB 4.1: the gap2 nemogsq-iq3xxs and -iq3s first attempts join, plus later-attempt tasks.
- AB board (Space 2ab90c4f, PR #244): ab-pi-eff top-effort rows replace their high rows. 73 rows.
- Checks: page_check, check_ab and check_fam live; only the 3 known stale scatter-chip FAILs.
  - Memory guard ok; verify setup PASS 6, WARN 3, FAIL 0.
  - effort_table.json is unchanged, so not uploaded.
QUEUE (PR #242; it went live in the diversity helper's single swap, controller 6b3296bd, GIT_REF 6ce2fcc3):
- RQ_REP_DSF_SERIAL is off: the attempt-3 api-dsf-max DeepSWE fix is released (running).
- Four more dsf fixes are defined but held in RQ_REP_DSF_HELD. Release them one per check:
  - attempt-2 DeepSWE part 2 (25 tasks)
  - attempt-3 DeepSWE part 1 (29)
  - attempt-2 TB 2.1 (19)
  - attempt-3 TB 2.1 (19)
- api-dsf-max repeat spend so far: ~1.04 B prompt tokens (~96% cached), 19.9 M completion. About $19-40 so far; ~$43-63 with all fixes, under $70.
- gap2-tb41-res-fix (stage 8, max_part 12) covers the 24 h timeouts of the gap2 nemogsq-iq2xs / -iq2xxs / -iq2s TB 4.1 runs.
- hy41acu-adq5q4 DeepSWE: 109/113 graded (below 110). Its 4-task fix is in the same swap.
### 2026-12-28 ~17:05 UTC: one quant per lab (lab diversity), nemogsq-iq3s off again, Magnitude skipped (PR #245; controller 6b3296bd)
USER (~15:50): "Maybe one more thing: let's prefer quants from known labs (like official ones, Unsloth, ...)". (~16:00): "Tbh it
would be nice to feature models from ThinkingCap, AtomicChat and Ora Computing, I'd consider them labs too". (~16:05): "But if
they are tied, just choose some. Diversity is nice so all labs can share and compare their results". (~16:10, on the 18 specs
restored for nemogsq-iq3s by PR #240): "18 is too much, just ensure we get the reduced queue of models + diversity". (~16:15):
"Hmm Unsloth told me their quant is lossless version of the MXFP4 of Mistral so probably no need to queue it. Also let's skip
Magnitudes one".
RULE: every quantizer counts as a lab (no known-lab / community split; fine-tunes unchanged). The kept set is the reduced set
(PRUNED_1228 + TIED_1228) plus ONE quant for each lab with no kept quant of a base model (its best, or its smallest quant tied
with its best). Nothing else is restored, even a quant significantly better than a kept quant of its own lab.
LABS WITH NO KEPT QUANT (tie table of 14:45, labs per models.yaml board org): Meta on Muse (only quant: official NVFP4, vLLM) ->
RESTORED; Mistral on NemoChonk (MXFP4 max) -> stays tied (user: Unsloth's UD-Q4_K_XL is its lossless version); Magnitude on Muse
-> skipped (user). Labs whose quants were all PRUNED (far from every frontier) stay pruned: on Qwen4, Unsloth (Q8_0/UD-Q4/Q2/
IQ1_S), ISTA-DASLab (GSQ-RCO x8), QUASAR-QAT (x7), Mia-AiLab (EXL3), Ora Computing (2.6bpw); on Qwen3.8-27B, prithivMLmods
(super-adapter, off queue). Same-lab prunes elsewhere (Unsloth on Inkling/Flint/Qwen3.8-Flash-Next, Nanbeige GGUFs, ISTA DSF
IQ1_S, AtomicChat Muse IQ2_XXS) leave the lab represented.
APPLIED (PR #245): TIED_1228_ROWS 20 rows: muse15meta-nvfp4 out (ab-pi-rep2, ab-pi-rep3, rep3-tb41-pi back on: 3 specs, ~71
RTX-h); nemogsq-iq3s in again (16 pending specs off: effort-nemo-deepswe parts 2-4, rep3-tb21, rep{2,3}top-tb21, rep{2,3}top-
deepswe x8, ab-pi-rep2/3; ~184 RTX-h). Its 2 running effort-rerun jobs (TB 2.1, DeepSWE part 1) finish: the max twin stays
incomplete unless parts 2-4 are put back. TIED_1228 145 -> 158 specs. New SKIP_1228_ROWS (muse15mag-iq2xxs) / SKIP_1228
(ab-pi-rep2/3, 2 specs, ~48 RTX-h) in OFF_KEYS and the auto-rerun skip list; verify 2.2/2.4/2.8 treat SKIP_1228 like TIED_1228.
ALSO IN THIS SWAP: the 15:38 check items (PRs #242/#244: attempt-3 api-dsf-max fix released, 4 later dsf fixes held,
gap2-tb41-res-fix in stage 8) and Hy4.1 Uncensored's 4-task DeepSWE fix (rq-deepswe-pi-fix, FIX_TASKS
scratchpad rq_deepswe_fix_hy41acu.json; job rq-deepswe-pi-hy41acu-adq5q4-fix, H200) to reach 110 graded.
SWAP (scratchpad swap_lab1228.sh + _run, a copy of swap_c1538fix1228.sh; relaxed: the effort-nemo submit-tail grep (15:38 dsf
fixes inserted), the gap2 TB 4.1 stage regex (re.search), dsf_on (rep2 fix ended 13:44, not relaunched), the hy41acu request
order (its fix is in the fix tier)): controller 6b3296bd86e388ed32e659d8 (dry 6b3296a25a42236d797225f1) replaced
6b3282f3de475a52db2f4dec: READY 254 specs, Sources retired, one controller, request ~169 KiB.
NET vs 6b3282f3: -14 pending specs (-16 -2 +3 +1), ~-160 RTX-h, ~+2 H200-h. ETAs unchanged at day granularity (RTX queue ~10 h
shorter): AB attempt 1 for all kept rows ~Dec 29 late to Dec 30 morning; DeepSWE/TB 2.1 at 3 attempts for the top 30 ~Dec 30;
AB at 3 attempts ~Dec 31; TB 4.1 after.

### 2026-12-28 ~17:48 UTC: nemogsq-iq3s's last two effort-rerun specs off (PR #249; controller 6b32a0c0)
WHY: PR #245 left effort-nemo-tb21-pi__nemogsq-iq3s-max and effort-nemo-deepswe-pi__nemogsq-iq3s-max-1 on because they were
running. With DeepSWE parts 2-4 off, the max twin could never be completed, so at ~17:25 the orchestrator cancelled the three
running effort jobs (6b327415 TB 2.1, 6b328340 DeepSWE-1, 6b328b8f DeepSWE-2). Controller 6b3296bd still had both specs on and
retried them (a cancelled job with tries left is retried): 4 relaunches were cancelled before the swap (6b329cdb, 6b329d30 TB 2.1;
6b329d85, 6b329fcc DeepSWE-1).
APPLIED (PR #249): both keys in _TD_PENDING. Every nemogsq-iq3s effort spec is off, and TIED_1228 158 -> 160. Its
ab-pi-rest job (6b3257dc) keeps running.
SWAP (scratchpad swap_iq3soff1228.sh + _run, a copy of swap_lab1228.sh with every entry kept; the "2 running specs on" assertion
is now "all 5 nemogsq-iq3s effort specs off"): controller 6b32a0c007e612fe866eefda (dry 6b32a09207e612fe866eefb6) replaced
6b3296bd86e388ed32e659d8: READY 246 specs, Sources retired, one controller, request ~168 KiB. After the swap: H200 50/50, RTX PRO
6000 15/15, verify --only gpus 8/8 PASS.
ORPHANED SANDBOXES: cancelled 16 CPU sandboxes. Each one's ID appears as "HF sandbox ready" in a cancelled orchestrator's log (4
from TB 2.1, 4 from DeepSWE-1, 4 from DeepSWE-2), or it was created 2 s before relaunch 6b329d85 was cancelled with the same 4
images its log was creating (4).

### 2026-12-28 18:45 UTC: Unsloth Dynamic v3.5 Qwen4 quants queued (tier "ud35"); Puli 1.0 and Nanbeige Q6_K off

USER (~17:40): "For Qwen4, Unsloth just published better quants: https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF (blog:
https://unsloth.ai/docs/basics/dynamic-3.0-ggufs/unsloth-dynamic-3.5-ggufs) I'd definitely include some as for a lot of people,
Qwen4 is the best local model as it is faster (MoE)". This overrides the "no new model rows" rule for these quants only.
- The v3.5 files REPLACED the old UD-* files in place: 11 quants, uploaded 12-28 14:15-14:21 UTC; README b068eecc at 15:43.
  Q8_0, BF16 and MTP are unchanged. All old Qwen4 Unsloth index runs (12-18..12-28) served revision 3260a77d.
- PR #251 pins GGUF_REVISION 3260a77d on the 8 old Unsloth Qwen4 rows (q4, q2, iq1, ud-q4-k-xl, ud-iq1-s, and the 3 xhigh
  twins). qwen4-q8 is unpinned because its file is unchanged.
- Three jobs that started before 14:15 run the old files: 6b3216d5, 6b3217c3, 6b3230e2. Verify 3.2 accepts their recorded
  model_revision.
- New rows, pinned at b068eecc, llama.cpp xhigh on RTX PRO 6000 with 4 slots, kept set:
  - qwen4ud35-iq2xs (UD-IQ2_XS, 13.0 GB)
  - qwen4ud35-iq3s (UD-IQ3_S, 18.4 GB)
  - qwen4ud35-q4kxl (UD-Q4_K_XL, 25.1 GB)
  - Each also has an 11.5 GB n-gram shard. Memory figures are in models.yaml.
- Gate: check_template --row exits 0 for all 3. GGUF headers show the same architecture, tensor types and template as the old
  files, so there was no separate probe. The TB 2.1 jobs carry LLAMA_PREBENCH_ARGS (tok/s at 1 and 4 in flight), with the
  effort preflight in FAIL mode.
- Queue: tier "ud35" right after the fix suites, before AutomationBench coverage (rules.QUEUE_ORDER; launch positions 551-568):
  - ud35-deepswe-pi (4 parts x 3) and ud35-tb21-pi, then ab-pi-ud35.
  - AB attempts 2/3 at the end of ab-pi-rep2/rep3.
  - ud35-tb41-pi after tb41-pv2-rest.
  - DeepSWE/TB 2.1 attempts 2/3 only if a row enters the top 30.
  - About 432 RTX GPU-hours in all: DeepSWE 104, TB 2.1 41, AB 3 x 72, TB 4.1 70.
  - SUITE_ROWS for ud35-tb21-pi / ud35-tb41-pi are empty until the runs finish.
- Monitor: SUITE_NOTES "ud35" added (Space commit eb70f538). effort_table.json was unchanged.
USER (~18:15): "Don't evaluate Puli 1.0, drop it from the queue". PR #252 adds puli30b and nanb43-q6k to OFF_QUEUE.
- nanb43-q6k is unranked and was only deferred via LAST_ROWS; its Q8_0 and Q4_K_M siblings were pruned. Its one pending
  spec (nanb-tb21-pi, our queue) is now off. It has no AB spec.
- Puli 1.0's own suites are not submitted. Its 5 consolidated ora-puli-* keys come from another source's immutable,
  digest-checked queue, which has no consolidation-time override. They have used their 3 tries, so they cannot launch again.
Controllers: 6b32a79486e388ed32e67aa8 (ud35 swap, replacing 6b32a0c0), then 6b32ada207e612fe866efab0 (OFF swap, 262 specs).
- Each swap: READY, Sources retired, one controller, request ~171 KiB.
- After the swap: H200 50/50, RTX PRO 6000 15/15. One foreign l40s job (pwc-paper-markdown OCR app, not ours).
- Scripts: $S/swap_ud35_1228*.sh and $S/swap_offq1228*.sh.
- ETA: ~490 RTX GPU-hours are queued ahead of the tier, so the first ud35 launches are around 12-30 03:00 UTC and the first
  TB 2.1 results around 12-30 evening.

### 2026-12-28 ~19:40 UTC: AutomationBench for the ranked API rows (PR #255): attempt 1 queued, held for its provider
USER (~19:15): "yes we can queue CPU jobs for the API ones (you have my OK)". AutomationBench will join the index with equal
weight, so every ranked API row needs it at its ranked effort, 3 attempts, like the kept local rows.
- Ranked API rows (live index.json): api-dsf-max #2 (max), api-glm54 #31 (max, the router's default), api-qwen4-xhigh2 #35
  (xhigh), api-inkling-xhigh #68 (xhigh). None is in OFF_KEYS, pruned, tied or off the queue. sa27-* and unbound are excluded.
- Attempt 1 with Pi at the ranked effort already exists (private OpenEvals/automationbench-local-results, 300/300 each):
  - api-glm54: ab-pi-top30-api-glm54 (no effort sent, so the router's default, max);
  - api-qwen4-xhigh2: ab-pi-rest-api-qwen4-xhigh2;
  - api-inkling-xhigh: ab-pi-rest-api-inkling-xhigh.
  - api-dsf-max has none: ab-pi-top30-api-dsf sent no effort (provider default). The old auto-bench ab-top30 runs do not count.
- COST per attempt: the token counts of each row's earlier AutomationBench run, priced at the router's list prices of 12-28.
  | Row | Provider | List price per M (input / cached / output) | Per attempt |
  |---|---|---|---|
  | api-dsf-max | inferact-vllm | $0.90 / $0.085 / $3.65 | ~$100 at api-dsf's default-effort tokens (506M in, 94% cached, 8.7M out); ~$150-200 at max (max used ~2x the input on TB 2.1) |
  | api-glm54 | modal | $1.40 / $0.26 / $4.40 | ~$54 (85M in, 5.0M out) |
  | api-qwen4-xhigh2 | primeintellect | | ~$1.9 (77M in, 3.1M out) |
  | api-inkling-xhigh | primeintellect | | ~$3.4 (183M in, 2.9M out) |
  - Still needed: api-dsf-max x3, the other three rows x2 each. That totals ~$420 (1x tokens) to ~$720 (2x on DeepSeek), above
    the $400 the helper could queue without asking.
  - The models.yaml / tbs_aa.sh DeepSeek price (PRICE_IN 1.8e-08, PRICE_OUT 4.5e-07, the basis of the earlier "~$21-30 per
    api-dsf-max attempt" estimates) is 50x / 8x below today's inferact-vllm list price. At that price the total would be
    ~$190. Which price is billed is not checked: the billing API is not reachable from here.
  - So ONLY ATTEMPT 1 IS QUEUED (api-dsf-max, ~$100-200 at list price). Attempts 2/3 for all four rows (~$320-520 more) wait for
    the user.
- APPLIED (PR #255): suite ab-pi-api, job ab-pi-api-api-dsf-max.
  - Same terms as ab-pi-rest: Pi, the 300-task subset, the 50-response cap, the private results repo, JOB_TIMEOUT 48h, not
    priority.
  - cpu-basic orchestrator, inferact-vllm at REASONING_EFFORT=max (the effort-dsf spec's model, provider, effort and prices).
  - 6 requests, as the earlier API AutomationBench runs (verify 2.5 wants AB_SLOTS for AutomationBench). PR #222's Pi 429
    retries are in the code.
  - It sits in the AutomationBench coverage stage: rules.QUEUE_ORDER "ab-coverage" = ^ab-pi-(top30|frontier|rest|api)$,
    verify 2.2 TOP30_EXCEPTIONS "ab-pi-api", and check 2.8's text.
  - Attempts 2/3 are defined (AB_API_REPS, jobs ab-pi-rep{2,3}-<row>). They join ab-pi-rep2 / ab-pi-rep3 when
    AB_API_REPS_APPROVED = True (rebuild, swap).
- ONE JOB PER PROVIDER: the controller has no per-provider limit, and CPU specs launch at once. The live controller code is
  $S/cons/gpu_queue.py, not the repo's, so the limit is kept by hand, as with RQ_REP_DSF_HELD.
  - ab-pi-api__api-dsf-max is held in AB_API_HELD (OFF_KEYS) while rq-rep2dsf-deepswe-pi-fix2 (job 6b32b731, inferact-vllm,
    launched 19:23) runs.
  - NEXT CHECK, once 6b32b731 has ended: release ab-pi-api__api-dsf-max (empty AB_API_HELD, rebuild, swap) BEFORE the
    three remaining RQ_REP_DSF_HELD fixes (AutomationBench coverage first, user 12-28). Release no inferact-vllm fix while it
    runs.
  - If attempts 2/3 are approved, release them one per provider at a time: inferact-vllm (api-dsf-max), modal (api-glm54),
    primeintellect (api-qwen4-xhigh2, then api-inkling-xhigh).
- SWAP: ab-pi-api went live in the drop1228 helper's swap (its scripts copy swap_abapi1228*.sh with the "abapi ok" check), so
  my own swap_abapi1228 was not run for real. Its dry run stopped on PR #256's newly dropped rows, which that swap handles.
  - Controller 6b32bb2586e388ed32e69bb8 (dry 6b32baf407e612fe866f1346) replaced 6b32b6f407e612fe866f08c2.
  - Checks: READY 245, Sources retired, one controller, request ~167 KiB, "abapi ok ... held".
  - After the swap: H200 50/50, RTX PRO 6000 15/15, no other GPU flavors. The only live API job is 6b32b731.
- MONITOR: SUITE_NOTES "ab-pi-api" -> "AutomationBench for API rows (user OK 12-28)" (Space commit f5d492ec).
- ETA: fix2 ends ~21:30 -> release at the 21:38 check. The ab-pi-api run then takes ~1-3 h, so the first api-dsf-max
  AutomationBench result is ~23:00-01:00 UTC.
  - For the index, scripts/build_ab_json.py does not read ab-pi-api yet (EXTRA_SUITES). Add it when the AutomationBench index
    build is done. No AutomationBench scores are published.

### 2026-12-28 ~20:00 UTC: queue stop list: take work off within a minute, no rebuild or swap
USER (~19:35): "yes, build the stop list".
- WHERE: stop.json in the PRIVATE dataset OpenEvals/eval-queue-control (created 12-28, private, anonymous reads get 401). Seeded
  empty: the rows dropped earlier today are already off in the built queue (OFF_QUEUE, OFF_KEYS).
- CONTROLLER (scripts/gpu_queue.py `StopList`, the same block patched into the live $S/cons/gpu_queue.py by the swap):
  - every cycle (60 s in the consolidated controller) it checks the dataset's revision (one repo-info call) and downloads
    stop.json only when it changed; right before each launch it re-reads if the last read is older than 60 s;
  - a pending spec the list matches is "stopped": never launched or relaunched; auto-reruns of it are not planned either
    (safeguard b; a rerun's own -auto<n> key matches its spec's entry). Applies to every spec of all four sources (e.g.
    ora-puli keys);
  - matching: --key = the exact queue label <suite>__<key>; --row = the key with -<n> (part) and -auto<n> stripped (the
    -xhigh / -max twin is a separate row); --suite; --prefix = start of the key or of the whole label;
  - a failed read keeps the last good list. On a cold start the controller launches nothing until the first good read, for
    at most 5 min, then goes on with an empty list and logs "STOP LIST UNREADABLE" loudly;
  - logs: "STOP list ...@<rev>: <n> entries" on each change, "STOP skip <key> -- <why>" once per key, "STOP released <key>";
  - reads with the HF_TOKEN the controller already has; no new secret.
- USE:
  ```
  python scripts/stop_list.py add --row X --reason "user 12-28 HH:MM: ..."   # or --key <suite>__<key>, --suite S, --prefix P
  python scripts/stop_list.py cancel --row X --dry-run                       # then without --dry-run
  python scripts/stop_list.py show
  python scripts/stop_list.py remove --row X
  ```
  - Every entry has a reason and its UTC time; uploads use parent_commit (a concurrent edit is re-read and retried).
  - `cancel` cancels only our RUNNING/SCHEDULING jobs whose queue label matches an entry already in the list. It refuses a
    job that has finished its trials or is retrying its upload (--force cancels it anyway, with a warning). It lists the
    Harbor sandboxes each job started (--sandboxes cancels them).
- Rebuilds are only needed to ADD work. CLEAN-UP RULE: at the next rebuild, fold every stop-list entry into OFF_KEYS /
  OFF_QUEUE (scripts/queue_suites.py) and remove it from the stop list.
- VERIFY: stopped pending specs are OFF in verify's view (2.2 and 2.8 ignore them). 2.4 FAILs a running job created more than
  3 min after its entry was added, and shows older ones as INFO with the cancel command. An unreadable list is a 2.4 WARN.

### 2026-12-28 ~19:45 UTC: two Qwen4 fine-tunes dropped, their jobs cancelled (DROP_1228_ROWS, PR #256; controller 6b32bb25)

USER (~19:25): "yes drop both and cancel their jobs" (both score no better than the Unsloth quants).
- ROWS: unbound-q4km, unbound-q4km-xhigh, ablit-q2, ablit-q2-xhigh, ablit-q4, ablit-q4-xhigh. No new work of any kind, as
  PRUNED_1228. Published scores stay on the boards; unbound-q4km-xhigh stays off every board (build_ab_json.HOLD_ROWS).
- CODE (PR #256): DROP_1228_ROWS = ("unbound-q4km", "ablit-q2", "ablit-q4") joins OFF_QUEUE (the PR #252 pattern), so every
  spec of these rows and their -xhigh twins in every suite (effort-qwen4, rep*, rep*top, ab-pi-*, TB 4.1, fix suites) is
  built off. auto_rerun.Skip covers them (OFF_QUEUE prefixes). Verify 2.4 FAILs a running job of theirs. Tests in
  tests/test_drop_1228.py.
- SWAP (scratchpad swap_drop1228.sh + _run, built on swap_abapi1228): the legacy checks run on a view with the specs that are
  off only by the drop switched back on (49 specs; restored with the tied view). A new block asserts all 56 dropped-row specs
  of the 15 submitted suites that hold them are off. It also carries the abapi swap's ab-pi-api, and fixes that swap's
  assertion: the 48h limit is the spec's `timeout`, not a JOB_TIMEOUT env.
  - Controller 6b32bb2586e388ed32e69bb8 (dry 6b32baf407e612fe866f1346) replaced 6b32b6f407e612fe866f08c2.
  - READY 245, Sources retired, one controller, request ~167 KiB.
- CANCELLED after the swap (all h200, DeepSWE effort reruns), job (key):
  - 6b32a70b07e612fe866ef55b (effort-qwen4-deepswe-pi__unbound-q4km-xhigh-4)
  - 6b32a3f007e612fe866ef363 (effort-qwen4-deepswe-pi__unbound-q4km-xhigh-3)
  - 6b32a25786e388ed32e674ed (effort-qwen4-deepswe-pi__unbound-q4km-xhigh-2)
  - 6b32a10007e612fe866ef019 (effort-qwen4-deepswe-pi__unbound-q4km-xhigh-1)
  - 6b32854dde475a52db2f5425 (effort-qwen4-deepswe-pi__ablit-q2-xhigh-4)
  - 6b32813716600d2fc6ed4783 (effort-qwen4-deepswe-pi__ablit-q2-xhigh-3)
  - Not cancelled: 6b32163a16600d2fc6ec8d00 (effort-qwen4-tb21-pi__ablit-q4-xhigh). It had finished all its trials and
    uploaded its archive, then COMPLETED on its own at 19:38.
  - 24 orphaned sandboxes (cpu-basic, harbor-session) cancelled. They were found by the "HF sandbox ready" IDs in the
    cancelled jobs' logs.
  - A watcher cancelled any new job of these rows from 19:13 until the swap was live; it found none.
- FREED: about 85 H200 GPU-hours. That is about 37 left on the 6 cancelled jobs, plus 48 for the two pending AutomationBench
  attempts (ab-pi-rep2/rep3__ablit-q2-xhigh). It does not count the from-scratch relaunches the controller would have made of
  the cancelled keys. The controller refilled the 7 freed H200s within minutes. After the swap: H200 50/50, RTX PRO 6000
  15/15, no other GPU flavors; verify --only gpus: PASS 8, WARN 0, FAIL 0.
### 2026-12-28 ~20:30 UTC: the $250 plan: api-dsf-max fixes on inferact-vllm, its AutomationBench on Prime Intellect, API AB attempts 2-3
USER (~19:55): "yes go ahead with the $250 plan". About $250 more at router list prices, on top of the ~$200 already spent on
api-dsf-max's repeats:
- (a) api-dsf-max's three held DeepSWE / TB 2.1 repeat fixes run on the CURRENT provider, inferact-vllm, so they stay comparable
  with its other attempts. ~$45 at list. Still one at a time (RQ_REP_DSF_HELD, unchanged).
- (b) api-dsf-max AutomationBench attempts 1-3 (ab-pi-api, ab-pi-rep2, ab-pi-rep3) run on primeintellect, not inferact-vllm.
  Same model id, REASONING_EFFORT=max. Router list $0.12 in / $0.0024 cached / $0.48 out per M (inferact-vllm: $0.90 / $0.085 /
  $3.65). ~$10-20 per attempt.
  - CHECK (12-28 ~20:05): the router lists primeintellect for this model as live, with tools and reasoning_effort, 1M context
    and 131072 max completion tokens (Pi sends 65536 on AutomationBench). A tool request at reasoning_effort=max returned a
    structured tool call with reasoning. The router rejects unknown efforts (enum max|xhigh|high|medium|low|minimal|none), and
    harbor_hf.reasoning_effort.preflight passes for max.
  - queue_suites.AB_API_PROVIDER overrides PROVIDER, PRICE_IN and PRICE_OUT in those AutomationBench specs only. The row's
    DeepSWE / TB specs keep inferact-vllm (tests/test_ab_api_1228.py).
  - Where the provider is recorded: the job env (PROVIDER=primeintellect), the job's model string (...:primeintellect), and
    the run's summary.json "provider" / "model". build_ab_json writes ab_provider for API rows, so the board and index can
    note "AutomationBench via Prime Intellect".
- (c) AutomationBench attempts 2-3 for api-glm54 (modal, ~$54 each), api-qwen4-xhigh2 and api-inkling-xhigh (primeintellect,
  ~$2-3 each): AB_API_REPS_APPROVED = True. The API rows sit in ab-pi-rep2 / ab-pi-rep3 before the ud35 rows.
PRICES (router.huggingface.co/v1/models, 12-28 ~20:00; models.yaml PRICE_IN / PRICE_OUT, $ per token):
- api-dsf and api-dsf-max (inferact-vllm) were 1.8e-08 / 4.5e-07; now 9e-07 / 3.65e-06 (they were 50x / 8x low). The same fix
  is in tbs_aa.sh / tbs_fanout.sh / tbs_followup.sh.
- api-inkling and api-inkling-xhigh had no price; now 6e-08 / 2.4e-07.
- api-qwen4* (6e-08 / 3.6e-07) and api-glm54 (1.4e-06 / 4.4e-06) match the router.
- Cached-read prices are not stored: Harbor's cost estimate takes input/output only.
- build_ab_json.API_PRICES is now keyed by (model, provider), with all three prices for every API row's provider. The DeepSeek
  price there was (0.049, 0.008, 0.44); it is now inferact-vllm's (0.90, 0.085, 3.65), or primeintellect's for its AB runs.
- NOT FIXED HERE: the leaderboard Space's results.json embeds PRICES "deepseek": (0.049, 0.008, 0.44) "# deepseek:
  inferact-vllm". That is about 18x below today's inferact-vllm list price, so the board's DeepSeek cost/task is understated.
  Changing it means publishing the leaderboard Space: the user decides.
ONE RUNNING JOB PER PROVIDER. Holds are in OFF_KEYS: AB_API_HELD (built from AB_API_ORDER minus AB_API_RELEASED) and
RQ_REP_DSF_HELD. At 20:05 no job ran on primeintellect or modal, and inferact-vllm had only 6b32b731
(rep2-deepswe-pi-api-dsf-max-fix-2).
- RELEASED NOW: ab-pi-api__api-dsf-max (primeintellect) and ab-pi-rep2__api-glm54 (modal).
- HELD, in release order per provider:
  - primeintellect: ab-pi-rep2__api-dsf-max, ab-pi-rep3__api-dsf-max, ab-pi-rep2__api-qwen4-xhigh2,
    ab-pi-rep3__api-qwen4-xhigh2, ab-pi-rep2__api-inkling-xhigh, ab-pi-rep3__api-inkling-xhigh
  - modal: ab-pi-rep3__api-glm54
  - inferact-vllm: rq-rep2dsf-tb21-pi-fix__api-dsf-max, then rq-rep3dsf-deepswe-pi-fix2__api-dsf-max-2, then
    rq-rep3dsf-tb21-pi-fix__api-dsf-max
- RELEASE RULE for each scheduled check, per provider, independently:
  1. A provider is FREE when `hf jobs ps --namespace huggingface --limit 0` shows no RUNNING / SCHEDULING job whose env
     PROVIDER is that provider. The controller must also not be about to retry its last released spec: that spec's job
     ended COMPLETED, or ERROR / CANCELED with its tries used. A job still uploading counts as running.
  2. Check the job that just ended:
     - AutomationBench: <job>/attempt-1/summary.json in OpenEvals/automationbench-local-results has tasks == 300.
     - DeepSWE / TB fixes: the traces/results show the fix's tasks scored.
     - If it is incomplete (provider 429s, errors), queue its fix BEFORE releasing the next spec, as for the earlier
       api-dsf-max fixes.
  3. BUDGET GUARD: run `python $S/plan250/spend.py` (exit 3 above $300; method in its docstring: AutomationBench tokens
     from summary.json, fix tokens from the trace session lines at 96% cached, all at the list prices above). If the
     running total for this plan is above $300, release nothing more and report to the user. Also stop if one finished
     AutomationBench attempt cost more than 2x its estimate (dsf-pi > $40, glm > $110, qwen4/inkling > $10) and report.
  4. Release the NEXT key of that provider only:
     - AutomationBench: move it from AB_API_HELD to AB_API_RELEASED (keep only the newest released key per provider there,
       or keep all and let the tests check order).
     - inferact-vllm: drop the key from RQ_REP_DSF_HELD and add it to RQ_REP_DSF_RELEASED.
     - Then rebuild and swap.
  5. Never release two keys of one provider in one check, and never release while that provider has a running job.
- ESTIMATES: (a) ~$45 (3 fixes, 67 tasks); (b) ~$30-55 (3 attempts at 1-2x api-dsf's default-effort AB tokens of 506M in,
  94% cached, 8.7M out); (c) glm ~$108, qwen4 ~$4, inkling ~$7. Total ~$195-220. Spend so far for this plan: $0 (20:30).
- ETAs (one job per provider, released at the 3-hourly checks; an AutomationBench API attempt takes ~1-3 h):
  - primeintellect: 7 jobs, ~one per check, so done ~Dec 29 evening to Dec 30 morning.
  - modal: glm attempt 2 now, attempt 3 at the first check after it ends (~Dec 29 03:00).
  - inferact-vllm: 6b32b731 ends ~21:30; then the 3 fixes, one per check, done ~Dec 29 morning.
- Not published: no AutomationBench scores and nothing to the leaderboard. scripts/build_ab_json.py does not read ab-pi-api /
  the API ab-pi-rep runs yet (EXTRA_SUITES); add them when the AutomationBench index build is done. AUTO_RERUN stays off.
- APPLIED (PR #260). SWAP: scratchpad swap_plan250_1228.sh + _run, a copy of swap_stoplist1228.sh with every entry kept.
  - The ABAPI block is rewritten as "plan250 ok". It checks the PROVIDER, prices and effort of every API AutomationBench
    spec, that exactly one spec is ON per provider (primeintellect: ab-pi-api__api-dsf-max; modal: ab-pi-rep2__api-glm54),
    that 7 are held, and that every other api-dsf-max spec is on inferact-vllm at 9e-07 / 3.65e-06.
  - Other changes: abidx counts ab-pi-rep2/3 at 89+4+3 and leaves the API rows to that check. The ab-pi-rest order lambda
    maps ab-pi-api to its stage, since it is ON now. cmp_new30_plan250.py accepts the api-dsf PRICE change.
  - Controller 6b32c9b407e612fe866f331b (dry 6b32c98607e612fe866f32fa) replaced 6b32c24a86e388ed32e6ad63.
  - Checks: READY 239, Sources retired, one controller, request ~171 KiB, GIT_REF abe13ed3 (includes PR #261).
  - Before the swap: H200 50/50 and RTX PRO 6000 15/15, with no other GPU flavors and no GPU change.
  - LAUNCHED 20:43: ab-pi-api-api-dsf-max = 6b32c9ef07e612fe866f343e (primeintellect, effort preflight passed: "the
    provider accepts reasoning_effort='max'") and ab-pi-rep2-api-glm54 = 6b32c9f007e612fe866f3440 (modal).
  - Still running on inferact-vllm: 6b32b731 (rep2-deepswe-pi-api-dsf-max-fix-2).
- MONITOR: SUITE_NOTES "ab-pi-api" -> "AutomationBench for API rows (user OK 12-28; DeepSeek via Prime Intellect, $250 plan)"
  (Space commit 00225b9e).
- FOR THE 3-HOURLY CHECK PROMPT ($250 plan; user OK 12-28 ~19:55). API jobs run one per provider. For each provider, release
  at most one held key per check, and only once the provider has no RUNNING / SCHEDULING job (env PROVIDER) and the
  controller will not retry its last spec.
  - Order:
    - primeintellect: ab-pi-api__api-dsf-max (running) > ab-pi-rep2__api-dsf-max > ab-pi-rep3__api-dsf-max >
      ab-pi-rep2__api-qwen4-xhigh2 > ab-pi-rep3__api-qwen4-xhigh2 > ab-pi-rep2__api-inkling-xhigh >
      ab-pi-rep3__api-inkling-xhigh
    - modal: ab-pi-rep2__api-glm54 (running) > ab-pi-rep3__api-glm54
    - inferact-vllm: 6b32b731 (running) > rq-rep2dsf-tb21-pi-fix__api-dsf-max > rq-rep3dsf-deepswe-pi-fix2__api-dsf-max-2 >
      rq-rep3dsf-tb21-pi-fix__api-dsf-max
  - How to release: move the key from AB_API_HELD to AB_API_RELEASED, or from RQ_REP_DSF_HELD to RQ_REP_DSF_RELEASED. Then
    rebuild and swap on the newest swap script, updating its "plan250 ok" / "c1538 ok" assertions.
  - Before each release:
    - check the ended job is complete (AutomationBench summary.json tasks == 300; DeepSWE/TB fixes scored). If not, queue
      its fix first;
    - run python $S/plan250/spend.py. If it exits 3 (total over $300), or a finished AutomationBench attempt cost more than
      2x its estimate, release nothing and report to the user.
  - Never run two jobs on one provider. Publish no AutomationBench scores.

### 2026-12-28 18:38 UTC check (helper; Space 802ac6dc + ec486f0a; controller swap 19:22, PR #254)
VERIFY (18:39): 15 PASS, 8 WARN, 1 FAIL. The FAIL was nanb-tb21-pi__nanb43-q6k pending in controller 6b32a794; the UD3.5
helper's 18:42 swap (6b32ada2) took it off, and verify --only gpus,worth at 18:45 had no FAIL. After this check (~19:50,
controller 6b32bb25 from a later helper swap): 13 PASS, 3 WARN, 0 FAIL. H200 50/50, RTX PRO 6000 15/15, busy slots 67%.
QUEUE (PR #254; swap scratchpad swap_c1838_1228.sh + _run, a copy of swap_offq1228.sh. Two legacy asserts relaxed for the released
fix: the dsf hold count and the dsfrep order filter now treat -fix2 suites as fixes. Controller 6b32b6f407e612fe866f08c2, dry
6b32b6c686e388ed32e68f5a, replaced 6b32ada2: READY 257, Sources retired, request ~171 KiB):
- effort-qwen4-deepswe-pi-fix2: swift-fp8-xhigh's DeepSWE parts ended at 109/113 graded (4 sandbox deaths). The 4 tasks
  rerun on one H200 with cpu-xl sandboxes; job effort-qwen4-deepswe-pi-swift-fp8-xhigh-fix (6b32b73107e6), launched 19:23. Its
  TB 2.1 at xhigh has ended. Once the fix lands, add it to SUITE_ROWS effort-qwen4-tb21-pi and rank it in place of swift-fp8.
- api-dsf-max: the attempt-3 DeepSWE fix ended (17:05 to ~18:3x). rq-rep2dsf-deepswe-pi-fix2 was released and launched 19:23
  (6b32b73186e3, cpu-basic, 25 tasks). The other 3 stay held. Main session ~19:40: paid API spend is paused. The stored
  DeepSeek price is far below inferact-vllm's list price, so release nothing more; a separate helper owns the $250 plan.
  Repeat tokens through the rep3 fix: 1,205.6 M prompt, 22.13 M completion.
NOT FIXED (no new work for these rows): 7 TB 2.1 effort jobs lost 3-24 trials each while npm could not install Pi
(`Preinstalling pi@1.10.0 failed: npm error ETARGET No matching version found for @smithy/core@^3.44.0`). It happened in one
contiguous block per job and recovered; DeepSWE and AutomationBench jobs were not hit. The rows are tied or pruned
(nemogsq-iq3xxs-max 24, nemogsq-iq2xs-max 21, gsq-iq2s-xhigh 18, quasar-q2kxl-xhigh 16, ablit-q4-xhigh 10, gsq-iq3s-xhigh 9,
quasar-iq3s-xhigh 3), so they get no fix suites.
LEFT RUNNING: effort-nemo-tb21-pi nemogsq-iq3xxs-max / -iq2xs-max (tied rows, started before the 14:45 rule, near the end).
Their DeepSWE max parts are off, so the max twins cannot complete. Unlike nemogsq-iq3s, they were not cancelled.
quasar-q8-xhigh (pruned): DeepSWE 107/113 + TB 2.1 done, so no fix and it is not ranked.
PUBLISHED: tb41.json only (Space 802ac6dc). The index rebuild had 0 differences, TB 2.1 and DeepSWE were unchanged apart from
GigaChat's restored unscored_tasks, and ties/speed were not rebuilt (index unchanged). The AutomationBench board (ec486f0a) is
at 75 rows: NemoChonk MXFP4 max and Abliterated Q2 xhigh replace their high rows; Nanbeige BF16 and LFM3 NVFP4 join.
Checks: page_check live ok, check_ab ok, check_fam only the 3 known stale FAILs. Monitor Space dbec9957: -fix2 suites get the
fix note. effort_table.json is unchanged.
LOW SCORES: scan_all found nothing under 5%; no cancellations.
### 2026-12-28 ~20:30 UTC: live queue controls (PR #261 + follow-up): acknowledged stop list, priorities, 60 s cycle
USER (~20:10): "yes, merge #261 with those changes and deploy".
- PR #261 (another coding agent, on top of the stop list, PR #258):
  - an unreadable stop.json pauses new launches until it can be read; the 5-minute fallback to an empty list is gone;
  - the controller logs `QUEUE_ACK <job> <revision>` once per control-dataset revision; `stop_list.py wait` returns on
    it, and `stop_list.py cancel` waits for it first;
  - `stop_list.py init` seeds stop.json; a missing file is an error;
  - job history is cached and reconciled every 15 min (active jobs every cycle);
  - `queues/<channel>.json` (channel = the controller job id) in OpenEvals/eval-queue-control holds priority overrides
    and signed additions (scripts/live_queue.py, scripts/queue_control.py).
- Follow-up (PR into #261):
  - CYCLE defaults to 60 s (the consolidated controller is staged with CYCLE=60); STOP_LIST_MAX_AGE is 30 s;
  - while paused, a loud `PAUSED: stop list unreadable since <t> UTC: <error>` line every cycle (also for an unusable
    queues file);
  - verify 1.3 WARNs on a pause longer than 10 min and when no QUEUE_ACK matches the current revision;
  - the four-source deploy: consolidate_queue.merge accepts the CPU API specs (cpu-basic / cpu-upgrade, as the scratchpad
    controller code did) and gpu_queue.controllers() ignores the Puli side controllers. From this swap on, the live
    controller runs the REPO's gpu_queue.py / consolidate_queue.py / live_queue.py (staged from $S/wt), no longer
    $S/cons/gpu_queue.py.
- SIGNED ADDITIONS STAY OFF: no signing key is provisioned (no durable private place for one in these ephemeral sessions),
  so the controller has no QUEUE_PUBLIC_KEY and rejects `add` entries. Adding work still goes through rebuilds and a swap
  until a key has a durable home. Priority changes need no key:
  `python scripts/queue_control.py priority <CONTROLLER_ID> <suite>__<key> high|normal|reset`, then `stop_list.py wait`.
- The monitor Space still reads the embedded QUEUE_B64 manifest (no stop entries, priorities or additions); verify reads
  the effective queue (scripts/queue_control.effective).

### 2026-12-28 ~21:05 UTC: stop list and live controls deployed (controllers 6b32c24a, then 6b32cd3c)
- Stop list (PR #258), deployed at 20:11 in controller 6b32c24a86e388ed32e6ad63 (240 specs; the stop-list block was patched
  into $S/cons/gpu_queue.py). Live test on the far-back pending spec ud35-tb41-pi__qwen4ud35-q4kxl: the entry was added at
  20:13:45 and picked up at 20:14:30 ("STOP skip", 1 stopped); it was removed at 20:14:50 and released at 20:15:52.
- Live controls (PR #261 + follow-up #263), deployed at 20:58 in CONTROLLER 6b32cd3c86e388ed32e6c3d0. One swap
  (swap_livectl1228*.sh, built on swap_plan250_1228.sh after that helper's swap 6b32c9b4):
  - 237 specs, 4 sources, request ~171 KiB, READY, "Sources retired", one controller;
  - first time with the REPO's controller code: CONTROLLER_FILES = gpu_queue.py, consolidate_queue.py, live_queue.py;
    env QUEUE_CONTROL_VERSION=1, CYCLE=60, STOP_LIST_REPO=OpenEvals/eval-queue-control; no QUEUE_PUBLIC_KEY (additions off);
    no AUTO_RERUN;
  - caps after the swap: H200 50/50, RTX 15/15; other flavors are only CPU (controllers, sandboxes, API rows).
  - LIVE TEST (spec ud35-tb41-pi__qwen4ud35-q4kxl, far back in the TB 4.1 stage):
    - stop entry added 21:00:43, QUEUE_ACK and "STOP skip" at 21:00:53, `stop_list.py wait` returned;
    - `queue_control.py priority 6b32cd3c... <key> normal` acknowledged at 21:01:53, then `reset` at 21:02:54. The spec was
      already non-priority, so nothing changed in the launch order; queues/6b32cd3c86e388ed32e6c3d0.json is now
      {"priority": {}};
    - the entry was removed 21:03:12; QUEUE_ACK and "STOP released" came at 21:04:06; the list is empty again.
- NEXT SWAPS: build on swap_livectl1228*.sh. It runs `consolidate_queue.py recover` from $S/wt (repo code at HEAD), no
  longer from $S/cons.

### 2026-12-28 ~21:35 UTC: all PRs straight into main; integration branch retired
- User, verbatim: "Straight to main" (answer to "daily sync PR, or PRs straight into main?").
- The integration branch `claude/local-ai-index-pi-evals` is retired: PR #265 merged it into main at 63f8ab15 (the branch
  was fast-forwarded to the same commit). Don't push to it or open PRs against it.
- From now on every change goes on a dedicated `claude/<topic>` branch cut from `main`, its PR targets `main`, and we merge
  it ourselves once CI is green. Swaps, the AutomationBench publisher and `scripts/verify` (`rules.WORK_BRANCH`) take code
  from `origin/main`.
- No controller swap was needed: controller 6b32cd3c86e388ed32e6c3d0 runs code identical to 63f8ab15.
- NEXT SWAPS: build on swap_main1228*.sh (copies of swap_livectl1228*.sh that fetch `main` and assert 63f8ab15 is an ancestor).

### 2026-12-28 21:38 UTC check (helper; Space d36c403a + 10ab1739; swaps 22:28 and 23:51, PRs #268 + #269)
- verify at 21:40: PASS 17, WARN 7, FAIL 0. H200 50/50, RTX 15/15, 81% of slots busy, no idle jobs or orphan sandboxes.
  Two WARNs fixed: tcap-fp8-xhigh sampling is now recorded (rules.SAMPLING_CHECKED, generation_config at 4aba5d78), and the
  effort-qwen4-tb21-pi SUITE_ROWS gate now includes swift-fp8-xhigh. Low-score scan: nothing below 5%, no cancellations.
- $250 plan (one release per provider per check, and only when that provider is free):
  - modal: ab-pi-rep2__api-glm54 COMPLETED 300/300 ($52.87), so ab-pi-rep3__api-glm54 was released (PR #268). It ran
    300/300 ($54.78), so both of modal's approved attempts are done.
  - inferact-vllm: rep2-deepswe-pi-api-dsf-max-fix-2 ended with 20/25 scored (4 Pi-install npm ETARGET, 1 verifier
    timeout). The incomplete fix comes first, so new suite rq-rep2dsf-deepswe-pi-fix3 (fix_part=3, 5 tasks) was queued and
    ran 5/5 scored. Attempt 2's DeepSWE is now 113/113 (4 graded tasks are from fix-3).
  - primeintellect: ab-pi-api__api-dsf-max COMPLETED 300/300 ($15.27), so ab-pi-rep2__api-dsf-max was released (PR #269,
    AB_API_DONE).
  - spend.py: $122.93 + fix-3. The fix-3 run is now on the list in $S/plan250/spend.py.
- Swaps:
  - 22:28: CONTROLLER 6b32e28707e612fe866f5510, from swap_c2138_1228*.sh. The '-fix3' suffix had to join the endswith
    tuples (6 places), or the c1020 gap2 order assertion fails.
  - 23:51: CONTROLLER 6b32f60607e612fe866f685d, from swap_c2138b_1228*.sh (215 specs, READY, "Sources retired", QUEUE_ACK).
  - The c2138 run script edits $S/rebuild_submit_wt.sh in place (backup .bak-c2138) to build and submit the fix-3 suite.
  - NEXT SWAPS: build on swap_c2138b_1228*.sh.
- Space publishes:
  - d36c403a: AutomationBench board with EFFORT_LABELS=1, 80/80 rows done.
  - 10ab1739: Qwen4 Swift FP8 (vLLM, xhigh) ranked #34 at 66.35 (DeepSWE 57.7 over 111/113, TB 2.1 75.0 over 88/88). The
    high row becomes an extra. A new DeepSWE board row (viz key PI-FT-Swift-FP8-XHIGH) comes with its vLLM memory figures.
  - The DeepSeek API rows are now costed at inferact-vllm's list price, 0.90/0.085/3.65 per M tokens (token counts unchanged).
  - TB 4.1 later attempts (Muse UD-Q5_K_XL, GSQ IQ3_XXS and IQ2_XS; Hy4.1 INT4).
  - page_check ok. check_fam: the 3 known stale "Base model chip" FAILs.
- Index build caveat: the builder counts the 4 npm-ETARGET trials of rep2 DeepSWE fix-2 as scored 0, which would move the
  DeepSeek API max row. For this publish, that job was left out (index_ended EXTRA_LEFT_OUT). Fix-3 covers those tasks now.

### 2026-12-29 00:38 UTC check (helper; Space a418de19; swaps 01:03, 01:33 and 01:47, PRs #271-#273)
- verify at 00:39: PASS 19, WARN 5, FAIL 0. After the swaps (01:50, gpus+worth): PASS 13, WARN 3, FAIL 0. H200 50/50, RTX 15/15,
  82% of slots busy, no idle jobs. Queue depth: H200 15.2 h, RTX 108.5 h. The WARNs are the known ones: Hy4.1 Uncensored's TB 2.1
  is not on the board yet, slow serving (Sabi, Hy4.1 Uncensored, Flint), dsf-iq1s-max at ~362 GPU-h. Low-score scan: nothing
  under 5%, no cancellations.
- $250 plan (one release per provider per check, each only once its provider was free):
  - inferact-vllm: rep2-deepswe-pi-api-dsf-max-fix-3 ended COMPLETED with 5/5 scored, so attempt 2 DeepSWE is 113/113.
    rq-rep2dsf-tb21-pi-fix was released (PR #271) and launched at 01:04 (6b33071b07e612fe866f7de3).
  - primeintellect: ab-pi-rep2__api-dsf-max COMPLETED with 300/300 ($15.30), so ab-pi-rep3__api-dsf-max was released (PR #273) and
    launched at 01:48 (6b33116e86e388ed32e72641).
  - modal: both approved attempts were already done.
  - spend.py: $143.72 (guard $300).
- Pi npm incident, ~19:59 UTC 12-28: "Preinstalling pi@1.10.0" failed with an npm registry 404/ETARGET for one batch of trials.
  Later trials installed fine. Damage:
  - rep2-tb21-pi-nemo-q4-gt-max ended at 67/88 scored. New suite rep2top-tb21-pi-fix (PR #272) reruns the 22 tasks as
    rep2-tb21-pi-nemo-q4-gt-max-fix (FIX_TASKS $S/rep2top_tb21_fix.json, H200, fix tier).
  - rep3-tb21-pi-nemo-q4-gt-max (still running) lost 11 trials, so it will end near 77/88. NEXT CHECK: queue its fix
    (rep3top-tb21-pi-fix, same pattern) once it ends.
  - effort-dsf-tb21-pi-dsfgsq-iq1m-max lost 3 trials and should still reach 85.
- Controller: 6b3306df86e388ed32e7125a (01:03, swap_c0038_1229*.sh), then 6b330de907e612fe866f8600 (01:33, swap_c0038b_1229*.sh),
  then CONTROLLER 6b33113186e388ed32e7260e (01:47, swap_c0038c_1229*.sh; dry 6b33110386e388ed32e724a8). 209 specs, READY,
  "Sources retired", QUEUE_ACK.
  - The c0038b run script edits $S/rebuild_submit_wt.sh in place (backup .bak-c0038b): it builds rep2top-tb21-pi-fix after
    rq-rep2dsf-deepswe-pi-fix3 and submits it after rep2-deepswe-pi-fix. Its legacy-view sed drops both lines.
  - NEXT SWAPS: build on swap_c0038c_1229*.sh.
- AutomationBench board a418de19 (EFFORT_LABELS=1), 80/80 rows done. The NemoChonk UD-Q8_K_XL and UD-Q4_K_XL rows are now their
  max runs (ab-pi-eff), replacing the high rows.
- Nanbeige4.3-3B BF16 AutomationBench attempt 1 (ab-pi-rest-nanb43-bf16v), a read-only check of all 300 *-full.json.gz traces:
  - No leaks. The system/user/tool messages hold no grader text. The hits for "assertion", "rubric" and "expected_" were task data
    (a SAML ticket, the rubric sheets the tasks name, sheet column names).
  - Only the api_search / api_fetch / base64_encode tools were used.
  - No loops: one task had 4 identical consecutive calls; 3.1% of all calls were duplicates. DeepSeek IQ1_S had 2.8%.
  - Every passed task made write calls, and no pass rests on negative assertions alone.
  - Its passes follow task difficulty, as the other 95 runs' do: 2 of the 69 hardest tasks, 99 of the 107 easiest.
  - It uses more tool calls per task than the median run (59 vs 38).
  - Verdict: the score is genuine. Script: $S/nanbchk/bin/abcheck.py, agree.py.
- Hy4.1 Uncensored (hy41acu-adq5q4) is ready to publish: DeepSWE 112/113 graded (with rq-deepswe-pi-hy41acu-adq5q4-fix), TB 2.1
  88/88. It is not published yet because, as a new llama.cpp row, it needs:
  - its viz row ($S/viz/build_rows.py: final_v8 score file, collect_pigpu costs, tokens with the Hy41 tokenizer, GGUF sizes);
  - a Hy4.1-flash KV entry (viz KV_GB and index.html KV_SPLIT; the memory guard);
  - runs.SUITE_ROWS "rq-tb21-pi" += hy41acu-adq5q4.
  NEXT CHECK: do it.
- DeepSeek API max: attempt 2 is complete on DeepSWE but not on TB 2.1 (its fix runs now), so the live index row stays at
  attempt 1. When the TB 2.1 fix lands, rebuild the index with fix-3 in place of fix-2's ETARGET trials and drop the c2138
  EXTRA_LEFT_OUT.
- Checked:
  - 6 old hf-sandbox jobs (TB 4.1 task images, created 12-28 08:21-12:13) are in no running log, and no ended job's log names
    their trial ids. They are not clearly ours, so they were left running.
  - ab-pi-rep2-lfm3-qadq40 was relaunched at 00:03 (6b32f8ef) and is progressing.
  - effort_table.json is unchanged.
  - ud35-tb21-pi-qwen4ud35-iq2xs launched at 23:45 (6b32f47d).

### 2026-12-29 02:08 UTC check (helper; swap 02:32, PR #275)
- verify at 02:09: PASS 19, WARN 5, FAIL 0. H200 50/50, RTX 15/15, 76% of slots busy, no idle jobs or orphan sandboxes, stop
  list empty. Queue depth: H200 14.6 h, RTX 108.5 h. WARNs are the known ones: 2.3 hy41acu-adq5q4 TB 2.1 not on the board,
  2.6 slow serving (Sabi, Hy4.1 Uncensored, Flint), 2.7 dsf-iq1s-max ~362 GPU-h, 3.7 Flint AutomationBench runs mostly at the
  50-step cap, 3.10 provisional below-top-effort rows. After the swap (02:34, gpus+worth): FAIL 0; H200 49/50 was one cycle
  between a job ending and the next launch (50/50 from 02:35).
- rep3-tb21-pi-nemo-q4-gt-max ended at 77/88 scored: 11 trials lost to the 12-28 ~19:59 npm ETARGET on "Preinstalling
  pi@1.10.0". New suite rep3top-tb21-pi-fix (PR #275, same pattern as rep2top-tb21-pi-fix) reruns the 11 as
  rep3-tb21-pi-nemo-q4-gt-max-fix (FIX_TASKS $S/rep3top_tb21_fix.json, H200, fix tier). Launched 02:33 (6b331bef).
- rq-rep2dsf-tb21-pi-fix__api-dsf-max ended COMPLETED (19 traces uploaded). Attempt 2 of the DeepSeek API max row is now
  complete on both benchmarks; the index rebuild with fix-3 in place of fix-2's ETARGET trials (and dropping the c2138
  EXTRA_LEFT_OUT) is still to do at the next publish.
- Controller: CONTROLLER 6b331bb207e612fe866f9cfc (02:32, swap_c0208_1229*.sh; dry 6b331b84). 206 specs, READY, "Sources
  retired", QUEUE_ACK. The c0208 run script edits $S/rebuild_submit_wt.sh in place (backup .bak-c0208): it builds and submits
  rep3top-tb21-pi-fix right after rep2top-tb21-pi-fix; its legacy-view sed drops both.
  - NEXT SWAPS: build on swap_c0208_1229*.sh.
- Not done this check: Hy4.1 Uncensored publish prep (00:38 NEXT CHECK item) needs a Space publish, which this sweep may not do.

### 2026-12-29 03:38 UTC check (helper; Space 0348e41c; swap 04:10, PR #277)
- verify at 03:39: PASS 18, WARN 6, FAIL 0. H200 50/50, RTX 15/15, 87% of slots busy (186/214 over 51 jobs), no idle jobs or
  orphan sandboxes, stop list empty. Queue depth: H200 9.4 h at 50 GPUs (close to the 8 h refill line), RTX 100.4 h. WARNs:
  2.3 hy41acu-adq5q4 TB 2.1 not on the board (published this check), 2.6 slow serving, 2.7 dsf-iq1s-max ~362 GPU-h, 3.3
  nvfp4-xhigh sampling not recorded (PR #277 records it), 3.7 inkling-q4-xhigh AutomationBench 4/13 at the step cap, 3.10
  provisional rows. Setup verify before the publish: PASS 7, WARN 2, FAIL 0.
- Space publish 0348e41c (parent a418de19):
  - Hy4.1-flash Uncensored AD-Q5_K-Q4_K (llama.cpp, high) ranked #31 at 69.35 (DeepSWE 71/113 = 62.8 over 113/113 graded,
    77.6 H200-h, $387.94; TB 2.1 75.9 over 87/88). New viz row, KV_GB "Hy4.1-flash" 5.27 GB at 262k, index.html KV_SPLIT
    and MEM_NGRAM entries for Hy4.1-flash; SUITE_ROWS rq-tb21-pi gains hy41acu-adq5q4 (PR #277).
  - DeepSeek-V4.1-Flash FP8 (API, max): attempt 2 complete (DeepSWE reads fix-3 in place of fix-2's ETARGET trials; TB 2.1
    88/88 with the 19-task fix); the c2138 EXTRA_LEFT_OUT is dropped. #2 78.9 -> #1 82.15 (DeepSWE 75.0 -> 77.9, TB 2.1
    82.8 -> 86.4); tied with #2.
  - NemoChonk-Nano-95B-A7B UD-Q4_K_XL (llama.cpp, max): TB 2.1 attempts 2 and 3 at 88/88 after their fix runs. TB 2.1 87.5 ->
    86.4, index 76.5 -> 75.95, still #8. DeepSWE attempts 2/3 part 4 still running (86 and 48 of 113 scored).
  - page_check (local and live) ok; check_fam has the 3 known "no Base model chip" FAILs.
  - DeepSeek API price was already at inferact's list price (0.90/0.085/3.65) since the c2138 publish.
- AutomationBench board: dry run (publish_ab.sh + check_ab) passed with no row changes, so nothing was uploaded.
  ab-pi-rest-hy41acu-adq5q4 is at 278/300 (ETA ~05:30) and joins at the next AB publish. Averaging the API AB attempts and an
  ab_provider label need build_ab_json/apply_ab changes; deferred to the AB index build.
- $250 plan (PR #277): released rq-rep3dsf-deepswe-pi-fix2__api-dsf-max-2 (inferact) and ab-pi-rep2__api-qwen4-xhigh2
  (primeintellect; ab-pi-rep3-api-dsf-max ended 300/300). spend.py rc 0, $165.78. Both launched at 04:11; the first DSF
  launch failed its reasoning-effort preflight on a provider 429 and the controller relaunched it at 04:12 (running).
- Controller: CONTROLLER 6b3332ca07e612fe866fb6da (04:10, swap_c0338_1229*.sh; dry 6b33329c). 183 specs, READY, "Sources
  retired", QUEUE_ACK 3403e5ec, livectl post ok. No new rebuild-script edit.
  - NEXT SWAPS: build on swap_c0338_1229*.sh.
- AutomationBench index preview: kept ranked rows without an attempt-1 result are sabi15-q8 (ab-pi-rest, 153/300 TASK lines)
  and flint-q4 (238/300). nvfp4, qwen4-piad-q8 and inkling-q4 are covered by their -xhigh AB runs.
- ud35: DeepSWE parts iq2xs-4, iq3s-4, q4kxl-1, q4kxl-4 still running; TB 2.1 iq2xs/iq3s/q4kxl running; AB iq2xs/iq3s/q4kxl
  running (launched 02:50-03:00); no ud35 TB 4.1 job yet.
- Low scan: no rows under 5%, no cancellations.

### 2026-12-29 06:38 UTC check (helper; AutomationBench board 0c334871; swaps 07:19 and 07:41, PRs #279 + #280)
- verify at 06:39 (gpus+worth): PASS 14, WARN 2, FAIL 0. H200 50/50, RTX 15/15, 85% of slots busy (176/206 over 49 jobs), no idle
  jobs or orphan sandboxes, stop list empty, QUEUE_ACK current. WARNs are the known ones: 2.6 slow serving (Sabi ~6 tok/s, Hy4.1
  Uncensored, Flint), 2.7 dsf-iq1s-max ~362 GPU-h. H200 sat at 49/50 from 06:42 to 07:44: the next H200 specs were h200x2; the new
  1-GPU fix specs filled it. Low-score scan: nothing under 5% at the rule's thresholds, no cancellations.
- Pi npm incident (12-28 ~19:59, "Preinstalling pi@1.10.0" ETARGET/404), follow-up: a scan of the logs of every ended eval job
  created 12-27 20:00 - 12-28 21:00 found more lost trials than the TB 2.1 repeats fixed at 00:38/02:08. Kept rows get fixes now
  (PR #280, PI1228_FIX, fix tier; FIX_TASKS $S/pi1228_{rep2_deepswe,rep3_deepswe,effort_deepswe,effort_tb21}_fix.json, full
  task names from the subset files since trial ids truncate them at 32 characters):
  - nemo-q4-gt-max DeepSWE attempt 2 86/113 -> rep2top-deepswe-pi-fix (27 tasks); attempt 3 75/113 -> rep3top-deepswe-pi-fix (38).
    That is why NemoChonk Q4 max's DeepSWE repeats are not on the board yet.
  - effort DeepSWE: dsf-q2kxl-max 20, inkling-q4-xhigh 37 (parts 1/3/4; part 2 still running), nemogsq-iq2xxs-max 13 (parts 1-3;
    part 4 still running), qwen4-piad-q8-xhigh 14 (effort-{dsf,inkling,nemo,qwen4}-deepswe-pi-fix{2,,2,3}).
  - effort TB 2.1: nemogsq-iq2xxs-max 81/88 -> 8, qwen4-piad-q8-xhigh 78/88 -> 11 (effort-nemo-tb21-pi-fix2, effort-qwen4-tb21-pi-fix).
  - Pruned/tied/dropped rows lost trials too (ablit-q2-xhigh, quasar-*, gsq-*, qwen4-q4/-q8/-iq1, tcap-q4km, nemogsq-iq2xs/iq3xxs
    effort TB 2.1): no fix (no new work for them).
  - NEXT CHECK: when inkling-q4-xhigh part 2 and nemogsq-iq2xxs-max part 4 end, check them for lost trials (fix_part=2 suite if
    needed). Scan script: $S/c0638_1229/unscored.py.
- $250 plan (PR #279): inferact-vllm's rq-rep3dsf-deepswe-pi-fix2 ended COMPLETED 29/29 scored, so the last held fix,
  rq-rep3dsf-tb21-pi-fix__api-dsf-max (19 tasks), is released (RQ_REP_DSF_HELD now empty). primeintellect's
  ab-pi-rep2__api-qwen4-xhigh2 ended 300/300 ($1.97) -> AB_API_DONE; ab-pi-rep3__api-qwen4-xhigh2 released. Both launched 07:20.
  spend.py rc 0, $195.99 (DeepSWE fix-2 $28.23 for 29 tasks, under 2x). Still held: the two api-inkling-xhigh AB attempts.
- Controller: 6b335ef886e388ed32e7a21d (07:19, swap_c0638_1229*.sh, 166 specs), then CONTROLLER 6b33643b07e612fe8670061d (07:41,
  swap_c0638b_1229*.sh; dry 6b33640b86e388ed32e7ac8c). 173 specs, READY, "Sources retired", QUEUE_ACK 3403e5ec, livectl post ok.
  - The c0638b run script edits $S/rebuild_submit_wt.sh in place (backup .bak-c0638b): one `for p in ...; do FIX_TASKS=... build
    ...; done  # pi1228` line after the rep3top-tb21-pi-fix build, and the 8 suites right after rep3top-tb21-pi-fix in the submit
    list; its legacy-view sed drops both. swap_c0638b_1229.sh: the effort-order filters now skip -fix2/-fix3 suites too.
  - NEXT SWAPS: build on swap_c0638b_1229*.sh.
- Publish: none. The only index change since 0348e41c would be DeepSeek API max attempt 3 (its DeepSWE fix-2 is in; TB 2.1 fix
  running), which publishes only when complete. NemoChonk Q4 max's DeepSWE repeats wait for the fixes above. ud35 TB 2.1 still
  running (iq2xs 58, iq3s 33, q4kxl 39 of 88 at 06:55), so no ud35 publish; their DeepSWE and AutomationBench attempt 1 are done.
- AutomationBench board 0c334871 (parent 0348e41c, EFFORT_LABELS=1): Hy4.1-flash Uncensored AD-Q5_K-Q4_K joins (ab-pi-rest,
  300/300, ended ~08:00); no other row changed; check_ab passed. flint-q4 attempt 1 at 282/300 (07:47, ETA ~09:00).
- sabi15-q8 AutomationBench attempt 1 (6b31c15c): 164/300 at 07:47, ~3 tasks/h; its 48 h limit ends ~12-30 01:54, so it will end
  near 215-220/300. NEXT CHECK after it ends: queue a fix suite for its unscored tasks (ab-pi-rest-fix pattern, kept row).
- Index preview: not built. Attempt-1 AutomationBench is still missing for flint-q4 (282/300) and sabi15-q8 (164/300); the
  other 32 kept ranked rows are covered (nvfp4, qwen4-piad-q8, inkling-q4 by their -xhigh runs).
- Filler: H200 pending 349 GPU-h (7.0 h at 50) after the fixes, RTX 94.5 h. Candidates if it drops under ~6 h (not queued): TB 4.1
  attempts 2-3 for dsfgsq-iq1m (#18, h200x2) and a TB 4.1 attempt at max for nemo-q4-gt-max (#8; its TB 4.1 rows are high or
  tools-template runs). muse15ora-2p5 (#17) has no TB 4.1 result and its gap2-tb41-pi spec is neither pending nor live: check.

### 2026-12-29 ~08:20 UTC: nemo-q8-gt-max attempts 2 and 3 queued (helper; PR #281, swap 08:21)
- User, 2026-12-29 ~07:20 UTC: "yes, queue the NemoChonk Q8 max attempts". This is the request deferred on 12-28 ("We can queue
  that later yes").
- NemoChonk-Nano-95B-A7B UD-Q8_K_XL (llama.cpp, max; nemo-q8-gt-max, #4 at 77.8, 1 attempt) gets attempts 2 and 3 on DeepSWE-113
  (parts 1-4) and TB 2.1. Its base nemo-q8-gt stays in TIED_1228_ROWS. The user's approval overrides the tie for these 10
  specs only: `queue_suites.TIED_1228_RELEASED` = `rep{2,3}top-deepswe-pi__nemo-q8-gt-max-{1..4}` and
  `rep{2,3}top-tb21-pi__nemo-q8-gt-max`. TIED_1228 goes from 160 to 150 specs.
- Everything else stays off: its AutomationBench repeats (ab-pi-rep2/3), TB 4.1, and every other tied row.
- verify 2.2 treats the 10 released specs as approved work, not as a tied-quant FAIL.
- Serving is the same as nemo-q4-gt-max's repeats: 1 H200 per job, N_CONCURRENT=4, not priority, in the "DeepSWE + TB 2.1
  repeats (top-30)" tier.
- Controller: CONTROLLER 6b336d8586e388ed32e7baff (08:21; dry 6b336d56; replaces c0638b's 6b33643b). Swap script
  swap_q8rep_1229*.sh, copied from swap_c0638b_1229*.sh. It adds the q8rep build assertion and a post-swap pending check (the
  post check's import was fixed in the run script after the swap and then run by hand: ok). No rebuild-script edit.
  - Checks: 178 specs, READY, "Sources retired", QUEUE_ACK 3403e5ec, request ~166 KiB, exactly one controller.
  - Caps: H200 50/50, RTX 15/15. The 2 l40s jobs are another team's pwc-paper-markdown jobs, not ours.
  - NEXT SWAPS: build on swap_q8rep_1229*.sh.
- All 10 specs are pending. They sit at positions 12, 17-20, 24 and 35-38 of 97 pending. Only 5 H200 GPUs of work are ahead of
  the attempt-2 TB 2.1 spec, and 21 ahead of the attempt-3 DeepSWE parts.
- Estimate: ~80 H200-h in all (~40 per attempt, from nemo-q4-gt-max's 32.7 H200-h DeepSWE plus TB 2.1; Q8 is a bit
  slower). Expected launches: attempt 2 ~09:30-11:30 UTC, attempt 3 ~12:00-16:00 UTC, as H200s free up.

### 2026-12-29 09:38 UTC check (helper; Space fc82e60f; swap 10:18, PR #285)
- verify at 09:40 (gpus+worth): PASS 13, WARN 3, FAIL 0. H200 50/50, RTX 15/15, 83% of slots busy (175/210 over 51 jobs), no idle
  jobs. WARNs: 2.2 effort twins (dsf-q2kxl-max, inkling-q4-xhigh, nemogsq-iq2xxs-max, qwen4-piad-q8-xhigh) not ranked yet, running
  only; 2.6 slow serving (Sabi ~5-6 tok/s, Hy4.1 Uncensored TB 4.1, Flint); 2.7 dsf-iq1s-max ~362 GPU-h. Queue depth before the
  swap: H200 355 GPU-h (7.1 h at 50), RTX 88.9 h. Setup verify before the publish: PASS 7, WARN 2 (3.7, 3.10), FAIL 0.
- Space publish fc82e60f (parent ae33b158; index.json + ties.json only): DeepSeek-V4.1-Flash FP8 (API, max) attempt 3 complete
  (rep3 DeepSWE fix-2 29/29, rep3 TB 2.1 fix 19/19). Index over 3 attempts: 82.15 -> 83.7 (DeepSWE 77.9 -> 79.9, TB 2.1
  86.4 -> 87.5), still #1, tied with #2 (+2.3, -1.3 to +5.9), first ahead of #3. build_index_json --compare: no other row
  changed. Memory guard ok; page_check local and live ok. The DeepSeek API price stays at inferact's list price.
- $250 plan (PR #285): primeintellect's ab-pi-rep3__api-qwen4-xhigh2 ended 300/300 ($1.90) -> AB_API_DONE; ab-pi-rep2__api-inkling-xhigh
  released, launched 10:19 (6b338930). inferact-vllm: rq-rep3dsf-tb21-pi-fix ended COMPLETED 19/19 scored ($5.90); inferact's
  plan work is done. spend.py rc 0, $203.78. Still held: ab-pi-rep3__api-inkling-xhigh.
- Stop list rev 142dd43e (ab-pi-rep2/rep3__tcap-nvfp4-xhigh) folded into OFF_KEYS as STOP_1229 (PR #285).
- Controller: CONTROLLER 6b3388f55a1feff1998fc4d3 (10:18, swap_c0938_1229*.sh; dry 6b3388c7). 162 specs, READY, "Sources retired",
  QUEUE_ACK 142dd43e, livectl post ok, request ~165 KiB. swap_c0938_1229.sh: prune assertion counts STOP_1229 as off, plan250
  assertions updated, c0938 stop-fold check. The run script's q8rep post check accepts live/completed (attempt 2 launched).
  - NEXT SWAPS: build on swap_c0938_1229*.sh.
- PI1228 scan: inkling-q4-xhigh effort DeepSWE part 2 (28/28 scored) and nemogsq-iq2xxs-max part 4 (28/28) lost no trials: no
  fix_part=2 suite needed.
- Index preview (private, not published): $S/c0938_1229/preview/ (build_preview.py). All 33 kept ranked rows but sabi15-q8 have
  AutomationBench attempt 1 (user: "You can leave it out" for sabi15-q8).
- nemo-q8-gt-max: attempt 2 running (DeepSWE parts 1-4, TB 2.1); attempt 3 DeepSWE part 1 and TB 2.1 launched ~10:15.
- dsf-q2kxl-max: DeepSWE fix (effort-dsf-deepswe-pi-fix2) running since 08:57 (5 of 20 done at ~10:20); publish its max row once
  graded. Its max AutomationBench (ab-pi-eff) and attempts 2/3 are running too; dsf-iq1s-max and dsfgsq-iq1m-max likewise.
- ud35: TB 2.1 iq2xs 84, iq3s 57, q4kxl 65 of 88; no ud35 publish yet.
- Low scan: nothing under the defer thresholds; no cancellations.
- Filler: H200 queue under 8 h (7.1 h). Candidates (not queued): TB 4.1 attempts 2-3 for dsfgsq-iq1m, a TB 4.1 attempt at max for
  nemo-q4-gt-max.
- AutomationBench board 68aa7da0 (EFFORT_LABELS=1): the three finished Flint rows join (Q8_0, UD-Q4_K_XL, UD-IQ1_M); no other row
  changed; check_ab passed. Slip: a first run without EFFORT_LABELS=1 went up as 5c0fcc58 (every row labelled "default") and was
  replaced ~4 min later by 68aa7da0. publish_ab.sh does not set EFFORT_LABELS itself: always run it as
  `EFFORT_LABELS=1 bash $S/abboard/publish_ab.sh`.

### 2026-12-29 ~11:00 UTC: index v0.3 goes live once, as the official version (helper)

- User decision ("Let's go with option 2"): no public preview of index v0.3. v0.3 (DeepSWE-113 + Terminal-Bench 2.1 +
  AutomationBench-300, a third each; definition of 2026-12-28) goes live once, as the official version, around 2026-12-31,
  after the user confirms. Until then the Space stays on v0.2.
- The code is behind a switch: `scripts/build_index_json.py --version v0.3` (default v0.2, byte-identical) and
  `scripts/space_index_v03.py` (pages read index.json's `meta.version`; with v0.2 they render exactly as now). Go-live steps:
  docs/INDEX_V03_SWITCH.md. Nothing uploaded.

### 2026-12-29 12:38 UTC check (helper)

- Verify (gpus, worth) ~12:45: PASS 10, WARN 4, FAIL 0. H200 49/50, RTX PRO 6000 15/15; one controller, 4 sources, not paused.
  H200 pending ~190 GPU-h (3.8 h at 50), under the 8 h mark. dsf-iq1s-max needs ~362 GPU-h (WARN 2.7). Busy share not measured.
- Space: two publishes, both with parent_commit and page_check before and after (the frontier charts show the known "no tip").
  - e9400c3b (parent 68aa7da0):
    - Qwen4 UD3.5 IQ2_XS (llama.cpp, xhigh) is new at #63, index 57.35.
    - NemoChonk GSQ-RCO IQ2_XXS (high) TB 2.1 attempt 3 is complete; the row stays #27 at 70.1.
    - The Nanbeige page note is added.
  - b3d77aff:
    - DeepSeek-V4.1-Flash GSQ-RCO IQ1_M at max is now the ranked row for that GGUF, at #18 with 72.85. The high row is an
      unranked extra (PR #290: SUITE_ROWS; viz key PI-DSGSQ-IQ1_M-MAX in $S/viz/build_rows.py).
    - Muse 1.5 Ora 2.5bpw TB 2.1 attempt 3 is complete: index 73.1 to 72.8.
- Nanbeige (user decision, 12-29: "keep BF16 and add the page note"):
  - BF16 (vLLM) stays the ranked row, and its GGUF quants stay pruned.
  - Note text, in index.html DS_ROW_NOTES for the three Nanbeige4.3-3B rows (BF16, Q8_0, Q4_K_M), shown in their hover cards and
    table notes: "Nanbeige4.3-3B is ranked on its BF16 weights served with vLLM. Nanbeige's own GGUF quants (Q8_0, Q4_K_M) score
    lower (index 26.9 and 25.2 vs 32.0), mostly on DeepSWE. llama.cpp serves this architecture at only 6–8 tokens/s per request,
    so many of their DeepSWE trials hit the agent time limit. On Terminal-Bench 2.1 the three are within about 4 points."
  - scripts/space_index_v03.py still applies to the noted index.html and keeps the note.
- PR #288:
  - ud35-deepswe-pi-fix covers 4 qwen4ud35-iq3s DeepSWE tasks, priority, on RTX, with the kombu/pebble tasks on cpu-xl.
  - SUITE_ROWS gains qwen4ud35-iq2xs.
  - $250 plan: rep2 inkling AutomationBench is done ($3.59) and rep3 inkling is released. spend.py total $207.38; nothing is held.
- Controller 6b33b3ad6653ff6ce528465b (13:21, swap_c1238_1229*.sh): 149 specs, READY, "Sources retired", QUEUE_ACK 142dd43e,
  livectl and q8rep posts ok.
  - The run script edits rebuild_submit_wt.sh in place (backup .bak-c1238). The legacy-view sed drops `# ud35fix` lines.
  - The ud35 greps match 'build ud35-deepswe-pi |'. The first try failed when the new fix line made the count 2.
  - NEXT SWAPS: build on swap_c1238_1229*.sh.
- PR #289: the v0.3 builder now reads ab-pi-ud35 as an AutomationBench attempt-1 suite. Before, the ud35 rows showed as incomplete.
- Index v0.3 preview (private, not published): $S/c1238_1229/preview/ (top20_diff.txt).
  - 33 ranked rows; 12 have all 3 AutomationBench attempts.
  - Top-20 versus the 09:38 preview: dsfgsq-iq1m (high) left, replaced by its max row, which waits for its own AB attempt 1.
    Qwen4 FP8 (API, xhigh) entered at #20. Ora 2.5bpw slipped 0.2. Every other row is the same.
  - Waiting on:
    - (a) AB attempts 2-3 for the 21 kept rows that have fewer than 3. Most are pending on RTX behind the DeepSWE/TB work.
    - (b) the max rows of dsf-q2kxl and dsf-iq1s.
    - (c) sabi15-q8 AB attempt 1 (48 h limit ~01:54 12-30).
- ud35:
  - iq2xs is published.
  - iq3s: DeepSWE 109/113 with the fix queued; TB 2.1 is still running.
  - q4kxl: DeepSWE 112/113; TB 2.1 is still running.
- dsf-q2kxl-max DeepSWE fix: 18 of 20 done at ~13:50.
- nemo-q8-gt-max attempts 2-3 are running.
- Low scan: nothing deferrable; no cancellations. gap3-tb41-pi__hy41acu-adq5q4 is very slow (6/50 at 12:50) and may hit 24 h.
- AutomationBench board: dry run with EFFORT_LABELS=1 changed no rows, so nothing was uploaded.
- Filler: the H200 queue is under 8 h. Candidates (not queued; ask the user): TB 4.1 attempts 2-3 for dsfgsq-iq1m, and a TB 4.1
  attempt at max for nemo-q4-gt-max.
- NEXT CHECK:
  - Publish the dsf-q2kxl max row once its fix is graded.
  - Publish ud35 iq3s and q4kxl when TB 2.1 reaches at least 85/88.
  - Rank dsfgsq-iq1m-max in the v0.3 preview once ab-pi-eff ends.
  - Handle the sabi15-q8 AB fix after 01:54.

### 2026-12-29 15:38 UTC check (helper)

- Verify (gpus, worth) at 15:39: PASS 12, WARN 4, FAIL 0. H200 49/50, RTX PRO 6000 15/15. Busy slots 181/202 (90%). One
  controller, not paused, no idle jobs. Pending work: H200 2.8 h at 50 GPUs, RTX 75 h. dsf-iq1s-max still has ~334 GPU-h queued
  (WARN 2.7, as before).
- H200 1-GPU gap (H200 had been at 49/50 since 15:02):
  - Cause: the only H200 specs waiting were h200x2 (AutomationBench attempts 2-3 of dsf-q2kxl-max and dsfgsq-iq1m-max). The only
    1-GPU H200 specs were deferred, and `gpu_queue.cycle()` gives a deferred spec only a GPU kind nothing else waits for. The
    RTX spill onto H200 is also off while an H200 spec waits.
  - PR #292 fixes it:
    - `gapnanb-tb41-pi` is no longer deferred. Its only live row is nanb43-bf16v, the kept Nanbeige row. It was deferred by
      design, not by the low-score rule, and its TB 2.1 is 47.1%, so rule 2.3 allows TB 4.1. Its pruned Q8_0 / Q4_K_M specs
      stay off.
    - TB 4.1 stage filler, all on H200:
      - gap3-tb41-pi + nemo-q4-gt-max: a first attempt at max on one H200 (TB 2.1 87.5%).
      - New suites rep2b-/rep3b-tb41-pi: dsfgsq-iq1m TB 4.1 attempts 2-3, on h200x2 with its first attempt's settings, 48 h.
        Its TB 2.1 is 75.0%, and attempt 1 scored 48/50. The jobs are named rep2-/rep3-tb41-pi-dsfgsq-iq1m, the names the
        board reads.
      - Verify 2.2 has a new `top30-base` exception, for the lower-effort row of a twin ranked in the top 30.
    - rep3-tb41-pi__q38fn-q4 stays deferred: its first TB 4.1 attempt scored under 5% (rule 2.1), and the row is #34.
  - Swap swap_c1538_1229.sh + _run.sh (copies of the c1238 scripts):
    - All checks kept. Updated assertions: gap3 keys + nemo-q4-gt-max; the stray-rep2-tb41 check allows dsfgsq-iq1m; two
      submit-order greps ignore the rep2b/rep3b insertion; the order lambda knows rep2b-/rep3b-.
    - Added a c1538 block. rep2b/rep3b are built after the ud35fix line (`# c1538fill`) and submitted right after rep3-tb41-pi.
    - The STOP_BEFORE_SUBMIT dry run passed on the second try. The first failed on the stray-rep2-tb41 assertion.
    - NEW CONTROLLER 6b33dc1462d8b2d468cd18bf (16:13): READY 140, "Sources retired", QUEUE_ACK 142dd43e. Request ~160 KiB.
      livectl and q8rep post checks ok. H200 50/50 at 16:13.
    - NEXT SWAPS: build on swap_c1538_1229*.sh.
  - Proposal, not changed: in `cycle()`, while an h200x2 spec waits and only 1 H200 is free, let a 1-GPU spec (deferred, or an
    RTX spill) take it. Hold that back only once the x2 has waited more than N cycles, so 1-GPU jobs don't starve it.
- Space publish b97509fb (parent b3d77aff). Memory guard ok; verify `--only setup --publish-dir` 3.8 PASS. page_check before,
  local and after: no errors (the frontier charts show the known "no tip").
  - Qwen4 UD3.5 Q4_K_XL (xhigh): new at #42, index 62.20. DeepSWE 55.4, 112/113; TB 2.1 69.0, 87/88.
  - Qwen4 UD3.5 IQ3_S (xhigh): new at #44, index 62.05. DeepSWE 58.6, 111/113 with its fix (re-scored; viz key PI-UD35-IQ3S, 5
    jobs); TB 2.1 65.5, 87/88. experts_gb 15.97 (IQ3_S) and 21.94 (Q4_K_XL).
  - NemoChonk UD-Q4_K_XL at max: DeepSWE attempt 2 is complete with its fix (111/113). Index 75.95 to 76.75, still #6.
  - PR #293: SUITE_ROWS["ud35-tb21-pi"] gains iq3s and q4kxl. GigaChat unscored_tasks restored. index.html unchanged (the
    Nanbeige note is kept).
- dsf-q2kxl-max: its DeepSWE fix (6b3375dd) was still at 19/20 at 16:30 (2 verifier timeouts), so the max row is not published
  yet.
- AutomationBench board: dry run with EFFORT_LABELS=1 changed no rows (84 rows; only dataset revisions moved), so nothing was
  uploaded. No row is labelled "default".
- Low scan: nothing deferrable, no cancellations. ab-pi-rest__flint-q2 ended (pruned row, launched before the pruning).
- $250 plan: inkling AutomationBench attempt 3 is done (300/300). spend.py total $210.92. Nothing is held.
- Index v0.3 preview (private, not published): $S/c1538_1229/preview/ (top20_diff.txt).
  - 35 ranked rows (+ qwen4ud35-iq3s #23 and -q4kxl #21). 14 have 3 AutomationBench attempts, 1 has 2 (nanb43-bf16v), 20 have 1.
  - Top-20 unchanged versus 12:38, apart from nemo-q4-gt-max 70.30 to 70.83.
  - Waiting on:
    - dsfgsq-iq1m-max and sabi15-q8: AutomationBench attempt 1;
    - dsf-q2kxl-max and dsf-iq1s-max: their max rows;
    - AutomationBench attempts 2-3 for 21 rows, mostly RTX, queued behind dsf-iq1s-max's effort work.
- NEXT CHECK:
  - Publish the dsf-q2kxl-max max row once its fix ends.
  - Watch the nanb43-bf16v and nemo-q4-gt-max TB 4.1 launches into 1-GPU gaps.
  - Handle the sabi15-q8 AutomationBench fix after 01:54 on 12-30.

### 2026-12-29 ~17:20 UTC: AutomationBench attempts 2-3 ahead of DeepSeek IQ1_S max work; Muse Q5_K_XL leaves v0.3 (helper)

- USER (~17:15, "Option 2 sounds good", to: "Move AutomationBench attempts ahead of the DeepSeek IQ1_S max-effort runs. That
  gets most models to 3 attempts by about Dec 31, but delays IQ1_S's max row, which then stays provisional at launch.").
- New queue order (verify 2.8, `rules.QUEUE_ORDER`, RULES.md): fix suites (not TB 4.1) > ud35 > AutomationBench coverage >
  ab-pi-eff > **ab-pi-rep2 > ab-pi-rep3** > effort reruns > DeepSWE + TB 2.1 repeats > all TB 4.1 > requests.
- Applied LIVE, no rebuild or swap: one commit to queues/6b33dc1462d8b2d468cd18bf.json (rev 02df119d) sets priority high on the
  23 pending ab-pi-rep2 (8) and ab-pi-rep3 (15) specs; QUEUE_ACK by 6b33dc14 at 17:19:56. Priority is a stable class, so the
  launch order is now rep2 > rep3 > dsf-iq1s-max's effort-dsf-deepswe parts 1-4 > its rep2top/rep3top DeepSWE + TB 2.1 > TB 4.1.
  At the change the only pending effort reruns and repeats were dsf-iq1s-max's, so the category move and a dsf-iq1s-max-only
  move launch the same jobs. A priority spec that waits holds its GPU kind from non-priority specs (RTX here).
- A fresh controller channel drops these overrides, so the rebuild's submit order ($S/rebuild_submit_wt.sh) now lists
  `ab-pi-rep2 ab-pi-rep3` right after `ab-pi-eff`; the next swap builds on swap_abreps_1229.sh (order assertion updated).
- USER (~17:20, "Yeah we can drop it"): muse15-q5kxl (Muse Q5_K_XL) leaves index v0.3: tied with the smaller muse15-q5km (Dec-28
  diff +0.31, 95% CI -2.89..3.49), not Muse's best row any more nor on the frontier. TIED_1228_ROWS + muse15-q5kxl (21 rows);
  its ab-pi-rep2 (job 6b33bf62 cancelled), ab-pi-rep3 and rep3-tb41-pi specs are off (TIED_1228 150 -> 153), folding stop-list
  entry "row muse15-q5kxl" (rev 9e4ee188). build_index_json --version v0.3 lists it as "left out: user 2026-12-29 ~17:20:
  dropped from v0.3, tied with muse15-q5km" (queue_suites.TIED_REASON). Muse's best row is now muse15-q5km (#7 in a local
  build); no rule or assertion assumed q5kxl was the best row (tests/test_tied_1228.py KEPT updated). Keep the stop entry until
  a swap built from this commit is live; then remove it.
- ETAs (UTC, rough; Muse/Qwen4 AutomationBench ~4-5 h on 1 RTX, NemoChonk ~6 h, DeepSeek IQ1_S ~31 h on 2 RTX):
  - attempt 2: 1-RTX rows ~12-30 03:00; dsf-iq1s-max (2 RTX, launched 17:22) ~12-31 01:00; H200 rows unaffected.
  - attempt 3: 1-RTX rows ~12-30 12:00; dsf-iq1s-max ~12-31 08:00 (launches when ab-pi-eff__dsf-iq1s-max frees 2 RTX, ~12-30 01:00).
  - dsf-iq1s-max max row: DeepSWE parts 1-4 launch ~12-30 06:00-12:00 -> ranked (1 attempt, provisional) ~12-31 morning
    at the earliest, ~18 h later than before; its 2nd/3rd attempts ~01-01/01-02.
- Verify (gpus, worth) with the new rules: PASS 13, WARN 3 (2.2, 2.6, 2.7 as before), FAIL 0; 2.8 "ab-rep2 > ab-rep3 >
  effort-dsf > index-repeats > tb41". H200 50/50, RTX 15/15.

### 2026-12-29 17:08 UTC verify (helper)

- Full verify at 17:09: PASS 15, WARN 7, FAIL 2. H200 50/50 and RTX PRO 6000 15/15 at 17:09; busy slots 174/204 (85%). One
  controller (6b33dc14), cycling. Pending work: H200 129 GPU-h (2.6 h at 50), RTX 1103 GPU-h (73.5 h at 15).
- 1.5 IDLE, fixed: rep3top-deepswe-pi__nemogsq-iq2xxs-max-1 (6b338f7c, rtx-pro-6000, created 10:46). It returned 0 log lines and
  /health, /metrics and /v1/models all gave 503 at 17:09 and again at 17:26. It was not flagged at 15:09 or 15:39, so it probably
  died or restarted after that. The cancel dry run found no sandboxes. Stop-list key added (rev 4e5eaaa7, QUEUE_ACK by 6b33dc14),
  then the job was cancelled at ~17:30. The key stays on the stop list, so the controller will not relaunch it on its own. A
  relaunch would rerun the part under the same run name. Removing the stop entry relaunches it (1 of MAX_TRIES 3 used).
- 1.1, after the cancel: H200 at 49/50 from 17:22. The only H200 specs waiting are rep2b-/rep3b-tb41-pi__dsfgsq-iq1m (h200x2)
  and the deferred rep3-tb41-pi__q38fn-q4. The RTX spill is off while an H200 spec waits, so this is the same gap as at 15:38.
  One-GPU kept-row specs that could fill it are pending on RTX: gap2-tb41-res-fix__nemogsq-iq2s/-iq2xs/-iq2xxs (fix tier), and
  the ab-pi-rep2 specs for qwen4ud35-iq2xs/-iq3s/-q4kxl. Nothing was changed (it needs a queue change).
- Known WARNs, no action: 2.2 inkling-q4-xhigh effort fix (running, let it finish); 2.6 slow servers (hy41acu-adq5q4,
  sabi15-q8); 2.7 dsf-iq1s-max ~334 GPU-h; 3.7 flint-q4 AutomationBench step cap; 3.10 provisional rows. 3.1 and 3.2 WARNed
  only for the cancelled job.
- dsf-q2kxl-max DeepSWE fix (6b3375dd) COMPLETED: 20 finished, 18 scored, 2 errored (one sandbox exit 137, one verifier
  timeout). Traces uploaded. The max row can be published.
- nemo-q8-gt-max attempt 2: TB 2.1 and DeepSWE parts 3-4 are done; parts 1 and 2 are at 25/28 each. Attempt 3: TB 2.1 is done;
  DeepSWE parts 1-4 are at 24, 22, 17 and 16 finished.
- 2026-12-29 MEMORY FIGURES CORRECTED (user; Space discussion 83; scripts/space_kv_cache.py). llama-fit-params b13638 on the GGUF
  headers: KV cache at 262k is 8.8 GB for Inkling 2 Mini (was 4.4; looped layers, 48 slots), 6.8 for Qwen4-35B-A3B (was 5.7) and
  8.2 for Qwen3.8-Flash-Next (was 7.4; both: indexer keys 512 B per layer and token). All their llama.cpp rows in results.json
  went up by that much, with index.html's KV_SPLIT and the KV_GB in results.json's meta. Any generator copy with the old KV_GB
  (viz/build_rows.py) must take the new values before it republishes results.json; EXL3 rows keep 5.7. Qwen4's vLLM rows
  (vllm_memory.py KV) also keep 5.7: not measured there. New rows: use scripts/gguf_memory.py, whose presets are updated.

### 2026-12-29 ~19:00 UTC: Mistral 5 Flash Preview API row launched on CPU (helper; PR #300)
- USER (~18:45): "launch a CPU (API) eval" of Mistral 5 Flash Preview (NemoChonk family). An exception to "no new rows" and to the
  $250 plan, for this row only. Model: public, not gated, released 2026-12-17 under the Mistral 5 Ecosystem Open-Weight Licence
  (modified MIT; Model-as-a-Service or companies above $1B revenue need a separate agreement). 422.1B total / 24.1B active MoE
  (512 routed experts, top-10, routed experts MXFP4, GDP linear-attention hybrid, 3-token MTP), 1M context, text + image in.
  Reasoning effort low / high (default) / max; card sampling temp 1.0, top_p 1.0, min_p 0.005.
- Served by HF Inference Providers through one provider, Mistral (`:mistral`), billed to huggingface. List price $0.105 in /
  $0.0125 cached / $0.30 out per M tokens, 262k max output. Probes (18:50): structured tool calls over multi-turn with the
  reasoning passed back. Efforts low/high/max are accepted. "xhigh" is also accepted without an error, so max is set
  explicitly. Decode is ~140 tok/s with a ~1 s TTFT. A burst of 64 concurrent requests got no 429s (~9.2k tok/s aggregate).
  Prompt cache hit 10,752 of 10,828 tokens on a repeated prefix. The router takes no temperature / min_p for it, so the
  provider's sampling applies.
- Row `api-nemoflash-preview` (models.yaml: effort max, 16 requests). Suites nfp-tb21-pi, nfp-deepswe-pi (113 tasks in 4 parts,
  ROW_TASKS) and ab-pi-nfp (AutomationBench attempt 1, 6 requests, as ab-pi-api). All cpu-basic, launched by hand at merge
  c1b38d9 from their built specs (gpu_queue.launch, labels queue=<suite>__<key>). They are NOT in any controller's queue and
  use no GPU. No board lists these suites yet, so the row stays off the boards until its runs are complete. Publishing it then
  needs the suites added to runs.BOARDS["tb21"]["suites"] and build_ab_json, plus memory figures if it is to appear on the
  memory charts.
- PROBE nfp-probe-tb21-pi-api-nemoflash-preview (6b33fd60d7c8c7969f50e54b, 8 TB 2.1 tasks, 8 requests): 8/8 passed in 4.5 min,
  0 errors, incl. large-scale-text-editing, which api-dsf-max failed at max. Tokens 1.28M in / 80k out. api-dsf-max used
  2.19M / 137k on the same 8 tasks, so ~0.58x.
- JOBS (18:54): nfp-tb21-pi-api-nemoflash-preview 6b3401f8d7c8c7969f50ec54; nfp-deepswe-pi-api-nemoflash-preview-1..4
  6b3401f9d7c8c7969f50ec58, 6b3401f962d8b2d468cd64c8, 6b3401f9d7c8c7969f50ec5c, 6b3401f962d8b2d468cd64ca;
  ab-pi-nfp-api-nemoflash-preview 6b3401f962d8b2d468cd64cc. Preflights: effort max accepted on all six. Reasoning history is not
  checked (API provider).
- COST ESTIMATE at list prices, from api-dsf-max's tokens: DeepSWE + TB 2.1 at 827M in / 797M cached / 13.1M out gives ~$17, and
  AutomationBench at 532M in / 456M cached / 10.6M out gives ~$17. So ~$34 at 1x tokens, ~$20 at the probe's 0.58x, and ~$70 at
  2x. Well under the ~$150 line, so all three benchmarks were launched.
- ETA (rough): TB 2.1 ~3-5 h, AutomationBench ~3-4 h, DeepSWE parts ~6-10 h (TIMEOUT_MULTIPLIER 2.5). Expected done by ~05:00 UTC
  on 12-30.
- Follow-up for the checks: trials lost to provider 429s or sandbox deaths get fix suites (paid API row: auto_rerun never reruns
  it). Attempts 2 and 3 only if the row ranks in the top 30 and the user approves the cost.

### 2026-12-29 18:38 UTC check (helper)

- Verify at 18:40: PASS 18, WARN 4, FAIL 2. H200 50/50, RTX PRO 6000 15/15; busy slots 176/204 (86%). No idle jobs, no
  orphaned sandboxes. FAILs: 3.4 one off-branch GIT_REF (known, expected); 2.5 the Mistral 5 Flash Preview probe job ran
  N_CONCURRENT=8 (that helper's probe; left as is). Pending work at 18:40: H200 0 GPU-h queued (H200 is filled by RTX spill
  once its jobs end), RTX 766 GPU-h (51 h at 15).
- Controller: 6b340384d7c8c7969f50ef4b since 19:01 (the new1229 helper's swap, GIT_REF c1b38d91, 148 specs). Its q8rep post
  check failed: the nemo-q8-gt-max repeat specs that had ended are no longer in the spec list. rep3top-deepswe-pi parts 3-4 of
  nemo-q8-gt-max still run (live). No duplicate launches. Stop list: "row muse15-q5kxl" removed (a controller built after
  PR #296 is live; no q5kxl spec in it), QUEUE_ACK by 6b340384 at cb1736e8. Left: 2 tcap keys, 3 new1229 holds.
- rep3top-deepswe-pi__nemogsq-iq2xxs-max-1: the stop entry removed at 17:40 worked: spec pending (not error). It waits
  behind the priority ab-pi-rep3 specs on RTX.
- PR #302: SUITE_ROWS["effort-dsf-tb21-pi"] + dsf-q2kxl-max. Viz key PI-DSG-UD-Q2_K_XL-MAX in $S/viz/build_rows.py
  (score file final_v8_PI-DSG-UD-Q2_K_XL-MAX.md: parts 1-4 + fix, 111/113 graded, 86 passed); costs_pigpu/tokens key from 5
  jobs (61.6 H200-h, $307.97).
- Space publish 115a0ad0 (parent b397bb5d). Memory guard ok; verify --only setup 3.8 PASS; page_check before, local and after:
  no errors.
  - DeepSeek-V4.1-Flash UD-Q2_K_XL (llama.cpp, max) is the ranked row for this GGUF: #2, 81.65. DeepSWE 77.7 (attempts
    [111, 109, 111] scored), TB 2.1 85.6 (88/88 x3). The high row (81.4) is an unranked extra.
  - NemoChonk UD-Q8_K_XL max: TB 2.1 attempts 2-3 counted, index 77.8 to 75.7 (#4 to #9). DeepSWE attempt 2 has 109/113
    scored, so it does not count yet. Attempt 3's DeepSWE parts 3-4 are still running.
  - NemoChonk UD-Q4_K_XL max: DeepSWE attempt 3 counted, index 76.75 to 77.3 (#6 to #5).
- AutomationBench board b397bb5d: 84 to 86 rows (Flint UD-Q2_K_XL and Nanbeige Q8_0, both pruned rows whose runs began before
  the pruning; their sibling quants were already on the board). check_ab.js all ok; no row labelled "default".
- PR #303: Mistral 5 Flash Preview (api-nemoflash-preview) is wired into the TB 2.1 board, the AutomationBench extras and the
  v0.3 AB attempt-1 suites, gated off (SUITE_ROWS["nfp-tb21-pi"] and build_ab_json.SUITE_ROWS["ab-pi-nfp"] empty). To publish
  it after ~05:00 12-30: add the row to both gates and add a DeepSWE viz key. Board name stays "Mistral 5 Flash Preview": that
  is the card's own title.
- Coverage gaps: DeepSWE attempt 2 has 109/113 for both dsf-q2kxl-max and nemo-q8-gt-max (4 unscored tasks each), so neither
  attempt 2 counts. Fix suites not queued in this check, to avoid a second swap right after the new1229 one; next check.
- Low scan: nothing deferrable; no cancellations.
- $250 plan: $210.92, nothing released.
- Index v0.3 preview (private): $S/c1838_1229/preview/ (top20_diff.txt). 33 ranked rows. dsf-q2kxl-max and dsfgsq-iq1m-max wait
  on AB attempt 1 (ab-pi-eff 270/300 and 261/300 at 19:30); sabi15-q8 at 219/300 (48 h limit 01:54 12-30).
- NEXT CHECK: queue the attempt-2 DeepSWE fixes for dsf-q2kxl-max and nemo-q8-gt-max; rank the two DeepSeek max rows in the
  preview once their ab-pi-eff ends; sabi15-q8 AB fix after 01:54.
### 2026-12-29 ~19:15 UTC: new rows Hy4.1-flash GSQ-RCO and Gemma 4 31B, queued last (controller 6b340384, helper)

User, ~18:15: "As for new models, I'd like to queue: 1 or 2 quants of [ISTA-DASLab/Hy4.1-flash-GSQ-RCO-GGUF], 2 Gemma 4 quants
based on [unsloth.ai/docs/models/gemma-4]. Note: these should go after everything queued now". PR #299 adds the rows and a new
last tier `new1229` (verify 2.8, RULES.md); swap `$S/swap_new1229_1229*.sh` (built on swap_abreps_1229) started controller
**6b340384d7c8c7969f50ef4b** at 19:01 (request 163 KiB, recover READY, old 6b33dc14 retired, exactly one controller, the 48
running jobs adopted with no relaunch, stop list ACKed at 19:02). The abreps order holds: ab-pi-rep2/rep3 right after ab-pi-eff.

| Row | Quant | Core / min VRAM (4 x 262k KV) | Flavor | Effort / history |
|---|---|---|---|---|
| hy41gsq-iq2xxs | GSQ-RCO-IQ2_XXS | 43.7 / 50.4 GB | rtx-pro-6000 | high (top), keep |
| hy41gsq-iq2s | GSQ-RCO-IQ2_S | 53.4 / 60.1 GB | rtx-pro-6000 | high (top), keep |
| gemma4-q4kxl | UD-Q4_K_XL (31B dense) | 17.8 / 42.1 GB | h200 | thinking on (no levels), tool-turns |
| gemma4-iq3xxs | UD-IQ3_XXS (31B dense) | 11.2 / 35.4 GB | h200 | thinking on (no levels), tool-turns |

- Hy GSQ: pinned 3391f588, Engram table via `--ple`, llama.cpp b13681 build (as hy41acu); its template equals hy41acu's served one.
  IQ2_XXS is the card's closest to base, IQ2_S has its best DeepSWE. Near the board's memory frontier NemoChonk holds 75-78 at
  42-61 GB, so these land on it only at ~75+. Licence: Tencent Hy License 1.0, like the other Hy4.1 rows.
- Gemma 4: 31B dense over 26B-A4B (much stronger at agentic tool use per the card); pinned c1ac76e9; sampling 1.0/0.95/64 from
  the docs. KV is the bulk of its memory (80 KiB/token f16 on 10 global layers: ~91 GB for 4 x 262k), hence h200. Its template
  keeps reasoning inside a tool loop and drops it from earlier final answers: new REASONING_HISTORY value `tool-turns`
  (preflight + verify 3.1). Licence: Apache 2.0.
- Suites: n1229-probe (8 TB 2.1 tasks + tok/s at 1 and 4 in flight, priority, diagnostic), then new1229-deepswe-pi (Hy 8 parts,
  Gemma 4 parts), new1229-tb21-pi, ab-pi-new1229, all last. TB 4.1 only by rule 2.3 (TB 2.1 >= 20%), later.
- Probes (n1229-probe, launched 19:12-19:31, 8 TB 2.1 tasks each; per-request gen tok/s at 1 / 4 in flight, 16k | 64k ctx):
  - hy41gsq-iq2xxs (rtx-pro-6000, 6b340624): **8/8**; 49.2 / 28.9 | 33.9 / 14.4; preflight keep, effort high; 0 unparsed.
  - gemma4-q4kxl (h200, 6b34071c): **5/8**; 73.9 / 48.2 | 68.9 / 40.1; preflight tool-turns; reasoning_content on every agent
    step (thinking on), no empty replies, 0 unparsed.
  - hy41gsq-iq2s (rtx-pro-6000, 6b340a4f): 48.3 / 28.2 | 32.9 / 13.8; preflight keep, effort high; trials running at 19:55.
  - gemma4-iq3xxs (h200, 6b340a92): 67.1 / 41.8 | 63.0 / 36.1; preflight tool-turns; trials running at 19:55.
  - Hy on one RTX PRO 6000 is under the ~20 tok/s rule at 64k with 4 in flight (14) but over it at 16k (29); it is like
    hy41acu on H200, a WARN for verify 2.6, not a blocker.
- The full runs are held by stop-list suite entries (rev 2ba66222) until the probes pass; then
  `stop_list.py remove --suite new1229-deepswe-pi`, `--suite new1229-tb21-pi`, `--suite ab-pi-new1229` and `wait`.
- Stop list: row muse15-q5kxl removed at 19:09 (rev cb1736e8, ACKed by 6b340384; the row is tied, built off since PR #296).
- Estimate, from hy41acu on H200 (DeepSWE ~10 h a part, TB 2.1 ~14 h, AutomationBench ~27 h): ~120-170 RTX-h per Hy row,
  ~90-120 H200-h per Gemma row. Gemma starts ~2-3 h after its stop entries go (H200 queue ~130 GPU-h); Hy starts after the
  ~70 h of RTX work ahead (around 2027-01-01).
- PR #300's Mistral 5 Flash Preview CPU API row is not in this swap's submit list (its own session queues it).
- **NemoChonk Q8 max dropped** (user ~19:45: "drop NemoChonk Q8 max"): nemo-q8-gt-max is tied with the smaller nemo-mxfp4-max
  (+0.15, 95% CI -5.0..5.5) and leaves index v0.3 ("left out", TIED_REASON "user 2026-12-29 ~19:45: dropped from v0.3, tied
  with nemo-mxfp4-max"). It joins TIED_1228_ROWS and TIED_1228_RELEASED is now empty, so its 10 DeepSWE/TB 2.1 repeat specs are
  tied (off) again (TIED_1228 163). Attempt 3's DeepSWE parts still running (6b33a6d2, 6b339b97) finish; no DeepSWE fix for
  attempt 2. Its v0.2 row stays on the live board. Stop-list entry "row nemo-q8-gt-max" (rev 124bd81e, ACKed by 6b340384)
  stays until a controller built from this PR is live. The next swap script copy drops the nemo-q8 repeat assertions.

### 2026-12-29 ~19:57 UTC: Mistral 5 Flash Preview API row, attempts 2 and 3 launched on CPU (helper; PR #305)
- USER (~19:20): "Yes, run attempts 2 and 3", for api-nemoflash-preview, before the Dec 31 index launch (asked at an estimated
  $40-140 more). Suites rep2nfp-/rep3nfp-{deepswe,tb21}-pi and ab-pi-rep2nfp / ab-pi-rep3nfp (scripts/queue_suites.py) copy
  attempt 1's specs: DeepSWE all 113 in the same 4 parts (ROW_TASKS = attempt 1's row_tasks_nfp.json), TB 2.1 all 88,
  AutomationBench 300 at 6 requests; Mistral, effort max, cpu-basic. Job names are the ones the boards and the index read as
  attempts 2 and 3 (job_prefix): rep<n>-deepswe-pi-api-nemoflash-preview-1..4, rep<n>-tb21-pi-api-nemoflash-preview,
  ab-pi-rep<n>-api-nemoflash-preview. verify: attempt_of reads ab-pi-rep<n>nfp as attempt n; the six suites are top-30
  exceptions for this row only. NOT in any controller's queue, no GPU.
- ATTEMPT 1 HEALTH (19:40): no 429s and no 5xx from the provider in any of the six jobs' logs or in the 172 finished traces. One
  provider error: 11 x 403 "Request blocked by guardrail policy" on TB 2.1 feal-differential-cryptanalysis (Mistral's guardrail;
  graded 0, as a model refusal). Sandbox errors only: 3 DeepSWE trials (503 / sandbox death). DeepSWE parts 2 and 4 COMPLETED
  (28/28), parts 1 and 3 at 29/29 and 27/28; TB 2.1 at 73/88 (long tail); AutomationBench 87/300.
- LOAD: attempt 1 ran 86 requests at once with no 429s. Attempt 2 keeps 16 per job (5 x 16 + 6 = 86); attempt 3's DeepSWE / TB
  2.1 jobs run 8 per job (5 x 8 + 6 = 46). Attempt 2 was launched first (19:44) and ran ~11 min with attempt 1's tail with no
  429s before attempt 3 (19:57). Peak ~150 while attempt 1's TB tail runs, ~132 after. Pi retries provider 429s (PR #222).
- JOBS, attempt 2 (19:44, merge e2465a5): rep2-tb21-pi 6b340dd1d7c8c7969f50ff13; rep2-deepswe-pi-1..4 6b340dd162d8b2d468cd766d,
  6b340dd1d7c8c7969f50ff15, 6b340dd162d8b2d468cd766f, 6b340dd162d8b2d468cd7671; ab-pi-rep2 6b340dd162d8b2d468cd7673.
- JOBS, attempt 3 (19:57, merge e2465a5): rep3-tb21-pi 6b341080d7c8c7969f51036c; rep3-deepswe-pi-1..4 6b341080d7c8c7969f51036e,
  6b34108062d8b2d468cd7a17, 6b34108062d8b2d468cd7a1a, 6b34108062d8b2d468cd7a1c; ab-pi-rep3 6b3411cd62d8b2d468cd7cf8 (20:03, same spec, 48h).
  The first ab-pi-rep3 job (6b341080d7c8c7969f510370) ended ERROR at its Pi install: npm 404 on a just-published
  @aws-sdk/nested-clients 3.998.12 tarball (listed in the registry, not yet served; served from 20:01). Relaunched once it was.
- COST ESTIMATE from attempt 1's recorded tokens (99 DeepSWE trials 819M in / 7.3M out; 73 TB 2.1 trials 60M / 1.4M), scaled
  to 113 + 88: ~1.0B in / 9.9M out per attempt. At list ($0.105 in / $0.0125 cached / $0.30 out per M) and the probe's ~96%
  cache hits that is ~$19 for DeepSWE + TB 2.1; AutomationBench ~$17 (api-dsf-max's tokens). So ~$25-40 per attempt, ~$50-80
  for both; ~$100 if cache hits are nearer 80%.
- ETA: attempt 2 DeepSWE ~21:00, AutomationBench ~22:30, TB 2.1 ~23:00 (attempt 1's TB tail is long); attempt 3 (8 requests)
  DeepSWE ~22:30, AutomationBench ~23:00, TB 2.1 ~01:00 on 12-30. All well before the Dec 31 06:00 cutoff.
- Follow-up for the checks: trials lost to provider errors or sandbox deaths get fix suites (rep<n>-deepswe-pi-api-nemoflash-
  preview-fix, rep<n>-tb21-pi-…-fix: the names runs.py reads after the attempt; paid API row, auto_rerun never reruns it).
  The row still needs the board plumbing for its suites (the 18:38 check's helper) before it can be ranked.

### 2026-12-29 ~20:45 UTC: no new 8-bit quants; ThinkingCap NVFP4 replaces FP8 in v0.3, LFM3 Q8_0 out (helper; PR #311, controller 6b341e43)
- USER (~20:40, "go with your 8-bit suggestion"), to: "Policy: no new 8-bit quants from here on. v0.3: swap ThinkingCap FP8 for
  ThinkingCap NVFP4 and re-queue NVFP4's AutomationBench repeats. Drop LFM3 Q8_0. Keep Qwen4 Swift FP8, Qwen4 pi-adapted Q8_0
  and Sabi-Noema Q8_0 for now, since they're those fine-tunes' only rows. Existing 8-bit scores stay on the v0.2 board."
  Data: live v0.2 ThinkingCap FP8 xhigh 61.70 [54.8, 68.4] vs NVFP4 xhigh 61.60 [55.8, 67.4]; v0.3 preview FP8 #22 (57.87),
  LFM3 Q8_0 #32 (10.17) vs QAD-Q4_0 #33 (8.93).
- Facts: rows tcap-fp8-xhigh, tcap-nvfp4-xhigh, lfm3-q80. tcap-nvfp4-xhigh at xhigh: AutomationBench attempt 1 (ab-pi-rest)
  300/300 (1 h 45 min on 1 RTX); DeepSWE 111/113 and TB 2.1 88/88, 2 attempts each (its rep3 DeepSWE/TB 2.1 stay off: OFF_KEYS
  top-30 rule of 12-27, so its v0.3 index_attempts will be 2). tcap-fp8-xhigh and lfm3-q80: every job COMPLETED (AB 3 x 300/300,
  DeepSWE + TB 2.1 attempt 1, TB 4.1 for FP8); nothing pending or running, so nothing came off the queue.
- PR #311: `queue_suites.NO_NEW_8BIT`, `EIGHTBIT_ROWS_1229` (the 30 8-bit local rows of models.yaml, grandfathered), `is_8bit`,
  `new_8bit_rows`; tests/test_8bit_policy.py fails and verify 2.4 WARNs on any other 8-bit row (models.yaml or queue); RULES.md 2.
  tcap-nvfp4-xhigh out of PRUNED_1228_ROWS, STOP_1229 = (), so ab-pi-rep2/rep3__tcap-nvfp4-xhigh are ON (rtx-pro-6000, xhigh).
  tcap-fp8-xhigh and lfm3-q80 = `EIGHTBIT_1229_ROWS`, in TIED_1228_ROWS (24 rows, still 163 tied specs: no pending keys) with
  TIED_REASON "user 2026-12-29 ~20:40: 8-bit not better than 4-bit; replaced by NVFP4 in v0.3" / "... ; QAD-Q4_0 kept"; their
  v0.2 rows stay. Verify 2.2 also matches a tied row listed under its own key (tcap-fp8-xhigh), not only its base.
- Same PR, the 18:38 to-do: `rep2top-deepswe-pi-fix2` = dsf-q2kxl-max DeepSWE attempt 2 (109/113 scored): koota-composite-trait-
  aspects, pwntools-tube-multiplexing (verifier timeouts; cpu-xl sandboxes), pest-character-class-coalescing, sqlfmt-create-table-
  ddl-formatting (sandbox 503). Job rep2-deepswe-pi-dsf-q2kxl-max-fix, h200x2, max, fix tier; FIX_TASKS
  $S/dsf_q2kxl_rep2_deepswe_fix.json; submitted right after ud35-deepswe-pi-fix.
- SWAP $S/swap_8bit_1229*.sh (copies of swap_q8drop_1229*, all entries kept; tied count check 22 -> 24 rows; the c0938 STOP_1229
  check became the 8bit check; + dsffix rebuild edit/check; + 8bit post check). Dry run then real swap under swap.lock: controller
  **6b341e43d7c8c7969f511577** (GIT_REF 49dd505c, request 162 KiB), READY 138 at 20:56:06, "Sources retired", old 6b340384
  cancelled, exactly one controller, 50 live jobs adopted, nothing launched by the swap. ab-pi-rep2/rep3 still right after
  ab-pi-eff, new1229 last. The Mistral 5 Flash Preview CPU jobs (nfp-*, rep2nfp-*, rep3nfp-*, ab-pi-*nfp) are not in the
  submit list (checked by the run script) and kept running. Caps H200 50/50, RTX 15/15.
- Stop list: "row nemo-q8-gt-max" (a controller built after PR #306 is live) and the two tcap-nvfp4-xhigh keys removed; ACKed by
  6b341e43 at e11da65b. The stop list is empty.
- ETA: ab-pi-rep2/rep3__tcap-nvfp4-xhigh are first in the RTX launch order; they launch as the running 1-RTX AB repeats end
  (~21:30-23:00) and take ~2 h each, so both should land by ~01:00-02:00 on 12-30, well before the Dec 31 06:00 launch cutoff.
  The dsf-q2kxl-max fix launches at the next free H200 pair (fix tier).

### 2026-12-29 ~21:45 UTC: index v0.3 bars show run-to-run intervals (helper; branch claude/v03-run-to-run-ci)

User, ~21:20: "yes, show run-to-run intervals in v0.3". `build_index_json.py --version v0.3` only (v0.2 output byte-identical):
`index_ci_low/high` and `<b>_ci_low/high` (b = deepswe, tb21, ab) are now 95% run-to-run intervals on the fixed tasks,
half-width t x s / sqrt(k) per benchmark with s the pooled within-row sd of `<b>_attempt_scores` over every row with >= 2
complete attempts, combined as sqrt(a^2 + b^2 + c^2) / 3. A row with >= 3 attempts uses its own sd only if its variance is
above the 95% chi-square bound (`run_sd_own`). The task-sampling intervals stay as `index_task_ci_*` / `<b>_task_ci_*`
(AutomationBench now as DeepSWE: Wilson for 1 attempt, t-interval of per-task means otherwise, no more Wilson over 300 x n).
Meta: `interval method` = run-to-run, `run-to-run sd` = pooled sd / df / rows per benchmark. All complete attempts are
pooled (no machine-readable flag for degraded attempts). Ties (paired task bootstrap) unchanged; nothing reads index_ci_*.
Page patch: whisker caption "95% interval, run-to-run (same tasks)", hover card shows both intervals, methodology explains
both. 18:38 preview data: pooled sd DeepSWE 3.2, TB 2.1 2.8 points; index half-width about +/-3.0 with one attempt
everywhere, +/-2.1 with two, +/-1.7 with three (task-sampling: +/-4.6 typical for one attempt, +/-3.7 for three). Preview
in $S/c_rtr_1229/preview/ (not published; the Space stays v0.2). Still 3 attempts per ranked row.

### 2026-12-29 ~21:50 UTC: Unsloth Muse 1.5 NVFP4 GGUF leaves v0.3 (helper; branch claude/drop-muse15-nvfp4)
- USER (~21:45): "I would also drop one the Muse NVFP4 duplicates (Unsloth one is a lossless version)". muse15-nvfp4
  (Unsloth NVFP4 GGUF, llama.cpp) is out; Meta's official NVFP4 muse15meta-nvfp4 (vLLM) stays as Muse's NVFP4 row.
- Live already: stop-list entry "row muse15-nvfp4" (ACKed by controller 6b341e43); its running ab-pi-rep3__muse15-nvfp4
  (6b33fad3) cancelled. rep3-tb41-pi__muse15-nvfp4 was pending (now off by the stop list); its other specs had finished.
- Code: muse15-nvfp4 in TIED_1228_ROWS (25 rows) with TIED_REASON "user 2026-12-29 ~21:45: dropped from v0.3, duplicates
  Meta's official NVFP4 (muse15meta-nvfp4, kept)"; ab-pi-rep3 and rep3-tb41-pi keys folded into _TD_PENDING (165 tied
  specs), so the next rebuild builds them off and the stop-list entry can then go. Its v0.2 scores stay on the boards.
- v0.3 preview (18:38 data, AB d40e37f, not published) in $S/c_mnv_1229/preview/: muse15-nvfp4 was #9 (68.17), now "left
  out"; every row below it moves up one, no score changes. No rebuild or swap here: the next scheduled check does it.

### 2026-12-29 21:38 UTC check (helper; Space 4f829752 + AutomationBench board e1493a6e; PRs #315, #316)

- Verify at 21:39: PASS 18, WARN 4, FAIL 2. FAILs: 3.4 one off-branch GIT_REF (known, another session's CPU jobs); 2.1 the
  low-score rule on gemma4-q4kxl DeepSWE (below). H200 50/50, RTX PRO 6000 15/15; busy slots 194/218 (89%); one controller
  6b341e43, not paused, QUEUE_ACK current; no idle jobs or orphaned sandboxes. At 23:40: H200 50/50, RTX 15/15, busy 78%.
- H200: the H200 queue ran dry as expected (0 GPU-h pending at 22:20). Freed H200s went to RTX-kind work (effort-dsf-deepswe-pi
  dsf-iq1s-max parts 2-3 on h200x2, tb41-res-nemogsq-iq2xs-fix on one H200) and ab-pi-new1229: the spill works, H200 stays 50/50.
- LOW SCORE: new1229-deepswe-pi__gemma4-q4kxl, DeepSWE attempt 1 at 1/75 scored (1.3%) over its 4 parts; weights 17.8 GB, above
  the ~16 GB small-model exemption. Traces read: the agent loop works (bash/read/edit calls, reasoning on every step); the model
  edits without running the tests and ends early. Rule 2026-12-24 applies: stop-list entry `prefix new1229-deepswe-pi__gemma4-
  q4kxl` (rev b83e8db5, ACKed by 6b341e43), the 4 parts cancelled at ~21:58 (6b341297, 6b3412da, 6b3412e0, 6b34161c). NEXT
  REBUILD: fold it into deferred_low.json "deepswe" ({"gemma4-q4kxl": [1.3, 75]}), not OFF_KEYS, then remove the stop entry.
  gemma4-iq3xxs (11.2 GB) is exempt and runs to the end; Gemma TB 2.1 and AutomationBench run as queued.
- NPM 404 (19:59-20:18 UTC): npm served a 404 for a just-published @aws-sdk/nested-clients tarball, so every Pi install in a
  sandbox started then failed (trial without a reward). Hit: Mistral 5 Flash Preview attempt 2 (DeepSWE 45 tasks, TB 2.1 53) and
  attempt 3 (DeepSWE all 113, TB 2.1 54); 1 trial of rep3-deepswe-pi-dsfgsq-iq1m-max-4 (yjs-map-conflict-detection; the attempt
  still has 110/113) and 2 of gap3-tb41-pi-hy41acu-adq5q4 (running; check its TB 4.1 coverage when it ends). Not seen after 20:18.
- PR #315: fix suites nfp-deepswe-pi-fix (attempt 1's 4 unscored DeepSWE tasks), rep2nfp-/rep3nfp-{deepswe,tb21}-pi-fix
  (FIX_TASKS $S/c2138_1229/nfpfix/fix_<suite>.json), cpu-basic, launched by hand at merge 33bdd271 (~22:16):
  nfp-deepswe-pi-...-fix 6b34311bd7c8c7969f5137a3 (ended 22:5x, 3 of 4 scored); rep2-deepswe-pi-...-fix-1/-2 6b34311bd7c8c7969f5137a5,
  6b34311bd7c8c7969f5137a7; rep2-tb21-pi-...-fix 6b34311bd7c8c7969f5137a9; rep3-deepswe-pi-...-fix-1..4 6b34311bd7c8c7969f5137ab,
  6b34311b62d8b2d468cda96f, 6b34311b62d8b2d468cda971, 6b34311c62d8b2d468cda973; rep3-tb21-pi-...-fix 6b34311cd7c8c7969f5137ae.
  Healthy at 23:05 (no unscored trials, a few provider 429 lines that Pi retries).
  - 12-30 ~00:5x: the six rep2/rep3 DeepSWE fix parts above (…a5, …a7, …ab, …96f, …971, …973) had ended in ERROR at startup,
    "Tasks not found in deep-swe": their FIX_TASKS came from results keys, which for unrewarded trials are Harbor's 32-character
    trial-name prefixes. They wrote no results. PR #320: run.fetch_tasks resolves exact ids or unique prefixes (TaskIds).
    Missing (no reward): attempt 2 DeepSWE 45 tasks, attempt 3 all 113. Relaunched from main 582928c3 with full names
    (FIX_TASKS $S/nfpfix2/fix_rep<n>nfp-deepswe-pi-fix.json), same settings (cpu-basic, N_CONCURRENT 16 / 8, effort max), same
    job names: rep2-...-fix-1/-2 6b345380d7c8c7969f519ed2, 6b345380d7c8c7969f519ed4; rep3-...-fix-1..4 6b345380d7c8c7969f519ed6,
    6b345380d7c8c7969f519ed8, 6b34538062d8b2d468ce0b88, 6b345380d7c8c7969f519eda. All found their tasks, Pi installed, trials
    running. Est. ~$25-30 (158 tasks at attempt 1's ~$0.15/task list price, plus CPU).
- PUBLISHED Space 4f829752 (parent 454ac4e5). Memory guard ok; verify --only setup 3.8 PASS (GigaChat unscored_tasks restored);
  page_check local and live: no errors (frontier charts: the known "no tip").
  - Mistral 5 Flash Preview MXFP4 (API, max): new at #3, index 79.20. DeepSWE 73.2 (attempt 1, 112/113 graded with its fix),
    TB 2.1 85.2 (88/88). PR #316 adds it to runs.SUITE_ROWS["nfp-tb21-pi"] and build_ab_json.SUITE_ROWS["ab-pi-nfp"]; DeepSWE
    viz key PI-NEMOFLASH-API in $S/viz/build_rows.py (score file final_v8_PI-NEMOFLASH-API.md: 4 parts + fix; collect_pi.py:
    $16.96 at list price, reasoning share with the DeepSeek tokenizer as a proxy, the model ships only tekken.json).
    Ties: tied with #2 (+2.4, -2.5..7.5) and #4. Its attempts 2-3 count once their fix runs end.
  - DeepSeek-V4.1-Flash GSQ-RCO IQ1_M (max): DeepSWE attempt 3 counted (110/113), index 72.85 to 73.70 (#18 to #17).
  - NemoChonk UD-Q8_K_XL max: attempt 3 DeepSWE ended at 109/113, so it does not count (dropped from v0.3; no fix queued).
- AutomationBench board e1493a6e (parent 4f829752): 86 to 87 rows, + Mistral 5 Flash Preview (300/300). check_ab.js all ok.
- Low scan: gemma4-q4kxl DeepSWE (above); nothing else deferrable.
- Index v0.3 preview (private, not published): $S/c2138_1229/preview/ (top20_diff.txt, vs $S/c_rtr_1229). 31 ranked rows; Mistral
  5 Flash Preview enters at #2; muse15-nvfp4 left out (user ~21:45). Waiting: dsf-q2kxl-max and dsfgsq-iq1m-max (AutomationBench
  attempt 1, ab-pi-eff), sabi15-q8 (attempt 1; 48 h limit 01:54 12-30).
- Queue depth (verify 1.4 WARN at 23:40): H200 0 GPU-h, RTX 406 GPU-h, combined 6.2 h. Proposed filler for the next check (PR +
  swap): DeepSWE/TB 2.1 attempts 2-3 for top-30 v0.3 rows with one attempt (nemo-mxfp4-max, hy41acu-adq5q4, qwen4ud35-*,
  muse15ac-iq2xxsrm, muse15ac-gsqiq2xxss), within REPEAT_TOP30 rules.
- NEXT CHECK: fold the gemma4-q4kxl stop entry into deferred_low.json at the next rebuild; sabi15-q8 AutomationBench fix after
  01:54; Mistral attempts 2-3 count once the fix runs end (publish then); hy41acu TB 4.1 coverage; queue filler.

### 2026-12-30 ~00:20 UTC: v0.3 top-30 repeat filler queued (helper; PR #318; controller 6b344e29)

- WHY: the 21:38 check found the queue short (H200 0 GPU-h, RTX 406 GPU-h, 6.2 h combined). The user (~22:00, asleep) said
  "make autonomous decisions". Approved filler: verify FILLERS #1, DeepSWE-113 + TB 2.1 attempts 2-3 for top-30 rows.
- PR #318 (merged 581c53d9): `REPEAT_TOP30_V03` joins rep2/rep3-{deepswe,tb21}-pi (index-repeats tier, above TB 4.1 and new1229),
  each row with its first attempt's models.yaml settings. The rows are kept local rows in the v0.3 preview top 30
  ($S/c2138_1229/preview/index.json) with one attempt: H200 hy41acu-adq5q4 (#14), swift-fp8-xhigh (#16, a kept 8-bit row),
  nanb43-bf16v (#27), flint-q4 (#29), puli15 (#30); RTX qwen4ud35-q4kxl (#19), -iq3s (#21), -iq2xs (#23, the ud35 rows pinned
  to b068eecc), muse15ac-iq2xxsrm (#22), muse15ac-gsqiq2xxss (#25). tcap-nvfp4-xhigh (#20, 2 attempts): its 3rd TB 2.1 and
  DeepSWE (8 parts) attempts are no longer in OFF_KEYS. 109 new specs: 4 DeepSWE parts + 1 TB 2.1 per attempt (row_tasks_rep.json
  + 10 rows, all 113 tasks; backup .bak-top30fill).
  - Left out: API rows; nemo-mxfp4-max (tied); the provisional high rows nvfp4, qwen4-piad-q8 and inkling-q4 (their xhigh
    reruns decide what is ranked: nvfp4-xhigh and qwen4-piad-q8-xhigh are not in the v0.3 preview at all, worth a look).
  - verify 2.2: rules.V03_TOP30_FILL excepts these rows, because the live v0.2 index ranks them #32-#95.
  - gemma4-q4kxl DeepSWE folded into deferred_low.json "deepswe" [1.3, 75]; its stop-list prefix was removed
    (rev 51cf340d, ACKed by 6b344e29), so its 4 parts run deferred, at the end of the H200 queue.
- SWAP $S/swap_top30fill_1229*.sh, now the newest swap scripts. They are copies of swap_8bit_1229* with every check kept. Added:
  a top30fill legacy view (the new specs dropped and the tcap rep3 specs off), the OFF_KEYS literal check updated, tied count 165/25
  (PR #314), new1229 allows gemma4's deferred DeepSWE, the top30fill pre/post checks, and the row_tasks install. The 8bit/new1229
  post checks now accept finished specs. STOP_BEFORE_SUBMIT dry run passed, then the real swap under swap.lock: controller
  **6b344e2962d8b2d468cdff4e** (GIT_REF 581c53d9, request 175 KiB), READY 219 at 00:20:21, "Sources retired", old 6b341e43
  cancelled, exactly one controller, 50 live jobs adopted (nothing relaunched), H200 50/50, RTX 15/15. The run script's
  new1229 post check failed: 28 of 32 full-run specs listed, because finished specs leave the request. 8bit post: its 3 specs
  had finished. The top30fill post check run by hand passed (109 specs pending/live). CPU API suites (nfp etc.) were not in the
  submit list.
- Queue depth after the swap: 138 pending. Non-deferred: H200 415 GPU-h, RTX 890 GPU-h (deferred: H200 23, RTX 4), about
  20 h combined over 65 GPUs.
- Stop list: "row muse15-nvfp4" stays. The repo build turns its specs off, but the fixed source peg/ac2 still has a launchable
  peg-deepswe-pi__muse15-nvfp4 that the controller skips only because of this entry.

### 2026-12-30 00:38 UTC check (helper; Space c2997442 + AutomationBench board 4ae322f3)

- Verify at 00:39: PASS 19, WARN 4, FAIL 1. FAIL: 3.4 one off-branch GIT_REF (known, another session's CPU jobs). H200 50/50,
  RTX PRO 6000 15/15; busy slots 179/216 (83%); one controller 6b344e29 with its 4 sources, QUEUE_ACK current (rev 51cf340d);
  queue 137 pending, H200 406 GPU-h, RTX 890 GPU-h, ~20 h combined; no idle jobs, no orphaned sandboxes. WARNs: 2.2 INFO-only
  exceptions, 2.6 slow serving (Sabi ~5.5 tok/s, Hy4.1 rows, Gemma Q4_K_XL AutomationBench), 3.7 flint-q4 AutomationBench
  attempts 2-3 mostly at the 50-step cap (as attempt 1), 3.10 provisional rows. No cancellations.
- PUBLISHED Space c2997442 (parent e1493a6e). verify --only setup 3.8 PASS (memory guard, GigaChat unscored_tasks restored,
  costs kept); page_check local: no errors; live: the known frontier "no tip" only.
  - DeepSeek-V4.1-Flash UD-Q2_K_XL (llama.cpp, max): DeepSWE attempt 2 counts with its fix (rep2-deepswe-pi-dsf-q2kxl-max-fix,
    112/113): DeepSWE 77.7 -> 78.6, index 81.65 -> 82.10 (#2).
  - Mistral 5 Flash Preview (API, max): TB 2.1 attempts 2-3 complete with their fixes (88/88 each): TB 2.1 85.2 -> 86.4, index
    79.20 -> 79.80 (#3). Its DeepSWE attempts 2-3 (68/113 and 0/113 before the fixes) count once the relaunched fix parts end.
  - TB 4.1: third attempts for Muse NVFP4 (vLLM), GSQ-RCO IQ3_S and IQ2_XS; DSF GSQ-RCO IQ1_M (high) 49/50 graded.
  - Ties and speed rebuilt; results.json and tb21.json rows unchanged. The live index stays v0.2.
- AutomationBench board 4ae322f3 (EFFORT_LABELS=1, parent c2997442): 87 rows. DeepSeek-V4.1-Flash UD-Q2_K_XL's high row is
  replaced by its max rerun (ab-pi-eff, 300/300), as build_ab_json's EFFORT_SUITE does. check_ab.js local and live: all ok.
- Low scan: nothing new to defer. gemma4-iq3xxs DeepSWE is at 0% but exempt (11.2 GB). flint-q4 AutomationBench attempt 2 reads
  2% at 50 scored (attempt 1 was 5.0%), with ~263/300 and ~223/300 done on attempts 2-3: let finish (little GPU time left; they
  complete the row's three attempts for v0.3), not deferred.
- Index v0.3 private preview: $S/c0038_1230/preview/ (top20_diff.txt vs c2138_1229). 32 ranked: DSF UD-Q2_K_XL max enters at #2
  (AB attempt 1); Qwen4 ThinkingCap NVFP4 drops from #20 to #21. Readiness:
  - (a) ranked rows with fewer than 3 AutomationBench attempts: dsf-q2kxl-max (attempts 2-3 running), dsf-iq1s (high, provisional;
    its max twin's attempt 1 at ~286/300), flint-q4 (attempts 2-3 running), hy41acu-adq5q4 (one attempt, no repeat queued) and
    nemo-mxfp4-max (one attempt of every benchmark: its repeats are off as TIED_1228, yet the preview ranks it #5). The last
    two need a decision before go-live.
  - (b) dsf-q2kxl-max ranked. dsfgsq-iq1m-max: ab-pi-eff at ~294/300, joins at the next build. dsf-iq1s-max: effort DeepSWE
    parts 1-4 running (part 4 began 23:47), ab-pi-eff ~286/300, TB 2.1 attempt 2 running.
  - (c) sabi15-q8 AutomationBench attempt 1 (ab-pi-rest) ends at its 48 h limit ~01:54 at ~250/300. A fix needs work first:
    build_ab_json counts ab_scored before merging a fix run, so a fix that adds missing tasks would never read as done. Left for
    the 03:38 check.
- NEXT CHECK: sabi15-q8 AutomationBench fix (code + rebuild); dsfgsq-iq1m-max into the preview; Mistral DeepSWE attempts 2-3 once
  the fix parts end (publish then); the nemo-mxfp4-max / hy41acu-adq5q4 AutomationBench repeats question.

## 2026-12-30 ~02:45: sabi15-q8 AutomationBench attempt 1 fix (PR #323)

- ab-pi-rest-sabi15-q8 (job 6b31c15c) ended at its 48 h limit ("Job timeout") at ~01:54. Only operations reached the private
  results dataset (50/300; last commit "operations done" 01:05): run.py uploads a domain only once all 50 of its tasks are done,
  so the ~200 tasks of the other five domains were lost with the job. 250 tasks are missing, not ~50.
- PR #323 (merged): new suite ab-pi-rest-fix, with the sabi15-q8 row of ab-pi-rest (same serving, build, effort, h200, N_CONCURRENT=4),
  priority, fix tier, JOB_TIMEOUT 24h. It runs as five jobs with one lost domain each (50 tasks; FIX_TASKS
  $S/sabi_ab_fix.json, domain-interleaved): ab-pi-rest-sabi15-q8-fix-1..5. At the original pace one domain takes ~10 h.
  build_ab_json (FIX_RUNS) and build_index_json.ab_attempts now merge fix runs before counting, adding tasks the original never
  finished (ab_merge.merge add_missing), so ab_scored and attempt completion include the fixes.
- Controller swap: new controller 6b346fa8d7c8c7969f51dd17 (READY 217 specs, "Sources retired", request ~179 KiB, 50 live specs
  adopted, H200 50/50, RTX 15/15, stop list row muse15-nvfp4 kept). Newest swap script: $S/swap_sabifix_1230_run.sh, which runs
  $S/swap_sabifix_1230.sh. The new1229, 8bit and top30fill post checks now accept finished specs, and a sabifix check was added.
- fix-1 (finance) launched at 02:45 as job 6b34702c. fix-2..5 are pending at the top of the fix tier and take H200s as they free up.
  The row reaches 300/300 once all five have uploaded, likely ~12-30 evening, depending on when H200s free up. v0.3 does not wait
  for it.

### 2026-12-30 03:38 UTC check (helper; Space 16bdcaa7 + AutomationBench board 29f1fd45)

- Verify at 03:39: PASS 18, WARN 4, FAIL 2. FAILs: 3.4 one off-branch GIT_REF (known, another session's CPU jobs); 2.1 the
  low-score rule on gap3-tb41-pi__sabi15-q8 (below). H200 50/50, RTX PRO 6000 15/15; busy slots 180/242 (74%); one controller
  6b346fa8 with its 4 sources, QUEUE_ACK current; queue 130 pending, H200 373 GPU-h (7.5 h), RTX 880 GPU-h, ~19.3 h combined
  (H200 spills onto RTX-kind work, so no filler needed); no idle jobs, no orphaned sandboxes.
- LOW SCORE: gap3-tb41-pi__sabi15-q8 (TB 4.1 first attempt) at 3.7% over 27/50 scored, not a small model. Rule 2026-12-24:
  stop-list entry `key gap3-tb41-pi__sabi15-q8` (rev 230487da, ACKed by 6b346fa8), job 6b332ddd cancelled at 03:45 (6 min before
  its 24 h limit, no sandboxes left). This PR adds `"sabi15-q8": [3.7, 27]` to deferred_low.json "tb41". NEXT REBUILD: the stop
  entry can then go (the spec builds deferred, at the end of the H200 queue).
- PUBLISHED Space 16bdcaa7 (parent 4ae322f3). verify --only setup 3.8 PASS; page_check local and live: no errors (frontier "no tip").
  - Mistral 5 Flash Preview MXFP4 (API, max): all six relaunched DeepSWE fix parts COMPLETED; attempts 2 and 3 reach 112/113 and
    111/113 graded, so all three attempts count: DeepSWE 73.2 -> 74.6, index 79.80 -> 80.50 (#3, rank unchanged). TB 2.1 88/88 x3,
    AutomationBench 3 attempts at 300/300: every attempt passes the gates, nothing left to open.
  - TB 4.1: NemoChonk GSQ-RCO IQ2_S (high) rerun shown; third attempts update for Muse NVFP4, UD-Q5_K_M, GSQ-RCO IQ2_XS/IQ3_S and
    DSF GSQ-RCO IQ1_M (high). results.json unchanged. Ties and speed rebuilt. The live index stays v0.2.
- AutomationBench board 29f1fd45 (EFFORT_LABELS=1, parent 16bdcaa7): 87 rows. ab-pi-eff finished for dsfgsq-iq1m-max (300/300) and
  dsf-iq1s-max (300/300, job 6b329cdb COMPLETED), so their max rows replace the high rows. check_ab.js local and live: all ok.
- Low scan: nothing else to defer. ud35-tb41-pi__qwen4ud35-iq3s is at 0/12 (the rule applies at 25 scored); check next time.
- Index v0.3 private preview: $S/c0338_1230/preview/ (top20_diff.txt vs c0038_1230). 33 ranked: dsfgsq-iq1m-max enters at #11
  (AutomationBench attempt 1); Qwen4 UD3.5 Q4_K_XL drops from #20 to #21; Mistral 75.07 -> 75.53 (#3). Readiness:
  - (a) AutomationBench attempts 2-3 still running (from each domain's own pace; a domain runs one task at a time): flint-q4 rep3
    ~12:00 12-30; dsf-q2kxl-max rep2 ~01:00 / rep3 ~04:40 12-31; dsf-iq1s-max rep2 ~06:00 / rep3 ~10:30 12-31; dsfgsq-iq1m-max
    rep2 ~10:20 / rep3 ~15:00 12-31 (its hr domain at 12/50; 48 h limit 17:25 12-31, ~2.5 h margin). nemo-mxfp4-max and
    hy41acu-adq5q4 have one attempt and none queued (waiting for the user).
  - (b) dsf-q2kxl-max (#2) and dsfgsq-iq1m-max (#11) ranked. dsf-iq1s-max: effort DeepSWE parts at 26/29, 19/28, 19/28, 15/28 (all
    scored), ETA ~08:30 12-30; its AutomationBench attempt 1 is done (61.7%).
  - (c) sabi15-q8 attempt 1: the five ab-pi-rest-fix jobs all run (fix-1..5 launched 02:45-03:11), ~10 h each, ETA ~13:00-14:00 12-30.
- Sabi AutomationBench attempts 2-3 will hit the 48 h limit (every finished task is in the job log, saved as
  $S/c0338_1230/logs/<job>.txt). At 03:38: ab-pi-rep2__sabi15-q8 (6b32de4d, started 22:10 12-28, limit 22:10 12-30) at 160/300:
  operations 33, support 28, marketing 28, sales 27, finance 25, hr 19 of 50; only operations should finish (~18:50), so ~250 tasks
  will be lost. ab-pi-rep3__sabi15-q8 (6b3320ef, started 02:54 12-29, limit 02:54 12-31) at 139/300: operations 29, sales 26,
  support 25, marketing 23, finance 20, hr 16; operations should finish (~21:30), sales barely (~02:25 12-31), so 4-5 domains
  will be lost. Plan once each ends: fix suites ab-pi-rep2-fix / ab-pi-rep3-fix on the ab-pi-rest-fix pattern (one missing
  domain per job, same serving, JOB_TIMEOUT 24h, fix tier), and FIX_RUNS keyed by attempt: today build_ab_json.FIX_RUNS and
  build_index_json.ab_attempts merge fix runs into attempt 1 only. That is ~4-5 + 3-4 H200 jobs of ~10 h each.
- NEXT CHECK: dsf-iq1s-max ranks once its effort DeepSWE parts end; the sabi15-q8 attempt 1 fixes; flint-q4 rep3; ud35 TB 4.1
  low-score check; fold the gap3-tb41-pi__sabi15-q8 stop entry at the next rebuild.

### 2026-12-30 ~05:30 UTC: Hy4.1-flash Uncensored TB 4.1 24 h-limit fix (helper; PR #326; controller 6b349753)

- gap3-tb41-pi__hy41acu-adq5q4 (TB 4.1 first attempt) hit its 24 h job limit with 17 of 50 tasks scored. PR #326 (merged 98b24691):
  new suite gap3-tb41-res-fix, the row's serving (h200, JOB_TIMEOUT 24h), its 33 unscored tasks in 3 parts of 11
  (FIX_TASKS $S/gap3_tb41_res_fix.json), in the TB 4.1 stage (not priority), after gap2-tb41-res-fix, as gap2-tb41-res-fix did.
- Controller swap ($S/swap_gap3fix_1230_run.sh, which runs $S/swap_gap3fix_1230.sh; copies of the sabifix scripts with every
  check kept plus a gap3fix pre/post check; now the newest swap scripts): dry run, then the swap at 05:32. New controller
  **6b34975362d8b2d468ce894a** (GIT_REF 98b24691, 205 specs, request ~177 KiB), old 6b346fa8 retired, live jobs adopted, nothing
  relaunched. Post checks ok: sabifix (5 specs live), top30fill (105 repeat specs pending/live), gap3fix (3 specs pending).
  Stop list unchanged by the swap (row muse15-nvfp4, key gap3-tb41-pi__sabi15-q8).

