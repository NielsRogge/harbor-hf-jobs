# Rules the verify skill checks

Sources: AGENTS.md, PLAN.md (timestamps below are its entries), README.md, docs/HANDOFF.md. Constants live in
`scripts/verify/rules.py`, the decisions in `scripts/verify/logic.py` (unit-tested in `tests/test_verify.py`). When the
user changes a rule, change it in rules.py and here, with the PLAN.md entry.
The leaderboard's rules as a whole (shown, hidden, ranked, queued) are summarised in `docs/LEADERBOARD_RULES.md`: update it too.

## 1. All GPUs busy, no idle jobs

- **Caps, exactly full** (AGENTS.md): H200 <= 50 and RTX PRO 6000 <= 15, both a ceiling and a target. Count GPUs, not
  jobs (`h200x2` = 2), over RUNNING + SCHEDULING jobs from `hf jobs ps --namespace huggingface --limit 0` (without
  `--limit 0` sandboxes hide GPU jobs). Jobs labelled `project=farm` don't count (user, 2026-12-24 08:40).
- **Flavors**: only `h200*` and `rtx-pro-6000*` GPUs. llama.cpp/vLLM builds run on `cpu-performance` or `cpu-xl`.
  Jobs that aren't ours (no Harbor/queue labels) are reported, not counted against us.
- **One consolidated controller** (label `gpu-queue-controller=1`, `queue-suites=consolidated`) with 4 sources:
  peg/ac2, ora-puli, puli15 TB 2.1 and our own dry source, plus at most one extra dry source holding only diagnostic
  suites (`rules.DIAGNOSTIC_SUITES`, `pb-*`: the PerceptionBench pilot, user 2026-12-31 ~08:50 UTC). No source controller
  may still be running. Its last cycle line must be recent (<= 15 min). The worth-running and order checks (2.1, 2.2, 2.7,
  2.8) skip diagnostic specs; 3.4 warns on their GIT_REF while it is off main.
- **Queue depth**: >= ~8 h of launchable (pending, not deferred) work per GPU kind at the full cap (2026-12-27 09:08).
  The estimate is rough (rules.py ROUND_H per 4-task round). When short, queue an approved filler without asking
  (AGENTS.md "Use all allowed compute"): 2nd/3rd attempts for top-30 rows, TB 4.1 gap rows, fix suites, rep3 TB 4.1,
  missing benchmark/quant pairs, ab-pi-top30. Ask first before changing the benchmark mix or anything the user paused.
- **Idle rule** (2026-12-27 01:55, after the 00:08 sweep cancelled jobs whose agents were only inside long tool calls).
  A job is idle only if:
  1. its model server is dead or not serving (live `/metrics`; fermion: `/health`), or
  2. it had 0 busy slots and no requests for 45+ min **and** every running trial is past its agent limit + 30 min
     (DeepSWE 5,400 s x TIMEOUT_MULTIPLIER 2.5 = 13,500 s; TB 2.1 per task, 600-12,000 s x 2.5; TB 4.1 28,800 s), or
  3. all its trials are done and it is not uploading or exiting.
  A finished job retrying its upload is never idle. An idle job is cancelled and its GPU refilled.
- **24 h limit**: a job that hit it needs a fix suite (FIX_TASKS) for its unscored tasks, or a note why not.
- **Orphaned sandboxes**: a sandbox whose trial already logged its TRIAL line (30+ min ago) is an orphan; cancel it.
- **Busy-slot share**: 60-80% is normal for agentic evals (agents spend time in tool calls); well below that, look.

## 2. Every running eval is worth running

- **Low scores** (2026-12-23 15:00 / 16:10, 2026-12-24 09:10). Defer (don't cancel what's done; stop the rest):
  - (a) a first attempt under 5% once >= 50% of the benchmark's tasks are scored. Small models (weights <= ~16 GB) are
    exempt and run to the end;
  - (b) a 2nd/3rd attempt under 5% after 25+ scored tasks (no size exemption).
  Record deferrals in `harbor_hf/benchmarks/deferred_low.json`.
- **Repeats only for the live top 30**: 2nd/3rd attempts and AutomationBench only for rows in the live `index.json`
  top 30 (2026-12-25 20:40). New repeats are queued only for the top 30. Ranks move, so there is a margin (user
  delegated; decision 2026-12-27 12:04): a row that dropped to #31-35 after its repeats were queued keeps them (INFO),
  since those repeats decide whether it belongs in the top 30. At #36 or lower (or unranked), its pending repeats are a
  FAIL (defer them); running ones are a WARN (let them finish). The margin is by rank alone: verify can't tell a new
  pending spec from one queued while the row was in the top 30.
  Exception (user-approved, 2026-12-27 ~13:40): `ab-pi-frontier`, AutomationBench with Pi for the index-vs-VRAM Pareto
  frontier rows outside the top 30 (Loyal Puli 1.5 `puli15`, Muse 1.5 Uncensored GSQ-RCO IQ2_XXS_S `muse15ac-gsqiq2xxss`,
  Magnitude IQ2_XXS `muse15mag-iq2xxs`, Uncensored IQ2_XXS_RM `muse15ac-iq2xxsrm`): INFO, whatever their rank
  (`rules.TOP30_EXCEPTIONS`). Only those rows in that suite; LFM3 1.7B is not approved. The suite also runs the two
  top-30 frontier rows Ora 3.1bpw / 2.5bpw (`muse15ora-3p1` #10, `muse15ora-2p5` #15; user, 2026-12-27 ~14:05): they
  pass by rank like any top-30 row and are not in the exception list.
  Exception (user-approved, 2026-12-27 ~19:50: "AutomationBench for the remaining rows, then new models"): `ab-pi-rest`,
  AutomationBench with Pi for every other ranked local index row (`AB_REST`, 57 rows, low scorers included): INFO for
  any row ranked on the live index (`rules.TOP30_EXCEPTIONS["ab-pi-rest"] = "*"`); a row there that is unranked follows
  the normal rule. API rows and rows off the queue (sa27-*, OFF_KEYS, licence holds) are not in it.
  Exception (user-approved, 2026-12-27 ~20:45, effort policy): the `effort-*` suites (`EFFORT_FAMILIES`), one DeepSWE and
  one TB 2.1 attempt at the model's top reasoning effort for the ranked NemoChonk, DeepSeek-V4.1-Flash, Qwen4 and Inkling
  rows. Their rows are effort twins (`<row>-max`, `<row>-xhigh`, `api-qwen4-xhigh2`): INFO when the BASE row is ranked
  on the live index, whatever its rank. In `ab-pi-rest` the same holds for a twin of a ranked row.
  Exception (user request, 2026-12-27 ~21:15): new request rows whose AutomationBench run is queued in `ab-pi-rest` with
  their first attempts (`rules.AB_REST_REQUESTS`: AtomicChat Hy4.1-flash Uncensored `hy41acu-adq5q4`): INFO while unranked.
  Exception (user request, 2026-12-28 ~17:40): the Unsloth Dynamic v3.5 Qwen4 rows (`rules.UD35_ROWS`, `qwen4ud35-*`):
  AutomationBench attempts 1-3 (`ab-pi-ud35`, `ab-pi-rep2/3`) and TB 4.1 (`ud35-tb41-pi`, queued before their TB 2.1
  lands: 2.3 INFO) are approved while unranked. Their tier `ud35` (DeepSWE + TB 2.1 + AB attempt 1) comes right after the
  fix suites in `rules.QUEUE_ORDER`.
  Exception (user request, 2026-12-29 ~18:15): the new rows `rules.NEW1229_ROWS` (ISTA-DASLab Hy4.1-flash GSQ-RCO IQ2_XXS / IQ2_S
  `hy41gsq-*`, Unsloth Gemma 4 31B UD-Q4_K_XL / UD-IQ3_XXS `gemma4-*`): AutomationBench attempt 1 (`ab-pi-new1229`) is approved
  while unranked. Their tier `new1229` (DeepSWE + TB 2.1 + AB attempt 1) is LAST in `rules.QUEUE_ORDER`; TB 4.1 only by 2.3.
  Exception (user request, 2026-12-30 ~17:30, Space discussion #125): Ora's 2.5bpw v2 file (`rules.ORA2_ROWS`,
  `muse15ora-2p5v2`, pinned to a3a81973; Ora replaced the file under the same name on 2026-12-28): AutomationBench attempt 1
  (`ab-pi-ora2`) is approved while unranked. Its tier `ora2` (DeepSWE + TB 2.1 + AB attempt 1) comes right after `ud35`.
  Exception (user request, 2026-12-30 ~17:50: "We can queue the NemoChonk-Flash and Gemma 4 26B-A4B GGUFs"): the new rows
  `rules.NFG_ROWS` (ggml-org's MXFP4 GGUF of Mistral 5 Flash Preview `nemoflash-mxfp4`, h200x2, effort max; Unsloth Gemma 4
  26B-A4B UD-Q4_K_XL `gemma426-q4kxl`, one RTX PRO 6000): AutomationBench attempt 1 (`ab-pi-nfg`, 6 requests for the 2-GPU
  row) is approved while unranked. Their tier `nfg` (DeepSWE + TB 2.1 + AB attempt 1) comes right after `ora2`.
  Exception (user request, 2026-12-31 ~13:15: "yes, add both sizes and the Gemma QAT"): turboderp's NemoChonk-Nano EXL3
  2.12 / 3.12 bpw (`nemoexl3-2p12`, `nemoexl3-3p12`, TabbyAPI 263a7408 + ExLlamaV3 1.7.6, effort max) and Unsloth's Gemma 4
  26B-A4B QAT UD-Q4_K_XL (`gemma426qat-q4kxl`, served as `gemma426-q4kxl`, no MTP drafter), in `rules.NFG_ROWS`:
  AutomationBench attempt 1 (`ab-pi-ngq`) is approved while unranked; their first attempts (`ngq-*`) are in tier `nfg`
  after the nfg suites, attempts 2-3 and TB 4.1 in `cov3a` / `cov3b`; the QAT row's DeepSWE attempts 2-3 are deferred
  (`queue_suites.DEFER_KEYS`, "Gemma 4 bad at DeepSWE").
  Exception (user request, 2026-12-31 ~15:30: "models of .../discussions?status=open&sort=reactions (I would only do models
  with at least 20 likes on the model repo which havent been evaluated yet)"; "no new model rows" lifted for these five only):
  `ornith15-q4km`, `bonsai25-q20` (Q2_0 on stock llama.cpp; PTQ1_0 / PQ2_0 and any LLAMA_BUILD are FAILs), `minicpm5-q4km`
  (enable_thinking true), `sparkx26-q4km` (effort high = its top and default), `ling3t-q6k` (LLAMA_CTX / PI_CONTEXT_WINDOW 131072), all llama.cpp b13119 on one
  RTX PRO 6000, in `rules.SPR_ROWS` / `rules.NFG_ROWS`: AutomationBench attempt 1 (`ab-pi-spr`) is approved while unranked;
  their first attempts (`spr-*`) are in tier `nfg` after the ngq suites, attempts 2-3 and TB 4.1 in `cov3a` / `cov3b`.
  The 4B, MiniCPM5, Bonsai and Ling rows are small models (<= 16 GB): their first attempts run to the end.
  Exception (user request, 2026-12-31 ~15:15: "Ok some more requests"): NetProjects' LayerFit-Q4_K_XL GGUF of Nemotron Labs
  Cascade 3 30B-A3B (`cascade3-lfq4kxl`, image b13119, one RTX PRO 6000, thinking on, no effort setting) and Unsloth's
  UD-Q2_K_XL of GLM-5.3-Flash (`glm53f-q2kxl`, image b13119, one H200, effort max, text only), in `rules.NFG_ROWS`:
  AutomationBench attempt 1 (`ab-pi-c3g`) is approved while unranked; their first attempts (`c3g-*`) are in tier `nfg` after
  the spr suites, attempts 2-3 and TB 4.1 in `cov3a` / `cov3b`.
  Exception (user request, 2026-12-31 ~14:50: "yes, build the fork and add Dory at 4 loops"): NVIDIA Nemotron Labs Dory2.0
  4B BF16 at 4 loops (`dory2-4b-bf16-loop4`, the card's llama.cpp fork shan18/llama.cpp c7a20095, per_loop KV, one RTX PRO
  6000), in `rules.NFG_ROWS`: AutomationBench attempt 1 (`ab-pi-dory`) is approved while unranked; its first attempts
  (`dory-*`) are in tier `nfg` after the c3g suites, attempts 2-3 and TB 4.1 in `cov3a` / `cov3b`. A small model (8.2 GB):
  the low-score rule's small-model exemption applies. BF16 is its only release (not 8-bit: no NO_NEW_8BIT exception needed).
  Exception (user request, 2026-12-31 ~17:45: "Skip the forks and uncensored, add Ora 3.5bpw only"): Ora's Qwen4 3.5bpw GGUF
  (`qwen4ora-3p5`, the v2 file pinned at fda3c7a7, served as the ranked Ora 2.6bpw rows, xhigh, one RTX PRO 6000), back on
  from the 2026-12-28 request rows (`queue_suites.RQ_1228_BACK`; the other five stay off), in `rules.NFG_ROWS`:
  AutomationBench attempt 1 (`ab-pi-o35`) is approved while unranked; its first attempts (`o35-*`) are in tier `nfg` after
  the dory suites, attempts 2-3 and TB 4.1 in `cov3a` / `cov3b`.
  Exception (user request, 2027-01-01 ~20:30: "yes, add Ora's v2 2.6bpw as a new row"): Ora's Qwen4 2.6bpw v2 GGUF
  (`qwen4ora-2p6v2`, pinned at fda3c7a7 and served exactly as `qwen4ora-3p5`; `qwen4ora-2p6` keeps v1), in `rules.NFG_ROWS`:
  probe `o26-probe`; AutomationBench attempt 1 (`ab-pi-o26`) is approved while unranked; its first attempts (`o26-*`) are in
  tier `nfg` after the o35 suites, attempts 2-3 and TB 4.1 in `cov3a` / `cov3b`.
  Exception (coordinator 2027-01-02, on the user's "Do what you think is best", after the engine probes): Basalt
  (`basalt-muse15-stq3p50`, Muse-Glimmer-1.5-30B STQ 3.50bpw) and Strata (`strata-qwen4-balanced`, Qwen4-35B-A3B Balanced)
  as full rows, in `rules.NFG_ROWS`: AutomationBench attempt 1 (`ab-pi-bsl`, `ab-pi-str`) is approved while unranked.
  Basalt's first attempts (`bsl-*`) are in tier `nfg` after the o26 suites; Strata's (`str-*`) in tier `strata`, last.
  Their TB 4.1 (`bsl-tb41-pi`, `str-tb41-pi`) stays off (`BSL_TB41_GATE` / `STR_TB41_GATE`, OFF_KEYS) until TB 2.1 >= 20%.
  Exception (user request, 2027-01-02 ~09:45: "Lets use Googles one"): Google's official Gemma 4 12B QAT Q4_0 GGUF
  (`gemma412qat-q40`, pinned at 29d09777, image b13119, thinking on, tool-turns, one RTX PRO 6000), in `rules.NFG_ROWS`:
  no probe (the gemma4 architecture already runs on b13119); AutomationBench attempt 1 (`ab-pi-g12q`) is approved while
  unranked; its first attempts (`g12q-*`) are in tier `nfg` after the bsl suites; its TB 4.1 (`g12q-tb41-pi`, tier `tb41`)
  stays off (`G12Q_TB41_GATE`, OFF_KEYS) until TB 2.1 >= 20%. No attempts 2-3 yet. A small model (6.98 GB): if DeepSWE reads
  ~0% at >= 50% scored, the operator applies the user's zero rule.
- **TB 4.1 only for rows with TB 2.1 >= 20%** (2026-12-25 20:10).
- **Off rows** never run: `OFF_KEYS`/`OFF_QUEUE` in `scripts/queue_suites.py`, plus GLM-5.4 Uncensored IQ1_M,
  netprojects LayerFit-Q5_K_M, Neutrino-2 DeepSWE (stopped 2026-12-27), the dropped rep3-tb21 rows, auto-bench
  (`ab-top30`, Pi only now).
- **No new 8-bit quants** (user, 2026-12-29 ~20:40, "go with your 8-bit suggestion"; `queue_suites.NO_NEW_8BIT`): no 8-bit
  quant (GGUF Q8_*, FP8, INT8) beat its 4-bit-or-lower sibling meaningfully, so no new 8-bit local row is added or queued.
  The 8-bit rows of models.yaml at the decision are grandfathered (`EIGHTBIT_ROWS_1229`; API rows are exempt); 2.4 WARNs on
  any other 8-bit row in models.yaml or in the queue, and `tests/test_8bit_policy.py` fails on one. In index v0.3 ThinkingCap
  NVFP4 xhigh replaces ThinkingCap FP8 xhigh, and LFM3 Q8_0 leaves (QAD-Q4_0 kept): `EIGHTBIT_1229_ROWS`, listed "left out"
  with their own reasons (`TIED_REASON`). Qwen4 Swift FP8, Qwen4 pi-adapted Q8_0 and Sabi-Noema Q8_0 stay (those fine-tunes'
  only rows). Existing 8-bit scores stay on the v0.2 board.
- **Licences**: the Omko hold is lifted (user, 2026-12-30). Loyal-Puli-30B 1.0 is never published, and its later revision is never
  relaunched. GigaChat4 is noncommercial (evaluate only). Neutrino-2 may be evaluated for 30 days from 2026-12-23.
  Hy4.1: only the official INT4 runs; AngelSlim GGUFs wait for merged llama.cpp support (user, 2026-12-27).
- **AutomationBench** runs with `AGENT=pi` only, 6 slots (API and 2-GPU rows: the DeepSeek-V4.1-Flash and NemoChonk-Flash ones; a one-GPU row keeps its server's slots,
  models.yaml or 4, as in `ab-pi-top30`); scores stay private until the user says so (never print them).
- **N_CONCURRENT=4** for every Harbor eval (2026-12-26 19:42), except rows whose models.yaml entry sets fewer slots for
  memory (e.g. an f16 KV cache: Nanbeige Q4_K_M runs 3). Diagnostic exception: the om-index suite (AA-Omniscience on the
  index's local quants) runs 12 slots on llama.cpp and 16 on vLLM (user approval 2026-12-31 ~17:20 UTC, this suite only;
  `rules.OM_INDEX_SLOTS`).
- **New engines get a probe first**: 8 TB 2.1 tasks plus tok/s at 1 and 4 requests. It passes at >= ~20 tok/s per
  request with 4 in flight, preflight keep, no empty or unparsed replies, and a sane score.
- **GPU-hour sanity**: more than ~300 GPU-h queued for one row needs the user's OK.
- **Queue order** (2026-12-28 ~13:35, ~17:40; 2026-12-29 ~17:15, `rules.QUEUE_ORDER`): fix suites (not TB 4.1) > ud35
  (Unsloth v3.5 Qwen4 first attempts) > ora2 (Ora 2.5bpw v2, 2026-12-30 ~17:30) > nfg (NemoChonk-Flash MXFP4 + Gemma 4 26B-A4B, 2026-12-30 ~17:50) > AutomationBench coverage at top effort (ab-pi-top30 / -frontier / -rest / -api) >
  ab-pi-eff > ab-pi-rep2 > ab-pi-rep3 > effort reruns (effort-nemo > -dsf > -qwen4 > -inkling) > DeepSWE + TB 2.1 repeats
  (rep2/rep3, rep{2,3}top) > all TB 4.1 > requests (rq-*) > new1229 (the rows requested 2026-12-29 ~18:15, "after
  everything queued now"; their probe suite `n1229-probe` is in no tier). Since 2026-12-29 ~17:15 ("Option 2 sounds good") AutomationBench
  attempts 2 and 3 go before the effort reruns and repeats, so DeepSeek IQ1_S's max row waits and stays provisional at launch.
  In controller 6b33dc14 this is live priority overrides (`queues/<channel>.json`) on the ab-pi-rep2/3 specs.
  Deferred specs launch last by design.

## 3. Setup is right

- **Interleaved thinking**: the reasoning-history preflight runs in FAIL mode (`REASONING_HISTORY_MODE` unset or
  `fail`) and logs `Reasoning history: keep` (Gemma 4 rows: `tool-turns`, the most google/gemma-4-31B-it's official template
  keeps with preserve_thinking=true, and what their REASONING_HISTORY expects; 2026-12-29). For a new row, run `python scripts/check_template.py --row <key>` first.
  Fermion has no render endpoint: its keep comes from the offline render at the probe.
- **Engine and build per row** (model cards; 2026-12-25 21:00, 2026-12-26 19:40 / 22:45):
  - Sabi-Noema 1.5: llama.cpp cbe28bb3c with the card's LoopRes patch (`loopres-cbe28bb` build);
  - Puli 1.5: the patched vLLM (`VLLM_GIT_REF` ae66c5e) with `VLLM_UNPACK=1` and the patched chat handling;
  - Hy4.1 INT4: vLLM with DFly speculation off;
  - AngelSlim Hy4.1 GGUF (when allowed): llama.cpp PR #32517 build;
  - Muse Glimmer on vLLM for AutomationBench: `AB_PI_STRING_ARGS` in `evals/api/ab_pi.py`;
  - NVIDIA Nemotron Labs Dory2.0 4B: llama.cpp from the card's fork (shan18/llama.cpp nemotron-academia, pinned c7a2009584dc;
    `dory2-c7a2009` build), with `--override-kv dory2.num_loops=int:4,dory2.recurrent_kv_cache_mode=str:per_loop` for the
    loop4 row;
  - Fermion: fermion-research 0.3.37, `FERMION_TOOL_ARGS_REPAIR=0`, `FERMION_TOOL_LOOP_CUT=0`;
  - Basalt / Strata (probes engprobe-tb21, diagnostic; full rows `bsl-*` / `str-*`): Basalt v0.12.0 release archive with the
    pinned 3.50bpw pack, full rows with `--answer-room 0` (BASALT_ANSWER_ROOM=0: no server-side thinking budget; the log
    must show "Thinking budget: none" from serve_basalt.sh's preflight, and no "[server] thinking budget" line);
    Strata v0.2.49 from its pinned release folder, `answer_room` off. Strata has no render endpoint: its keep comes from
    `check_template.py --row strata-qwen4-balanced`; Basalt renders through `/apply-template` (PROVIDER=basalt);
  - GGUF_REVISION, where models.yaml pins one, is passed to the job, and the log's MODEL_REVISION matches it;
  - the job's engine keys match `harbor_hf/models.yaml` (drift = WARN). A card-mandated build missing = stock build = FAIL.
- **Sampling**: the card's recommended settings, or the server default known and recorded. A row that sets no flags
  passes 3.3 once its engine default (vLLM `--generation-config auto` reading generation_config.json, or
  `scripts/serve_llama.sh`'s default flags) was checked against the card and listed in `rules.SAMPLING_CHECKED`, with
  a comment on the row in models.yaml (it has no sampling field). If the card differs from what ran, report it: don't
  change sampling mid-row.
- **Job env**: `HF_BILL_TO=huggingface`, `HF_JOBS_NAMESPACE=huggingface`; `TRACES_REPO` under `OpenEvals/` and private;
  `GIT_REF` committed and pushed (on `main`); code archive under 200,000 base64 chars;
  `PI_BASH_TIMEOUT_S=1800`; Pi retries provider 429s. Jobs launched before a fix keep their old code (WARN);
  a pending spec at an old ref is a FAIL.
- **Health from logs**: empty or unparsed replies, Body Timeouts, server errors or crashes, provider 429s, tool-argument
  validation errors, step-cap outliers (AutomationBench at 50 steps), loops of identical tool calls (from traces:
  `python -m scripts.verify.loopscan`). A loop where prompt tokens grow turn over turn is the model's own behaviour.
- **Suspiciously high scores**: read some passing traces before publishing.
- **Before any publish** (docs/LEADERBOARD_BUILD.md "Memory figures before every publish"):
  - `scripts/space_memory_check.py` exits 0;
  - GigaChat's hand-set `unscored_tasks` restored from the live file;
  - costs and tokens merged, never overwritten;
  - upload with `parent_commit` = the live sha the files were built on;
  - Playwright hover check (light, dark, iPhone): the card names the hovered model;
  - chart "Download image" PNGs contain no description text.

- **Reasoning effort** (index v0.2; user, 2026-12-27 ~20:45): every model is ranked at the HIGHEST reasoning effort its
  developer officially supports, every quant of a model at the same level (`rules.TOP_EFFORT`, the same table as
  `harbor_hf/reasoning_effort.py` LEVELS): Qwen4 and fine-tunes xhigh, Inkling 2 Mini xhigh, NemoChonk max,
  DeepSeek-V4.1-Flash max, Muse Glimmer 1.5 xhigh (its default), Qwen3.8 xhigh (its default), Hy4.1 high, GLM-5.4 max.
  Gemma 4 has no effort levels: its top setting is thinking on (`enable_thinking`), not in the table (2026-12-29).
  - Every job that sets `REASONING_EFFORT` runs the effort preflight in FAIL mode (`REASONING_EFFORT_MODE` unset or
    `fail`; a spec with warn = FAIL in 3.1): it renders a prompt with that effort through the running server and checks
    the template's effort line ("Reasoning Effort: 100", `"reasoning_effort": "max"`, "Reasoning effort is set to
    xhigh", "Thinking effort level: 0.99"), and that a chat request with it is accepted. A log with "REASONING EFFORT
    MISMATCH" = FAIL (3.10).
  - 3.10: a running or queued row below its model's top level is INFO when a top-effort twin exists in models.yaml (it is
    a labelled extra: its board label names the level it got); with no twin it is a FAIL. Ranked index rows below their
    model's top level are a WARN: provisional until their top-effort rerun lands (then the twin is ranked and the old row
    becomes an unranked extra).

## Not automated (judgment)

- Whether a loop or a low score is the model or the harness: read traces.
- Whether a high score is real: read traces.
- Whether a probe's tok/s and score are "sane" for a new engine.
- Whether the card's sampling matches what models.yaml sets: read the card.
