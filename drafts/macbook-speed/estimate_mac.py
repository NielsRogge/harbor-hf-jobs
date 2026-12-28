"""Estimated MacBook speed for every llama.cpp row of the Local LLM Leaderboard (DRAFT, not measured).

Inputs (read as data only):
  live/index.json, live/results.json       the Space's files (downloaded 2026-12-28)
  work/deepswe_tokens.json                 per-run DeepSWE token totals (Harbor result.json + trajectories), joined by work/join_tokens.py
  model_facts.csv                          active / total parameters, experts, loops, attention type (cards + config.json)
Output: draft/mac.json (rows keyed by index.json key) and a validation table on stdout.

Model (see calibration.md):
  decode   t_tok(c)  = A / (eta_cls * BW) + beta_att * K(c) / BW
  prefill  t_tok(c)  = 2 N_pre / (F_chip * etap_cls) + betap_att * K(c) / BW
  minutes per task   = (new_input_tokens * t_pre(c) + output_tokens * t_dec(c)) / 60, at the run's mean context c
  A     active weight bytes per token from the GGUF itself: non-expert tensors + routed-expert tensors x k/E (input tables excluded),
        x the loop factor for looped models;
  K(c)  KV-cache bytes at context c (the page's KV_SPLIT: lin x c/262144 + fix, f16);
  F_chip  llama.cpp's own Llama-2-7B Q4_0 pp512 on that chip x 2 x 6.74e9 (Apple publishes no GPU FLOPs);
  eta_cls / etap_cls  dense vs MoE, beta_att / betap_att  full vs sparse attention, fitted on published M5 Max llama.cpp runs.
"""
import csv, json, math, statistics, sys

import os
S = os.path.dirname(os.path.abspath(__file__))
LIVE = os.environ.get("LIVE_DIR", f"{S}/live")  # a download of the Space files (index.json, results.json)
GB = 1e9

# The page's KV_SPLIT (index.html), GB of KV cache + state at `at` tokens: lin grows with the context, fix does not.
KV_SPLIT = {
    'Qwen4-35B-A3B': (5.6, 0.1), 'Inkling 2 Mini': (4.3, 0.1), 'Qwen3.8-27B': (18.3, 0.1), 'Flint v1.1': (7.5, 0.1),
    'Qwen3.8-Flash-Next': (7.3, 0.1), 'Muse Glimmer 1.5': (3.5, 0.1), 'DeepSeek-V4.1-Flash': (0.9, 0.0),
    'NemoChonk-Nano-95B-A7B': (2.67, 0.03), 'LFM3-1.7B': (5.9, 0.0), 'GigaChat4-37B-A4B': (2.95, 0.05),
    'Nanbeige4.3-3B': (47.24, 0.0), 'Sabi-Noema-1.5': (25.77, 0.22),
}
MEM_BASE_ALIAS = {'Muse-Glimmer-1.5-30B': 'Muse Glimmer 1.5'}
DRAFTER_W = {'LFM3-1.7B': 0.36}   # DFlash2 drafter weights inside min. VRAM (not used in this estimate: no speculative decoding)
OVERHEAD = 1.5                     # llama.cpp buffers, as results.json

def kv(base, c):
    lin, fix = KV_SPLIT[base]
    return fix + lin * min(c, 262144) / 262144

# Chips (Apple tech specs, apple.com/macbook-pro/specs, 2026-12-28) and llama.cpp's Llama-2-7B Q4_0 pp512 on each
# (github.com/ggml-org/llama.cpp/discussions/4167, build c1d0e7a). GPU limit: macOS's default Metal working set, ~75% of RAM.
TIERS = [
    {"id": "m6-32", "label": "M6, 32 GB", "chip": "M6 (12-core GPU)", "ram_gib": 32, "bw": 170, "pp7b": 988.93},
    {"id": "m5pro-48", "label": "M5 Pro, 48 GB", "chip": "M5 Pro (20-core GPU)", "ram_gib": 48, "bw": 307, "pp7b": 1620.64},
    {"id": "m5max-64", "label": "M5 Max, 64 GB", "chip": "M5 Max (40-core GPU)", "ram_gib": 64, "bw": 614, "pp7b": 3219.99},
    {"id": "m5max-128", "label": "M5 Max, 128 GB", "chip": "M5 Max (40-core GPU)", "ram_gib": 128, "bw": 614, "pp7b": 3219.99},
]
GPU_FRAC = 0.75
for t in TIERS:
    t["usable_gb"] = round(t["ram_gib"] * 2**30 / GB * GPU_FRAC, 1)
    t["flops"] = t["pp7b"] * 2 * 6.74e9

facts = {r["base_model"]: r for r in csv.DictReader(open(f"{S}/model_facts.csv"))}

def num(x):
    try: return float(x)
    except (TypeError, ValueError): return None

# ---------------------------------------------------------------- calibration
# Each point: chip bw, F, A (GB), N_pre, class (dense/moe), attention (full/sparse), base for K, context c, measured tok/s.
L7 = {"Q4_0": 3.792015904 - 0.0737, "Q8_0": 7.161090592 - 0.1393, "F16": 13.478105632 - 0.2621}   # minus token_embd (32000 x 4096)
CHIP = {"M5 Max": (614, 3219.99), "M5 Pro": (307, 1620.64), "M6": (170, 988.93), "M1 Max": (400, 530.06)}
Q4 = {"core": 24.42, "exp": 21.94}; Q8 = {"core": 37.68, "exp": 35.08}   # results.json / gguf_sizes.json, unsloth Qwen4 GGUFs
def a_moe(g, scale=1.0, k=8, E=256): return scale * ((g["core"] - g["exp"]) + g["exp"] * k / E)
A_Q4, A_Q8, A_Q4KM = a_moe(Q4), a_moe(Q8), a_moe(Q4, 36.0 / 36.24)
A_27Q4 = 16.8 * 16.28 / 17.01   # 16.8 GB Q4_K_M, core share of our SA27 Q4_K_M GGUF (16.28 of 17.01 GB)
POINTS = [  # (source id, chip, what, model, A, N_pre, cls, att, kvbase, ctx, tg or None, pp or None, used for)
]
def P(src, chip, label, A, N, cls, att, kvb, ctx, tg=None, pp=None, use="fit"):
    POINTS.append(dict(src=src, chip=chip, label=label, A=A, N=N, cls=cls, att=att, kvb=kvb, ctx=ctx, tg=tg, pp=pp, use=use))
# [1] llama.cpp discussion 4167, Llama-2-7B, tg128 (mean context ~64) / pp512 (~256)
for chip, vals in {"M5 Max": {"F16": (37.11, 3158.49), "Q8_0": (72.42, 3143.81), "Q4_0": (119.92, 3219.99)},
                   "M5 Pro": {"F16": (21.55, 1588.78), "Q8_0": (38.92, 1553.86), "Q4_0": (66.33, 1620.64)},
                   "M6": {"Q4_0": (35.74, 988.93)}}.items():
    for q, (tg, pp) in vals.items():
        P(1, chip, f"Llama-2-7B {q}", L7[q], 6.74, "dense", "full", None, 64, tg, None, "fit" if chip == "M5 Max" else "check")
# [2] bluehawana/qwen4-35b-a3b-m5max-eval, M5 Max 40c 128 GB, llama.cpp c59af87, Qwen4 UD-Q4_K_XL (36.2 GB), MTP off
for c, tg, pp in ((512, 87.9, 1557), (4096, 85.2, 1842), (32768, 78.8, 1603), (131072, 62.1, 1325)):
    P(2, "M5 Max", f"Qwen4-35B-A3B UD-Q4_K_XL @{c // 1024 or 0.5}k", A_Q4, 3.0, "moe", "sparse", "Qwen4-35B-A3B", c, tg, pp, "fit")
# [2] same repo, Qwen3.8-27B Q4_K_M (16.8 GB), dense
for c, tg, pp in ((512, 28.5, 429), (4096, 26.9, 595), (32768, 21.2, 478)):
    P(2, "M5 Max", f"Qwen3.8-27B Q4_K_M @{c // 1024 or 0.5}k", A_27Q4, 27.0, "dense", "full", "Qwen3.8-27B", c, tg, pp, "fit")
# [3] lilting.ch, M1 Max 64 GB, llama.cpp b12973: llama-bench tg128/pp512, and llama-server Q8_0 at long prompts (held out)
P(3, "M1 Max", "Qwen4-35B-A3B Q8_0", A_Q8, 3.0, "moe", "sparse", "Qwen4-35B-A3B", 64, 41.86, 667.99, "check")
P(3, "M1 Max", "Qwen4-35B-A3B Q4_K_M", A_Q4KM, 3.0, "moe", "sparse", "Qwen4-35B-A3B", 64, 49.98, 613.99, "check")
for c, pp, tg in ((21070, 612.7, 39.8), (51885, 597.1, 37.8), (98654, 572.5, 35.3)):
    P(3, "M1 Max", f"Qwen4-35B-A3B Q8_0 @{round(c / 1000)}k", A_Q8, 3.0, "moe", "sparse", "Qwen4-35B-A3B", c, tg, pp, "check")

def K(p, c=None):
    return kv(p["kvb"], p["ctx"] if c is None else c) if p["kvb"] else 0.0

# Fit, in closed form from the M5 Max points:
fit = [p for p in POINTS if p["use"] == "fit"]
bw, F = CHIP["M5 Max"]
F *= 2 * 6.74e9
def short(cls):  # points at <= 4k context: the weight term dominates
    return [p for p in fit if p["cls"] == cls and p["ctx"] <= 4096]
# eta per class: geometric mean of A*tg/BW over short-context points (KV term subtracted with a first-pass beta of 0)
eta = {cls: math.exp(statistics.mean(math.log(p["A"] * GB / (bw * GB * (1 / p["tg"])) ) for p in short(cls))) for cls in ("dense", "moe")}
# beta per attention type: from the decode slow-down between the shortest and longest context of each sweep
def beta_from(label_prefix, kind):
    # prefill: from 4k up (llama-bench pp at 512 tokens is below the kernels' efficient batch size, so it reads slower)
    sw = sorted([p for p in fit if p["label"].startswith(label_prefix) and (kind == "tg" or p["ctx"] >= 4096)], key=lambda p: p["ctx"])
    lo, hi = sw[0], sw[-1]
    dt = (1 / hi[kind] - 1 / lo[kind]); dk = (K(hi) - K(lo)) * GB
    return dt * bw * GB / dk
beta = {"full": beta_from("Qwen3.8-27B", "tg"), "sparse": beta_from("Qwen4-35B-A3B", "tg")}
betap = {"full": beta_from("Qwen3.8-27B", "pp"), "sparse": beta_from("Qwen4-35B-A3B", "pp")}
# eta_p per class: dense from Llama-2-7B pp512 (=1 by construction of F) and Qwen3.8-27B at 4k; MoE from Qwen4 at 4k
def etap_of(p):
    t = 1 / p["pp"] - betap[p["att"]] * K(p) * GB / (bw * GB)
    return 2 * p["N"] * 1e9 / (F * t)
etap = {"dense": etap_of(next(p for p in fit if p["label"] == "Qwen3.8-27B Q4_K_M @4k")),
        "moe": etap_of(next(p for p in fit if p["label"] == "Qwen4-35B-A3B UD-Q4_K_XL @4k"))}

def tg_est(A, cls, att, kvb, c, bw_):
    t = A * GB / (eta[cls] * bw_ * GB) + (beta[att] * kv(kvb, c) * GB / (bw_ * GB) if kvb else 0)
    return 1 / t
def pp_est(N, cls, att, kvb, c, bw_, F_):
    t = 2 * N * 1e9 / (F_ * etap[cls]) + (betap[att] * kv(kvb, c) * GB / (bw_ * GB) if kvb else 0)
    return 1 / t

val = []
for p in POINTS:
    b, f = CHIP[p["chip"]]
    out = {"src": p["src"], "chip": p["chip"], "label": p["label"], "use": p["use"]}
    if p["tg"]:
        e = tg_est(p["A"], p["cls"], p["att"], p["kvb"], p["ctx"], b); out.update(tg=p["tg"], tg_est=round(e, 1), tg_err=round(100 * (e / p["tg"] - 1), 1))
    if p["pp"]:
        e = pp_est(p["N"], p["cls"], p["att"], p["kvb"], p["ctx"], b, f * 2 * 6.74e9); out.update(pp=p["pp"], pp_est=round(e), pp_err=round(100 * (e / p["pp"] - 1), 1))
    val.append(out)

# ---------------------------------------------------------------- rows
ix = json.load(open(f"{LIVE}/index.json")); res = {r["model"]: r for r in json.load(open(f"{LIVE}/results.json"))["rows"]}
toks = json.load(open(f"{S}/data/deepswe_tokens.json"))
# Prompt-cache assumption: each turn re-uses the previous turn's prefix, so only new tokens are prefilled. Where our llama.cpp
# run measured >= 97% of input tokens cached, its own uncached count is used; else the median uncached share of that base
# model's well-cached llama.cpp runs (or of all of them), times its input tokens.
well = {}
for m, t in toks.items():
    r = res.get(m)
    if r and r["engine"] == "llama.cpp" and t["in"] and t["cache"] and t["cache"] / t["in"] >= 0.97:
        well.setdefault(r["base_model"], []).append(1 - t["cache"] / t["in"])
glob_u = statistics.median([u for v in well.values() for u in v])
rows = {}
skipped = []
for x in ix["rows"] + ix["unranked"]:
    r = res.get(x["deepswe_model"])
    why = None
    if not r: why = "no results.json row"
    elif r["engine"] != "llama.cpp": why = f"engine {r['engine']} (not a GGUF for llama.cpp on a Mac)"
    base = r and (("Sabi-Noema-1.5" if r["model"].startswith("Sabi-Noema-1.5 ") else MEM_BASE_ALIAS.get(r["base_model"], r["base_model"])))
    fbase = r and MEM_BASE_ALIAS.get(r["base_model"], r["base_model"])
    f = facts.get(fbase) if r else None
    if not why and (not f or f["active_params_b"] in ("", "unknown")): why = "active parameters unknown"
    t = toks.get(x["deepswe_model"])
    if not why and not t: why = "no token counts"
    if why: skipped.append((x["key"], why)); continue
    lin, fix = KV_SPLIT[base]
    core = r["min_vram_gb"] - (lin + fix) - OVERHEAD - DRAFTER_W.get(base, 0)
    exp = r["experts_gb"] or 0.0
    k, E = num(f["experts_per_token"]), num(f["num_experts"])
    A = (core - exp) + (exp * k / E if exp and k and E else 0.0)
    A_raw = A
    if f["tied_embeddings"] == "yes":   # the output layer is the token embedding: read in full every token
        A += r["min_unified_gb"] - r["min_vram_gb"]
    lf = 1.48 if r["model"].startswith("Sabi-Noema-1.5 ") else (num(f["loop_factor"]) or 1.0)
    A *= lf
    cls = "moe" if E else "dense"
    att = f["attention"]
    n = t["trials"]
    inp, out, steps = t["in"] / n, t["out"] / n, t["steps"] / n
    cached = t["cache"] / t["in"] if t["in"] and t["cache"] else 0.0
    u = (1 - cached) if cached >= 0.97 else statistics.median(well.get(r["base_model"], [glob_u]))
    new_in = inp * u
    c = inp / steps
    c_dec = c + out / steps / 2
    rr = {"key": x["key"], "base": fbase, "quant": r["quant"], "A_gb": round(A, 2), "A_noloop_gb": round(A_raw, 2), "core_gb": round(core, 2),
          "experts_gb": exp, "cls": cls, "att": att, "n_pre_b": round(num(f["prefill_active_b"]) * (lf if r["model"].startswith("Sabi-Noema-1.5 ") else 1), 2), "loop_factor": lf, "mem_gb": r["min_vram_gb"],
          "in_tok": round(inp), "new_in_tok": round(new_in), "new_in_measured": cached >= 0.97, "cached_share": round(cached, 3),
          "out_tok": round(out), "turns": round(steps, 1), "ctx": round(c), "metal_note": ("NVFP4 GGUF: Metal kernel support not verified" if "NVFP4" in r["quant"] else (f.get("metal_note") or "") if (fbase != "Qwen3.8-27B" or r["model"].startswith("Sabi")) else ""), "tiers": {}}
    for tr in TIERS:
        fits = r["min_vram_gb"] <= tr["usable_gb"]
        if not fits:
            rr["tiers"][tr["id"]] = {"fits": False}; continue
        tg = tg_est(A, cls, att, base, c_dec, tr["bw"]); tg0 = tg_est(A, cls, att, base, 0, tr["bw"])
        pp = pp_est(rr["n_pre_b"], cls, att, base, c, tr["bw"], tr["flops"])
        pre_min, dec_min = new_in / pp / 60, out / tg / 60
        rr["tiers"][tr["id"]] = {"fits": True, "tg": round(tg, 1), "tg0": round(tg0, 1), "pp": round(pp), "pre_min": round(pre_min, 1),
                                 "dec_min": round(dec_min, 1), "min": round(pre_min + dec_min, 1)}
    rows[x["key"]] = rr

meta = {
    "status": "DRAFT, estimated not measured",
    "built": "2026-12-28",
    "tiers": TIERS, "gpu_frac": GPU_FRAC,
    "params": {"eta": {k: round(v, 3) for k, v in eta.items()}, "beta": {k: round(v, 3) for k, v in beta.items()},
               "etap": {k: round(v, 3) for k, v in etap.items()}, "betap": {k: round(v, 3) for k, v in betap.items()},
               "uncached_share_default": round(glob_u, 4)},
    "validation": val,
    "skipped": skipped,
}
json.dump({"rows": rows, "meta": meta}, open(f"{S}/data/mac.json", "w"), indent=1)
print("params", json.dumps(meta["params"]))
print(f"{'src':3s} {'chip':7s} {'point':38s} {'use':5s} {'tg':>6s} {'est':>6s} {'err%':>6s} {'pp':>6s} {'est':>6s} {'err%':>6s}")
for v in val:
    print(f"{v['src']:<3d} {v['chip']:7s} {v['label']:38s} {v['use']:5s} {v.get('tg', ''):>6} {v.get('tg_est', ''):>6} {v.get('tg_err', ''):>6} {v.get('pp', ''):>6} {v.get('pp_est', ''):>6} {v.get('pp_err', ''):>6}")
for use in ("fit", "check"):
    for kind in ("tg", "pp"):
        es = [abs(v[kind + "_err"]) for v in val if v["use"] == use and kind + "_err" in v]
        if es: print(f"{use} {kind}: mean |err| {statistics.mean(es):.1f}%  max {max(es):.1f}%  n={len(es)}")
print(len(rows), "rows;", len(skipped), "skipped")
for k, w in skipped: print("  skip", k, w)
