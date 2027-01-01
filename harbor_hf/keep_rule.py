"""The keep rule: which ranked index v0.3 rows to keep, and which the user may drop (docs/LEADERBOARD_RULES.md, section 4).

    python -m harbor_hf.keep_rule INDEX.json OUTCOMES.json RESULTS.json [--out CANDIDATES.json] [--draws 10000]

INDEX.json and OUTCOMES.json come from `scripts/build_index_json.py --version v0.3 --outcomes` (keep OUTCOMES private);
RESULTS.json is the Space's results.json (weights sizes: `file_gb`, or `vllm_mem` weights + embeddings). The script only
reports candidates: it never drops a row. Dropping stays a user decision (queue_suites.TIED_1228_ROWS + TIED_REASON, the stop
list and a controller swap), or follows this rule once the user has approved a batch.

The rule (user 2026-12-30 ~14:00, "Update the rules of what to keep vs what to hide based on this"; applied ~14:52):
1. Group the kept, ranked rows by base model whoever made the quant and whatever the engine. A fine-tune (Uncensored,
   ThinkingCap, Swift, pi-adapted, ...) is its own group: its quants are compared only with each other.
2. Compare at each row's ranked effort, on the index and on each benchmark, with the paired task bootstrap of
   harbor_hf.ties (95% interval of the larger row minus the smaller one).
3. In a group, a quant is a candidate when a SMALLER kept quant (weights GB) is tied with it or better on the index and is not
   significantly worse on any benchmark. Sizes within 5% count as equal: the row with more completed attempts counts as the
   smaller one, then the llama.cpp row (it runs on more hardware).
4. So a larger quant is kept only when it is significantly better than every smaller kept quant of its group (fixed point
   over the kept set: only a kept row can make another one a candidate).
5. Fine-tune clause: a fine-tune's row is a candidate when it is no better (interval includes 0 or lies below it) than a kept
   quant of its base model that is no larger (within 5%). A fine-tune row smaller than every kept base quant is kept as a
   memory-frontier point (e.g. muse15ac-gsqiq2xxss, 2026-12-30).
6. Never candidates: API rows and EXCEPTIONS below. When the rule would pick one, it is reported as `flagged`; it stays kept
   and can still be the smaller row that makes another one a candidate.
"""
from __future__ import annotations

import argparse
import itertools
import json

from harbor_hf import ties as T

# Rows the user asked to keep (2026-12-30 ~14:00): Meta's official Muse NVFP4, the user's own new rows, and the three DeepSeek
# max rows that launch condition (b) names. API rows (key "api-") are never candidates either.
EXCEPTIONS: dict[str, str] = {
    "muse15meta-nvfp4": "user-requested (Meta's official NVFP4)",
    "dsf-q2kxl-max": "launch condition (b)", "dsf-iq1s-max": "launch condition (b)", "dsfgsq-iq1m-max": "launch condition (b)",
    "qwen4ud35-iq2xs": "user-requested (Unsloth Dynamic v3.5)", "qwen4ud35-iq3s": "user-requested (Unsloth Dynamic v3.5)",
    "qwen4ud35-q4kxl": "user-requested (Unsloth Dynamic v3.5)",
    "hy41acu-adq5q4": "user-requested (Hy4.1 Uncensored)", "puli15": "user-requested (Loyal Puli 1.5)",
    "nanb43-bf16v": "user-requested (Nanbeige BF16)",
    # tied at almost the same size (28.28 vs 28.14 GB); user 2027-01-01: "keep both NemoChonk rows"
    "nemoexl3-2p12": "user: keep both (NemoChonk EXL3 2.12bpw)", "nemogsq-iq2xxs-max": "user: keep both (NemoChonk GSQ-RCO IQ2_XXS)",
    # user 2026-12-31 ~22:30: "Keep both keep-rule rows" (raised against the smaller muse15ora-1p9or)
    "muse15ora-2p5v2": "user: keep (Muse Ora 2.5bpw v2)", "muse15ac-gsqiq2xxss": "user: keep (Muse Uncensored GSQ-RCO IQ2_XXS_S)",
}
EXCEPTION_PREFIXES: dict[str, str] = {"gemma4-": "user-requested (Gemma 4)", "hy41gsq-": "user-requested (Hy4.1 GSQ)"}
# Fine-tunes: key prefix -> group name (each is its own group; its base model is the index row's base_model).
FINETUNES: dict[str, str] = {
    "muse15ac-": "Muse Glimmer 1.5 Uncensored (AtomicChat)", "hy41acu-": "Hy4.1-flash Uncensored", "puli15": "Loyal Puli 1.5",
    "swift-": "Qwen4 Swift", "tcap-": "Qwen4 ThinkingCap", "qwen4-piad-": "Qwen4 pi-adapted", "unbound-": "Qwen4 Unbound",
    "ablit-": "Qwen4 Abliterated",
}
SAME_SIZE = 0.05


def exception(key: str) -> str | None:
    if key.startswith("api-"):
        return "API row"
    return EXCEPTIONS.get(key) or next((why for p, why in EXCEPTION_PREFIXES.items() if key.startswith(p)), None)


def finetune(key: str) -> str | None:
    return next((g for p, g in FINETUNES.items() if key.startswith(p)), None)


def sizes(index: dict, results: dict) -> dict[str, float | None]:
    """{row key: weights GB} from the Space's results.json rows (matched on the index row's deepswe_model)."""
    by = {r["model"]: r for r in results.get("rows", []) + results.get("hidden_rows", [])}
    out = {}
    for r in index["rows"]:
        x = by.get(r.get("deepswe_model") or "", {})
        v = x.get("vllm_mem") or {}
        out[r["key"]] = x.get("file_gb") or (round(v["weights_gb"] + v.get("embed_gb", 0), 2) if v else None)
    return out


def paired(a: dict, b: dict, data: dict, draws: int, seed: int = 0) -> dict[str, tuple[float, float, float]]:
    """{benchmark or "index": (mean a - b, 95% low, 95% high)} over the tasks both rows scored."""
    diffs = {}
    for x in data["weights"]:
        ma, mb = T.scores(a, x, data), T.scores(b, x, data)
        diffs[x] = [ma[t] - mb[t] for t in data["tasks"][x] if t in ma and t in mb]
        if not diffs[x]:
            raise ValueError(f"{a['key']} / {b['key']}: no {x} task that both rows scored")
    bs = T.bootstrap(diffs, draws, seed)
    out = {}
    for x, d in diffs.items():
        lo, hi, _ = T.interval(bs[x])
        out[x] = (round(sum(d) / len(d), 2), round(lo, 2), round(hi, 2))
    lo, hi, _ = T.interval(T.weighted(bs, data["weights"]))
    [d] = T.weighted({x: [sum(v) / len(v)] for x, v in diffs.items()}, data["weights"])
    out["index"] = (round(d, 2), round(lo, 2), round(hi, 2))
    return out


def attempts(r: dict) -> int:
    return sum(r.get(f"{b}_attempts") or 0 for b in ("deepswe", "tb21", "ab"))


def smaller(s: dict, l: dict, size: dict) -> bool | None:
    """Does s count as the smaller row of the two? None if a size is unknown."""
    a, b = size.get(s["key"]), size.get(l["key"])
    if a is None or b is None:
        return None
    if abs(a - b) / max(a, b) > SAME_SIZE:
        return a < b
    return (attempts(s), s.get("engine") == "llama.cpp") > (attempts(l), l.get("engine") == "llama.cpp")


def candidates(index: dict, outcomes: dict, results: dict, draws: int = T.DRAWS) -> dict:
    """{"candidates": {key: [why]}, "flagged": {key: [why]}, "pairs": [...]}: never changes anything."""
    data = T.load(index, outcomes)
    size = sizes(index, results)
    engine = {r["model"]: r.get("engine") for r in results.get("rows", []) + results.get("hidden_rows", [])}
    rows = {r["key"]: r | {"engine": engine.get(r.get("deepswe_model") or "")} for r in data["rows"]
            if r.get("index") is not None}
    groups: dict[str, list[str]] = {}
    for k, r in rows.items():
        if not k.startswith("api-"):
            groups.setdefault(finetune(k) or r["base_model"], []).append(k)
    pairs = []
    for g, ks in groups.items():
        for L, S in itertools.permutations(ks, 2):
            if not smaller(rows[S], rows[L], size):
                continue
            p = paired(rows[L], rows[S], data, draws)
            better_on = [b for b in data["weights"] if p[b][1] > 0]
            pairs.append({"group": g, "larger": L, "smaller": S, "size_larger": size[L], "size_smaller": size[S],
                          "diff": p, "tied_or_worse": p["index"][1] <= 0 and not better_on, "clause": "quant"})
    dropped, flagged = set(), set()
    for L in sorted({p["larger"] for p in pairs}, key=lambda k: size[k]):
        if any(p["tied_or_worse"] and p["smaller"] not in dropped for p in pairs if p["larger"] == L):
            (flagged if exception(L) else dropped).add(L)
    # fine-tune clause: against the kept quants of the base model that are no larger
    for F in (k for k in rows if finetune(k) and k not in dropped):
        for B in groups.get(rows[F]["base_model"], []):
            if B in dropped or size.get(B) is None or size.get(F) is None or size[B] > size[F] * (1 + SAME_SIZE):
                continue
            p = paired(rows[F], rows[B], data, draws)
            pairs.append({"group": rows[F]["base_model"], "larger": F, "smaller": B, "size_larger": size[F],
                          "size_smaller": size[B], "diff": p, "tied_or_worse": p["index"][1] <= 0, "clause": "fine-tune"})
            if p["index"][1] <= 0:
                (flagged if exception(F) else dropped).add(F)
    why = lambda k: [f"{p['clause']}: {p['smaller']} ({p['size_smaller']} GB vs {p['size_larger']}): index "
                     f"{p['diff']['index'][0]:+.2f}, 95% CI {p['diff']['index'][1]:+.2f}..{p['diff']['index'][2]:+.2f}"
                     for p in pairs if p["larger"] == k and p["tied_or_worse"] and p["smaller"] not in dropped]
    return {"candidates": {k: why(k) for k in sorted(dropped, key=lambda k: rows[k]["rank"])},
            "flagged": {k: [f"kept: {exception(k)}"] + why(k) for k in sorted(flagged, key=lambda k: rows[k]["rank"])},
            "pairs": pairs}


BENCH_NAMES = {"deep-swe": "DeepSWE", "terminal-bench-2-1": "TB 2.1", "automationbench": "AutomationBench"}


def evidence(index: dict, outcomes: dict, results: dict, keys: list[str], drop: tuple[str, ...] = (),
             draws: int = T.DRAWS) -> dict[str, dict]:
    """{hidden row key: hidden_vs} for rows left out of the index (`keys`): the closest smaller kept row of its group (for a
    fine-tune: the closest no-larger kept quant of its base model) that it is tied with or worse than, and the paired
    difference over the benchmarks both rows have per-task results for. Kept = the index's ranked rows minus `drop`.
    A key with no such row (or no outcomes) is left out: its board text stays as it was."""
    data = T.load(index, outcomes)
    allrows = {r["key"]: r for r in index["rows"] + index.get("unranked", []) if r.get("key")}
    size = sizes({"rows": list(allrows.values())}, results)
    engine = {r["model"]: r.get("engine") for r in results.get("rows", []) + results.get("hidden_rows", [])}
    kept = [k for k, r in allrows.items() if r.get("index") is not None and r in index["rows"] and k not in drop
            and not k.startswith("api-")]
    out = {}
    for L in keys:
        rl = allrows.get(L)
        if not rl or rl["model"] not in outcomes or size.get(L) is None:
            continue
        rl = rl | {"rewards": outcomes[rl["model"]], "engine": engine.get(rl.get("deepswe_model") or "")}
        ft = finetune(L)
        cands = []
        for S in kept:
            rs = allrows[S]
            if S == L or size.get(S) is None or rs["model"] not in outcomes:
                continue
            if ft:
                if finetune(S) or rs.get("base_model") != rl.get("base_model") or size[S] > size[L] * (1 + SAME_SIZE):
                    continue
            elif finetune(S) or rs.get("base_model") != rl.get("base_model") or not smaller(
                    rs | {"engine": engine.get(rs.get("deepswe_model") or "")}, rl, size):
                continue
            cands.append(S)
        for S in sorted(cands, key=lambda k: -size[k]):   # the closest in size first
            rs = allrows[S] | {"rewards": outcomes[allrows[S]["model"]]}
            bench = [b for b in data["weights"] if any((rl["rewards"].get(b) or {}).values())
                     and any((rs["rewards"].get(b) or {}).values())]
            if not bench:
                continue
            sub = dict(data, weights={b: 1 / len(bench) for b in bench})
            p = paired(rl, rs, sub, draws)
            if p["index"][1] > 0 or (not ft and any(p[b][1] > 0 for b in bench)):
                continue
            d, lo, hi = p["index"]
            out[L] = {"key": S, "row": rs["model"], "gb": size[S], "own_gb": size[L], "diff": round(d, 1),
                      "ci_low": round(lo, 1), "ci_high": round(hi, 1), "benchmarks": [BENCH_NAMES[b] for b in bench],
                      "worse_on": [BENCH_NAMES[b] for b in bench if p[b][2] < 0], "finetune": bool(ft)}
            break
    return out


def sentence(vs: dict) -> str:
    """The board's hover text for a hidden row's hidden_vs."""
    what = "index" if len(vs["benchmarks"]) == 3 else " + ".join(vs["benchmarks"]) + " mean"
    head = "Worse than" if vs["ci_high"] < 0 else "Not better than"
    s = (f"{head} {vs['row']} ({vs['gb']:.1f} GB vs {vs['own_gb']:.1f} GB): {what} {vs['diff']:+.1f} points "
         f"[95% CI {vs['ci_low']:+.1f}, {vs['ci_high']:+.1f}]")
    if vs["worse_on"]:
        s += "; significantly worse on " + ", ".join(vs["worse_on"])
    return s + "."


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("index")
    ap.add_argument("outcomes")
    ap.add_argument("results")
    ap.add_argument("--out")
    ap.add_argument("--draws", type=int, default=T.DRAWS)
    ap.add_argument("--evidence-out", help="write hidden_vs for the rows index v0.3 leaves out as tied/dropped quants "
                    "(scripts/build_leaderboard/keep_evidence.json)")
    ap.add_argument("--drop", default="", help="comma-separated rows just dropped: not kept, but given evidence")
    a = ap.parse_args(argv)
    with open(a.index) as f, open(a.outcomes) as g, open(a.results) as h:
        index, outcomes, results = json.load(f), json.load(g), json.load(h)
    if a.evidence_out:
        from scripts.build_index_json import v03_off_rows
        from scripts.queue_suites import TIED_1228_ROWS
        drop = tuple(x for x in a.drop.split(",") if x)
        ev = evidence(index, outcomes, results, [k for k in v03_off_rows() if k in TIED_1228_ROWS], drop, a.draws)
        with open(a.evidence_out, "w") as f:
            json.dump({"source": "harbor_hf/keep_rule.py --evidence-out (private v0.3 preview with per-task outcomes)",
                       "rows": dict(sorted(ev.items()))}, f, indent=1, ensure_ascii=False)
            f.write("\n")
        for k, v in sorted(ev.items()):
            print(f"{k:22s} {sentence(v)}")
        return
    out = candidates(index, outcomes, results, a.draws)
    if a.out:
        with open(a.out, "w") as f:
            json.dump(out, f, indent=1)
    for label, d in (("CANDIDATE", out["candidates"]), ("FLAGGED, kept", out["flagged"])):
        for k, ws in d.items():
            print(f"{label:14s} {k}")
            for w in ws:
                print(f"{'':16s}{w}")
    if not out["candidates"]:
        print("no candidates")


if __name__ == "__main__":
    main()
