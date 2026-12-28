import json, glob, os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
COSTS = os.environ["COSTS_DIR"]  # dir with the per-run costs*.json and tokens.json (publish flow output)
LIVE = os.environ.get("LIVE_DIR", f"{HERE}/live")
costs = {}
for f in sorted(glob.glob(f"{COSTS}/costs*.json")):
    if ".pre" in f: continue
    for k, v in json.load(open(f)).items(): costs.setdefault(k, v) if False else costs.__setitem__(k, v)
toks = json.load(open(f"{COSTS}/tokens.json"))
res = json.load(open(f"{LIVE}/results.json"))["rows"]
ix = json.load(open(f"{LIVE}/index.json"))
idx = {}
for k, c in costs.items():
    if "agent_min_mean" not in c or "out_tokens" not in c: continue
    idx.setdefault((round(c["agent_min_mean"], 1), round(c["out_tokens"] / 1e6, 1)), []).append(k)
out = {}; bad = []
for r in res:
    ks = idx.get((r["agent_minutes"], r["output_tokens_m"]), [])
    ks = [k for k in ks if k in toks] or ks
    if len(ks) != 1: bad.append((r["model"], ks)); continue
    k = ks[0]; c = costs[k]; t = toks.get(k, {})
    out[r["model"]] = {"key": k, "trials": c.get("n_trials"), "in": c.get("in_tokens"), "cache": c.get("cache_tokens"), "out": c["out_tokens"], "steps": t.get("steps")}
json.dump(out, open(f"{HERE}/data/deepswe_tokens.json", "w"), indent=1)
print(len(out), "joined;", len(bad), "not")
for b in bad: print(" ", b)
