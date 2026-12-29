"""Is the gap between neighbouring leaderboard rows real? Paired bootstrap for a whole ranking.

    python scripts/build_index_json.py INDEX.json --outcomes OUTCOMES.json [--version v0.3]
    python -m harbor_hf.ties INDEX.json OUTCOMES.json TIES.json [--draws 10000] [--seed 0]

Reads the index's rows and the per-task rewards behind them, {model: {benchmark: {task: [reward per attempt
that scored it]}}} with rewards from 0 to 1, and writes TIES.json, which the Space shows with
`scripts/space_ties.py`. No network access. Keep OUTCOMES.json private: it names the tasks.

A task's score is the mean over its attempts, a benchmark's score the mean over its tasks x100, and the
index the mean of the benchmarks. The index rows' `unscored` field says how the index treats a task no
attempt scored: `zero` (also when the field is missing) counts it as 0; `drop` leaves it out of the row's
score, and a pair is compared on the tasks both rows scored.

Rows are ranked by `index`. Each is compared with the next row, and with the next row of the same
base model:

    ahead     the 95% interval of the difference is above 0
    tied      the interval includes 0: these runs can't order the two rows
    behind    it is below 0: with `unscored: drop`, the tasks both rows scored can reverse the ranking
    unknown   not compared; `reason` says why (no rewards, or they don't reproduce the row's index)

Neighbours are usually tied, so each row also gets `first_ahead`: the first row below it that it is ahead
of. Takes about a minute for 80 rows.

TIES.json holds only these comparisons, no task names or per-task results (the task sets are gated).

Method. Each draw resamples each benchmark's tasks with replacement, the same tasks for both rows, and
takes the difference of the task means. Attempts are averaged first and not resampled: the spread of
the per-task differences already contains what is left of the run-to-run noise after averaging, so more
attempts tighten the interval by themselves. Resampling attempts as well would count that noise twice
(tests/test_ties.py checks both). Not covered: noise shared by a whole run, such as a bad server setup.
At 95%, about 1 in 20 pairs with no real difference would still read as ahead or behind.
"""

from __future__ import annotations

import argparse
import functools
import json
import random

DRAWS = 10000
# The index is the plain mean of these benchmarks; tasks each one is scored over. AutomationBench is in index v0.3
# only (scripts/build_index_json.py --version v0.3 writes its per-task results, every complete attempt, to --outcomes):
# load() weighs it in when the outcomes have it, so v0.2 outcomes give the v0.2 index's two halves.
TOTALS = {"deep-swe": 113, "terminal-bench-2-1": 88}
OPTIONAL = {"automationbench": 300}
INDEX_TOLERANCE = 0.1   # index points: the board rounds each component to 0.1 before averaging


def task_means(rewards: dict[str, list[float]]) -> dict[str, float]:
    """Each task's mean reward x100 over the attempts that scored it."""
    return {t: 100 * sum(r) / len(r) for t, r in rewards.items() if r}


def interval(xs: list[float]) -> tuple[float, float, float]:
    """95% percentile interval, and the share of draws above 0."""
    xs = sorted(xs)
    n = len(xs)
    return xs[int(0.025 * n)], xs[min(n - 1, int(0.975 * n))], sum(x > 0 for x in xs) / n


def bootstrap(diffs: dict[str, list[float]], draws: int = DRAWS, seed: int = 0) -> dict[str, list[float]]:
    """Per benchmark, the mean A minus B difference in each draw of its tasks."""
    rng = random.Random(seed)
    return {b: [sum(rng.choices(d, k=len(d))) / len(d) for _ in range(draws)] for b, d in sorted(diffs.items())}


def weighted(draws: dict[str, list[float]], weights: dict[str, float]) -> list[float]:
    total = sum(weights[b] for b in draws)
    return [sum(weights[b] / total * x for b, x in zip(draws, xs)) for xs in zip(*draws.values())]


def compare(a: dict, b: dict, data: dict, draws: int, seed: int) -> dict:
    """Row a (ranked higher) against row b."""
    out = {"model": b["model"], "provisional": any(r.get("status") != "official" for r in (a, b))}
    for r in (a, b):
        if reason := problem(r, data):
            return out | {"verdict": "unknown", "reason": f"{r['model']}: {reason}"}
    diffs = {}
    for x in data["weights"]:
        ma, mb = scores(a, x, data), scores(b, x, data)
        diffs[x] = [ma[t] - mb[t] for t in data["tasks"][x] if t in ma and t in mb]
        if not diffs[x]:
            return out | {"verdict": "unknown", "reason": f"no {x} task that both rows scored"}
    lo, hi, p = interval(weighted(bootstrap(diffs, draws, seed), data["weights"]))
    lo, hi = round(lo, 2) + 0.0, round(hi, 2) + 0.0   # float noise around 0 is not a gap
    [diff] = weighted({x: [sum(d) / len(d)] for x, d in diffs.items()}, data["weights"])
    return out | {"verdict": "ahead" if lo > 0 else "behind" if hi < 0 else "tied", "diff": round(diff, 2),
                  "ci_low": lo, "ci_high": hi, "p_ahead": round(p, 3)}


def scores(row: dict, bench: str, data: dict) -> dict[str, float]:
    """The row's score x100 on each task that counts for it."""
    means = task_means(row["rewards"][bench])
    return means if data.get("unscored", "zero") == "drop" else {t: means.get(t, 0.0) for t in data["tasks"][bench]}


def problem(row: dict, data: dict) -> str | None:
    """Why the row can't be compared, if it can't."""
    rewards, weights = row.get("rewards") or {}, data["weights"]
    if missing := [b for b in weights if not any((rewards.get(b) or {}).values())]:
        return f"no per-task rewards for {', '.join(missing)}"
    for b in weights:
        if stray := set(rewards[b]) - set(data["tasks"][b]):
            raise ValueError(f"{row['model']}: {b} rewards for tasks outside its task list: {sorted(stray)[:3]}")
    means = {b: list(scores(row, b, data).values()) for b in weights}
    [index] = weighted({b: [sum(m) / len(m)] for b, m in means.items()}, weights)
    if abs(index - row["index"]) > INDEX_TOLERANCE:
        return f"its rewards give an index of {index:.1f}, the board shows {row['index']:.1f}"
    return None


def attempts(row: dict, tasks: dict) -> dict[str, float]:
    """Mean number of scored attempts per task, per benchmark."""
    return {b: round(sum(len(r) for r in (row["rewards"].get(b) or {}).values()) / len(ts), 1)
            for b, ts in tasks.items()} if row.get("rewards") else {}


def build(data: dict, draws: int = DRAWS, seed: int = 0) -> dict:
    tasks, weights = data["tasks"], data["weights"]
    if data.get("unscored", "zero") not in ("zero", "drop"):
        raise ValueError(f"unscored must be zero or drop, got {data['unscored']!r}")
    rows = sorted((r for r in data["rows"] if r.get("index") is not None), key=lambda r: -r["index"])
    out = []
    for i, r in enumerate(rows):
        pair = functools.cache(lambda j: compare(r, rows[j], data, draws, seed))
        below = range(i + 1, len(rows))
        base = next((j for j in below if r.get("base_model") and rows[j].get("base_model") == r["base_model"]), None)
        nxt = pair(i + 1) if below else None
        same = None if base is None else pair(base)
        lead = None if problem(r, data) else next((j for j in below if pair(j)["verdict"] == "ahead"), None)
        out.append({"rank": i + 1, "model": r["model"], "base_model": r.get("base_model"), "index": r["index"],
                    "status": r.get("status"), "attempts": attempts(r, tasks),
                    "vs_next": nxt, "vs_next_same_base": same,
                    "first_ahead": None if lead is None else {"rank": lead + 1, "model": rows[lead]["model"]}})
    return {"rows": out, "meta": {
        "weights": weights, "tasks": {b: len(t) for b, t in tasks.items()}, "draws": draws, "seed": seed,
        "unscored": data.get("unscored", "zero"),
        "method": "Paired bootstrap over tasks of the difference in index points, attempts averaged per task first; "
                  "95% percentile interval. ahead: the interval is above 0; tied: it includes 0. "
                  "Built by harbor_hf/ties.py in harbor-hf-jobs."}}


def load(index: dict, outcomes: dict) -> dict:
    """build()'s input from index.json and the outcomes behind it."""
    rows = [r | {"rewards": outcomes.get(r["model"])} for r in index["rows"]]
    if not any(r.get("index") is not None for r in rows):
        raise ValueError("no ranked row: index.json has no `index` value")
    rules = {r.get("unscored") or "zero" for r in rows if r.get("index") is not None}
    if len(rules) > 1:
        raise ValueError(f"the index mixes rules for unscored tasks: {sorted(rules)}")
    [unscored] = rules
    tasks = {}
    benches = {**TOTALS, **{b: n for b, n in OPTIONAL.items() if any(b in o for o in outcomes.values())}}
    for b, total in benches.items():
        names = sorted({t for o in outcomes.values() for t in o.get(b, {})})
        if len(names) > total:
            raise ValueError(f"{b}: rewards for {len(names)} tasks, the index counts {total}")
        tasks[b] = names + [f"unscored in every row {i}" for i in range(total - len(names))]
    return {"weights": {b: 1 / len(benches) for b in benches}, "tasks": tasks, "unscored": unscored, "rows": rows}


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("index")
    ap.add_argument("outcomes")
    ap.add_argument("out")
    ap.add_argument("--draws", type=int, default=DRAWS)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(argv)
    with open(a.index) as f, open(a.outcomes) as g:
        ties = build(load(json.load(f), json.load(g)), a.draws, a.seed)
    with open(a.out, "w") as f:
        json.dump(ties, f, indent=1, ensure_ascii=False)
        f.write("\n")
    for r in ties["rows"]:
        lead = f"  (first ahead of #{r['first_ahead']['rank']})" if r["first_ahead"] else ""
        print(f"{r['rank']:3d}  {r['index']:5.1f}  {r['model']}{lead}")
        for label, c in (("next", r["vs_next"]), ("same base", r["vs_next_same_base"])):
            if c and not (label == "same base" and c is r["vs_next"]):
                detail = c.get("reason") or f"{c['diff']:+.1f} ({c['ci_low']:+.1f} to {c['ci_high']:+.1f})"
                print(f"            {label}: {c['verdict']}, {detail}  vs {c['model']}")


if __name__ == "__main__":
    main()
