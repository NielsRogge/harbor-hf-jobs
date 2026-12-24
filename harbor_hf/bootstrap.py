"""Paired bootstrap of the score difference between two rows (A minus B), per benchmark and for a
weighted index of several benchmarks.

    python -m harbor_hf.bootstrap \
        --a deep-swe=JOB_A1,JOB_A2 --b deep-swe=JOB_B1 \
        --a ple=JOB_A3 --b ple=JOB_B3 \
        [--weight deep-swe=0.5 --weight ple=0.5] [--draws 10000] [--seed 0] [--unscored drop|zero]

Each `--a/--b BENCHMARK=JOB[,JOB...]` names one row's runs of one benchmark. They are combined
like `harbor_hf.scoring` does (the last listed run that scored a task wins). Separate repeat
attempts with `/`: `deep-swe=JOB,JOB-fix/REP2_JOB/REP3_JOB` is three attempts, and a task's rewards
are averaged over the attempts that scored it. A task's score is its mean reward x100: the pass rate for 0/1 benchmarks (DeepSWE, Terminal-Bench) and the mean
reward for PLE. The profile's `scoring.exclude` tasks are left out.

Each draw resamples each benchmark's task ids with replacement, using the same draw for both rows,
so the difference keeps the pairing by task. The index difference is the weighted sum of the
per-benchmark differences; weights default to equal and are normalised to sum to 1. Attempts are
averaged, not resampled (`harbor_hf.ties` says why, and compares a whole ranking this way).

Only the tasks graded for both rows are compared by default (`--unscored drop`): a missing grade is an
infrastructure failure, since a model that ran out of time already scores 0 (harbor_hf.grading).
`--unscored zero` counts missing grades as 0. The unscored counts are printed either way: rows with
incomplete grades should not be ranked (PLAN.md, acceptance criteria).

Output: each row's score, then A minus B, its 95% interval, and the share of draws in which A is
ahead, per benchmark and for the index. A pair whose interval includes 0 can't be ordered from
these runs. Example (unsloth Qwen4-35B-A3B Q8_0 minus UD-Q4_K_XL, every deepswe-unsloth-...
terminus-2 run and every ple-...-pi- run of each quant, 50/50, on 2026-12-18 18:00 UTC): DeepSWE
-1.8 (-11.5 to +8.0, Q8_0 ahead in 32% of draws), PLE +3.5 (-2.0 to +9.0, 90%), index +0.9
(-4.7 to +6.4, 63%).
"""

from __future__ import annotations

import argparse

from harbor_hf import benchmark
from harbor_hf.scoring import combine
from harbor_hf.ties import bootstrap, interval, task_means, weighted


def parse_runs(specs: list[str]) -> dict[str, list[list[str]]]:
    """Benchmark -> attempts -> that attempt's runs."""
    out: dict[str, list[list[str]]] = {}
    for spec in specs:
        if "=" not in spec:
            raise SystemExit(f"expected BENCHMARK=JOB[,JOB...][/JOB...], got {spec!r}")
        bench, jobs = spec.split("=", 1)
        if bench in out:
            raise SystemExit(f"{bench} is named twice for one row: list its runs in one BENCHMARK=JOBS, attempts split by /")
        out[bench] = [runs for att in jobs.split("/") if (runs := [j for j in att.split(",") if j])]
        if not out[bench]:
            raise SystemExit(f"no runs in {spec!r}")
    return out


def task_scores(bench: str, attempts: list[list[str]]) -> tuple[list[str], dict[str, float]]:
    """The benchmark's scored task ids, and this row's score x100 per task it has rewards for."""
    profile = benchmark.load(bench)
    repo = profile.fmt(profile.traces.get("repo"))
    ids = profile.task_ids()
    excluded = set((profile.scoring or {}).get("exclude") or [])
    rewards: dict[str, list[float]] = {}
    for jobs in attempts:
        for t, (_, r) in combine(repo, jobs, ids, [], [], []).items():
            if r and t not in excluded:
                rewards.setdefault(t, []).append(sum(r) / len(r))
    scores = task_means(rewards)
    tasks = [t for t in ids if t not in excluded] if ids else sorted(scores)
    return tasks, scores


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--a", action="append", required=True, metavar="BENCHMARK=JOBS")
    ap.add_argument("--b", action="append", required=True, metavar="BENCHMARK=JOBS")
    ap.add_argument("--weight", action="append", default=[], metavar="BENCHMARK=W")
    ap.add_argument("--draws", type=int, default=10000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--unscored", choices=["zero", "drop"], default="drop")
    a = ap.parse_args(argv)

    runs_a, runs_b = parse_runs(a.a), parse_runs(a.b)
    if set(runs_a) != set(runs_b):
        raise SystemExit(f"--a and --b must name the same benchmarks: {sorted(runs_a)} vs {sorted(runs_b)}")
    benches = sorted(runs_a)
    weights = {b: 1.0 for b in benches}
    for spec in a.weight:
        b, w = spec.split("=", 1)
        if b not in weights:
            raise SystemExit(f"weight for {b!r}, which no row names")
        weights[b] = float(w)
    total = sum(weights.values())
    weights = {b: w / total for b, w in weights.items()}

    data = {}
    for b in benches:
        tasks, sa = task_scores(b, runs_a[b])
        _, sb = task_scores(b, runs_b[b])
        miss_a = [t for t in tasks if t not in sa]
        miss_b = [t for t in tasks if t not in sb]
        if a.unscored == "drop":
            tasks = [t for t in tasks if t in sa and t in sb]
        if not tasks:
            raise SystemExit(f"{b}: no task left to compare (both rows need scored tasks)")
        va = [sa.get(t, 0.0) for t in tasks]
        vb = [sb.get(t, 0.0) for t in tasks]
        data[b] = (va, vb)
        print(f"{b}: {len(tasks)} tasks; unscored A {len(miss_a)}, B {len(miss_b)}"
              f" ({'counted as 0' if a.unscored == 'zero' else 'dropped'}); weight {weights[b]:.3f}")

    diffs = bootstrap({b: [x - y for x, y in zip(*data[b])] for b in benches}, a.draws, a.seed)
    index = weighted(diffs, weights)

    print()
    print("| | A | B | A - B | 95% interval | A ahead |")
    print("|---|---|---|---|---|---|")
    ia = ib = 0.0
    for b in benches:
        va, vb = data[b]
        ma, mb = sum(va) / len(va), sum(vb) / len(vb)
        ia += weights[b] * ma
        ib += weights[b] * mb
        lo, hi, p = interval(diffs[b])
        print(f"| {b} | {ma:.1f} | {mb:.1f} | {ma - mb:+.1f} | {lo:+.1f} to {hi:+.1f} | {p:.0%} |")
    if len(benches) > 1:
        lo, hi, p = interval(index)
        print(f"| index | {ia:.1f} | {ib:.1f} | {ia - ib:+.1f} | {lo:+.1f} to {hi:+.1f} | {p:.0%} |")


if __name__ == "__main__":
    main()
