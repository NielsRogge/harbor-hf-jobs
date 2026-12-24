#!/usr/bin/env python3
"""Build index.json for the Local LLM Leaderboard Space (OpenEvals/local-llm-leaderboard): the index over
DeepSWE-113 and Terminal-Bench 2.1 (both Pi), one row per quant, averaged over repeat attempts.

    python3 scripts/build_index_json.py OUT.json                     # every attempt there is
    python3 scripts/build_index_json.py OUT.json --max-attempts 1    # first attempts only: the index as
                                                                     # published up to 2026-12-24
    ... --as-of 2026-12-23T03:45:00Z   # read both traces datasets as they were at that time
    ... --compare index.json           # diff against a published index.json (or --compare-space [REVISION])
    ... --unscored zero                # count ungraded tasks as 0: the rule the index was published with
    ... --outcomes FILE                # also write every task's reward per attempt (keep it private)

Reads results/<run>.json from the two private traces datasets (HF_TOKEN with read access to OpenEvals); it
publishes nothing. A rewrite, from the rules in PLAN.md, of a script that was never committed.

Score of a row, per benchmark:
  1. Attempt 1 is the runs the boards use (deepswe_runs / build_tb_json.first_attempt_runs, in that order);
     attempt n >= 2 is rep<n>-deepswe-pi-<row>-<k> / rep<n>-tb21-pi-<row>, then its -fix reruns. Within an
     attempt the last run that scored a task wins.
  2. A task's score is its mean over the attempts that scored it. A repeat counts only once it has the first
     attempt's minimum of tasks scored (below): an unfinished one is skewed towards passes (3 to 5 points above
     attempt 1 on the same tasks over 16 partial repeats on 2026-12-24, about 0 over 21 full ones).
  3. The benchmark's score is the mean over the tasks some counted attempt graded x100, to 1 decimal.
     harbor_hf.grading says what is graded: a model that ran out of time, context or output scores 0, a task lost to
     an infrastructure failure is ungraded and left out. With --unscored zero, as published until 2026-12-24, every
     task without a reward counts 0. A row's `unscored` field ("drop" or "zero") says which rule made it.
Index = (DeepSWE + TB 2.1) / 2, of the two rounded scores (as published: 61.9 and 76.1 give 69.00).
A row is ranked (in `rows`, status official) once its first attempt has >= 110 of 113 DeepSWE tasks and >= 85 of 88
TB 2.1 tasks scored. The others are in `unranked` (status incomplete, index null), which the page doesn't read.

Field names are the ones the page reads (index, status, rank, deepswe, deepswe_passed, tb21, ...). The page lays a row
over its DeepSWE board row (deepswe_model), so a new field here must not reuse a results.json name (base_model does: same value).
"""

from __future__ import annotations

import argparse
import datetime
import json
import math
import re
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from harbor_hf import grading  # noqa: E402
from scripts import build_tb_json as tb  # noqa: E402

DEEPSWE_REPO = "OpenEvals/deep-swe-harbor-traces"
TB_REPO = "OpenEvals/terminal-bench-harbor-traces"
SUBSETS = ROOT / "harbor_hf/benchmarks/subsets"
MIN_DEEPSWE, MIN_TB21 = 110, tb.BOARDS["tb21"]["min_scored"]
MAX_ATTEMPTS = 3

# Runs of a row's first DeepSWE attempt, in scoring order (PLAN.md: "Always score with the explicit documented run
# order"; alphabetical order lets an older deepswe40-pi result win). {k} is the row key; [n] an optional -<part>.
DEEPSWE_ATTEMPT1 = [
    "deepswe40-pi-{k}[n]", "deepswe40-pi-{k}-fix",
    "deepswe-rest-pi-{k}[n]", "deepswe-rest-pi-{k}-fix",
    "deepswe-pi-full-{k}[n]",
    "deepswe-pi-new-{k}[n]", "deepswe-pi-new-{k}-fix",
    "new2-deepswe-pi-{k}[n]", "new2-deepswe-pi-{k}-fix",
    *(f"{s}-deepswe-pi-{{k}}{x}" for s in ("nemo", "mag", "n3", "n3nemo", "metanv", "lfm3", "ac2", "glm", "req", "puli", "apiglm") for x in ("[n]", "-fix[n]")),
    "deepswe-pi-mig-{k}[n]", "deepswe-pi-migfix-{k}-fix[n]",
    "peg-deepswe-pi-{k}-fix[n]",  # reruns of trials cut short by an unparsable reply: replace the earlier trial
]


def expand(patterns: list[str], key: str, have: set[str]) -> list[str]:
    """The runs in `have` that match the patterns, in pattern order, parts in numeric order."""
    out = []
    for p in patterns:
        rx = re.compile(re.escape(p.replace("{k}", key)).replace(re.escape("[n]"), r"(?:-(\d+))?"))
        hits = [(int(m.group(1) or 0) if rx.groups else 0, x) for x in have if (m := rx.fullmatch(x))]
        out += [x for _, x in sorted(hits)]
    return out


def deepswe_runs(key: str, attempt: int, have: set[str]) -> list[str]:
    if attempt == 1:
        return expand(DEEPSWE_ATTEMPT1, key, have)
    return expand([f"rep{attempt}-deepswe-pi-{{k}}[n]", f"rep{attempt}-deepswe-pi-{{k}}-fix[n]"], key, have)


def tb21_runs(key: str, first: str, attempt: int, have: set[str]) -> list[str]:
    if attempt == 1:
        return [x for x in tb.first_attempt_runs("tb21", key, first) if x in have]
    return expand([f"rep{attempt}-tb21-pi-{{k}}[n]", f"rep{attempt}-tb21-pi-{{k}}-fix[n]"], key, have)


# ---------------------------------------------------------------- reading the traces datasets


class Results:
    """results/<run>.json of one traces dataset at one revision, or of a local copy (`local`/<run>.json)."""

    def __init__(self, repo: str, as_of: datetime.datetime | None = None, local: Path | None = None):
        self.repo, self.local, self.revision = repo, local, None
        if local:
            self.have = {p.stem for p in local.glob("*.json")}
            return
        from huggingface_hub import HfApi
        api = HfApi()
        if as_of:
            commits = [c for c in api.list_repo_commits(repo, repo_type="dataset") if c.created_at <= as_of]
            if not commits:
                raise SystemExit(f"{repo} has no commit at or before {as_of}")
            self.revision = max(commits, key=lambda c: c.created_at).commit_id
        else:
            self.revision = api.dataset_info(repo).sha
        self.have = {f[len("results/"):-len(".json")]
                     for f in api.list_repo_files(repo, repo_type="dataset", revision=self.revision)
                     if f.startswith("results/") and f.endswith(".json")}
        self.dir = None

    def fetch(self, runs: set[str]) -> None:
        if not self.local and runs:
            from huggingface_hub import snapshot_download
            self.dir = Path(snapshot_download(self.repo, repo_type="dataset", revision=self.revision,
                                              allow_patterns=[f"results/{r}.json" for r in sorted(runs)])) / "results"

    def tasks(self, run: str) -> dict[str, dict]:
        return json.loads(((self.local or self.dir) / f"{run}.json").read_text())["tasks"]

    def rewards(self, run: str) -> dict[str, list[float]]:
        return {t: [x for x in v.get("rewards") or [] if x is not None] for t, v in self.tasks(run).items()}


# ---------------------------------------------------------------- scoring


def grade(results: Results, attempts: list[list[str]], ids: list[str], bad: dict[str, list[str]]) -> list[dict[str, float]]:
    """Per attempt, {task id: reward} over the tasks it scored, by the rule of --unscored zero: only a verifier's
    reward scores a task. The default rule is grading.grade_runs."""
    def full(name: str) -> str | None:  # Harbor truncates long trial names; None: a task that is left out
        m = [t for t in ids if t == name] or [t for t in ids if t.startswith(name)]
        return m[0] if len(m) == 1 else None

    out = []
    for runs in attempts:
        got: dict[str, float] = {}
        for run in runs:
            for name, rw in results.rewards(run).items():
                t = full(name)
                if t and rw and name not in bad.get(run, []):
                    got[t] = sum(rw) / len(rw)
        out.append(got)
    return out


def per_task(attempts: list[dict[str, float]]) -> dict[str, list[float]]:
    """{task id: [reward of each attempt that scored it]}, attempts in order."""
    out: dict[str, list[float]] = {}
    for a in attempts:
        for t, x in a.items():
            out.setdefault(t, []).append(x)
    return out


def counted(attempts: list[dict[str, float]], need: int) -> list[dict[str, float]]:
    """The first attempt, and each repeat with at least `need` tasks scored."""
    return attempts[:1] + [a for a in attempts[1:] if len(a) >= need]


def grade_counted(results: Results, attempts: list[list[str]], ids: list[str], need: int) -> tuple[list[dict[str, float]], grading.Row]:
    """grading.grade_runs of the row: the scores of every attempt, and the row over the counted() ones only, so that
    the coverage describes the attempts that are in the score."""
    entries = [[grading.drop_server_errors(x, results.tasks(x)) for x in runs] for runs in attempts]
    scores = grading.grade_runs(entries, ids).attempts
    return scores, grading.grade_runs([e for i, e in enumerate(entries) if i == 0 or len(scores[i]) >= need], ids)


def interval(xs: list[float], repeats: bool, wilson: bool) -> tuple[float, float, float]:
    """Mean and 95% interval over the tasks: Wilson for DeepSWE's 0/1 scores of one attempt (as on its board),
    else a t-interval of the per-task means (as on the TB boards)."""
    n, m = len(xs), sum(xs) / len(xs)
    if wilson and not repeats:
        z = 1.959964
        d, c = 1 + z * z / n, m + z * z / (2 * n)
        h = z * math.sqrt(m * (1 - m) / n + z * z / (4 * n * n))
        return m, (c - h) / d, (c + h) / d
    h = grading.t975(n - 1) * statistics.stdev(xs) / n ** 0.5
    return m, max(0.0, m - h), min(1.0, m + h)


def bench_fields(p: str, attempts: list[dict[str, float]], ids: list[str], runs: list[list[str]], need: int,
                 wilson: bool, row: grading.Row | None = None) -> dict:
    """The benchmark's fields of a row. `row` (the default rule) is the grading of the counted attempts: the scores
    are over the tasks it graded. Without it they are over all tasks, one without a reward counting 0."""
    used = counted(attempts, need)
    tasks = per_task(used)
    xs = [sum(tasks[t]) / len(tasks[t]) if t in tasks else 0.0 for t in ids if t in tasks or not row]
    passed = round(sum(xs), 2)  # a sum of task means, so fractional with repeats
    if len(xs) < 2:   # an interval needs two values; such a row is far below the ranking minimum
        xs = (xs or [0.0]) * 2
    m, lo, hi = interval(xs, len(used) > 1, wilson)
    return {p: round(100 * m, 1), f"{p}_passed": int(passed) if passed == int(passed) else passed,
            f"{p}_ci_low": round(100 * lo, 1), f"{p}_ci_high": round(100 * hi, 1),
            # scored: tasks graded in the first attempt, which the ranking minimum looks at; graded_tasks: in any counted one
            f"{p}_scored": len(attempts[0]), f"{p}_total": len(ids),
            **({f"{p}_{k}": v for k, v in row.fields().items()} if row else
               {f"{p}_graded_tasks": len(tasks), f"{p}_unscored_tasks": len(ids) - len(tasks)}),
            # attempts with enough tasks scored to count as a full pass
            f"{p}_attempts": sum(len(a) >= need for a in attempts),
            f"{p}_attempt_scored": [len(a) for a in attempts],
            f"{p}_attempt_scores": [round(100 * sum(a.values()) / len(a if row else ids), 1) if len(a) >= need else None for a in attempts],
            f"{p}_runs": [r for rs in runs for r in rs]}


def index_fields(r: dict) -> dict:
    """The index of a row from its two (rounded) benchmark scores, and its interval: sqrt(a^2 + b^2) / 2 of the
    two half-widths, per side."""
    d, t = r["deepswe"], r["tb21"]
    idx = (d + t) / 2
    lo = math.hypot(d - r["deepswe_ci_low"], t - r["tb21_ci_low"]) / 2
    hi = math.hypot(r["deepswe_ci_high"] - d, r["tb21_ci_high"] - t) / 2
    return {"index": round(idx, 2), "index_ci_low": round(idx - lo, 1), "index_ci_high": round(idx + hi, 1)}


def build(deepswe: Results, tb21: Results, tb21_ids: list[str], max_attempts: int = MAX_ATTEMPTS,
          unscored: str = "drop") -> tuple[dict, dict]:
    """(index.json, outcomes): outcomes[row model][benchmark] = {task id: [reward per attempt]}."""
    ds_ids = [t for f in ("deep-swe-40.txt", "deep-swe-rest-73.txt") for t in (SUBSETS / f).read_text().split()]
    assert len(set(ds_ids)) == 113 and len(set(tb21_ids)) == 88, (len(ds_ids), len(tb21_ids))
    bad = json.loads((ROOT / "harbor_hf/benchmarks/server_error_trials.json").read_text())
    ns = range(1, max_attempts + 1)
    plan = [(key, tb.describe(key, e), [deepswe_runs(key, n, deepswe.have) for n in ns],
             [tb21_runs(key, first, n, tb21.have) for n in ns])
            for key, first, e in tb.queue_rows(tb.BOARDS["tb21"])]
    deepswe.fetch({x for _, _, d, _ in plan for rs in d for x in rs})
    tb21.fetch({x for _, _, _, t in plan for rs in t for x in rs})
    rows, outcomes = [], {}
    for key, r, d_runs, t_runs in plan:
        if unscored == "drop":
            (d, d_row), (t, t_row) = (grade_counted(deepswe, d_runs, ds_ids, MIN_DEEPSWE), grade_counted(tb21, t_runs, tb21_ids, MIN_TB21))
        else:
            d_row = t_row = None
            d, t = grade(deepswe, d_runs, ds_ids, bad), grade(tb21, t_runs, tb21_ids, bad)
        name = r["deepswe_model"]  # the DeepSWE board has a terminus-2 row too for most quants; this is the Pi one
        r = {"key": key, "model": r["model"], "base_model": r["base_model"],
             "deepswe_model": name if name.endswith(", Pi)") else name[:-1] + ", Pi)", "deepswe_harness": "Pi",
             **bench_fields("deepswe", d, ds_ids, d_runs, MIN_DEEPSWE, wilson=True, row=d_row),
             **bench_fields("tb21", t, tb21_ids, t_runs, MIN_TB21, wilson=False, row=t_row)}
        ok = r["deepswe_scored"] >= MIN_DEEPSWE and r["tb21_scored"] >= MIN_TB21
        r.update(index_fields(r) if ok else {"index": None, "index_ci_low": None, "index_ci_high": None})
        r["unscored"] = unscored
        r["status"] = "official" if ok else "incomplete"
        r["index_attempts"] = min(r["deepswe_attempts"], r["tb21_attempts"])
        rows.append(r)
        outcomes[r["model"]] = {"deep-swe": per_task(counted(d, MIN_DEEPSWE)),
                               "terminal-bench-2-1": per_task(counted(t, MIN_TB21))}
    unranked = [r for r in rows if r["index"] is None]
    rows = sorted((r for r in rows if r["index"] is not None), key=lambda r: (-r["index"], r["model"]))
    for i, r in enumerate(rows, 1):
        r["rank"] = i
    meta = [
        {"label": "build", "value": f"Index = (DeepSWE-113 + Terminal-Bench 2.1) / 2, both with Pi, up to {max_attempts} attempt(s) "
         "per task, a repeat counting once it has the minimum of tasks scored: a task's score is its mean over the attempts that scored it, a benchmark's the mean over "
         + ("its graded tasks x100 (<benchmark>_graded_tasks of <benchmark>_total). " + tb.COUNTS if unscored == "drop"
            else "all its tasks x100, tasks without a reward counting 0.") + " index_attempts is the number of full attempts on both benchmarks. "
         f"Ranked from {MIN_DEEPSWE} of 113 and {MIN_TB21} of 88 tasks scored in the first attempt. "
         "Built by scripts/build_index_json.py in harbor-hf-jobs."},
        {"label": "interval", "value": "index_ci_low/index_ci_high: sqrt(a^2 + b^2) / 2 of the two benchmarks' 95% half-widths. "
         "It mostly reflects which tasks are in the benchmarks, so repeats barely narrow it."},
        {"label": "source", "value": f"{deepswe.repo}@{deepswe.revision}, {tb21.repo}@{tb21.revision}"},
        {"label": "updated", "value": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%d %H:%M UTC")},
    ]
    return {"rows": rows, "unranked": unranked, "meta": meta}, outcomes


# ---------------------------------------------------------------- comparing with a published index


def compare(ours: dict, published) -> list[str]:
    """Differences between our ranked rows and a published index.json's, in every score and interval both have.
    A 0.01 gap in the index is rounding: provisional rows were averaged before rounding their DeepSWE score."""
    theirs = published["rows"] if isinstance(published, dict) else published
    if not any(r.get("index") is not None for r in theirs):
        raise SystemExit("the published file has no row with an index: is it an index.json?")
    by_name = {r["model"]: r for r in ours["rows"]}
    waiting = {r["model"]: r for r in ours["unranked"]}
    out = []
    for p in theirs:
        name = p["model"]
        r = by_name.pop(name, None)
        if r is None:
            w = waiting.get(name)
            out.append(f"{name}: published {p['index']}, " + (
                f"unranked here: DeepSWE {w['deepswe']} ({w['deepswe_scored']}/113 scored), TB 2.1 {w['tb21']} "
                f"({w['tb21_scored']}/88 scored)" if w else "no such row here"))
            continue
        gaps = [f"{f} published {p[f]}, here {r[f]}" for f in
                [b + x for b in ("index", "deepswe", "tb21") for x in ("", "_ci_low", "_ci_high")]
                if p.get(f) is not None and abs(r[f] - p[f]) > (0.015 if f == "index" else 0.005)]
        if gaps:
            out.append(f"{name}: " + "; ".join(gaps))
    return out + [f"{r['model']}: {r['index']} here, not in the published index" for r in by_name.values()]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("out")
    ap.add_argument("--max-attempts", type=int, default=MAX_ATTEMPTS)
    ap.add_argument("--as-of", type=datetime.datetime.fromisoformat, metavar="TIME",
                    help="read the traces datasets at their last commit before this time (ISO 8601, UTC unless it says)")
    ap.add_argument("--unscored", choices=["drop", "zero"], default="drop",
                    help="tasks lost to infrastructure: left out of the score (default), or 0 as published until 2026-12-24")
    ap.add_argument("--outcomes", metavar="FILE", help="write {model: {benchmark: {task: [reward per attempt]}}}")
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--compare", metavar="FILE", help="compare with this published index.json")
    g.add_argument("--compare-space", nargs="?", const="main", metavar="REVISION", help="... with the Space's, at REVISION; --as-of then defaults to when that file was published")
    a = ap.parse_args(argv)
    if a.max_attempts < 1:
        ap.error("--max-attempts must be at least 1")
    if a.as_of and a.as_of.tzinfo is None:
        a.as_of = a.as_of.replace(tzinfo=datetime.timezone.utc)
    published = None
    if a.compare:
        published = json.loads(Path(a.compare).read_text())
    elif a.compare_space:
        from huggingface_hub import HfApi, hf_hub_download
        if not a.as_of:  # the traces as they were when that index.json was published
            info, = HfApi().get_paths_info(tb.SPACE, "index.json", repo_type="space", revision=a.compare_space, expand=True)
            a.as_of = info.last_commit.date
            print(f"index.json at {a.compare_space} was published {a.as_of}: reading the traces as of then")
        published = json.loads(Path(hf_hub_download(tb.SPACE, "index.json", repo_type="space", revision=a.compare_space)).read_text())

    cfg = tb.BOARDS["tb21"]
    ids = [t for t in tb.benchmark.load(cfg["benchmark"]).task_ids() if t not in cfg["exclude"]]
    data, outcomes = build(Results(DEEPSWE_REPO, a.as_of), Results(TB_REPO, a.as_of), ids, a.max_attempts, a.unscored)
    Path(a.out).write_text(json.dumps(data, indent=1, ensure_ascii=False) + "\n")
    if a.outcomes:
        Path(a.outcomes).write_text(json.dumps(outcomes, indent=1, ensure_ascii=False) + "\n")
    for r in data["rows"] + data["unranked"]:
        head = f"{r['rank']:3d} {r['index']:6.2f}" if r["index"] is not None else "  -      -"
        print(f"{head}  DeepSWE {r['deepswe']:5.1f} {r['deepswe_graded_tasks']}/{r['deepswe_total']} {r['deepswe_attempt_scored']}  "
              f"TB 2.1 {r['tb21']:5.1f} {r['tb21_graded_tasks']}/{r['tb21_total']} {r['tb21_attempt_scored']}  {r['model']}")
    if published is not None:
        diffs = compare(data, published)
        print(f"\n{len(diffs)} difference(s) from the published index" + "".join(f"\n  {d}" for d in diffs))
        return 1 if diffs else 0
    return 0


if __name__ == "__main__":
    sys.exit(main())
