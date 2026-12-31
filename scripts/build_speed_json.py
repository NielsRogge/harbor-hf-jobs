#!/usr/bin/env python3
"""Build speed.json for the Local LLM Leaderboard Space (OpenEvals/local-llm-leaderboard): per index row (ranked or
not), the decode speed of its first Terminal-Bench 2.1 attempt and the share of its first-attempt trials that hit the
agent's time limit on TB 2.1 and DeepSWE.

    python3 scripts/build_speed_json.py OUT.json                      # rows and runs of the Space's index.json
    python3 scripts/build_speed_json.py OUT.json --index index.json   # ... of a local index.json (the one about to be published)
    ... --cache DIR    # per-run numbers, keyed by the archive's sha256 (default ~/.cache/harbor-hf-jobs/speed)

Reads the private traces datasets (HF_TOKEN with read access to OpenEvals) and publishes nothing. The output has
aggregate numbers only (no task names or content). Archives are streamed, never written to disk; only each trial's
result.json and agent/pi.txt are parsed. With a warm cache a rebuild reads only new or changed archives.

Speed (tok_s): Pi logs every model response in agent/pi.txt with its output tokens and its duration (durationMs, the
whole request: queueing, prefill and decode). A response's speed is output tokens / duration; tok_s is the median over
the responses of the row's first-attempt TB 2.1 runs with at least 256 output tokens (shorter ones are dominated by
prefill). It is the per-request speed at the concurrency the eval ran with (4 llama.cpp slots, 16 sequences on vLLM
on H200, 16 concurrent requests on an API, ...) on its hardware and engine, not a single-stream benchmark.

Timeouts (<bench>_timeout_share): over the trials each task's score uses (those of the last first-attempt run that
graded it, as in harbor_hf.grading.grade_runs), the share whose result.json in the run archive ends on
AgentTimeoutError, whether or not the verifier then graded what was there. Not results.json: before 2026-12-25 it listed
only ungraded errors (the index's <bench>_agent_timeouts), and the verifier grades almost every timed-out trial. A run
without an archive falls back to its results file's errors and graded_errors.
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import tarfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from harbor_hf import benchmark, grading  # noqa: E402
from harbor_hf.task_ids import TaskIds  # noqa: E402
from scripts.build_leaderboard import hidden  # noqa: E402
from scripts.build_leaderboard.io import SPACE, Results, updated, write_json  # noqa: E402
from scripts.build_leaderboard.runs import BOARDS  # noqa: E402

DEEPSWE_REPO = "OpenEvals/deep-swe-harbor-traces"
TB_REPO = "OpenEvals/terminal-bench-harbor-traces"
SUBSETS = ROOT / "harbor_hf/benchmarks/subsets"
MIN_OUT = 256          # responses with fewer output tokens are left out of the speed
TIMEOUT = "AgentTimeoutError"
CACHE_VERSION = 2


def first_attempt(runs: list[str]) -> list[str]:
    """A row's runs (index.json <bench>_runs, every attempt) without the repeats (rep<n>-...). A row whose first attempt is
    itself a rep<n>- run (the Ora 2.5bpw v2 row: TB 2.1 attempt 1 is rep3-tb21-pi-muse15ora-2p5, runs.TB21_ATTEMPT_RUNS) keeps
    its runs, so its speed and timeouts are not left blank."""
    first = [r for r in runs if not (r.startswith("rep") and r[3:4].isdigit())]
    return first or list(runs)


# ---------------------------------------------------------------- reading a run archive


def pi_requests(lines) -> list[tuple[int, int]]:
    """(output tokens, duration ms) of every assistant response in a Pi log (JSON lines, bytes or str)."""
    out = []
    for line in lines:
        if isinstance(line, bytes):
            line = line.decode("utf-8", "replace")
        if '"message_end"' not in line:
            continue
        try:
            e = json.loads(line)
        except ValueError:
            continue
        m = e.get("message") or {}
        if e.get("type") != "message_end" or m.get("role") != "assistant":
            continue
        out.append(((m.get("usage") or {}).get("output") or 0, m.get("durationMs") or 0))
    return out


def rates(requests: list[tuple[int, int]]) -> list[float]:
    """Tokens per second of the responses long enough to count."""
    return [round(o / (ms / 1000), 2) for o, ms in requests if o >= MIN_OUT and ms > 0]


def trial_file(name: str) -> tuple[str | None, str]:
    """(trial name, path inside the trial directory) of an archive member: <...>/<task>__<id>/<path>."""
    parts = name.split("/")
    for i, x in enumerate(parts):
        if "__" in x:
            return x, "/".join(parts[i + 1:])
    return None, ""


def read_archive(fileobj) -> dict:
    """From a run archive (tar.gz), read as a stream: the speeds of its Pi responses, its trials with a Pi log, and per
    task name (the trial name before "__") the number of its trials that ended on an agent timeout."""
    out, logs, timed_out = [], 0, {}
    with tarfile.open(fileobj=fileobj, mode="r|gz") as tf:
        for m in tf:
            trial, rel = trial_file(m.name)
            if not trial or not m.isfile():
                continue
            if rel == "agent/pi.txt":
                logs += 1
                out += rates(pi_requests(tf.extractfile(m)))
            elif rel == "result.json":
                try:
                    r = json.load(tf.extractfile(m))
                except ValueError:
                    continue
                task = trial.split("__")[0]
                hit = (r.get("exception_info") or {}).get("exception_type") == TIMEOUT
                timed_out[task] = timed_out.get(task, 0) + hit
    return {"rates": out, "trials_with_log": logs, "timeouts": timed_out}


def percentile(xs: list[float], p: float) -> float | None:
    xs = sorted(xs)
    return xs[int(p * (len(xs) - 1))] if xs else None


class Archives:
    """runs/<run>.tar.gz of a traces dataset at one revision, read once per archive version (cached by sha256)."""

    def __init__(self, repo: str, revision: str, cache: Path):
        from huggingface_hub import HfApi, RepoFile
        self.repo, self.revision, self.cache = repo, revision, cache
        files = HfApi().list_repo_tree(repo, path_in_repo="runs", repo_type="dataset", revision=revision)
        self.sha = {Path(f.path).name.removesuffix(".tar.gz"): (f.lfs.sha256 if f.lfs else f.blob_id)
                    for f in files if isinstance(f, RepoFile) and f.path.endswith(".tar.gz")}

    def read(self, run: str) -> dict | None:
        if run not in self.sha:
            return None
        f = self.cache / f"{run}.json"
        if f.exists():
            d = json.loads(f.read_text())
            if d.get("sha256") == self.sha[run] and d.get("version") == CACHE_VERSION:
                return d
        from huggingface_hub import HfFileSystem
        print(f"  reading {self.repo} {run}", file=sys.stderr)
        with HfFileSystem().open(f"datasets/{self.repo}@{self.revision}/runs/{run}.tar.gz", "rb", block_size=8 << 20) as fh:
            d = {"version": CACHE_VERSION, "run": run, "sha256": self.sha[run], **read_archive(fh)}
        self.cache.mkdir(parents=True, exist_ok=True)
        tmp = f.with_suffix(".tmp")
        tmp.write_text(json.dumps(d))
        tmp.replace(f)
        return d


# ---------------------------------------------------------------- a row's numbers


def speed_fields(per_run: list[dict]) -> dict:
    rs = [x for d in per_run for x in d["rates"]]
    if not rs:
        return {"tok_s": None}
    return {"tok_s": round(statistics.median(rs), 1), "tok_s_p10": round(percentile(rs, 0.1), 1),
            "tok_s_p90": round(percentile(rs, 0.9), 1), "tok_s_responses": len(rs),
            "tok_s_trials": sum(d["trials_with_log"] for d in per_run), "tok_s_runs": [d["run"] for d in per_run]}


def timeouts(runs: list[tuple[dict[str, dict], dict[str, int] | None]], ids: list[str]) -> tuple[int, int]:
    """(trials that timed out, trials) over the trials the score uses: per task those of the last run that graded it.
    `runs`, in reading order: (the run's results.json tasks, drop_server_errors applied; timed-out trials per task name
    from its archive, or None without an archive, when the results file's errors and graded_errors count)."""
    tasks = TaskIds(ids)
    chosen: dict[str, tuple[int, int]] = {}
    for entries, archive in runs:
        arch: dict[str, int] = {}
        for name, k in (archive or {}).items():
            if (t := tasks.resolve(name)) is not None:
                arch[t] = arch.get(t, 0) + k
        for name, entry in entries.items():
            if (t := tasks.resolve(name)) is None or not (n := len(grading.rewards(entry))):
                continue
            if archive is not None:
                k = arch.get(t, 0)
            else:
                k = sum(x.get("error") == TIMEOUT for x in (entry.get("graded_errors") or []) + (entry.get("errors") or []))
            chosen[t] = (min(k, n), n)
    return sum(k for k, _ in chosen.values()), sum(n for _, n in chosen.values())


def timeout_fields(p: str, results: Results, archives: Archives, runs: list[str], ids: list[str]) -> dict:
    runs = [r for r in runs if r in results.have]
    k, n = timeouts([(grading.drop_server_errors(r, results.tasks(r)), (archives.read(r) or {}).get("timeouts"))
                     for r in runs], ids)
    return {f"{p}_timeouts": k, f"{p}_trials": n, f"{p}_timeout_share": round(k / n, 4) if n else None}


# ---------------------------------------------------------------- build


def task_ids() -> tuple[list[str], list[str]]:
    ds = [t for f in ("deep-swe-40.txt", "deep-swe-rest-73.txt") for t in (SUBSETS / f).read_text().split()]
    cfg = BOARDS["tb21"]
    tb = [t for t in benchmark.load(cfg["benchmark"]).task_ids() if t not in cfg["exclude"]]
    return ds, tb


def build(index: dict, deepswe: Results, tb21: Results, tb_archives: Archives, ds_archives: Archives) -> dict:
    ds_ids, tb_ids = task_ids()
    rows = index.get("rows", []) + index.get("unranked", [])
    plan = [(r, first_attempt(r.get("deepswe_runs") or []), first_attempt(r.get("tb21_runs") or [])) for r in rows]
    deepswe.fetch({x for _, d, _ in plan for x in d if x in deepswe.have})
    tb21.fetch({x for _, _, t in plan for x in t if x in tb21.have})
    with ThreadPoolExecutor(max_workers=8) as pool:  # read the archives in parallel (network-bound); cached after
        list(pool.map(lambda a: a[0].read(a[1]), {(tb_archives, x) for _, _, t in plan for x in t} |
                      {(ds_archives, x) for _, d, _ in plan for x in d if x in deepswe.have}))
    out = []
    for r, d_runs, t_runs in plan:
        row = {"key": r.get("key"), "model": r["model"], "deepswe_model": r.get("deepswe_model"),
               **speed_fields([x for x in map(tb_archives.read, t_runs) if x]),
               **timeout_fields("tb21", tb21, tb_archives, t_runs, tb_ids),
               **timeout_fields("deepswe", deepswe, ds_archives, d_runs, ds_ids)}
        k, n = row["tb21_timeouts"] + row["deepswe_timeouts"], row["tb21_trials"] + row["deepswe_trials"]
        row["timeout_share"] = round(k / n, 4) if n else None
        out.append(row)
    meta = [
        {"label": "speed", "value": "tok_s: median over the first Terminal-Bench 2.1 attempt's model responses with >= "
         f"{MIN_OUT} output tokens (Pi logs) of output tokens / request duration (queueing and prefill included), at the "
         "eval's concurrency on its hardware and engine; tok_s_p10/p90: 10th and 90th percentiles."},
        {"label": "timeouts", "value": "<bench>_timeout_share: of the first attempt's trials each task's score uses, the "
         "share that hit the agent time limit (AgentTimeoutError in the trial's result, graded or not); timeout_share: "
         "over both benchmarks' trials."},
        {"label": "source", "value": f"{deepswe.repo}@{deepswe.revision}, {tb21.repo}@{tb21.revision}. "
         "Built by scripts/build_speed_json.py in harbor-hf-jobs."},
        updated(),
    ]
    return {"rows": out, "meta": meta}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("out")
    ap.add_argument("--index", metavar="FILE", help="index.json to take rows and runs from (default: the Space's)")
    ap.add_argument("--cache", type=Path, default=Path.home() / ".cache/harbor-hf-jobs/speed")
    a = ap.parse_args(argv)
    if a.index:
        index = json.loads(Path(a.index).read_text())
    else:
        from huggingface_hub import hf_hub_download
        index = json.loads(Path(hf_hub_download(SPACE, "index.json", repo_type="space")).read_text())
    # A published index.json keeps its hidden rows in hidden_rows: put them back first, so their speed rows are built too
    # (hidden.apply below hides them again in speed.json). Without this a hidden index dropped every hidden speed row.
    hidden.unhide(index)
    tb21, deepswe = Results(TB_REPO), Results(DEEPSWE_REPO)
    data = build(index, deepswe, tb21, Archives(TB_REPO, tb21.revision, a.cache / "tb"),
                 Archives(DEEPSWE_REPO, deepswe.revision, a.cache / "deepswe"))
    hidden.apply("speed", data, lambda r: r.get("key"))
    write_json(a.out, data)
    pct = lambda x: "  -  " if x is None else f"{100 * x:4.1f}%"  # noqa: E731
    for r in data["rows"]:
        tok = "    -" if r["tok_s"] is None else f"{r['tok_s']:5.1f}"
        print(f"{tok} tok/s  timeouts TB 2.1 {pct(r['tb21_timeout_share'])} ({r['tb21_timeouts']}/{r['tb21_trials']})  "
              f"DeepSWE {pct(r['deepswe_timeout_share'])} ({r['deepswe_timeouts']}/{r['deepswe_trials']})  {r['model']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
