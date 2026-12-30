#!/usr/bin/env python3
"""Rebuild an AutomationBench run's finished tasks from its HF Job log, for the domains the run never uploaded.

run.py (evals/api/local.py) uploads a domain's results only once all 50 of its tasks are done, so a job that hits its time
limit loses every task of its unfinished domains. evals/api/ab_pi.py prints one line per finished task:

    TASK <domain>.<task> score=<partial credit> passed=<True|False> steps=<n> tool_calls=<n> compactions=<n> last_stop=<reason> (...)

This turns those lines into the run folder's slim per-domain results (run.py's <domain>.json) under a separate folder,
<run>-joblog/attempt-1/ (build_ab_json.JOBLOG_SUFFIX), which build_ab_json.FIX_RUNS reads as a fill run: results the run
really uploaded always win, and this never writes into the run's own folder. Every task carries "source": "job-log".
The log has no token counts, model time or full stop-reason list: those fields are null (last_stop keeps the last reason).
The tasks that never ran (the rest of each unfinished domain, harness errors included) are listed per domain for the fix
runs (queue_suites ab-pi-rep<n>-fix, one job per domain, queue_build.plan_parts); summary.json names those fix runs.

    python scripts/ab_from_log.py LOG --run ab-pi-rep2-sabi15-q8 --suite ab-pi-rep2-fix --row sabi15-q8 --out DIR
        [--git-ref SHA] [--job-id ID] [--local DATASET_COPY] [--upload]

--local: a copy of the dataset holding <run>/attempt-1 (the uploaded domains) and --subset-run (a complete 300/300 run whose
task names give the subset, checked against the digest); default: download both. --upload writes <run>-joblog to the private
OpenEvals results dataset, refusing if that folder already has a summary.json.
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from scripts import build_ab_json as ab  # noqa: E402

TASK = re.compile(r"^TASK (?P<name>(?P<dom>[a-z_]+)\.\S+) score=(?P<score>[0-9.]+) passed=(?P<passed>True|False) "
                  r"steps=(?P<steps>\d+) tool_calls=(?P<calls>\d+) compactions=(?P<comp>\d+) last_stop=(?P<stop>\S+) \(")
HARNESS_ERROR = re.compile(r"^(?P<name>[a-z_]+\.\S+): harness error ")
SUBSET_LINE = re.compile(r"^Tasks: (?P<n>\d+) in subset (?P<digest>[0-9a-f]{12})$")
MODEL_LINE = re.compile(r"^AutomationBench \((?P<agent>[\w-]+)\) on (?P<model>\S+) at (?P<url>\S+(?: router)?) \((?P<provider>[^)]*)\)")
SUMMARY = re.compile(r"^SUMMARY (\{.*\})$")
TOKEN = re.compile(r"\bhf_[A-Za-z0-9]{30,}")
# Slim fields of run.py that a TASK line does not carry (null in the rebuild, never guessed).
NOT_IN_LOG = ("id", "input_tokens", "cached_input_tokens", "output_tokens", "model_time_s", "stop_reasons")


def parse_log(text: str) -> dict:
    """The TASK lines (in order), harness errors, the subset line, the model line and the domains run.py reported done."""
    out = {"tasks": [], "harness_errors": [], "subset": None, "n_tasks": None, "model": None, "agent": None,
           "provider": None, "summary_domains": set()}
    for line in text.splitlines():
        line = line.rstrip("\r")
        if m := TASK.match(line):
            stop = m["stop"]
            out["tasks"].append({"name": m["name"], "score": float(m["score"]), "passed": m["passed"] == "True",
                                 "steps": int(m["steps"]), "num_tool_calls": int(m["calls"]),
                                 "died_on_refusal": stop == "refusal",  # as ab_pi.py: the last stop reason is "refusal"
                                 "compactions": int(m["comp"]), "last_stop": None if stop == "-" else stop})
        elif m := HARNESS_ERROR.match(line):
            out["harness_errors"].append(m["name"])
        elif m := SUBSET_LINE.match(line):
            out["subset"], out["n_tasks"] = m["digest"], int(m["n"])
        elif (m := MODEL_LINE.match(line)) and out["model"] is None:
            out["model"], out["agent"], out["provider"] = m["model"], m["agent"], m["provider"]
        elif m := SUMMARY.match(line):
            out["summary_domains"] |= set(json.loads(m[1]).get("by_domain", {}))
    return out


def subset_of(names: dict[str, list[str]]) -> tuple[dict[str, list[str]], str]:
    """run.py's subset order (by SHA-256 of the name) and digest, from the 50 task names per domain of a complete run."""
    sub = {d: sorted(n, key=lambda x: hashlib.sha256(x.encode()).hexdigest()) for d, n in names.items()}
    return sub, hashlib.sha256(json.dumps(sub, sort_keys=True).encode()).hexdigest()[:12]


def rebuild(log: dict, subset: dict[str, list[str]], uploaded: set[str], job_id: str | None) -> tuple[dict, dict]:
    """(slim results per domain NOT uploaded, tasks that never finished per such domain, in subset order)."""
    seen: dict[str, dict] = {}
    for t in log["tasks"]:
        dom = t["name"].split(".")[0]
        if dom not in subset or t["name"] not in subset[dom]:
            raise SystemExit(f"{t['name']}: not a task of the subset")
        if t["name"] in seen:
            raise SystemExit(f"{t['name']}: two TASK lines in one log")
        seen[t["name"]] = t
    res, missing = {}, {}
    for dom in ab.DOMAINS:
        if dom in uploaded:
            continue  # the run's own upload: never replaced
        done = [n for n in subset[dom] if n in seen]
        if done:
            res[dom] = [{**{k: None for k in NOT_IN_LOG}, **seen[n], "source": "job-log", "job_id": job_id} for n in done]
        if len(done) < len(subset[dom]):
            missing[dom] = [n for n in subset[dom] if n not in seen]
    return res, missing


def fix_names(suite: str, row: str, missing: dict[str, list[str]]) -> list[tuple[str, list[str]]]:
    """[(job name, tasks)] of the fix runs queue_build would make for these tasks (one per domain)."""
    from scripts.queue_build import plan_parts
    from scripts.queue_suites import SUITES
    flat = [t for d in ab.DOMAINS for t in missing.get(d, [])]
    if not flat:
        return []
    cfg = SUITES[suite]
    if not cfg.get("split_domains"):
        raise SystemExit(f"{suite}: not a one-domain-per-job fix suite (split_domains)")
    parts = [(p[3], p[4]) for p in plan_parts(suite, cfg, only=[row], fix={row: flat})]
    if not parts:
        raise SystemExit(f"{suite}: no row {row}")
    assert all(len({t.split('.')[0] for t in ts}) == 1 for _, ts in parts)
    return parts


def check_revision(git_ref: str | None) -> str | None:
    """ab.REVISION if the job's code (GIT_REF) pins the same run.py as this checkout (evals/api/local.py API_RUN_COMMIT /
    API_RUN_SHA256, whose AUTOBENCH_REV is ab.REVISION), else None (not recorded)."""
    if not git_ref:
        return None
    pins = lambda src: re.findall(r'^API_RUN_(?:COMMIT|SHA256) = "([0-9a-f]+)"', src, re.M)  # noqa: E731
    try:
        theirs = subprocess.run(["git", "show", f"{git_ref}:evals/api/local.py"], cwd=ROOT, capture_output=True,
                                text=True, check=True).stdout
    except subprocess.CalledProcessError:
        raise SystemExit(f"GIT_REF {git_ref}: not in this checkout (git fetch first)")
    ours = (ROOT / "evals" / "api" / "local.py").read_text()
    return ab.REVISION if pins(theirs) == pins(ours) and len(pins(ours)) == 2 else None


def build(log_text: str, run: str, suite: str, row: str, subset_names: dict[str, list[str]], uploaded: set[str],
          job_id: str | None = None, revision: str | None = None, run_meta: dict | None = None) -> tuple[dict, dict, dict]:
    """(slim results per domain, summary.json, fix tasks {row: [...]}) of <run>-joblog."""
    if TOKEN.search(log_text):
        raise SystemExit("the log holds something that looks like an HF token: not rebuilding from it")
    log = parse_log(log_text)
    subset, digest = subset_of(subset_names)
    if digest != ab.SUBSET or sum(map(len, subset.values())) != ab.TOTAL:
        raise SystemExit(f"subset names: digest {digest}, not {ab.SUBSET}")
    if log["subset"] != ab.SUBSET or log["n_tasks"] != ab.TOTAL:
        raise SystemExit(f"log: subset {log['subset']} ({log['n_tasks']} tasks), not {ab.SUBSET} ({ab.TOTAL})")
    if log["agent"] != "pi":
        raise SystemExit(f"log: agent {log['agent']!r}, not a Pi run")
    if log["summary_domains"] - uploaded:
        print(f"note: the log reports {sorted(log['summary_domains'] - uploaded)} done but they are not in the dataset "
              "(upload lost?): rebuilt from the log", file=sys.stderr)
    res, missing = rebuild(log, subset, uploaded, job_id)
    fixes = fix_names(suite, row, missing)
    n = sum(map(len, res.values()))
    meta = {k: v for k, v in (run_meta or {}).items()
            if k in ("benchmark", "model", "provider", "serving", "effort", "max_tokens", "api_run", "harness", "pi_version",
                     "pi_max_tokens")}
    summary = {
        **meta, "benchmark": "automationbench", "harness": "pi", "source": "job-log", "rebuilt_from": run, "job_id": job_id,
        "model": meta.get("model") or log["model"],
        "provider": meta.get("provider") or (f"local/{log['provider']}" if log["provider"] else None),
        "subset": ab.SUBSET, "revision": revision, "tasks": n, "tasks_expected": n,
        "uploaded_domains": sorted(uploaded), "rebuilt": {d: len(ts) for d, ts in res.items()},
        "missing": missing, "harness_errors": sorted(set(log["harness_errors"]) - {t["name"] for t in log["tasks"]}),  # still unfinished
        "fix_suite": suite if fixes else None, "fix_runs": [name for name, _ in fixes],
        "fix_domains": {name: ts[0].split(".")[0] for name, ts in fixes},
        "fields_not_in_log": list(NOT_IN_LOG),
        "note": ("Rebuilt by scripts/ab_from_log.py from the HF Job log's TASK lines for the domains this run never uploaded "
                 "(run.py uploads a domain only at 50/50). Token counts, model time and the full stop-reason list are not in "
                 "the log (null). The run's uploaded results always win (build_ab_json.FIX_RUNS fills gaps only)."),
    }
    return res, summary, ({row: [t for d in ab.DOMAINS for t in missing.get(d, [])]} if missing else {})


def write(out: Path, run: str, res: dict, summary: dict, log_text: str) -> Path:
    d = out / (run + ab.JOBLOG_SUFFIX) / "attempt-1"
    d.mkdir(parents=True, exist_ok=True)
    for dom, ts in res.items():
        (d / f"{dom}.json").write_text(json.dumps(ts))
    (d / "summary.json").write_text(json.dumps(summary, indent=1))
    with gzip.open(d / "job-log.txt.gz", "wt") as f:
        f.write(log_text)
    return d


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("log", type=Path)
    ap.add_argument("--run", required=True, help="the job's JOB_NAME (run folder), e.g. ab-pi-rep2-sabi15-q8")
    ap.add_argument("--suite", required=True, help="fix suite for the tasks that never ran, e.g. ab-pi-rep2-fix")
    ap.add_argument("--row", required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--job-id")
    ap.add_argument("--git-ref", help="the job's GIT_REF (checks the AutomationBench revision it ran)")
    ap.add_argument("--local", type=Path, help="local copy of the dataset (default: download)")
    ap.add_argument("--subset-run", default="ab-pi-rest-tcap-nvfp4-xhigh", help="a complete 300/300 run (subset task names)")
    ap.add_argument("--upload", action="store_true")
    a = ap.parse_args(argv)
    if not a.run.startswith("ab-pi-") or a.run.endswith(ab.JOBLOG_SUFFIX):
        raise SystemExit(f"--run {a.run}: not an AutomationBench Pi run folder")
    local = a.local
    if local is None:
        from huggingface_hub import snapshot_download
        local = Path(snapshot_download(ab.REPO, repo_type="dataset", allow_patterns=[
            f"{a.run}/attempt-1/*.json", f"{a.subset_run}/attempt-1/*.json", f"{a.run}{ab.JOBLOG_SUFFIX}/attempt-1/*.json"]))
    if (local / f"{a.run}{ab.JOBLOG_SUFFIX}" / "attempt-1" / "summary.json").exists() and a.upload:
        raise SystemExit(f"{a.run}{ab.JOBLOG_SUFFIX} already in the dataset: not overwriting it")
    sres, smeta, _ = ab.load_run(local, a.subset_run)
    if smeta.get("tasks") != ab.TOTAL or sorted(sres) != sorted(ab.DOMAINS):
        raise SystemExit(f"{a.subset_run}: not a complete run")
    names = {d: [t["name"] for t in ts] for d, ts in sres.items()}
    ures, umeta, _ = ab.load_run(local, a.run)
    uploaded = {d for d, ts in ures.items() if len(ts) == ab.PER_DOMAIN}
    if set(ures) - uploaded:
        raise SystemExit(f"{a.run}: uploaded domains with fewer than {ab.PER_DOMAIN} tasks: {sorted(set(ures) - uploaded)}")
    text = a.log.read_text(errors="replace")
    res, summary, fix = build(text, a.run, a.suite, a.row, names, uploaded, a.job_id, check_revision(a.git_ref), umeta)
    d = write(a.out, a.run, res, summary, text)
    (a.out / "fix_tasks.json").write_text(json.dumps(fix, indent=1))
    print(f"{a.run}: uploaded {sorted(uploaded) or 'none'}; rebuilt from the log {summary['rebuilt']} ({summary['tasks']} tasks); "
          f"never ran {({k: len(v) for k, v in summary['missing'].items()})} -> {len(summary['fix_runs'])} fix runs")
    for name, dom in summary["fix_domains"].items():
        print(f"  {name}: {dom} {len(summary['missing'][dom])} tasks")
    print(f"wrote {d} and {a.out / 'fix_tasks.json'}")
    if summary["revision"] is None:
        print("WARNING: revision not verified (no --git-ref, or the job's code pins another run.py)", file=sys.stderr)
    if a.upload:
        from huggingface_hub import HfApi
        assert ab.REPO.startswith("OpenEvals/"), ab.REPO
        api = HfApi()
        if not api.dataset_info(ab.REPO).private:
            raise SystemExit(f"{ab.REPO} is public: refusing to upload")
        dest = f"{a.run}{ab.JOBLOG_SUFFIX}/attempt-1"
        if any(f.startswith(dest + "/") for f in api.list_repo_files(ab.REPO, repo_type="dataset")):
            raise SystemExit(f"{dest} already in the dataset: not overwriting it")
        api.upload_folder(repo_id=ab.REPO, repo_type="dataset", folder_path=str(d), path_in_repo=dest,
                          commit_message=f"{a.run}: tasks rebuilt from job {a.job_id}'s log (scripts/ab_from_log.py)")
        print(f"uploaded {ab.REPO}/{dest}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
