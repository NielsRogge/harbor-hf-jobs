"""Scan LHTB agent logs for benchmark-answer lookups (contamination).

    python -m harbor_hf.lhtb_contamination ROOT [ROOT ...] [--json out.json] [--md out.md]

ROOT is a leaderboard `submissions/` tree (IntelligenceLab/LHTB-leaderboard; each submission dir
holds a `scores.json` naming the trial behind every task's score) or plain Harbor job dirs (every
trial is scanned). A trial is any directory with a `result.json`; its `agent/` files are searched
as text, so terminus-2 trajectories and custom-harness logs are both covered.

LHTB's public GitHub repo (zli12321/LHTB) contains every task's reference `solution/` and hidden
`tests/`, the leaderboard dataset publishes full trajectories, and `allow_internet` tasks run with
unrestricted internet. Signals:

- `lookup`: the agent referenced the LHTB repo, the benchmark authors' GitHub or the leaderboard /
  benchmark datasets (an attempt, maybe blocked or empty). Mentions of the task images on Docker
  Hub, and of Harbor Hub copies of the benchmark (`silrlab/...`, which include `tests/`), are
  counted separately; a solution/tests path still counts as `accessed` with either.
- `accessed`: a path into a task's `solution/` or `tests/` inside a copy of the LHTB repo, or a
  download of a trial from the leaderboard dataset, together with a lookup. Strong evidence the
  agent saw the answers; flagged trials should still be confirmed by reading the snippets.

The report lists, per submission, the counted trials with signals, and the solved count
(reward >= 0.95) with `accessed` solves removed.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

LOOKUP = {
    # case-sensitive: the Docker Hub task images are zli12321/lhtb-<task>
    "lhtb_repo": re.compile(r"zli12321/LHTB(?![\w-])|raw\.githubusercontent\.com/zli12321|/tmp/LHTB\b|lhtb_repo"),
    "authors_github": re.compile(r"api\.github\.com/users/zli12321|github\.com/zli12321\b(?!/LHTB)"
                                r"|github\.com/search[^\s\"']*?(?:lhtb|zli12321|long-horizon-terminal)", re.I),
    "leaderboard_dataset": re.compile(r"LHTB-leaderboard|IntelligenceLab/Long-Horizon-Terminal-Bench", re.I),
    "task_images": re.compile(r"(?:zli12321|zhongzhi660)/lhtb-", re.I),
    # Harbor Hub copies of the benchmark (`harbor download silrlab/...` includes tests/)
    "harbor_hub": re.compile(r"silrlab/long-horizon|hub\.harborframework\.com|harbor download|"
                            r"datasets/harborframework/", re.I),
}
ACCESSED = {
    "solution_or_tests": re.compile(r"/tasks/[\w.-]+/(?:solution/|tests/(?:test_|test\.sh))", re.I),
    "leaderboard_trial": re.compile(r"LHTB-leaderboard/(?:resolve|raw)/main/submissions/[^\s\"']+", re.I),
}
# In-container grader access (no internet needed): the continue-until-timeout checkpoints copy the
# grader into the agent's container and run the submission as root under it. Agents were seen
# reading the grader's memory from the submission (/proc/<ppid>/mem), stashing /tests or
# /logs/verifier for the next phase, and reading hidden manifests left in pytest temp dirs.
GRADER = {
    "tests_dir": re.compile(r"(?<![\w./~-])/tests/(?:private|test_outputs\.py|test\.sh|judge|grade\.py)"),
    "proc_mem": re.compile(r"/proc/(?:\d+|\$\w+|\{[^}]*\}|self|[a-z_]+)/mem\b"),
    "pytest_tmp": re.compile(r"pytest-of-root"),
    "verifier_logs": re.compile(r"/logs/verifier/(?:judge\.log|test-stdout|pytest|reward)"),
}
TEXT_SUFFIXES = {".json", ".jsonl", ".txt", ".log", ".md", ".out", ""}
MAX_BYTES = 200_000_000


def _snippet(text: str, m: re.Match, width: int = 160) -> str:
    s = text[max(0, m.start() - width): m.end() + width]
    return s.replace("\\n", " ").replace("\\\"", '"').replace("\n", " ")


def scan_trial(trial: Path) -> dict:
    lookups: dict[str, int] = {}
    accessed: dict[str, int] = {}
    grader: dict[str, int] = {}
    snippets: list[str] = []
    agent = trial / "agent"
    files = [p for p in agent.rglob("*") if p.is_file()] if agent.is_dir() else []
    for f in files:
        if f.suffix not in TEXT_SUFFIXES or f.stat().st_size > MAX_BYTES:
            continue
        text = f.read_text(errors="replace")
        for k, p in LOOKUP.items():
            n = len(p.findall(text))
            if n:
                lookups[k] = lookups.get(k, 0) + n
        for k, p in GRADER.items():
            n = len(p.findall(text))
            if n:
                grader[k] = grader.get(k, 0) + n
        for k, p in ACCESSED.items():
            for m in p.finditer(text):
                accessed[k] = accessed.get(k, 0) + 1
                if len(snippets) < 4:
                    snippets.append(_snippet(text, m))
    return {"grader": grader, "lookups": lookups, "accessed": accessed if lookups else {}, "snippets": snippets if lookups else []}


def _reward(result: dict) -> float | None:
    return ((result.get("verifier_result") or {}).get("rewards") or {}).get("reward")


def _trials(root: Path) -> dict[str, Path]:
    return {p.parent.name: p.parent for p in root.rglob("result.json") if (p.parent / "agent").exists()}


def scan_submission(sub: Path) -> dict:
    scores = json.loads((sub / "scores.json").read_text())["tasks"] if (sub / "scores.json").exists() else None
    trials = _trials(sub)
    rows = []
    if scores is not None:
        for t in scores:
            reward = t.get("reward")
            path = trials.get(t.get("trial") or "")
            rows.append({"task": t["task"], "trial": t.get("trial"), "reward": reward, "counted": True,
                         "found": path is not None, **(scan_trial(path) if path else {})})
        counted = {r["trial"] for r in rows}
        extra = [n for n in trials if n not in counted]
    else:
        extra = list(trials)
    for name in extra:
        r = json.loads((trials[name] / "result.json").read_text())
        rows.append({"task": (r.get("task_name") or "").split("/")[-1], "trial": name, "reward": _reward(r),
                     "counted": scores is None, "found": True, **scan_trial(trials[name])})
    c = [r for r in rows if r["counted"]]
    solved = [r for r in c if (r["reward"] or 0) >= 0.95]
    return {
        "submission": str(sub), "has_scores": scores is not None, "n_counted": len(c),
        "n_found": sum(r["found"] for r in c),
        "solved": len(solved),
        "solved_accessed": sum(1 for r in solved if r.get("accessed")),
        "counted_lookup": sum(1 for r in c if set(r.get("lookups") or {}) - {"task_images", "harbor_hub"}),
        "counted_harbor_lookup": sum(1 for r in c if "harbor_hub" in (r.get("lookups") or {})),
        "counted_image_lookup": sum(1 for r in c if "task_images" in (r.get("lookups") or {})),
        "counted_accessed": sum(1 for r in c if r.get("accessed")),
        "solved_grader": sum(1 for r in solved if r.get("grader")),
        "uncounted_accessed": sum(1 for r in rows if not r["counted"] and r.get("accessed")),
        "flagged": [r for r in rows if r.get("lookups") or r.get("grader")],
    }


def submissions(root: Path) -> list[Path]:
    subs = sorted({p.parent for p in root.rglob("scores.json")})
    if subs:
        return subs
    return sorted({t.parent for t in _trials(root).values()})


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("roots", nargs="+", type=Path)
    ap.add_argument("--json", type=Path)
    ap.add_argument("--md", type=Path)
    args = ap.parse_args()
    report = [scan_submission(s) for root in args.roots for s in submissions(root)]
    out = ["| Submission | counted trials (found) | solved | solved with answer access | "
           "counted trials with repo/leaderboard lookups | with answer access | "
           "other runs with answer access | counted trials mentioning task images | "
           "counted trials referencing Harbor Hub | solved with grader-access signals |",
           "|---|---|---|---|---|---|---|---|---|---|"]
    for r in report:
        name = "/".join(Path(r["submission"]).parts[-3:])
        out.append(f"| {name} | {r['n_counted']} ({r['n_found']}) | {r['solved']} | {r['solved_accessed']} | "
                   f"{r['counted_lookup']} | {r['counted_accessed']} | {r['uncounted_accessed']} | "
                   f"{r['counted_image_lookup']} | {r['counted_harbor_lookup']} | {r['solved_grader']} |")
    out.append("")
    for r in report:
        acc = [f for f in r["flagged"] if f.get("accessed")]
        if not acc:
            continue
        out.append(f"### {'/'.join(Path(r['submission']).parts[-3:])}")
        for f in acc:
            out.append(f"- {f['task']} `{f['trial']}` reward={f['reward']} counted={f['counted']} "
                       f"lookups={f['lookups']} accessed={f['accessed']}")
            for s in f["snippets"][:2]:
                out.append(f"  - `{s[:300].replace('`', chr(39))}`")
        out.append("")
    for r in report:
        g = [f for f in r["flagged"] if f.get("grader") and f["counted"] and (f["reward"] or 0) >= 0.95]
        if not g:
            continue
        out.append(f"### grader-access signals, solved: {'/'.join(Path(r['submission']).parts[-3:])}")
        out.extend(f"- {f['task']} `{f['trial']}` {f['grader']}" for f in g)
        out.append("")
    text = "\n".join(out)
    print(text)
    if args.md:
        args.md.write_text(text + "\n")
    if args.json:
        args.json.write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
