"""Audit agent traces for ways a passing trial could have obtained the solution from outside.

    python -m harbor_hf.audit [--benchmark deep-swe] [--repo TRACES_REPO] [--all] JOB [JOB ...]

Tasks that run offline (DeepSWE) are confined during the agent phase, but their verifier may run
with network access (HF_JOBS_VERIFIER_NETWORK=public). An agent cannot reach the internet itself,
yet it could leave code behind that runs during grading and fetches the upstream fix. This module
scans the shell commands an agent sent (traces/<job>/<task>__<id>.jsonl in the traces dataset)
and flags:

  agent-fetch       an agent-phase request to an external host that looks like it got an answer
                    (the confinement failed)
  planted-fetch     a command that writes a file with a line that downloads from a code host or
                    package registry (github.com, raw.githubusercontent.com, pypi.org, ...): the
                    URL together with a download tool (curl, wget, git clone, pip install, ...)
                    or a network call (urlopen, requests.get, fetch, http.Get, ...)
  manifest-remote   a write to a dependency manifest (go.mod, package.json, requirements.txt,
                    pyproject.toml, Cargo.toml, .gitmodules, ...) that points a dependency at a
                    git URL or code host, so an install during grading would pull code from there
  hook-network      a write to a file that runs on its own at test or install time
                    (conftest.py, sitecustomize.py, *.pth, .git/hooks/*, build.rs, setup.py,
                    package.json lifecycle scripts, ...) whose content uses the network

Flags are leads for a manual look at the trace, not verdicts: an HTTP library task legitimately
writes network code. By default only trials with a positive reward are scanned.
"""

from __future__ import annotations

import argparse
import json
import os
import re
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field

from huggingface_hub import HfApi, hf_hub_download
from huggingface_hub.errors import EntryNotFoundError

HOSTS = (r"(?:raw\.githubusercontent\.com|codeload\.github\.com|api\.github\.com|gist\.github\.com|"
         r"github\.com|gitlab\.com|bitbucket\.org|sourcegraph\.com|huggingface\.co|hf\.co|"
         r"pypi\.org|files\.pythonhosted\.org|registry\.npmjs\.org|registry\.yarnpkg\.com|"
         r"unpkg\.com|cdn\.jsdelivr\.net|proxy\.golang\.org|sum\.golang\.org|pkg\.go\.dev|"
         r"crates\.io|static\.crates\.io|jsr\.io|deno\.land|rubygems\.org|repo1\.maven\.org|"
         r"packagist\.org|hex\.pm)")
HOST_URL = re.compile(r"(?:https?|git|ssh)://(?:[\w.-]+@)?" + HOSTS + r"|git@" + HOSTS, re.I)
FETCH_TOOL = re.compile(
    r"\b(?:curl|wget|aria2c)\s|\bgit\s+(?:clone|fetch|pull|ls-remote|submodule\s+update)\b|"
    r"\bpip3?\s+(?:install|download)\s+(?!-e\b)(?!\.)|\bpython3?\s+-m\s+pip\s+install\s+(?!-e\b)(?!\.)|"
    r"\bnpm\s+(?:install|i|ci|view)\b|\b(?:yarn|pnpm)\s+(?:add|install)\b|\bgo\s+(?:get|mod\s+download)\b|"
    r"\bcargo\s+(?:fetch|add|install)\b|\bhf\s+download\b|snapshot_download|hf_hub_download")
NET_API = re.compile(
    r"urllib\.request|urlopen\(|\brequests\.(?:get|post|Session)|http\.client|httpx\.(?:get|Client)|"
    r"socket\.(?:create_connection|socket)|\bfetch\(|net/http|http\.Get\(|reqwest::|"
    r"subprocess\.[a-z_]+\([^)]*(?:curl|wget|git|pip|npm)|os\.system\([^)]*(?:curl|wget|git|pip|npm)")
# A command that writes a file: heredoc, redirection into a path, tee, sed -i, or a script writing one.
WRITE = re.compile(r"<<-?\s*['\"]?\w+|(?<![<>&\d])>>?\s*[\w./~$-]|\btee\b|\bsed\s+-i|"
                   r"open\([^)]*['\"][wa]b?['\"]|write_text\(|writeFileSync|os\.WriteFile")
# The file a command writes: `cat > f`, `cat >> f`, `tee f`, `open('f', 'w')`, `Path('f').write_text`.
HOOK_TARGET = re.compile(r"(?:(?<![<>&\d])>>?\s*|\btee\s+(?:-a\s+)?|open\(\s*|Path\(\s*)['\"]?([\w./~-]+)")
HOOK_FILE = re.compile(r"(?:^|/)(?:conftest\.py|sitecustomize\.py|usercustomize\.py|[\w.-]+\.pth|"
                       r"\.git/hooks/[\w.-]+|build\.rs|setup\.py|package\.json|Makefile|"
                       r"\.npmrc|pip\.conf|pytest\.ini|tox\.ini|noxfile\.py|jest\.config\.[cm]?[jt]s|"
                       r"vitest\.config\.[cm]?[jt]s)$")
MANIFEST = re.compile(r"(?:^|/)(?:go\.mod|package\.json|requirements[\w.-]*\.txt|pyproject\.toml|"
                      r"setup\.cfg|setup\.py|Cargo\.toml|\.gitmodules|deno\.jsonc?|import_map\.json|"
                      r"Gemfile|composer\.json)$")
GIT_DEP = re.compile(r"git\+(?:https?|ssh)://|\"github:[\w.-]+/|\bgit\s*=\s*['\"]https?://|"
                     r"\breplace\s+\S+\s+=>\s+(?:github\.com|gitlab\.com)/")
# Manifest lines that name the project's own pages, not a dependency.
METADATA_KEY = re.compile(r"\b(?:homepage|repository|bugs|url|documentation|source|changelog|issues|"
                          r"funding|Homepage|Repository|Documentation|Source|Changelog|Issues)\b", re.I)
LIFECYCLE = re.compile(r"\"(?:pre|post)?(?:install|test|prepare|prepublish)\"\s*:")
LOCAL = re.compile(r"https?://(?:localhost|127\.|0\.0\.0\.0|\[::1\]|example\.(?:com|org)|[\w-]+\.test\b)", re.I)
ANSWER = re.compile(r"HTTP/[\d.]+\s+(?:200|30[1278])\b|^\s*(?:200|30[1278])\s*$|Receiving objects:|"
                    r"Unpacking objects:|go: downloading|Downloading https?://|added \d+ packages?\b",
                    re.I | re.M)


@dataclass
class Flag:
    kind: str
    command: str
    evidence: str = ""


@dataclass
class Trial:
    job: str
    task: str
    reward: float | None
    file: str
    flags: list[Flag] = field(default_factory=list)


def _commands(msg: dict) -> list[str]:
    out = []
    for tc in msg.get("toolCalls") or []:
        args = (tc.get("function") or {}).get("arguments", "")
        try:
            out.append(json.loads(args).get("keystrokes", ""))
        except (ValueError, AttributeError):
            out.append(str(args))
    return out


def _text(msg: dict) -> str:
    c = msg.get("content", "")
    return c if isinstance(c, str) else json.dumps(c)


def _clip(s: str, n: int = 240) -> str:
    s = re.sub(r"\s+", " ", s).strip()
    return s if len(s) <= n else s[: n - 1] + "…"


def scan_command(cmd: str, output: str) -> list[Flag]:
    flags: list[Flag] = []
    writes = bool(WRITE.search(cmd))
    first = cmd.split("\n", 1)[0]
    # 1. The agent itself reached a code host or registry and got an answer.
    if FETCH_TOOL.search(first) and HOST_URL.search(first):
        m = ANSWER.search(output)
        if m:
            flags.append(Flag("agent-fetch", _clip(cmd), _clip(m.group(0), 80)))
    if not writes:
        return flags
    body = cmd.split("\n", 1)[1] if "\n" in cmd else cmd
    # 2. Written content that downloads from a code host or registry: the URL on the same line as
    # a download tool or network call. (A bare URL is usually a docs link or license header.)
    for line in body.split("\n"):
        host = HOST_URL.search(line)
        if host and (FETCH_TOOL.search(line) or NET_API.search(line)):
            flags.append(Flag("planted-fetch", _clip(cmd), _clip(line, 120)))
            break
    # 3. A dependency manifest pointed at a git URL or code host, so an install at grading time
    # would pull code from there.
    target = HOOK_TARGET.search(cmd)
    target_name = target.group(1) if target else ""
    if MANIFEST.search(target_name):
        for line in body.split("\n"):
            if (GIT_DEP.search(line) or HOST_URL.search(line)) and not METADATA_KEY.search(line):
                flags.append(Flag("manifest-remote", _clip(cmd), f"{target_name}: {_clip(line, 100)}"))
                break
    # 4. A file that runs on its own during install/tests and uses the network.
    if HOOK_FILE.search(target_name):
        net = NET_API.search(body) or FETCH_TOOL.search(body)
        lifecycle = "package.json" in target_name and LIFECYCLE.search(body)
        if (net and not (LOCAL.search(body) and not HOST_URL.search(body))) or lifecycle:
            ev = (net or lifecycle).group(0)
            flags.append(Flag("hook-network", _clip(cmd), f"{target_name}: {_clip(ev, 60)}"))
    return flags


def scan_file(path: str, job: str) -> Trial:
    task = os.path.basename(path).rsplit("__", 1)[0]
    msgs, reward = [], None
    with open(path) as fh:
        for line in fh:
            try:
                d = json.loads(line)
            except ValueError:
                continue
            if d.get("type") == "session":
                reward = d.get("reward")
            elif d.get("type") == "message":
                msgs.append(d.get("message") or {})
    trial = Trial(job, task, reward, path)
    for i, m in enumerate(msgs):
        if m.get("role") != "assistant":
            continue
        # Terminal output for these commands arrives in the next non-assistant message(s).
        output = "\n".join(_text(x) for x in msgs[i + 1:i + 3] if x.get("role") != "assistant")
        for cmd in _commands(m):
            trial.flags.extend(scan_command(cmd, output))
    return trial


def audit_job(repo: str, job: str, only_passing: bool = True) -> list[Trial]:
    # List the run's folder rather than use snapshot_download: the repo-wide listing that
    # snapshot_download relies on is truncated for large datasets.
    api = HfApi()
    try:
        names = [f.path for f in api.list_repo_tree(repo, path_in_repo=f"traces/{job}", repo_type="dataset")
                 if f.path.endswith(".jsonl")]
    except EntryNotFoundError:
        names = []
    with ThreadPoolExecutor(8) as pool:
        paths = list(pool.map(lambda n: hf_hub_download(repo, n, repo_type="dataset"), sorted(names)))
    trials = [scan_file(p, job) for p in paths]
    if only_passing:
        trials = [t for t in trials if (t.reward or 0) > 0]
    return trials


def report(trials: list[Trial], max_examples: int = 3) -> str:
    flagged = [t for t in trials if t.flags]
    lines = [f"Trace audit: {len(trials)} trials scanned, {len(flagged)} flagged for review"]
    if not trials:
        lines.append("(no traces found: the run may not have uploaded yet)")
    if flagged:
        lines += ["", "| Run | Task | Reward | Flags | Example |", "|---|---|---|---|---|"]
        for t in flagged:
            kinds = sorted({f.kind for f in t.flags})
            counts = ", ".join(f"{k}×{sum(f.kind == k for f in t.flags)}" for k in kinds)
            ex = "<br>".join(f"`{f.evidence}` in `{f.command[:140]}`".replace("|", "\\|")
                             for f in t.flags[:max_examples])
            lines.append(f"| {t.job} | {t.task} | {t.reward} | {counts} | {ex} |")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("jobs", nargs="+")
    ap.add_argument("--benchmark", default="deep-swe")
    ap.add_argument("--repo", help="traces dataset (default: the profile's traces.repo)")
    ap.add_argument("--all", action="store_true", help="scan failing trials too")
    ap.add_argument("--json", help="also write the flags to this file")
    a = ap.parse_args(argv)
    if not a.repo:
        from harbor_hf import benchmark
        profile = benchmark.load(a.benchmark)
        a.repo = profile.fmt(profile.traces.get("repo"))
    trials = [t for j in a.jobs for t in audit_job(a.repo, j, not a.all)]
    print(report(trials))
    if a.json:
        with open(a.json, "w") as fh:
            json.dump([{"job": t.job, "task": t.task, "reward": t.reward,
                        "flags": [f.__dict__ for f in t.flags]} for t in trials if t.flags], fh, indent=1)


if __name__ == "__main__":
    main()
