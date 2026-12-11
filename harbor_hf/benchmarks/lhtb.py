"""LHTB preparation: LHTB's continue-until-timeout harness, and a URL filter for its own sources.

1. LHTB's drop-in for Harbor 0.20.0 (harbor/trial/single_step.py, pinned by commit and sha256)
   replaces Harbor's trial loop: after the agent stops, an interim verifier runs and, unless it
   passes, the agent is resumed with a binary rejection until the time budget ends. Two patches:
   hf-jobs joins the providers whose /logs/verifier is scrubbed between phases (it has no bind
   mounts, like daytona/e2b), and the provider type falls back to the environment's own type().
   The drop-in replaces a file in the installed harbor package, so this has to run in the same
   Python environment as `harbor run` (the HF Job, where harbor is installed system-wide).
2. On allow_internet tasks, agents were seen downloading the benchmark's hidden tests and
   solutions (docs/LHTB_contamination_report.md). Unless LHTB_URL_FILTER=0 or HF_JOBS_URL_DENYLIST
   is already set (set it to "" for unfiltered internet, as in the official runs), the backend
   refuses the benchmark's sites, code-search engines, GitHub mirrors and fetch proxies, and URLs
   on code hosts that mention the benchmark, its repo/owner ids or a (distinctive) task name.
3. Unless LHTB_TASK_IMAGES=dockerhub, sandboxes start from the public HF container mirror of the
   task images (cr.hf.co/huggingface/lhtb-task-images-public, same digests: ~2x faster starts, no
   Docker Hub pull limits, 32 parallel starts), and the 3 separate verifiers from prebuilt images of
   their tests/Dockerfile steps before `COPY . /tests/` (no test files; harbor_hf/dockerfile.py).
"""

from __future__ import annotations

import hashlib
import importlib.metadata
import os
import subprocess
import sys
import urllib.request
from pathlib import Path

LHTB_COMMIT = "679cd5ba069395410416fe569191462ef5125a35"
DROPIN_SHA256 = "59a19a0a8aaaae209b8f6bafed79d43661525f1e1ba15cd3b3a7735c62bf266d"
DROPIN_URL = (f"https://raw.githubusercontent.com/zli12321/LHTB/{LHTB_COMMIT}"
              "/harbor/patches/single_step.py.harbor-0.20.0")
PATCHES = [
    ('_EPHEMERAL_LOG_PROVIDERS = frozenset({"daytona", "e2b"})',
     '_EPHEMERAL_LOG_PROVIDERS = frozenset({"daytona", "e2b", "hf-jobs"})'),
    ('raw_provider = getattr(self.config.environment, "type", "")',
     'raw_provider = getattr(self.config.environment, "type", "") or self.agent_environment.type()'),
]

# Hosts refused outright (".x" = x and its subdomains): the benchmark's sites, code-search engines
# and mirrors of GitHub, generic fetch proxies (an agent got the hidden tests through
# sourcegraph.com's raw endpoint; another fetched pages through r.jina.ai), and GitHub proxies seen
# in Hy4 trajectories (ghfast.top served the hidden tests) and their kin.
DENY_HOSTS = [
    "zli12321.github.io", ".harborframework.com", ".sourcegraph.com", "grep.app", ".searchcode.com",
    ".githack.com", ".statically.io", ".ghproxy.com", ".ghproxy.net", "kkgithub.com", ".fastgit.org",
    ".fastgit.xyz", "gitclone.com", "github.dev", "vscode.dev", ".gitpod.io", ".githubpreview.dev",
    "zhongzhi660.github.io", "r.jina.ai", "s.jina.ai", ".allorigins.win", "corsproxy.io",
    ".translate.goog", "webcache.googleusercontent.com", "archive.ph", "archive.today", "archive.is",
    "12ft.io", "ghfast.top", ".gh-proxy.com", ".ghproxy.cn", ".ghproxy.click", ".ghps.cc",
    ".gitmirror.com", ".kgithub.com", ".ghgo.xyz", ".ghp.ci", ".moeyy.xyz", ".ddlc.top", ".llkk.cc",
    ".99988866.xyz", ".mirror.ghproxy.com", ".fgit.cf", ".gitclone.com", ".hub.fastgit.xyz",
    ".github.do", ".bgithub.xyz", ".ghproxy.homeboyc.cn", ".gh.con.sh",
]
# Intercepted hosts: requests whose URL contains a benchmark marker are refused, the rest pass.
MARKERS = ["zli12321", "zhongzhi660", "lhtb", "long-horizon-terminal", "intelligencelab", "silrlab",
           "harborframework"]
CODE_HOSTS = [
    "github.com", "api.github.com", "raw.githubusercontent.com", "codeload.github.com",
    "objects.githubusercontent.com", "gist.github.com", "gist.githubusercontent.com", "huggingface.co",
    "hf.co", ".hf.co", "hub.docker.com", "registry-1.docker.io", "auth.docker.io", ".jsdelivr.net",
    "gitee.com", "codeberg.org", "gitlab.com", "bitbucket.org", ".archive.org",
]
# On every intercepted host: LHTB's numeric GitHub repo and owner ids (an agent fetched the hidden
# tests via api.github.com/repositories/<id>/git/blobs/..., whose URLs name neither) and GraphQL
# (the query is in the body).
EXTRA = ["*/1292864285", "*/60415163", "api.github.com/graphql"]


def install_dropin() -> None:
    import harbor

    version = importlib.metadata.version("harbor")
    if version != "0.20.0":
        raise SystemExit(f"LHTB's drop-in is for Harbor 0.20.0, found {version}")
    src = urllib.request.urlopen(DROPIN_URL, timeout=120).read()
    if hashlib.sha256(src).hexdigest() != DROPIN_SHA256:
        raise SystemExit("LHTB drop-in checksum mismatch")
    text = src.decode()
    for old, new in PATCHES:
        assert text.count(old) == 1, old
        text = text.replace(old, new)
    trial = Path(harbor.__file__).parent / "trial"
    target = trial / "single_step.py"
    if not (trial / "single_step.py.orig").exists():
        (trial / "single_step.py.orig").write_bytes(target.read_bytes())
    target.write_text(text)
    for pyc in (trial / "__pycache__").glob("single_step.*.pyc"):
        pyc.unlink()
    check = ("import harbor.trial.single_step as m\n"
             "assert hasattr(m, '_AGENT_TREE_SIGNAL_CMD') and 'hf-jobs' in m._EPHEMERAL_LOG_PROVIDERS\n"
             "print('LHTB drop-in active: feedback', m._resolve_verifier_feedback_mode(),"
             " '| checkpoint every', m.CHECKPOINT_INTERVAL_SEC, 's')\n"
             "from harbor_hf.lhtb_agent import LHTBTerminus2; print('agent', LHTBTerminus2.name())")
    subprocess.run([sys.executable, "-c", check], check=True)


def url_denylist(task_ids: list[str]) -> str:
    deny = list(DENY_HOSTS) + [f"{h}/{m}" for h in CODE_HOSTS for m in MARKERS] + EXTRA
    # Copies of the benchmark (forks, mirrors, trajectories) have the task names in their paths;
    # only distinctive ones ("2048" or "sokoban" would match ordinary URLs).
    deny += [f"*/{t}" for t in task_ids if len(t) >= 12]
    return ",".join(deny)


IMAGE_REPO = "cr.hf.co/huggingface/lhtb-task-images-public"


def prepare(task_root: Path, task_ids: list[str], ctx: dict) -> Path:
    if ctx.get("dry_run"):
        print(f"LHTB: dry run, drop-in not installed ({DROPIN_URL})")
    else:
        install_dropin()
    if os.environ.get("LHTB_TASK_IMAGES", "hf") == "hf":
        os.environ.setdefault("HF_JOBS_TASK_IMAGE_TEMPLATE", f"{IMAGE_REPO}:{{task_lower}}")
        os.environ.setdefault("HF_JOBS_PREFIX_IMAGE_TEMPLATE", f"{IMAGE_REPO}:{{task_lower}}-prefix-{{hash}}")
        os.environ.setdefault("HF_JOBS_MAX_PARALLEL_STARTS", "32")
        print(f"LHTB: task images from {IMAGE_REPO}")
    if os.environ.get("LHTB_URL_FILTER", "1") == "1" and "HF_JOBS_URL_DENYLIST" not in os.environ:
        all_ids = sorted(p.parent.name for p in task_root.glob("*/task.toml"))
        os.environ["HF_JOBS_URL_DENYLIST"] = url_denylist(all_ids)
        print(f"LHTB: URL filter on ({os.environ['HF_JOBS_URL_DENYLIST'].count(',') + 1} rules)")
    else:
        print("LHTB: URL filter off")
    return task_root
