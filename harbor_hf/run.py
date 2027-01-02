"""Run a model on a Harbor benchmark with HF Jobs sandboxes and Inference Providers.

    python -m harbor_hf.run --benchmark ple [--tasks a,b] [--model-id org/name --provider p]
        [--agent terminus-2|codex|mini-swe-agent|claude-code|pi|oracle|nop] [--sandbox hf-jobs|modal|e2b|daytona]
        [--n-attempts 3] [--n-concurrent 29] [--max-turns 150]

TASKS takes a comma list, `all`, or `set:NAME[:I/N]` (a profile task set, optionally part I of N).
Every option also reads an env var (TASKS, MODEL_ID, PROVIDER, AGENT, N_ATTEMPTS, N_CONCURRENT,
MAX_TURNS, JOB_NAME, JOBS_DIR, TRACES_REPO, CODEX_VERSION, REASONING_EFFORT, INTERLEAVED_THINKING, AGENT_TIMEOUT,
MODEL_BASE_URL, RESUME_FROM), so
scripts/launch_job.sh can pass them through; defaults come from the benchmark profile
(harbor_hf/benchmarks/<name>.yaml, see harbor_hf/benchmark.py).

Steps: resolve the profile; set the sandbox backend's HF_JOBS_* defaults; check the inference
route; fetch the task dirs at the pinned revision (Hub repo) or from Harbor Hub; run the profile's
prepare hook; write a Harbor job config; run `harbor run -c`; stream traces + results to
TRACES_REPO while it runs and upload the run archive at the end.

Sandboxes: SANDBOX=hf-jobs (default; harbor_hf.hf_jobs) or one of Harbor's own backends,
SANDBOX=modal | e2b | daytona, which build the task images themselves (credentials: MODAL_TOKEN_ID
+ MODAL_TOKEN_SECRET, E2B_API_KEY, DAYTONA_API_KEY). With a Harbor backend, only tasks that backend
can't run at all are left out (PROVIDER_UNSUPPORTED below); the rest run, and a provider's
remaining limits show up as failed trials with their exception.

Self-hosted models: MODEL_BASE_URL (an OpenAI-compatible /v1 endpoint, e.g. llama-server started
by scripts/serve_llama.sh) replaces the router; MODEL_ID is then the served model name, PROVIDER
is only a label, and MODEL_API_KEY (default "none") is sent as the key. terminus-2 only.

Resuming a killed run: RESUME_FROM=<job>[,<job>...] (--resume-from) reads results/<job>.json of
those runs from TRACES_REPO and runs only the selected tasks that don't yet have N_ATTEMPTS
rewards there. Trials that ended without a reward (infra errors, the kill itself) count as not
done. A task with some but not all of its attempts is run again for all N_ATTEMPTS. Score with
`harbor_hf.scoring <job> ... <this job>`: the last run listed wins for each task.

Harnesses:
  terminus-2  runs in the Harbor process and calls the router through LiteLLM.
  codex       runs inside the sandbox (as on the PLE leaderboard); it is preinstalled during
              sandbox setup and reaches the model only through a loopback relay that holds the
              token (harbor_hf/hf_jobs.py, harbor_hf/relay.py).
  mini-swe-agent  Artificial Analysis's Terminal-Bench harness; like codex, preinstalled during
              sandbox setup (MSWEA_VERSION) and reaches the model through the relay.
              REASONING_EFFORT is sent as the chat request's reasoning_effort;
              MAX_TURNS sets its step limit (profile default: 500, as on Artificial Analysis).
  claude-code Harbor's Claude Code agent (`claude -p`, bypassPermissions), preinstalled during
              sandbox setup as the native binary (CC_VERSION; not CLAUDE_CODE_VERSION, which
              a host running Claude Code sets itself). It speaks the Anthropic
              Messages API, which the HF router serves natively; the relay passes /v1/messages
              through with the token. CC_MAX_OUTPUT_TOKENS (default 64000; Claude Code
              caps unknown models at 128k) and CC_AUTO_COMPACT_WINDOW (default 200000:
              it would otherwise assume a 1M context for non-Claude models) set its limits.
  pi          Pi (pi.dev), preinstalled during sandbox setup on a private Node (PI_VERSION),
              reaching the relay as a custom Chat Completions provider. It compacts the
              conversation itself near PI_CONTEXT_WINDOW (default 262144; PI_RESERVE_TOKENS,
              PI_KEEP_RECENT_TOKENS). The task's MCP servers go to Pi's built-in MCP (Pi >= 1.0) with
              PI_MCP_EXPOSURE (default direct: declared like built-in tools, as codex gets them);
              PI_IMAGES=1 declares image input. A run that ends on an empty
              assistant turn (reasoning only) is continued with a nudge, up to PI_EMPTY_NUDGES (3) times, and one
              that ends on a reply llama-server cannot parse up to PI_UNPARSED_RETRIES (5) times. REASONING_EFFORT maps to --thinking (default: none sent;
              a value beyond xhigh, e.g. DeepSeek's max, is sent as is). No step limit. A single bash tool
              call is stopped after PI_BASH_TIMEOUT_S (default 1800 s, 0 = off; from 2026-12-27): Pi kills
              its process group and the agent gets "Command timed out" with the output tail.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import signal
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

from harbor_hf import benchmark, frontier
from harbor_hf.task_ids import TaskIds

ROUTER = "https://router.huggingface.co/v1"
RELAY_BASE_URL = "http://127.0.0.1:18444/v1"
SANDBOXES = ["hf-jobs", "modal", "e2b", "daytona"]
# What Harbor 0.20.0's own backends can't run at all (per trial they would only fail at once).
# Modal and Daytona run docker-compose tasks with Docker-in-Docker and allocate GPUs.
PROVIDER_UNSUPPORTED = {
    "e2b": {"compose": "docker-compose task (Harbor's E2B backend has no compose support)",
            "gpu": "needs a GPU (E2B has none)"},
}
PROVIDER_CREDENTIALS = {"modal": ["MODAL_TOKEN_ID", "MODAL_TOKEN_SECRET"], "e2b": ["E2B_API_KEY"],
                        "daytona": ["DAYTONA_API_KEY"]}


def _env(name: str, default=None):
    v = os.environ.get(name)
    return v if v not in (None, "") else default


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--benchmark", default=_env("BENCHMARK"), help=f"one of {benchmark.available()} or a YAML path")
    ap.add_argument("--tasks", default=_env("TASKS"))
    ap.add_argument("--model-id", default=_env("MODEL_ID"))
    ap.add_argument("--provider", default=_env("PROVIDER"))
    ap.add_argument("--model-base-url", default=_env("MODEL_BASE_URL"),
                    help="OpenAI-compatible endpoint to use instead of the HF router (terminus-2 only)")
    ap.add_argument("--agent", default=_env("AGENT", "terminus-2"), choices=["terminus-2", "codex", "mini-swe-agent", "claude-code", "pi", "oracle", "nop"],
                    help="oracle runs each task's reference solution (solution/solve.sh) and nop changes "
                         "nothing: no model; they check which tasks the backend grades correctly")
    ap.add_argument("--sandbox", default=_env("SANDBOX", "hf-jobs"), choices=SANDBOXES,
                    help="sandbox backend (default hf-jobs)")
    ap.add_argument("--n-attempts", type=int, default=_env("N_ATTEMPTS"))
    ap.add_argument("--n-concurrent", type=int, default=_env("N_CONCURRENT"))
    ap.add_argument("--max-turns", type=int, default=_env("MAX_TURNS"))
    ap.add_argument("--agent-timeout", type=float, default=_env("AGENT_TIMEOUT"),
                    help="override the tasks' agent timeout (seconds)")
    ap.add_argument("--job-name", default=_env("JOB_NAME"))
    ap.add_argument("--jobs-dir", default=_env("JOBS_DIR", "jobs"))
    ap.add_argument("--traces-repo", default=_env("TRACES_REPO"))
    ap.add_argument("--no-traces", action="store_true", help="do not upload traces")
    ap.add_argument("--resume-from", default=_env("RESUME_FROM"),
                    help="comma-separated earlier runs (job names) of the same model in TRACES_REPO; "
                         "only tasks without N_ATTEMPTS rewards in them are run")
    ap.add_argument("--dry-run", action="store_true", help="prepare tasks and print the config only")
    ap.add_argument("--skip-unsupported", action="store_true", default=bool(_env("SKIP_UNSUPPORTED")),
                    help="drop tasks the backend can't run yet (compose, GPU, multi-stage without a "
                         "prebuilt image) instead of refusing to start")
    a = ap.parse_args(argv)
    if not a.benchmark:
        ap.error("--benchmark (or BENCHMARK) is required")
    return a


# ---------------------------------------------------------------------------- pieces

def set_profile_env(profile: benchmark.Profile) -> None:
    """The profile's `sandbox` (HF_JOBS_*) and `env` defaults; variables already set win."""
    os.environ.setdefault("HF_JOBS_NAMESPACE", _env("HF_BILL_TO", ""))
    for k, v in {**(profile.sandbox or {}), **(profile.env or {})}.items():
        v = profile.fmt(v)
        if _env(k) is None and v not in (None, ""):
            os.environ[k] = str(v)


def router_preflight(model: str, base_url: str | None = None) -> None:
    """One tiny chat completion through the router (or MODEL_BASE_URL) before any sandbox starts."""
    key = _env("MODEL_API_KEY", "none") if base_url else os.environ["HF_TOKEN"]
    headers = {"Authorization": f"Bearer {key}", "Content-Type": "application/json"}
    if _env("HF_BILL_TO") and not base_url:
        headers["X-HF-Bill-To"] = os.environ["HF_BILL_TO"]
    req = urllib.request.Request(
        f"{(base_url or ROUTER).rstrip('/')}/chat/completions", headers=headers,
        data=json.dumps({"model": model, "max_tokens": 5,
                         "messages": [{"role": "user", "content": "ok"}]}).encode(),
    )
    # A local llama-server's first request after loading can take minutes (CUDA graph
    # warm-up; seen on Inkling-2-Mini's UD-Q2_K_XL and UD-IQ1_S), so wait longer for one.
    for attempt in range(6):  # transient 429/5xx from the provider: back off and retry
        try:
            body = json.load(urllib.request.urlopen(req, timeout=900 if base_url else 120))
            break
        except urllib.error.HTTPError as e:
            if e.code not in (429, 500, 502, 503, 504) or attempt == 5:
                raise SystemExit(f"Router call failed for {model}: HTTP {e.code}: {str(e)[:300]}")
            print(f"Router preflight: HTTP {e.code}, retrying in {30 * (attempt + 1)} s")
            time.sleep(30 * (attempt + 1))
        except Exception as e:  # noqa: BLE001
            raise SystemExit(f"Router call failed for {model}: {type(e).__name__}: {str(e)[:300]}")
    if "choices" not in body:
        raise SystemExit(f"Router call failed for {model}: {str(body)[:300]}")


def _flatten(root: Path, flat: Path) -> Path:
    """Tasks nested in category folders (tasks/<domain>/<field>/<task>/) -> flat/<task> symlinks."""
    if flat.exists():
        shutil.rmtree(flat)
    flat.mkdir(parents=True)
    for toml in sorted(root.rglob("task.toml")):
        link = flat / toml.parent.name
        if link.exists():
            raise SystemExit(f"Duplicate task name {toml.parent.name!r} under {root}")
        link.symlink_to(toml.parent.resolve(), target_is_directory=True)
    return flat


def resolve_task_names(tasks: list[str], ids: list[str], benchmark_name: str) -> list[str]:
    """The task ids that the names in `tasks` select.

    A name is a task id, or a unique prefix of one: Harbor names trial dirs `<task[:32]>__<id>`, so FIX_TASKS
    lists built from trial names or results/<job>.json keys can hold truncated names
    (e.g. "kombu-virtual-queue-dead-letteri"). An exact id wins over a longer id it is a prefix of. A name that
    matches no id, or several, stops the run.
    """
    known = TaskIds(ids)
    out, missing, ambiguous = [], [], {}
    for name in tasks:
        m = known.matches(name)
        if not m:
            missing.append(name)
        elif len(set(m)) > 1:
            ambiguous[name] = sorted(set(m))
        else:
            if m[0] != name:
                print(f"Task name {name!r} resolved to {m[0]!r}")
            out.append(m[0])
    if missing:
        raise SystemExit(f"Tasks not found in {benchmark_name}: {sorted(missing)}")
    if ambiguous:
        raise SystemExit(f"Task names matching several tasks in {benchmark_name}: {ambiguous}")
    return out


def fetch_tasks(profile: benchmark.Profile, tasks: list[str] | None, dest: Path) -> tuple[Path, list[str]]:
    """Materialise the task dirs locally; returns (task_root, task ids)."""
    st = profile.source_type
    if st == "hf":
        from huggingface_hub import snapshot_download

        tdir = profile.source.get("tasks_dir", "tasks").strip("/")
        nested = bool(profile.source.get("nested"))
        # fnmatch's * also matches "/", so "<tdir>/*/<task>/*" finds a task at any depth.
        sub = "*/" if nested else ""
        # "<task>*": a name Harbor truncated in a trial dir (see resolve_task_names) still finds its task.
        patterns = [f"{tdir}/{sub}{t}*/**" for t in tasks] if tasks else [f"{tdir}/**"]
        snapshot_download(profile.fmt(profile.source["repo"]), repo_type=profile.source.get("repo_type", "dataset"),
                          revision=profile.revision, local_dir=dest, allow_patterns=patterns)
        root = dest / tdir
        if nested:
            root = _flatten(root, dest / "_flat")
    elif st == "harbor_hub":
        subprocess.run(["harbor", "download", profile.fmt(profile.source["dataset"]), "-o", str(dest)],
                       check=True, stdout=subprocess.DEVNULL)
        root = next(dest.rglob("task.toml")).parent.parent
    elif st == "local":
        root = Path(profile.fmt(profile.source["path"]))
    else:
        raise SystemExit(f"Unknown source type {st!r}")
    ids = sorted(p.parent.name for p in root.glob("*/task.toml"))
    if tasks:
        wanted = set(resolve_task_names(tasks, ids, profile.name))
        ids = [t for t in ids if t in wanted]
    print(f"Tasks: {len(ids)} in {root}")
    return root, ids


def _compose_services(env_dir: Path) -> int:
    import yaml

    for name in ("docker-compose.yaml", "docker-compose.yml", "compose.yaml"):
        if (env_dir / name).exists():
            return len((yaml.safe_load((env_dir / name).read_text()) or {}).get("services") or {})
    return 0


def unsupported(root: Path, ids: list[str]) -> dict[str, str]:
    """Tasks the HF Jobs backend can't run faithfully yet, with the reasons (harbor_hf.compat).

    Two of compat's findings don't block a run here: a compose file with at most one service
    (no sidecars; PLE's world tasks ship one for local use), and Dockerfile replay limits when the
    agent environment starts from a prebuilt image (HF_JOBS_IMAGE_TEMPLATE or the task's
    docker_image), or a separate verifier environment from HF_JOBS_IMAGE_TEMPLATE ({env} = tests,
    {kind} = verifier), instead of replaying the Dockerfile.
    """
    import tomllib

    from harbor_hf import compat

    out: dict[str, str] = {}
    have_template = bool(_env("HF_JOBS_IMAGE_TEMPLATE"))
    for t in ids:
        task = root / t
        prebuilt = have_template or bool(tomllib.loads((task / "task.toml").read_text())
                                         .get("environment", {}).get("docker_image"))
        problems = compat.task_problems(task)
        keep = []
        for p in problems:
            env_dir = task / ("tests" if p.startswith("verifier env") else "environment")
            if "docker-compose" in p and _compose_services(env_dir) <= 1:
                continue
            # A separate verifier image can come from the template too ({env} = tests).
            if (((p.startswith("agent env: ") and prebuilt)
                    or (p.startswith("verifier env: ") and have_template))
                    and not any(k in p for k in ("docker-compose", "GPU", "no flavor"))):
                continue
            keep.append(p)
        if keep:
            out[t] = "; ".join(dict.fromkeys(keep))
    return out


def provider_unsupported(sandbox: str, root: Path, ids: list[str]) -> dict[str, str]:
    """Tasks a Harbor backend (modal, e2b, daytona) can't run at all, with the reason."""
    import tomllib

    rules = PROVIDER_UNSUPPORTED.get(sandbox, {})
    out: dict[str, str] = {}
    for t in ids:
        env = tomllib.loads((root / t / "task.toml").read_text()).get("environment", {})
        why = []
        if "compose" in rules and _compose_services(root / t / "environment") > 1:
            why.append(rules["compose"])
        if "gpu" in rules and int(env.get("gpus") or 0) > 0:
            why.append(rules["gpu"])
        if why:
            out[t] = "; ".join(why)
    return out


def environment_config(sandbox: str, sandbox_lifetime: int | None = None) -> dict:
    if sandbox == "hf-jobs":
        return {"import_path": "harbor_hf.hf_jobs:HFJobsEnvironment", "force_build": False, "delete": True}
    missing = [v for v in PROVIDER_CREDENTIALS[sandbox] if not _env(v)]
    if missing:
        raise SystemExit(f"SANDBOX={sandbox} needs {', '.join(missing)}")
    if sandbox == "modal":
        # New workspaces default to builder 2023.12, which modal>=1.7 refuses (ConflictError).
        os.environ.setdefault("MODAL_IMAGE_BUILDER_VERSION", "2025.06")
    if sandbox == "modal":  # decodes command output leniently (harbor_hf/providers.py)
        # Backstops for sandboxes nobody stops (e.g. the orchestrator was killed): a hard lifetime
        # and termination after 30 min without any exec. Modal's default lifetime is 24 h, which let
        # a cancelled run's sandboxes bill for hours (2026-12-07).
        return {"import_path": "harbor_hf.providers:ModalEnvironment", "force_build": False, "delete": True,
                "kwargs": {"sandbox_timeout_secs": int(_env("MODAL_SANDBOX_TIMEOUT_SEC", sandbox_lifetime or 6 * 3600)),
                           "sandbox_idle_timeout_secs": int(_env("MODAL_SANDBOX_IDLE_TIMEOUT_SEC", 1800))}}
    if sandbox == "e2b":  # caps the sandbox lifetime at E2B_SANDBOX_TIMEOUT_SEC (harbor_hf/providers.py)
        return {"import_path": "harbor_hf.providers:E2BEnvironment", "force_build": False, "delete": True}
    return {"type": sandbox, "force_build": False, "delete": True}


def load_results(repo: str, job: str) -> dict | None:
    """results/<job>.json from the traces dataset, or None if the run never finished a trial."""
    from huggingface_hub import hf_hub_download
    from huggingface_hub.errors import EntryNotFoundError

    try:
        path = hf_hub_download(repo, f"results/{job}.json", repo_type="dataset", force_download=True)
    except EntryNotFoundError:
        return None
    return json.loads(Path(path).read_text())


def rewards_by_task(results: list[dict], ids: list[str]) -> dict[str, int]:
    """Number of rewards per task id across earlier runs' results/<job>.json summaries.

    Result keys are matched to task ids by prefix (Harbor truncates long trial names, as in
    harbor_hf.scoring). Keys of tasks outside the selection (TASKS) are ignored; a key that
    matches several ids is skipped with a warning, so those tasks run again rather than being
    wrongly counted as done.
    """
    tasks = TaskIds(ids)
    counts = dict.fromkeys(ids, 0)
    for res in results:
        for key, v in (res.get("tasks") or {}).items():
            m = tasks.matches(key)
            if len(m) > 1:
                print(f"RESUME warning: result key {key!r} in {res.get('job')} matches "
                      f"{len(m)} tasks ({', '.join(m)}); not counted")
            if len(m) != 1:
                continue
            counts[m[0]] += sum(1 for r in v.get("rewards") or [] if r is not None)
    return counts


def resume_remaining(repo: str | None, jobs: list[str], ids: list[str], n_attempts: int,
                     model_id: str) -> list[str]:
    """The selected tasks that the earlier runs `jobs` did not finish with n_attempts rewards."""
    if not repo:
        raise SystemExit("RESUME_FROM needs the traces repo the earlier runs uploaded to")
    slug = model_id.replace("/", "-").replace(":", "-")
    results = []
    for job in jobs:
        if slug not in job:
            print(f"RESUME warning: {job} does not name {model_id}; is it a run of the same model?")
        res = load_results(repo, job)
        if res is None:
            print(f"RESUME {job}: no results/{job}.json in {repo} (no trial finished); nothing to skip")
            continue
        results.append(res)
    counts = rewards_by_task(results, ids)
    done = [t for t in ids if counts[t] >= n_attempts]
    partial = [t for t in ids if 0 < counts[t] < n_attempts]
    remaining = [t for t in ids if counts[t] < n_attempts]
    print(f"RESUME from {','.join(jobs)}: {len(done)}/{len(ids)} task(s) done, "
          f"{len(remaining)} to run" + (f" ({len(partial)} partial, rerun for all "
                                         f"{n_attempts} attempts: {','.join(partial)})" if partial else ""))
    return remaining


def _drop_unset(d):
    """Agent kwargs whose value expanded to "" or "default" are not sent (provider default)."""
    if isinstance(d, dict):
        return {k: _drop_unset(v) for k, v in d.items() if v not in ("", "default", None)}
    return d


def agent_config(profile: benchmark.Profile, a: argparse.Namespace, model: str) -> dict:
    if a.agent in ("oracle", "nop"):
        cfg = {"name": a.agent}
        timeout = a.agent_timeout or profile.fmt(profile.harbor.get("override_timeout_sec"))
        if timeout:
            cfg["override_timeout_sec"] = float(timeout)
        return cfg
    d = _drop_unset(profile.fmt(profile.agent_defaults(a.agent)))
    bill = None if a.model_base_url else _env("HF_BILL_TO")
    # In-sandbox agents reach the model through the relay: the HF router, or a self-hosted server
    # whose port the job exposes on the jobs domain (MODEL_RELAY_UPSTREAM, set by serve_*.sh).
    relay_host = "router.huggingface.co"
    frontier_api = ""
    if frontier.is_frontier(a.provider) and not a.model_base_url:
        # A frontier API row (harbor_hf/frontier.py): the provider's own host, fixed in code, with its own key; the relay
        # runs on the orchestrator (main() sets it) so that the key never enters a sandbox.
        if a.agent != "pi":
            raise SystemExit(f"PROVIDER={a.provider} (a frontier API) runs with AGENT=pi only")
        relay_host, bill = frontier.PROVIDERS[a.provider]["host"], None
        frontier_api = frontier.PROVIDERS[a.provider]["api"]
    if a.agent in ("codex", "claude-code", "mini-swe-agent", "pi") and a.model_base_url:
        relay_host = _env("MODEL_RELAY_UPSTREAM")
        if not relay_host:
            raise SystemExit(f"{a.agent} runs in the sandbox: a self-hosted model must be exposed "
                             "(launch_job.sh does it; MODEL_RELAY_UPSTREAM=<job>--<port>.hf.jobs)")
        # A plain-http upstream is on the orchestrator's own loopback (an SSH tunnel to a Mac, docs/MLX.md): only a relay
        # on the orchestrator can reach it (harbor_hf/hf_jobs.py HF_JOBS_RELAY_SIDE=orchestrator).
        if relay_host.startswith("http://") and (a.sandbox != "hf-jobs"
                                                 or _env("HF_JOBS_RELAY_SIDE", "sandbox") != "orchestrator"):
            raise SystemExit(f"MODEL_RELAY_UPSTREAM={relay_host} is local to the orchestrator: it needs SANDBOX=hf-jobs "
                             "and HF_JOBS_RELAY_SIDE=orchestrator")
        from harbor_hf.model_auth import relay_token

        try:
            relay_token(relay_host)  # fail now, not in every trial's sandbox
        except RuntimeError as e:
            raise SystemExit(str(e)) from None
    if a.agent == "codex":
        if a.sandbox != "hf-jobs":
            raise SystemExit("AGENT=codex needs SANDBOX=hf-jobs (its model relay is part of that backend)")
        version = _env("CODEX_VERSION", d.get("version", "0.162.1"))
        kwargs = {"version": version, "reasoning_effort": _env("REASONING_EFFORT", d.get("reasoning_effort", "high"))}
        if d.get("web_search"):
            kwargs["web_search"] = d["web_search"]
        os.environ["HF_JOBS_AGENT_PREINSTALL"] = f"codex@{version}"
        os.environ["HF_JOBS_MODEL_RELAY"] = f"{relay_host}|{model}|{bill or ''}"
        # codex talks to the relay inside the sandbox, which adds the real token.
        os.environ["OPENAI_API_KEY"] = "hf-jobs-relay"
        os.environ["OPENAI_BASE_URL"] = RELAY_BASE_URL
        if a.max_turns:
            print("MAX_TURNS is ignored for codex (no turn cap)")
        cfg = {"name": "codex", "model_name": f"openai/{model}", "kwargs": kwargs}
    elif a.agent == "claude-code":
        # Harbor's claude-code agent (`claude -p`, stream-json) inside the sandbox. It speaks the
        # Anthropic Messages API, which the HF router serves natively (/v1/messages, with tool_use
        # and thinking blocks), so the relay only passes requests through with the token.
        version = _env("CC_VERSION", d.get("version", "2.1.341"))
        os.environ["HF_JOBS_AGENT_PREINSTALL"] = f"claude-code@{version}"
        os.environ["HF_JOBS_MODEL_RELAY"] = f"{relay_host}|{model}|{bill or ''}"
        os.environ["ANTHROPIC_API_KEY"] = "hf-jobs-relay"
        os.environ["ANTHROPIC_BASE_URL"] = RELAY_BASE_URL.removesuffix("/v1")
        # Claude Code's own cap for model ids it doesn't know is 128k (default 32k).
        os.environ["CLAUDE_CODE_MAX_OUTPUT_TOKENS"] = str(_env("CC_MAX_OUTPUT_TOKENS",
                                                               d.get("max_output_tokens", 64000)))
        kwargs = {"version": version}
        max_turns = a.max_turns or d.get("max_turns")
        if max_turns:
            kwargs["max_turns"] = int(max_turns)
        # For a model id it doesn't know, Claude Code assumes a 1M-token context and would only
        # auto-compact near it; compact at the window the model is meant to be run with instead.
        window = str(_env("CC_AUTO_COMPACT_WINDOW", d.get("auto_compact_window", 200000)))
        env = {"CLAUDE_CODE_AUTO_COMPACT_WINDOW": window, "CLAUDE_CODE_MAX_CONTEXT_TOKENS": window,
               "DISABLE_TELEMETRY": "1", "DISABLE_ERROR_REPORTING": "1", "DISABLE_AUTOUPDATER": "1"}
        cfg = {"name": "claude-code", "model_name": model, "kwargs": kwargs, "env": env}
    elif a.agent == "mini-swe-agent":
        version = _env("MSWEA_VERSION", d.get("version", "2.4.6"))
        # Chat Completions (mini-swe-agent's default model class) through the relay's pass-through,
        # with the effort as a request field: Harbor's own reasoning_effort switches openai/ models
        # to a non-streaming Responses call, which the relay (streaming only) does not serve.
        config = {}
        effort = _env("REASONING_EFFORT", d.get("reasoning_effort", ""))
        if effort and effort != "default":
            config["model"] = {"model_kwargs": {"reasoning_effort": effort}}
        step_limit = a.max_turns or d.get("max_turns")
        if step_limit:
            config["agent"] = {"step_limit": int(step_limit)}
        kwargs = {"version": version, **({"config": config} if config else {})}
        os.environ["HF_JOBS_AGENT_PREINSTALL"] = f"mini-swe-agent@{version}"
        os.environ["HF_JOBS_MODEL_RELAY"] = f"{relay_host}|{model}|{bill or ''}"
        os.environ["OPENAI_API_KEY"] = "hf-jobs-relay"
        os.environ["OPENAI_BASE_URL"] = RELAY_BASE_URL
        cfg = {"import_path": "harbor_hf.mswea_agent:PreinstalledMiniSweAgent",
               "model_name": f"openai/{model}", "kwargs": kwargs}
    elif a.agent == "pi":
        version = _env("PI_VERSION", d.get("version", "1.10.0"))
        if a.max_turns:
            print("MAX_TURNS is ignored for pi (no step limit)")
        kwargs = {"version": version, "model_id": model, "base_url": RELAY_BASE_URL,
                  "effort": _env("REASONING_EFFORT", d.get("reasoning_effort", "")),
                  "context_window": int(_env("PI_CONTEXT_WINDOW", d.get("context_window", 262144))),
                  "max_tokens": int(_env("PI_MAX_TOKENS", d.get("max_tokens", 32768))),
                  "reserve_tokens": int(_env("PI_RESERVE_TOKENS", d.get("reserve_tokens", 16384))),
                  "keep_recent_tokens": int(_env("PI_KEEP_RECENT_TOKENS", d.get("keep_recent_tokens", 20000))),
                  "mcp_exposure": _env("PI_MCP_EXPOSURE", d.get("mcp_exposure", "direct")),
                  "images": _env("PI_IMAGES", "") == "1",
                  "empty_nudges": int(_env("PI_EMPTY_NUDGES", d.get("empty_nudges", 3))),
                  "unparsed_retries": int(_env("PI_UNPARSED_RETRIES", d.get("unparsed_retries", 5))),
                  "bash_timeout_s": int(float(_env("PI_BASH_TIMEOUT_S", d.get("bash_timeout_s", 1800))))}
        if frontier_api:
            kwargs["api"] = frontier_api
            if not _env("PI_MAX_TOKENS"):
                kwargs["max_tokens"] = frontier.MAX_OUTPUT[a.provider]
        os.environ["HF_JOBS_AGENT_PREINSTALL"] = f"pi@{version}"
        os.environ["HF_JOBS_MODEL_RELAY"] = f"{relay_host}|{model}|{bill or ''}"
        os.environ["OPENAI_API_KEY"] = "hf-jobs-relay"
        cfg = {"import_path": "harbor_hf.pi_agent:PreinstalledPi", "model_name": f"hfrelay/{model}",
               "kwargs": kwargs, "env": {"OPENAI_API_KEY": "hf-jobs-relay"}}
    else:
        kwargs = {"api_base": a.model_base_url or ROUTER, **{k: v for k, v in d.items() if k not in ("import_path", "max_turns")}}
        if isinstance(kwargs.get("interleaved_thinking"), str):
            kwargs["interleaved_thinking"] = kwargs["interleaved_thinking"].strip().lower() in ("1", "true", "yes")
        if bill:
            kwargs.setdefault("llm_kwargs", {}).setdefault("extra_headers", {})["X-HF-Bill-To"] = bill
        max_turns = a.max_turns or d.get("max_turns")
        if max_turns:
            kwargs["max_turns"] = int(max_turns)
        if a.model_base_url and "model_info" not in kwargs:
            # LiteLLM knows no context window for a self-served model name: summarize before
            # llama-server's per-slot context (LLAMA_CTX, default 262144) overflows, as deep-swe does.
            kwargs["model_info"] = {"max_input_tokens": int(_env("MAX_INPUT_TOKENS", 196608)),
                                    "max_output_tokens": int(_env("MAX_TOKENS", 32768)),
                                    "input_cost_per_token": 0, "output_cost_per_token": 0}
        # terminus-2 calls the router (or MODEL_BASE_URL) from the Harbor process through LiteLLM.
        os.environ["OPENAI_API_KEY"] = (_env("MODEL_API_KEY", "none") if a.model_base_url
                                        else os.environ["HF_TOKEN"])
        cfg = {"model_name": f"openai/{model}", "kwargs": kwargs}
        if d.get("import_path"):
            cfg["import_path"] = d["import_path"]
        else:
            cfg["name"] = "terminus-2"
    timeout = a.agent_timeout or profile.fmt(profile.harbor.get("override_timeout_sec"))
    if timeout:
        cfg["override_timeout_sec"] = float(timeout)
    return cfg


def job_name(profile: benchmark.Profile, a: argparse.Namespace, model_id: str) -> str:
    if a.job_name:
        return a.job_name
    prefix = profile.fmt(profile.traces.get("job_prefix", profile.name))
    if a.agent in ("oracle", "nop"):
        return f"{prefix}-{a.agent}-{time.strftime('%Y%m%d-%H%M%S', time.gmtime())}-{os.urandom(3).hex()}"
    tag = "" if a.agent == "terminus-2" else f"-{a.agent}"
    if a.sandbox != "hf-jobs":
        tag += f"-{a.sandbox}"
    # The random suffix keeps two runs launched in the same second from sharing a name
    # (and colliding on runs/<job>.tar.gz in the traces repo).
    return (f"{prefix}-{model_id.replace('/', '-').replace(':', '-')}{tag}-"
            f"{time.strftime('%Y%m%d-%H%M%S', time.gmtime())}-{os.urandom(3).hex()}")


def modal_sandbox_lifetime(root: Path, ids: list[str], agent_timeout: float | None) -> int:
    """Longest a trial's sandbox can legitimately live: build + agent + verifier timeouts of the
    slowest task, plus an hour. Modal's default is 24 h, which let a cancelled run's sandboxes run
    on for hours (harbor_hf/modal_cleanup.py)."""
    import tomllib

    longest = 0.0
    for t in ids:
        try:
            cfg = tomllib.loads((root / t / "task.toml").read_text())
        except (OSError, tomllib.TOMLDecodeError):
            continue
        agent = agent_timeout or float(cfg.get("agent", {}).get("timeout_sec", 3600))
        longest = max(longest, agent + float(cfg.get("verifier", {}).get("timeout_sec", 600))
                      + float(cfg.get("environment", {}).get("build_timeout_sec", 600)))
    return int(min(24 * 3600, (longest or 6 * 3600) + 3600))


def run_harbor(config_path: Path) -> int:
    harbor = ["harbor"] if shutil.which("harbor") else [
        "uvx", "--from", "harbor==0.20.0", "--with", "huggingface_hub==2.4.0", "harbor"]
    # --yes: non-interactive, confirm tasks reading host env vars (e.g. PLE's JUDGE_*).
    return subprocess.run([*harbor, "run", "-c", str(config_path), "--yes"]).returncode


# Final sync (remaining trials + summary), then the run archive, retried for FINAL_UPLOAD_HOURS (default 6) past Hub 429s
# (a job ending in ERROR here is relaunched from scratch by the queue), then parked in the private fallback dataset
# (`python -m harbor_hf.upload_fallback push` later); the job still ends successfully.
FINAL_UPLOAD_PAUSE = 600.0  # seconds between rounds


def final_upload(job_dir: Path, traces_repo: str, *, run=subprocess.run, sleep=time.sleep, clock=time.monotonic,
                 defer=None, hours: float | None = None) -> bool:
    """True once the traces dataset has the run, or once its dir is parked in the fallback dataset."""
    if hours is None:
        hours = float(os.environ.get("FINAL_UPLOAD_HOURS") or 6)
    steps = [py("harbor_hf.live", "--job-dir", str(job_dir), "--repo", traces_repo),
             py("harbor_hf.upload", "--job-dir", str(job_dir), "--repo", traces_repo, "--replace-traces")]
    deadline = clock() + hours * 3600
    while steps:
        if run(steps[0]).returncode == 0:
            steps.pop(0)
            continue
        if clock() + FINAL_UPLOAD_PAUSE > deadline:
            break
        print(f"Final upload step failed; retrying in {FINAL_UPLOAD_PAUSE / 60:.0f} min", flush=True)
        sleep(FINAL_UPLOAD_PAUSE)
    if not steps:
        return True
    try:
        if defer is None:
            from harbor_hf.upload_fallback import defer
        where = defer(job_dir, traces_repo)
    except BaseException as e:  # noqa: BLE001 - SystemExit from the privacy check included
        print(f"FINAL UPLOAD FAILED: the fallback upload failed too ({type(e).__name__}: {e})", flush=True)
        return False
    print(f"FINAL UPLOAD DEFERRED {where}", flush=True)
    return True


def py(*args: str) -> list[str]:
    return [sys.executable, "-m", *args]


# ---------------------------------------------------------------------------- main

def main(argv: list[str] | None = None) -> int:
    a = parse_args(argv)
    profile = benchmark.load(a.benchmark)
    if "HF_TOKEN" not in os.environ:
        raise SystemExit("Set HF_TOKEN")
    repo_root = Path(__file__).resolve().parent.parent
    os.environ["PYTHONPATH"] = os.pathsep.join(filter(None, [str(repo_root), os.environ.get("PYTHONPATH")]))

    model_id = a.model_id or profile.default("model_id")
    provider = a.provider or profile.default("provider")
    if a.model_base_url:
        if not a.model_id:
            raise SystemExit("MODEL_BASE_URL needs MODEL_ID (the served model name)")
        model = model_id  # served name; PROVIDER is only a label here
    elif not model_id or not provider:
        raise SystemExit("Set MODEL_ID and PROVIDER (no profile default)")
    elif frontier.is_frontier(provider):
        model = model_id  # the provider's own model id: no ":provider" router suffix
    else:
        model = f"{model_id}:{provider}"
    tasks_arg = a.tasks or profile.default("tasks", "all")
    skip_unsupported = a.skip_unsupported or bool(profile.default("skip_unsupported", False))
    if tasks_arg == "supported":  # scripts/run_terminal_bench.sh's TASKS=supported
        tasks_arg, skip_unsupported = "all", True
    if tasks_arg.startswith("set:"):  # TASKS=set:NAME[:I/N], a profile scoring.task_sets list
        tasks_arg = ",".join(profile.task_set(tasks_arg))
    tasks = None if tasks_arg == "all" else [t for t in tasks_arg.split(",") if t]
    n_attempts = int(a.n_attempts or profile.default("n_attempts", 1))
    n_concurrent = int(a.n_concurrent or profile.default("n_concurrent", 4))
    traces_repo = None if a.no_traces else (a.traces_repo or profile.fmt(profile.traces.get("repo")))
    jobs_dir = Path(a.jobs_dir)
    jobs_dir.mkdir(parents=True, exist_ok=True)

    set_profile_env(profile)
    card = profile.traces.get("card")
    if card:
        os.environ.setdefault("HF_TRACES_CARD", str((repo_root / card).resolve()))
    if traces_repo and profile.traces.get("repo") and traces_repo != profile.fmt(profile.traces["repo"]):
        print(f"Note: traces go to {traces_repo}, not the profile's {profile.fmt(profile.traces['repo'])}")
    print(f"Benchmark: {profile.name} ({profile.title}) source={profile.fmt(profile.source.get('repo') or profile.source.get('dataset'))}"
          f"@{profile.revision}")
    if a.model_base_url:
        print(f"Model: {model} at {a.model_base_url} (not the HF router)")
    if a.agent in ("oracle", "nop"):
        print(f"Agent: {a.agent} (no model calls)")
    if frontier.is_frontier(provider) and not a.model_base_url:
        if a.sandbox != "hf-jobs":
            raise SystemExit(f"PROVIDER={provider} needs SANDBOX=hf-jobs (its relay runs on the orchestrator)")
        # The relay runs on the orchestrator, one per trial, so the provider's key never enters a sandbox; every relay
        # of the job shares the spend ledger and its cap (MAX_USD, required).
        os.environ["HF_JOBS_RELAY_SIDE"] = "orchestrator"
        spend_file = (jobs_dir / "frontier-spend.json").resolve()
        try:
            os.environ.update(frontier.relay_env(provider, _env("REASONING_EFFORT", ""),
                                                 _env("MAX_USD") or _env("HF_RELAY_MAX_USD"), spend_file))
            frontier.api_key(provider)
        except (ValueError, RuntimeError) as e:
            raise SystemExit(str(e)) from None
        print(f"Frontier API: {provider} ({frontier.PROVIDERS[provider]['api']}) model {model}, effort "
              f"{os.environ['HF_RELAY_EFFORT']}, spend cap ${float(os.environ['HF_RELAY_MAX_USD']):.2f} ({spend_file})")
        if not a.dry_run:
            frontier.preflight(provider, model)  # key and model, no tokens (GET /v1/models/<id>)
            frontier.watch_spend(spend_file)
    elif a.agent in ("oracle", "nop"):
        pass
    elif not a.dry_run:
        router_preflight(model, a.model_base_url)
        # Agents that send earlier reasoning back (Pi always, in the field the server streams it in; terminus-2 as
        # reasoning_content with INTERLEAVED_THINKING): does the served template keep it as the official one does?
        interleaved = (_env("INTERLEAVED_THINKING") or "").strip().lower() in ("1", "true", "yes")
        if a.agent == "pi" or (a.agent == "terminus-2" and interleaved):
            from harbor_hf import reasoning_history

            reasoning_history.preflight(provider if a.model_base_url else None, a.model_base_url, model,
                                        field=None if a.agent == "pi" else "reasoning_content")
        # The effort the model receives: REASONING_EFFORT's line in the prompt the running server renders, and a chat
        # request with it accepted (harbor_hf/reasoning_effort.py; policy 2026-12-27: each model at its top level).
        if a.agent in ("pi", "terminus-2"):
            from harbor_hf import reasoning_effort

            reasoning_effort.preflight(provider, a.model_base_url, model, router=ROUTER)

    root, ids = fetch_tasks(profile, tasks, jobs_dir / f"{profile.name}-data")
    bad = unsupported(root, ids) if a.sandbox == "hf-jobs" else provider_unsupported(a.sandbox, root, ids)
    print(f"Sandbox: {a.sandbox}")
    if bad:
        for t, why in bad.items():
            print(f"UNSUPPORTED {t}: {why}")
        if not skip_unsupported:
            raise SystemExit(f"{len(bad)} task(s) need what the {a.sandbox} backend can't do yet; "
                             "pass --skip-unsupported (SKIP_UNSUPPORTED=1) to run the others")
        ids = [t for t in ids if t not in bad]
        tasks = ids
    if a.sandbox == "e2b":
        from harbor_hf.providers import inline_copy_from_tasks

        inline_copy_from_tasks(root, ids)
    resume_jobs = [j for j in (a.resume_from or "").split(",") if j]
    if resume_jobs:
        ids = resume_remaining(traces_repo, resume_jobs, ids, n_attempts, model_id)
        tasks = ids
        if not ids:
            print("RESUME: every selected task is done; nothing to run")
            return 0
    hook = profile.prepare_hook()
    if hook:
        root = hook(root, ids, {"profile": profile, "jobs_dir": jobs_dir, "agent": a.agent,
                                "dry_run": a.dry_run})

    name = job_name(profile, a, model_id)
    agent_timeout = a.agent_timeout or profile.fmt((profile.harbor or {}).get("override_timeout_sec"))
    job_level = {k: v for k, v in profile.fmt(profile.harbor or {}).items() if k != "override_timeout_sec"}
    config = {
        "job_name": name, "jobs_dir": str(jobs_dir),
        "n_attempts": n_attempts, "n_concurrent_trials": n_concurrent,
        "timeout_multiplier": 1.0, **job_level,
        "environment": environment_config(a.sandbox, modal_sandbox_lifetime(
            root, ids, float(agent_timeout) if agent_timeout else None) if a.sandbox == "modal" else None),
        "agents": [agent_config(profile, a, model)],
        "datasets": [{"path": str(root), **({"task_names": ids} if tasks else {})}],
    }
    cfg_path = jobs_dir / f"{name}.config.json"
    cfg_path.write_text(json.dumps(config, indent=2))
    print(f"JOB_NAME={name}")
    print(json.dumps({k: v for k, v in config.items() if k != "agents"}, indent=1))
    print("agent:", json.dumps({k: v for k, v in config["agents"][0].items() if k != "kwargs"}),
          "kwargs:", sorted(config["agents"][0].get("kwargs", {})))
    if resume_jobs:
        print(f"RESUME score with: python -m harbor_hf.scoring --benchmark {profile.name} "
              f"{' '.join(resume_jobs)} {name}")
    if a.dry_run:
        return 0

    live = None
    if traces_repo:
        live = subprocess.Popen(py("harbor_hf.live", "--job-dir", str(jobs_dir / name), "--repo", traces_repo, "--watch"))
    status = run_harbor(cfg_path)
    if os.environ.get("HF_RELAY_SPEND_FILE"):
        print(frontier.spend_line(os.environ["HF_RELAY_SPEND_FILE"]), flush=True)
    if traces_repo:
        live.send_signal(signal.SIGTERM)
        try:
            live.wait(timeout=60)
        except subprocess.TimeoutExpired:
            live.kill()
        if not final_upload(jobs_dir / name, traces_repo):
            status = 1
    return status


if __name__ == "__main__":
    sys.exit(main())
