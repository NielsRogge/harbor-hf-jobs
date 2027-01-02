"""AutomationBench (the fixed 300-task subset of evals/api/run.py, PR #103, loaded pinned) against the model this job
serves (scripts/run_benchmark.sh, BENCHMARK=automationbench; MODEL_BASE_URL, MODEL_ID, PROVIDER), or an API row via the
HF router (MODEL_ID:PROVIDER, billed to HF_BILL_TO). Adds the reasoning-history preflight, server parse-error counts and
health.json. AGENT=pi: Pi runs the tasks (evals/api/ab_pi.py) instead of auto-bench.

Env: TRACES_REPO (private OpenEvals dataset), JOB_NAME (its folder), REASONING_EFFORT, N_CONCURRENT (server slots),
AB_MAX_TOKENS (65536), LIMIT (tasks per domain), TASKS (-fix run: only these; evals/api/ab_merge.py). Results:
<TRACES_REPO>/<JOB_NAME>/attempt-1/; a rerun continues per domain.
"""
from __future__ import annotations

import gzip
import hashlib
import importlib.util
import json
import os
import re
import shutil
import subprocess
import sys
import threading
import time
import types
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))

# evals/api/run.py at the head of PR #103 (branch claude/api-evals), until that file is in this branch: GitHub keeps
# refs/pull/103/head, and the hash pins the exact code.
API_RUN_COMMIT = "161bf45859b459fd3caa4a8b8ef7d1aa06722a80"
API_RUN_SHA256 = "6687e6105b43223167a8a9fe45473edce72b015381c657b014d713dd1c920388"
API_RUN_URL = f"https://raw.githubusercontent.com/NielsRogge/harbor-hf-jobs/{API_RUN_COMMIT}/evals/api/run.py"

SERVER_LOGS = {"llama.cpp": "/tmp/llama-server.log", "vllm": "/tmp/vllm-server.log", "tabbyapi": "/tmp/tabby-server.log"}
# Lines a server logs when it could not turn a reply into the chat format / tool calls.
PARSE_ERRORS = re.compile(r"does not match the expected|[Ff]ailed to parse|Error in extracting tool call|"
                          r"Error trying to handle streaming tool call|[Ii]nvalid tool call")
# Tool-call markup left in an assistant message's text: a call the server did not parse.
RAW_TOOL_MARKUP = re.compile(r"<tool_call>|<function=|\[TOOL_CALLS\]|<\|tool_call|tool▁call|<\|tool_calls_section")


def load_api_run() -> types.ModuleType:
    path = HERE / "run.py"
    if not path.exists():
        code = urllib.request.urlopen(API_RUN_URL, timeout=60).read()
        if hashlib.sha256(code).hexdigest() != API_RUN_SHA256:
            raise SystemExit(f"{API_RUN_URL}: unexpected sha256")
        path = Path("/tmp/automationbench_api_run.py")
        path.write_bytes(code)
    spec = importlib.util.spec_from_file_location("api_run", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def served_model() -> dict:
    """What the job serves, for summary.json."""
    keys = ("GGUF_REPO", "GGUF_QUANT", "VLLM_MODEL", "VLLM_REVISION", "EXL3_MODEL", "LLAMA_CHAT_TEMPLATE", "EXL3_TEMPLATE",
            "VLLM_TOOL_PARSER", "LLAMA_CTX", "VLLM_MAX_LEN", "TABBY_CTX", "N_CONCURRENT", "REASONING_HISTORY")
    return {k.lower(): os.environ[k] for k in keys if os.environ.get(k)}


def count_parse_errors(log: str | None) -> int | None:
    if not log or not Path(log).exists():
        return None
    with open(log, errors="replace") as f:
        return sum(bool(PARSE_ERRORS.search(line)) for line in f)


def watch_server(provider: str, interval: int, stop: threading.Event) -> None:
    """Every interval seconds, SERVER_HEALTH: the server log's tool-call / chat-format parse errors so far."""
    log = SERVER_LOGS.get(provider)
    while not stop.wait(interval):
        print(f"SERVER_HEALTH {provider} parse_errors={count_parse_errors(log)}", flush=True)


def health(tasks: list[dict]) -> dict:
    """Tool-call health of finished tasks (auto-bench's full export: messages, errors, empty replies, stop reasons)."""
    out = {"tasks": len(tasks), "tasks_with_errors": 0, "tasks_with_empty_replies": 0, "empty_replies": 0,
           "tasks_without_tool_calls": 0, "step_cap": 0, "raw_tool_markup_messages": 0, "tasks_with_raw_tool_markup": 0,
           "last_stop": {}}
    for t in tasks:
        out["tasks_with_errors"] += bool(t.get("errors"))
        empty = len(t.get("empty_responses") or [])
        out["empty_replies"] += empty
        out["tasks_with_empty_replies"] += bool(empty)
        out["tasks_without_tool_calls"] += not t.get("num_tool_calls")
        out["step_cap"] += (t.get("steps") or 0) >= 50
        last = (t.get("stop_reasons") or ["none"])[-1]
        out["last_stop"][last] = out["last_stop"].get(last, 0) + 1
        raw = 0
        for m in t.get("messages") or []:
            if isinstance(m, dict) and m.get("role") == "assistant" and not m.get("tool_calls"):
                text = m.get("content") if isinstance(m.get("content"), str) else json.dumps(m.get("content"))
                raw += bool(RAW_TOOL_MARKUP.search(text or ""))
        out["raw_tool_markup_messages"] += raw
        out["tasks_with_raw_tool_markup"] += bool(raw)
        if t.get("harness") == "pi":  # evals/api/ab_pi.py
            for k in ("compactions", "truncated_tool_outputs", "pi_retries", "retyped_tool_calls"):
                out[k] = out.get(k, 0) + (t.get(k) or 0)
            out["tasks_compacted"] = out.get("tasks_compacted", 0) + bool(t.get("compactions"))
            for k, v in (t.get("nudges") or {}).items():
                out[f"{k}_nudges"] = out.get(f"{k}_nudges", 0) + v
    return out


def use_pi(api: types.ModuleType, max_tokens: int) -> dict:
    """AGENT=pi: run.py's auto-bench command becomes evals/api/ab_pi.py (same flags, same export file). Returns meta."""
    version = os.environ.get("PI_VERSION") or "1.10.0"
    have = subprocess.run("PI_OFFLINE=1 pi --version", shell=True, capture_output=True, text=True).stdout.strip()
    if have != version:
        from harbor_hf.agent_install import install_script

        print(f"Installing Pi {version} (found: {have or 'none'})", flush=True)
        subprocess.run(["bash", "-c", install_script(f"pi@{version}")], check=True)
    # AutomationBench's own cap on one model response (auto-bench rows: AB_MAX_TOKENS), unless the row sets PI_MAX_TOKENS.
    os.environ.setdefault("PI_MAX_TOKENS", str(max_tokens))
    os.environ.setdefault("PI_BIN", shutil.which("pi") or "pi")
    real = api.subprocess.run

    def run(cmd, *a, **kw):
        if list(cmd[:4]) == ["uv", "run", "--frozen", "auto-bench"]:
            cmd = ["uv", "run", "--frozen", "python", str(HERE / "ab_pi.py"), *cmd[4:]]
        return real(cmd, *a, **kw)

    api.subprocess = types.SimpleNamespace(run=run, PIPE=subprocess.PIPE)
    keys = ("PI_CONTEXT_WINDOW", "PI_MAX_TOKENS", "PI_RESERVE_TOKENS", "PI_KEEP_RECENT_TOKENS", "PI_EMPTY_NUDGES",
            "PI_UNPARSED_RETRIES", "AB_PI_TOOL_OUTPUT_CAP", "AB_PI_STRING_ARGS")
    return {"harness": "pi", "pi_version": version, **{k.lower(): os.environ[k] for k in keys if os.environ.get(k)}}


def only_tasks(api: types.ModuleType, only: list[str]) -> None:
    api.AUTOBENCH_DOMAINS = sorted({t.split(".")[0] for t in only})
    run0 = api.subprocess.run

    def run(cmd, *a, **kw):
        r = run0(cmd, *a, **kw)
        if api.LIST_TASKS in cmd:  # the subset: only these tasks
            r.stdout = json.dumps({d: [t for t in n if t in only] for d, n in json.loads(r.stdout.splitlines()[-1]).items()})
        return r

    api.subprocess = types.SimpleNamespace(run=run, PIPE=subprocess.PIPE)


def main() -> int:
    model, provider = os.environ["MODEL_ID"], os.environ.get("PROVIDER", "")
    agent = os.environ.get("AGENT") or "auto-bench"
    if agent not in ("auto-bench", "pi"):
        raise SystemExit(f"AGENT={agent}: AutomationBench runs with auto-bench (no AGENT) or Pi (AGENT=pi)")
    # No serve script (an API row of models.yaml, cpu-basic orchestrator as for Pi): the HF router with the row's pinned
    # provider, billed to HF_BILL_TO like the Pi run (base_url None).
    base_url = os.environ.get("MODEL_BASE_URL") or None
    from harbor_hf import frontier

    frontier_row = frontier.is_frontier(provider) and not base_url
    if frontier_row and agent != "pi":
        raise SystemExit(f"PROVIDER={provider} (a frontier API, harbor_hf/frontier.py) runs with AGENT=pi only")
    if frontier_row:
        pass  # the provider's own model id, through a local relay (below)
    elif not base_url:
        if not provider:
            raise SystemExit("No MODEL_BASE_URL (no served model) and no PROVIDER for the router")
        model = f"{model}:{provider}"
    repo, run = os.environ["TRACES_REPO"], os.environ["JOB_NAME"]
    if not repo.startswith("OpenEvals/"):
        raise SystemExit(f"TRACES_REPO={repo}: results go to a private OpenEvals dataset")
    effort = os.environ.get("REASONING_EFFORT") or None
    effort = None if effort == "default" else effort
    slots = int(os.environ.get("N_CONCURRENT") or 4)
    limit = int(os.environ["LIMIT"]) if os.environ.get("LIMIT") else None
    print(f"AutomationBench ({agent}) on {model} at {base_url or 'the HF router'} ({provider}), effort {effort or 'template default'}",
          flush=True)

    # Same checks as a Pi run (harbor_hf/run.py): the server answers, and its template keeps earlier reasoning as the row
    # expects. auto-bench (verifiers' chat client) sends earlier reasoning back as reasoning_content on every server.
    relay = spend_file = None
    if frontier_row:
        # A frontier API: no router checks (they call the HF router); a free key-and-model check, then relay.py on this
        # machine with the key and the run's spend cap (MAX_USD). Pi speaks the provider's API to it (AB_PI_API).
        spend_file = Path(os.environ.get("AB_WORKDIR", "/tmp/automationbench")) / "frontier-spend.json"
        spend_file.parent.mkdir(parents=True, exist_ok=True)
        try:
            frontier.relay_env(provider, effort or "", os.environ.get("MAX_USD") or os.environ.get("HF_RELAY_MAX_USD"),
                               spend_file)
        except ValueError as e:
            raise SystemExit(str(e)) from None
        frontier.preflight(provider, model)
        relay, base_url = frontier.start_relay(provider, model, effort, os.environ.get("MAX_USD")
                                               or os.environ.get("HF_RELAY_MAX_USD"), spend_file)
        os.environ["AB_PI_API"] = frontier.PROVIDERS[provider]["api"]
        os.environ.setdefault("PI_MAX_TOKENS", str(frontier.MAX_OUTPUT[provider]))  # before use_pi's AB_MAX_TOKENS default
        frontier.watch_spend(spend_file)
        print(f"Frontier API {provider}: relay {base_url}, {frontier.spend_line(spend_file)}", flush=True)
    else:
        from harbor_hf import reasoning_history
        from harbor_hf.run import router_preflight

        router_preflight(model, base_url)
        # Pi sends earlier reasoning back in the field the server streams it in (field None), as in the Pi evals.
        reasoning_history.preflight(provider if base_url else None, base_url, model,
                                    field=None if agent == "pi" else "reasoning_content")
        # The effort the model receives (harbor_hf/reasoning_effort.py): REASONING_EFFORT's line in the served prompt.
        from harbor_hf import reasoning_effort
        from harbor_hf.run import ROUTER

        reasoning_effort.preflight(provider, base_url, model, router=ROUTER)

    api = load_api_run()
    if base_url:
        api.ROUTER = base_url  # run_automationbench passes it to auto-bench as --base-url
        os.environ.pop("HF_BILL_TO", None)  # no X-HF-Bill-To header: nothing is billed
    os.environ.pop("VIRTUAL_ENV", None)
    work = Path(os.environ.get("AB_WORKDIR", "/tmp/automationbench"))
    work.mkdir(parents=True, exist_ok=True)
    os.chdir(work)
    args = types.SimpleNamespace(
        model_id=model, effort=effort, max_tokens=int(os.environ.get("AB_MAX_TOKENS") or 65536), limit=limit,
        # run.py runs the 6 domains at once with concurrency // 6 tasks each (at least 1): about one per server slot.
        concurrency=max(6, slots), repo=repo, run=run + (f"__limit{limit}" if limit else ""), no_upload=False)
    meta = {"benchmark": "automationbench", "model": model,
            "provider": provider if frontier_row else f"local/{provider}" if base_url else provider, "serving": served_model(),
            "effort": effort, "revision": api.AUTOBENCH_REV, "max_tokens": args.max_tokens, "job_id": os.environ.get("HF_JOB_ID"),
            "api_run": API_RUN_COMMIT, "harness": "auto-bench"}
    if agent == "pi":
        meta.update(use_pi(api, args.max_tokens))
    if os.environ.get("TASKS"):
        only_tasks(api, os.environ["TASKS"].split(","))

    stop = threading.Event()
    threading.Thread(target=watch_server, args=(provider, int(os.environ.get("AB_HEALTH_INTERVAL") or 600), stop),
                     daemon=True).start()
    t0 = time.time()
    try:
        missing = api.run_automationbench(args, meta)
    finally:
        stop.set()
        if relay is not None:
            print(frontier.spend_line(spend_file), flush=True)
            relay.terminate()
            try:
                relay.wait(10)
            except subprocess.TimeoutExpired:
                relay.kill()
    tasks = []
    out = Path("api-results") / args.run / "attempt-1"
    for f in sorted(out.glob("*-full.json.gz")):
        with gzip.open(f, "rt") as fh:
            tasks += json.load(fh)["tasks"]
    h = {**health(tasks), "server": provider, "server_parse_errors": count_parse_errors(SERVER_LOGS.get(provider)),
         "hours": round((time.time() - t0) / 3600, 2)}
    (out / "health.json").write_text(json.dumps(h, indent=1))
    print("HEALTH " + json.dumps(h), flush=True)
    try:
        from huggingface_hub import HfApi

        HfApi().upload_file(path_or_fileobj=str(out / "health.json"), path_in_repo=f"{args.run}/attempt-1/health.json",
                            repo_id=repo, repo_type="dataset", commit_message=f"{args.run}: health")
    except Exception as e:  # noqa: BLE001
        print(f"health.json upload failed: {type(e).__name__}: {str(e)[:200]}", flush=True)
    if missing:
        print(f"{missing} tasks missing: launch the same job again to fill them in", flush=True)
    return 1 if missing else 0


if __name__ == "__main__":
    sys.exit(main())
