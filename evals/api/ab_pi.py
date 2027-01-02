"""AutomationBench with Pi: a drop-in for the `auto-bench` CLI that local.py (AGENT=pi) runs. Per task: a fresh WorldState in a
local HTTP bridge running each tool call with auto-bench's code, a fresh Pi session with the 3 tools (ab_pi_tools.ts) and the
task's prompts, at most --max-steps responses, graded with rubric.partial_credit. See PR #128."""
from __future__ import annotations

import argparse
import asyncio
import copy
import json
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
from harbor_hf.pi_config import EMPTY_NUDGE, PROVIDER, SERVER_ERROR, UNPARSED, UNPARSED_NUDGE, config  # noqa: E402
from harbor_hf.pi_config import text_of as _text  # noqa: E402

STOP = {"toolUse": "tool_calls", "stop": "stop", "length": "length", "error": "error", "aborted": "aborted"}
# vLLM tool parsers that JSON-decode every argument whatever the tool's schema says: muse_glimmer keeps the HF
# response_schema's decoding (_preserve_string_parameters = False in vLLM's MuseGlimmerToolParser), so the JSON text that
# api_fetch takes for params and body arrives as an object and fails Pi's validation. With these the extension restores
# string arguments (AB_PI_STRING_ARGS=1, ab_pi_tools.ts), as llama.cpp and vLLM's schema-aware parsers keep them.
DECODE_ALL_PARSERS = ("muse_glimmer",)
PI_FLAGS = ["--no-builtin-tools", "--no-extensions", "--no-skills", "--no-prompt-templates", "--no-context-files",
            "--no-themes", "--no-mcp"]


def truncate(text: str, cap: int) -> tuple[str, bool]:
    if cap <= 0 or len(text) <= cap:
        return text, False
    return (text[:cap] + f"\n\n[Output truncated by the harness: {len(text)} characters, only the first {cap} are shown."
            " Ask for less at once (filters, fields, a smaller page) to see the rest.]"), True




def use_string_args(env) -> bool:
    """AB_PI_STRING_ARGS (1/0) if set, else on for a vLLM server whose tool parser decodes every argument."""
    if env.get("AB_PI_STRING_ARGS") in ("0", "1"):
        return env["AB_PI_STRING_ARGS"] == "1"
    return bool(env.get("VLLM_MODEL")) and env.get("VLLM_TOOL_PARSER") in DECODE_ALL_PARSERS


def _types(schema) -> set:
    if not isinstance(schema, dict):
        return set()
    t = schema.get("type")
    out = set(t if isinstance(t, list) else [t] if t else [])
    for sub in (schema.get("anyOf") or []) + (schema.get("oneOf") or []):
        out |= _types(sub)
    return out


def _json_type(v) -> str:
    if v is None:
        return "null"
    if isinstance(v, bool):
        return "boolean"
    if isinstance(v, int):
        return "integer"
    return {float: "number", str: "string", list: "array", dict: "object"}.get(type(v), "?")


def string_args(parameters: dict, args) -> tuple:
    """ab_pi_tools.ts's stringArgs: (arguments with string-typed values back as JSON text, how many were changed)."""
    if not isinstance(args, dict):
        return args, 0
    props, out, n = (parameters or {}).get("properties") or {}, dict(args), 0
    for k, v in args.items():
        allowed = _types(props.get(k))
        t = _json_type(v)
        if t == "string" or "string" not in allowed or t in allowed or (t == "integer" and "number" in allowed):
            continue
        out[k] = json.dumps(v, ensure_ascii=False, separators=(",", ":"))
        n += 1
    return out, n


def retyped_calls(messages: list, schemas: dict) -> int:
    """Tool calls of a transcript with an argument string_args changes."""
    n = 0
    for m in messages:
        for c in m.get("tool_calls") or []:
            c = json.loads(c)
            n += string_args(schemas.get(c["name"]), json.loads(c["arguments"] or "{}"))[1] > 0
    return n


class Bridge:

    def __init__(self, env, cap: int):
        self.env, self.cap, self.tasks = env, cap, {}
        bridge = self

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):  # noqa: N802
                req = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                task = bridge.tasks.get(req.get("task"))
                body = json.dumps({"text": bridge.call(task, req["name"], req.get("args") or {})} if task else
                                  {"text": "unknown task"}).encode()
                self.send_response(200 if task else 404)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, *a):
                pass

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.server.server_port}/call"
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def add(self, world) -> str:
        key = uuid.uuid4().hex
        self.tasks[key] = {"world": world, "lock": threading.Lock(), "calls": 0, "truncated": 0, "tool_time_s": 0.0}
        return key

    def call(self, task: dict, name: str, args: dict) -> str:
        """As verifiers' StatefulToolEnv.env_response does for one tool call."""
        with task["lock"]:
            t0 = time.monotonic()
            args = self.env.update_tool_args(name, dict(args), [], {"world": task["world"]})
            try:
                content = asyncio.run(self.env.call_tool(name, args, "pi")).content
            except Exception as e:  # noqa: BLE001
                content = self.env.error_formatter(e)
            text, cut = truncate(content if isinstance(content, str) else json.dumps(content), self.cap)
            task["calls"] += 1
            task["truncated"] += cut
            task["tool_time_s"] += time.monotonic() - t0
            return text


class Transcript:
    """Pi's JSON events -> auto-bench's export fields."""

    def __init__(self):
        self.messages, self.stop_reasons, self.errors, self.empty = [], [], [], []
        self.steps = self.tool_calls = self.compactions = self.retries = self.aborted = self.last_calls = 0
        self.tokens = {"input_tokens": 0, "cached_input_tokens": 0, "output_tokens": 0, "compaction_tokens": 0}
        self.model_time_s, self.last, self._t0 = 0.0, None, None

    def feed(self, line: str) -> None:
        if line.startswith('{"type":"message_update"'):
            return
        try:
            ev = json.loads(line)
        except json.JSONDecodeError:
            return
        kind, m = ev.get("type"), ev.get("message") or {}
        if kind == "message_start" and m.get("role") == "assistant":
            self._t0 = time.monotonic()
        elif kind == "message_end" and m.get("role") == "assistant":
            self.assistant(m)
        elif kind == "message_end" and m.get("role") == "toolResult":
            self.messages.append({"role": "tool", "tool_call_id": m.get("toolCallId"), "content": _text(m.get("content"))})
        elif kind == "message_end" and m.get("role") == "user":
            self.messages.append({"role": "user", "content": _text(m.get("content"))})
        elif kind == "compaction_end" and ev.get("result"):
            self.compactions += 1
            r = ev["result"]
            u = r.get("usage") or {}
            self.tokens["compaction_tokens"] += sum(u.get(k) or 0 for k in ("input", "output", "cacheRead", "cacheWrite"))
            self.messages.append({"role": "system", "content": f"[pi compacted the context ({ev.get('reason')}): "
                                  f"{r.get('tokensBefore')} tokens before, summary:]\n{r.get('summary', '')}"})
        elif kind == "auto_retry_start":
            self.retries += 1

    def assistant(self, m: dict) -> None:
        if self._t0 is not None:
            self.model_time_s += time.monotonic() - self._t0
            self._t0 = None
        content = m.get("content") or []
        calls = [c for c in content if isinstance(c, dict) and c.get("type") == "toolCall"]
        thinking = "\n".join(c.get("thinking", "") for c in content if isinstance(c, dict) and c.get("type") == "thinking")
        stop = m.get("stopReason")
        self.last = m
        if stop == "aborted":  # the step budget (ab_pi_tools.ts) or the task time-out stopped Pi: no model response
            self.aborted += 1
            return
        self.stop_reasons.append(STOP.get(stop, stop))
        u = m.get("usage") or {}
        self.tokens["input_tokens"] += (u.get("input") or 0) + (u.get("cacheRead") or 0) + (u.get("cacheWrite") or 0)
        self.tokens["cached_input_tokens"] += u.get("cacheRead") or 0
        self.tokens["output_tokens"] += u.get("output") or 0
        if stop == "error":
            if m.get("errorMessage"):
                self.errors.append(str(m["errorMessage"])[:2000])
            return  # not a model response: auto-bench's messages have no failed calls either
        self.steps += 1
        self.tool_calls += len(calls)
        self.last_calls = len(calls)
        msg = {"role": "assistant", "content": _text(content),
               "tool_calls": [json.dumps({"id": c.get("id"), "name": c.get("name"),
                                          "arguments": json.dumps(c.get("arguments") or {})}) for c in calls] or None,
               "reasoning_content": thinking or None}
        self.messages.append(msg)
        if not calls and not msg["content"].strip():
            self.empty.append({"finish_reason": STOP.get(stop, stop), "completion_tokens": u.get("output") or 0})

    def ended(self) -> str | None:
        """How the last invocation ended, when a nudge can continue it: 'unparsed' or 'empty'."""
        m = self.last or {}
        if m.get("stopReason") == "error":
            return "unparsed" if UNPARSED.search(str(m.get("errorMessage") or "")) else None
        if m.get("stopReason") == "aborted" or any(c.get("type") == "toolCall" for c in m.get("content") or []
                                                   if isinstance(c, dict)):
            return None
        return "empty" if not _text(m.get("content")).strip() else None

    def server_error(self) -> str | None:
        m = self.last or {}
        msg = str(m.get("errorMessage") or "")
        # A reply the server could not parse is the model's (llama-server answers it with a 500): not rerun.
        return msg[:300] if m.get("stopReason") == "error" and (SERVER_ERROR.search(msg) or "429" in msg[:5]) and not UNPARSED.search(msg) else None


def run_pi(work: Path, system: str, user: str, key: str, opts) -> Transcript:
    """One task in one Pi session: the prompt, then nudges after an empty or unparsed reply (as pi_agent.py)."""
    (work / "system.txt").write_text(system)
    env = {**os.environ, "PI_CODING_AGENT_DIR": str(work / "agent"), "PI_OFFLINE": "1", "PI_SKIP_VERSION_CHECK": "1",
           "PI_TELEMETRY": "0", "AB_PI_TOOLS": str(opts.tools_file), "AB_PI_SYSTEM": str(work / "system.txt"),
           "AB_PI_BRIDGE": opts.bridge.url, "AB_PI_TASK": key, "AB_PI_MAX_STEPS": str(opts.max_steps),
           "AB_PI_STRING_ARGS": "1" if opts.string_args else "0"}
    env.setdefault("OPENAI_API_KEY", "none")
    cmd = [opts.pi, "--mode", "json", "--print", "--session-dir", str(work / "sessions"), "--provider", PROVIDER,
           "--model", opts.model, *PI_FLAGS, "-e", str(HERE / "ab_pi_tools.ts")]
    if opts.thinking:
        cmd += ["--thinking", opts.thinking]
    tr, message, cont, nudges = Transcript(), user, False, {"empty": 0, "unparsed": 0}
    limits = {"empty": opts.empty_nudges, "unparsed": opts.unparsed_retries}
    with open(work / "pi.jsonl", "a") as log, open(work / "pi.stderr", "a") as err:
        while True:
            env["AB_PI_STEPS_DONE"] = str(tr.steps)
            proc = subprocess.Popen(cmd + (["--continue"] if cont else []) + ["--", message], cwd=work, env=env, stdin=subprocess.DEVNULL,
                                    stdout=subprocess.PIPE, stderr=err, text=True, errors="replace")
            timer = threading.Timer(opts.task_timeout, proc.kill)
            timer.start()
            for line in proc.stdout:
                if not line.startswith('{"type":"message_update"'):
                    log.write(line)
                tr.feed(line)
            proc.wait()
            timer.cancel()
            why = tr.ended()
            if tr.steps >= opts.max_steps or why is None or nudges[why] >= limits[why]:
                break
            nudges[why] += 1
            message, cont = (EMPTY_NUDGE if why == "empty" else UNPARSED_NUDGE), True
    tr.nudges = nudges
    return tr


def run_task(row: dict, opts) -> dict:
    from automationbench.rubric import partial_credit
    from automationbench.runner import compute_allowed_services, strip_none_values
    from automationbench.schema.world import WorldState

    raw = json.loads(row["info"]) if isinstance(row["info"], str) else row["info"]
    prompt = [{k: v for k, v in m.items() if v is not None} for m in row["prompt"]]
    system = "\n\n".join(m["content"] for m in prompt if m["role"] == "system")
    user = "\n\n".join(m["content"] for m in prompt if m["role"] == "user")
    t0 = time.time()
    for attempt in range(1, opts.attempts + 1):
        # As AutomationBenchEnv.setup_state: None values stripped, allowed services derived, a fresh world.
        info = copy.deepcopy(raw)
        initial = strip_none_values(info.get("initial_state", {}))
        if "assertions" in info:
            info["assertions"] = [strip_none_values(a) for a in info["assertions"]]
        world = WorldState(**initial)
        world.meta.allowed_services = compute_allowed_services(initial, info.get("assertions", []),
                                                               info.get("zapier_tools", []))
        key = opts.bridge.add(world)
        work = Path(tempfile.mkdtemp(prefix="abpi-", dir=opts.workdir))
        shutil.copytree(opts.agent_dir, work / "agent")
        try:
            tr = run_pi(work, system, user, key, opts)
        finally:
            task = opts.bridge.tasks.pop(key)
            if not opts.keep_workdirs:
                shutil.rmtree(work, ignore_errors=True)
        if not tr.server_error() or attempt == opts.attempts:
            break
        print(f"{info.get('task_name')}: model-server error, running the task again ({attempt}): {tr.server_error()}",
              flush=True)
        time.sleep(30 * attempt)
    state = {"info": info, "world": world, "initial_state": copy.deepcopy(initial)}
    score = float(partial_credit(state))
    results = state.get("_assertion_results") or []
    out = {"name": info.get("task_name"), "score": score, "passed": score == 1.0,
           "assertions_total": sum(not r.get("excluded") for r in results),
           "assertions_passed": sum(bool(r.get("passed")) and not r.get("excluded") for r in results),
           "assertion_results": results, **tr.tokens,
           # as auto-bench: the tool calls of a response past the step budget are not run, nor counted
           "num_tool_calls": tr.tool_calls - (tr.last_calls if tr.steps >= opts.max_steps else 0), "num_model_calls": len(tr.stop_reasons),
           "model_time_s": round(tr.model_time_s, 3), "tool_time_s": round(task["tool_time_s"], 3), "steps": tr.steps,
           "messages": prompt + tr.messages,
           "end_state": state.get("_end_state"), "stop_reasons": tr.stop_reasons,
           "died_on_refusal": bool(tr.stop_reasons) and tr.stop_reasons[-1] == "refusal",
           "harness": "pi", "compactions": tr.compactions, "nudges": tr.nudges, "pi_retries": tr.retries,
           "tool_calls_run": task["calls"],
           "retyped_tool_calls": retyped_calls(tr.messages, opts.schemas) if opts.string_args else 0, "truncated_tool_outputs": task["truncated"], "step_cap": tr.steps >= opts.max_steps,
           "attempts": attempt, "wall_s": round(time.time() - t0, 1)}
    if tr.errors:
        out["errors"] = tr.errors
    if tr.empty:
        out["empty_responses"] = tr.empty
    return out


class Checkpoint:
    """AB_PI_CHECKPOINT=<folder>: each finished task is saved there and not run again by a restarted run with the same
    settings. For a run that stops and resumes (harbor_hf/mlx_run.py: a Mac's booking ends): without it a domain's 50
    tasks start over, as only complete domains are kept. Off when unset."""

    def __init__(self, folder: str | None, settings: dict):
        self.dir, self.settings = Path(folder) if folder else None, settings
        if self.dir:
            self.dir.mkdir(parents=True, exist_ok=True)

    def path(self, name: str) -> Path:
        return self.dir / f"{name.replace('/', '_')}.json"

    def load(self, name: str) -> dict | None:
        if not self.dir or not self.path(name).exists():
            return None
        saved = json.loads(self.path(name).read_text())
        return saved["task"] if saved["settings"] == self.settings else None

    def save(self, task: dict) -> None:
        # Only a task the model ended, or that reached the step cap. Any other ending may be the stop itself (Pi killed in
        # mid-task) or a server that went away: it counts in this run as before, but a restart runs it again.
        if not self.dir or not (task["step_cap"] or (task["stop_reasons"] or [None])[-1] in ("stop", "length")):
            return
        tmp = self.path(task["name"]).with_suffix(".tmp")
        tmp.write_text(json.dumps({"settings": self.settings, "task": task}))
        tmp.replace(self.path(task["name"]))


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", required=True)
    p.add_argument("--base-url", required=True)
    p.add_argument("--domains", required=True)
    p.add_argument("--tasks", help="comma-separated task names (default: all of the domains)")
    p.add_argument("--export-json", required=True)
    p.add_argument("--max-concurrent", type=int, default=1)
    p.add_argument("--max-steps", type=int, default=50)
    p.add_argument("--reasoning-effort")
    p.add_argument("--api-key-var", default="OPENAI_API_KEY")
    p.add_argument("--headers", action="append", default=[], metavar="KEY=VALUE")
    a, _ = p.parse_known_args(argv)  # auto-bench flags with no meaning here (--api, --toolset api, --extra-body)

    from datasets import Dataset
    from automationbench.domains import get_combined_dataset
    from automationbench.export import _read_benchmark_version
    from automationbench.rubric import create_rubric
    from automationbench.runner import AutomationBenchEnv

    domains = a.domains.split(",")
    ds = get_combined_dataset(domains)
    rows = list(ds)
    name = lambda r: (json.loads(r["info"]) if isinstance(r["info"], str) else r["info"])["task_name"]  # noqa: E731
    if a.tasks:
        wanted = a.tasks.split(",")
        rows = sorted((r for r in rows if name(r) in wanted), key=lambda r: wanted.index(name(r)))
    env = AutomationBenchEnv(dataset=Dataset.from_list([ds[0]]), rubric=create_rubric(), max_turns=a.max_steps,
                             toolset="api")
    e = os.environ
    models, settings, thinking = config(
        a.model, a.base_url, a.reasoning_effort or "", int(e.get("PI_CONTEXT_WINDOW") or 262144),
        int(e.get("PI_MAX_TOKENS") or 32768), int(e.get("PI_RESERVE_TOKENS") or 16384),
        int(e.get("PI_KEEP_RECENT_TOKENS") or 20000), api_key=f"${a.api_key_var}",
        headers=dict(h.split("=", 1) for h in a.headers) or None)
    # Provider 429s: retry longer than Pi's default (3 x 2 s).
    settings["retry"] = {"maxRetries": 12, "baseDelayMs": 4000, "maxAgentDelayMs": 120000}
    work = Path(tempfile.mkdtemp(prefix="abpi-run-"))
    (work / "agent").mkdir()
    (work / "agent" / "models.json").write_text(json.dumps(models))
    (work / "agent" / "settings.json").write_text(json.dumps(settings))
    (work / "tools.json").write_text(json.dumps([{"name": t.name, "description": t.description, "parameters": t.parameters}
                                                  for t in env.tool_defs]))
    schemas = {t.name: t.parameters for t in env.tool_defs}
    opts = argparse.Namespace(
        pi=e.get("PI_BIN") or "pi", model=a.model, thinking=thinking, max_steps=a.max_steps, agent_dir=work / "agent",
        tools_file=work / "tools.json", workdir=work, bridge=Bridge(env, int(e.get("AB_PI_TOOL_OUTPUT_CAP") or 50000)),
        empty_nudges=int(e.get("PI_EMPTY_NUDGES") or 3), unparsed_retries=int(e.get("PI_UNPARSED_RETRIES") or 5),
        task_timeout=float(e.get("AB_PI_TASK_TIMEOUT") or 3 * 3600), attempts=3,
        keep_workdirs=e.get("AB_PI_KEEP_WORKDIRS") == "1", string_args=use_string_args(e), schemas=schemas)
    print(f"Pi on {len(rows)} AutomationBench tasks ({a.domains}), {a.max_concurrent} at once, model {a.model} at "
          f"{a.base_url}, context {models['providers'][PROVIDER]['models'][0]['contextWindow']}, "
          f"tool output cap {opts.bridge.cap}" + (", string arguments restored" if opts.string_args else ""), flush=True)
    t0, lock, done = time.time(), threading.Lock(), []
    checkpoint = Checkpoint(e.get("AB_PI_CHECKPOINT"), {
        "model": a.model, "effort": a.reasoning_effort, "max_steps": a.max_steps, "tool_output_cap": opts.bridge.cap,
        "string_args": opts.string_args, "pi_settings": settings, "pi_model": models["providers"][PROVIDER]["models"][0],
        "benchmark_version": _read_benchmark_version()})
    if checkpoint.dir:
        # verifiers' Environment handles SIGTERM with an exit that waits for the running tasks: their Pi, killed by the same
        # stop, would get a nudge and go on, and the disturbed task would be saved. End at once instead.
        signal.signal(signal.SIGTERM, signal.SIG_DFL)

    def one(row):
        try:
            r = checkpoint.load(name(row))
            if r is None:
                r = run_task(row, opts)
                checkpoint.save(r)
        except Exception as ex:  # noqa: BLE001 - the task is left out: the domain then counts as incomplete
            print(f"{name(row)}: harness error {type(ex).__name__}: {ex}", flush=True)
            return None
        with lock:
            done.append(r)
            print(f"TASK {r['name']} score={r['score']:.3f} passed={r['passed']} steps={r['steps']} "
                  f"tool_calls={r['num_tool_calls']} compactions={r['compactions']} last_stop={(r['stop_reasons'] or ['-'])[-1]}"
                  f" ({len(done)}/{len(rows)}, pass {sum(t['passed'] for t in done)}/{len(done)})", flush=True)
        return r

    with ThreadPoolExecutor(max(1, a.max_concurrent)) as pool:
        results = list(pool.map(one, rows))
    tasks = [dict(r, id=i + 1) for i, r in enumerate(r for r in results if r)]
    out = {"meta": {"timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"), "model": a.model, "toolset": "api", "domains": domains,
                    "total_tasks": len(tasks), "duration_seconds": time.time() - t0,
                    "benchmark_version": _read_benchmark_version(), "reasoning_effort": a.reasoning_effort,
                    "max_steps": a.max_steps, "harness": "pi", "pi_settings": settings, "tool_output_cap": opts.bridge.cap,
                    "string_args": opts.string_args},
           "tasks": tasks}
    Path(a.export_json).write_text(json.dumps(out))
    if not opts.keep_workdirs:
        shutil.rmtree(work, ignore_errors=True)


if __name__ == "__main__":
    main()
