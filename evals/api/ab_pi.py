"""AutomationBench with the Pi agent: a drop-in for AutomationBench's `auto-bench` CLI (the flags evals/api/run.py passes,
and the same --export-json file), that runs each task with Pi (pi.dev) instead of verifiers' tool loop.

evals/api/local.py (AGENT=pi) runs it in AutomationBench's own environment, in place of auto-bench:
    uv run --frozen python ab_pi.py --model M --base-url URL --domains finance --tasks a,b --export-json out.json ...
so the 300-task subset, the per-domain jobs, the result files and summary.json are those of the auto-bench rows.

Per task (fresh state, fresh Pi session, own temp dir):
- the WorldState is built from the task as AutomationBenchEnv.setup_state builds it, and held here, in a bridge (a local
  HTTP server) that runs each tool call with auto-bench's own code (AutomationBenchEnv's update_tool_args, call_tool and
  error format), one call at a time per task;
- Pi gets the task's 3 tools (api_search, api_fetch, base64_encode) as native tools with auto-bench's names, descriptions
  and schemas (ab_pi_tools.ts, `pi -e`), no built-in tools (no shell, no files), the task's own system prompt word for
  word and its user message, at the row's context window with Pi's compaction on (PI_CONTEXT_WINDOW, PI_RESERVE_TOKENS,
  PI_KEEP_RECENT_TOKENS) and Pi's empty-reply / unparsed-reply nudges (PI_EMPTY_NUDGES, PI_UNPARSED_RETRIES);
- the step budget is auto-bench's: at most --max-steps (50) model responses; the tool calls of the 50th are not run;
- one tool result is at most AB_PI_TOOL_OUTPUT_CAP characters (default 50,000, 0 = no cap): a longer one is cut with a
  marker saying so. auto-bench has no cap; the only context overflow seen on our serving was one 351k-token tool result;
- grading is auto-bench's: rubric.partial_credit on the final WorldState (score), passed = score 1.0.
A task whose Pi session ends on a model-server error (5xx, connection) is run again from scratch, up to 3 times.
"""
from __future__ import annotations

import argparse
import asyncio
import copy
import json
import os
import shutil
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

STOP = {"toolUse": "tool_calls", "stop": "stop", "length": "length", "error": "error", "aborted": "aborted"}
PI_FLAGS = ["--no-builtin-tools", "--no-extensions", "--no-skills", "--no-prompt-templates", "--no-context-files",
            "--no-themes", "--no-mcp"]


def truncate(text: str, cap: int) -> tuple[str, bool]:
    if cap <= 0 or len(text) <= cap:
        return text, False
    return (text[:cap] + f"\n\n[Output truncated by the harness: {len(text)} characters, only the first {cap} are shown."
            " Ask for less at once (filters, fields, a smaller page) to see the rest.]"), True


def _text(content) -> str:
    if isinstance(content, str):
        return content
    return "\n".join(c.get("text", "") for c in content or [] if isinstance(c, dict) and c.get("type") == "text")


class Bridge:
    """The tasks' WorldStates, and their tool calls run with auto-bench's code, behind a local HTTP endpoint."""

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
    """Reads Pi's JSON event stream: the messages in auto-bench's export format, steps, tokens, stop reasons."""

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
        return msg[:300] if m.get("stopReason") == "error" and SERVER_ERROR.search(msg) and not UNPARSED.search(msg) else None


def run_pi(work: Path, system: str, user: str, key: str, opts) -> Transcript:
    """One task in one Pi session: the first prompt, then nudges after an empty or unparsed reply (as harbor_hf/pi_agent.py)."""
    (work / "system.txt").write_text(system)
    env = {**os.environ, "PI_CODING_AGENT_DIR": str(work / "agent"), "PI_OFFLINE": "1", "PI_SKIP_VERSION_CHECK": "1",
           "PI_TELEMETRY": "0", "AB_PI_TOOLS": str(opts.tools_file), "AB_PI_SYSTEM": str(work / "system.txt"),
           "AB_PI_BRIDGE": opts.bridge.url, "AB_PI_TASK": key, "AB_PI_MAX_STEPS": str(opts.max_steps)}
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
    from automationbench.task_contract import TASK_CONTRACT_SCHEMA, task_contract_sha256

    raw = json.loads(row["info"]) if isinstance(row["info"], str) else row["info"]
    prompt = [{k: v for k, v in m.items() if v is not None} for m in row["prompt"]]
    system = "\n\n".join(m["content"] for m in prompt if m["role"] == "system")
    user = "\n\n".join(m["content"] for m in prompt if m["role"] == "user")
    contract = task_contract_sha256(example_id=row.get("example_id"), prompt=prompt, info=raw)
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
           "messages": prompt + tr.messages, "task_contract_schema": TASK_CONTRACT_SCHEMA, "task_contract_sha256": contract,
           "end_state": state.get("_end_state"), "stop_reasons": tr.stop_reasons,
           "died_on_refusal": bool(tr.stop_reasons) and tr.stop_reasons[-1] == "refusal",
           "harness": "pi", "compactions": tr.compactions, "nudges": tr.nudges, "pi_retries": tr.retries,
           "tool_calls_run": task["calls"], "truncated_tool_outputs": task["truncated"], "step_cap": tr.steps >= opts.max_steps,
           "attempts": attempt, "wall_s": round(time.time() - t0, 1)}
    if tr.errors:
        out["errors"] = tr.errors
    if tr.empty:
        out["empty_responses"] = tr.empty
    return out


def tool_defs(env) -> list[dict]:
    return [{"name": t.name, "description": t.description, "parameters": t.parameters} for t in env.tool_defs]


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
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
    # auto-bench flags run.py passes that mean nothing here (Pi sets its own max tokens: PI_MAX_TOKENS).
    p.add_argument("--api")
    p.add_argument("--toolset", default="api", choices=["api"])
    p.add_argument("--extra-body")
    a = p.parse_args(argv)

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
    work = Path(tempfile.mkdtemp(prefix="abpi-run-"))
    (work / "agent").mkdir()
    (work / "agent" / "models.json").write_text(json.dumps(models))
    (work / "agent" / "settings.json").write_text(json.dumps(settings))
    (work / "tools.json").write_text(json.dumps(tool_defs(env)))
    opts = argparse.Namespace(
        pi=e.get("PI_BIN") or "pi", model=a.model, thinking=thinking, max_steps=a.max_steps, agent_dir=work / "agent",
        tools_file=work / "tools.json", workdir=work, bridge=Bridge(env, int(e.get("AB_PI_TOOL_OUTPUT_CAP") or 50000)),
        empty_nudges=int(e.get("PI_EMPTY_NUDGES") or 3), unparsed_retries=int(e.get("PI_UNPARSED_RETRIES") or 5),
        task_timeout=float(e.get("AB_PI_TASK_TIMEOUT") or 3 * 3600), attempts=3,
        keep_workdirs=e.get("AB_PI_KEEP_WORKDIRS") == "1")
    print(f"Pi on {len(rows)} AutomationBench tasks ({a.domains}), {a.max_concurrent} at once, model {a.model} at "
          f"{a.base_url}, context {models['providers'][PROVIDER]['models'][0]['contextWindow']}, "
          f"tool output cap {opts.bridge.cap}", flush=True)
    t0, lock, done = time.time(), threading.Lock(), []

    def one(row):
        try:
            r = run_task(row, opts)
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
    n = len(tasks) or 1
    out = {"meta": {"timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"), "model": a.model, "toolset": "api", "domains": domains,
                    "total_tasks": len(tasks), "duration_seconds": time.time() - t0,
                    "benchmark_version": _read_benchmark_version(), "reasoning_effort": a.reasoning_effort,
                    "max_steps": a.max_steps, "harness": "pi", "pi_settings": settings,
                    "pi_model": models["providers"][PROVIDER]["models"][0], "tool_output_cap": opts.bridge.cap},
           "summary": {"avg_score": sum(t["score"] for t in tasks) / n, "pass_rate": sum(t["passed"] for t in tasks) / n,
                       "passed_count": sum(t["passed"] for t in tasks), "failed_count": sum(not t["passed"] for t in tasks),
                       "total_compactions": sum(t["compactions"] for t in tasks),
                       "step_cap_hits": sum(t["step_cap"] for t in tasks)},
           "tasks": tasks}
    Path(a.export_json).write_text(json.dumps(out))
    if not opts.keep_workdirs:
        shutil.rmtree(work, ignore_errors=True)


if __name__ == "__main__":
    main()
