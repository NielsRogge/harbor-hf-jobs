"""Does the served chat template keep earlier assistant reasoning the way the model's official template does?

An agent such as Pi sends each earlier assistant turn's reasoning back (as `reasoning_content` to llama.cpp and
TabbyAPI, as `reasoning` to vLLM: whichever field the server streamed it in). The served template decides whether it
reaches the model. Official templates differ on purpose: some keep all of it, Qwen3-style ones only the turns after the
last user message (the current tool-calling loop), DeepSeek-R1-style ones none. A template that drops it where the
official one keeps it costs a lot (NemoChonk on llama.cpp with harbor_hf/templates/nemochonk_tools.jinja: ~15 points on
DeepSWE), so this renders a canned conversation with marked reasoning and reads which markers reach the prompt:

    keep       every earlier turn's reasoning is in the prompt
    tool-turns the reasoning of every tool-calling turn, not that of earlier final answers (Gemma 4's official template
               with preserve_thinking=true: it drops thoughts at a new user turn except on turns that called tools)
    last-turn  only the reasoning after the last user message (the current tool loop)
    strip      none of it
    other      some other mix (e.g. the current loop's reasoning dropped while older turns keep theirs)

harbor_hf/run.py calls preflight() once the model server is up and before Harbor starts. A row states what it expects
in REASONING_HISTORY (keep | tool-turns | last-turn | strip; default unchecked: only logged), derived from the model's official
template (scripts/check_template.py renders that offline). Policy: where a template can keep earlier reasoning through a
kwarg (preserve_thinking, clear_thinking=false, ...: PRESERVE_KWARGS), our serving must set it, so the check also
renders with those kwargs and fails when that keeps more than what the server does by default. A mismatch stops the
run unless REASONING_HISTORY_MODE=warn. Servers: llama.cpp (POST /apply-template), vLLM (POST /tokenize with messages, then
/detokenize), TabbyAPI (POST /v1/token/encode with messages, then /v1/token/decode). Other servers and API providers are
skipped with a log line.
"""
from __future__ import annotations

import json
import os
import urllib.error
import urllib.request

MARK_EARLY = "RHMARK_EARLYTURN_Q7"  # reasoning of a tool-calling turn before the last user message
MARK_EARLY_FINAL = "RHMARK_EARLYFINAL_K3"  # reasoning of that turn's final answer
MARK_LOOP = "RHMARK_TOOLLOOP_Z5"  # reasoning of a turn after the last user message, followed by a tool result
VALUES = ("keep", "tool-turns", "last-turn", "strip")

# Chat-template kwargs that make a template write earlier turns' reasoning back: the set llama-server passes by default
# (its --reasoning-preserve, on unless --no-reasoning-preserve) and scripts/serve_vllm.sh passes to vLLM.
PRESERVE_KWARGS = {"preserve_thinking": True, "preserve_reasoning": True, "clear_thinking": False,
                   "drop_thinking": False, "truncate_history_thinking": False}


def preserve_kwargs_in(template: str) -> list[str]:
    """The PRESERVE_KWARGS names a template reads."""
    import re

    return [k for k in PRESERVE_KWARGS if re.search(rf"\b{k}\b", template)]

# The field the agent sends earlier reasoning back in: the one the server streams it in (Pi echoes it).
FIELD = {"llama.cpp": "reasoning_content", "basalt": "reasoning_content", "cuckoo": "reasoning_content", "tabbyapi": "reasoning_content", "vllm": "reasoning"}

TOOLS = [{"type": "function", "function": {
    "name": "bash", "description": "Run a shell command",
    "parameters": {"type": "object", "properties": {"command": {"type": "string"}}, "required": ["command"]}}}]


def messages(field: str = "reasoning_content", object_args: bool = False) -> list[dict]:
    """A two-user-turn agent conversation, ending on a tool result (the model is about to continue its loop). field may
    name several fields joined by "+" (vLLM hands a message's `reasoning` to the template as both)."""
    def call(cid: str, cmd: str) -> dict:
        args = {"command": cmd}
        return {"id": cid, "type": "function",
                "function": {"name": "bash", "arguments": args if object_args else json.dumps(args)}}

    def r(text: str) -> dict:
        return {f: text for f in field.split("+")}

    return [
        {"role": "system", "content": "You are a coding agent."},
        {"role": "user", "content": "Fix the failing test."},
        {"role": "assistant", "content": "", **r(f"{MARK_EARLY}: run the tests first."),
         "tool_calls": [call("call_rh0001", "pytest -x")]},
        {"role": "tool", "tool_call_id": "call_rh0001", "content": "1 failed: test_foo"},
        {"role": "assistant", "content": "Fixed: foo() returned None.", **r(f"{MARK_EARLY_FINAL}: foo returns None.")},
        {"role": "user", "content": "Now also run the linter."},
        {"role": "assistant", "content": "", **r(f"{MARK_LOOP}: run ruff."),
         "tool_calls": [call("call_rh0002", "ruff check .")]},
        {"role": "tool", "tool_call_id": "call_rh0002", "content": "All checks passed!"},
    ]


def classify(prompt: str) -> tuple[str, dict]:
    seen = {"early": MARK_EARLY in prompt, "early_final": MARK_EARLY_FINAL in prompt, "loop": MARK_LOOP in prompt}
    if all(seen.values()):
        return "keep", seen
    if seen["loop"] and not (seen["early"] or seen["early_final"]):
        return "last-turn", seen
    if seen["loop"] and seen["early"] and not seen["early_final"]:
        return "tool-turns", seen
    if not any(seen.values()):
        return "strip", seen
    return "other", seen


# ---- offline rendering (jinja2, as transformers' apply_chat_template does) ----

def render_jinja(template: str, msgs: list[dict], tools: list[dict] | None = None, bos: str = "", eos: str = "",
                 **kwargs) -> str:
    from datetime import datetime

    from jinja2 import nodes
    from jinja2.ext import Extension, loopcontrols
    from jinja2.sandbox import ImmutableSandboxedEnvironment

    class Generation(Extension):  # transformers' {% generation %} block (marks assistant tokens): render its body
        tags = frozenset({"generation"})

        def parse(self, parser):
            lineno = next(parser.stream).lineno
            body = parser.parse_statements(("name:endgeneration",), drop_needle=True)
            return nodes.Scope(body, lineno=lineno)

    def raise_exception(msg):
        raise ValueError(msg)

    def tojson(x, ensure_ascii=False, indent=None, separators=None, sort_keys=False):
        return json.dumps(x, ensure_ascii=ensure_ascii, indent=indent, separators=separators, sort_keys=sort_keys)

    env = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True, extensions=[loopcontrols, Generation])
    env.filters["tojson"] = tojson
    env.globals["raise_exception"] = raise_exception
    env.globals["strftime_now"] = lambda fmt: datetime.now().astimezone().strftime(fmt)
    return env.from_string(template).render(messages=msgs, tools=tools, bos_token=bos, eos_token=eos,
                                            add_generation_prompt=True, **kwargs)


def render_offline(template: str, field: str = "reasoning_content", **kwargs) -> str:
    """Tool-call arguments as objects first (what HF templates document), then as JSON strings."""
    err = None
    for object_args in (True, False):
        try:
            return render_jinja(template, messages(field, object_args), TOOLS, **kwargs)
        except Exception as e:  # noqa: BLE001
            err = e
    raise err


# ---- against a running server ----

def _post(url: str, body: dict, timeout: float = 120) -> dict:
    req = urllib.request.Request(url, data=json.dumps(body).encode(), headers={
        "Content-Type": "application/json", "Authorization": f"Bearer {os.environ.get('MODEL_API_KEY', 'none')}"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.load(r)


def render_server(server: str, base_url: str, model: str, effort: str | None = None, field: str | None = None,
                  template_kwargs: dict | None = None) -> str:
    """The prompt the server would build for the canned conversation. base_url is the /v1 endpoint. template_kwargs are
    sent as the request's chat_template_kwargs (llama.cpp, vLLM; TabbyAPI's encode endpoint takes none)."""
    root = base_url.rstrip("/").removesuffix("/v1")
    msgs = messages(field or FIELD.get(server, "reasoning_content"))
    extra = {"reasoning_effort": effort} if effort and effort != "default" else {}
    if server in ("llama.cpp", "basalt", "cuckoo"):  # basalt, cuckoo: llama.cpp's /apply-template
        body = {"messages": msgs, "tools": TOOLS, **extra}
        if template_kwargs:
            body["chat_template_kwargs"] = template_kwargs
        return _post(f"{root}/apply-template", body)["prompt"]
    if server == "vllm":
        body = {"model": model, "messages": msgs, "tools": TOOLS, "add_generation_prompt": True}
        if extra or template_kwargs:
            body["chat_template_kwargs"] = {**extra, **(template_kwargs or {})}
        toks = _post(f"{root}/tokenize", body)["tokens"]
        return _post(f"{root}/detokenize", {"model": model, "tokens": toks})["prompt"]
    if server == "tabbyapi":
        if template_kwargs:
            raise NotImplementedError("TabbyAPI's /v1/token/encode takes no template kwargs")
        toks = _post(f"{root}/v1/token/encode", {"text": msgs, "add_bos_token": True, "encode_special_tokens": True})
        return _post(f"{root}/v1/token/decode", {"tokens": toks["tokens"], "decode_special_tokens": True})["text"]
    raise NotImplementedError(server)


def preflight(server: str | None, base_url: str | None, model: str, field: str | None = None) -> str | None:
    """Check the served template's reasoning retention against REASONING_HISTORY. Returns what it saw (None if not
    checked). Raises SystemExit on a mismatch unless REASONING_HISTORY_MODE=warn."""
    expected = (os.environ.get("REASONING_HISTORY") or "unchecked").strip().lower()
    mode = (os.environ.get("REASONING_HISTORY_MODE") or "fail").strip().lower()
    if expected not in (*VALUES, "unchecked"):
        raise SystemExit(f"REASONING_HISTORY={expected!r}: use one of {', '.join(VALUES)} or unchecked")
    if not base_url:
        print(f"Reasoning history: not checked (API provider {server or ''}: its template is not ours to render)")
        return None
    if server not in ("llama.cpp", "basalt", "cuckoo", "vllm", "tabbyapi"):
        print(f"Reasoning history: not checked ({server or 'unknown server'} has no prompt-rendering endpoint here)")
        return None
    effort = os.environ.get("REASONING_EFFORT")
    try:
        field = field or FIELD[server]
        prompt = render_server(server, base_url, model, effort, field)
    except Exception as e:  # noqa: BLE001
        detail = e.read().decode(errors="replace")[:300] if isinstance(e, urllib.error.HTTPError) else ""
        msg = f"Reasoning history: could not render the canned conversation on {server}: {type(e).__name__}: {e} {detail}"
        if expected != "unchecked" and mode != "warn":
            raise SystemExit(msg + " (REASONING_HISTORY_MODE=warn to run anyway)")
        print(msg)
        return None
    observed, seen = classify(prompt)
    print(f"Reasoning history: {observed} (expected {expected}; earlier reasoning sent as {field}; markers seen: "
          f"{', '.join(k for k, v in seen.items() if v) or 'none'})")
    problems = []
    if expected != "unchecked" and observed != expected:
        problems.append(f"the served chat template gives '{observed}' but the row expects '{expected}'")
    # Policy (2026-12-24): wherever the template can keep earlier reasoning (preserve_thinking or an equivalent kwarg),
    # our serving must have it on. Render again with those kwargs: if that keeps more, the server isn't setting them.
    if observed != "keep":
        try:
            forced = classify(render_server(server, base_url, model, effort, field, PRESERVE_KWARGS))[0]
        except Exception:  # noqa: BLE001  (TabbyAPI, or a server that refuses the kwargs)
            forced = None
        if forced == "keep":
            problems.append(f"the template keeps earlier reasoning with {json.dumps(PRESERVE_KWARGS)} but our serving "
                            f"does not set it (llama-server: --chat-template-kwargs / --reasoning-preserve; vLLM: "
                            f"--default-chat-template-kwargs, see scripts/serve_vllm.sh)")
    if problems:
        msg = (f"REASONING HISTORY MISMATCH: {'; '.join(problems)}. Earlier assistant reasoning would be "
               f"{'dropped' if observed in ('strip', 'last-turn', 'tool-turns', 'other') else 'kept'} in the agent's prompts. Fix the "
               f"template (LLAMA_CHAT_TEMPLATE / the server's chat template), its kwargs, or the row's REASONING_HISTORY; "
               f"REASONING_HISTORY_MODE=warn runs anyway.\nEnd of the rendered prompt:\n{prompt[-1500:]}")
        if mode == "warn":
            print("WARNING " + msg)
        else:
            raise SystemExit(msg)
    return observed
