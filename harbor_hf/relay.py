"""Loopback model relay for agents running inside an HF sandbox (codex). Stdlib only.

Started by harbor_hf.hf_jobs before Landlock confinement, so it alone can reach the model host:

    python3 relay.py PORT UPSTREAM_HOST MODEL BILL_TO TOKEN_FILE

- Holds the token: read from TOKEN_FILE, which it deletes; the process is non-dumpable, so
  other processes (even root without CAP_SYS_PTRACE) can't read its environ or memory.
- Forwards only /v1/* to https://UPSTREAM_HOST, adds the token and X-HF-Bill-To, pins `model`.
- Translates OpenAI Responses requests (POST /v1/responses, what codex speaks) into Chat
  Completions on the upstream: the HF router's /v1/responses rejects bodies over ~100 KB,
  and codex resends the whole conversation every turn. The answer is streamed back as
  Responses SSE events (response.created, output_text deltas, output_item.done for messages,
  function calls and reasoning, response.completed with usage). codex's `namespace` tools (MCP
  servers as mcp__<server>, sub-agents) become functions named <namespace>__<tool>; calls are
  returned as function_call items with `namespace` + `name`, as codex expects.
- Keeps the model's reasoning across turns, as the Responses API does for reasoning models: the
  reasoning streamed back (`reasoning_content` / `reasoning` deltas) is returned to codex as a
  reasoning item carrying the full text (`content` and `encrypted_content`, which codex stores and
  sends back verbatim, plus a `summary`), and every reasoning item codex sends back is attached to
  the following assistant message as `reasoning_content` and `reasoning`, the fields the
  providers' chat templates read. Whether earlier turns' reasoning reaches the model is then up to
  the model's own chat template, as with its native API.
- Frontier APIs (HF_RELAY_API=anthropic-messages | openai-responses, harbor_hf/frontier.py): the upstream is
  api.anthropic.com or api.openai.com with the provider's own key (x-api-key + anthropic-version for Anthropic, Bearer for
  OpenAI; no X-HF-Bill-To). Only POST /v1/messages or /v1/responses is forwarded, unconverted, with the model and effort
  pinned; every call is priced from its usage (PRICES) against a hard spend cap shared by all relays of the run
  (HF_RELAY_MAX_USD, HF_RELAY_SPEND_FILE, class Ledger). Over the cap a call gets a 402 carrying SPEND_MARK.
"""

import base64
import ctypes
import fcntl
import http.client
import http.server
import json
import os
import ssl
import sys
import time
import uuid

# Set by main() from argv (the module is also imported by tests for its pure functions).
PORT, UPSTREAM, MODEL, BILL, TOKEN = 0, "", "", "", ""
CTX = ssl.create_default_context()


def _upstream(method, path, body, accept="application/json", extra=None):
    if API:  # frontier API: the provider's own auth, never the HF token's Bearer or X-HF-Bill-To
        h = frontier_headers(API, TOKEN, extra or {})
        h.update({"Accept-Encoding": "identity", "Content-Type": "application/json", "Accept": accept})
    else:
        h = {"Authorization": "Bearer " + TOKEN, "Accept-Encoding": "identity",
             "Content-Type": "application/json", "Accept": accept}
        if BILL:
            h["X-HF-Bill-To"] = BILL
    if UPSTREAM.startswith("http://"):  # local tests only
        host, _, port = UPSTREAM[7:].partition(":")
        c = http.client.HTTPConnection(host, int(port or 80), timeout=900)
    else:
        c = http.client.HTTPSConnection(UPSTREAM, 443, context=CTX, timeout=900)
    c.request(method, path, body=body, headers=h)
    return c, c.getresponse()


# ----------------------------------------------------------- Responses -> Chat request

def _text(content):
    """Responses content (str or parts) -> chat content (str, or parts when images)."""
    if isinstance(content, str):
        return content
    parts, has_image = [], False
    for p in content or []:
        t = p.get("type")
        if t in ("input_text", "output_text", "text", "summary_text"):
            parts.append({"type": "text", "text": p.get("text", "")})
        elif t == "input_image":
            url = p.get("image_url") or (p.get("image") or {}).get("url")
            if url and TEXT_ONLY:
                STATS["images_dropped"] = STATS.get("images_dropped", 0) + 1
                parts.append({"type": "text", "text": TEXT_ONLY_NOTE})
            elif url:
                parts.append({"type": "image_url", "image_url": {"url": url}})
                has_image = True
        elif t == "refusal":
            parts.append({"type": "text", "text": p.get("refusal", "")})
    if has_image:
        return parts
    return "".join(p["text"] for p in parts)


def _output_text(out):
    if isinstance(out, str):
        return out
    if isinstance(out, list):
        return _text(out)
    if isinstance(out, dict):
        return out.get("content") if isinstance(out.get("content"), str) else json.dumps(out)
    return json.dumps(out)


# HF_RELAY_TEXT_ONLY=1: for text-only models (e.g. Amazon-FMR/Ergo: the router refuses image input
# for it on every provider), images codex attaches (view_image) are replaced by a short note.
TEXT_ONLY = os.environ.get("HF_RELAY_TEXT_ONLY") == "1"
TEXT_ONLY_NOTE = "[image not shown: this model accepts text input only]"

ENC_PREFIX = "hfrelay-v1:"
# HF_RELAY_REASONING_PASSBACK=0 drops the reasoning codex sends back (an A/B control that keeps
# every other relay fix, e.g. the SSE heartbeat); the default passes it back.
PASSBACK = os.environ.get("HF_RELAY_REASONING_PASSBACK", "1") != "0"
# HF_RELAY_MLX=1 (an mlx_lm.server upstream, docs/MLX.md): mlx_lm.server streams reasoning as `reasoning`, which Pi
# sends back in that field, but hands messages to the chat template unchanged, and templates read `reasoning_content`;
# it also ignores a top-level reasoning_effort (only chat_template_kwargs reach the template). mlx_request() gives each
# assistant message both fields (as vLLM does) and moves reasoning_effort into chat_template_kwargs.
MLX = os.environ.get("HF_RELAY_MLX") == "1"


def mlx_request(req):
    for m in req.get("messages") or []:
        if isinstance(m, dict) and m.get("role") == "assistant":
            r = m.get("reasoning_content") or m.get("reasoning")
            if r:
                m["reasoning_content"] = m["reasoning"] = r
    effort = req.pop("reasoning_effort", None)
    if effort:
        req.setdefault("chat_template_kwargs", {}).setdefault("reasoning_effort", effort)
    return req


def _reasoning_text(item):
    """The full reasoning text of a Responses reasoning item (ours, or one with readable content)."""
    enc = item.get("encrypted_content") or ""
    if enc.startswith(ENC_PREFIX):
        return base64.b64decode(enc[len(ENC_PREFIX):]).decode("utf-8", "replace")
    parts = [p.get("text", "") for p in item.get("content") or [] if isinstance(p, dict)]
    if not any(parts):
        parts = [p.get("text", "") for p in item.get("summary") or [] if isinstance(p, dict)]
    return "".join(parts)


def to_chat(req):
    msgs = []
    if req.get("instructions"):
        msgs.append({"role": "system", "content": req["instructions"]})
    items = req.get("input")
    if isinstance(items, str):
        items = [{"type": "message", "role": "user", "content": items}]
    pending = None  # assistant message collecting text + tool calls
    reasoning = []  # reasoning items waiting for the assistant message they precede

    def new_assistant(content):
        msg = {"role": "assistant", "content": content}
        if reasoning:
            text = "\n\n".join(r for r in reasoning if r)
            if text and PASSBACK:
                msg["reasoning_content"] = msg["reasoning"] = text
            reasoning.clear()
        msgs.append(msg)
        return msg

    for it in items or []:
        t = it.get("type", "message")
        if t == "reasoning":
            reasoning.append(_reasoning_text(it))
            continue
        if t == "message":
            role = it.get("role", "user")
            role = "system" if role == "developer" else role
            content = _text(it.get("content"))
            if role == "assistant":
                if pending is None or pending.get("_closed") or reasoning:
                    pending = new_assistant("")
                pending["content"] = (pending["content"] or "") + (content if isinstance(content, str) else "")
                continue
            pending = None
            if role == "system" and msgs and msgs[-1]["role"] == "system" and isinstance(content, str):
                msgs[-1]["content"] += "\n\n" + content
            else:
                msgs.append({"role": role, "content": content})
        elif t in ("function_call", "custom_tool_call"):
            if pending is None or pending.get("_closed") or reasoning:
                pending = new_assistant(None)
            args = it.get("arguments") if t == "function_call" else json.dumps({"input": it.get("input", "")})
            name = it.get("name")
            if it.get("namespace"):
                name = f"{it['namespace']}__{name}"
            pending.setdefault("tool_calls", []).append({
                "id": it.get("call_id") or it.get("id"), "type": "function",
                "function": {"name": name, "arguments": args or "{}"}})
        elif t in ("function_call_output", "custom_tool_call_output"):
            if pending is not None:
                pending["_closed"] = True
            msgs.append({"role": "tool", "tool_call_id": it.get("call_id"),
                         "content": _output_text(it.get("output"))})
        # web_search_call etc.: not replayed to the chat API
    for m in msgs:
        m.pop("_closed", None)
        if m["role"] == "assistant" and m.get("content") == "" and m.get("tool_calls"):
            m["content"] = None
    # tool messages must follow an assistant message with that call id; drop orphans
    known, clean = set(), []
    for m in msgs:
        if m["role"] == "assistant":
            known |= {c["id"] for c in m.get("tool_calls", [])}
        if m["role"] == "tool" and m["tool_call_id"] not in known:
            m = {"role": "user", "content": f"[tool output]\n{m['content']}"}
        clean.append(m)
    tools = []
    namespaced = {}  # flat chat name -> (namespace, tool name)
    flat_tools = []
    for tool in req.get("tools") or []:
        if tool.get("type") == "namespace":
            # codex groups MCP servers (mcp__<server>) and sub-agent tools in namespaces; the
            # chat API has none, so expose "<namespace>__<tool>" and map calls back.
            for sub in tool.get("tools") or []:
                flat = f"{tool['name']}__{sub.get('name')}"
                namespaced[flat] = (tool["name"], sub.get("name"))
                flat_tools.append(dict(sub, name=flat))
        else:
            flat_tools.append(tool)
    for tool in flat_tools:
        if tool.get("type") == "function":
            tools.append({"type": "function", "function": {
                "name": tool["name"], "description": tool.get("description", ""),
                "parameters": tool.get("parameters") or {"type": "object", "properties": {}}}})
        elif tool.get("type") == "custom":  # freeform tools: one string argument
            tools.append({"type": "function", "function": {
                "name": tool["name"], "description": tool.get("description", ""),
                "parameters": {"type": "object", "properties": {"input": {"type": "string"}},
                               "required": ["input"]}}})
    body = {"model": MODEL or req.get("model"), "messages": clean, "stream": True,
            "stream_options": {"include_usage": True}}
    if tools:
        body["tools"] = tools
        body["tool_choice"] = req.get("tool_choice") if isinstance(req.get("tool_choice"), str) else "auto"
        if "parallel_tool_calls" in req:
            body["parallel_tool_calls"] = req["parallel_tool_calls"]
    effort = (req.get("reasoning") or {}).get("effort")
    if effort:
        body["reasoning_effort"] = effort
    if req.get("max_output_tokens"):
        body["max_tokens"] = req["max_output_tokens"]
    for k in ("temperature", "top_p"):
        if k in req:
            body[k] = req[k]
    custom = {t["name"] for t in flat_tools if t.get("type") == "custom"}
    return body, custom, namespaced


# ------------------------------------------------------- frontier APIs (HF_RELAY_API, harbor_hf/frontier.py)
# HF_RELAY_API=anthropic-messages | openai-responses: the upstream is the provider's own API, reached with its own key (the
# token file), never the HF router. Requests go through unconverted (Pi speaks these APIs natively); the relay only pins the
# model and the effort, and for Anthropic adds the thinking-binding control below. Every call is priced from its own usage
# and counted against a hard spend cap shared by all the relays of a run (HF_RELAY_MAX_USD, HF_RELAY_SPEND_FILE).
API = os.environ.get("HF_RELAY_API", "")
FRONTIER_HOSTS = {"anthropic-messages": "api.anthropic.com", "openai-responses": "api.openai.com"}
FRONTIER_PATHS = {"anthropic-messages": "/v1/messages", "openai-responses": "/v1/responses"}
ANTHROPIC_VERSION = "2023-06-01"
# Opus 5.6 binds each thinking block to the conversation before it: a request whose earlier history changed fails with a 400
# unless it opts into dropping the blocks that no longer match. Pi's compaction keeps the most recent turns verbatim after a
# summary (keep-tail compaction), which changes the prefix of those turns' thinking blocks; with "drop_block" the API drops
# exactly those blocks (reported in input_transformations) and keeps every block produced since. Append-only turns lose
# nothing. docs: model-migration "Breaking change 3" (keep-tail compaction: strip the retained turns' thinking, or drop_block).
THINKING_BINDING_BETA = "thinking-binding-controls-2026-08-01"
EFFORT = os.environ.get("HF_RELAY_EFFORT", "")
MAX_USD = float(os.environ.get("HF_RELAY_MAX_USD") or 0)
SPEND_FILE = os.environ.get("HF_RELAY_SPEND_FILE", "")
SPEND_MARK = "HF_RELAY_SPEND_CAP"  # in the refusal's message: harbor_hf/pi_agent.py and evals/api/ab_pi.py stop on it
DEFAULT_MAX_OUT = 128000

# USD per million tokens (list prices, user 2027-01-02). Opus 5.6: cache writes 1.25x input for the 5-minute TTL (Pi's
# default) and 2x for the 1-hour TTL. GPT-6.3-Astra: a request with more than 272k input tokens is priced at $16 / $60 in
# full; the user gave no long-context cached / cache-write rates, so they are doubled too (over-counts, never under).
PRICES = {
    "claude-opus-5-6": {"input": 4.0, "cache_read": 0.20, "cache_write_5m": 5.0, "cache_write_1h": 8.0, "output": 20.0},
    "gpt-6.3-astra": {"input": 8.0, "cache_read": 0.40, "cache_write": 10.0, "output": 40.0, "long_above": 272000,
                      "long": {"input": 16.0, "cache_read": 0.80, "cache_write": 20.0, "output": 60.0}},
}
USAGE_KEYS = ("input", "cache_read", "cache_write", "cache_write_5m", "cache_write_1h", "output")


def frontier_headers(api, token, client_headers):
    """Upstream auth for a frontier API. Anthropic: x-api-key and anthropic-version (no Bearer), the client's anthropic-beta
    features plus the thinking-binding control. OpenAI: Bearer."""
    if api == "anthropic-messages":
        betas = [b.strip() for b in (client_headers.get("anthropic-beta") or "").split(",") if b.strip()]
        if THINKING_BINDING_BETA not in betas:
            betas.append(THINKING_BINDING_BETA)
        return {"x-api-key": token, "anthropic-version": ANTHROPIC_VERSION, "anthropic-beta": ",".join(betas)}
    return {"Authorization": "Bearer " + token}


def anthropic_request(req, model, effort):
    """The Messages request as sent upstream, and notes on what changed. Opus 5.6's thinking is adaptive and always on:
    `disabled` and `budget_tokens` are 400s, so any such setting becomes adaptive; effort goes in output_config; sampling
    parameters (400 on this model) are dropped. History is never touched."""
    notes = []
    req = dict(req)
    if model:
        req["model"] = model
    th = req.get("thinking") if isinstance(req.get("thinking"), dict) else {}
    if th.get("type") not in (None, "adaptive") or "budget_tokens" in th:
        notes.append(f"thinking {th.get('type')} -> adaptive")
    thinking = {"type": "adaptive", "block_binding": {"prefix_mismatch_behavior": "drop_block"}}
    if th.get("display"):
        thinking["display"] = th["display"]
    req["thinking"] = thinking
    if effort:
        oc = dict(req.get("output_config") or {})
        if oc.get("effort") not in (None, effort):
            notes.append(f"effort {oc.get('effort')} -> {effort}")
        oc["effort"] = effort
        req["output_config"] = oc
    for k in ("temperature", "top_p", "top_k"):
        if k in req:
            notes.append(f"dropped {k}")
            req.pop(k)
    return req, notes


def openai_request(req, model, effort):
    """The Responses request as sent upstream (no conversion): model and reasoning effort pinned, nothing stored on
    OpenAI's side (store false), so the reasoning comes back encrypted for Pi to send back (include)."""
    notes = []
    req = dict(req)
    if model:
        req["model"] = model
    if effort:
        r = dict(req.get("reasoning") or {})
        if r.get("effort") not in (None, effort):
            notes.append(f"effort {r.get('effort')} -> {effort}")
        r["effort"] = effort
        req["reasoning"] = r
    if req.get("store") is not False:
        notes.append("store -> false")
    req["store"] = False
    inc = list(req.get("include") or [])
    if "reasoning.encrypted_content" not in inc:
        inc.append("reasoning.encrypted_content")
    req["include"] = inc
    return req, notes


def norm_usage(api, u):
    """Provider usage -> {input (uncached), cache_read, cache_write[_5m/_1h], output} token counts."""
    u = u or {}
    if api == "anthropic-messages":
        cc = u.get("cache_creation") or {}
        w1h = cc.get("ephemeral_1h_input_tokens") or 0
        w = u.get("cache_creation_input_tokens") or 0
        return {"input": u.get("input_tokens") or 0, "cache_read": u.get("cache_read_input_tokens") or 0,
                "cache_write_5m": max(w - w1h, 0), "cache_write_1h": w1h, "output": u.get("output_tokens") or 0}
    d = u.get("input_tokens_details") or {}
    cached, write = d.get("cached_tokens") or 0, d.get("cache_write_tokens") or 0
    return {"input": max((u.get("input_tokens") or 0) - cached - write, 0), "cache_read": cached, "cache_write": write,
            "output": u.get("output_tokens") or 0}


def call_cost(model, usage):
    """USD for one call's normalized usage at PRICES[model]."""
    p = PRICES[model]
    total_in = sum(usage.get(k, 0) for k in USAGE_KEYS if k != "output")
    if "long_above" in p and total_in > p["long_above"]:
        p = dict(p, **p["long"])
    usd = usage.get("input", 0) * p["input"] + usage.get("cache_read", 0) * p["cache_read"] + usage.get("output", 0) * p["output"]
    usd += usage.get("cache_write", 0) * p.get("cache_write", p["input"])
    usd += usage.get("cache_write_5m", 0) * p.get("cache_write_5m", p.get("cache_write", p["input"]))
    usd += usage.get("cache_write_1h", 0) * p.get("cache_write_1h", p.get("cache_write", p["input"]))
    return usd / 1e6


def worst_case_cost(model, body_bytes, max_out):
    """An upper bound on one call's cost before it is sent: every input token (at most one per 3 bytes of the request) at
    the dearest input rate, and the full output cap at the dearest output rate."""
    p = PRICES[model]
    tiers = [p] + ([p["long"]] if "long" in p else [])
    rate_in = max(max(t.get(k, 0) for k in ("input", "cache_write", "cache_write_5m", "cache_write_1h")) for t in tiers)
    rate_out = max(t["output"] for t in tiers)
    return (body_bytes / 3 * rate_in + (max_out or DEFAULT_MAX_OUT) * rate_out) / 1e6


def _alive(pid):
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True


class Ledger:
    """The run's spend, in a JSON file shared by every relay of the run (one per trial), under an exclusive lock:
    {"spent_usd", "calls", "by_model": {model: {"usd", "calls", <usage>}}, "reserved": {id: [pid, usd]}, "refused"}.
    A call is let through only if the spend so far, the calls in flight (each at its worst case) and this call's worst case
    stay within the cap, so the cap holds even with many calls at once. Reservations of dead relays are dropped.
    Each settled call is also appended to <file>.log (JSON lines: time, model, usage, cost, running total)."""

    def __init__(self, path, cap):
        self.path, self.cap = path, float(cap)

    def _update(self, fn):
        with open(self.path + ".lock", "a") as lk:
            fcntl.flock(lk, fcntl.LOCK_EX)
            try:
                with open(self.path) as f:
                    d = json.load(f)
            except (OSError, ValueError):
                d = {}
            d.setdefault("spent_usd", 0.0)
            d.setdefault("calls", 0)
            d.setdefault("refused", 0)
            d.setdefault("by_model", {})
            d["reserved"] = {k: v for k, v in (d.get("reserved") or {}).items() if _alive(v[0])}
            d["cap_usd"] = self.cap
            out = fn(d)
            with open(self.path + ".tmp", "w") as f:
                json.dump(d, f)
            os.replace(self.path + ".tmp", self.path)
            return out

    def reserve(self, rid, usd):
        """(True, state) and the call is reserved, or (False, state) when it could take the run past the cap."""
        def fn(d):
            inflight = sum(v[1] for v in d["reserved"].values())
            if d["spent_usd"] + inflight + usd > self.cap:
                d["refused"] += 1
                return False, {"spent": d["spent_usd"], "inflight": inflight, "call": usd, "cap": self.cap}
            d["reserved"][rid] = [os.getpid(), usd]
            return True, {"spent": d["spent_usd"], "inflight": inflight + usd, "cap": self.cap}
        return self._update(fn)

    def settle(self, rid, model, usd, usage):
        def fn(d):
            d["reserved"].pop(rid, None)
            d["spent_usd"] += usd
            d["calls"] += 1
            m = d["by_model"].setdefault(model, {"usd": 0.0, "calls": 0})
            m["usd"] += usd
            m["calls"] += 1
            for k, v in (usage or {}).items():
                m[k] = m.get(k, 0) + v
            return d["spent_usd"]
        total = self._update(fn)
        try:
            with open(self.path + ".log", "a") as f:
                f.write(json.dumps({"t": round(time.time(), 1), "model": model, "usage": usage, "usd": round(usd, 6),
                                    "total_usd": round(total, 6), "cap_usd": self.cap}) + "\n")
        except OSError:
            pass
        return total

    def release(self, rid):
        self._update(lambda d: d["reserved"].pop(rid, None))


def refusal(api, state):
    """(status, body) of the answer to a call the cap refuses: 402 with the provider's error shape. Pi does not retry it
    ("out of budget" is in its non-retryable list, and x-should-retry: false); the agent wrappers stop the trial or task on
    SPEND_MARK as an infrastructure stop, not the model's answer."""
    msg = (f"{SPEND_MARK}: the run's spend cap is reached (spent USD {state['spent']:.2f}, in flight USD "
           f"{state['inflight']:.2f}, this call up to USD {state['call']:.2f}, cap USD {state['cap']:.2f}); out of budget. "
           "An infrastructure stop, not a model failure.")
    if api == "anthropic-messages":
        body = {"type": "error", "error": {"type": "billing_error", "message": msg}}
    else:
        body = {"error": {"message": msg, "type": "insufficient_quota", "code": "hf_relay_spend_cap"}}
    return 402, json.dumps(body).encode()


class UsageStream:
    """Reads a streamed (SSE) or plain JSON answer as it passes through, unchanged, for its usage: Anthropic's
    message_start / message_delta / message_stop, OpenAI's response.completed / incomplete / failed."""

    def __init__(self, api):
        self.api, self.buf, self.raw, self.usage, self.done, self.dropped, self.sse = api, b"", {}, None, False, 0, None

    def feed(self, chunk):
        if self.sse is False:
            self.buf += chunk
            return
        self.buf += chunk
        if self.sse is None and self.buf.lstrip()[:1] in (b"{", b"["):
            self.sse = False
            return
        self.sse = True
        while b"\n" in self.buf:
            line, self.buf = self.buf.split(b"\n", 1)
            line = line.strip()
            if line.startswith(b"data:"):
                try:
                    self._event(json.loads(line[5:].strip()))
                except ValueError:
                    pass

    def close(self):
        if self.sse is False:
            try:
                d = json.loads(self.buf)
            except ValueError:
                return
            u = d.get("usage") or (d.get("response") or {}).get("usage")
            if u:
                self.raw, self.usage, self.done = dict(u), norm_usage(self.api, u), True

    def _event(self, ev):
        t = ev.get("type")
        if self.api == "anthropic-messages":
            if t == "message_start":
                m = ev.get("message") or {}
                self.raw = dict(m.get("usage") or {})
                self.dropped += sum(1 for x in m.get("input_transformations") or [] if x.get("type") == "thinking_dropped")
            elif t == "message_delta" and ev.get("usage"):
                self.raw.update({k: v for k, v in ev["usage"].items() if v is not None})
            elif t in ("message_stop", "error"):
                self.done = True
            if self.raw:
                self.usage = norm_usage(self.api, self.raw)
        elif t in ("response.completed", "response.incomplete", "response.failed") or t == "error":
            u = (ev.get("response") or {}).get("usage")
            if u:
                self.raw, self.usage = dict(u), norm_usage(self.api, u)
            self.done = True


LEDGER = None  # main(): Ledger(SPEND_FILE, MAX_USD) in frontier mode


# ------------------------------------------------------------------ the relay server

HEARTBEAT_SEC = float(os.environ.get("HF_RELAY_HEARTBEAT_SEC", "5"))
STATS_PATH = os.environ.get("HF_RELAY_STATS", "/logs/agent/relay-stats.json")
STATS = {"requests": 0, "assistant_messages": 0, "assistant_with_reasoning": 0,
         "reasoning_chars_sent": 0, "reasoning_chars_received": 0}


def _dump_error(body, status, err):
    """Keep the first few rejected upstream requests next to the stats (task data: private logs)."""
    STATS["upstream_errors"] = STATS.get("upstream_errors", 0) + 1
    n = STATS["upstream_errors"]
    if n > 3:
        return
    try:
        with open(os.path.join(os.path.dirname(STATS_PATH), f"relay-error-{n}.json"), "w") as f:
            json.dump({"status": status, "response": err.decode("utf-8", "replace")[:4000],
                       "request": body}, f)
    except OSError:
        pass


def _record(body, received_chars):
    """Per-run counters (collected with the agent logs): is reasoning being passed back?"""
    asst = [m for m in body["messages"] if m["role"] == "assistant"]
    STATS["requests"] += 1
    STATS["assistant_messages"] = len(asst)
    STATS["assistant_with_reasoning"] = sum(1 for m in asst if m.get("reasoning_content"))
    STATS["reasoning_chars_sent"] = sum(len(m.get("reasoning_content") or "") for m in asst)
    STATS["reasoning_chars_received"] += received_chars
    _write_stats()


def _write_stats():
    try:
        with open(STATS_PATH + ".tmp", "w") as f:
            json.dump(STATS, f)
        os.replace(STATS_PATH + ".tmp", STATS_PATH)
    except OSError:
        pass

class Handler(http.server.BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *a):
        pass

    def _send_chunk(self, data: bytes):
        self.wfile.write(b"%x\r\n%s\r\n" % (len(data), data))
        self.wfile.flush()

    def _event(self, etype, **payload):
        payload["type"] = etype
        self._send_chunk(f"event: {etype}\ndata: {json.dumps(payload)}\n\n".encode())

    def _passthrough(self, body):
        try:
            c, r = _upstream(self.command, self.path, body, self.headers.get("Accept", "*/*"))
        except Exception as e:
            self.send_error(502, str(e)[:200])
            return
        self.send_response(r.status)
        for k, v in r.getheaders():
            if k.lower() not in ("transfer-encoding", "connection", "content-length", "content-encoding"):
                self.send_header(k, v)
        self.send_header("Transfer-Encoding", "chunked")
        self.end_headers()
        try:
            while chunk := r.read1(65536):
                self._send_chunk(chunk)
            self.wfile.write(b"0\r\n\r\n")
            self.wfile.flush()
        finally:
            c.close()

    def _responses(self, req):
        chat, custom, namespaced = to_chat(req)
        try:
            c, r = _upstream("POST", "/v1/chat/completions", json.dumps(chat).encode(), "text/event-stream")
        except Exception as e:
            self.send_error(502, str(e)[:200])
            return
        if r.status != 200:
            err = r.read()
            c.close()
            _dump_error(chat, r.status, err)
            self.send_response(r.status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(err)))
            self.end_headers()
            self.wfile.write(err)
            return
        rid = "resp_" + uuid.uuid4().hex
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Transfer-Encoding", "chunked")
        self.end_headers()
        base = {"id": rid, "object": "response", "model": req.get("model"), "status": "in_progress",
                "output": []}
        self._event("response.created", response=base)
        text, reasoning, calls, usage, finish = [], [], {}, {}, None
        last_event = [time.monotonic()]
        msg_id = "msg_" + uuid.uuid4().hex
        msg_started = False
        buf = b""
        try:
            while chunk := r.read1(65536):
                buf += chunk
                while b"\n" in buf:
                    line, buf = buf.split(b"\n", 1)
                    line = line.strip()
                    if not line.startswith(b"data:"):
                        continue
                    data = line[5:].strip()
                    if data == b"[DONE]":
                        continue
                    try:
                        ev = json.loads(data)
                    except ValueError:
                        continue
                    if ev.get("usage"):
                        usage = ev["usage"]
                    for ch in ev.get("choices") or []:
                        d = ch.get("delta") or {}
                        finish = ch.get("finish_reason") or finish
                        rc = d.get("reasoning_content") or d.get("reasoning")
                        if rc:
                            reasoning.append(rc)
                        if d.get("content"):
                            if not msg_started:
                                msg_started = True
                                self._event("response.output_item.added", output_index=0, item={
                                    "type": "message", "id": msg_id, "role": "assistant",
                                    "status": "in_progress", "content": []})
                            text.append(d["content"])
                            self._event("response.output_text.delta", item_id=msg_id, output_index=0,
                                        content_index=0, delta=d["content"])
                        for tc in d.get("tool_calls") or []:
                            slot = calls.setdefault(tc.get("index", 0), {"id": None, "name": "", "args": []})
                            if tc.get("id"):
                                slot["id"] = tc["id"]
                            fn = tc.get("function") or {}
                            if fn.get("name"):
                                slot["name"] += fn["name"]
                            if fn.get("arguments"):
                                slot["args"].append(fn["arguments"])
                    # Reasoning and tool-call arguments aren't streamed to codex as they arrive, so
                    # keep its stream alive on every upstream event: codex drops a stream after
                    # stream_idle_timeout_ms (300 s) without one, and a long tool call (e.g. a
                    # script that writes a document) can stream its arguments for longer.
                    now = time.monotonic()
                    if now - last_event[0] >= HEARTBEAT_SEC:
                        last_event[0] = now
                        self._event("response.in_progress", response=base)
        finally:
            c.close()
        _record(chat, sum(len(r) for r in reasoning))
        out = []
        if reasoning:
            full = "".join(reasoning)
            out.append({"type": "reasoning", "id": "rs_" + uuid.uuid4().hex,
                        "summary": [{"type": "summary_text", "text": full}],
                        "content": [{"type": "reasoning_text", "text": full}],
                        "encrypted_content": ENC_PREFIX + base64.b64encode(full.encode()).decode()})
        if text:
            out.append({"type": "message", "id": msg_id, "role": "assistant", "status": "completed",
                        "content": [{"type": "output_text", "text": "".join(text), "annotations": []}]})
        for _, slot in sorted(calls.items()):
            args = "".join(slot["args"]) or "{}"
            cid = slot["id"] or "call_" + uuid.uuid4().hex
            if slot["name"] in custom:  # freeform tool: unwrap {"input": ...}
                try:
                    inp = json.loads(args).get("input", args)
                except (ValueError, AttributeError):
                    inp = args
                out.append({"type": "custom_tool_call", "id": "ctc_" + uuid.uuid4().hex,
                            "call_id": cid, "name": slot["name"], "input": inp, "status": "completed"})
            else:
                item = {"type": "function_call", "id": "fc_" + uuid.uuid4().hex, "call_id": cid,
                        "name": slot["name"], "arguments": args, "status": "completed"}
                if slot["name"] in namespaced:
                    item["namespace"], item["name"] = namespaced[slot["name"]]
                out.append(item)
        for i, item in enumerate(out):
            self._event("response.output_item.done", output_index=i, item=item)
        pt = usage.get("prompt_tokens", 0)
        ct = usage.get("completion_tokens", 0)
        u = {"input_tokens": pt,
             "input_tokens_details": {"cached_tokens": (usage.get("prompt_tokens_details") or {}).get("cached_tokens", 0) or 0},
             "output_tokens": ct,
             "output_tokens_details": {"reasoning_tokens": (usage.get("completion_tokens_details") or {}).get("reasoning_tokens", 0) or 0},
             "total_tokens": usage.get("total_tokens", pt + ct)}
        status = "incomplete" if finish == "length" and not calls else "completed"
        done = dict(base, status=status, output=out, usage=u)
        if status == "incomplete":
            done["incomplete_details"] = {"reason": "max_output_tokens"}
            self._event("response.incomplete", response=done)
        else:
            self._event("response.completed", response=done)
        self.wfile.write(b"0\r\n\r\n")
        self.wfile.flush()

    def _frontier(self, req):
        """One call to a frontier API: shaped (anthropic_request / openai_request), checked against the spend cap, then
        streamed back unchanged while its usage is read; settled in the ledger at its priced cost."""
        shape = anthropic_request if API == "anthropic-messages" else openai_request
        up, notes = shape(req, MODEL, EFFORT)
        body = json.dumps(up).encode()
        model = up.get("model") or MODEL
        worst = worst_case_cost(model, len(body), up.get("max_tokens") or up.get("max_output_tokens"))
        rid = f"{os.getpid()}-{uuid.uuid4().hex}"
        ok, state = LEDGER.reserve(rid, worst)
        if not ok:
            status, err = refusal(API, state)
            STATS["spend_refused"] = STATS.get("spend_refused", 0) + 1
            _write_stats()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("x-should-retry", "false")
            self.send_header("Content-Length", str(len(err)))
            self.end_headers()
            self.wfile.write(err)
            return
        extra = {"anthropic-beta": self.headers.get("anthropic-beta", "")}
        try:
            c, r = _upstream("POST", FRONTIER_PATHS[API], body, self.headers.get("Accept", "text/event-stream"), extra)
        except Exception as e:
            LEDGER.release(rid)
            self.send_error(502, str(e)[:200])
            return
        seen = UsageStream(API)
        try:
            self.send_response(r.status)
            for k, v in r.getheaders():
                if k.lower() not in ("transfer-encoding", "connection", "content-length", "content-encoding"):
                    self.send_header(k, v)
            self.send_header("Transfer-Encoding", "chunked")
            self.end_headers()
            while chunk := r.read1(65536):
                seen.feed(chunk)
                self._send_chunk(chunk)
            self.wfile.write(b"0\r\n\r\n")
            self.wfile.flush()
        finally:
            c.close()
            seen.close()
            usd = call_cost(model, seen.usage) if seen.usage else 0.0
            if seen.usage and not seen.done:  # cut off mid-answer: charge the worst case, never less than was used
                usd = max(usd, worst)
            total = LEDGER.settle(rid, model, usd, seen.usage)
            STATS["requests"] += 1
            STATS["spend_usd"] = round(total, 6)
            STATS["thinking_dropped"] = STATS.get("thinking_dropped", 0) + seen.dropped
            for n in notes:
                STATS.setdefault("request_changes", {})[n] = STATS.setdefault("request_changes", {}).get(n, 0) + 1
            if r.status != 200:
                STATS["upstream_errors"] = STATS.get("upstream_errors", 0) + 1
            _write_stats()

    def handle_one(self):
        if not self.path.startswith("/v1/"):
            self.send_error(403)
            return
        n = int(self.headers.get("Content-Length") or 0)
        body = self.rfile.read(n) if n else None
        req = None
        if body:
            try:
                req = json.loads(body)
            except ValueError:
                req = None
        if API:  # frontier API: only its own endpoint, nothing else reaches the provider on this key
            if self.command == "POST" and self.path.split("?")[0] == FRONTIER_PATHS[API] and isinstance(req, dict):
                self._frontier(req)
            else:
                self.send_error(403)
            return
        if self.command == "POST" and self.path.split("?")[0] == "/v1/responses" and isinstance(req, dict):
            self._responses(req)
            return
        if isinstance(req, dict) and "model" in req and MODEL:
            req["model"] = MODEL
            if MLX:
                mlx_request(req)
            body = json.dumps(req).encode()
        self._passthrough(body)

    do_POST = do_GET = handle_one


def check_frontier(api, upstream, model, max_usd, spend_file):
    """Why a frontier relay must not start (None: it may). The host is fixed per API (never taken from an environment
    variable such as ANTHROPIC_BASE_URL; plain http on loopback is for tests), the model must have prices, and a spend cap
    and its ledger file are required."""
    if api not in FRONTIER_HOSTS:
        return f"unknown HF_RELAY_API {api!r}"
    if upstream != FRONTIER_HOSTS[api] and not upstream.startswith("http://127.0.0.1:"):
        return f"{api} goes to {FRONTIER_HOSTS[api]} only, not {upstream!r}"
    if model not in PRICES:
        return f"no prices for {model!r}: the spend cap needs them (PRICES)"
    if not max_usd > 0 or not spend_file:
        return "HF_RELAY_MAX_USD (> 0) and HF_RELAY_SPEND_FILE are required"
    return None


def main():
    global PORT, UPSTREAM, MODEL, BILL, TOKEN, LEDGER
    ctypes.CDLL(None).prctl(4, 0, 0, 0, 0)  # PR_SET_DUMPABLE=0
    PORT, UPSTREAM, MODEL, BILL, tokfile = int(sys.argv[1]), sys.argv[2], sys.argv[3], sys.argv[4], sys.argv[5]
    TOKEN = open(tokfile).read().strip()
    os.unlink(tokfile)
    if API:
        why = check_frontier(API, UPSTREAM, MODEL, MAX_USD, SPEND_FILE)
        if why:
            sys.exit(f"relay: {why}")
        BILL = ""  # never send X-HF-Bill-To to a provider's own API
        LEDGER = Ledger(SPEND_FILE, MAX_USD)
    http.server.ThreadingHTTPServer(("127.0.0.1", PORT), Handler).serve_forever()


if __name__ == "__main__":
    main()
