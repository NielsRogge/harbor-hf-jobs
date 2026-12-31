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
"""

import base64
import ctypes
import http.client
import http.server
import json
import os
import ssl
import sys
import time
import uuid

ctypes.CDLL(None).prctl(4, 0, 0, 0, 0)  # PR_SET_DUMPABLE=0
PORT, UPSTREAM, MODEL, BILL, TOKFILE = int(sys.argv[1]), sys.argv[2], sys.argv[3], sys.argv[4], sys.argv[5]
TOKEN = open(TOKFILE).read().strip()
os.unlink(TOKFILE)
CTX = ssl.create_default_context()


def _upstream(method, path, body, accept="application/json"):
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


http.server.ThreadingHTTPServer(("127.0.0.1", PORT), Handler).serve_forever()
