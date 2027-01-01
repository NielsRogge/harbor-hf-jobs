"""Does the running server give the model the reasoning effort the row asks for (REASONING_EFFORT)?

Policy (user, 2026-12-27; index v0.2): every model is ranked at the HIGHEST reasoning effort its developer officially
supports, every quant of a model at the same level. Pi sends REASONING_EFFORT as the chat request's reasoning_effort;
the served chat template turns it into a line of the prompt. Templates differ in the values they know and some fall back
silently (DeepSeek-V4.1-Flash maps "xhigh" to 75, the same as high; only "max" gives 100), so a row could run at another
level than its label says. preflight() renders a short conversation with the row's effort through the RUNNING server and
reads the effort line the template wrote:

    llama.cpp   POST /apply-template with reasoning_effort at the top level (the server copies it into the template
                kwargs, as for a chat request)
    vLLM        POST /tokenize with reasoning_effort at the top level (as a chat request; mistral tokenizer mode too),
                then /detokenize
    TabbyAPI    POST /v1/token/encode with template_vars {"reasoning_effort": ...} (its chat requests map the top-level
                field to the same template variable), then /v1/token/decode

Then one tiny chat request with the effort checks that the server (or the API provider, through the router) accepts the
value. Servers with no prompt-rendering endpoint (fermion) and API providers get only that second check: their template is
not ours to render. A missing or different effort line, a render error or a refused value stops the job before Harbor
starts (REASONING_EFFORT_MODE=warn only logs). No REASONING_EFFORT, or "default": nothing to check.

MARKERS are the effort lines of the templates we serve (rendered offline for every row's template on 2026-12-27):

    Reasoning Effort: 100                          DeepSeek-V4.1-Flash (max = 100; high and xhigh = 75)
    [MODEL_SETTINGS]{"reasoning_effort": "max"}    NemoChonk-Nano (GGUF template and mistral_common)
    Reasoning effort is set to xhigh               Qwen4 and its fine-tunes, Qwen3.8
    Thinking effort level: 0.99                    Inkling 2 Mini (xhigh = 0.99, high = 0.9)
    Reasoning strength: 512                        Muse Glimmer 1.5 (xhigh = 512, high = 256)
    Reasoning Effort: Max                          GLM-5.3-Flash (low / high, anything else = max)
    reasoning_effort:high                          Hy4.1-flash
"""
from __future__ import annotations

import json
import os
import re
import urllib.error
import urllib.request

# (name, pattern, {effort: the value the template writes}; None = the effort itself)
MARKERS = (
    ("nemochonk", re.compile(r'"reasoning_effort":\s*"(\w+)"'), None),
    ("hy", re.compile(r"reasoning_effort:(\w+)"), None),
    ("deepseek", re.compile(r"Reasoning Effort: (\d+)"), {"max": "100", "xhigh": "75", "high": "75"}),
    ("qwen", re.compile(r"Reasoning effort is set to (\w+)"), None),
    ("inkling", re.compile(r"Thinking effort level: ([0-9.]+)"), {"max": "0.99", "xhigh": "0.99", "high": "0.9"}),
    ("muse", re.compile(r"Reasoning strength: (\d+)"), {"xhigh": "512", "high": "256"}),
    ("glm53", re.compile(r"Reasoning Effort: (Low|High|Max)\b"), {"max": "Max", "high": "High", "low": "Low"}),
)

# Per base model (board base_model, harbor_hf/models.yaml): the level a row WITHOUT REASONING_EFFORT receives (its
# template's default, read from the rendered prompt) and the highest level the developer officially supports (model
# card / official template). Effort audit of 2026-12-27. Models whose template has no effort setting are not listed.
LEVELS = {
    "Qwen4-35B-A3B": {"default": "high", "top": "xhigh"},          # "Supported efforts are xhigh, high, low and off"
    "Inkling 2 Mini": {"default": "high", "top": "xhigh"},         # 0.9 by default, 0.99 at xhigh
    "NemoChonk-Nano-95B-A7B": {"default": "high", "top": "max"},   # low, high or max ("xhigh" errors)
    "DeepSeek-V4.1-Flash": {"default": "high", "top": "max"},      # 75 by default and at xhigh, 100 at max
    "Muse-Glimmer-1.5-30B": {"default": "xhigh", "top": "xhigh"},  # low, medium, high, xhigh; defaults to 512 = xhigh
    "Qwen3.8-Flash-Next": {"default": "xhigh", "top": "xhigh"},    # "xhigh (default), medium, and low"
    "Qwen3.8-27B": {"default": "xhigh", "top": "xhigh"},
    "Hy4.1-flash": {"default": "high", "top": "high"},             # official card: "high" (default) and "no_think"
    "GLM-5.4": {"default": "max", "top": "max"},                   # the router's default (API row)
    "Mistral-5-Flash-Preview": {"default": "high", "top": "max"},  # model card: low, high (default) or max (API row)
    "Spark-X2.6-4B": {"default": "high", "top": "high"},           # off / low / high; "high (default)" in its template
    "GLM-5.3-Flash": {"default": "max", "top": "max"},             # GGUF template: low, high, else max (the default)
}
# API rows that set no REASONING_EFFORT get the provider's default, which we can't read: labelled as such.
API_DEFAULT = "provider default"


# Effort twins (models.yaml, 2026-12-27): a row rerun at its model's top level is its base row's key + one of these
# (nemogsq-iq2s-max, quasar-q8-xhigh, api-qwen4-xhigh2). Older rows of the same form (tcap-fp8-xhigh, nemo-mxfp4-max) are
# effort twins of their base too.
TWIN_SUFFIXES = ("-xhigh2", "-xhigh", "-max")


def twin_base(key: str) -> str:
    """The row an effort twin reruns: nemogsq-iq2s-max -> nemogsq-iq2s, api-qwen4-xhigh2 -> api-qwen4; others: itself."""
    for suf in TWIN_SUFFIXES:
        if key.endswith(suf):
            return key[: -len(suf)]
    return key


def received(base_model: str | None, effort: str | None, api: bool = False) -> str:
    """The level a row runs at: its REASONING_EFFORT, else its template's default (else 'default')."""
    if effort and effort != "default":
        return effort
    if api and base_model != "GLM-5.4":
        return API_DEFAULT
    return LEVELS.get(base_model or "", {}).get("default", "default")


def top(base_model: str | None) -> str | None:
    return LEVELS.get(base_model or "", {}).get("top")


# Rows with no top effort of their own, whatever their base model's LEVELS say: never provisional, never an effort twin's
# base, not checked by verify 3.10 (models.yaml key -> why).
NO_EFFORT_ROWS = {
    "neutrino2": "user 2026-12-28: Neutrino-2 has no effort setting; not provisional",
}


def row_top(key: str, base_model: str | None) -> str | None:
    """The top level of this row's model (top()), or None for a row in NO_EFFORT_ROWS."""
    return None if key in NO_EFFORT_ROWS else top(base_model)


def find(prompt: str) -> tuple[str, str] | None:
    """(marker name, value) of the first effort line in a rendered prompt."""
    for name, pat, _ in MARKERS:
        m = pat.search(prompt)
        if m:
            return name, m.group(1)
    return None


def expected(name: str, effort: str) -> str | None:
    vals = next(v for n, _, v in MARKERS if n == name)
    if vals is None:
        return effort
    if effort.isdigit() and name == "deepseek":  # DeepSeek also takes 1..100
        return effort
    return vals.get(effort)


def verdict(prompt: str, effort: str) -> tuple[bool, str]:
    """(ok, what was seen) for a prompt rendered with this effort."""
    got = find(prompt)
    if got is None:
        return False, f"no effort line in the rendered prompt (markers: {', '.join(n for n, _, _ in MARKERS)})"
    name, value = got
    want = expected(name, effort)
    if want is None:
        return False, f"{name} template line {value!r}: no known value for effort {effort!r}"
    if value != want:
        return False, f"{name} template line says {value!r}, effort {effort!r} should give {want!r}"
    return True, f"{name} template line {value!r} = effort {effort!r}"


MESSAGES = [{"role": "system", "content": "You are a coding agent."},
            {"role": "user", "content": "Fix the failing test."}]
TOOLS = [{"type": "function", "function": {
    "name": "bash", "description": "Run a shell command",
    "parameters": {"type": "object", "properties": {"command": {"type": "string"}}, "required": ["command"]}}}]


def _post(url: str, body: dict, headers: dict | None = None, timeout: float = 300) -> dict:
    h = {"Content-Type": "application/json",
         "Authorization": f"Bearer {os.environ.get('MODEL_API_KEY', 'none')}", **(headers or {})}
    req = urllib.request.Request(url, data=json.dumps(body).encode(), headers=h)
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.load(r)


def render(server: str, base_url: str, model: str, effort: str) -> str:
    """The prompt the running server builds for MESSAGES at this effort. base_url is the /v1 endpoint."""
    root = base_url.rstrip("/").removesuffix("/v1")
    if server in ("llama.cpp", "basalt", "cuckoo"):
        return _post(f"{root}/apply-template", {"messages": MESSAGES, "tools": TOOLS, "reasoning_effort": effort})["prompt"]
    if server == "vllm":
        toks = _post(f"{root}/tokenize", {"model": model, "messages": MESSAGES, "tools": TOOLS,
                                          "add_generation_prompt": True, "reasoning_effort": effort})["tokens"]
        return _post(f"{root}/detokenize", {"model": model, "tokens": toks})["prompt"]
    if server == "tabbyapi":
        toks = _post(f"{root}/v1/token/encode", {"text": MESSAGES, "add_bos_token": True, "encode_special_tokens": True,
                                                  "template_vars": {"reasoning_effort": effort}})
        return _post(f"{root}/v1/token/decode", {"tokens": toks["tokens"], "decode_special_tokens": True})["text"]
    raise NotImplementedError(server)


def accept(url: str, model: str, effort: str, headers: dict | None = None) -> None:
    """One short chat request with the effort; raises on an HTTP error (a refused value is a 4xx)."""
    body = {"model": model, "max_tokens": 16, "reasoning_effort": effort,
            "messages": [{"role": "user", "content": "Reply with OK."}]}
    r = _post(f"{url.rstrip('/')}/chat/completions", body, headers, timeout=900)
    if "choices" not in r:
        raise ValueError(str(r)[:300])


def preflight(server: str | None, base_url: str | None, model: str, router: str | None = None) -> str | None:
    """Check the effort the model receives against REASONING_EFFORT. server: llama.cpp / vllm / tabbyapi / fermion /
    the API provider (base_url None: through `router`). Returns what the rendered prompt showed (None if not rendered).
    Raises SystemExit on a mismatch unless REASONING_EFFORT_MODE=warn."""
    effort = (os.environ.get("REASONING_EFFORT") or "").strip().lower()
    mode = (os.environ.get("REASONING_EFFORT_MODE") or "fail").strip().lower()
    if not effort or effort == "default":
        print("Reasoning effort: none set (the template's or provider's default); not checked")
        return None
    problems, seen = [], None
    if base_url and server in ("llama.cpp", "basalt", "cuckoo", "vllm", "tabbyapi"):
        try:
            prompt = render(server, base_url, model, effort)
            ok, seen = verdict(prompt, effort)
            print(f"Reasoning effort: {seen} (rendered by the running {server} server)")
            if not ok:
                problems.append(f"{seen}\nEnd of the rendered prompt:\n{prompt[-1200:]}")
        except Exception as e:  # noqa: BLE001
            detail = e.read().decode(errors="replace")[:300] if isinstance(e, urllib.error.HTTPError) else ""
            problems.append(f"could not render the prompt with reasoning_effort={effort!r} on {server}: "
                            f"{type(e).__name__}: {e} {detail}")
    else:
        print(f"Reasoning effort: {effort!r} not rendered ({'API provider ' + str(server) if not base_url else server}: "
              "no prompt-rendering endpoint); checking that the server accepts it")
    headers = {}
    if not base_url:
        headers = {"Authorization": f"Bearer {os.environ.get('HF_TOKEN', '')}"}
        if os.environ.get("HF_BILL_TO"):
            headers["X-HF-Bill-To"] = os.environ["HF_BILL_TO"]
    try:
        accept(base_url or router or "https://router.huggingface.co/v1", model, effort, headers)
        print(f"Reasoning effort: the {'server' if base_url else 'provider'} accepts reasoning_effort={effort!r}")
    except Exception as e:  # noqa: BLE001
        detail = e.read().decode(errors="replace")[:300] if isinstance(e, urllib.error.HTTPError) else ""
        problems.append(f"a chat request with reasoning_effort={effort!r} failed: {type(e).__name__}: {e} {detail}")
    if problems:
        msg = (f"REASONING EFFORT MISMATCH (REASONING_EFFORT={effort}): " + "; ".join(problems)
               + "\nFix the row's REASONING_EFFORT or its template; REASONING_EFFORT_MODE=warn runs anyway.")
        if mode == "warn":
            print("WARNING " + msg)
        else:
            raise SystemExit(msg)
    return seen
