"""Pi's config and nudge texts, without Harbor (harbor_hf/pi_agent.py, evals/api/ab_pi.py)."""
from __future__ import annotations

import os
import re

PROVIDER = "hfrelay"
EMPTY_NUDGE = ("Your last reply was empty: no message and no tool call. The task is not finished unless "
               "you have checked it. Continue working with the tools; when the task is done, reply with "
               "a short summary of what you changed.")
# llama-server answers with this error when the model's reply does not parse as its chat format (mostly a
# malformed tool call); Pi does not retry it and ends the run.
UNPARSED = re.compile(r"does not match the expected \S+ format", re.I)
UNPARSED_NUDGE = ("Your last reply could not be read: it was not in the expected format, for example because of a "
                  "malformed tool call. Nothing in it was run. Continue working with the tools; when the task is "
                  "done, reply with a short summary of what you changed.")
LEVELS = ("off", "minimal", "low", "medium", "high", "xhigh")
# Frontier APIs spoken natively by Pi 1.10 (harbor_hf/frontier.py): Anthropic Messages and OpenAI Responses.
FRONTIER_APIS = ("anthropic-messages", "openai-responses")
# The key Pi sends to the relay for a frontier API: a placeholder. The relay holds the real key and replaces the auth
# header; a key that starts with sk-ant-oat would make Pi switch to OAuth, so it must not look like one.
FRONTIER_DUMMY_KEY = "hf-jobs-relay"
# In the relay's refusal once the run's spend cap is reached (harbor_hf/relay.py SPEND_MARK): an infrastructure stop.
SPEND_CAP = re.compile(r"HF_RELAY_SPEND_CAP")
# A model-server error (5xx or connection) ending a session: not the model's answer.
SERVER_ERROR = re.compile(r"\b5\d\d\b|Internal Server Error|Bad Gateway|Service Unavailable|ECONNREFUSED|"
                          r"ECONNRESET|socket hang up|fetch failed|Connection error|"
                          r"generation thread died", re.I)  # mlx_lm.server answers 404 with this once it has crashed

# Per-call limit of Pi's bash tool (user, 2026-12-27: hung commands such as a headless browser script that never exits
# held trials for hours). Pi 1.10 has a per-call `timeout` argument (it kills the command's process group and returns
# "Command timed out after N seconds" with the output tail; the agent goes on) but no default, so this extension sets it
# on every bash call without one, and lowers a longer one to the limit. PI_BASH_TIMEOUT_S (seconds, 0 = off).
BASH_TIMEOUT_S = 1800
BASH_TIMEOUT_EXT = """export default function (pi) {
  const limit = %d;
  pi.on("tool_call", (event) => {
    if (event.toolName !== "bash" || !event.input) return;
    const t = event.input.timeout;
    if (t === undefined || t === null || (typeof t === "number" && t > limit)) event.input.timeout = limit;
  });
}
"""

# Pi's own retry of a request that failed on a 5xx, a connection error or a 429 (its settings.json "retry"). Pi's default
# (3 retries, 2 s base, doubling: 14 s in all) is shorter than a llama-server restart: when the server segfaulted
# (2026-12-26..28, e.g. effort-nemo-deepswe-pi-nemo-q8-gt-max-2), serve_llama.sh restarted it, but every in-flight
# trial had used up its 3 retries within 14 s on 502 / "503 Loading model" and ended as ModelServerError (3-4 trials per
# crash, rerun by fix suites). 10 retries from 2 s, doubling and capped at 60 s each, wait about 6 minutes in all.
# PI_RETRY_MAX / PI_RETRY_BASE_MS override them (PI_RETRY_MAX=3 PI_RETRY_BASE_MS=2000: Pi's default).
RETRY_MAX = 10
RETRY_BASE_MS = 2000
RETRY_CAP_MS = 60000


def retry_settings(max_retries=None, base_delay_ms=None) -> dict:
    """Pi's settings.json "retry" block: PI_RETRY_MAX / PI_RETRY_BASE_MS, else RETRY_MAX / RETRY_BASE_MS."""
    n = int(max_retries if max_retries is not None else os.environ.get("PI_RETRY_MAX") or RETRY_MAX)
    base = int(base_delay_ms if base_delay_ms is not None else os.environ.get("PI_RETRY_BASE_MS") or RETRY_BASE_MS)
    return {"enabled": n > 0, "maxRetries": max(n, 0), "baseDelayMs": base, "maxAgentDelayMs": RETRY_CAP_MS}


def bash_timeout_extension(limit_s) -> str | None:
    """Pi extension source that caps every bash tool call at ``limit_s`` seconds; None when the limit is off (<= 0)."""
    limit = int(float(limit_s or 0))
    return BASH_TIMEOUT_EXT % limit if limit > 0 else None


def config(model_id: str, base_url: str, effort: str = "", context_window: int = 262144, max_tokens: int = 32768,
           reserve_tokens: int = 16384, keep_recent_tokens: int = 20000, images: bool = False,
           api_key: str = "OPENAI_API_KEY", headers: dict | None = None) -> tuple[dict, dict, str | None]:
    """(models.json, settings.json, --thinking level or None) for one OpenAI Chat Completions model."""
    model: dict = {"id": model_id, "reasoning": True, "contextWindow": int(context_window),
                   "maxTokens": int(max_tokens), "input": ["text", "image"] if images else ["text"]}
    compat: dict = {"supportsDeveloperRole": False, "supportsStore": False}
    thinking = None
    effort = (effort or "").lower()
    if effort in ("", "default"):
        compat["supportsReasoningEffort"] = False  # send no effort: the provider's default
    elif effort in LEVELS:
        thinking = effort
        if effort == "xhigh":  # without a map entry Pi silently lowers xhigh to high
            model["thinkingLevelMap"] = {"xhigh": "xhigh"}
    else:  # e.g. DeepSeek's "max": pi's top level, sent as the provider's value
        thinking = "xhigh"
        model["thinkingLevelMap"] = {"xhigh": effort}
    provider = {"baseUrl": base_url, "api": "openai-completions", "apiKey": api_key, "compat": compat,
                "models": [model]}
    if headers:
        provider["headers"] = headers
    models = {"providers": {PROVIDER: provider}}
    settings = {"compaction": {"enabled": True, "reserveTokens": int(reserve_tokens),
                               "keepRecentTokens": int(keep_recent_tokens)},
                "retry": retry_settings(), "enableInstallTelemetry": False}
    return models, settings, thinking


def frontier_config(api: str, model_id: str, base_url: str, effort: str, context_window: int, max_tokens: int,
                    reserve_tokens: int = 16384, keep_recent_tokens: int = 20000, images: bool = False,
                    cost: dict | None = None) -> tuple[dict, dict, str]:
    """(models.json, settings.json, --thinking level) for a frontier API at pi@1.10.0, reached through the relay.

    anthropic-messages (Claude Opus 5.6): thinking is adaptive and cannot be turned off (the API returns 400 on
    {type: "disabled"} and on budget_tokens). compat.forceAdaptiveThinking makes Pi send thinking {type: "adaptive"} with
    output_config.effort = the mapped level, and never budget_tokens; thinkingLevelMap "off": null hides the off level,
    so Pi never sends {type: "disabled"} (it does when it runs with no thinking level and "off" is not hidden). Prompt
    caching is Pi's: cache_control {type: "ephemeral"} on the system prompt, the last tool and the last user message
    (PI_CACHE_RETENTION=long for the 1-hour TTL). Pi's own effort-per-message and thread features are off (the relay is
    not api.anthropic.com, where Pi would turn threads on; Pi's per-message effort sends a top-level "low").

    openai-responses (GPT-6.3-Astra): reasoning {effort: mapped level, summary: "auto"}, store false and
    include ["reasoning.encrypted_content"], so each turn's reasoning items go back encrypted; prompt caching is
    automatic on OpenAI's side (Pi sends prompt_cache_key = the session id).

    `effort` is the provider's own top value ("max"): Pi's "max" level mapped to it, and --thinking max."""
    if api not in FRONTIER_APIS:
        raise ValueError(f"unknown frontier api {api!r}")
    effort = (effort or "").lower()
    if effort in ("", "default", "off", "none"):
        raise ValueError(f"{api}: a frontier row needs an explicit effort (REASONING_EFFORT), not {effort!r}")
    model: dict = {"id": model_id, "reasoning": True, "contextWindow": int(context_window), "maxTokens": int(max_tokens),
                   "input": ["text", "image"] if images else ["text"],
                   "thinkingLevelMap": {"max": effort, "off": None}}
    if cost:
        model["cost"] = cost
    if api == "anthropic-messages":
        compat = {"forceAdaptiveThinking": True, "supportsMessageThreads": False, "supportsMidConvoEffort": False}
        # Anthropic's SDK adds /v1/messages to the base URL itself (Pi's own default is https://api.anthropic.com), while
        # OpenAI's takes a base URL that ends in /v1 (https://api.openai.com/v1) and adds /responses.
        base_url = base_url.rstrip("/").removesuffix("/v1")
    else:  # Pi's configuration_update effort would fix the request's top-level effort at "medium"
        compat = {"supportsMidConvoEffort": False}
    provider = {"baseUrl": base_url, "api": api, "apiKey": FRONTIER_DUMMY_KEY, "compat": compat, "models": [model]}
    models = {"providers": {PROVIDER: provider}}
    settings = {"compaction": {"enabled": True, "reserveTokens": int(reserve_tokens),
                               "keepRecentTokens": int(keep_recent_tokens)},
                "retry": retry_settings(), "enableInstallTelemetry": False}
    return models, settings, "max"


def text_of(content) -> str:
    """The text of a Pi message's content (a string or a list of blocks)."""
    if isinstance(content, str):
        return content
    return "\n".join(c.get("text", "") for c in content or [] if isinstance(c, dict) and c.get("type") == "text")
