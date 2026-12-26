"""Pi's config and nudge texts, without Harbor (harbor_hf/pi_agent.py, evals/api/ab_pi.py)."""
from __future__ import annotations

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
# A model-server error (5xx or connection) ending a session: not the model's answer.
SERVER_ERROR = re.compile(r"\b5\d\d\b|Internal Server Error|Bad Gateway|Service Unavailable|ECONNREFUSED|"
                          r"ECONNRESET|socket hang up|fetch failed|Connection error", re.I)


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
                "enableInstallTelemetry": False}
    return models, settings, thinking


def text_of(content) -> str:
    """The text of a Pi message's content (a string or a list of blocks)."""
    if isinstance(content, str):
        return content
    return "\n".join(c.get("text", "") for c in content or [] if isinstance(c, dict) and c.get("type") == "text")
