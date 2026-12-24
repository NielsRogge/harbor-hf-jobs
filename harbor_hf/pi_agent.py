"""Pi (pi.dev) as an in-sandbox harness, reaching the model through the HF Jobs relay.

Harbor's ``Pi`` agent installs Node with nvm and pi from npm at agent setup, which HF sandboxes
run confined. HF_JOBS_AGENT_PREINSTALL=pi@<version> installs it during sandbox setup instead
(harbor_hf/hf_jobs.py), so install() here only checks that it is there.

Pi talks to the relay (OPENAI_BASE_URL, a dummy key) as a custom OpenAI Chat Completions
provider written to /tmp/.pi-agent/models.json (PI_CODING_AGENT_DIR). Pi compacts the conversation on its own when it
nears ``context_window`` (summarising older turns, keeping the most recent ``keep_recent_tokens``).

Pi writes no ATIF trajectory, so after the run its JSON event stream (pi.txt) is converted to
agent/trajectory.json, which harbor_hf.traces / harbor_hf.live upload like any other harness's.

Use with: agents[].import_path = harbor_hf.pi_agent:PreinstalledPi
"""

from __future__ import annotations

import json
import re
import shlex
from datetime import datetime, timezone
from typing import override

from harbor.agents.installed.base import with_prompt_template
from harbor.agents.installed.pi import Pi
from harbor.environments.base import BaseEnvironment
from harbor.models.agent.context import AgentContext

PROVIDER = "hfrelay"
AGENT_DIR = "/tmp/.pi-agent"  # PI_CODING_AGENT_DIR
EMPTY_NUDGE = ("Your last reply was empty: no message and no tool call. The task is not finished unless "
               "you have checked it. Continue working with the tools; when the task is done, reply with "
               "a short summary of what you changed.")
# llama-server answers with this error when the model's reply does not parse as its chat format (mostly a
# malformed tool call); Pi does not retry it and ends the run.
_UNPARSED = re.compile(r"does not match the expected \S+ format", re.I)
UNPARSED_NUDGE = ("Your last reply could not be read: it was not in the expected format, for example because of a "
                  "malformed tool call. Nothing in it was run. Continue working with the tools; when the task is "
                  "done, reply with a short summary of what you changed.")
_LEVELS = ("off", "minimal", "low", "medium", "high", "xhigh")


def _ts(ms) -> str | None:
    try:
        return datetime.fromtimestamp(ms / 1000, tz=timezone.utc).isoformat()
    except (TypeError, ValueError, OverflowError):
        return None


def _text(content) -> str:
    if isinstance(content, str):
        return content
    return "\n".join(c.get("text", "") for c in content or [] if isinstance(c, dict) and c.get("type") == "text")


class PreinstalledPi(Pi):
    def __init__(self, *args, model_id: str = "model", base_url: str = "", effort: str = "",
                 context_window: int = 262144, max_tokens: int = 32768,
                 reserve_tokens: int = 16384, keep_recent_tokens: int = 20000,
                 mcp_exposure: str = "direct", images: bool = False, empty_nudges: int = 3,
                 unparsed_retries: int = 5, **kwargs):
        super().__init__(*args, **kwargs)
        self._model_id = model_id
        self._base_url = base_url
        self._effort = effort or ""
        self._context_window = int(context_window)
        self._max_tokens = int(max_tokens)
        self._reserve = int(reserve_tokens)
        self._keep_recent = int(keep_recent_tokens)
        self._mcp_exposure = mcp_exposure
        self._images = bool(images)
        self._empty_nudges = int(empty_nudges)
        self._unparsed_retries = int(unparsed_retries)

    @override
    def get_version_command(self) -> str | None:
        return "PI_OFFLINE=1 pi --version"

    @override
    async def install(self, environment: BaseEnvironment) -> None:
        res = await environment.exec("PI_OFFLINE=1 pi --version")
        if res.return_code != 0:
            raise RuntimeError("pi is not preinstalled (HF_JOBS_AGENT_PREINSTALL=pi@<version>)")

    def _config(self) -> tuple[dict, dict, str | None]:
        model: dict = {"id": self._model_id, "reasoning": True, "contextWindow": self._context_window,
                       "maxTokens": self._max_tokens, "input": ["text", "image"] if self._images else ["text"]}
        compat: dict = {"supportsDeveloperRole": False, "supportsStore": False}
        thinking = None
        effort = self._effort.lower()
        if effort in ("", "default"):
            compat["supportsReasoningEffort"] = False  # send no effort: the provider's default
        elif effort in _LEVELS:
            thinking = effort
            if effort == "xhigh":  # without a map entry Pi silently lowers xhigh to high
                model["thinkingLevelMap"] = {"xhigh": "xhigh"}
        else:  # e.g. DeepSeek's "max": pi's top level, sent as the provider's value
            thinking = "xhigh"
            model["thinkingLevelMap"] = {"xhigh": effort}
        models = {"providers": {PROVIDER: {"baseUrl": self._base_url, "api": "openai-completions",
                                           "apiKey": "OPENAI_API_KEY", "compat": compat,
                                           "models": [model]}}}
        settings = {"compaction": {"enabled": True, "reserveTokens": self._reserve,
                                   "keepRecentTokens": self._keep_recent},
                    "enableInstallTelemetry": False}
        return models, settings, thinking

    def _mcp_config(self) -> dict | None:
        """The task's MCP servers (task.toml [[environment.mcp_servers]]) for Pi's built-in MCP
        support (Pi >= 1.0 reads mcp.json in its agent dir)."""
        servers = {}
        for srv in self.mcp_servers or []:
            if srv.transport == "stdio":
                entry = {"command": srv.command, "args": list(srv.args or [])}
            else:  # streamable-http (Pi rejects the legacy SSE transport)
                entry = {"url": srv.url}
            entry["exposure"] = self._mcp_exposure
            servers[srv.name] = entry
        return {"mcpServers": servers} if servers else None

    @override
    @with_prompt_template
    async def run(self, instruction: str, environment: BaseEnvironment, context: AgentContext) -> None:
        models, settings, thinking = self._config()
        # Config and sessions in /tmp: the agent user's $HOME is not always writable.
        setup = (
            f"mkdir -p {AGENT_DIR}/sessions && "
            f"printf %s {shlex.quote(json.dumps(models))} > {AGENT_DIR}/models.json && "
            f"printf %s {shlex.quote(json.dumps(settings))} > {AGENT_DIR}/settings.json"
        )
        mcp = self._mcp_config()
        if mcp:
            setup += f" && printf %s {shlex.quote(json.dumps(mcp))} > {AGENT_DIR}/mcp.json"
        await self.exec_as_agent(environment, command=setup)
        flags = f"--thinking {thinking} " if thinking else ""
        # Pi's CLI has no "--": a message starting with "-" is read as an option and one starting
        # with "@" as a file to attach. A leading newline keeps such an instruction a plain message.
        if instruction.startswith(("-", "@")):
            instruction = "\n" + instruction
        env = {"PI_OFFLINE": "1", "PI_SKIP_VERSION_CHECK": "1", "PI_TELEMETRY": "0",
               "PI_CODING_AGENT_DIR": AGENT_DIR}

        def pi(message: str, cont: bool) -> str:
            return (f"pi --print --mode json --session-dir {AGENT_DIR}/sessions {'--continue ' if cont else ''}"
                    f"--provider {PROVIDER} --model {shlex.quote(self._model_id)} {flags}"
                    f"{shlex.quote(message)} "
                    f"2>&1 </dev/null | grep --line-buffered -v '\"type\":\"message_update\"' "
                    f"| tee {'-a ' if cont else ''}/logs/agent/{self._OUTPUT_FILENAME}")

        await self.exec_as_agent(environment, command=pi(instruction, False), env=env)
        # Pi ends the run at the first assistant turn without a tool call. A self-served model
        # (llama.cpp / vLLM reasoning parsers) sometimes ends a turn with reasoning only: no text and
        # no tool call, often a few turns in. terminus-2 and mini-swe-agent re-prompt on an empty
        # reply; here the session is continued with a nudge, up to PI_EMPTY_NUDGES times.
        # A reply llama-server cannot parse also ends Pi's run, often a few turns in (2026-12-23: 3-12 of 113
        # DeepSWE trials on most AtomicChat Muse quants, nearly all scored 0). Pi leaves the failed reply out of
        # the history, so the session is continued the same way, up to PI_UNPARSED_RETRIES times.
        empty = unparsed = 0
        while True:
            if unparsed < self._unparsed_retries and await self._ended_unparsed(environment):
                unparsed += 1
                nudge = UNPARSED_NUDGE
            elif empty < self._empty_nudges and await self._ended_empty(environment):
                empty += 1
                nudge = EMPTY_NUDGE
            else:
                break
            await self.exec_as_agent(environment, command=pi(nudge, True), env=env)
        # A session that ended on a model-server error (llama-server crashed or restarting, a 5xx
        # from the relay) is not the model's answer: fail the trial so it counts as errored and
        # gets rerun, instead of being scored 0.
        err = await self._ended_server_error(environment)
        if err:
            raise RuntimeError(f"ModelServerError: pi session ended on a model-server error: {err}")

    async def _last_assistant(self, environment: BaseEnvironment) -> dict | None:
        """The last assistant message in pi's output. Only that line is read: the closing agent_end event
        repeats the whole conversation (tens of MB on long trials)."""
        try:
            res = await environment.exec(command=(
                "grep '^{\"type\":\"message_end\",\"message\":{\"role\":\"assistant\"' "
                f"/logs/agent/{self._OUTPUT_FILENAME} | tail -n 1"))
            return json.loads((getattr(res, "stdout", "") or "").strip())["message"]
        except Exception:
            return None

    async def _ended_server_error(self, environment: BaseEnvironment) -> str | None:
        """The error message if pi's last assistant turn is a model-server error (5xx or connection)."""
        last = await self._last_assistant(environment)
        if not last or last.get("stopReason") != "error":
            return None
        msg = str(last.get("errorMessage") or "")
        if re.search(r"\b5\d\d\b|Internal Server Error|Bad Gateway|Service Unavailable|ECONNREFUSED|"
                     r"ECONNRESET|socket hang up|fetch failed|Connection error", msg, re.I):
            return msg[:300]
        return None

    async def _ended_unparsed(self, environment: BaseEnvironment) -> bool:
        """Whether pi's last assistant turn is a reply the model server could not parse."""
        last = await self._last_assistant(environment)
        return bool(last and last.get("stopReason") == "error"
                    and _UNPARSED.search(str(last.get("errorMessage") or "")))

    async def _ended_empty(self, environment: BaseEnvironment) -> bool:
        """Whether the last assistant message in pi's output has no text and no tool call."""
        last = await self._last_assistant(environment)
        if last is None or last.get("stopReason") in ("error", "aborted"):
            return False
        content = last.get("content") or []
        calls = [c for c in content if isinstance(c, dict) and c.get("type") == "toolCall"]
        return not calls and not _text(content).strip()

    @override
    def populate_context_post_run(self, context: AgentContext) -> None:
        super().populate_context_post_run(context)
        out = self.logs_dir / self._OUTPUT_FILENAME
        if out.exists():
            try:
                self._write_trajectory(out, context)
            except Exception as e:  # the trace is extra; never fail the trial on it
                self.logger.warning(f"pi trajectory conversion failed: {e!r}")

    def _write_trajectory(self, out, context: AgentContext) -> None:
        steps: list[dict] = []
        session_id = None
        compactions = 0
        pending: dict | None = None  # the last assistant step, to attach tool results to

        def add(step: dict) -> None:
            step["step_id"] = len(steps) + 1
            steps.append(step)

        for line in out.read_text(errors="replace").splitlines():
            try:
                ev = json.loads(line)
            except json.JSONDecodeError:
                continue
            kind = ev.get("type")
            if kind == "session":
                session_id = ev.get("id")
            elif kind == "compaction_end" or kind == "compaction":
                compactions += 1
                add({"source": "system", "message": f"[pi compacted the context ({compactions})]"})
            elif kind == "message_end":
                m = ev.get("message") or {}
                role, ts = m.get("role"), _ts(m.get("timestamp"))
                if role == "user":
                    add({"source": "user", "message": _text(m.get("content")), "timestamp": ts})
                elif role == "assistant":
                    content = m.get("content") or []
                    thinking = "\n".join(c.get("thinking", "") for c in content
                                         if isinstance(c, dict) and c.get("type") == "thinking")
                    calls = [{"tool_call_id": c.get("id"), "function_name": c.get("name"),
                              "arguments": c.get("arguments") or {}}
                             for c in content if isinstance(c, dict) and c.get("type") == "toolCall"]
                    pending = {"source": "agent", "message": _text(content), "timestamp": ts,
                               "model_name": m.get("model"), "reasoning_content": thinking or None,
                               "tool_calls": calls or None, "observation": {"results": []}}
                    if m.get("stopReason") == "error" and m.get("errorMessage"):
                        pending["message"] = (pending["message"] + f"\n[error] {m['errorMessage']}").strip()
                    add(pending)
                elif role == "toolResult":
                    res = {"source_call_id": m.get("toolCallId"), "content": _text(m.get("content"))}
                    if pending is not None:
                        pending["observation"]["results"].append(res)
                    else:
                        add({"source": "user", "message": res["content"], "timestamp": ts})
        traj = {
            "schema_version": "ATIF-v1.7",
            "session_id": session_id,
            "agent": {"name": "pi", "version": self._version, "model_name": self.model_name,
                      "extra": {"compactions": compactions, "context_window": self._context_window}},
            "steps": steps,
            "final_metrics": {"total_prompt_tokens": context.n_input_tokens,
                              "total_completion_tokens": context.n_output_tokens},
        }
        (self.logs_dir / "trajectory.json").write_text(json.dumps(traj, ensure_ascii=False))
