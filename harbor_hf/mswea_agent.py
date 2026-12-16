"""mini-swe-agent (Harbor's installed agent) that uses the copy preinstalled by HFJobsEnvironment.

Artificial Analysis runs Terminal-Bench 4.1 with mini-swe-agent. Harbor's ``MiniSweAgent.install``
fetches build tools and uv from the network, but HF sandboxes confine agent setup once the
environment is built. HF_JOBS_AGENT_PREINSTALL=mini-swe-agent@<version> installs it during
sandbox setup instead (harbor_hf/hf_jobs.py), so install() here only checks that it is there.
The agent reaches the model through the loopback relay (OPENAI_BASE_URL), as codex does.

Use with: agents[].import_path = harbor_hf.mswea_agent:PreinstalledMiniSweAgent
"""

from __future__ import annotations

from typing import override

import harbor.agents.installed.mini_swe_agent as _mswea
from harbor.agents.installed.mini_swe_agent import MiniSweAgent
from harbor.environments.base import BaseEnvironment

# Harbor's trajectory export, in tool-calling mode, records the message *content* as the step's
# reasoning and drops the reasoning the provider returned (`reasoning_content` / `reasoning`),
# which mini-swe-agent keeps in each assistant message (and sends back with the history). Keep
# the model's actual reasoning in the trace; fall back to Harbor's behaviour without it.
_harbor_parse_tool_calls = _mswea._parse_tool_calls


def _parse_tool_calls(message, content, step_id):
    tool_calls, reasoning = _harbor_parse_tool_calls(message, content, step_id)
    native = message.get("reasoning_content") or message.get("reasoning")
    if isinstance(native, str) and native.strip():
        reasoning = native
    return tool_calls, reasoning


_mswea._parse_tool_calls = _parse_tool_calls


class PreinstalledMiniSweAgent(MiniSweAgent):
    @override
    async def install(self, environment: BaseEnvironment) -> None:
        res = await environment.exec("command -v mini-swe-agent && mini-swe-agent --help >/dev/null")
        if res.return_code == 0:
            return
        await super().install(environment)
