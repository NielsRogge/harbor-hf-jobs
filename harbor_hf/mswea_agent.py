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

from harbor.agents.installed.mini_swe_agent import MiniSweAgent
from harbor.environments.base import BaseEnvironment


class PreinstalledMiniSweAgent(MiniSweAgent):
    @override
    async def install(self, environment: BaseEnvironment) -> None:
        res = await environment.exec("command -v mini-swe-agent && mini-swe-agent --help >/dev/null")
        if res.return_code == 0:
            return
        await super().install(environment)
