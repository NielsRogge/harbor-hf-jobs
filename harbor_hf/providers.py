"""Small adjustments to Harbor's own sandbox backends (SANDBOX=modal | e2b | daytona in harbor_hf.run).

E2BEnvironment: Harbor 0.20.0 always asks E2B for a 24 h sandbox, which E2B's free Hobby tier
refuses ("Timeout cannot be greater than 1 hours"), so every trial would fail at creation. This
subclass asks for E2B_SANDBOX_TIMEOUT_SEC instead (default 3600, the Hobby maximum; Pro allows
86400). A trial still running when the sandbox expires fails.
"""

from __future__ import annotations

import os

from harbor.models.task.config import NetworkMode
from harbor.environments.e2b import AsyncSandbox, E2BEnvironment as _E2BEnvironment


class E2BEnvironment(_E2BEnvironment):
    async def _create_sandbox(self):
        self._sandbox = await AsyncSandbox.create(
            template=self._template_name,
            metadata={"environment_name": self.environment_name, "session_id": self.session_id},
            envs=self._startup_env(),
            timeout=int(os.environ.get("E2B_SANDBOX_TIMEOUT_SEC", "3600")),
            allow_internet_access=self.network_policy.network_mode != NetworkMode.NO_NETWORK,
            network=self._sandbox_create_network_options(),
        )
