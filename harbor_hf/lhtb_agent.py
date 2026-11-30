"""terminus-2 with the `resume()` that LHTB's continue-until-timeout loop needs.

LHTB's drop-in for Harbor 0.20.0 (harbor/patches/single_step.py.harbor-0.20.0 in
https://github.com/zli12321/LHTB) runs the agent in phases: every 30 minutes
(LHTB_CHECKPOINT_INTERVAL_SEC) or when the agent stops, it freezes the agent, runs an
interim verifier and, unless the task passes, calls ``agent.resume(...)`` with the original
instruction plus a binary "did not pass" note. Stock Harbor 0.20.0's terminus-2 has no
``resume`` (BaseAgent raises NotImplementedError, which the drop-in treats as "cannot
continue" and ends the trial after the first phase).

The drop-in documents its intended semantics: "each phase is a fresh agent .run() with the
feedback appended to the instruction. Shell/project state persists in the same environment;
the conversation itself restarts" (as in LHTB's Harbor 0.7.0 fork). So ``resume`` = ``run``
on the same tmux session. terminus-2 overwrites trajectory.json on every run, so the
previous phase's trajectory files are renamed to ``phase-<n>.<name>`` first.

Audit: on every resume (after the drop-in has scrubbed and thawed), the contents of /tests and
/logs/verifier as the agent would see them are appended to ``phase-audit.txt`` in the agent
logs, so a grader leak between phases is visible in every trial.

Use with: harbor run ... --agent-import-path harbor_hf.lhtb_agent:LHTBTerminus2
"""

from __future__ import annotations

from typing import override

from harbor.agents.terminus_2.terminus_2 import Terminus2
from harbor.environments.base import BaseEnvironment
from harbor.models.agent.context import AgentContext


class LHTBTerminus2(Terminus2):
    _phase = 0

    @override
    async def resume(
        self,
        instruction: str,
        environment: BaseEnvironment,
        context: AgentContext,
    ) -> None:
        self._archive_phase_logs()
        self._phase += 1
        await self._audit(environment)
        await self.run(instruction=instruction, environment=environment, context=context)

    async def _audit(self, environment: BaseEnvironment) -> None:
        try:
            res = await environment.exec(
                "for d in /tests /logs/verifier; do printf '%s: ' $d; "
                "[ -d $d ] && (ls -A $d | head -20 | tr '\\n' ' ') || printf absent; echo; done",
                timeout_sec=60, user="root")
            text = (res.stdout or "") + (res.stderr or "")
        except Exception as e:  # the audit must never break a trial
            text = f"audit failed: {e}\n"
        with open(self.logs_dir / "phase-audit.txt", "a") as f:
            f.write(f"phase {self._phase}:\n{text}")

    def _archive_phase_logs(self) -> None:
        for path in sorted(self.logs_dir.glob("trajectory*.json")):
            path.rename(path.with_name(f"phase-{self._phase}.{path.name}"))
