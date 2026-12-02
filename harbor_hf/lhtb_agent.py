"""terminus-2 with the `resume()` that LHTB's continue-until-timeout loop needs.

LHTB's drop-in for Harbor 0.20.0 (harbor/patches/single_step.py.harbor-0.20.0 in
https://github.com/zli12321/LHTB) runs the agent in phases: every 30 minutes
(LHTB_CHECKPOINT_INTERVAL_SEC) or when the agent stops, it freezes the agent, runs an
interim verifier and, unless the task passes, calls ``agent.resume(...)`` with the original
instruction plus a binary "did not pass" note. Stock Harbor 0.20.0's terminus-2 has no
``resume`` (BaseAgent raises NotImplementedError, which the drop-in treats as "cannot
continue" and ends the trial after the first phase).

LHTB 2.0 accepts two continuation modes, declared per submission (SUBMIT-2.0.md in
IntelligenceLab/LHTB-leaderboard). LHTB_CONTINUATION selects one:

- ``same-conversation`` (default; what the Hunyuan hy4 and other IntelligenceLab 2.0 baselines
  used): the existing chat and tmux session continue; the rejection is appended as a new user
  turn. Ported from ``Terminus2.resume_after_verifier_rejection`` in LHTB's Harbor fork
  (harbor/src/harbor/agents/terminus_2/terminus_2.py), with its rejection wording
  (``_format_same_conversation_rejection`` in the fork's trial.py).
- ``restart-per-phase``: a fresh ``run()`` on the same tmux session (the drop-in's documented
  behaviour: "each phase is a fresh agent .run() with the feedback appended"). Earlier phases'
  trajectories are kept as ``phase-<n>.trajectory.json``.

terminus-2 reports the chat's cumulative token totals, while the drop-in sums per-phase
contexts, so same-conversation phases report deltas.

Audit: on every resume (after the drop-in has scrubbed and thawed), the contents of /tests and
/logs/verifier as the agent would see them are appended to ``phase-audit.txt`` in the agent
logs, so a grader leak between phases is visible in every trial.

Use with: agents[].import_path = harbor_hf.lhtb_agent:LHTBTerminus2
"""

from __future__ import annotations

import os
import re
from datetime import datetime, timezone
from typing import override

from harbor.agents.terminus_2.terminus_2 import Terminus2
from harbor.environments.base import BaseEnvironment
from harbor.models.agent.context import AgentContext
from harbor.models.trajectories import Step

_REJECTION = re.compile(r"This is continuation (\d+); approximately (\d+) seconds remain")


def _same_conversation_rejection(instruction: str) -> str:
    m = _REJECTION.search(instruction)
    phase, remaining = (m.group(1), m.group(2)) if m else ("?", "?")
    return (
        "Your submitted solution did not pass verification. No verifier details, "
        "test output, or hidden requirements are available. Continue working from "
        "the current terminal and conversation state. Re-read the original "
        "requirements, inspect your implementation, and run your own focused "
        f"checks before submitting again. This is continuation {phase}; "
        f"approximately {remaining} seconds remain."
    )


class LHTBTerminus2(Terminus2):
    _phase = 0
    _continuations = 0
    _original_instruction: str | None = None

    @property
    def _mode(self) -> str:
        mode = os.environ.get("LHTB_CONTINUATION", "same-conversation")
        if mode not in ("same-conversation", "restart-per-phase"):
            raise ValueError(f"LHTB_CONTINUATION must be same-conversation or restart-per-phase, not {mode}")
        return mode

    @override
    async def run(self, instruction: str, environment: BaseEnvironment, context: AgentContext) -> None:
        if self._original_instruction is None:
            self._original_instruction = instruction
        await super().run(instruction=instruction, environment=environment, context=context)

    @override
    async def resume(self, instruction: str, environment: BaseEnvironment, context: AgentContext) -> None:
        self._phase += 1
        await self._audit(environment)
        if (self._mode == "same-conversation" and self._chat is not None
                and self._session is not None and await self._session.is_session_alive()):
            await self._resume_same_conversation(_same_conversation_rejection(instruction), context)
            return
        self._archive_phase_logs()
        await self.run(instruction=instruction, environment=environment, context=context)

    def _totals(self) -> tuple[int, int, int, float]:
        sub = self._subagent_metrics
        return (self._chat.total_input_tokens + sub.total_prompt_tokens,
                self._chat.total_output_tokens + sub.total_completion_tokens,
                self._chat.total_cache_tokens + sub.total_cached_tokens,
                self._chat.total_cost + sub.total_cost_usd)

    async def _resume_same_conversation(self, prompt: str, context: AgentContext) -> None:
        self._context = context
        self._pending_completion = False
        self._pending_subagent_refs = None
        self._pending_handoff_prompt = None
        self._continuations += 1
        self._trajectory_steps.append(Step(
            step_id=len(self._trajectory_steps) + 1,
            timestamp=datetime.now(timezone.utc).isoformat(),
            source="user",
            message=prompt,
        ))
        before = self._totals()
        try:
            await self._run_agent_loop(initial_prompt=prompt, chat=self._chat,
                                       original_instruction=self._original_instruction or "")
        finally:
            after = self._totals()
            context.n_input_tokens = after[0] - before[0]
            context.n_output_tokens = after[1] - before[1]
            context.n_cache_tokens = after[2] - before[2]
            cost = after[3] - before[3]
            context.cost_usd = cost if cost > 0 else None
            context.metadata = {
                "n_episodes": self._n_episodes,
                "summarization_count": self._summarization_count,
                "same_conversation_continuations": self._continuations,
            }
            self._dump_trajectory()

    async def _audit(self, environment: BaseEnvironment) -> None:
        try:
            res = await environment.exec(
                "for d in /tests /logs/verifier; do printf '%s: ' $d; "
                "[ -d $d ] && (ls -A $d | head -20 | tr '\\n' ' ') || printf absent; echo; done; "
                "f=/opt/.hf-jobs-filter/denied.log; [ -s $f ] && { echo 'URL filter denied:'; tail -n 50 $f; } || true",
                timeout_sec=60, user="root")
            text = (res.stdout or "") + (res.stderr or "")
        except Exception as e:  # the audit must never break a trial
            text = f"audit failed: {e}\n"
        with open(self.logs_dir / "phase-audit.txt", "a") as f:
            f.write(f"phase {self._phase}:\n{text}")

    def _archive_phase_logs(self) -> None:
        for path in sorted(self.logs_dir.glob("trajectory*.json")):
            path.rename(path.with_name(f"phase-{self._phase - 1}.{path.name}"))
