"""Which trials count: model failures score 0, infrastructure failures are ungraded.

The rule is applied to the cause of a trial's end, never to its outcome:

  graded         the verifier returned a reward: that reward counts, whatever happened before it
                 (a trial that ran into its agent time limit is still verified).
  model failure  no reward, and the trial ended on a limit the model itself ran into: its agent time
                 limit, or its context / output limit (MODEL_FAILURES). Counts 0.
  ungraded       no reward for any other reason (sandbox died or never started, model server or
                 provider error, verifier crashed or timed out, reward file missing), or no trial at all
                 (job killed). Leaves the denominator and is reported as missing coverage.

Trials that were graded although the model server had crashed are listed by hand in
benchmarks/server_error_trials.json ({run: [tasks]}); they are ungraded too.

Input is the per-task entry of a run's results/<run>.json, written by harbor_hf.live:
{"rewards": [...], "errors": [{"trial", "error": exception type, "message"}]}.
"""

from __future__ import annotations

import json
import math
import re
import statistics
from dataclasses import dataclass, field, replace
from functools import lru_cache
from pathlib import Path

from harbor_hf.task_ids import TaskIds

# Exception types that are the model's doing. Anything not listed is treated as infrastructure, so a new
# kind of crash can cost coverage but never lowers a score.
MODEL_FAILURES = frozenset({
    "AgentTimeoutError",
    "ContextLengthExceededError", "ContextWindowExceededError",
    "OutputLengthExceededError", "OutputTokenExceededError",
})
SERVER_ERROR_TRIALS = Path(__file__).with_name("benchmarks") / "server_error_trials.json"


def rewards(entry: dict) -> list[float]:
    """A task's countable rewards in one run: the verifier's, plus a 0 per model failure without one."""
    return ([r for r in entry.get("rewards") or [] if r is not None]
            + [0.0 for e in entry.get("errors") or [] if e.get("error") in MODEL_FAILURES])


def infra_errors(entry: dict) -> list[str]:
    """The exception types of a task's trials in one run that ended ungraded."""
    return [e.get("error") or "no reward" for e in entry.get("errors") or [] if e.get("error") not in MODEL_FAILURES]


@lru_cache(maxsize=1)
def server_error_trials() -> dict[str, frozenset[str]]:
    return {run: frozenset(tasks) for run, tasks in json.loads(SERVER_ERROR_TRIALS.read_text()).items()}


def drop_server_errors(run: str, tasks: dict[str, dict]) -> dict[str, dict]:
    """The run's entries with the hand-listed model-server crashes turned into ungraded errors
    (`<run>-seg<k>` files are earlier snapshots of <run>, see scripts/tb41_segments.py)."""
    bad = server_error_trials().get(re.sub(r"-seg\d+$", "", run), frozenset())
    return {t: {"rewards": [], "errors": [{"error": "ModelServerError"}]} if t in bad else e for t, e in tasks.items()}


def t975(df: int) -> float:
    """97.5% quantile of Student's t (Cornish-Fisher expansion; within 0.001 of the tables for df >= 10)."""
    z = 1.959964
    return (z + (z**3 + z) / (4 * df) + (5 * z**5 + 16 * z**3 + 3 * z) / (96 * df**2)
            + (3 * z**7 + 19 * z**5 + 17 * z**3 - 15 * z) / (384 * df**3))


def wilson(m: float, n: int) -> tuple[float, float]:
    """95% Wilson interval of a pass rate m over n tasks, as on the DeepSWE board."""
    z = 1.959964
    d, c, h = 1 + z * z / n, m + z * z / (2 * n), z * math.sqrt(m * (1 - m) / n + z * z / (4 * n * n))
    return (c - h) / d, (c + h) / d


@dataclass
class Row:
    """One leaderboard row on one benchmark (grade_runs)."""
    ids: list[str]
    per_task: dict[str, list[float]]                       # task -> mean reward of each attempt that graded it
    infra: dict[str, list[str]] = field(default_factory=dict)  # ungraded task -> what its trials ended on
    agent_timeouts: int = 0    # graded tasks with an attempt that counts 0 without a verifier's reward
    attempts: list[dict[str, float]] = field(default_factory=list)  # per attempt: task -> mean reward
    counted_failed: int = 0    # ungraded tasks put in per_task as 0 by ungraded_as_failed (not graded by a verifier)

    @property
    def graded(self) -> int:
        return len(self.per_task)

    def means(self) -> list[float]:
        return [statistics.mean(self.per_task[t]) for t in self.ids if t in self.per_task]

    def interval(self) -> tuple[float, float, float] | None:
        """Mean over the graded tasks and its 95% t-interval, clipped to 0-1; None under two graded tasks."""
        xs = self.means()
        if len(xs) < 2:
            return None
        m, h = statistics.mean(xs), t975(len(xs) - 1) * statistics.stdev(xs) / math.sqrt(len(xs))
        return m, max(0.0, m - h), min(1.0, m + h)

    @property
    def score(self) -> float | None:
        xs = self.means()
        return 100 * statistics.mean(xs) if xs else None

    @property
    def zero_filled_score(self) -> float:
        """The score under the rule used until 2026-12-23: ungraded tasks counted as 0."""
        return 100 * sum(self.means()) / len(self.ids)

    def fields(self) -> dict[str, int]:
        """Coverage for the leaderboard JSONs. unscored = infra_errors + tasks that never got a finished trial."""
        graded = self.graded - self.counted_failed
        return {"graded_tasks": graded, "unscored_tasks": len(self.ids) - graded,
                "infra_errors": len(self.infra), "agent_timeouts": self.agent_timeouts,
                **({"counted_failed": self.counted_failed} if self.counted_failed else {})}


def ungraded_as_failed(row: Row) -> Row:
    """The row with every task it did not grade scored 0 in one attempt, so its score and interval are over all its tasks.
    For rows the user decided so (scripts/build_leaderboard/runs.py DEEPSWE_UNGRADED_AS_FAILED); graded_tasks and
    unscored_tasks still count what was really graded, counted_failed the tasks filled in."""
    missing = [t for t in row.ids if t not in row.per_task]
    return replace(row, per_task={**row.per_task, **{t: [0.0] for t in missing}},
                   counted_failed=row.counted_failed + len(missing))


def grade_runs(attempts: list[list[dict[str, dict]]], ids: list[str], *, min_repeat: int = 0) -> Row:
    """One leaderboard row from the per-task entries of its runs: `attempts` holds each attempt's runs in reading
    order (drop_server_errors applied). Within an attempt the last run that graded a task wins; a task's score is
    the mean over the attempts that graded it. Result keys that match no task in `ids`, or several, are ignored.
    Row.attempts reports all attempts. Only the first and repeats grading at least min_repeat tasks
    contribute to the score and coverage."""
    tasks = TaskIds(ids)

    per_task: dict[str, list[float]] = {}
    infra: dict[str, list[str]] = {}
    timed_out: set[str] = set()
    out: list[dict[str, float]] = []
    for runs in attempts:
        errors: dict[str, list[str]] = {}
        chosen: dict[str, tuple[list[float], bool]] = {}
        for run in runs:
            for name, entry in run.items():
                if (t := tasks.resolve(name)) is None:
                    continue
                if failures := infra_errors(entry):
                    errors.setdefault(t, []).extend(failures)
                if r := rewards(entry):
                    chosen[t] = (r, len(r) > sum(x is not None for x in entry.get("rewards") or []))
        out.append({t: statistics.mean(r) for t, (r, _) in chosen.items()})
        if len(out) > 1 and len(chosen) < min_repeat:
            continue
        for t, failures in errors.items():
            infra.setdefault(t, []).extend(failures)
        timed_out |= {t for t, (_, ungraded_timeout) in chosen.items() if ungraded_timeout}
        for t, x in out[-1].items():
            per_task.setdefault(t, []).append(x)
    return Row(ids, per_task, {t: e for t, e in infra.items() if e and t not in per_task}, len(timed_out), out)
