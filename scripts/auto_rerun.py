"""Rerun tasks that infrastructure failures left ungraded, from inside the queue controller (issue #42).

Off unless the controller runs with AUTO_RERUN=1. When a queued job has ended, the planner reads its
results/<JOB_NAME>.json and lists the tasks harbor_hf.grading calls ungraded: the sandbox, model server or verifier
failed, or the job was killed before the task finished. Those tasks, and only those, run again as
<JOB_NAME>-auto1 with the job's own spec (same code, model, flavor, priority), under the queue key <key>-auto1. What
is still ungraded after that runs as -auto2, and then it stops (AUTO_RERUN_ROUNDS). The leaderboard builders read
-auto<n> right after the run it belongs to (harbor_hf.run_index).

Never rerun: tasks with a grade, including a model that ran out of time, context or output (0); jobs a person
cancelled; suites marked `diagnostic`; deferred rows (under 5%) whose job solved nothing; tasks a -fix suite in the queue or an existing -fix result already covers. A job
that failed as a whole is held for a person instead (HELD in the log): see `held`.

Two safeguards (user, 2026-12-28), checked before any results file is read:
  (a) never a spec that costs money (`costs_money`): an API row served by an inference provider (PROVIDER or an
      OpenRouter / router.huggingface.co setting in its env, a non-local *BASE_URL, an api- key) or a spec without a
      capped GPU (cpu-basic and the like).
  (b) never a spec that is off or held (`Skip`): the spec's own "off" flag, a queue key in queue_suites.OFF_KEYS, a row in
      queue_suites.PRUNED_1228_ROWS / TIED_1228_ROWS / SKIP_1228_ROWS / RQ_1228 / OFF_QUEUE, breadchonk, or build_ab_json.HOLD_ROWS
      (unbound-q4km-xhigh).
      The list is computed where the queue is staged (queue_suites is not in the controller) and travels in
      AUTO_RERUN_SKIP; a controller without it plans no rerun at all.
A rerun runs at its parent's position in the queue (gpu_queue.cycle), so the queue order and TB 4.1-last rule hold, and it
counts against the GPU caps like any other launch.
"""

from __future__ import annotations

import base64
import json
import os
import re
import zlib
from pathlib import Path
from urllib.parse import urlparse

from harbor_hf import grading
from harbor_hf.task_ids import TaskIds

ROUNDS = int(os.environ.get("AUTO_RERUN_ROUNDS", 2))
MIN_HELD = 4  # crashed tasks from which a job can count as failed as a whole
# The tasks of a benchmark whose jobs run without TASKS (all of them), minus those no board scores.
BENCH_TASKS = {"terminal-bench-2-1": Path(grading.__file__).with_name("benchmarks") / "tb21_scored_tasks.txt"}
# What a controller needs besides gpu_queue.py (scripts/consolidate_queue.py sends these along).
FILES = ("scripts/auto_rerun.py", "harbor_hf/__init__.py", "harbor_hf/grading.py", "harbor_hf/task_ids.py",
         "harbor_hf/benchmarks/server_error_trials.json", "harbor_hf/benchmarks/tb21_scored_tasks.txt")


def enabled() -> bool:
    return os.environ.get("AUTO_RERUN") == "1"


# ---------------------------------------------------------------- safeguards

CAPPED_GPU = re.compile(r"(h200|rtx-pro-6000)(x\d+)?$")  # the flavors gpu_queue's caps count
LOCAL_HOSTS = {"127.0.0.1", "localhost", "0.0.0.0", "::1"}


def costs_money(spec: dict) -> str | None:
    """(a) Why rerunning this spec would cost money (an API row served by an inference provider), or None."""
    env = spec.get("env") or {}
    if not CAPPED_GPU.match(str(spec.get("flavor") or "")):
        return f"no capped GPU (flavor {spec.get('flavor')}): an API row"
    if env.get("PROVIDER"):
        return f"inference provider {env['PROVIDER']}"
    if str(spec.get("key", "")).startswith("api-"):
        return "API row"
    for k, v in env.items():
        if k.startswith("CODE_B64_"):
            continue
        if "OPENROUTER" in k.upper() or re.search(r"openrouter|router\.huggingface\.co", str(v), re.I):
            return f"provider setting {k}"
        if k.upper().endswith("BASE_URL") and v and (urlparse(str(v)).hostname or str(v)) not in LOCAL_HOSTS:
            return f"provider base URL in {k}"
    return None


class Skip:
    """(b) Specs that are off or held: never rerun."""

    def __init__(self, keys=(), rows=(), prefixes=()):
        self.keys, self.rows, self.prefixes = frozenset(keys), frozenset(rows), tuple(prefixes)

    def why(self, spec: dict) -> str | None:
        queue = spec["labels"]["queue"]
        key = spec.get("key") or queue.split("__", 1)[-1]
        if spec.get("off"):
            return "off the queue"
        if queue in self.keys:
            return "queue key in OFF_KEYS"
        if key.startswith(self.prefixes):
            return "row off the queue"
        # A spec key is its row's key, maybe with -<part> (and the row's -xhigh/-max twin): match on a "-" boundary.
        if any(key == r or key.startswith(r + "-") for r in self.rows):
            return "row pruned, off or held"
        return None

    def to_json(self) -> dict:
        return {"keys": sorted(self.keys), "rows": sorted(self.rows), "prefixes": list(self.prefixes)}

    @classmethod
    def from_queue_suites(cls) -> "Skip":
        """Where the queue is built: OFF_KEYS, PRUNED_1228_ROWS, TIED_1228_ROWS, SKIP_1228_ROWS, RQ_1228 (breadchonk among them), OFF_QUEUE,
        HOLD_ROWS."""
        from scripts import queue_suites as qs
        from scripts.build_ab_json import HOLD_ROWS
        return cls(qs.OFF_KEYS, {*qs.PRUNED_1228_ROWS, *qs.TIED_1228_ROWS, *qs.SKIP_1228_ROWS,
                                *(r for r in qs.RQ_1228 if r not in qs.RQ_1228_BACK), *HOLD_ROWS}, (*qs.OFF_QUEUE, "breadchonk"))

    def pack(self) -> str:
        return base64.b64encode(zlib.compress(json.dumps(self.to_json()).encode(), 9)).decode()

    @classmethod
    def from_env(cls) -> "Skip | None":
        """AUTO_RERUN_SKIP (packed by stage / submit), else computed here if queue_suites can be imported, else None."""
        if os.environ.get("AUTO_RERUN_SKIP"):
            return cls(**json.loads(zlib.decompress(base64.b64decode(os.environ["AUTO_RERUN_SKIP"]))))
        try:
            return cls.from_queue_suites()
        except ImportError:
            return None


def stem(run: str) -> str:
    """A run's name without its part number and -fix: the same for all jobs of one row's attempt in a suite."""
    return re.sub(r"(-\d+)?(-fix(-\d+)?)?$", "", run)


def is_fix(run: str) -> bool:
    return bool(re.search(r"-fix(-\d+)?$", run))


def tasks_of(spec: dict) -> list[str] | None:
    tasks = spec["env"].get("TASKS") or ""
    if tasks.startswith("set:"):
        return None  # a profile task set: not resolved here
    if tasks and tasks != "all":
        return tasks.split(",")
    path = BENCH_TASKS.get(spec["env"].get("BENCHMARK"))
    return path.read_text().split() if path else None


def entries(run: str, results: dict | None, ids: TaskIds) -> dict[str, dict]:
    """{task id: its entry in the run's results file}, hand-listed model-server crashes turned into errors."""
    tasks = grading.drop_server_errors(run, (results or {}).get("tasks") or {})
    return {t: e for name, e in tasks.items() if (t := ids.resolve(name))}


def held(state: str, wanted: list[str], got: dict[str, dict]) -> str | None:
    """Why a job looks broken as a whole (bad model config, server down), so rerunning it would only burn GPU time."""
    crashed = [t for t, e in got.items() if not grading.rewards(e)]
    if not got:
        return "no task finished"
    if len(crashed) >= MIN_HELD and 2 * len(crashed) > len(got):
        return f"{len(crashed)} of {len(got)} finished tasks crashed"
    graded = len(got) - len(crashed)
    if state == "error" and 2 * graded < len(wanted):
        return f"job kept failing with {graded} of {len(wanted)} tasks graded"
    return None


def derive(spec: dict, n: int, tasks: list[str]) -> dict:
    """The spec of rerun n: the job's own, for these tasks only."""
    env = {k: v for k, v in spec["env"].items() if k != "RESUME_FROM"}
    env.update(TASKS=",".join(tasks), JOB_NAME=f"{spec['env']['JOB_NAME']}-auto{n}")
    return {**spec, "env": env, "labels": {**spec["labels"], "queue": f"{spec['labels']['queue']}-auto{n}"},
            **({"key": f"{spec['key']}-auto{n}"} if "key" in spec else {})}


class Hub:
    """Reads results files from the traces datasets."""

    def __init__(self, api):
        self.api = api

    def names(self, repo: str) -> set[str]:
        files = self.api.list_repo_tree(repo, path_in_repo="results", repo_type="dataset")
        return {Path(f.path).stem for f in files if f.path.endswith(".json")}

    def read(self, repo: str, run: str) -> dict | None:
        """results/<run>.json, or None if the run never wrote one."""
        from huggingface_hub.errors import EntryNotFoundError
        try:
            return json.loads(Path(self.api.hf_hub_download(repo, f"results/{run}.json", repo_type="dataset")).read_text())
        except EntryNotFoundError:
            return None


class Planner:
    def __init__(self, hub, say=print, rounds: int = ROUNDS, skip: Skip | None = None):
        """skip None: the off/held list is unknown, so nothing is rerun (safeguard (b) fails closed)."""
        self.hub, self.say, self.rounds, self.skip = hub, say, rounds, skip
        self.skipped: dict[str, str] = {}  # queue key of an ended spec -> why the safeguards keep it from reruns
        self.unread = False  # a results file could not be read in the last plan(): look again next cycle
        self._cache: dict[tuple, dict | None] = {}
        self._said: set[str] = set()

    def _once(self, msg: str) -> None:
        if msg not in self._said:
            self._said.add(msg)
            self.say(msg)

    def _results(self, spec: dict, by_queue: dict) -> dict | None:
        """The results file of an ended job. Cached per set of tries: a relaunch rewrites the file."""
        tries = tuple(sorted(j.id for j in by_queue.get(spec["labels"]["queue"], [])))
        key = (spec["env"]["JOB_NAME"], tries)
        if key not in self._cache:
            self._cache[key] = self.hub.read(spec["env"]["TRACES_REPO"], spec["env"]["JOB_NAME"])
        return self._cache[key]

    def plan(self, specs: list[dict], by_queue: dict, state_of) -> dict[str, list[dict]]:
        """{queue key: its rerun specs so far, oldest first} for the ended jobs that need or had reruns."""
        self.unread = False
        if self.skip is None:
            self._once("AUTO_RERUN: no off/held list (AUTO_RERUN_SKIP), so no rerun is planned")
            return {}
        fixes: dict[tuple, set[str]] = {}  # tasks a -fix job in the queue covers: it gets its own reruns
        for s in specs:
            if is_fix(s["env"]["JOB_NAME"]):
                fixes.setdefault((s["env"]["TRACES_REPO"], stem(s["env"]["JOB_NAME"])), set()).update(tasks_of(s) or [])
        names: dict[str, set[str]] = {}
        out = {}
        for s in specs:
            # "canceled": a person stopped it. "pending" and "live": not ended.
            if s.get("auto_rerun", True) and state_of(s, by_queue) in ("completed", "timeout", "error"):
                if why := costs_money(s) or self.skip.why(s):  # safeguards (a) and (b), before any read
                    self.skipped[s["labels"]["queue"]] = why
                    continue
                try:
                    if reruns := self._reruns(s, by_queue, state_of, fixes, names):
                        out[s["labels"]["queue"]] = reruns
                except Exception as exc:  # e.g. the Hub is down: launch nothing on missing information
                    self.unread = True
                    self.say("Could not check for crashed tasks", s["labels"]["queue"], type(exc).__name__)
        return out

    def _reruns(self, spec, by_queue, state_of, fixes, names) -> list[dict]:
        run, repo, queue = spec["env"]["JOB_NAME"], spec["env"]["TRACES_REPO"], spec["labels"]["queue"]
        if (wanted := tasks_of(spec)) is None:
            self._once(f"HELD {queue}: no task list known for its benchmark")
            return []
        ids = TaskIds(wanted)
        todo, last, out = wanted, spec, []
        for n in range(1, self.rounds + 1):
            state = state_of(last, by_queue)
            if state not in ("completed", "timeout", "error"):
                break  # the last rerun is still to finish, or a person cancelled it
            got = entries(last["env"]["JOB_NAME"], self._results(last, by_queue), ids)
            left = [t for t in todo if not grading.rewards(got.get(t, {}))]
            if n == 1 and left and spec.get("defer") and got and not any(x > 0 for e in got.values() for x in grading.rewards(e)):
                self._once(f"SKIPPED {queue}: deferred row that solved nothing; {len(left)} tasks ungraded")
                break
            if n == 1 and left:
                left = self._uncovered(run, repo, left, ids, fixes, names)
            if not left:
                break
            if why := held(state, todo, got):
                self._once(f"HELD {last['labels']['queue']}: {why}; {len(left)} tasks ungraded, not rerun")
                break
            todo, last = left, derive(spec, n, left)
            out.append(last)
        return out

    def _uncovered(self, run, repo, left, ids, fixes, names) -> list[str]:
        """Without the tasks that a -fix job covers: one in this queue, or an earlier one that graded them."""
        if is_fix(run):
            return left
        covered = fixes.get((repo, stem(run)), set())
        left = [t for t in left if t not in covered]
        if left and repo not in names:
            names[repo] = self.hub.names(repo)
        for other in sorted(names.get(repo, ())):
            if left and is_fix(other) and stem(other) == stem(run):
                got = entries(other, self.hub.read(repo, other), ids)
                left = [t for t in left if not grading.rewards(got.get(t, {}))]
        return left
