"""Automatic reruns of crashed tasks (scripts/auto_rerun.py), without the Hub or HF Jobs."""
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace as Obj
from unittest.mock import Mock, patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import consolidate_queue as c
import gpu_queue as q
from scripts import auto_rerun as ar

REPO = "OpenEvals/test"
OK = {"rewards": [1.0], "errors": []}
ZERO = {"rewards": [0.0], "errors": []}
DEAD = {"rewards": [], "errors": [{"error": "RuntimeError", "message": "HF sandbox unreachable"}]}
SLOW = {"rewards": [], "errors": [{"error": "AgentTimeoutError"}]}


def spec(run, tasks="a,b,c,d,e,f", **kw):
    env = {"JOB_NAME": run, "TRACES_REPO": REPO, "MODEL": "m", "BENCHMARK": "deep-swe", "RESUME_FROM": "x"}
    if tasks:
        env["TASKS"] = tasks
    return {"key": run, "labels": {"queue": f"s__{run}", "harbor-orchestrator": "deep-swe"}, "env": env,
            "flavor": "h200", "priority": True, **kw}


class FakeHub:
    def __init__(self, **files):
        self.files, self.down = {k.replace("_", "-"): v for k, v in files.items()}, False

    def names(self, repo):
        return set(self.files)

    def read(self, repo, run):
        if self.down:
            raise OSError("down")
        return {"tasks": self.files[run]} if run in self.files else None


class AutoRerunTest(unittest.TestCase):
    def setUp(self):
        self.jobs, self.log = {}, []

    def job(self, run, *stages, message=""):
        self.jobs[f"s__{run}"] = [Obj(id=f"{run}/{i}", created_at=i, status=Obj(stage=x, message=message))
                                  for i, x in enumerate(stages)]

    def plan(self, hub, *specs):
        self.planner = ar.Planner(hub, lambda *a: self.log.append(" ".join(map(str, a))))
        return [r for rs in self.planner.plan(list(specs), self.jobs, q.state_of).values() for r in rs]

    def test_only_crashed_tasks_with_the_same_settings(self):
        self.job("r-1", "COMPLETED")
        base = spec("r-1")
        out, = self.plan(FakeHub(r_1=dict(a=OK, b=ZERO, c=SLOW, d=DEAD, e=OK, f=OK)), base)
        self.assertEqual(out["env"], {"JOB_NAME": "r-1-auto1", "TRACES_REPO": REPO, "MODEL": "m",
                                      "BENCHMARK": "deep-swe", "TASKS": "d"})
        self.assertEqual(out["labels"], {"queue": "s__r-1-auto1", "harbor-orchestrator": "deep-swe"})
        self.assertEqual((out["flavor"], out["priority"]), ("h200", True))
        self.assertEqual(base, spec("r-1"))  # the job's own spec is untouched

    def test_waits_for_the_job_and_respects_a_cancel(self):
        hub = FakeHub(r=dict(a=OK, b=OK, c=OK, d=DEAD))
        for stages in [(), ("RUNNING",), ("ERROR",), ("CANCELED",) * 3]:
            self.job("r", *stages)
            self.assertEqual(self.plan(hub, spec("r")), [], stages)

    def test_job_time_limit_reruns_the_unfinished_tasks(self):
        self.job("r", "ERROR", message="Job timeout")
        out, = self.plan(FakeHub(r=dict(a=OK, b=OK)), spec("r"))
        self.assertEqual(out["env"]["TASKS"], "c,d,e,f")

    def test_two_rounds_then_stop(self):
        hub = FakeHub(r=dict(a=OK, b=OK, c=OK, d=OK, e=DEAD, f=DEAD), r_auto1=dict(e=OK, f=DEAD), r_auto2=dict(f=DEAD))
        self.job("r", "COMPLETED")
        self.job("r-auto1", "RUNNING")
        self.assertEqual([s["env"]["JOB_NAME"] for s in self.plan(hub, spec("r"))], ["r-auto1"])
        self.job("r-auto1", "COMPLETED")
        out = self.plan(hub, spec("r"))
        self.assertEqual([(s["env"]["JOB_NAME"], s["env"]["TASKS"]) for s in out], [("r-auto1", "e,f"), ("r-auto2", "f")])
        self.job("r-auto2", "COMPLETED")
        self.assertEqual([q.state_of(s, self.jobs) for s in self.plan(hub, spec("r"))], ["completed", "completed"])

    def test_broken_jobs_are_held(self):
        self.job("r", "ERROR", "ERROR", "ERROR")
        for files in [{}, {"r": dict(a=OK, b=DEAD, c=DEAD, d=DEAD, e=DEAD)}, {"r": dict(a=OK)}]:
            self.log.clear()
            self.assertEqual(self.plan(FakeHub(**files), spec("r")), [])
            self.assertIn("HELD s__r", self.log[0])

    def test_tasks_of_a_fix_job_are_left_to_it(self):
        self.job("r-1", "COMPLETED")
        crashed = dict(a=OK, b=OK, c=OK, d=DEAD, e=DEAD, f=DEAD)
        fix = spec("r-fix-1", "d")  # queued; and an earlier fix, no longer in the queue, graded e
        out, = self.plan(FakeHub(r_1=crashed, r_fix_2=dict(e=ZERO, f=DEAD), other_fix=dict(f=OK)), spec("r-1"), fix)
        self.assertEqual(out["env"]["TASKS"], "f")

    def test_a_fix_job_gets_its_own_reruns(self):
        self.job("r-fix", "COMPLETED")
        out, = self.plan(FakeHub(r_fix=dict(a=DEAD, b=OK)), spec("r-fix", "a,b"))
        self.assertEqual((out["env"]["JOB_NAME"], out["env"]["TASKS"]), ("r-fix-auto1", "a"))

    def test_unreadable_results_launch_nothing_and_are_retried(self):
        self.job("r", "COMPLETED")
        hub = FakeHub(r=dict(a=OK, b=OK, c=OK, d=DEAD, e=OK, f=OK))
        hub.down = True
        self.assertEqual(self.plan(hub, spec("r")), [])
        self.assertTrue(self.planner.unread)
        hub.down = False
        self.assertEqual(len(self.planner.plan([spec("r")], self.jobs, q.state_of)), 1)
        self.assertFalse(self.planner.unread)

    def test_benchmark_run_without_a_task_list(self):
        self.job("r", "COMPLETED")
        s = spec("r", None)
        tasks = (ROOT / "harbor_hf/benchmarks/tb21_scored_tasks.txt").read_text().split()
        self.assertEqual((len(set(tasks)), "install-windows-3.11" in tasks), (88, False))
        done = {t[:32]: OK for t in tasks} | {"qemu-startup": DEAD, "install-windows-3.11": DEAD}
        self.assertEqual(self.plan(FakeHub(r=done), s), [])  # deep-swe without TASKS: held
        s["env"]["BENCHMARK"] = "terminal-bench-2-1"
        self.assertEqual(self.plan(FakeHub(r=done), s)[0]["env"]["TASKS"], "qemu-startup")

    def test_diagnostic_suites_are_skipped(self):
        self.job("r", "COMPLETED")
        self.assertEqual(self.plan(FakeHub(r=dict(a=OK, b=DEAD)), spec("r", auto_rerun=False)), [])

    def test_deferred_rows_that_solve_nothing_are_skipped(self):
        self.job("r", "COMPLETED")
        for grade, n in [(ZERO, 0), (OK, 1)]:
            out = self.plan(FakeHub(r=dict(a=grade, b=ZERO, c=ZERO, d=ZERO, e=ZERO, f=DEAD)), spec("r", defer=True))
            self.assertEqual([s["defer"] for s in out], [True] * n)
        self.assertIn("SKIPPED s__r", self.log[0])

    def test_stem(self):
        for run in ("x-q8", "x-q8-3", "x-q8-fix", "x-q8-fix-2", "x-q8-1-fix"):
            self.assertEqual(ar.stem(run), "x-q8")


class ControllerTest(unittest.TestCase):
    def cycle(self, planner):
        job = Obj(id="1", created_at=1, status=Obj(stage="COMPLETED", message=""))
        with patch.object(q, "snapshot", return_value=({"h200": 0, "rtx-pro-6000": 0}, {"s__r": [job]})), \
                patch.object(q, "live_gpus", return_value={"h200": 0}), patch.object(q, "launch", return_value="id") as launch, \
                patch("builtins.print"):
            return q.cycle(None, [spec("r")], planner=planner), [a.args[1]["env"]["JOB_NAME"] for a in launch.call_args_list]

    def test_off_by_default(self):
        with patch.dict(os.environ):
            os.environ.pop("AUTO_RERUN", None)
            self.assertIsNone(q.rerun_planner(None))
        self.assertEqual(self.cycle(None), (False, []))

    def test_launches_the_rerun_and_goes_on(self):
        hub = FakeHub(r=dict(a=OK, b=OK, c=OK, d=DEAD, e=OK, f=OK))
        self.assertEqual(self.cycle(ar.Planner(hub)), (True, ["r-auto1"]))
        hub.down = True
        self.assertEqual(self.cycle(ar.Planner(hub, lambda *a: None)), (True, []))  # not done: looks again

    def test_standby_gets_the_files_only_when_on(self):
        src = Obj(id="a", labels={"gpu-queue-controller": "1"}, flavor="cpu-basic", environment={})
        for on in (False, True):
            api = Mock()
            api.list_jobs.return_value = [Obj(id="a", labels={}, flavor="cpu-basic")]
            api.run_job.return_value = Obj(id="new")
            with patch.object(c, "read_sources", return_value=[src]), patch.object(c, "merge", return_value=({}, {})), \
                    patch.dict(os.environ, {"HF_TOKEN": "x", "AUTO_RERUN": "1" if on else "0"}), patch("builtins.print"):
                c.stage(api, ["a"])
            env = api.run_job.call_args.kwargs["env"]
            self.assertEqual((env.get("AUTO_RERUN"), "scripts/auto_rerun.py" in c.unpack(env["CONTROLLER_FILES"])),
                             ("1", True) if on else (None, False))
        # the files are all the planner needs
        with tempfile.TemporaryDirectory() as tmp:
            clean = {"PATH": os.environ["PATH"], "CONTROLLER_FILES": env["CONTROLLER_FILES"], "AUTO_RERUN": "1"}
            subprocess.run([sys.executable, "-c", c.BOOTSTRAP], cwd=tmp, env=clean, check=True)
            code = ("import sys; sys.path.insert(0, 'scripts'); import consolidate_queue as c; p = c.q.rerun_planner(None); "
                    "from harbor_hf import grading; grading.server_error_trials(); from scripts import auto_rerun as a; "
                    "assert a.__file__.startswith(sys.argv[1]); "
                    "assert len(a.tasks_of({'env': {'BENCHMARK': 'terminal-bench-2-1'}})) == 88")
            r = subprocess.run([sys.executable, "-c", code, str(Path(tmp).resolve())], cwd=tmp, env=clean, capture_output=True, text=True)
            self.assertEqual(r.returncode, 0, r.stderr)


if __name__ == "__main__":
    unittest.main()
