import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace as Obj
import unittest
from unittest.mock import ANY, Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import consolidate_queue as c
import gpu_queue as q


def source(name):
    spec = dict(labels={"queue": name, "harbor-orchestrator": "deep-swe"}, namespace=q.NS,
                env={"JOB_NAME": name, "TRACES_REPO": "OpenEvals/test"}, secrets=["HF_TOKEN"], flavor="h200")
    env = dict(H200_CAP="50", RTX_CAP="15", CODE_B64_0=name, QUEUE_B64=c.pack(json.dumps({"suite": [spec]}).encode()))
    return Obj(id=name, labels={"gpu-queue-controller": "1"}, environment=env, flavor="cpu-basic")


class TestHandoff(unittest.TestCase):
    def test_roundtrip(self):
        jobs = [source(k) for k in "abc"]
        queues, archives = c.merge(jobs)
        env = dict(QUEUE_B64=c.pack(json.dumps(queues).encode()), SOURCES="a b c", DIGEST=c.digest(queues, archives))
        with patch.dict(os.environ, env), patch.object(c, "read_sources", return_value=jobs):
            specs = c.restore(None)
            self.assertEqual([s["env"]["CODE_B64_0"] for s in specs], list("abc"))
            jobs[1].environment["CODE_B64_0"] = "other"
            with self.assertRaises(ValueError):
                c.restore(None)

    def test_conflicts(self):
        with self.assertRaises(ValueError):
            c.merge([source("a"), source("a")])
        j = source("a")
        j.flavor = "h200"
        with self.assertRaises(ValueError):
            c.merge([j])

    def test_retry(self):
        s = {"labels": {"queue": "k"}}
        def state(*stages):
            return q.state_of(s, {"k": [Obj(id=str(i), created_at=i, status=Obj(stage=x, message=""))
                                        for i, x in enumerate(stages)]})
        self.assertEqual(state("SCHEDULING", "ERROR"), "live")
        self.assertEqual(state("RUNNING"), "live")
        self.assertEqual(state("COMPLETED"), "completed")
        self.assertEqual(state("ERROR"), "pending")
        self.assertEqual(state("ERROR", "ERROR", "ERROR"), "error")
        s["defer"] = True
        self.assertEqual(state("CANCELED"), "canceled")

    def test_staged_files_start_without_the_repo(self):
        api = Mock()
        api.list_jobs.return_value = [Obj(id="a", labels={}, flavor="cpu-basic")]
        api.run_job.return_value = Obj(id="new")
        with patch.object(c, "read_sources", return_value=[source("a")]), patch.dict(os.environ, HF_TOKEN="x"), patch("builtins.print"):
            c.stage(api, ["a"])
        job = api.run_job.call_args.kwargs
        self.assertIn(c.BOOTSTRAP, job["command"][-1])
        with tempfile.TemporaryDirectory() as tmp:
            env = {"PATH": os.environ["PATH"], "CONTROLLER_FILES": job["env"]["CONTROLLER_FILES"]}
            subprocess.run([sys.executable, "-c", c.BOOTSTRAP], cwd=tmp, env=env, check=True)
            r = subprocess.run([sys.executable, "scripts/consolidate_queue.py"], cwd=tmp, env=env, capture_output=True, text=True)
        self.assertEqual(r.stderr.strip(), c.__doc__.strip())  # imported fine; no command given, so it prints its usage

    def test_farm_jobs_do_not_count(self):
        api = Mock()
        api.list_jobs.return_value = [Obj(labels={"project": "farm"}, flavor="h200x4"), Obj(labels=None, flavor="h200x2")]
        self.assertEqual(q.live_gpus(api), {"h200": 2, "rtx-pro-6000": 0})

    def test_standby(self):
        api = Mock()
        active = Obj(status=Obj(stage="RUNNING"))
        with patch.dict(os.environ, HF_JOB_ID="new", SOURCES="a", DIGEST="hash"), \
                patch.object(c, "restore", return_value=[]), patch.object(q, "cycle") as cycle, \
                patch.object(c, "read_sources", return_value=[active]), patch.object(c.time, "sleep", side_effect=StopIteration):
            with self.assertRaises(StopIteration):
                c.serve(api)
            cycle.assert_called_once_with(api, [], dry=True, planner=None, rt=ANY)
            api.cancel_job.assert_not_called()

    def test_capacity(self):
        specs = c.merge([source(k) for k in "abc"])[0]["suite"]
        specs[0]["flavor"] = "h200x2"
        specs[2]["priority"] = True
        with patch.object(q, "snapshot", return_value=({"h200": 49, "rtx-pro-6000": 15}, {})), \
                patch.object(q, "live_gpus", return_value={"h200": 49}), \
                patch.object(q.time, "sleep"), patch.object(q, "launch") as launch:
            q.cycle(None, specs)
            launch.assert_called_once_with(None, specs[2])

    def test_competing_controller_blocks_launch(self):
        specs = c.merge([source("a")])[0]["suite"]
        with patch.dict(os.environ, QUEUE_B64="set", HF_JOB_ID="current"), \
                patch.object(q, "controllers", return_value={"current", "second"}), \
                patch.object(q, "snapshot", return_value=({"h200": 49, "rtx-pro-6000": 15}, {})), \
                patch.object(q, "launch") as launch:
            self.assertTrue(q.cycle(None, specs))
            launch.assert_not_called()

    def test_timeout_and_returned_slot(self):
        s = {"labels": {"queue": "k"}}
        jobs = [Obj(id=str(i), created_at=i, status=Obj(stage="CANCELED", message="")) for i in range(3)]
        with patch.object(q, "YIELDED", {"0"}):
            self.assertEqual(q.state_of(s, {"k": jobs}), "pending")
            jobs[1].status = Obj(stage="ERROR", message="Job timeout exceeded")
            self.assertEqual(q.state_of(s, {"k": jobs}), "timeout")
