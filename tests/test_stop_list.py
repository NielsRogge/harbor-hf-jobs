import os
import sys
import unittest
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace as Obj
from unittest.mock import Mock, patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
import gpu_queue as q  # noqa: E402
from scripts import stop_list as sl  # noqa: E402


def spec(queue, flavor="h200"):
    return {"labels": {"queue": queue}, "flavor": flavor, "env": {}, "image": "x", "command": []}


class Clock:
    def __init__(self):
        self.t = 1000.0

    def __call__(self):
        return self.t


class MatchTest(unittest.TestCase):
    def setUp(self):
        self.stop = q.stop_normalize({
            "rows": {"unbound-q4km": {"reason": "dropped", "added": "2026-12-28T19:00:00Z"}},
            "keys": {"tb41-pi__qwen4-q4": {"reason": "one spec"}},
            "suites": ["ab-pi-rep3"],
            "prefixes": {"nanb43-": {"reason": "lab"}, "ora-": {}},
        })

    def m(self, queue):
        r = q.stop_match(self.stop, queue)
        return r and r[:2]

    def test_rows_strip_parts_and_auto_reruns(self):
        self.assertEqual(self.m("deepswe-pi-mig__unbound-q4km-3"), ("rows", "unbound-q4km"))
        self.assertEqual(self.m("tb21-pi__unbound-q4km"), ("rows", "unbound-q4km"))
        self.assertEqual(self.m("tb21-pi__unbound-q4km-auto1"), ("rows", "unbound-q4km"))
        self.assertEqual(self.m("deepswe-pi__unbound-q4km-2-auto2"), ("rows", "unbound-q4km"))
        self.assertIsNone(self.m("ab-pi-rest__unbound-q4km-xhigh"))  # the twin row is a separate entry
        self.assertIsNone(self.m("tb21-pi__unbound-q4kmx"))

    def test_keys_suites_prefixes(self):
        self.assertEqual(self.m("tb41-pi__qwen4-q4"), ("keys", "tb41-pi__qwen4-q4"))
        self.assertEqual(self.m("tb41-pi__qwen4-q4-auto1"), ("keys", "tb41-pi__qwen4-q4"))
        self.assertIsNone(self.m("tb41-pi__qwen4-q4-2"))
        self.assertIsNone(self.m("tb21-pi__qwen4-q4"))
        self.assertEqual(self.m("ab-pi-rep3__tcap-fp8"), ("suites", "ab-pi-rep3"))
        self.assertIsNone(self.m("ab-pi-rep2__tcap-fp8"))
        self.assertEqual(self.m("rep2-tb21-pi__nanb43-q8"), ("prefixes", "nanb43-"))
        self.assertEqual(self.m("puli-tb21-pi__ora-puli"), ("prefixes", "ora-"))  # another source's key

    def test_normalize_rejects_garbage(self):
        with self.assertRaises(ValueError):
            q.stop_normalize(["x"])
        with self.assertRaises(ValueError):
            q.stop_normalize({"rows": "x"})
        self.assertEqual(q.stop_normalize({}), {k: {} for k in q.STOP_KINDS})


class StopListTest(unittest.TestCase):
    def make(self, fetch):
        self.clock, self.logs = Clock(), []
        return q.StopList(fetch=fetch, clock=self.clock, log=lambda *a: self.logs.append(" ".join(map(str, a))))

    def test_fetch_failure_keeps_the_last_good_list(self):
        answers = [("a", {"rows": ["x"]}), RuntimeError("down"), ("a", None)]

        def fetch(known):
            r = answers.pop(0)
            if isinstance(r, Exception):
                raise r
            return r
        st = self.make(fetch)
        st.refresh(force=True)
        self.assertTrue(st.why(spec("s__x")))
        st.refresh(force=True)  # fails
        self.assertFalse(st.read_ok)
        self.assertTrue(st.why(spec("s__x-2")))
        self.assertTrue(st.blocking())
        st.refresh(force=True)  # unchanged revision: no download, same list
        self.assertTrue(st.read_ok and st.why(spec("s__x")))
        self.assertTrue(any("keeping the last good list" in x for x in self.logs))

    def test_cold_start_blocks_indefinitely(self):
        fetch = Mock(side_effect=RuntimeError("401"))
        st = self.make(fetch)
        st.refresh(force=True)
        self.assertTrue(st.blocking())
        self.clock.t += 3600
        st.refresh(force=True)
        self.assertTrue(st.blocking())
        self.clock.t += 2
        self.assertTrue(st.blocking())
        self.assertFalse(st.loaded)
        self.assertIsNone(st.why(spec("s__x")))

    def test_cold_start_ends_on_first_good_read(self):
        answers = [RuntimeError("x"), ("b", {})]

        def fetch(known):
            r = answers.pop(0)
            if isinstance(r, Exception):
                raise r
            return r
        st = self.make(fetch)
        st.refresh(force=True)
        self.assertTrue(st.blocking())
        st.refresh(force=True)
        self.assertFalse(st.blocking())

    def test_rate_limit_and_skip_logged_once_then_released(self):
        data = {"rows": {"x": {"reason": "r"}}}
        fetch = Mock(side_effect=lambda known: ("a", data) if known != "a" else ("a", None))
        st = self.make(fetch)
        st.refresh()
        st.refresh()  # within STOP_MAX_AGE: no read
        self.assertEqual(fetch.call_count, 1)
        st.why(spec("s__x"))
        st.why(spec("s__x"))
        self.assertEqual(sum("STOP skip s__x" in x for x in self.logs), 1)
        fetch.side_effect = lambda known: ("b", {})
        self.clock.t += q.STOP_MAX_AGE
        st.refresh()
        self.assertIsNone(st.why(spec("s__x")))
        self.assertTrue(any("STOP released s__x" in x for x in self.logs))


class CycleTest(unittest.TestCase):
    def setUp(self):
        q.STOP = None
        q.YIELDED.clear()

    def tearDown(self):
        q.STOP = None

    def run_cycle(self, fetch, specs, dry=False):
        api = Mock()
        api.list_jobs.return_value = []
        api.run_job.side_effect = lambda **kw: Obj(id="j-" + kw["labels"]["queue"])
        q.STOP = q.StopList(fetch=fetch, log=lambda *a: None)
        with patch.dict(os.environ, {"HF_TOKEN": "x"}, clear=False), patch.object(q, "say"):
            os.environ.pop("QUEUE_B64", None)
            q.cycle(api, specs, dry=dry)
        return [c.kwargs["labels"]["queue"] for c in api.run_job.call_args_list]

    def test_stopped_specs_are_not_launched(self):
        specs = [spec("tb41-pi__a"), spec("tb41-pi__b-1"), spec("deepswe-pi__b-2"), spec("puli-tb21-pi__ora-puli")]
        fetch = lambda known: ("a", {"rows": ["b"], "keys": ["puli-tb21-pi__ora-puli"]})  # noqa: E731
        self.assertEqual(self.run_cycle(fetch, specs), ["tb41-pi__a"])

    def test_cold_start_launches_nothing(self):
        fetch = Mock(side_effect=RuntimeError("down"))
        self.assertEqual(self.run_cycle(fetch, [spec("tb41-pi__a")]), [])

    def test_off_and_stop_together(self):
        s = spec("tb41-pi__a")
        s["off"] = True
        self.assertEqual(self.run_cycle(lambda k: ("a", {}), [s, spec("tb41-pi__c")]), ["tb41-pi__c"])


class VerifyHelperTest(unittest.TestCase):
    def test_launched_after_stop(self):
        stop = q.stop_normalize({"rows": {"x": {"reason": "r", "added": "2026-12-28T19:00:00Z"}}})
        t = lambda h, m: datetime(2026, 12, 28, h, m, tzinfo=timezone.utc)  # noqa: E731
        jobs = [{"id": "1", "labels": {"queue": "s__x-1"}, "created": t(18, 0)},
                {"id": "2", "labels": {"queue": "s__x-2"}, "created": t(19, 2)},
                {"id": "3", "labels": {"queue": "s__x-3"}, "created": t(19, 30)},
                {"id": "4", "labels": {"queue": "s__y"}, "created": t(19, 30)}]
        got = {j["id"]: st for j, st, _ in sl.launched_after_stop(stop, jobs)}
        self.assertEqual(got, {"1": "INFO", "2": "INFO", "3": "FAIL"})

    def test_uploading_guard(self):
        self.assertIsNone(sl.uploading(["Tasks: 10 queued", "PROGRESS finished=3 scored=3 errored=0"]))
        self.assertIn("finished", sl.uploading(["Tasks: 10 queued", "PROGRESS finished=10 scored=9 errored=1"]))
        self.assertIn("upload", sl.uploading(["Final upload step failed; retrying in 10 min"]))

    def test_job_sandboxes_by_ready_id_and_trial(self):
        sb = lambda i, sess="": Obj(id=i, labels={"hf-sandbox": "1", "harbor-session": sess})  # noqa: E731
        a, b, c, d = "6b35a3628ed4b5948f9f0101", "6b35a3628ed4b5948f9f0102", "6b35a3628ed4b5948f9f0103", "6b35a3628ed4b5948f9f0104"
        boxes = [sb(a), sb(b), sb(c, "django__django-1__AbCdEf1__env"), sb(d)]
        text = "\n".join([f"[x] HF sandbox ready: {a}", f"HF sandbox ready: {b}", "trial django__django-1__AbCdEf1 started",
                          f"controller {d} (not a ready line)", "HF sandbox ready: 6b35a3628ed4b5948f9fffff"])
        self.assertEqual([s.id for s in sl.job_sandboxes(text, boxes)], [a, b, c])
        self.assertEqual(sl.job_sandboxes("no sandboxes here", boxes), [])


if __name__ == "__main__":
    unittest.main()
