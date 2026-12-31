"""scripts/build_speed_json.py on a synthetic run archive and results files."""
import io
import json
import tarfile
import unittest

from scripts import build_speed_json as bs


def pi_line(out, ms, role="assistant"):
    return json.dumps({"type": "message_end", "message": {"role": role, "usage": {"output": out}, "durationMs": ms}})


def archive(trials):
    """A run archive (tar.gz bytes): {trial name: (exception type or None, Pi log lines)}."""
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tf:
        for trial, (exc, log) in trials.items():
            files = {"result.json": json.dumps({"exception_info": {"exception_type": exc} if exc else None})}
            if log is not None:
                files["agent/pi.txt"] = "\n".join(log) + "\n"
            for rel, text in files.items():
                data = text.encode()
                info = tarfile.TarInfo(f"run/{trial}/{rel}")
                info.size = len(data)
                tf.addfile(info, io.BytesIO(data))
    buf.seek(0)
    return buf


class SpeedTest(unittest.TestCase):
    def test_pi_requests_and_rates(self):
        log = [pi_line(1000, 10_000), pi_line(100, 1000), pi_line(500, 0), pi_line(800, 4000, role="user"),
               '{"type": "tool_execution_end", "durationMs": 5}', "not json message_end"]
        self.assertEqual(bs.pi_requests(log), [(1000, 10_000), (100, 1000), (500, 0)])
        # under 256 output tokens or without a duration: left out
        self.assertEqual(bs.rates(bs.pi_requests(log)), [100.0])

    def test_read_archive(self):
        d = bs.read_archive(archive({
            "task-a__x1": ("AgentTimeoutError", [pi_line(600, 2000)]),
            "task-b__x2": (None, [pi_line(300, 1000), pi_line(2000, 10_000)]),
            "task-c__x3": ("RuntimeError", None)}))
        self.assertEqual(sorted(d["rates"]), [200.0, 300.0, 300.0])
        self.assertEqual(d["trials_with_log"], 2)
        self.assertEqual(d["timeouts"], {"task-a": 1, "task-b": 0, "task-c": 0})

    def test_speed_fields(self):
        f = bs.speed_fields([{"run": "r1", "rates": [10.0, 20.0], "trials_with_log": 1},
                             {"run": "r2", "rates": [30.0], "trials_with_log": 1}])
        self.assertEqual((f["tok_s"], f["tok_s_responses"], f["tok_s_trials"], f["tok_s_runs"]), (20.0, 3, 2, ["r1", "r2"]))
        self.assertEqual(bs.speed_fields([]), {"tok_s": None})

    def test_first_attempt(self):
        self.assertEqual(bs.first_attempt(["tb21-pi-x", "tb21-pi-x-fix", "rep2-tb21-pi-x", "rep3-deepswe-pi-x-1",
                                           "req-tb21-pi-x"]), ["tb21-pi-x", "tb21-pi-x-fix", "req-tb21-pi-x"])
        # Ora 2.5bpw v2: its TB 2.1 attempt 1 is a rep3- run of the old row (runs.TB21_ATTEMPT_RUNS)
        self.assertEqual(bs.first_attempt(["rep3-tb21-pi-muse15ora-2p5"]), ["rep3-tb21-pi-muse15ora-2p5"])


class TimeoutTest(unittest.TestCase):
    IDS = ["task-a", "task-b", "task-c", "task-d"]

    def test_graded_timeouts_count_from_the_archive(self):
        # results.json of an older run lists no graded_errors: the archive says task-a timed out
        first = {"task-a": {"rewards": [0.0], "errors": []}, "task-b": {"rewards": [1.0], "errors": []},
                 "task-c": {"rewards": [], "errors": [{"error": "RuntimeError"}]}}
        self.assertEqual(bs.timeouts([(first, {"task-a": 1, "task-b": 0, "task-c": 0})], self.IDS), (1, 2))

    def test_last_run_that_graded_a_task_wins(self):
        first = {"task-a": {"rewards": [0.0], "errors": []}, "task-c": {"rewards": [], "errors": [{"error": "RuntimeError"}]}}
        fix = {"task-a": {"rewards": [1.0], "errors": []}, "task-c": {"rewards": [0.0], "errors": []}}
        # task-a's timeout in the first run is replaced by the fix run's trial; task-c graded only in the fix
        self.assertEqual(bs.timeouts([(first, {"task-a": 1}), (fix, {"task-a": 0, "task-c": 1})], self.IDS), (1, 2))

    def test_without_an_archive_the_results_file_counts(self):
        entries = {"task-a": {"rewards": [0.0], "errors": [], "graded_errors": [{"error": "AgentTimeoutError", "reward": 0.0}]},
                   "task-b": {"rewards": [], "errors": [{"error": "AgentTimeoutError"}]},   # ungraded: counts 0
                   "task-d": {"rewards": [1.0], "errors": []}}
        self.assertEqual(bs.timeouts([(entries, None)], self.IDS), (2, 3))


if __name__ == "__main__":
    unittest.main()
