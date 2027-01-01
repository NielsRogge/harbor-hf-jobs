"""PerceptionBench, Omniscience and HLE-Diamond jobs install run.py's dependencies although the job archive drops its "# /// script" header."""
import contextlib
import importlib.util
import io
import json
import os
import re
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]


class PerceptionBenchJobTest(unittest.TestCase):
    def test_dependencies_are_on_the_command_line(self):
        script = (ROOT / "scripts/run_benchmark.sh").read_text()
        for bench in ("perceptionbench", "omniscience", "hle"):
            header = re.search(r"^# dependencies = \[(.*)\]$", (ROOT / f"evals/{bench}/run.py").read_text(), re.M)[1]
            branch = script.split(f"== {bench} ]]", 1)[1].split("\nfi\n", 1)[0]
            given = [a or b for a, b in re.findall(r'--with (?:"([^"]+)"|(\S+))', branch)]
            self.assertEqual(re.findall(r'"([^"]+)"', header), given)
            self.assertIn("--no-project", branch)

    def test_exl3_revisions_get_their_own_results_folder(self):
        for bench in ("perceptionbench", "omniscience", "hle"):
            spec = importlib.util.spec_from_file_location(f"{bench}_run", ROOT / f"evals/{bench}/run.py")
            run = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(run)
            with mock.patch.dict(os.environ, {"EXL3_REVISION": "f4660a27f1db"}):
                self.assertEqual(run.revision_tag(), "__f4660a27")
            with mock.patch.dict(os.environ):
                os.environ.pop("EXL3_REVISION", None)
                self.assertEqual(run.revision_tag(), "")

    def test_hle_without_image_input(self):
        """HLE_NO_IMAGES: image questions are never sent and count as wrong; a timed-out answer is not asked again."""
        spec = importlib.util.spec_from_file_location("hle_run", ROOT / "evals/hle/run.py")
        run = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(run)
        qs = [{"id": "a", "question": "q", "image": "", "answer": "1", "partition": "knowledge"},
              {"id": "b", "question": "q", "image": "data:image/png;base64,", "answer": "1", "partition": "reasoning"}]
        ask = mock.Mock(return_value={"response": "1", "finish_reason": "stop", "usage": {}})
        api = mock.Mock()
        api.dataset_info.return_value.private = True
        out = io.StringIO()
        argv = ["run.py", "--model", "o/m", "--provider", "x", "--base-url", "http://localhost", "--no-images"]
        with tempfile.TemporaryDirectory() as d, contextlib.chdir(d), \
                mock.patch.dict(sys.modules, {"huggingface_hub": mock.Mock(HfApi=lambda: api)}), mock.patch.object(sys, "argv", argv), \
                mock.patch.multiple(run, load=lambda: qs, client=mock.Mock(), ask=ask, judge=lambda *a: {"correct": True}), \
                contextlib.redirect_stdout(out):
            run.main()
        s = json.loads(out.getvalue().split("SUMMARY ")[1])
        self.assertEqual((ask.call_count, s["missing"], s["not_sent"]), (1, 0, 1))
        self.assertEqual((s["overall"]["accuracy"], s["image"]["accuracy"], s["text"]["accuracy"]), (50.0, 0.0, 100.0))
        slow = mock.Mock(side_effect=TimeoutError("slow"))
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertIn("error", run.retry(slow, 8, "q"))
        self.assertEqual(slow.call_count, 1)


if __name__ == "__main__":
    unittest.main()
