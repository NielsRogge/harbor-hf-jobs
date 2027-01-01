"""PerceptionBench, Omniscience and HLE-Diamond jobs install run.py's dependencies although the job archive drops its "# /// script" header."""
import importlib.util
import os
import re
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


if __name__ == "__main__":
    unittest.main()
