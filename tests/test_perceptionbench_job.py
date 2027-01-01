"""PerceptionBench, Omniscience and HLE-Diamond jobs install run.py's dependencies although the job archive drops its "# /// script" header."""
import re
import unittest
from pathlib import Path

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


if __name__ == "__main__":
    unittest.main()
