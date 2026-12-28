"""AutomationBench -fix runs: local.py runs only TASKS, evals/api/ab_merge.py puts their results in place of the originals."""
import importlib.util
import json
import subprocess
import tempfile
import types
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, ROOT / path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


merge_mod = _load("ab_merge", "evals/api/ab_merge.py")
local = _load("ab_local_fix", "evals/api/local.py")


def t(name, passed, stop="stop", **kw):
    return {"name": name, "score": 1.0 if passed else 0.0, "passed": passed, "stop_reasons": ["tool_calls", stop],
            "input_tokens": 10, **kw}


class MergeTest(unittest.TestCase):
    def setUp(self):
        self.orig = {"hr": [t("hr.a", True), t("hr.b", False, "error")],
                     "sales": [t("sales.c", False, "error"), t("sales.d", True)]}
        self.fix = {"hr": [t("hr.b", True)], "sales": [t("sales.c", False)]}

    def test_fix_replaces_only_its_tasks(self):
        merged, replaced = merge_mod.merge(self.orig, [self.fix])
        self.assertEqual(replaced, ["hr.b", "sales.c"])
        self.assertEqual([x["name"] for x in merged["hr"]], ["hr.a", "hr.b"])
        self.assertTrue(merged["hr"][1]["passed"] and merged["hr"][1]["fix"])
        self.assertNotIn("fix", merged["hr"][0])
        self.assertFalse(self.orig["hr"][1]["passed"])  # the original is not modified
        s = merge_mod.summarize(merged, {"subset": "x", "tasks_expected": 4})
        self.assertEqual((s["tasks"], s["pass_rate"], s["ended_without_stop"]), (4, 75.0, 0))
        self.assertEqual(s["by_domain"], {"hr": 100.0, "sales": 50.0})
        self.assertEqual(s["input_tokens"], 40)

    def test_later_fix_wins_and_unknown_task_fails(self):
        merged, _ = merge_mod.merge(self.orig, [self.fix, {"sales": [t("sales.c", True)]}])
        self.assertTrue(merged["sales"][0]["passed"])
        with self.assertRaises(ValueError):
            merge_mod.merge(self.orig, [{"hr": [t("hr.zzz", True)]}])

    def test_cli_on_local_copy(self):
        with tempfile.TemporaryDirectory() as d:
            for run, res, meta in (("r", self.orig, {"tasks_expected": 4, "pass_rate": 50.0, "job_id": "j"}),
                                   ("r-fix", self.fix, {"tasks_expected": 2})):
                p = Path(d) / run / "attempt-1"
                p.mkdir(parents=True)
                for dom, ts in res.items():
                    (p / f"{dom}.json").write_text(json.dumps(ts))
                (p / "summary.json").write_text(json.dumps(meta))
            out = subprocess.run(["python3", str(ROOT / "evals/api/ab_merge.py"), "r", "--local", d],
                                 capture_output=True, text=True, check=True).stdout
        s = json.loads(out)
        self.assertEqual((s["pass_rate"], s["original_pass_rate"], s["merged_from"]), (75.0, 50.0, ["r", "r-fix"]))
        self.assertNotIn("job_id", s)


class OnlyTasksTest(unittest.TestCase):
    def test_subset_cut_to_tasks(self):
        calls = []

        def run(cmd, *a, **kw):
            calls.append(cmd)
            out = json.dumps({"hr": ["hr.a", "hr.b"], "sales": ["sales.c", "sales.d"]}) if api.LIST_TASKS in cmd else ""
            return subprocess.CompletedProcess(cmd, 0, stdout="log line\n" + out)

        api = types.SimpleNamespace(AUTOBENCH_DOMAINS=["finance", "hr", "sales"], LIST_TASKS="LIST",
                                    subprocess=types.SimpleNamespace(run=run))
        local.only_tasks(api, ["sales.c", "hr.b"])
        self.assertEqual(api.AUTOBENCH_DOMAINS, ["hr", "sales"])
        r = api.subprocess.run(["uv", "run", "python", "-c", "LIST", *api.AUTOBENCH_DOMAINS])
        self.assertEqual(json.loads(r.stdout.splitlines()[-1]), {"hr": ["hr.b"], "sales": ["sales.c"]})
        self.assertEqual(api.subprocess.run(["git", "clone"]).stdout, "log line\n")  # other commands pass through


class FixSuiteTest(unittest.TestCase):
    def test_suite(self):
        from scripts.queue_suites import SUITES, parse_settings

        cfg, base = SUITES["ab-pi-top30-fix"], SUITES["ab-pi-top30"]
        self.assertTrue(cfg["fix"] and cfg["priority"])
        self.assertEqual(cfg["fix_prefix"], "ab-pi-top30")
        self.assertEqual(cfg["rows"], [r for r in base["rows"] if r[0] == "api-dsf"])
        self.assertEqual(parse_settings(cfg["env"]), parse_settings(base["env"]))


if __name__ == "__main__":
    unittest.main()
