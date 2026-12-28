"""Offline regression coverage for data, resume, and configuration mutation paths."""

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from harbor_hf import grading, live, registry, run
from harbor_hf.dockerfile import _parse_dockerfile
from harbor_hf.dockerfile_replay import (
    BuildState,
    final_stage,
    json_array,
    parse_kv,
    substitute,
)
from harbor_hf.task_ids import TaskIds


class TaskAndGradingPaths(unittest.TestCase):
    def test_exact_task_ids_take_precedence_over_short_names(self):
        ids = TaskIds(["app", "apple", "pear"])
        self.assertEqual(ids.matches("app"), ["app"])
        self.assertEqual(ids.matches("app"), ["app"])
        self.assertIsNone(ids.resolve("ap"))
        self.assertEqual(ids.resolve("pear"), "pear")
        self.assertEqual(ids.resolve("p"), "pear")

    def test_duplicate_exact_task_id_remains_ambiguous(self):
        ids = TaskIds(["x", "x", "xy"])
        self.assertEqual(ids.matches("x"), ["x", "x"])
        self.assertIsNone(ids.resolve("x"))
        self.assertIsNone(ids.resolve("xyy"))

    def test_reward_verdicts_are_mutually_consistent(self):
        self.assertEqual(grading.rewards({"rewards": [1.0, None], "errors": [
            {"error": "AgentTimeoutError"}, {"error": "RuntimeError"},
        ]}), [1.0, 0.0])
        self.assertEqual(grading.infra_errors({"errors": [
            {"error": "VerifierTimeoutError"}, {}, {"error": "AgentTimeoutError"},
        ]}), ["VerifierTimeoutError", "no reward"])

    def test_a_model_failure_is_zero_not_added_to_a_verifier_reward(self):
        entry = {"rewards": [0.75], "errors": [{"error": "ContextWindowExceededError"}]}
        self.assertEqual(grading.rewards(entry), [0.75, 0.0])
        self.assertEqual(grading.infra_errors(entry), [])

    def test_server_error_snapshots_are_dropped_before_coverage(self):
        with patch.object(grading, "server_error_trials",
                          return_value={"bad-run": frozenset({"task-a"})}):
            dropped = grading.drop_server_errors(
                "bad-run-seg3", {"task-a": {"rewards": [1.0]}, "task-b": {"rewards": [0.0]}}
            )
        self.assertEqual(dropped["task-a"], {"rewards": [], "errors": [{"error": "ModelServerError"}]})
        self.assertEqual(dropped["task-b"]["rewards"], [0.0])


class ResumeAndRunPaths(unittest.TestCase):
    def test_rewards_by_task_ignores_ambiguous_and_unknown_result_keys(self):
        results = [{"job": "r",
                    "tasks": {"app": {"rewards": [1.0, 0.0]},
                              "ap": {"rewards": [1.0]},
                              "unknown": {"rewards": [1.0]}}}]
        counts = run.rewards_by_task(results, ["app", "apple", "pear"])
        self.assertEqual(counts, {"app": 2, "apple": 0, "pear": 0})

    def test_resume_filters_completed_partial_and_missing_results(self):
        ids = ["task-a", "task-b", "task-c"]
        with patch.object(run, "load_results", side_effect=[
            {"tasks": {"task-a": {"rewards": [1.0, 1.0]},
                       "task-b": {"rewards": [1.0]}}},
            None,
        ]):
            remaining = run.resume_remaining(
                "OpenEvals/test", ["demo-org-task-a-task-b", "old-run"], ids,
                n_attempts=2, model_id="org/task",
            )
        self.assertEqual(remaining, ["task-b", "task-c"])

    def test_resume_requires_a_traces_repo(self):
        with self.assertRaisesRegex(SystemExit, "RESUME_FROM"):
            run.resume_remaining(None, ["r"], ["task-a"], 1, "org/model")

    def test_unset_agent_values_are_removed_recursively(self):
        self.assertEqual(run._drop_unset({
            "name": "agent",
            "empty": "",
            "default": "default",
            "null": None,
            "nested": {"keep": "value", "drop": "default"},
        }), {"name": "agent", "nested": {"keep": "value"}})

    def test_environment_config_requires_credentials_and_sets_modal_limits(self):
        args = SimpleNamespace(sandbox="modal")
        del args
        with patch.dict("os.environ", {"E2B_API_KEY": ""}, clear=False):
            with self.assertRaisesRegex(SystemExit, "E2B_API_KEY"):
                run.environment_config("e2b")
        with patch.dict("os.environ", {"MODAL_TOKEN_ID": "id", "MODAL_TOKEN_SECRET": "secret",
                                       "MODAL_SANDBOX_TIMEOUT_SEC": "1234",
                                       "MODAL_SANDBOX_IDLE_TIMEOUT_SEC": "456"},
                        clear=False):
            cfg = run.environment_config("modal", sandbox_lifetime=9999)
        self.assertEqual(cfg["kwargs"], {
            "sandbox_timeout_secs": 1234,
            "sandbox_idle_timeout_secs": 456,
        })

    def test_modal_lifetime_uses_slowest_task_and_caps_at_24_hours(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for name, agent, verifier, build in [
                ("slow", 3600, 600, 600),
                ("huge", 100000, 1000, 1000),
            ]:
                task = root / name
                task.mkdir()
                (task / "task.toml").write_text(
                    "[agent]\ntimeout_sec = %d\n[verifier]\ntimeout_sec = %d\n"
                    "[environment]\nbuild_timeout_sec = %d\n" % (agent, verifier, build)
                )
            lifetime = run.modal_sandbox_lifetime(root, ["slow", "huge", "missing"], None)
        self.assertEqual(lifetime, 24 * 3600)


class DockerfileReplayPaths(unittest.TestCase):
    def test_json_exec_form_rejects_mixed_and_malformed_arrays(self):
        self.assertEqual(json_array('["sh", "-c", "echo ok"]'), ["sh", "-c", "echo ok"])
        self.assertIsNone(json_array('["ok", 1]'))
        self.assertIsNone(json_array("RUN echo ok"))
        self.assertIsNone(json_array("[not json"))

    def test_legacy_and_equals_environment_parsing(self):
        self.assertEqual(parse_kv("PYTHONPATH /opt/app:/tmp"), {"PYTHONPATH": "/opt/app:/tmp"})
        self.assertEqual(parse_kv('NAME="a b" EMPTY='), {"NAME": "a b", "EMPTY": ""})

    def test_docker_substitution_handles_empty_and_fallback_values(self):
        scope = {"NAME": "a", "EMPTY": "", "BUILD": BuildState()}
        del scope["BUILD"]
        self.assertEqual(substitute("${EMPTY:-fallback}/${NAME}/${UNKNOWN}", scope),
                         "fallback/a/${UNKNOWN}")
        self.assertEqual(substitute("${EMPTY:+alternate}/${NAME:+ok}", scope), "/ok")

    def test_final_stage_inherits_parent_in_order(self):
        instructions = _parse_dockerfile(
            "FROM ubuntu AS base\n"
            "ENV A=1\n"
            "WORKDIR /base\n"
            "FROM alpine AS build\n"
            "RUN echo build\n"
            "FROM base AS final\n"
            "USER worker\n"
        )
        base, chain = final_stage(instructions)
        self.assertEqual(base, "ubuntu")
        self.assertEqual([(i.op, i.args) for i in chain],
                         [("ENV", "A=1"), ("WORKDIR", "/base"), ("USER", "worker")])


class RegistryAndLivePaths(unittest.TestCase):
    def test_private_image_names_and_image_config_defaults(self):
        self.assertTrue(registry.is_private_hf_image("cr.hf.co/org/model:tag"))
        self.assertFalse(registry.is_private_hf_image("ghcr.io/org/model:tag"))
        self.assertEqual(registry.split_image("cr.hf.co/org/model:v1"),
                         ("cr.hf.co", "org/model", "v1"))
        self.assertEqual(registry.split_image("ubuntu"), ("ubuntu", "", "latest"))
        self.assertEqual(registry._exec_defaults({"config": {
            "Env": ["A=1", "BAD", "B=x=y"],
            "WorkingDir": "/work",
            "User": "1000:1000",
        }}), {"env": {"A": "1", "B": "x=y"}, "workdir": "/work", "user": "1000"})

    def test_live_summary_ignores_invalid_revision_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            job = Path(tmp) / "job"
            job.mkdir()
            with patch.dict("os.environ", {"MODEL_REVISION_FILE": str(Path(tmp) / "missing.json")},
                            clear=False):
                summary = live.summarize(job, finished={})
        self.assertNotIn("model_revision", summary)


if __name__ == "__main__":
    unittest.main()
