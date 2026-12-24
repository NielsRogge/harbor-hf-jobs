"""Offline behavior of the HF Jobs backend and its shared helpers."""

import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from harbor_hf import hf_network, probe_world
from harbor_hf.agent_install import install_script
from harbor_hf.dockerfile import _parse_dockerfile
from harbor_hf.dockerfile_replay import final_stage, parse_kv, substitute
from harbor_hf.hf_flavors import cpu_flavor, gpu_flavor
from harbor_hf.hf_jobs import HFJobsEnvironment


class BackendHelpers(unittest.TestCase):
    def test_resource_constraints_and_gpu_equivalents(self):
        self.assertEqual(cpu_flavor(2, 17), "cpu-upgrade")
        self.assertIsNone(cpu_flavor(33, 1))
        self.assertEqual(gpu_flavor(2, ["h100"], 1, 16), "h200x2")
        self.assertEqual(gpu_flavor(1, ["A100"], 1, 16), "a100-large")
        self.assertIsNone(gpu_flavor(8, ["L4"], 1, 16))

    def test_stage_inheritance_skips_unrelated_builders(self):
        instructions = _parse_dockerfile("""FROM --platform=linux/amd64 ubuntu AS base
WORKDIR /app
FROM alpine AS builder
USER builder
FROM BASE AS release
USER worker
""")
        base, chain = final_stage(instructions)
        self.assertEqual(base, "ubuntu")
        self.assertEqual([(i.op, i.args) for i in chain], [("WORKDIR", "/app"), ("USER", "worker")])

    def test_dockerfile_variables(self):
        env = parse_kv('NAME="a b" EMPTY=')
        self.assertEqual(substitute("${EMPTY:-$NAME} ${NAME:+ok} $UNKNOWN", env), "a b ok $UNKNOWN")

    def test_network_helpers(self):
        self.assertEqual(probe_world.CONFINE_SCRIPT, hf_network.CONFINE_SCRIPT)
        self.assertEqual(hf_network.parse_url_denylist("Example.org,docs.test/Private,*/Extra"),
                         ({"example.org"}, {"docs.test": ["private"], "*": ["extra"]}))
        self.assertEqual(hf_network.url_port("http://localhost:8765"), 8765)

    def test_agent_version(self):
        script = install_script("codex@0.162.1")
        self.assertIn("@openai/codex@0.162.1", script)
        self.assertNotIn("{version}", script)


class CommandTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.env = Mock(_confined=False)
        self.sandbox = self.env._require.return_value

    async def test_short_command_without_exit_status(self):
        self.sandbox.run.return_value = Mock(exit_code=None, stdout="partial", stderr="")
        result = await HFJobsEnvironment._raw_exec(self.env, "task", timeout_sec=300)
        self.assertEqual((result.return_code, result.stdout), (124, "partial"))
        self.assertIn("without an exit status", result.stderr)

    async def test_detached_command_reads_both_streams(self):
        def download(remote, local):
            Path(local).write_text("stdout" if remote.endswith(".out.tail") else "stderr")

        self.sandbox.files.download.side_effect = download
        self.sandbox.run.return_value = Mock(stdout="7")
        with patch("harbor_hf.hf_exec.asyncio.sleep"):
            result = await HFJobsEnvironment._raw_exec(self.env, "task", timeout_sec=301)
        self.assertTrue(self.sandbox.run.call_args_list[0].kwargs["background"])
        self.assertEqual((result.return_code, result.stdout, result.stderr), (7, "stdout", "stderr"))
