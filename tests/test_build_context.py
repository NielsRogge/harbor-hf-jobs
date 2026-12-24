"""Verifier build context rules shared by HF Jobs and Modal."""

import tempfile
import unittest
from pathlib import Path

from harbor_hf.dockerfile import build_context, task_image_context


class BuildContextTest(unittest.TestCase):
    def setUp(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.env = root / "environment"
        self.tests = root / "tests"
        self.config = root / "task.toml"
        self.env.mkdir()
        self.tests.mkdir()
        self.config.write_text('[metadata]\nverifier_image = "task"\n')

    def test_task_image_requires_an_environment_dockerfile(self):
        self.assertIsNone(task_image_context(self.tests))
        (self.env / "Dockerfile").touch()
        self.assertEqual(build_context(self.tests), self.env)
        self.assertEqual(build_context(self.env), self.env)

    def test_verifier_dockerfile_takes_precedence(self):
        for directory in (self.env, self.tests):
            (directory / "Dockerfile").touch()
        self.assertIsNone(task_image_context(self.tests))
        self.assertEqual(build_context(self.tests), self.tests)

    def test_task_image_requires_explicit_metadata(self):
        (self.env / "Dockerfile").touch()
        self.config.unlink()
        self.assertEqual(build_context(self.tests), self.tests)
        for config in ("[malformed", "", '[metadata]\nverifier_image = "other"'):
            with self.subTest(config=config):
                self.config.write_text(config)
                self.assertEqual(build_context(self.tests), self.tests)
