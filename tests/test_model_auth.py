"""The HF token goes only to Hugging Face hosts (harbor_hf/model_auth.py)."""
import os
import unittest
from unittest.mock import patch

from harbor_hf.model_auth import relay_token

OTHERS = ("mac.example.com", "x.hf.jobs.example.com", "example.com/.hf.jobs", "a.b.hf.jobs",
          "router.huggingface.co.example.com", "x.hf.jobs\n", "router.huggingface.co@example.com")


class RelayToken(unittest.TestCase):
    def setUp(self):
        for p in (patch("huggingface_hub.get_token", return_value="hf"), patch.dict(os.environ)):
            p.start()
            self.addCleanup(p.stop)
        os.environ.pop("MODEL_RELAY_TOKEN", None)

    def test_hf_hosts_get_the_hf_token(self):
        os.environ["MODEL_RELAY_TOKEN"] = "own"
        for host in ("router.huggingface.co", "6b25--8080.hf.jobs"):
            self.assertEqual(relay_token(host), "hf")

    def test_other_hosts_need_their_own_key(self):
        for host in OTHERS:
            with self.subTest(host), self.assertRaises(RuntimeError):
                relay_token(host)
        os.environ["MODEL_RELAY_TOKEN"] = "own"
        for host in OTHERS:
            self.assertEqual(relay_token(host), "own", host)

    def test_local_http_gets_no_hf_token(self):
        self.assertEqual(relay_token("http://127.0.0.1:18080"), "none")


if __name__ == "__main__":
    unittest.main()
