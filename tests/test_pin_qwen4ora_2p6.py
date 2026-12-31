"""Ora Qwen4-35B-A3B 2.6bpw rows pinned to the pre-v2 GGUF revision (Ora replaced the file on 2026-12-31 10:40 at cb1a4903)."""
import unittest

from harbor_hf import models
from scripts import queue_suites as q

ROWS, PRE_V2 = ("qwen4ora-2p6", "qwen4ora-2p6-xhigh"), "9ec7eff2ded6ad0ed4b62ed43c0de63f1065e07b"


def env(s):
    return dict(x.split("=", 1) for x in s.split())


class PinQwen4Ora26Test(unittest.TestCase):
    def test_rows_pinned(self):
        m = models.load()
        for r in ROWS:
            e = m[r]["env"]
            self.assertEqual((e["GGUF_REPO"], e["GGUF_QUANT"], e["GGUF_REVISION"]),
                             ("oracomputing/Qwen4-35B-A3B-Ora-GGUF", "Ora-2.6bpw", PRE_V2), r)

    def test_suite_specs_carry_pin(self):
        n = 0
        for name, s in q.SUITES.items():
            for k, e, _ in s.get("rows", []):
                if k in ROWS:
                    self.assertEqual(env(e).get("GGUF_REVISION"), PRE_V2, (name, k))
                    n += 1
        self.assertGreater(n, 0)


if __name__ == "__main__":
    unittest.main()
