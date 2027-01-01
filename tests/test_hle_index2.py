"""2027-01-01 ~17:25 (user): "yes, add both text-only and the NVFP4 rows on RTX": HLE-Diamond on the four ranked rows hle-index
leaves out (hle-index2), on hle-index's terms."""
import unittest

from scripts import queue_suites as q
from scripts.verify import logic as L

ROWS = ("muse15ora-1p9or", "puli15", "muse15meta-nvfp4", "nvfp4-xhigh")
TEXT_ONLY = ("muse15ora-1p9or", "puli15")
RTX = ("muse15meta-nvfp4", "nvfp4-xhigh")


def env(s):
    return dict(x.split("=", 1) for x in s.split())


class HleIndex2Test(unittest.TestCase):
    def test_rows_and_terms(self):
        c, idx = q.SUITES["hle-index2"], q.SUITES["hle-index"]
        self.assertEqual([k for k, _, _ in c["rows"]], list(ROWS))
        self.assertEqual(c["env"], idx["env"])
        self.assertEqual(c["env"], q.SUITES["hle-pilot"]["env"])
        self.assertTrue(c["diagnostic"] and not c["priority"])
        self.assertTrue(L.is_diagnostic("hle-index2"))
        self.assertEqual(len(idx["rows"]), 18)
        self.assertFalse(set(ROWS) & {k for s in ("hle-index", "hle-pilot") for k, _, _ in q.SUITES[s]["rows"]})
        e = env(c["env"])
        self.assertEqual((e["BENCHMARK"], e["LIMIT"], e["JOB_TIMEOUT"], e["TRACES_REPO"]),
                         ("hle", "300", "24h", "OpenEvals/hle-diamond-results"))
        self.assertNotIn("AGENT", e)
        self.assertTrue(all(n == 1 for _, _, n in c["rows"]))

    def test_row_settings(self):
        rows = {k: env(s) for k, s, _ in q.SUITES["hle-index2"]["rows"]}
        base = {k: env(s) for k, s, _ in q.models.rows(*ROWS)}
        for k, e in rows.items():
            self.assertEqual(e["JOB_FLAVOR"], "rtx-pro-6000" if k in RTX else "h200", k)
            self.assertEqual(e["N_CONCURRENT"], base[k]["N_CONCURRENT"], k)
            self.assertEqual(e.get("HLE_NO_IMAGES") == "1", k in TEXT_ONLY, k)
            self.assertEqual(e["REASONING_EFFORT"], "xhigh", k)
            self.assertNotIn("TABBY_VISION", e, k)
            if k in RTX:  # vLLM with the vision tower
                self.assertIn("VLLM_MODEL", e, k)
                self.assertNotIn("--language-model-only", e.get("VLLM_ARGS", ""), k)
            for name, v in base[k].items():
                if name != "JOB_FLAVOR":
                    self.assertEqual(e[name], v, (k, name))
        self.assertEqual(rows["puli15"]["HLE_MAX_TOKENS"], "120000")
        self.assertLess(int(rows["puli15"]["HLE_MAX_TOKENS"]), int(rows["puli15"]["VLLM_MAX_LEN"]))
        self.assertTrue(all("HLE_MAX_TOKENS" not in e for k, e in rows.items() if k != "puli15"))


if __name__ == "__main__":
    unittest.main()
