"""Ora 2.5bpw v2 (user, 2026-12-30 ~17:30, Space discussion #125): row muse15ora-2p5v2, tier "ora2", revision pins."""
import unittest

from harbor_hf import models
from scripts import queue_suites as q
from scripts.build_leaderboard import models as bm, runs
from scripts.verify import logic as L, rules as R

OLD, NEW = "58f7004c2a7fec4c466aa8ea4522209f01e1b626", "a3a81973fb4231246bbf498d35529167044295cf"


def env(s):
    return dict(x.split("=", 1) for x in s.split())


class Ora2Test(unittest.TestCase):
    def test_rows_pinned(self):
        m = models.load()
        old, new = m["muse15ora-2p5"]["env"], m["muse15ora-2p5v2"]["env"]
        self.assertEqual(old["GGUF_REVISION"], OLD)
        self.assertEqual(new["GGUF_REVISION"], NEW)
        self.assertEqual(new["REASONING_EFFORT"], "xhigh")
        same = {k: v for k, v in old.items() if k != "GGUF_REVISION"}
        self.assertEqual({k: new[k] for k in same}, same)  # same repo, quant file, sampling, slots, flavor, history
        self.assertEqual(m["muse15ora-2p5v2"]["board"]["org"], m["muse15ora-2p5"]["board"]["org"])
        r = bm.describe("muse15ora-2p5v2", labels=False)
        self.assertEqual(r["model"], "Muse-Glimmer-1.5-30B Ora 2.5bpw v2 (llama.cpp, xhigh)")
        self.assertEqual(r["base_model"], "Muse-Glimmer-1.5-30B")

    def test_suites(self):
        self.assertEqual(q.ORA2_ROWS, ("muse15ora-2p5v2",))
        self.assertEqual(q.ORA2_SUITES, ("ora2-deepswe-pi", "ora2-tb21-pi", "ab-pi-ora2"))
        for s in q.ORA2_SUITES:
            self.assertEqual([k for k, _, _ in q.SUITES[s]["rows"]], ["muse15ora-2p5v2"], s)
            self.assertFalse(q.SUITES[s].get("priority"), s)
            e = env(q.SUITES[s]["rows"][0][1])
            self.assertEqual((e["GGUF_REVISION"], e["JOB_FLAVOR"], e["N_CONCURRENT"]), (NEW, "rtx-pro-6000", "4"), s)
            self.assertEqual(env(q.SUITES[s]["env"])["AGENT"], "pi")
        self.assertEqual(q.SUITES["ora2-deepswe-pi"]["rows"][0][2], 4)
        self.assertTrue(q.SUITES["ora2-deepswe-pi"]["row_tasks"])
        self.assertIn("LLAMA_PREBENCH_ARGS", q.SUITES["ora2-tb21-pi"]["rows"][0][1])
        self.assertFalse([s for s in q.SUITES if "ora2" in s and "tb41" in s])
        for a in (2, 3):
            self.assertNotIn("muse15ora-2p5v2", [k for k, _, _ in q.SUITES[f"ab-pi-rep{a}"]["rows"]])

    def test_order_and_exceptions(self):
        for s in q.ORA2_SUITES:
            self.assertEqual(L.queue_category(s), "ora2")
        names = [n for n, _ in R.QUEUE_ORDER]
        self.assertEqual(names.index("ora2"), names.index("ud35") + 1)
        self.assertLess(names.index("ora2"), names.index("ab-effort"))
        self.assertTrue(L.top30_exception("ab-pi-ora2", "muse15ora-2p5v2", []))
        self.assertIsNone(L.top30_exception("ab-pi-ora2", "qwen4-q4", []))

    def test_boards_gated(self):
        self.assertIn("ora2-tb21-pi", runs.BOARDS["tb21"]["suites"])
        self.assertEqual(runs.SUITE_ROWS["ora2-tb21-pi"], {"muse15ora-2p5v2"})  # published 2026-12-31 03:38
        self.assertIn("ora2-deepswe-pi-{k}[n]", runs.DEEPSWE_ATTEMPT1)


if __name__ == "__main__":
    unittest.main()
