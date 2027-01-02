"""2027-01-01 ~15:05 (user: "yes, move Hy4.1 GSQ last and reorder TB 4.1"): submit views <suite>@<view>
(queue_suites.QUEUE_VIEWS, gpu_queue.view_queues) and the row-aware tiers of verify rules.QUEUE_ORDER."""
import json
import re
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from scripts import gpu_queue as g
from scripts import queue_suites as q
from scripts.verify import logic as L
from scripts.verify import rules as R


def spec(queue, **kw):
    return dict(labels={"queue": queue}, key=queue.partition("__")[2], **kw)


class ViewsTest(unittest.TestCase):
    def test_rows(self):
        self.assertEqual(set(q.QUEUE_VIEWS), {"top10", "low", "gsq"})
        self.assertEqual(q.QUEUE_VIEWS["gsq"], ("hy41gsq-iq2xxs", "hy41gsq-iq2s"))
        self.assertEqual(len(q.TOP10_0101_ROWS), 10)
        self.assertFalse(set(q.TOP10_0101_ROWS) & set(q.LOW_0101_ROWS))
        self.assertFalse(any(k.startswith("api-") for k in q.TOP10_0101_ROWS))
        # the verify patterns list the same rows
        self.assertEqual(set(R._TOP10_0101.strip("()").split("|")), set(q.TOP10_0101_ROWS))
        self.assertEqual(set(R._LOW_0101.strip("()").split("|")), set(q.LOW_0101_ROWS))

    def test_view_queues_split_keeps_every_spec_once(self):
        with tempfile.TemporaryDirectory() as d:
            specs = [spec(f"rep2cov3-deepswe-pi__{r}-{i}") for r in ("muse15ora-1p9or", "ornith15-q4km", "bonsai25-q20")
                     for i in (1, 2)]
            (Path(d) / "rep2cov3-deepswe-pi.json").write_text(json.dumps(specs))
            tb = [spec(f"rep3cov3-tb41-pi__{r}") for r in ("dsf-iq1s-max", "ornith15-q4km", "hy41gsq-iq2s", "nemoexl3-2p12")]
            (Path(d) / "rep3cov3-tb41-pi.json").write_text(json.dumps(tb))
            with mock.patch.object(g, "QUEUE_DIR", Path(d)):
                names = ["rep2cov3-deepswe-pi", "rep3cov3-tb41-pi@top10", "rep2cov3-deepswe-pi@low", "rep3cov3-tb41-pi",
                         "rep3cov3-tb41-pi@gsq"]
                out = g.view_queues(names)
                self.assertEqual(list(out), names)
                keys = {n: [s["key"] for s in v] for n, v in out.items()}
                self.assertEqual(keys["rep2cov3-deepswe-pi"], ["muse15ora-1p9or-1", "muse15ora-1p9or-2"])
                self.assertEqual(keys["rep2cov3-deepswe-pi@low"], ["ornith15-q4km-1", "ornith15-q4km-2", "bonsai25-q20-1",
                                                                   "bonsai25-q20-2"])
                self.assertEqual(keys["rep3cov3-tb41-pi@top10"], ["dsf-iq1s-max", "nemoexl3-2p12"])
                self.assertEqual(keys["rep3cov3-tb41-pi"], ["ornith15-q4km"])
                self.assertEqual(keys["rep3cov3-tb41-pi@gsq"], ["hy41gsq-iq2s"])
                # labels stay the suite's
                self.assertTrue(all(s["labels"]["queue"].startswith("rep3cov3-tb41-pi__") for s in out["rep3cov3-tb41-pi@gsq"]))
                self.assertEqual([s["key"] for s in g.load(names)], [k for n in names for k in keys[n]])
                with self.assertRaises(SystemExit):  # a view without its plain suite would drop the rest
                    g.view_queues(["rep2cov3-deepswe-pi@low"])
                plain = g.view_queues(["rep2cov3-deepswe-pi"])
                self.assertEqual(len(plain["rep2cov3-deepswe-pi"]), 6)


class OrderTest(unittest.TestCase):
    def test_tiers(self):
        cats = [c for c, _ in R.QUEUE_ORDER]
        self.assertEqual(cats[-9:], ["prov1230", "cov3a", "tb41-top", "cov3a-low", "cov3b", "new1229", "cov3gsq", "tb41-gsq", "strata"])
        for k in ("muse15ora-2p5v2-1", "muse15ora-1p9or-3", "nemoexl3-2p12-1", "cascade3-lfq4kxl-2"):
            self.assertEqual(L.queue_category(f"rep3cov3-deepswe-pi__{k}"), "cov3a", k)
        for r in q.LOW_0101_ROWS:
            self.assertEqual(L.queue_category(f"rep2cov3-deepswe-pi__{r}-1"), "cov3a-low", r)
            self.assertEqual(L.queue_category(f"ab-pi-rep3cov3__{r}"), "cov3a-low", r)
            self.assertEqual(L.queue_category(f"rep2cov3-tb41-pi__{r}"), "cov3b", r)
        for r in q.TOP10_0101_ROWS:
            for s in ("cov3-tb41-pi", "rep2cov3-tb41-pi", "rep3cov3-tb41-pi"):
                self.assertEqual(L.queue_category(f"{s}__{r}"), "tb41-top", (s, r))
        self.assertEqual(L.queue_category("cov3-tb41-pi-fix__muse15meta-nvfp4"), "tb41-top")
        self.assertEqual(L.queue_category("cov3-tb41-pv2-fix__q38fn-q4"), "cov3b")
        for r in q.COV3_NEW_GSQ:
            self.assertEqual(L.queue_category(f"rep3cov3-tb41-pi__{r}"), "tb41-gsq")
            self.assertEqual(L.queue_category(f"new1229-deepswe-pi__{r}-1"), "new1229")
        self.assertEqual(L.queue_category("fill1230-tb41-pi__dsf-iq1s-max"), "fill1230")
        self.assertEqual(L.queue_category("rep3prov-tb21-pi__nvfp4-xhigh"), "prov1230")

    def test_violations(self):
        good = [spec("rep3top-deepswe-pi__dsf-iq1s-max-1"), spec("fill1230-tb41-pi__dsf-iq1s-max"),
                spec("rep3prov-tb21-pi__nvfp4-xhigh"), spec("rep2cov3-deepswe-pi__muse15ora-2p5v2-1"),
                spec("ab-pi-rep3cov3__nemoexl3-3p12"), spec("cov3-tb41-pi-fix__muse15meta-nvfp4"),
                spec("cov3-tb41-pi__nemoexl3-2p12"), spec("rep3cov3-tb41-pi__dsf-iq1s-max"),
                spec("rep2cov3-deepswe-pi__ornith15-q4km-1"), spec("ab-pi-rep3cov3__ling3t-q6k"),
                spec("rep2cov3-tb41-pi__ornith15-q4km"), spec("new1229-deepswe-pi__hy41gsq-iq2s-1"),
                spec("rep3cov3gsq-tb21-pi__hy41gsq-iq2s"), spec("cov3-tb41-pi__hy41gsq-iq2s")]
        self.assertEqual(L.order_violations(good), [])
        for a, b in ((2, 6), (6, 8), (8, 10), (10, 11), (11, 13)):
            bad = good[:a] + [good[b]] + good[a:b] + good[b + 1:]
            self.assertTrue(L.order_violations(bad), (a, b))

    def test_views_match_tiers(self):
        """Every row a view moves lands in the tier the view stands for."""
        for r in q.QUEUE_VIEWS["low"]:
            self.assertEqual(L.queue_category(f"rep3cov3-tb21-pi__{r}"), "cov3a-low")
        self.assertTrue(all(re.fullmatch(r"[a-z0-9-]+", r) for v in q.QUEUE_VIEWS.values() for r in v))


if __name__ == "__main__":
    unittest.main()
