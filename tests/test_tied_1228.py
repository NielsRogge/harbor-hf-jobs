"""2026-12-28 ~14:40 (user: "yes, apply the tied-quant rule"): a larger quant statistically tied with (or worse than) a smaller
quant of the same model gets no new work (queue_suites.TIED_1228)."""
import unittest

from harbor_hf.reasoning_effort import twin_base
from scripts import queue_suites as q
from scripts.verify import logic as L

# never dropped: best row of its model, memory-frontier rows, user-requested rows, the smallest quant of each tie, and rows
# the lab-diversity addition (2026-12-28 ~16:15: muse15meta-nvfp4, Meta's only Muse quant)
KEPT = ("dsf-q2kxl", "dsf-iq1s", "dsfgsq-iq1m", "nemogsq-iq2xxs", "muse15meta-nvfp4",
        "muse15gsq-iq3s", "muse15ora-2p5v2", "muse15mag-iq2xxs", "muse15ac-gsqiq2xxss",
        "puli15", "lfm3-qadq40", "nanb43-bf16v", "nvfp4", "ablit-q2",
        "sabi15-q8", q.HY41ACU)  # 2026-12-29 ~20:40 8-bit policy: tcap-fp8-xhigh, lfm3-q80 out
# keep rule (user 2026-12-30 ~13:55 / ~14:52): muse15-q5km, muse15gsq-iq2xs, muse15ac-iq2xxsrm, tcap-nvfp4-xhigh, qwen4-piad-q8,
# swift-fp8-xhigh and nemo-mxfp4-max left KEPT (queue_suites.KEEP_1230_ROWS; swift-fp8 is the high twin, not listed itself)
# user 2026-12-31 ~08:20: muse15ora-2p5 and nemo-q4-gt-max (with its high twin nemo-q4-gt) left KEPT (DROP_1231_ROWS); Ora v2
# replaces the old Ora row here


class TiedTest(unittest.TestCase):
    def test_keys_are_off_and_belong_to_tied_rows(self):
        from harbor_hf import models
        m = models.load()
        # + muse15-q5kxl, nemo-q8-gt-max, the two 8-bit rows, muse15-nvfp4 (2026-12-29); + the keep rule's 7 (2026-12-30);
        # + muse15ora-2p5 and nemo-q4-gt-max (2026-12-31, DROP_1231_ROWS: their pending specs are off by the stop list until
        # the next rebuild folds them into OFF_KEYS, so no key of theirs is in TIED_1228 yet)
        self.assertEqual(len(q.TIED_1228_ROWS), 34)
        # 160, + 3 muse15-q5kxl, + 2 muse15-nvfp4; the 10 nemo-q8-gt-max repeats tied again; - 12 nemo-mxfp4-max repeats released
        # (user, 2026-12-30 ~07:45)
        # + 10 nemo-mxfp4-max repeats tied again and 25 specs of the other keep-rule rows (2026-12-30): 188
        self.assertEqual(len(q.TIED_1228), 188)
        self.assertEqual(len(set(q.TIED_1228)), len(q.TIED_1228))
        self.assertLessEqual(set(q.TIED_1228), set(q.OFF_KEYS))
        self.assertFalse(set(q.TIED_1228) & set(q.PRUNED_1228))
        self.assertFalse(set(q.TIED_1228_ROWS) & set(q.PRUNED_1228_ROWS))
        for key in q.TIED_1228:
            suite, _, spec = key.partition("__")
            row, _ = L.split_row(spec, m)
            self.assertIn(row, [k for k, _, _ in q.SUITES[suite]["rows"]], key)
            self.assertTrue(row in q.TIED_1228_ROWS or twin_base(row) in q.TIED_1228_ROWS, key)
        self.assertEqual({twin_base(L.split_row(k.partition("__")[2], m)[0]) for k in q.TIED_1228},
                         {twin_base(r) for r in q.TIED_1228_ROWS if r not in q.EIGHTBIT_1229_ROWS}
                         - {"qwen4-piad-q8"}  # keep rule 2026-12-30: qwen4-piad-q8 had nothing pending
                         - {twin_base(r) for r in q.DROP_1231_ROWS})  # 2026-12-31: stop list, not TIED_1228
        # the 8-bit rows (2026-12-29 ~20:40) had nothing pending: no key of theirs
        self.assertFalse([k for k in q.TIED_1228 if L.split_row(k.partition("__")[2], m)[0] in q.EIGHTBIT_1229_ROWS])

    def test_only_new_work(self):
        # effort reruns, repeats, AutomationBench, TB 4.1; never a fix suite
        suites = {k.partition("__")[0] for k in q.TIED_1228}
        self.assertFalse([s for s in suites if "fix" in s])
        for s in suites:
            self.assertIn(L.queue_category(s), {"ab-effort", "effort-dsf", "effort-nemo", "index-repeats", "ab-rep2", "ab-rep3",
                                                "tb41"}, s)

    def test_kept_rows_untouched(self):
        from harbor_hf import models
        m = models.load()
        for kept in KEPT:
            self.assertNotIn(kept, q.TIED_1228_ROWS)
            self.assertFalse([k for k in q.TIED_1228 if twin_base(L.split_row(k.partition("__")[2], m)[0]) == kept], kept)
        # no tied row is a "-" prefix of a kept row (the auto-rerun skip list matches rows on a "-" boundary)
        for t in q.TIED_1228_ROWS:
            self.assertFalse([k for k in KEPT if k.startswith(t + "-")], t)

    def test_auto_rerun_skips_tied_rows(self):
        from scripts import auto_rerun as ar
        skip = ar.Skip.from_queue_suites()
        self.assertLessEqual(set(q.TIED_1228_ROWS), skip.rows)
        self.assertLessEqual(set(q.TIED_1228), skip.keys)
        for key in ("ab-pi-rest__nemogsq-iq2xs-max", "rep2-deepswe-pi__muse15-q8-3", "ab-pi-rep2__lfm3-q4km"):
            self.assertTrue(skip.why({"key": key.split("__")[1], "labels": {"queue": key}}), key)
        for key in ("ab-pi-rep2__nemogsq-iq2xxs-max", "ab-pi-rep2__muse15meta-nvfp4", "rep3-tb41-pi__muse15meta-nvfp4",
                    "rep2top-deepswe-pi__dsf-q2kxl-max-1", "ab-pi-rep3__muse15gsq-iq3s"):
            self.assertIsNone(skip.why({"key": key.split("__")[1], "labels": {"queue": key}}), key)


class TiedVerifyTest(unittest.TestCase):
    def _ctx(self, specs, states, evals=()):
        from scripts.verify import checks as C
        ctx = object.__new__(C.Ctx)
        ctx.models, ctx.off_keys, ctx.off_queue = {}, set(q.OFF_KEYS), tuple(q.OFF_QUEUE)
        ctx.pruned, ctx.tied, ctx.tied_rows = set(q.PRUNED_1228), set(q.TIED_1228), set(q.TIED_1228_ROWS)
        ctx.specs, ctx.states, ctx.evals = specs, states, list(evals)
        ctx.index = {"rows": [{"key": k, "rank": i + 1} for i, k in enumerate(("dsf-q2kxl", "muse15-q8", "nemogsq-iq2xxs"))]}
        ctx.space_sha, ctx.now = "abcdef12", None
        return C, ctx

    @staticmethod
    def _spec(key, env=None):
        return {"key": key.split("__")[1], "labels": {"queue": key}, "env": dict(env or {}), "flavor": "h200"}

    def test_checks_know_tied(self):
        off = self._spec("ab-pi-rep2__muse15-q8")
        bad = self._spec("ab-pi-rep3__muse15-q8")  # a tied row's pending spec that is not off: FAIL / WARN
        C, ctx = self._ctx([off, bad], {"ab-pi-rep2__muse15-q8": "off", "ab-pi-rep3__muse15-q8": "pending"})
        ctx.tied.discard("ab-pi-rep3__muse15-q8")
        r = C.check_repeats(ctx)
        self.assertEqual(r.status, L.FAIL)
        self.assertIn("TIED_1228", " ".join(x[1] if isinstance(x, tuple) else str(x) for x in r.lines))
        # all off: 2.2 passes, 2.8 reports the count
        C, ctx = self._ctx([off], {"ab-pi-rep2__muse15-q8": "off"})
        self.assertNotEqual(C.check_repeats(ctx).status, L.FAIL)
        o = C.check_order(ctx)
        self.assertNotEqual(o.status, L.WARN)
        self.assertIn("TIED_1228: 1 of", " ".join(str(x) for x in o.lines))
        # a tied spec still pending in the controller: 2.8 WARN
        C, ctx = self._ctx([bad], {"ab-pi-rep3__muse15-q8": "pending"})
        self.assertEqual(C.check_order(ctx).status, L.WARN)

    def test_running_tied_job_left_to_finish(self):
        key = "ab-pi-rep2__muse15-q8"
        job = {"id": "6b00000000000000", "labels": {"queue": key}, "env": {}, "flavor": "h200"}
        C, ctx = self._ctx([], {}, evals=[job])
        c = C.check_off(ctx)
        self.assertNotEqual(c.status, L.FAIL)
        self.assertIn("TIED_1228", " ".join(str(x) for x in c.lines))


if __name__ == "__main__":
    unittest.main()


class LabDiversityTest(unittest.TestCase):
    """2026-12-28 ~16:05-16:15 (user): one quant per lab and base model; nemogsq-iq3s back off; Mistral's MXFP4 stays tied;
    Magnitude skipped."""

    def test_nemogsq_iq3s_off_again(self):
        off = [*[f"effort-nemo-deepswe-pi__nemogsq-iq3s-max-{i}" for i in (2, 3, 4)], "rep3-tb21-pi__nemogsq-iq3s",
               "rep2top-tb21-pi__nemogsq-iq3s-max", "rep3top-tb21-pi__nemogsq-iq3s-max",
               *[f"rep{r}top-deepswe-pi__nemogsq-iq3s-max-{i}" for r in (2, 3) for i in range(1, 5)],
               "ab-pi-rep2__nemogsq-iq3s-max", "ab-pi-rep3__nemogsq-iq3s-max"]
        self.assertEqual(len(off), 16)
        self.assertLessEqual(set(off), set(q.TIED_1228))
        self.assertIn("nemogsq-iq3s", q.TIED_1228_ROWS)
        # its two effort-rerun jobs, running at the change, were cancelled at ~17:25: their specs are off too, so every
        # nemogsq-iq3s effort spec is off
        self.assertIn("effort-nemo-tb21-pi__nemogsq-iq3s-max", q.TIED_1228)
        self.assertIn("effort-nemo-deepswe-pi__nemogsq-iq3s-max-1", q.TIED_1228)
        eff = [f"effort-nemo-tb21-pi__{k}" for k, _, _ in q.SUITES["effort-nemo-tb21-pi"]["rows"] if k.startswith("nemogsq-iq3s-")]
        self.assertTrue(eff)
        self.assertLessEqual(set(eff), set(q.TIED_1228))
        self.assertEqual({k for k in q.TIED_1228 if k.startswith("effort-nemo-") and "__nemogsq-iq3s-" in k},
                         {"effort-nemo-tb21-pi__nemogsq-iq3s-max",
                          *[f"effort-nemo-deepswe-pi__nemogsq-iq3s-max-{i}" for i in range(1, 5)]})

    def test_meta_nvfp4_back_on(self):
        back = ["ab-pi-rep2__muse15meta-nvfp4", "ab-pi-rep3__muse15meta-nvfp4", "rep3-tb41-pi__muse15meta-nvfp4"]
        self.assertFalse(set(back) & set(q.OFF_KEYS))
        self.assertNotIn("muse15meta-nvfp4", q.TIED_1228_ROWS)

    def test_muse_q5kxl_dropped(self):
        # user 2026-12-29 ~17:20: muse15-q5kxl leaves index v0.3 (tied with muse15-q5km, now Muse's best row)
        from scripts import build_index_json as bij
        self.assertIn("muse15-q5kxl", q.TIED_1228_ROWS)
        self.assertIn("muse15-q5km", q.TIED_1228_ROWS)   # itself left v0.3 on 2026-12-30 (keep rule)
        self.assertLessEqual({f"{s}__muse15-q5kxl" for s in ("ab-pi-rep2", "ab-pi-rep3", "rep3-tb41-pi")}, set(q.OFF_KEYS))
        self.assertEqual(bij.v03_off_rows()["muse15-q5kxl"], "user 2026-12-29 ~17:20: dropped from v0.3, tied with muse15-q5km")

    def test_nemo_q8_max_dropped(self):
        # user 2026-12-29 ~19:45 ("drop NemoChonk Q8 max"): tied with nemo-mxfp4-max, leaves index v0.3
        from scripts import build_index_json as bij
        self.assertIn("nemo-q8-gt-max", q.TIED_1228_ROWS)
        self.assertIn("nemo-mxfp4-max", q.TIED_1228_ROWS)   # itself dropped on 2026-12-30 ~13:55
        self.assertEqual(bij.v03_off_rows()["nemo-q8-gt-max"], "user 2026-12-29 ~19:45: dropped from v0.3, tied with nemo-mxfp4-max")

    def test_muse_unsloth_nvfp4_dropped(self):
        # user 2026-12-29 ~21:45: Unsloth's NVFP4 GGUF duplicates Meta's official NVFP4, which stays
        from scripts import build_index_json as bij
        self.assertIn("muse15-nvfp4", q.TIED_1228_ROWS)
        self.assertNotIn("muse15meta-nvfp4", q.TIED_1228_ROWS)
        self.assertLessEqual({"ab-pi-rep3__muse15-nvfp4", "rep3-tb41-pi__muse15-nvfp4"}, set(q.OFF_KEYS))
        off = bij.v03_off_rows()
        self.assertEqual(off["muse15-nvfp4"],
                         "user 2026-12-29 ~21:45: dropped from v0.3, duplicates Meta's official NVFP4 (muse15meta-nvfp4, kept)")
        self.assertNotIn("muse15meta-nvfp4", off)

    def test_mistral_mxfp4_stays_tied(self):
        # the base row stays tied; its max twin got its repeats back on 2026-12-30 ~07:45 and was dropped at ~13:55 (user: "keep
        # Q4_K_XL and drop MXFP4"): its pending DeepSWE / TB 2.1 repeats are tied again, its AutomationBench attempts 2-3 had ended
        from scripts import build_index_json as bij
        self.assertIn("nemo-mxfp4", q.TIED_1228_ROWS)
        self.assertIn("nemo-mxfp4-max", q.TIED_1228_ROWS)
        self.assertIn("~13:55: dropped from v0.3", bij.v03_off_rows()["nemo-mxfp4-max"])
        self.assertIn("rep2top-tb21-pi__nemo-mxfp4-max", q.TIED_1228)
        self.assertIn("ab-pi-rep2__nemo-mxfp4-max", q.TIED_1228)
        self.assertEqual(q.TIED_1228_RELEASED, ())

    def test_magnitude_skipped(self):
        from scripts import auto_rerun as ar
        self.assertEqual(q.SKIP_1228_ROWS, ("muse15mag-iq2xxs",))
        self.assertEqual(set(q.SKIP_1228), {"ab-pi-rep2__muse15mag-iq2xxs", "ab-pi-rep3__muse15mag-iq2xxs"})
        self.assertLessEqual(set(q.SKIP_1228), set(q.OFF_KEYS))
        self.assertIn("muse15mag-iq3xxs", q.TIED_1228_ROWS)
        self.assertFalse(set(q.SKIP_1228) & set(q.TIED_1228))
        skip = ar.Skip.from_queue_suites()
        self.assertIn("muse15mag-iq2xxs", skip.rows)
        self.assertTrue(skip.why({"key": "muse15mag-iq2xxs", "labels": {"queue": "ab-pi-rep2__muse15mag-iq2xxs"}}))
