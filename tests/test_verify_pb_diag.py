"""Verify with the PerceptionBench pilot as a fifth, diagnostic code source (user 2026-12-31 ~08:50 UTC: "Fifth code
source, at the front of the queue"): 1.3 allows one extra dry source carrying only diagnostic pb-* suites; 2.2, 2.7 and
2.8 skip pb-* specs; 3.4 warns (does not fail) on a pushed GIT_REF off main. No network."""
import base64
import json
import unittest
import zlib
from types import SimpleNamespace
from unittest import mock

from scripts.verify import checks as C, logic as L, rules as R

FIXED = list(R.FIXED_SOURCES)
MAIN_DRY, PB_DRY, OTHER_DRY = "a" * 24, "b" * 24, "c" * 24


def q64(suites):
    return base64.b64encode(zlib.compress(json.dumps({s: [] for s in suites}).encode())).decode()


MANIFESTS = {MAIN_DRY: ["rep2-deepswe-pi", "ab-pi-rep3"], PB_DRY: ["pb-qwen4"], OTHER_DRY: ["rep3-tb21-pi"]}


class Api:
    def inspect_job(self, namespace, job_id):
        return SimpleNamespace(environment={"QUEUE_B64": q64(MANIFESTS[job_id])})


def spec(key, flavor="h200", priority=False, bench="perceptionbench", **env):
    return {"labels": {"queue": key}, "flavor": flavor, "priority": priority,
            "env": {"BENCHMARK": bench, "TASKS": "", "N_CONCURRENT": "4", "GIT_REF": "a136791", **env}}


def ctx_with(sources, specs=(), states=None):
    ctx = C.Ctx.__new__(C.Ctx)
    ctx.api, ctx.jobs, ctx.evals, ctx.models = Api(), [], [], {}
    ctx.controllers = [{"id": "d" * 24, "labels": {"gpu-queue-controller": "1", "queue-suites": "consolidated"},
                        "env": {"SOURCES": " ".join(sources), "QUEUE_CONTROL_VERSION": "0"}}]
    ctx.jobs = list(ctx.controllers)
    ctx.specs, ctx.queue = list(specs), {}
    ctx.states = states or {s["labels"]["queue"]: "pending" for s in specs}
    ctx.index = {"rows": []}
    ctx.space_sha = None
    return ctx


def lines(check, status):
    return [t for st, t in check.lines if st == status]


class SourceCount(unittest.TestCase):
    def run13(self, sources):
        with mock.patch.object(C.live, "tail_lines", return_value=[]):
            return C.check_controller(ctx_with(sources))

    def test_four_sources_pass(self):
        c = self.run13(FIXED[:1] + [MAIN_DRY] + FIXED[1:])
        self.assertFalse(lines(c, L.FAIL), c.lines)
        self.assertFalse([t for t in lines(c, L.WARN) if "dry source" in t], c.lines)

    def test_fifth_diagnostic_source_pass(self):
        c = self.run13([PB_DRY] + FIXED[:1] + [MAIN_DRY] + FIXED[1:])
        self.assertFalse(lines(c, L.FAIL), c.lines)
        self.assertFalse([t for t in lines(c, L.WARN) if "dry source" in t], c.lines)
        self.assertTrue(any("diagnostic dry " + PB_DRY[:8] in t for t in lines(c, L.PASS)), c.lines)

    def test_fifth_non_diagnostic_source_fails(self):
        c = self.run13([OTHER_DRY] + FIXED[:1] + [MAIN_DRY] + FIXED[1:])
        self.assertTrue(lines(c, L.FAIL), c.lines)

    def test_sixth_source_fails(self):
        c = self.run13([PB_DRY, OTHER_DRY] + FIXED[:1] + [MAIN_DRY] + FIXED[1:])
        self.assertTrue(lines(c, L.FAIL), c.lines)

    def test_missing_fixed_source_fails_even_with_diagnostic(self):
        c = self.run13([PB_DRY, OTHER_DRY, MAIN_DRY] + FIXED[1:])
        self.assertTrue([t for t in lines(c, L.FAIL) if "fixed sources missing" in t], c.lines)


class DiagnosticSuites(unittest.TestCase):
    def test_is_diagnostic(self):
        self.assertTrue(L.is_diagnostic("pb-qwen4"))
        self.assertFalse(L.is_diagnostic("rep2-deepswe-pi"))
        self.assertFalse(L.is_diagnostic("ab-pi-probe"))

    def test_priority_pb_first_is_no_order_violation(self):
        pend = [spec("pb-qwen4__qwen4ud35-iq2xs", priority=True), spec("pb-qwen4__qwen4ud35-iq3s", priority=True),
                spec("rep2kept-tb21-pi-fix__flint-q4", priority=True, bench="terminal-bench-2-1"),
                spec("rep2-deepswe-pi__x-1", bench="deep-swe")]
        self.assertEqual(L.order_violations(pend), [])
        self.assertEqual([s["labels"]["queue"] for s in L.launch_order(pend)][:2],
                         ["pb-qwen4__qwen4ud35-iq2xs", "pb-qwen4__qwen4ud35-iq3s"])

    def test_gpu_hours_not_counted_per_row(self):
        specs = [spec(f"pb-qwen4__r{i}", TASKS=",".join(f"t{j}" for j in range(4000))) for i in range(3)]
        c = C.check_gpu_hours(ctx_with(FIXED, specs))
        self.assertEqual(c.status, L.PASS, c.lines)
        self.assertTrue(any("diagnostic suites" in t for t in lines(c, L.INFO)), c.lines)

    def test_repeats_check_skips_pb(self):
        ctx = ctx_with(FIXED, [spec("pb-qwen4__qwen4ud35-q4kxl")])
        ctx.index = {"rows": [{"key": "other", "rank": 1}]}
        ctx.tied_rows, ctx.tied_released = set(), set()
        c = C.check_repeats(ctx)
        self.assertNotIn("qwen4ud35-q4kxl", json.dumps(c.lines))

    def test_off_main_ref_warns(self):
        ctx = ctx_with(FIXED, [spec("pb-qwen4__qwen4ud35-iq2xs", TRACES_REPO="OpenEvals/perceptionbench-results",
                                    HF_BILL_TO="huggingface", HF_JOBS_NAMESPACE="huggingface")])
        with mock.patch.object(C.live, "ref_status", return_value=("other-branch", "on origin/claude/perceptionbench")), \
                mock.patch.object(C.live, "repo_private", return_value=True):
            c = C.check_env(ctx)
        self.assertEqual(c.status, L.WARN, c.lines)


if __name__ == "__main__":
    unittest.main()
