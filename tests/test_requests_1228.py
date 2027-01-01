"""Space requests queued 2026-12-28 (#82 Q4_K_M, #96, #58, #77, #87, #105): rows at top effort, the GQX probe and its gate,
memory figures, sampling checks and the vLLM pre-benchmark."""

import re
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
ROWS = ("sabi15-q4km", "qwen4ora-3p5", "muse15hadrian-iq3s", "qwen4sl-nvfp4", "qwen4gqx-nvfp4fp8", "breadchonk-mxfp4")
# qwen4ora-3p5 is back on (user 2026-12-31 ~17:45: "add Ora 3.5bpw only"), in its own o35 suites (tests/test_o35_1231.py)
OFF_ROWS = tuple(r for r in ROWS if r != "qwen4ora-3p5")


class Requests1228Test(unittest.TestCase):
    def env(self, key):
        from harbor_hf import models
        from scripts.queue_suites import parse_settings
        return parse_settings(models.rows(key)[0][1])

    def test_rows_run_at_their_models_top_effort_with_pinned_revisions(self):
        from harbor_hf import models, reasoning_effort
        for key in ROWS:
            env, b = self.env(key), models.board(key)
            self.assertEqual(env["REASONING_EFFORT"], reasoning_effort.top(b["base_model"]), key)
            self.assertEqual(env["N_CONCURRENT"], "4", key)
            self.assertEqual(env["REASONING_HISTORY"], "keep", key)
            rev = env.get("GGUF_REVISION") or env.get("VLLM_REVISION")
            self.assertRegex(rev or "", r"^[0-9a-f]{40}$", key)
            self.assertIn(env["JOB_FLAVOR"], ("h200", "rtx-pro-6000"), key)
        self.assertEqual(self.env("breadchonk-mxfp4")["REASONING_EFFORT"], "max")
        self.assertEqual(self.env("qwen4gqx-nvfp4fp8")["REASONING_EFFORT"], "xhigh")

    def test_siblings_share_the_serving_of_the_row_whose_runs_are_their_probe(self):
        sabi, q8 = self.env("sabi15-q4km"), self.env("sabi15-q8")
        for k in ("GGUF_REPO", "LLAMA_BUILD_REPO", "LLAMA_BUILD_FILE", "JOB_FLAVOR"):
            self.assertEqual(sabi[k], q8[k], k)
        ora, ora26 = self.env("qwen4ora-3p5"), self.env("qwen4ora-2p6")
        self.assertEqual((ora["GGUF_REPO"], ora["JOB_FLAVOR"]), (ora26["GGUF_REPO"], ora26["JOB_FLAVOR"]))
        had, ora31 = self.env("muse15hadrian-iq3s"), self.env("muse15ora-3p1")
        self.assertEqual((had["LLAMA_SAMPLING"], had["JOB_FLAVOR"]), (ora31["LLAMA_SAMPLING"], ora31["JOB_FLAVOR"]))
        self.assertNotIn("LLAMA_BUILD_FILE", had)  # the image's llama.cpp, as the Ora Muse rows
        bread, nemo = self.env("breadchonk-mxfp4"), self.env("nemo-mxfp4-max")
        for k in ("VLLM_IMAGE", "VLLM_DOWNLOAD", "VLLM_GIT_REPO", "VLLM_GIT_REF", "VLLM_PRECOMPILED_COMMIT", "VLLM_TOOL_PARSER",
                  "VLLM_ARGS", "JOB_FLAVOR", "REASONING_EFFORT"):
            self.assertEqual(bread[k], nemo[k], k)

    def test_rows_are_request_first_attempts_and_gqx_waits_for_its_probe(self):
        import scripts.queue_suites as q
        from scripts.verify import rules as R
        self.assertEqual(q.RQ_1228, ROWS)
        self.assertEqual(q.RQ_1228_BACK, ("qwen4ora-3p5",))
        for suite in ("rq-tb21-pi", "rq-deepswe-pi"):
            keys = [r[0] for r in q.SUITES[suite]["rows"]]
            self.assertTrue(set(OFF_ROWS) <= set(keys), suite)
            self.assertNotIn("qwen4ora-3p5", keys, suite)
            self.assertTrue(re.search(dict(R.QUEUE_ORDER)["requests"], suite))
        self.assertNotIn("qwen4rh-nvfp4", [r[0] for r in q.SUITES["rq-tb21-pi"]["rows"]])
        # user 2026-12-28 ~12:05: no new models; every RQ_1228 spec and the GQX probe are off the queue, except qwen4ora-3p5's
        # (user 2026-12-31 ~17:45: "add Ora 3.5bpw only"): 5 rows x 5 specs + the GQX probe
        off = {"rq-probe__qwen4gqx-nvfp4fp8", *(f"rq-tb21-pi__{k}" for k in OFF_ROWS),
               *(f"rq-deepswe-pi__{k}-{i}" for k in OFF_ROWS for i in range(1, 5))}
        self.assertEqual(set(q.RQ_1228_OFF), off)
        self.assertEqual(len(q.RQ_1228_OFF), 26)
        self.assertLessEqual(off, set(q.OFF_KEYS))
        self.assertFalse([k for k in q.OFF_KEYS if "qwen4ora-3p5" in k])
        for k in OFF_ROWS:  # not queued on AutomationBench or TB 4.1
            for s in ("ab-pi-rest", "ab-pi-eff", "ab-pi-rep2", "ab-pi-rep3", "gap3-tb41-pi"):
                self.assertNotIn(k, [r[0] for r in q.SUITES[s]["rows"]], s)

    def test_gqx_probe_is_one_diagnostic_rtx_job_with_the_vllm_prebench(self):
        from scripts.queue_suites import SABI_PROBE_TASKS, SUITES, parse_settings
        cfg = SUITES["rq-probe"]
        self.assertTrue(cfg["priority"] and cfg["diagnostic"])
        self.assertEqual([r[0] for r in cfg["rows"]], ["qwen4gqx-nvfp4fp8"])
        env = parse_settings(cfg["rows"][0][1])
        self.assertEqual(env["TASKS"].split(","), list(SABI_PROBE_TASKS))
        self.assertEqual((env["JOB_FLAVOR"], env["N_CONCURRENT"]), ("rtx-pro-6000", "4"))
        self.assertIn("--concurrency 1,4", env["VLLM_PREBENCH_ARGS"])

    def test_serve_vllm_runs_the_prebench_and_launch_job_passes_it(self):
        sv = (ROOT / "scripts/serve_vllm.sh").read_text()
        self.assertIn('VLLM_PREBENCH_ARGS', sv)
        self.assertLess(sv.index("VLLM_PREBENCH_ARGS:-"), sv.index('bash "$REPO_ROOT/scripts/run_benchmark.sh"'))
        self.assertIn(" VLLM_PREBENCH_ARGS ", (ROOT / "scripts/launch_job.sh").read_text())

    def test_bench_openai_sends_the_model_name_on_completions(self):
        import io
        import json
        from unittest import mock
        from scripts import bench_openai
        sent = {}

        class Resp(io.BytesIO):
            def __enter__(self):
                return self

            def __exit__(self, *a):
                return False

        def fake(req, timeout):
            sent.update(json.loads(req.data))
            return Resp(b'data: {"choices": [{"text": "x"}]}\n')
        with mock.patch.object(bench_openai.urllib.request, "urlopen", fake):
            bench_openai.one("http://h", "hi", 4, [None], 0, model="org/repo")
        self.assertEqual(sent["model"], "org/repo")

    def test_vllm_memory_figures_and_sampling_checks(self):
        from harbor_hf import models
        from scripts import vllm_memory as V
        from scripts.verify import rules as R
        for key in ("qwen4sl-nvfp4", "qwen4gqx-nvfp4fp8", "breadchonk-mxfp4"):
            env, b = self.env(key), models.board(key)
            c = V.CHECKPOINTS[env["VLLM_MODEL"]]
            self.assertEqual(c["rev"], env["VLLM_REVISION"], key)
            self.assertEqual(V.REPO_BY_ROW[(b["org"], b["family"], b["quant"])], env["VLLM_MODEL"])
            self.assertTrue(V.memory(env["VLLM_MODEL"])["vram_gb"] > 0)
        self.assertEqual(V.memory("chleba/breadchonk-nano-95b")["vram_gb"],
                         V.memory("mistralai/NemoChonk-Nano-95B-A7B-Preview")["vram_gb"])
        for key in ("sabi15-q4km", "qwen4ora-3p5", "qwen4sl-nvfp4", "qwen4gqx-nvfp4fp8"):
            self.assertIn(key, R.SAMPLING_CHECKED)


if __name__ == "__main__":
    unittest.main()
