"""Six Space-request rows with >= 20 likes (user, 2026-12-31 ~15:30: "models of
https://huggingface.co/spaces/OpenEvals/local-llm-leaderboard/discussions?status=open&sort=reactions (I would only do models with
at least 20 likes on the model repo which havent been evaluated yet)"): rows ornith15-q4km, bonsai25-q20, minicpm5-q4km,
sparkx26-q4km, inklingpi-q4kxl, ling3t-q6k, their probe, suites (tier "nfg" after the ngq suites, cov3a / cov3b), verify rules,
KV presets and the boards' gating."""
import re
import unittest
from pathlib import Path

from harbor_hf import models, reasoning_effort as RE
from scripts import queue_suites as q, space_spr_page as page
from scripts.build_leaderboard import models as bm, runs
from scripts.gguf_memory import KV_PRESETS
from scripts.verify import logic as L, rules as R

REVS = {
    "ornith15-q4km": ("ornith-ai/Ornith-1.5-35B-A3B-GGUF", "12393612fd4f730ff5aadc23e9b8f9648aa49ceb", "Q4_K_M"),
    "bonsai25-q20": ("prism-ml/Ternary-Bonsai-2.5-27B-GGUF", "28a7093cc25bc151cc2b284c5570f12ce343fdcf", "Q2_0"),
    "minicpm5-q4km": ("openbmb/MiniCPM5-15B-A2.5B-GGUF", "b88a7997e986940c7c55bb6f584ff73d2322ae66", "Q4_K_M"),
    "sparkx26-q4km": ("XHToken/Spark-X2.6-4B-GGUF", "0a9d1b456a1d36262a7f2bf2196ca9458ce5b314", "Q4_K_M"),
    "inklingpi-q4kxl": ("netprojects/Inkling-2-Mini-pi-adapted-GGUF", "f9d0b197a554331236da90a4b3a5335add14c222", "Q4_K_XL"),
    "ling3t-q6k": ("bartowski/Ling-3.0-tiny-GGUF", "ea072726af0d2e8ba325b2f90fc0efa762105a91", "Q6_K"),
}
ROWS = tuple(REVS)


def env(s):
    return {k: v.replace("|", " ") for k, v in (x.split("=", 1) for x in s.split())}


class SprRowsTest(unittest.TestCase):
    def test_rows(self):
        m = models.load()
        self.assertEqual(ROWS, q.SPR_ROWS)
        self.assertEqual(ROWS, R.SPR_ROWS)
        for k, (repo, rev, quant) in REVS.items():
            e = m[k]["env"]
            self.assertEqual((e["GGUF_REPO"], e["GGUF_REVISION"], e["GGUF_QUANT"]), (repo, rev, quant), k)
            self.assertEqual(len(rev), 40)
            self.assertEqual((e["JOB_FLAVOR"], str(e["N_CONCURRENT"])), ("rtx-pro-6000", "4"), k)
            for x in ("LLAMA_BUILD_REPO", "LLAMA_BUILD_FILE", "GGUF_DRAFT", "GGUF_MMPROJ", "LLAMA_CHAT_TEMPLATE"):
                self.assertNotIn(x, e, (k, x))  # image b13119, the GGUF's own template, no drafter, no projector
            self.assertEqual(e["REASONING_HISTORY"], "keep", k)
            self.assertTrue(L.sampling_known(e, e, k), k)
            self.assertIn("--temp 1.0", e["LLAMA_SAMPLING"], k)
            self.assertEqual(L.engine_findings(k, e, e), [], k)
            self.assertTrue(m[k]["board"]["deepswe_pi"], k)
        # 8-bit stays out (NO_NEW_8BIT); Bonsai is Q2_0 only (PTQ1_0 needs the PrismML fork: not approved)
        self.assertFalse([k for k in ROWS if "8" in REVS[k][2]])
        b = m["bonsai25-q20"]["env"]
        self.assertTrue(L.engine_findings("bonsai25-q20", dict(b, GGUF_QUANT="PTQ1_0"), b))
        self.assertTrue(L.engine_findings("bonsai25-q20", dict(b, LLAMA_BUILD_REPO="x/y"), b))

    def test_row_specifics(self):
        m = models.load()
        # Ling-3.0-tiny: 131,072-token limit for the server and Pi, as sabi15-q8-128k
        e = m["ling3t-q6k"]["env"]
        self.assertEqual((str(e["LLAMA_CTX"]), str(e["PI_CONTEXT_WINDOW"])), ("131072", "131072"))
        self.assertTrue(L.engine_findings("ling3t-q6k", dict(e, LLAMA_CTX="262144"), e))
        for k in ROWS:
            if k != "ling3t-q6k":
                self.assertNotIn("LLAMA_CTX", m[k]["env"], k)
        # MiniCPM5: think mode asked for explicitly
        e = m["minicpm5-q4km"]["env"]
        self.assertIn('"enable_thinking":true', e["LLAMA_ARGS"])
        self.assertTrue(L.engine_findings("minicpm5-q4km", {k: v for k, v in e.items() if k != "LLAMA_ARGS"}, e))
        # Inkling pi-adapted: xhigh by the top-effort rule (the adapter was trained at high), else as inkling-q4-xhigh
        e, ink = m["inklingpi-q4kxl"]["env"], m["inkling-q4-xhigh"]["env"]
        self.assertEqual(e["REASONING_EFFORT"], R.TOP_EFFORT["Inkling 2 Mini"])
        for x in ("LLAMA_SAMPLING", "REASONING_EFFORT", "GGUF_QUANT"):
            self.assertEqual(str(e[x]), str(ink[x]).replace("UD-", ""), x)
        self.assertEqual(m["inklingpi-q4kxl"]["board"]["base_model"], "Inkling 2 Mini")
        # Bonsai: Qwen3.8-27B at its top effort
        self.assertEqual(m["bonsai25-q20"]["env"]["REASONING_EFFORT"], R.TOP_EFFORT["Qwen3.8-27B"])
        # Spark: top effort high = its template default, so no REASONING_EFFORT
        self.assertEqual(R.TOP_EFFORT["Spark-X2.6-4B"], RE.LEVELS["Spark-X2.6-4B"]["top"])
        self.assertEqual(RE.received("Spark-X2.6-4B", None), RE.top("Spark-X2.6-4B"))
        self.assertNotIn("REASONING_EFFORT", m["sparkx26-q4km"]["env"])
        names = {k: bm.describe(k, labels=False)["model"] for k in ROWS}
        self.assertEqual(names["inklingpi-q4kxl"], "Inkling 2 Mini pi-adapted Q4_K_XL (llama.cpp, xhigh)")
        self.assertEqual(names["bonsai25-q20"], "Ternary Bonsai 2.5 27B Q2_0 (llama.cpp, xhigh)")

    def test_kv_presets(self):
        self.assertEqual(KV_PRESETS["qwen3.6-35b-a3b"][0], 20480)
        self.assertAlmostEqual(KV_PRESETS["minicpm5-15b-a2.5b"][0] * 262144 / 1e9, 7.52, places=2)
        self.assertAlmostEqual(KV_PRESETS["spark-x2.6-4b"][0] * 262144 / 1e9, 9.66, places=2)
        self.assertAlmostEqual(KV_PRESETS["ling-3.0-tiny"][0] * 131072 / 1e9, 0.91, places=2)

    def test_serve_llama_skips_mtp_sidecar(self):
        # prism-ml ships <model>-Q2_0-mtp.gguf next to <model>-Q2_0.gguf: neither downloaded nor picked as the model
        sh = (Path(__file__).resolve().parent.parent / "scripts/serve_llama.sh").read_text()
        self.assertIn('--exclude "*-mtp.gguf"', sh)
        # one --include per pattern (huggingface_hub 2.4 would read a second value as a filename and drop --exclude)
        line = next(x for x in sh.splitlines() if '--include "$GGUF_QUANT/*.gguf"' in x)
        self.assertRegex(line, r'--include "\$GGUF_QUANT/\*\.gguf" --include ')
        self.assertIn("! -name '*-mtp.gguf'", sh)


class SprSuitesTest(unittest.TestCase):
    def test_probe(self):
        p = q.SUITES["spr-probe"]
        self.assertTrue(p["priority"] and p["diagnostic"])
        self.assertIsNone(L.queue_category("spr-probe"))
        self.assertEqual([k for k, _, _ in p["rows"]], list(ROWS))
        for k, s, n in p["rows"]:
            e = env(s)
            self.assertEqual(n, 1)
            self.assertEqual(e["TASKS"].split(","), list(q.SABI_PROBE_TASKS))
            self.assertIn("--concurrency 1,4", e["LLAMA_PREBENCH_ARGS"])
        self.assertTrue(env(p["env"])["TRACES_REPO"].startswith("OpenEvals/"))

    def test_first_attempts(self):
        m = models.load()
        ds = q.SUITES["spr-deepswe-pi"]
        self.assertTrue(ds["row_tasks"])
        self.assertFalse(ds["priority"])
        self.assertEqual([(k, p) for k, _, p in ds["rows"]], [(k, 4) for k in ROWS])
        tb = {k: s for k, s, _ in q.SUITES["spr-tb21-pi"]["rows"]}
        self.assertEqual(list(tb), list(ROWS))
        for k in ROWS:
            self.assertIn("LLAMA_PREBENCH_ARGS", tb[k])
            self.assertEqual(env(tb[k])["GGUF_REVISION"], m[k]["env"]["GGUF_REVISION"])
        self.assertTrue(all(env(s)["N_CONCURRENT"] == "4" for _, s, _ in q.SUITES["ab-pi-spr"]["rows"]))
        for s in q.SPR_SUITES:
            self.assertTrue(env(q.SUITES[s]["env"])["TRACES_REPO"].startswith("OpenEvals/"), s)
            self.assertFalse([x for x in q.OFF_KEYS if x.startswith(s + "__")], s)
        for k in ROWS:
            self.assertTrue(L.top30_exception("ab-pi-spr", k, []), k)
            self.assertIn(k, R.NFG_ROWS)
        self.assertIsNone(L.top30_exception("ab-pi-spr", "qwen4-q4", []))

    def test_coverage(self):
        for a in (2, 3):
            for s in (f"rep{a}cov3-deepswe-pi", f"rep{a}cov3-tb21-pi", f"ab-pi-rep{a}cov3", f"rep{a}cov3-tb41-pi"):
                got = [k for k, _, _ in q.SUITES[s]["rows"]]
                for k in ROWS:
                    self.assertIn(k, got, s)
                    self.assertTrue(L.top30_exception(s, k, []), (s, k))
        self.assertTrue(set(ROWS) <= {k for k, _, _ in q.SUITES["cov3-tb41-pi"]["rows"]})
        for k in ROWS:
            self.assertIn(k, R.COV3_TB41_EARLY)
            self.assertIn(k, R.GPU_HOURS_APPROVED)
        self.assertFalse([key for key in q.DEFER_KEYS if any(k in key for k in ROWS)])
        # TB 4.1 and repeats: the attempt-1 settings without the speed prebench
        tb41 = {k: s for k, s, _ in q.SUITES["cov3-tb41-pi"]["rows"]}
        for k in ROWS:
            self.assertNotIn("PREBENCH", tb41[k])

    def test_order(self):
        for s in ("ngq-deepswe-pi", "spr-deepswe-pi", "spr-tb21-pi", "ab-pi-spr"):
            self.assertEqual(L.queue_category(s), "nfg", s)
        self.assertTrue(re.search(dict(R.QUEUE_ORDER)["nfg"], "spr-tb21-pi"))


class SprPageTest(unittest.TestCase):
    HTML = ("    const KV_SPLIT = {\n      'Qwen3.8-27B': {lin: 18.3, fix: 0.1, at: 262144},\n    };\n"
            "  const BASE_MAKER = {'Qwen3.8-27B': 'Qwen'};\n  const MAKER_NAME = {google: 'Google'};\n"
            "  window.dsOrgName = {unsloth: 'Unsloth', netprojects: 'NetProjects'};\n")

    def test_patch(self):
        out = page.patch(self.HTML)
        for b in ("Qwen3.6-35B-A3B", "MiniCPM5-15B-A2.5B", "Spark-X2.6-4B", "Ling-3.0-tiny"):
            self.assertIn(f"'{b}': {{lin:", out)  # space_memory_check needs a KV_SPLIT entry per new base model
        self.assertIn("'Ling-3.0-tiny': {lin: 0.91, fix: 0.02, at: 131072}", out)
        self.assertEqual(out.count("netprojects"), 1)  # a key already there is kept, not added twice
        self.assertIn("'prism-ml': 'PrismML'", out)
        self.assertEqual(page.patch(out), out)
        with self.assertRaises(SystemExit):
            page.patch(self.HTML.replace("const KV_SPLIT", "const KV_X"))


class SprBoardsTest(unittest.TestCase):
    def test_gated(self):
        self.assertIn("spr-tb21-pi", runs.BOARDS["tb21"]["suites"])
        self.assertEqual(runs.SUITE_ROWS["spr-tb21-pi"], set())  # on the board once a check publishes them
        self.assertIn("spr-deepswe-pi-{k}[n]", runs.DEEPSWE_ATTEMPT1)
        k = "ling3t-q6k"
        self.assertEqual(runs.first_attempt_runs("tb21", k, f"spr-tb21-pi-{k}")[:2], [f"spr-tb21-pi-{k}", f"spr-tb21-pi-{k}-fix"])


if __name__ == "__main__":
    unittest.main()
