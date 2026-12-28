"""The index builder on synthetic results files, and its formula against published values logged in PLAN.md."""
import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from scripts import build_index_json as bi
from scripts.build_leaderboard.runs import BOARDS, queue_rows

DS = [t for f in ("deep-swe-40.txt", "deep-swe-rest-73.txt") for t in (bi.SUBSETS / f).read_text().split()]
TB = [f"task-{i:02d}" for i in range(88)]


class Fixture:
    def __init__(self, tmp):
        self.dirs = {"ds": Path(tmp) / "ds", "tb": Path(tmp) / "tb"}
        for d in self.dirs.values():
            d.mkdir()

    def run(self, bench, name, solved, tasks):
        """A run that scored `tasks` (1 for those in `solved`)."""
        (self.dirs[bench] / f"{name}.json").write_text(json.dumps(
            {"tasks": {t: {"rewards": [1.0 if t in solved else 0.0]} for t in tasks}}))

    def build(self, n=3, unscored="drop"):
        data, outcomes = bi.build(bi.Results("ds", local=self.dirs["ds"]), bi.Results("tb", local=self.dirs["tb"]), TB, n, unscored)
        return {r["key"]: r for r in data["rows"] + data["unranked"]}, outcomes, data


class BuildIndexTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.f = Fixture(tmp.name)

    def test_published_values(self):
        # (DeepSWE tasks solved, TB 2.1 score, index) as logged in PLAN.md for the pimig9-13 publishes.
        # PLAN.md gives the TB 2.1 score of the second and third rows; the others are the k/88 that fits.
        for solved, tb_solved, index in [(70, 67, 69.00), (60, 61, 61.20), (50, 60, 56.20), (65, 55, 60.00),
                                         (75, 64, 69.55), (68, 68, 68.75), (24, 42, 34.45), (65, 67, 66.80),
                                         (60, 62, 61.80), (0, 9, 5.10)]:
            r = {**bi.bench_fields("deepswe", [{t: float(i < solved) for i, t in enumerate(DS)}], DS, [[]], 110, True),
                 **bi.bench_fields("tb21", [{t: float(i < tb_solved) for i, t in enumerate(TB)}], TB, [[]], 85, False)}
            self.assertEqual(bi.index_fields(r)["index"], index)

    def test_published_deepswe_interval(self):
        # PLAN.md: Muse Glimmer 1.5 Q8_0, 83/113, 73.5%, CI 64.6-80.7
        r = bi.bench_fields("deepswe", [{t: float(i < 83) for i, t in enumerate(DS)}], DS, [[]], 110, True)
        self.assertEqual((r["deepswe"], r["deepswe_ci_low"], r["deepswe_ci_high"]), (73.5, 64.6, 80.7))

    def test_run_order_not_alphabetical(self):
        # The migration run is newer than deepswe40-pi, although it sorts before it.
        self.f.run("ds", "deepswe40-pi-qwen4-q4", set(), DS[:40])
        self.f.run("ds", "deepswe-pi-mig-qwen4-q4-1", set(DS[:40]), DS)
        self.f.run("tb", "tb21-pilot2-pi-qwen4-ud-q4-k-xl", set(), TB)
        rows, _, _ = self.f.build()
        self.assertEqual(rows["qwen4-q4"]["deepswe"], round(100 * 40 / 113, 1))

    def test_automatic_reruns_fill_crashed_tasks(self):
        # 109 graded: unranked, until the -auto1 rerun of the four crashed tasks (scripts/auto_rerun.py) grades three
        self.f.run("ds", "deepswe40-pi-qwen4-q8", set(DS), DS[:109])
        self.f.run("tb", "tb21-pilot2-pi-qwen4-q8-0", set(TB), TB[:87])
        self.assertEqual(self.f.build()[0]["qwen4-q8"]["status"], "incomplete")
        self.f.run("ds", "deepswe40-pi-qwen4-q8-auto1", set(), DS[109:112])
        self.f.run("tb", "tb21-pilot2-pi-qwen4-q8-0-auto1", set(TB), TB[87:])
        r = self.f.build()[0]["qwen4-q8"]
        self.assertEqual((r["status"], r["deepswe_scored"], r["deepswe_passed"], r["tb21_scored"]), ("official", 112, 109, 88))
        self.assertEqual(r["deepswe_runs"], ["deepswe40-pi-qwen4-q8", "deepswe40-pi-qwen4-q8-auto1"])

    def test_repeats_are_averaged_per_task(self):
        self.f.run("ds", "deepswe40-pi-qwen4-q8", set(), DS)
        # attempt 2 in parts, and attempt 3 with one part only: not counted until it is complete
        self.f.run("ds", "rep2-deepswe-pi-qwen4-q8-1", set(DS), DS[:60])
        self.f.run("ds", "rep2-deepswe-pi-qwen4-q8-2", set(DS), DS[60:])
        self.f.run("ds", "rep3-deepswe-pi-qwen4-q8-1", set(DS), DS[:29])
        self.f.run("tb", "tb21-pilot2-pi-qwen4-q8-0", set(TB[:44]), TB)
        self.f.run("tb", "rep2-tb21-pi-qwen4-q8", set(TB), TB)
        rows, outcomes, _ = self.f.build()
        r = rows["qwen4-q8"]
        self.assertEqual(r["deepswe"], 50.0)
        self.assertEqual(r["tb21"], 75.0)
        self.assertEqual((r["deepswe_attempts"], r["tb21_attempts"], r["index_attempts"]), (2, 2, 2))
        self.assertEqual(r["deepswe_attempt_scored"], [113, 113, 29])
        self.assertEqual(r["deepswe_attempt_scores"], [0.0, 100.0, None])
        self.assertEqual(outcomes[r["model"]]["deep-swe"][DS[0]], [0.0, 1.0])
        first, _, _ = self.f.build(1)
        self.assertEqual((first["qwen4-q8"]["deepswe"], first["qwen4-q8"]["index"]), (0.0, 25.0))

    def test_unscored_counts_zero_and_minimum(self):
        for key, n in (("qwen4-q8", 110), ("tcap-q8", 109)):
            self.f.run("ds", f"deepswe40-pi-{key}", set(DS), DS[:n])
        self.f.run("tb", "tb21-pilot2-pi-qwen4-q8-0", set(TB), TB[:85])
        self.f.run("tb", "tb21-pi-tcap-q8", set(TB), TB)
        # a repeat does not lift a row over the first attempt's minimum
        self.f.run("ds", "rep2-deepswe-pi-tcap-q8-1", set(DS), DS)
        rows, _, _ = self.f.build(unscored="zero")
        self.assertEqual((rows["qwen4-q8"]["deepswe"], rows["qwen4-q8"]["tb21"]), (97.3, 96.6))
        self.assertEqual((rows["qwen4-q8"]["deepswe_graded_tasks"], rows["qwen4-q8"]["unscored"]), (110, "zero"))
        self.assertEqual(rows["qwen4-q8"]["status"], "official")
        self.assertIsNone(rows["tcap-q8"]["index"])
        self.assertEqual(rows["tcap-q8"]["status"], "incomplete")

    def test_rank_exception_waives_only_the_deepswe_minimum(self):
        for key in ("tcap-q8", "qwen4-q8"):
            self.f.run("ds", f"deepswe40-pi-{key}", set(DS[:10]), DS[:109])
        self.f.run("tb", "tb21-pi-tcap-q8", set(TB[:44]), TB)
        rows, _, data = self.f.build()
        self.assertIsNone(rows["tcap-q8"]["index"])   # no exception yet
        with mock.patch.dict(bi.RANK_EXCEPTIONS, {"tcap-q8": "why", "qwen4-q8": "why"}):
            rows, _, data = self.f.build()
        r = rows["tcap-q8"]
        self.assertEqual((r["status"], r["deepswe_scored"], r["rank_exception"]), ("official", 109, "why"))
        self.assertEqual(r["index"], round((round(1000 / 109, 1) + 50.0) / 2, 2))
        self.assertIn("rank_exception", data["meta"][0]["value"])
        # the TB 2.1 minimum still applies: qwen4-q8 has no TB 2.1 run
        self.assertEqual((rows["qwen4-q8"]["index"], rows["qwen4-q8"]["status"]), (None, "incomplete"))
        self.assertNotIn("rank_exception", rows["qwen4-q8"])
        # a row that reaches the minimum gets no rank_exception field
        self.f.run("ds", "deepswe40-pi-tcap-q8", set(DS[:10]), DS)
        with mock.patch.dict(bi.RANK_EXCEPTIONS, {"tcap-q8": "why"}):
            self.assertNotIn("rank_exception", self.f.build()[0]["tcap-q8"])

    def test_ungraded_as_failed_scores_over_all_113(self):
        # A run stopped early (52 of 113 graded, none passed): by a user decision its other 61 tasks count 0, so the row
        # is ranked with DeepSWE 0.0 over 113 and a Wilson interval for 0 of 113 (as LFM3's 0/113 on the DeepSWE board).
        self.f.run("ds", "deepswe40-pi-tcap-q8", set(), DS[:52])
        self.f.run("tb", "tb21-pi-tcap-q8", set(TB[:11]), TB[:86])
        rows, _, data = self.f.build()
        self.assertEqual((rows["tcap-q8"]["index"], rows["tcap-q8"]["status"]), (None, "incomplete"))   # without the override
        with mock.patch.dict(bi.DEEPSWE_UNGRADED_AS_FAILED, {"tcap-q8": "why"}):
            rows, outcomes, data = self.f.build()
        r = rows["tcap-q8"]
        self.assertEqual((r["status"], r["rank_exception"], r["rank"]), ("official", "why", 1))
        self.assertEqual((r["deepswe"], r["deepswe_passed"], r["deepswe_ci_low"], r["deepswe_ci_high"]), (0.0, 0, 0.0, 3.3))
        self.assertEqual([r[f"deepswe_{k}"] for k in ("scored", "total", "graded_tasks", "unscored_tasks", "counted_failed")],
                         [52, 113, 52, 61, 61])
        self.assertEqual(r["tb21"], round(1100 / 86, 1))
        self.assertEqual(r["index"], round((0.0 + r["tb21"]) / 2, 2))
        self.assertEqual(r["index_ci_high"], round(r["index"] + ((3.3 ** 2 + (r["tb21_ci_high"] - r["tb21"]) ** 2) ** 0.5) / 2, 1))
        self.assertEqual(len(outcomes[r["model"]]["deep-swe"]), 113)
        self.assertIn("deepswe_counted_failed", data["meta"][0]["value"])
        # the TB 2.1 minimum still applies
        self.f.run("tb", "tb21-pi-tcap-q8", set(TB[:11]), TB[:84])
        with mock.patch.dict(bi.DEEPSWE_UNGRADED_AS_FAILED, {"tcap-q8": "why"}):
            self.assertIsNone(self.f.build()[0]["tcap-q8"]["index"])

    def test_neutrino2_deepswe_counts_ungraded_as_failed(self):
        # user, 2026-12-28: "Give it a score of 0 and include it in the index" (its DeepSWE run was stopped early)
        self.assertIn("neutrino2", bi.DEEPSWE_UNGRADED_AS_FAILED)
        self.assertIn("52 of 113", bi.DEEPSWE_UNGRADED_AS_FAILED["neutrino2"])

    def test_crashes_leave_the_index_and_timeouts_stay(self):
        def add(bench, name, errors):   # {task: exception} for trials without a reward
            p = self.f.dirs[bench] / f"{name}.json"
            data = json.loads(p.read_text())
            data["tasks"].update({t: {"rewards": [], "errors": [{"error": e}]} for t, e in errors.items()})
            p.write_text(json.dumps(data))
        self.f.run("ds", "deepswe40-pi-qwen4-q8", set(DS[:55]), DS[:110])
        add("ds", "deepswe40-pi-qwen4-q8", {DS[110]: "RuntimeError", DS[111]: "AgentTimeoutError"})   # DS[112] never ran
        self.f.run("tb", "tb21-pilot2-pi-qwen4-q8-0", set(TB[:43]), TB[:86])
        add("tb", "tb21-pilot2-pi-qwen4-q8-0", {TB[86]: "RuntimeError", TB[87]: "VerifierTimeoutError"})
        rows, outcomes, _ = self.f.build()
        r = rows["qwen4-q8"]
        self.assertEqual((r["deepswe"], r["tb21"], r["unscored"]), (round(5500 / 111, 1), 50.0, "drop"))
        self.assertEqual(r["index"], round((round(5500 / 111, 1) + 50) / 2, 2))
        self.assertEqual([r[f"deepswe_{k}"] for k in ("total", "scored", "graded_tasks", "unscored_tasks", "infra_errors", "agent_timeouts")],
                         [113, 111, 111, 2, 1, 1])
        self.assertEqual([r[f"tb21_{k}"] for k in ("total", "graded_tasks", "unscored_tasks", "infra_errors")], [88, 86, 2, 2])
        ds = outcomes[r["model"]]["deep-swe"]
        self.assertEqual((DS[110] in ds, ds[DS[111]]), (False, [0.0]))
        old = self.f.build(unscored="zero")[0]["qwen4-q8"]
        self.assertEqual((old["deepswe"], old["tb21"]), (round(5500 / 113, 1), round(4300 / 88, 1)))

    def test_partial_repeats_stay_out(self):
        self.f.run("ds", "deepswe40-pi-qwen4-q8", set(), DS[:111])
        self.f.run("ds", "rep2-deepswe-pi-qwen4-q8-1", set(DS), DS[60:])   # 53 tasks, two of them new
        self.f.run("tb", "tb21-pilot2-pi-qwen4-q8-0", set(), TB)
        rows, outcomes, _ = self.f.build()
        r = rows["qwen4-q8"]
        self.assertEqual([r[f"deepswe{k}"] for k in ("", "_passed", "_graded_tasks", "_unscored_tasks", "_attempt_scored")],
                         [0.0, 0, 111, 2, [111, 53, 0]])
        self.assertEqual(len(outcomes[r["model"]]["deep-swe"]), 111)

    def test_rows_without_runs_have_no_index(self):
        for rule in ("drop", "zero"):
            r = self.f.build(unscored=rule)[0]["qwen4-q8"]
            self.assertEqual((r["deepswe_graded_tasks"], r["deepswe"], r["index"]), (0, 0.0, None))

    def test_row_keys_do_not_leak(self):
        # muse15ac-iq2xxs vs -iq2xxsrm, qwen4-exl3 vs -exl3-16gb
        have = {"mag-deepswe-pi-muse15ac-iq2xxsrm-1", "mag-deepswe-pi-muse15ac-iq2xxs-2", "mag-deepswe-pi-muse15ac-iq2xxs-10",
                "deepswe-pi-new-qwen4-exl3-16gb-1", "deepswe40-pi-qwen4-exl3", "peg-deepswe-pi-muse15ac-iq2xxs-fix"}
        self.assertEqual(bi.deepswe_runs("muse15ac-iq2xxs", 1, bi.RunIndex(have)),
                         ["mag-deepswe-pi-muse15ac-iq2xxs-2", "mag-deepswe-pi-muse15ac-iq2xxs-10", "peg-deepswe-pi-muse15ac-iq2xxs-fix"])
        self.assertEqual(bi.deepswe_runs("qwen4-exl3", 1, bi.RunIndex(have)), ["deepswe40-pi-qwen4-exl3"])

    def test_every_repeated_row_is_on_the_board(self):
        from scripts import queue_suites
        keys = {k for k, _, _ in queue_rows(BOARDS["tb21"])}
        self.assertEqual(set(queue_suites.REPEAT_ROWS) - keys, set())

    def test_parted_rows_read_every_part_without_queue_files(self):
        # A fresh clone has no queue/ (gitignored): the DeepSeek GSQ-RCO rows of n3-tb21-pi (models.yaml parts 4) must
        # still read runs n3-tb21-pi-<row>-1..4, not one n3-tb21-pi-<row> run that does not exist (TB 2.1 0/88).
        from pathlib import Path
        from scripts.build_leaderboard import runs
        with mock.patch.object(runs, "ROOT", Path("/nonexistent")), mock.patch.dict(runs.PARTED, clear=True):
            keys = [e["key"] for e in runs.suite_entries("n3-tb21-pi")]
            self.assertIn("dsfgsq-iq1m-4", keys)
            self.assertNotIn("dsfgsq-iq1m", keys)
            rows = {k: name for k, name, _ in queue_rows(BOARDS["tb21"])}
            self.assertEqual(rows["dsfgsq-iq1m"], "n3-tb21-pi-dsfgsq-iq1m")
            self.assertEqual(runs.PARTED.get("dsfgsq-iq1m"), 4)
            self.assertEqual(runs.first_attempt_runs("tb21", "dsfgsq-iq1m", rows["dsfgsq-iq1m"])[:4],
                             [f"n3-tb21-pi-dsfgsq-iq1m-{i}" for i in range(1, 5)])

    def test_retired_rows_leave_the_tb21_board_and_index(self):
        # nemo-q8 / nemo-q4 were replaced by their GGUF-template reruns; the DeepSWE regrade still maps them
        from scripts.build_leaderboard import runs
        cfg = {"suites": ["s"], "retired": BOARDS["tb21"]["retired"]}
        entries = [{"key": k, "env": {}} for k in ("nemo-q8", "nemo-q8-gt", "nemo-q4")]
        with mock.patch.object(runs, "suite_entries", return_value=entries):
            self.assertEqual([k for k, _, _ in queue_rows(cfg)], ["nemo-q8-gt"])
            self.assertEqual([k for k, _, _ in queue_rows({**cfg, "retired": ()})], ["nemo-q8", "nemo-q8-gt", "nemo-q4"])

    def test_every_deepswe_pi_suite_is_read(self):
        # A new DeepSWE Pi suite in gpu_queue must be added to DEEPSWE_ATTEMPT1 (or be a repeat).
        # Diagnostic suites that no board reads are listed here instead.
        from scripts import queue_suites
        for name, cfg in queue_suites.SUITES.items():
            if "BENCHMARK=deep-swe AGENT=pi" not in cfg["env"] or cfg.get("diagnostic"):  # diagnostic: no board reads it
                continue
            run = f"{cfg['fix_prefix']}-ROW-fix" + (f"-{cfg['fix_part']}" if cfg.get("fix_part") else "") if cfg.get("fix_prefix") else f"{cfg.get('job_prefix', name.removesuffix('-fix'))}-ROW" + ("-fix" if cfg.get("fix") else "-1")
            prefix = cfg.get("job_prefix", name)  # job_prefix: jobs named as another suite's (rq-rep2dsf-* -> rep2-*)
            attempt = int(prefix[3]) if prefix.startswith("rep") else 1
            self.assertEqual(bi.deepswe_runs("ROW", attempt, bi.RunIndex({run})), [run], name)

    def test_compare_space_reads_the_traces_as_published(self):
        when = datetime(2026, 12, 24, 7, tzinfo=timezone.utc)
        api = mock.Mock()
        api.get_paths_info.return_value = [SimpleNamespace(last_commit=SimpleNamespace(date=when))]
        out = self.f.dirs["ds"].parent / "index.json"
        out.write_text(json.dumps({"rows": [{"model": "x", "index": 1.0}]}))
        ours = {"unranked": [], "rows": [{"key": "x", "model": "x", "deepswe_model": "x", "index": 1.0, "rank": 1, "deepswe": 1.0,
                          "deepswe_graded_tasks": 113, "deepswe_total": 113, "tb21_graded_tasks": 88, "tb21_total": 88, "tb21": 1.0, "deepswe_attempt_scored": [113], "tb21_attempt_scored": [88]}]}
        with mock.patch("huggingface_hub.HfApi", return_value=api), mock.patch("huggingface_hub.hf_hub_download", return_value=str(out)), \
                mock.patch.object(bi.benchmark, "load"), mock.patch.object(bi, "Results") as results, \
                mock.patch.object(bi, "build", return_value=(ours, {})), redirect_stdout(io.StringIO()):
            self.assertEqual(bi.main([str(out.with_name("o.json")), "--compare-space"]), 0)
        self.assertEqual([c.args for c in results.call_args_list], [(bi.DEEPSWE_REPO, when), (bi.TB_REPO, when)])

    def test_fields_the_page_reads(self):
        self.f.run("ds", "deepswe40-pi-qwen4-q8", set(DS[:50]), DS)
        self.f.run("tb", "tb21-pilot2-pi-qwen4-q8-0", set(TB[:44]), TB)
        _, _, data = self.f.build()
        self.assertEqual([r["key"] for r in data["rows"]], ["qwen4-q8"])  # the page would draw a null index
        r = data["rows"][0]
        published = {"model", "deepswe_model", "status", "index", "index_ci_low", "index_ci_high", "deepswe", "deepswe_ci_low",
                     "deepswe_ci_high", "deepswe_harness", "deepswe_passed", "deepswe_scored", "deepswe_total", "tb21",
                     "tb21_ci_low", "tb21_ci_high", "tb21_scored", "tb21_total", "rank"}  # of the live file, 2026-12-24
        self.assertEqual(published - set(r), set())
        self.assertEqual((r["rank"], r["status"], r["deepswe_passed"]), (1, "official", 50))
        self.assertEqual(r["deepswe_model"], "Qwen4 Q8_0 (llama.cpp, default, Pi)")

    def test_compare(self):
        self.f.run("ds", "deepswe40-pi-qwen4-q8", set(DS), DS)
        self.f.run("tb", "tb21-pilot2-pi-qwen4-q8-0", set(TB), TB)
        _, _, data = self.f.build()
        name = data["rows"][0]["model"]
        self.assertEqual(bi.compare(data, {"rows": [{"model": name, "index": 100.0}]}), [])
        self.assertEqual(len(bi.compare(data, {"rows": [{"model": name, "index": 99.95}]})), 1)
        self.assertEqual(len(bi.compare(data, {"rows": [{"model": "other", "index": 1.0}]})), 2)
        self.assertEqual(bi.compare(data, {"rows": [{"model": name, "index": 99.99}]}), [])  # rounding
        self.assertEqual(len(bi.compare(data, {"rows": [{"model": name, "index": 100.0, "deepswe_ci_low": 90.0}]})), 1)
        unranked = data["unranked"][0]["model"]
        self.assertIn("unranked here", bi.compare(data, {"rows": [{"model": name, "index": 100.0}, {"model": unranked, "index": 5.0}]})[0])
        with self.assertRaises(SystemExit):
            bi.compare(data, {"rows": [{"model": name}]})


if __name__ == "__main__":
    unittest.main()
