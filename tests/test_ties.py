"""harbor_hf.ties: verdicts, repeat attempts, and interval width against simulated benchmarks."""
import random
import statistics
import unittest
from unittest import mock

from harbor_hf import ties

W = {"x": 0.5, "y": 0.5}
TASKS = {"x": [f"x{i}" for i in range(100)], "y": [f"y{i}" for i in range(80)]}


def row(model, passed, base="m", status="official", repeat=1, **kw):
    """A row that passes the first passed[b] tasks of each benchmark, the same in every attempt."""
    rewards = {b: {t: [float(i < passed[b])] * repeat for i, t in enumerate(ts)} for b, ts in TASKS.items()}
    index = sum(W[b] * 100 * passed[b] / len(TASKS[b]) for b in W)
    return {"model": model, "base_model": base, "index": index, "status": status, "rewards": rewards} | kw


def build(*rows, draws=1000, **kw):
    return ties.build({"weights": W, "tasks": TASKS, "rows": list(rows)} | kw, draws=draws)["rows"]


class TiesTest(unittest.TestCase):
    def test_verdicts_and_order(self):
        low, top, near = row("low", {"x": 20, "y": 20}), row("top", {"x": 61, "y": 50}), row("near", {"x": 60, "y": 50})
        out = build(low, top, near)
        self.assertEqual([r["model"] for r in out], ["top", "near", "low"])
        self.assertEqual([r["vs_next"] and r["vs_next"]["verdict"] for r in out], ["tied", "ahead", None])
        self.assertAlmostEqual(out[0]["vs_next"]["diff"], 0.5)
        self.assertEqual([r["first_ahead"] and r["first_ahead"]["rank"] for r in out], [3, 3, None])

    def test_identical_rows_tie(self):
        c = build(row("a", {"x": 5, "y": 5}), row("b", {"x": 5, "y": 5}))[0]["vs_next"]
        self.assertEqual((c["verdict"], c["ci_low"], c["ci_high"]), ("tied", 0, 0))

    def test_same_base_model_neighbour(self):
        out = build(row("a1", {"x": 60, "y": 50}, "a"), row("b1", {"x": 59, "y": 50}, "b"), row("a2", {"x": 20, "y": 20}, "a"))
        self.assertEqual(out[0]["vs_next"]["model"], "b1")
        self.assertEqual((out[0]["vs_next_same_base"]["model"], out[0]["vs_next_same_base"]["verdict"]), ("a2", "ahead"))
        self.assertIsNone(out[1]["vs_next_same_base"])

    def test_not_compared(self):
        ok = row("ok", {"x": 60, "y": 50})
        self.assertIn("no per-task rewards", build(ok, row("none", {"x": 9, "y": 9}, rewards=None))[0]["vs_next"]["reason"])
        c = build(ok, row("stale", {"x": 50, "y": 40}, index=41.0))[0]["vs_next"]
        self.assertEqual(c["verdict"], "unknown")
        self.assertIn("the board shows 41.0", c["reason"])
        bad = row("bad", {"x": 50, "y": 40})
        bad["rewards"]["x"]["other"] = [1.0]
        with self.assertRaises(ValueError):
            build(ok, bad)

    def test_attempts_are_averaged_and_unscored_is_zero(self):
        self.assertEqual(ties.task_means({"t": [1, 0, 1, 1], "u": []}), {"t": 75.0})
        out = build(row("a", {"x": 60, "y": 50}, repeat=3), row("b", {"x": 20, "y": 20}, status="provisional"))
        self.assertEqual(out[0]["attempts"], {"x": 3.0, "y": 3.0})
        self.assertTrue(out[0]["vs_next"]["provisional"])
        unscored = row("c", {"x": 20, "y": 20})
        for i in range(20, 100):
            del unscored["rewards"]["x"][f"x{i}"]   # failures left unscored: same score
        self.assertEqual(build(row("a", {"x": 60, "y": 50}), unscored)[0]["vs_next"]["verdict"], "ahead")

    def test_unscored_drop(self):
        a, b = row("a", {"x": 60, "y": 50}), row("b", {"x": 40, "y": 50})
        for i in range(80, 100):
            b["rewards"]["x"][f"x{i}"] = []   # ungraded: b's x score becomes 40/80
        b["index"] = 0.5 * 50 + 0.5 * 62.5
        c = build(a, b, unscored="drop")[0]["vs_next"]
        self.assertAlmostEqual(c["diff"], 0.5 * (75 - 50))   # on the 80 tasks both scored
        self.assertEqual(c["verdict"], "ahead")
        self.assertEqual(build(a, b)[0]["vs_next"]["verdict"], "unknown")   # zero rule: not the board's index
        with self.assertRaises(ValueError):
            build(a, b, unscored="skip")
        # a leads overall, but only on tasks b has no grade for
        a, b = row("a", {"x": 50, "y": 50}), row("b", {"x": 40, "y": 50})
        for i in range(100):
            a["rewards"]["x"][f"x{i}"] = [float(i >= 50)]
            b["rewards"]["x"][f"x{i}"] = [float(i < 20)] if i < 50 else []
        a["index"], b["index"] = 56.25, 51.25
        self.assertEqual(build(a, b, unscored="drop")[0]["vs_next"]["verdict"], "behind")

    def test_load(self):
        index = {"rows": [{"model": m, "index": v} for m, v in (("a", 75.0), ("b", 12.5))]}
        outcomes = {"a": {"deep-swe": {"t1": [1.0], "t2": [1.0, 0.0], "t3": [0.5]}, "terminal-bench-2-1": {"u1": [1.0], "u2": [1.0]}},
                    "b": {"deep-swe": {"t1": [1.0]}, "terminal-bench-2-1": {"u1": [0.0]}}}
        self.enterContext(mock.patch.dict(ties.TOTALS, {"deep-swe": 4, "terminal-bench-2-1": 2}))
        data = ties.load(index, outcomes)
        self.assertEqual([len(t) for t in data["tasks"].values()], [4, 2])   # one deep-swe task no row scored
        self.assertAlmostEqual(ties.build(data, draws=100)["rows"][0]["vs_next"]["diff"], 62.5)
        self.assertEqual(data["unscored"], "zero")
        for r in index["rows"]:
            r["unscored"] = "drop"
        self.assertEqual(ties.load(index, outcomes)["unscored"], "drop")
        index["rows"][0]["unscored"] = "zero"
        with self.assertRaises(ValueError):
            ties.load(index, outcomes)
        with self.assertRaises(ValueError):
            ties.load({"rows": [{"model": "a", "index_v1": 75.0}]}, outcomes)   # another name for the index

    def test_no_task_names_in_output(self):
        self.assertNotIn("x0", str(build(row("a", {"x": 60, "y": 50}), row("b", {"x": 20, "y": 20}))))

    def test_interval_matches_true_noise(self):
        """Two equal rows on fresh tasks each time: the bootstrap's spread should match the real one, and repeats shrink it."""
        rng, n = random.Random(1), 100

        def run(k):
            ps = [rng.betavariate(0.5, 0.5) for _ in range(n)]
            return [[[float(rng.random() < p) for _ in range(k)] for p in ps] for _ in range(2)]

        def mean(xs):
            return sum(xs) / len(xs)

        true = {}
        for k in (1, 3):
            trials = [run(k) for _ in range(600)]
            true[k] = statistics.stdev(100 * mean([mean(x) - mean(y) for x, y in zip(a, b)]) for a, b in trials)
            ours, both = [], []
            for a, b in trials[:60]:
                ours.append(statistics.stdev(ties.bootstrap({"x": [100 * (mean(x) - mean(y)) for x, y in zip(a, b)]}, 200)["x"]))
                both.append(statistics.stdev(
                    100 * mean([mean(rng.choices(a[i], k=k)) - mean(rng.choices(b[i], k=k)) for i in rng.choices(range(n), k=n)])
                    for _ in range(200)))
            self.assertAlmostEqual(mean(ours) / true[k], 1, delta=0.1)
            if k == 3:   # resampling the attempts too overstates the noise
                self.assertGreater(mean(both) / true[k], 1.15)
        self.assertLess(true[3], 0.7 * true[1])


if __name__ == "__main__":
    unittest.main()
