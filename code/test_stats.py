"""Unit tests for stats.py. Expected values are worked out BY HAND or by brute force (see comments)."""
import math
import unittest

import numpy as np
import pandas as pd

import stats as st

def make_pg(values, vessels, col="err"):
    """A per-gap table: gap g000, g001, ... with the given error values and vessel ids."""
    n = len(values)
    return pd.DataFrame({"gap_id": [f"g{i:03d}" for i in range(n)], "ssvid": list(vessels), col: list(values)})


class TestHolm(unittest.TestCase):
    def test_hand_computed(self):
        # p = 0.01, 0.04, 0.03 (m = 3). Sorted: 0.01, 0.03, 0.04
        # x3, x2, x1 -> 0.03, 0.06, 0.04 ; never decreasing -> 0.03, 0.06, 0.06
        # back in original order: 0.01 -> 0.03 ; 0.04 -> 0.06 ; 0.03 -> 0.06
        adj = st.holm_adjust([0.01, 0.04, 0.03])
        self.assertTrue(np.allclose(adj, [0.03, 0.06, 0.06]))

    def test_capped_at_one(self):
        self.assertTrue(np.allclose(st.holm_adjust([0.6, 0.9]), [1.0, 1.0]))   # 0.6*2 = 1.2 -> 1

    def test_single_p_unchanged(self):
        self.assertAlmostEqual(float(st.holm_adjust([0.03])[0]), 0.03)


class TestBootstrapMachinery(unittest.TestCase):
    def test_gaps_of_one_vessel_move_together(self):
        # vessel A has gaps 0,1,2 ; vessel B gap 3 ; vessel C gaps 4,5
        W = st._boot_weights(["A", "A", "A", "B", "C", "C"], B=200, seed=1)
        self.assertTrue((W[:, 0] == W[:, 1]).all() and (W[:, 1] == W[:, 2]).all())
        self.assertTrue((W[:, 4] == W[:, 5]).all())

    def test_each_resample_draws_as_many_vessels_as_there_are(self):
        # 3 vessels with one gap each -> every resample draws exactly 3 vessels, so weights add up to 3
        W = st._boot_weights(["A", "B", "C"], B=100, seed=2)
        self.assertTrue((W.sum(axis=1) == 3).all())

    def test_weighted_median_equals_numpy_on_expanded_data(self):
        # brute force: repeat each value by its weight, take np.median, compare
        rng = np.random.default_rng(0)
        x = rng.normal(size=11)
        W = rng.integers(0, 4, size=(50, 11)); W[:, 0] += 1            # random weights, never all zero
        fast = st._weighted_stat(x, W, "median")
        slow = np.array([np.median(np.repeat(x, w)) for w in W])
        self.assertTrue(np.allclose(fast, slow))

    def test_weighted_mean_equals_numpy_on_expanded_data(self):
        rng = np.random.default_rng(1)
        x = rng.normal(size=9)
        W = rng.integers(0, 4, size=(40, 9)); W[:, 0] += 1
        fast = st._weighted_stat(x, W, "mean")
        slow = np.array([np.mean(np.repeat(x, w)) for w in W])
        self.assertTrue(np.allclose(fast, slow))

    def test_same_seed_same_answer(self):
        pg = make_pg(np.arange(20.0), [i // 2 for i in range(20)])
        r1 = st.vessel_bootstrap_ci(pg, "err", "median", B=500, seed=7)
        r2 = st.vessel_bootstrap_ci(pg, "err", "median", B=500, seed=7)
        self.assertEqual(r1, r2)

    def test_misaligned_gaps_rejected(self):
        a, b = make_pg([1, 2, 3], ["x", "y", "z"]), make_pg([1, 2], ["x", "y"])
        with self.assertRaises(ValueError):
            st.vessel_bootstrap_diff(a, b, "err", B=50)

class TestPairedComparison(unittest.TestCase):
    def test_constant_improvement(self):
        # A is exactly 5 better than B on every gap -> diff = -5, CI = [-5, -5], A better on 100% of gaps
        vessels = [i // 2 for i in range(30)]
        b = make_pg(np.linspace(10, 100, 30), vessels)
        a = b.copy(); a["err"] = a["err"] - 5
        for stat in ("mean", "median"):
            r = st.vessel_bootstrap_diff(a, b, "err", stat, B=1000)
            self.assertAlmostEqual(r["diff"], -5.0)
            self.assertAlmostEqual(r["ci_lo"], -5.0); self.assertAlmostEqual(r["ci_hi"], -5.0)
            self.assertAlmostEqual(r["share_a_better"], 1.0)
            self.assertAlmostEqual(r["p_boot"], 1 / 1000)        # p is floored at 1/B

    def test_identical_models(self):
        # no difference at all -> diff 0, p = 1, every gap is a tie
        b = make_pg(np.linspace(10, 100, 30), [i // 2 for i in range(30)])
        r = st.vessel_bootstrap_diff(b, b.copy(), "err", "mean", B=1000)
        self.assertAlmostEqual(r["diff"], 0.0); self.assertAlmostEqual(r["p_boot"], 1.0)
        self.assertAlmostEqual(r["share_ties"], 1.0)

    def test_percent_of_baseline(self):
        # A mean = 80, B mean = 100 -> diff -20 = -20 % of the baseline
        b = make_pg([100.0] * 10, list(range(10)))
        a = make_pg([80.0] * 10, list(range(10)))
        r = st.vessel_bootstrap_diff(a, b, "err", "mean", B=200)
        self.assertAlmostEqual(r["pct_of_baseline"], -20.0)

    def test_clear_effect_with_noise_excludes_zero(self):
        rng = np.random.default_rng(3)
        base = rng.gamma(2.0, 100.0, size=200)
        b = make_pg(base, range(200)); a = make_pg(base - 30 + rng.normal(0, 5, 200), range(200))
        r = st.vessel_bootstrap_diff(a, b, "err", "mean", B=2000)
        self.assertTrue(r["ci_hi"] < 0 and r["p_boot"] < 0.01)

    def test_clustering_widens_the_interval(self):
        # 20 vessels x 10 gaps; all gaps of a vessel have the SAME value (pure vessel effect).
        # Treating gaps as independent (each gap its own 'vessel') gives a too-narrow CI.
        rng = np.random.default_rng(5)
        vals = np.repeat(rng.normal(0, 10, 20), 10)
        clustered = make_pg(vals, np.repeat(np.arange(20), 10))
        naive = make_pg(vals, np.arange(200))
        c = st.vessel_bootstrap_ci(clustered, "err", "mean", B=3000)
        n = st.vessel_bootstrap_ci(naive, "err", "mean", B=3000)
        self.assertGreater(c["ci_hi"] - c["ci_lo"], 1.5 * (n["ci_hi"] - n["ci_lo"]))


class TestWilcoxon(unittest.TestCase):
    def test_hand_computed_exact_p(self):
        # 8 vessels, 2 gaps each, gap differences (A-B) = d-1 and d+1 -> vessel mean = d = 1..8 (all positive)
        # exact two-sided p = 2 / 2^8 = 0.0078125. This also proves we test PER-VESSEL means.
        vals_b, vals_a, vessels = [], [], []
        for v, d in enumerate(range(1, 9)):
            for delta in (d - 1, d + 1):
                vals_b.append(0.0); vals_a.append(float(delta)); vessels.append(v)
        a, b = make_pg(vals_a, vessels), make_pg(vals_b, vessels)
        r = st.wilcoxon_by_vessel(a, b, "err")
        self.assertEqual(r["n_vessels"], 8)
        self.assertAlmostEqual(r["p_wilcoxon"], 2 / 256, places=9)

    def test_identical_models(self):
        b = make_pg([1.0, 2.0, 3.0], ["x", "y", "z"])
        self.assertEqual(st.wilcoxon_by_vessel(b, b.copy(), "err")["p_wilcoxon"], 1.0)


class TestTables(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(11)
        base = rng.gamma(2.0, 100.0, size=120)
        v = [i // 2 for i in range(120)]
        self.pg = {"base": make_pg(base, v), "good": make_pg(base - 40, v), "same": make_pg(base, v)}

    def test_holm_only_for_prereg_rows(self):
        comps = [
            {"a": "good", "b": "base", "col": "err", "stat": "mean", "family": "prereg"},
            {"a": "same", "b": "base", "col": "err", "stat": "mean", "family": "prereg"},
            {"a": "good", "b": "same", "col": "err", "stat": "mean", "family": "exploratory"},
        ]
        t = st.compare_table(self.pg, comps, B=500)
        self.assertTrue(t.loc[t.family == "prereg", "p_holm"].notna().all())
        self.assertTrue(t.loc[t.family == "exploratory", "p_holm"].isna().all())
        p = t.loc[t.family == "prereg", "p_boot"].values
        self.assertTrue(np.allclose(t.loc[t.family == "prereg", "p_holm"].values, st.holm_adjust(p)))

    def test_ci_table_shape(self):
        t = st.ci_table(self.pg, "err", "median", B=300)
        self.assertEqual(len(t), 3)                      # one row per model
        self.assertTrue((t["ci_hi"] >= t["ci_lo"]).all())  # interval is the right way round
        self.assertTrue((t["n_gaps"] == 120).all())


def run_all():
    """Run every test above and print a clear verdict."""
    suite = unittest.defaultTestLoader.loadTestsFromModule(__import__(__name__, fromlist=["x"]))
    result = unittest.TextTestRunner(verbosity=1).run(suite)
    print("ALL TESTS PASSED" if result.wasSuccessful() else "SOME TESTS FAILED")
    return result.wasSuccessful()
