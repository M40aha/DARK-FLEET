"""Unit tests for quantile_metrics.py. Expected values are worked out BY HAND (see comments)."""
import unittest

import numpy as np
import pandas as pd

import evaluate as ev
import quantile_metrics as qm
from test_evaluate import make_splits, make_labels, make_pred


def make_q(splits):
    """A fake quantile file on the tiny test data (same for every gap and seed).
    q05=20, q10=25, q50=30, q90=50, q95=55 hours. True durations g1..g6 = 10,20,30,40,50,60 h."""
    p = make_pred(splits).copy()
    p["q05_h"], p["q10_h"], p["q50_h"], p["q90_h"], p["q95_h"] = 20.0, 25.0, 30.0, 50.0, 55.0
    return p


class TestByHand(unittest.TestCase):
    def setUp(self):
        self.splits, self.labels = make_splits(), make_labels()
        self.p = make_q(self.splits)
        self.g = ev.seed_average(qm.quantile_per_gap_seed(self.p, self.labels), qm.quantile_cols(self.p))

    def test_pinball_05(self):
        # tau .05, q=20. y=10: .95*10=9.5 ; y=20: 0 ; y=30: .05*10=.5 ; 40: 1 ; 50: 1.5 ; 60: 2 -> 14.5
        self.assertAlmostEqual(self.g["pin_05"].mean(), 14.5 / 6, places=9)

    def test_pinball_10(self):
        # tau .1, q=25. y=10: .9*15=13.5 ; 20: .9*5=4.5 ; 30: .1*5=.5 ; 40: 1.5 ; 50: 2.5 ; 60: 3.5 -> 26
        self.assertAlmostEqual(self.g["pin_10"].mean(), 26 / 6, places=9)

    def test_pinball_50(self):
        # tau .5, q=30 -> .5 * |y-30| = 10,5,0,5,10,15 -> 45
        self.assertAlmostEqual(self.g["pin_50"].mean(), 45 / 6, places=9)

    def test_pinball_90(self):
        # tau .9, q=50. y=10: .1*40=4 ; 20: 3 ; 30: 2 ; 40: 1 ; 50: 0 ; 60: .9*10=9 -> 19
        self.assertAlmostEqual(self.g["pin_90"].mean(), 19 / 6, places=9)

    def test_pinball_95(self):
        # tau .95, q=55. y=10: .05*45=2.25 ; 20: 1.75 ; 30: 1.25 ; 40: .75 ; 50: .25 ; 60: .95*5=4.75 -> 11
        self.assertAlmostEqual(self.g["pin_95"].mean(), 11 / 6, places=9)

    def test_pinball_mean_over_levels(self):
        # (14.5 + 26 + 45 + 19 + 11) / 6 gaps / 5 levels = 3.85
        self.assertAlmostEqual(self.g["pin_mean"].mean(), 3.85, places=9)

    def test_share_below(self):
        # truth at or below the quantile counts (y <= q): q05=20 -> g1,g2 ; q10=25 -> g1,g2 ; q50=30 -> g1..g3
        # q90=50 -> g1..g5 ; q95=55 -> g1..g5
        for lvl, k in (("05", 2), ("10", 2), ("50", 3), ("90", 5), ("95", 5)):
            self.assertAlmostEqual(self.g[f"below_{lvl}"].mean(), k / 6, places=9)

    def test_two_sides_of_the_pinball_at_tau_90(self):
        # one gap, y = 10 h, tau .9.
        # q = 4 : truth is ABOVE the prediction -> .9 * (10-4) = 5.4
        # q = 14: truth is BELOW the prediction -> .1 * (14-10) = 0.4
        one = self.p[self.p.gap_id == "g1"].copy()
        one["q90_h"] = 4.0
        self.assertAlmostEqual(qm.quantile_per_gap_seed(one, self.labels)["pin_90"].mean(), 5.4, places=9)
        one["q90_h"] = 14.0
        self.assertAlmostEqual(qm.quantile_per_gap_seed(one, self.labels)["pin_90"].mean(), 0.4, places=9)

    def test_seeds_are_averaged(self):
        # g1: seed 0 has q50=30 (loss 10), seed 1 has q50=10 (loss 0) -> 5 for that gap. Others unchanged
        p = self.p.copy()
        p.loc[(p.gap_id == "g1") & (p.seed == 1), "q50_h"] = 10.0
        g = ev.seed_average(qm.quantile_per_gap_seed(p, self.labels), qm.quantile_cols(p)).set_index("gap_id")
        self.assertAlmostEqual(g.loc["g1", "pin_50"], 5.0)
        self.assertAlmostEqual(g["pin_50"].mean(), 40 / 6, places=9)       # 5+5+0+5+10+15 = 40

    def test_column_order_does_not_matter(self):
        shuffled = self.p[["gap_id", "model", "fold", "seed", "q95_h", "q05_h", "q50_h", "q10_h", "q90_h"]]
        self.assertEqual(list(qm.quantile_columns(shuffled).values()), [0.05, 0.1, 0.5, 0.9, 0.95])

class TestChecks(unittest.TestCase):
    def setUp(self):
        self.splits = make_splits()
        self.good = make_q(self.splits)

    def _p(self, df):
        return " | ".join(qm.check_quantile_predictions(df, self.splits))

    def test_good_file_passes(self):
        self.assertEqual(qm.check_quantile_predictions(self.good, self.splits), [])

    def test_file_with_only_quantile_columns_passes(self):
        # the real M3 file has no where_* / when_* columns at all
        p = self.good.drop(columns=[c for c in self.good.columns if c.startswith(("where_", "when_"))])
        self.assertEqual(qm.check_quantile_predictions(p, self.splits), [])

    def test_crossing_rejected(self):
        p = self.good.copy(); p.loc[0, "q50_h"] = 60.0                  # q50 above q90 (50)
        self.assertIn("quantiles cross", self._p(p))

    def test_equal_neighbours_are_allowed(self):
        p = self.good.copy(); p["q10_h"] = p["q05_h"]                   # equal is fine, only going DOWN is wrong
        self.assertEqual(qm.check_quantile_predictions(p, self.splits), [])

    def test_nan_rejected(self):
        p = self.good.copy(); p.loc[0, "q50_h"] = np.nan
        self.assertIn("NaN", self._p(p))

    def test_negative_rejected(self):
        p = self.good.copy(); p.loc[0, "q05_h"] = -1.0
        self.assertIn("negative", self._p(p))

    def test_infinite_rejected(self):
        p = self.good.copy(); p.loc[0, "q95_h"] = np.inf
        self.assertIn("infinite", self._p(p))

    def test_no_quantile_columns_rejected(self):
        p = self.good.drop(columns=["q05_h", "q10_h", "q50_h", "q90_h", "q95_h"])
        self.assertIn("need at least 2", self._p(p))

    def test_2025_row_rejected(self):
        extra = self.good.iloc[[0]].copy(); extra["gap_id"] = "t1"; extra["seed"] = 0
        self.assertIn("temporal-test", self._p(pd.concat([self.good, extra], ignore_index=True)))

    def test_missing_row_rejected(self):
        self.assertIn("missing", self._p(self.good.iloc[1:]))


class TestSummary(unittest.TestCase):
    def test_summary_on_tiny_data(self):
        splits, labels = make_splits(), make_labels()
        s = qm.quantile_summary(make_q(splits), labels, B=300)
        self.assertEqual(len(s), 6)                                      # 5 levels + the 'mean' row
        self.assertEqual(list(s["level"]), [0.05, 0.1, 0.5, 0.9, 0.95, "mean"])
        self.assertAlmostEqual(s.loc[s.level == 0.5, "pinball_h"].iloc[0], 7.5, places=9)
        self.assertAlmostEqual(s.loc[s.level == 0.9, "share_below"].iloc[0], 5 / 6, places=9)
        self.assertAlmostEqual(s.loc[s.level == "mean", "pinball_h"].iloc[0], 3.85, places=9)
        self.assertEqual(int(s["n_gaps"].iloc[0]), 6); self.assertEqual(int(s["n_vessels"].iloc[0]), 5)
        self.assertTrue((s["pin_ci_hi"] >= s["pin_ci_lo"]).all())


def run_all():
    """Run every test above and print a clear verdict."""
    suite = unittest.defaultTestLoader.loadTestsFromModule(__import__(__name__, fromlist=["x"]))
    result = unittest.TextTestRunner(verbosity=1).run(suite)
    print("ALL TESTS PASSED" if result.wasSuccessful() else "SOME TESTS FAILED")
    return result.wasSuccessful()


class TestBaseline(unittest.TestCase):
    def test_baseline_uses_only_the_other_folds(self):
        # 4 gaps, one seed, 2 folds. fold 0 = a1,a2 (10 h, 20 h) ; fold 1 = b1,b2 (30 h, 50 h)
        splits = pd.DataFrame({"gap_id": ["a1", "a2", "b1", "b2"], "ssvid": ["v1", "v2", "v3", "v4"],
                               "seed": 0, "cv_fold": [0, 0, 1, 1], "is_temporal_test": False,
                               "test_vessel_seen": np.nan, "coast": "red_sea"})
        labels = pd.DataFrame({"gap_id": ["a1", "a2", "b1", "b2"], "ssvid": ["v1", "v2", "v3", "v4"],
                               "duration_h": [10, 20, 30, 50]})
        b = qm.global_quantile_predictions(labels, splits).set_index("gap_id")
        # fold 0 is predicted from fold 1 = [30, 50]: q05 = 30+.05*20 = 31 ; q10 = 32 ; q50 = 40 ; q90 = 48 ; q95 = 49
        for col, want in (("q05_h", 31), ("q10_h", 32), ("q50_h", 40), ("q90_h", 48), ("q95_h", 49)):
            self.assertAlmostEqual(b.loc["a1", col], want)
            self.assertAlmostEqual(b.loc["a2", col], want)
        # fold 1 is predicted from fold 0 = [10, 20]: q05 = 10.5 ; q10 = 11 ; q50 = 15 ; q90 = 19 ; q95 = 19.5
        for col, want in (("q05_h", 10.5), ("q10_h", 11), ("q50_h", 15), ("q90_h", 19), ("q95_h", 19.5)):
            self.assertAlmostEqual(b.loc["b1", col], want)
        self.assertEqual(list(qm.quantile_columns(b.reset_index()).values()), [0.05, 0.1, 0.5, 0.9, 0.95])
