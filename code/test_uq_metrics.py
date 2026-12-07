"""Unit tests for uq_metrics.py. Expected values are worked out BY HAND (see comments)."""
import math
import unittest

import numpy as np
import pandas as pd

import evaluate as ev
import uq_metrics as uq
from test_evaluate import make_splits, make_labels, make_pred

def make_uq(splits):
    """A fake M4 file on the tiny test data. Every prediction is 0.3 degrees (= 33.36 km) from the truth.
    80% region: radius 30 km (too small, misses). 90% region: radius 40 km (hits).
    True durations are g1..g6 = 10,20,30,40,50,60 h.
    80% interval [15, 45] ; 90% interval [10, 55]."""
    p = make_pred(splits)                                  # WHERE = truth + 0.3 deg ; seeds 0 and 1
    p["where_r80_km"], p["where_r90_km"] = 30.0, 40.0
    p["when_lo80"], p["when_hi80"] = 15.0, 45.0
    p["when_lo90"], p["when_hi90"] = 10.0, 55.0
    return p


class TestByHand(unittest.TestCase):
    def setUp(self):
        self.splits, self.labels = make_splits(), make_labels()
        self.p = make_uq(self.splits)
        self.rows = uq.uq_per_gap_seed(self.p, self.labels)
        self.g = ev.seed_average(self.rows, uq.UQ_COLS)

    def test_where_coverage(self):
        # distance 0.3 deg = 33.36 km: outside the 30 km circle, inside the 40 km circle
        self.assertAlmostEqual(self.g["cov_where_80"].mean(), 0.0)
        self.assertAlmostEqual(self.g["cov_where_90"].mean(), 1.0)

    def test_circle_area(self):
        self.assertAlmostEqual(self.g["area_disk_80"].iloc[0], math.pi * 30 ** 2, places=6)
        self.assertAlmostEqual(self.g["area_disk_90"].iloc[0], math.pi * 40 ** 2, places=6)

    def test_edge_counts_as_inside(self):
        p = self.p.copy()
        d = float(ev.haversine_km(10.3, 40.0, 10.0, 40.0))
        p["where_r80_km"] = d                              # radius exactly equal to the distance
        p["where_r90_km"] = d + 1
        self.assertAlmostEqual(uq.uq_per_gap_seed(p, self.labels)["cov_where_80"].mean(), 1.0)

    def test_when_coverage_80(self):
        # [15,45]: g2 (20), g3 (30), g4 (40) inside ; g1 (10), g5 (50), g6 (60) outside -> 3 of 6
        self.assertAlmostEqual(self.g["cov_when_80"].mean(), 0.5)

    def test_when_coverage_90(self):
        # [10,55]: g1 (10, on the edge) .. g5 (50) inside ; g6 (60) outside -> 5 of 6
        self.assertAlmostEqual(self.g["cov_when_90"].mean(), 5 / 6)

    def test_widths(self):
        self.assertAlmostEqual(self.g["width_80"].iloc[0], 30.0)
        self.assertAlmostEqual(self.g["width_90"].iloc[0], 45.0)

    def test_interval_score_80(self):
        # alpha 0.2 -> factor 10. g1: 30 + 10*(15-10) = 80 ; g2,g3,g4: 30 ; g5: 30 + 10*(50-45) = 80 ; g6: 30 + 10*15 = 180
        self.assertAlmostEqual(self.g["iscore_80"].mean(), 430 / 6, places=9)

    def test_interval_score_90(self):
        # alpha 0.1 -> factor 20. only g6 is outside: 45 + 20*5 = 145 ; the other five: 45
        self.assertAlmostEqual(self.g["iscore_90"].mean(), 370 / 6, places=9)

    def test_seeds_are_averaged(self):
        # g1 is a hit in seed 1 (radius 40) and a miss in seed 0 (radius 30) -> 0.5 for that gap ; all others 0
        p = self.p.copy()
        p.loc[(p.gap_id == "g1") & (p.seed == 1), "where_r80_km"] = 40.0
        g = ev.seed_average(uq.uq_per_gap_seed(p, self.labels), uq.UQ_COLS).set_index("gap_id")
        self.assertAlmostEqual(g.loc["g1", "cov_where_80"], 0.5)
        self.assertAlmostEqual(g["cov_where_80"].mean(), 0.5 / 6, places=9)

class TestChecks(unittest.TestCase):
    def setUp(self):
        self.splits = make_splits()
        self.good = make_uq(self.splits)

    def _p(self, df):
        return " | ".join(uq.check_uq_predictions(df, self.splits))

    def test_good_file_passes(self):
        self.assertEqual(uq.check_uq_predictions(self.good, self.splits), [])

    def test_r90_below_r80_rejected(self):
        p = self.good.copy(); p.loc[0, "where_r90_km"] = 10.0
        self.assertIn("90% radius smaller", self._p(p))

    def test_negative_radius_rejected(self):
        p = self.good.copy(); p.loc[0, "where_r80_km"] = -1.0
        self.assertIn("negative", self._p(p))

    def test_infinite_radius_rejected(self):
        p = self.good.copy(); p.loc[0, "where_r90_km"] = np.inf
        self.assertIn("infinite", self._p(p))

    def test_nan_radius_rejected(self):
        p = self.good.copy(); p.loc[0, "where_r80_km"] = np.nan
        self.assertIn("NaN", self._p(p))

    def test_interval_not_nested_rejected(self):
        p = self.good.copy(); p.loc[0, "when_lo90"] = 20.0       # 90% lower bound above the 80% one (15)
        self.assertIn("does not contain", self._p(p))

    def test_upside_down_interval_rejected(self):
        p = self.good.copy(); p.loc[0, "when_lo80"] = 50.0       # lower bound above upper bound (45)
        self.assertIn("lower bound above upper", self._p(p))

    def test_2025_row_rejected(self):
        extra = self.good.iloc[[0]].copy(); extra["gap_id"] = "t1"; extra["seed"] = 0
        self.assertIn("temporal-test", self._p(pd.concat([self.good, extra], ignore_index=True)))

    def test_missing_row_rejected(self):
        self.assertIn("missing", self._p(self.good.iloc[1:]))


class TestSummary(unittest.TestCase):
    def test_summary_on_tiny_data(self):
        splits, labels = make_splits(), make_labels()
        s = uq.uq_summary(make_uq(splits), labels, B=300).set_index(["task", "nominal"])
        w80, w90 = s.loc[("WHERE", 0.8)], s.loc[("WHERE", 0.9)]
        self.assertAlmostEqual(w80["coverage"], 0.0); self.assertFalse(w80["within_5pts"])     # far below 0.80
        self.assertAlmostEqual(w90["coverage"], 1.0); self.assertFalse(w90["within_5pts"])     # far above 0.90
        e80 = s.loc[("WHEN", 0.8)]
        self.assertAlmostEqual(e80["coverage"], 0.5)
        self.assertAlmostEqual(e80["median_width_h"], 30.0)
        self.assertAlmostEqual(e80["mean_interval_score"], 430 / 6, places=9)
        self.assertEqual(int(e80["n_gaps"]), 6); self.assertEqual(int(e80["n_vessels"]), 5)
        self.assertTrue((s["cov_ci_hi"] >= s["cov_ci_lo"]).all())


def run_all():
    """Run every test above and print a clear verdict."""
    suite = unittest.defaultTestLoader.loadTestsFromModule(__import__(__name__, fromlist=["x"]))
    result = unittest.TextTestRunner(verbosity=1).run(suite)
    print("ALL TESTS PASSED" if result.wasSuccessful() else "SOME TESTS FAILED")
    return result.wasSuccessful()
