"""Unit tests for evaluate.py. Every expected value is worked out BY HAND"""
import math
import unittest

import numpy as np
import pandas as pd

import evaluate as ev

R = ev.EARTH_RADIUS_KM
UNIT = R * math.pi / 180.0  # km in one degree of arc: arc length = radius * angle

# ---- tiny made-up data ----
# 6 CV gaps g1..g6 (g1 and g2 belong to the same vessel v1), 2 seeds, 3 folds,
# plus 2 gaps of the 2025 test (t1, t2).
def make_splits():
    rows = []
    f0 = {"g1": 0, "g2": 0, "g3": 1, "g4": 1, "g5": 2, "g6": 2}   # folds for seed 0
    f1 = {"g1": 1, "g2": 1, "g3": 2, "g4": 2, "g5": 0, "g6": 0}   # folds for seed 1
    ves = {"g1": "v1", "g2": "v1", "g3": "v2", "g4": "v3", "g5": "v4", "g6": "v5"}
    for seed, f in ((0, f0), (1, f1)):
        for g, fold in f.items():
            rows.append(dict(gap_id=g, ssvid=ves[g], seed=seed, cv_fold=fold,
                             is_temporal_test=False, test_vessel_seen=np.nan))
    for g, v in (("t1", "v9"), ("t2", "v10")):
        rows.append(dict(gap_id=g, ssvid=v, seed=-1, cv_fold=-1,
                         is_temporal_test=True, test_vessel_seen=False))
    return pd.DataFrame(rows)


def make_labels():
    # true reappearance is always (10, 40); true gap lengths are 10,20,...,60 hours
    g = ["g1", "g2", "g3", "g4", "g5", "g6"]
    return pd.DataFrame({
        "gap_id": g, "ssvid": ["v1", "v1", "v2", "v3", "v4", "v5"],
        "off_lat": [20.0, 21.0, 22.0, 23.0, 24.0, 25.0], "off_lon": [38.0] * 6,
        "on_lat": [10.0] * 6, "on_lon": [40.0] * 6,
        "duration_h": [10.0, 20.0, 30.0, 40.0, 50.0, 60.0],
    })


def make_pred(splits, lat_offsets=None, when=None, model="m"):
    """Fake predictions: WHERE = truth + a latitude offset (degrees); WHEN = given values."""
    cv = ev.cv_splits(splits)
    lab = make_labels().set_index("gap_id")
    p = ev._blank_pred(cv, model)
    p["where_lat"] = [lab.loc[g, "on_lat"] + (lat_offsets or {}).get((g, s), 0.3)
                      for g, s in zip(p.gap_id, p.seed)]
    p["where_lon"] = 40.0
    p["when_h"] = [(when or {}).get(g, 12.0) for g in p.gap_id]
    return p

class TestHaversine(unittest.TestCase):
    """Distances we can compute in our head."""
    def test_zero(self):  # same point -> 0 km
        self.assertAlmostEqual(float(ev.haversine_km(10, 40, 10, 40)), 0.0, places=9)

    def test_one_degree_latitude(self):  # 1 degree north = radius * 1 degree
        self.assertAlmostEqual(float(ev.haversine_km(10, 40, 11, 40)), UNIT, places=6)

    def test_one_degree_longitude_on_equator(self):  # same on the equator
        self.assertAlmostEqual(float(ev.haversine_km(0, 10, 0, 11)), UNIT, places=6)

    def test_quarter_circle(self):  # equator to north pole = a quarter of half a circle
        self.assertAlmostEqual(float(ev.haversine_km(0, 0, 90, 0)), math.pi * R / 2, places=6)

    def test_antipodal(self):  # opposite sides of the Earth = pi * radius
        self.assertAlmostEqual(float(ev.haversine_km(0, 0, 0, 180)), math.pi * R, places=6)

    def test_dateline_wrap(self):  # 179E to 179W is only 2 degrees apart
        self.assertAlmostEqual(float(ev.haversine_km(0, 179, 0, -179)), 2 * UNIT, places=6)

    def test_symmetric(self):  # A->B equals B->A
        a = float(ev.haversine_km(15, 40, 22, 38)); b = float(ev.haversine_km(22, 38, 15, 40))
        self.assertAlmostEqual(a, b, places=9)


class TestSummaries(unittest.TestCase):
    def test_where_summary(self):
        # errors 10,40,60,100,200 km: median 60, mean 82, <=50km: 2 of 5 = 40%, <=100km: 4 of 5 = 80%
        s = ev.summarize_where([10, 40, 60, 100, 200])
        self.assertAlmostEqual(s["median_km"], 60.0)
        self.assertAlmostEqual(s["mean_km"], 82.0)
        self.assertAlmostEqual(s["pct_le_50km"], 40.0)
        self.assertAlmostEqual(s["pct_le_100km"], 80.0)

    def test_when_summary(self):
        # predicted 10,20,30 vs true 12,15,30 -> errors 2,5,0 -> MAE 7/3, median 2
        # log errors: ln(12/10)=0.1823216, ln(20/15)=0.2876821, 0 -> mean 0.1566679
        a = [2, 5, 0]
        l = [abs(math.log(10) - math.log(12)), abs(math.log(20) - math.log(15)), 0.0]
        s = ev.summarize_when(a, l)
        self.assertAlmostEqual(s["mae_h"], 7 / 3, places=9)
        self.assertAlmostEqual(s["medae_h"], 2.0)
        self.assertAlmostEqual(s["mae_log"], 0.1566679, places=6)


class TestSeedAveraging(unittest.TestCase):
    def test_average_then_summarise(self):
        # gap A errors 10 and 20 -> 15; gap B 30 and 30 -> 30; then median and mean of [15,30] = 22.5
        e = pd.DataFrame({"gap_id": ["A", "A", "B", "B"], "ssvid": ["x", "x", "y", "y"],
                          "seed": [0, 1, 0, 1], "err_km": [10.0, 20.0, 30.0, 30.0]})
        pg = ev.seed_average(e, ["err_km"])
        self.assertEqual(len(pg), 2)
        s = ev.summarize_where(pg["err_km"])
        self.assertAlmostEqual(s["median_km"], 22.5)
        self.assertAlmostEqual(s["mean_km"], 22.5)

    def test_across_seed_sd(self):
        # seed 0 errors [10,30] -> median 20; seed 1 errors [20,30] -> median 25; SD of [20,25] = 5/sqrt(2)
        e = pd.DataFrame({"gap_id": ["A", "B", "A", "B"], "ssvid": ["x", "y", "x", "y"],
                          "seed": [0, 0, 1, 1], "err_km": [10.0, 30.0, 20.0, 30.0]})
        t = ev._per_seed_table(e, ["err_km"], ev.summarize_where)
        self.assertAlmostEqual(t["median_km"].std(ddof=1), 5 / math.sqrt(2), places=9)

class TestPipeline(unittest.TestCase):
    """The whole scoring chain on the tiny data."""
    def setUp(self):
        self.splits, self.labels = make_splits(), make_labels()

    def test_where_end_to_end(self):
        # offsets in degrees, same in both seeds: g1,g2 = 0.3 ; g3,g4 = 0.8 ; g5,g6 = 1.5
        off = {}
        for s in (0, 1):
            for g, d in zip(["g1", "g2", "g3", "g4", "g5", "g6"], [0.3, 0.3, 0.8, 0.8, 1.5, 1.5]):
                off[(g, s)] = d
        p = make_pred(self.splits, lat_offsets=off)
        r = ev.evaluate_where(p, self.splits, self.labels)
        # sorted offsets: median = 0.8 deg ; mean = 5.2/6 deg ; 0.3 deg = 33 km (<=50) ; 0.8 deg = 89 km (<=100)
        self.assertAlmostEqual(r["summary"]["median_km"], 0.8 * UNIT, places=6)
        self.assertAlmostEqual(r["summary"]["mean_km"], 5.2 / 6 * UNIT, places=6)
        self.assertAlmostEqual(r["summary"]["pct_le_50km"], 100 / 3, places=6)
        self.assertAlmostEqual(r["summary"]["pct_le_100km"], 200 / 3, places=6)
        self.assertEqual(r["n_gaps"], 6)
        self.assertEqual(r["n_vessels"], 5)   # g1 and g2 share vessel v1
        self.assertAlmostEqual(r["seed_sd"]["median_km"], 0.0, places=9)  # seeds identical -> no variation

    def test_where_seed_average_in_pipeline(self):
        # g1: 0.3 deg in seed 0 and 0.9 deg in seed 1 -> must be averaged to 0.6 deg
        off = {(g, s): 0.3 for g in ["g1", "g2", "g3", "g4", "g5", "g6"] for s in (0, 1)}
        off[("g1", 1)] = 0.9
        r = ev.evaluate_where(make_pred(self.splits, lat_offsets=off), self.splits, self.labels)
        g1 = r["per_gap"].set_index("gap_id").loc["g1", "err_km"]
        self.assertAlmostEqual(g1, 0.6 * UNIT, places=6)

    def test_when_end_to_end(self):
        # true 10..60 ; predicted 12,15,30,44,40,60 -> errors 2,5,0,4,10,0
        # MAE = 21/6 = 3.5 ; median = (2+4)/2 = 3 ; log errors add up to 0.7884575 -> /6 = 0.1314096
        w = dict(zip(["g1", "g2", "g3", "g4", "g5", "g6"], [12, 15, 30, 44, 40, 60]))
        r = ev.evaluate_when(make_pred(self.splits, when=w), self.splits, self.labels)
        self.assertAlmostEqual(r["summary"]["mae_h"], 3.5, places=9)
        self.assertAlmostEqual(r["summary"]["medae_h"], 3.0, places=9)
        self.assertAlmostEqual(r["summary"]["mae_log"], 0.1314096, places=6)

class TestValidation(unittest.TestCase):
    """Broken files must be caught; a good file must pass."""
    def setUp(self):
        self.splits = make_splits()
        self.good = make_pred(self.splits)

    def _problems(self, p, metric="where"):
        return " | ".join(ev.check_predictions(p, self.splits, metric))

    def test_good_file_passes(self):
        self.assertEqual(ev.check_predictions(self.good, self.splits, "where"), [])
        self.assertEqual(ev.check_predictions(self.good, self.splits, "when"), [])

    def test_missing_gap_rejected(self):  # delete one row
        self.assertIn("missing", self._problems(self.good.iloc[1:].copy()))

    def test_2025_row_rejected(self):  # a 2025 test gap sneaks into a CV file
        extra = self.good.iloc[[0]].copy(); extra["gap_id"] = "t1"; extra["seed"] = 0
        self.assertIn("temporal-test", self._problems(pd.concat([self.good, extra], ignore_index=True)))

    def test_unknown_gap_rejected(self):  # a gap that does not exist in splits.csv
        extra = self.good.iloc[[0]].copy(); extra["gap_id"] = "zzz"
        self.assertIn("not in splits.csv", self._problems(pd.concat([self.good, extra], ignore_index=True)))

    def test_duplicate_rejected(self):  # same (gap, seed) twice
        self.assertIn("duplicate", self._problems(pd.concat([self.good, self.good.iloc[[0]]], ignore_index=True)))

    def test_wrong_fold_rejected(self):
        p = self.good.copy(); p.loc[0, "fold"] = 99
        self.assertIn("fold mismatch", self._problems(p))

    def test_nan_rejected(self):
        p = self.good.copy(); p.loc[0, "where_lat"] = np.nan
        self.assertIn("NaN", self._problems(p))

    def test_nan_in_unneeded_column_ok(self):  # a WHERE score does not need when_h
        p = self.good.copy(); p["when_h"] = np.nan
        self.assertEqual(ev.check_predictions(p, self.splits, "where"), [])

    def test_lat_out_of_range_rejected(self):
        p = self.good.copy(); p.loc[0, "where_lat"] = 95.0
        self.assertIn("out of range", self._problems(p))

    def test_nonpositive_when_rejected(self):
        p = self.good.copy(); p.loc[0, "when_h"] = 0.0
        self.assertIn("> 0", self._problems(p, "when"))

    def test_missing_column_rejected(self):
        self.assertIn("missing columns", self._problems(self.good.drop(columns=["when_lo80"])))

    def test_whole_number_hours_accepted(self):  # ints are valid numbers
        p = self.good.copy(); p["when_h"] = 12
        self.assertEqual(ev.check_predictions(p, self.splits, "when"), [])

    def test_text_in_number_column_rejected(self):
        p = self.good.copy(); p["when_h"] = "abc"
        self.assertIn("must be numeric", self._problems(p, "when"))

    def test_validate_raises(self):
        with self.assertRaises(ev.ValidationError):
            ev.validate_predictions(self.good.iloc[1:], self.splits, "where")

    def test_splits_grouping_check(self):  # one vessel split over two folds must be caught
        bad = self.splits.copy()
        bad.loc[(bad.gap_id == "g2") & (bad.seed == 0), "cv_fold"] = 2
        with self.assertRaises(ev.ValidationError):
            ev.validate_splits(bad)
        self.assertEqual(ev.validate_splits(self.splits)["n_cv_gaps"], 6)

class TestBaselines(unittest.TestCase):
    def setUp(self):
        self.splits, self.labels = make_splits(), make_labels()

    def test_naive_where_is_start_position(self):
        b = ev.naive_where_predictions(self.labels, self.splits)
        self.assertEqual(ev.check_predictions(b, self.splits, "where"), [])
        r = ev.evaluate_where(b, self.splits, self.labels)
        d = ev.haversine_km(20, 38, 10, 40)   # g1: start (20,38), true end (10,40)
        self.assertAlmostEqual(r["per_gap"].set_index("gap_id").loc["g1", "err_km"], float(d), places=9)

    def test_global_median_hand_computed(self):
        # durations g1..g6 = 10,20,30,40,50,60. Median of the OTHER folds (same seed):
        # seed 0: fold0 (g1,g2) -> median of g3..g6 = 45 ; fold1 (g3,g4) -> median of g1,g2,g5,g6 = 35 ; fold2 (g5,g6) -> 25
        # seed 1: fold1 (g1,g2) -> 45 ; fold2 (g3,g4) -> 35 ; fold0 (g5,g6) -> 25
        b = ev.global_median_when_predictions(self.labels, self.splits).set_index(["gap_id", "seed"])["when_h"]
        exp = {("g1", 0): 45, ("g2", 0): 45, ("g3", 0): 35, ("g4", 0): 35, ("g5", 0): 25, ("g6", 0): 25,
               ("g1", 1): 45, ("g2", 1): 45, ("g3", 1): 35, ("g4", 1): 35, ("g5", 1): 25, ("g6", 1): 25}
        for k, v in exp.items():
            self.assertAlmostEqual(b.loc[k], v, places=9)

    def test_compare_predictions(self):
        a = ev.global_median_when_predictions(self.labels, self.splits)
        self.assertTrue(ev.compare_predictions(a, a.copy(), ["when_h"])["match"])      # identical -> match
        b = a.copy(); b.loc[0, "when_h"] += 0.5                                        # change one number
        res = ev.compare_predictions(a, b, ["when_h"])
        self.assertFalse(res["match"]); self.assertEqual(res["n_mismatch"]["when_h"], 1)
        res2 = ev.compare_predictions(a, b.iloc[1:], ["when_h"])                       # drop one row
        self.assertEqual(res2["only_in_mine"], 1)


def run_all():
    """Run every test above and print a clear verdict."""
    suite = unittest.defaultTestLoader.loadTestsFromModule(__import__(__name__, fromlist=["x"]))
    result = unittest.TextTestRunner(verbosity=1).run(suite)
    print("ALL TESTS PASSED" if result.wasSuccessful() else "SOME TESTS FAILED")
    return result.wasSuccessful()
