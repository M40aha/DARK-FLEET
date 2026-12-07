"""Tests for standins.py: the stand-in models must produce files that pass every checker, never use labels of the
prediction set, and let the full pre-registered family run end to end."""
import json
import unittest

import numpy as np
import pandas as pd

import evaluate as ev
import final_eval as fe
import standins as si


def dev_world(n_train=120, n_test=40, seed=3):
    """Made-up development data: train gaps (with labels) and prediction gaps (features + hidden labels)."""
    rng = np.random.default_rng(seed)
    def block(prefix, n, v0):
        off_lat, off_lon = rng.uniform(15, 25, n), rng.uniform(36, 42, n)
        return pd.DataFrame({"gap_id": [f"{prefix}{i}" for i in range(n)],
                             "ssvid": [f"V{v0 + i // 2}" for i in range(n)],
                             "off_lat": off_lat, "off_lon": off_lon,
                             "on_lat": off_lat + rng.normal(0.2, 0.3, n), "on_lon": off_lon + rng.normal(0.1, 0.3, n),
                             "duration_h": rng.lognormal(3.3, 1.0, n)})
    return block("a", n_train, 0), block("b", n_test, 1000)


def splits_for(test):
    return pd.DataFrame({"gap_id": test["gap_id"], "ssvid": test["ssvid"], "seed": -1, "cv_fold": -1,
                         "is_temporal_test": True, "test_vessel_seen": False})


class TestStandins(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.train, cls.test = dev_world()
        cls.feat = cls.test[si.FEATURE_COLS]                     # NO labels reach the stand-ins
        cls.splits = splits_for(cls.test)
        cls.preds = si.standin_predictions(cls.train, cls.feat)

    def test_all_files_pass_every_checker(self):
        self.assertEqual(fe.check_all(self.preds, self.splits, "test"), {})

    def test_model_names_cover_the_prereg_family(self):
        need = {"where": {"xgb-displacement", "xgb-absolute", "xgb", "rf", "knn", "naive"},
                "when": {"xgb", "global_median", "group_median", "knn", "rf"},
                "uq": {"adaptive_cqr", "constant_uncond"}}
        for task, names in need.items():
            self.assertTrue(names <= set(self.preds[task]), task)

    def test_runs_without_any_label_columns(self):
        self.assertFalse({"on_lat", "on_lon", "duration_h"} & set(self.feat.columns))

    def test_hand_checks(self):
        t = self.train
        w = self.preds["where"]
        self.assertTrue(np.allclose(w["naive"]["where_lat"].to_numpy()[::3], self.feat["off_lat"].to_numpy()))
        self.assertTrue((self.preds["when"]["global_median"]["when_h"] == np.median(t["duration_h"])).all())
        self.assertTrue((w["xgb-absolute"]["where_lat"] == np.median(t["on_lat"])).all())

    def test_knn_uses_nearest_training_gap(self):
        # a prediction gap placed exactly on a training gap's disappearance point -> kNN copies its answer
        tr = self.train.iloc[:50]
        f = pd.DataFrame({"gap_id": ["x"], "ssvid": ["Vx"], "off_lat": [tr.off_lat.iloc[7]], "off_lon": [tr.off_lon.iloc[7]]})
        p = si.standin_predictions(tr, f)
        self.assertAlmostEqual(p["where"]["knn"]["where_lat"].iloc[0], tr.on_lat.iloc[7])
        self.assertAlmostEqual(p["when"]["knn"]["when_h"].iloc[0], tr.duration_h.iloc[7])

    def test_group_median_uses_the_vessel_when_seen(self):
        tr = self.train
        v = tr.ssvid.iloc[0]
        f = pd.DataFrame({"gap_id": ["x", "y"], "ssvid": [v, "NEW"], "off_lat": [20.0, 20.0], "off_lon": [38.0, 38.0]})
        p = si.standin_predictions(tr, f)["when"]["group_median"].set_index("gap_id")["when_h"]
        self.assertAlmostEqual(p.loc["x"].iloc[0], tr[tr.ssvid == v].duration_h.median())
        self.assertAlmostEqual(p.loc["y"].iloc[0], tr.duration_h.median())

    def test_uq_nesting_and_constant_vs_adaptive(self):
        for m, p in self.preds["uq"].items():
            self.assertTrue((p["where_r90_km"] >= p["where_r80_km"]).all(), m)
            self.assertTrue(((p["when_lo90"] <= p["when_lo80"]) & (p["when_hi90"] >= p["when_hi80"])).all(), m)
        self.assertEqual(self.preds["uq"]["constant_uncond"]["where_r90_km"].nunique(), 1)
        self.assertGreater(self.preds["uq"]["adaptive_cqr"]["where_r90_km"].nunique(), 1)

    def test_deterministic(self):
        again = si.standin_predictions(self.train, self.feat)
        pd.testing.assert_frame_equal(again["where"]["knn"], self.preds["where"]["knn"])

    def test_missing_columns_refused(self):
        with self.assertRaises(ev.ValidationError):
            si.standin_predictions(self.train.drop(columns=["duration_h"]), self.feat)
        with self.assertRaises(ev.ValidationError):
            si.standin_predictions(self.train, self.feat.drop(columns=["off_lon"]))


class TestFullRehearsal(unittest.TestCase):
    def test_end_to_end_with_all_and_subgroups(self):
        train, test = dev_world(seed=5)
        splits = splits_for(test)
        preds = si.standin_predictions(train, test[si.FEATURE_COLS])
        labels = test[["gap_id", "ssvid", "on_lat", "on_lon", "duration_h"]]
        self.assertEqual(ev.check_test_labels(labels, splits), [])
        payload, pg = fe.score_all(preds, splits, labels, "test", B=150)
        self.assertEqual(payload["holm_family_size"], 10)
        self.assertEqual(fe.release_problems(payload), [])
        json.dumps(payload)
        half = set(test.gap_id.iloc[:20])
        p2, _ = fe.score_all(preds, splits, labels, "test", B=150, ids=half)
        self.assertEqual(p2["where"]["naive"]["n_gaps"], 20)


if __name__ == "__main__":
    unittest.main()
