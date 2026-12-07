"""Tests for the split='test' support (evaluate v0.1.2, bucket/uq/quantile checkers, final_eval).
All data is made up; expected values are worked out by hand in the comments."""
import json
import math
import unittest

import numpy as np
import pandas as pd

import bucket_metrics as bm
import evaluate as ev
import final_eval as fe
import quantile_metrics as qm
import uq_metrics as uq
from test_evaluate import make_splits, make_labels, UNIT

SEEDS = (0, 1, 2)


def make_test_labels():
    """True answers of the two made-up test gaps t1, t2 (vessels v9, v10)."""
    return pd.DataFrame({"gap_id": ["t1", "t2"], "ssvid": ["v9", "v10"], "on_lat": [10.0, 10.0],
                         "on_lon": [40.0, 40.0], "duration_h": [20.0, 60.0]})


def make_test_pred(model="m", gaps=("t1", "t2"), seeds=SEEDS):
    """A fake team-format test file: WHERE = truth + 0.3 deg latitude, WHEN = 30 h, plus uncertainty columns."""
    p = ev._test_blank(gaps, seeds, model)
    p["where_lat"], p["where_lon"] = 10.3, 40.0
    p["where_r80_km"], p["where_r90_km"] = 30.0, 40.0
    p["when_h"] = 30.0
    p["when_lo80"], p["when_hi80"] = 15.0, 45.0
    p["when_lo90"], p["when_hi90"] = 10.0, 55.0
    return p


def bucket_pred(**kw):
    p = make_test_pred(**kw)[["gap_id", "model", "fold", "seed"]]
    p["p_b1"], p["p_b2"], p["p_b3"], p["pred_bucket"] = 0.6, 0.175, 0.225, 1
    return p


def quant_pred(**kw):
    p = make_test_pred(**kw)[["gap_id", "model", "fold", "seed"]]
    for c, v in zip(["q05_h", "q10_h", "q50_h", "q90_h", "q95_h"], [5, 8, 30, 50, 70]):
        p[c] = float(v)
    return p


class TestKeysForTest(unittest.TestCase):
    def setUp(self):
        self.splits = make_splits()          # CV gaps g1..g6 and test gaps t1, t2

    def probs(self, p, metric="where"):
        return " | ".join(ev.check_predictions(p, self.splits, metric, "test"))

    def test_good_file_passes(self):
        self.assertEqual(ev.check_predictions(make_test_pred(), self.splits, "where", "test"), [])
        self.assertEqual(ev.check_predictions(make_test_pred(), self.splits, "when", "test"), [])

    def test_missing_test_gap_is_caught(self):
        self.assertIn("1 test gaps missing", self.probs(make_test_pred(gaps=("t1",))))

    def test_cv_gap_in_test_file_is_caught(self):
        p = pd.concat([make_test_pred(), make_test_pred(gaps=("g1",))], ignore_index=True)
        self.assertIn("CV gaps present", self.probs(p))

    def test_uneven_seeds_are_caught(self):
        p = make_test_pred()
        p = p.drop(p.index[(p["gap_id"] == "t2") & (p["seed"] == 2)])
        self.assertIn("same seeds", self.probs(p))

    def test_duplicate_rows_are_caught(self):
        p = pd.concat([make_test_pred(), make_test_pred().head(1)], ignore_index=True)
        self.assertIn("duplicate", self.probs(p))

    def test_nan_in_test_file_is_caught(self):
        p = make_test_pred()
        p.loc[0, "where_lat"] = np.nan
        self.assertIn("NaN", self.probs(p))

    def test_test_file_is_rejected_as_cv_file(self):
        self.assertTrue(ev.check_predictions(make_test_pred(), self.splits, "where", "cv"))

    def test_cv_file_is_rejected_as_test_file(self):
        from test_evaluate import make_pred
        self.assertTrue(ev.check_predictions(make_pred(self.splits), self.splits, "where", "test"))

    def test_check_keys_dispatch_and_bad_split(self):
        self.assertEqual(ev.check_keys(make_test_pred(), self.splits, "test"), [])
        with self.assertRaises(ValueError):
            ev.check_keys(make_test_pred(), self.splits, "val")


class TestOtherCheckersForTest(unittest.TestCase):
    def setUp(self):
        self.splits = make_splits()

    def test_bucket(self):
        self.assertEqual(bm.check_bucket_predictions(bucket_pred(), self.splits, "test"), [])
        self.assertTrue(bm.check_bucket_predictions(bucket_pred(), self.splits, "cv"))          # test file is not a CV file
        self.assertTrue(bm.check_bucket_predictions(bucket_pred(gaps=("t1",)), self.splits, "test"))
        bad = bucket_pred(); bad["p_b1"] = 0.9
        self.assertTrue(bm.check_bucket_predictions(bad, self.splits, "test"))

    def test_quantile(self):
        self.assertEqual(qm.check_quantile_predictions(quant_pred(), self.splits, "test"), [])
        self.assertTrue(qm.check_quantile_predictions(quant_pred(), self.splits, "cv"))
        crossed = quant_pred(); crossed["q50_h"] = 99.0
        self.assertIn("cross", " ".join(qm.check_quantile_predictions(crossed, self.splits, "test")))

    def test_uq(self):
        self.assertEqual(uq.check_uq_predictions(make_test_pred(), self.splits, "test"), [])
        self.assertTrue(uq.check_uq_predictions(make_test_pred(), self.splits, "cv"))
        bad = make_test_pred(); bad["where_r90_km"] = 10.0                       # 90% radius smaller than the 80% one
        self.assertIn("90% radius smaller", " ".join(uq.check_uq_predictions(bad, self.splits, "test")))

    def test_default_split_is_still_cv(self):
        from test_evaluate import make_pred
        cv_p = make_pred(self.splits)
        self.assertEqual(ev.check_predictions(cv_p, self.splits, "where"), [])


class TestScoringOnTest(unittest.TestCase):
    def setUp(self):
        self.splits, self.labels = make_splits(), make_test_labels()

    def test_where_by_hand(self):
        # both test predictions are 0.3 degrees of latitude from the truth -> 0.3 * UNIT km each
        r = ev.evaluate_where(make_test_pred(), self.splits, self.labels, split="test")
        self.assertAlmostEqual(r["summary"]["median_km"], 0.3 * UNIT, places=6)
        self.assertEqual(r["n_gaps"], 2)
        self.assertEqual(r["n_vessels"], 2)

    def test_when_by_hand(self):
        # truth 20 and 60, prediction 30 -> errors 10 and 30 -> MAE 20
        r = ev.evaluate_when(make_test_pred(), self.splits, self.labels, split="test")
        self.assertAlmostEqual(r["summary"]["mae_h"], 20.0)

    def test_bucket_by_hand(self):
        # true buckets: 20 h -> b1 (0), 60 h -> b2 (1); predicted b1 for both -> accuracy per bucket: b1 1.0, b2 0.0
        fr = bm.prepare(bucket_pred(), self.labels)
        res = bm.bucket_table({"m": fr}, B=200)
        ba = res[res.metric == "balanced_accuracy"]["value"].iloc[0]
        self.assertAlmostEqual(ba, 0.5)

    def test_quantile_by_hand(self):
        # q50 = 30: truth 20 -> pinball 0.5*10 = 5 ... (y<q: (tau-1)(y-q) = 0.5*10 = 5); truth 60 -> 0.5*30 = 15 ; mean 10
        rows = qm.quantile_per_gap_seed(quant_pred(), self.labels)
        g = ev.seed_average(rows, qm.quantile_cols(quant_pred()))
        self.assertAlmostEqual(g["pin_50"].mean(), 10.0)

    def test_uq_by_hand(self):
        # 0.3 deg = 33.36 km: outside the 30 km circle, inside the 40 km circle
        g = ev.seed_average(uq.uq_per_gap_seed(make_test_pred(), self.labels), uq.UQ_COLS)
        self.assertAlmostEqual(g["cov_where_80"].mean(), 0.0)
        self.assertAlmostEqual(g["cov_where_90"].mean(), 1.0)
        self.assertAlmostEqual(g["cov_when_90"].mean(), 0.5)      # [10, 55]: 20 inside, 60 outside


class TestTestBaselines(unittest.TestCase):
    def setUp(self):
        self.splits = make_splits()
        self.feat = pd.DataFrame({"gap_id": ["t1", "t2"], "off_lat": [20.0, 21.0], "off_lon": [38.0, 39.0]})
        self.train = np.array([10.0, 20.0, 30.0, 40.0, 50.0, 60.0])

    def test_naive_where(self):
        p = ev.naive_where_predictions_test(self.feat)
        self.assertEqual(ev.check_predictions(p, self.splits, "where", "test"), [])
        self.assertEqual(len(p), 6)                                                  # 2 gaps x 3 seeds
        t2 = p[p.gap_id == "t2"]
        self.assertTrue((t2["where_lat"] == 21.0).all() and (t2["where_lon"] == 39.0).all())

    def test_naive_where_needs_columns(self):
        with self.assertRaises(ev.ValidationError):
            ev.naive_where_predictions_test(self.feat.drop(columns=["off_lon"]))

    def test_global_median_when(self):
        p = ev.global_median_when_predictions_test(self.train, ["t1", "t2"])
        self.assertEqual(ev.check_predictions(p, self.splits, "when", "test"), [])
        self.assertTrue((p["when_h"] == 35.0).all())                                  # median of 10..60

    def test_global_quantiles(self):
        p = qm.global_quantile_predictions_test(self.train, ["t1", "t2"])
        self.assertEqual(qm.check_quantile_predictions(p, self.splits, "test"), [])
        self.assertAlmostEqual(p["q50_h"].iloc[0], 35.0)
        self.assertAlmostEqual(p["q05_h"].iloc[0], np.quantile(self.train, 0.05))

    def test_empty_or_nan_training_is_refused(self):
        with self.assertRaises(ev.ValidationError):
            ev.global_median_when_predictions_test([], ["t1"])
        with self.assertRaises(ev.ValidationError):
            qm.global_quantile_predictions_test([1.0, np.nan], ["t1"])


class TestSealedLabelChecks(unittest.TestCase):
    def setUp(self):
        self.splits, self.lab = make_splits(), make_test_labels()

    def test_good_labels(self):
        self.assertEqual(ev.check_test_labels(self.lab, self.splits), [])

    def test_missing_column_names_only(self):
        pr = ev.check_test_labels(self.lab.drop(columns=["duration_h"]), self.splits)
        self.assertIn("duration_h", pr[0])
        self.assertNotIn("20.0", pr[0])                                               # no values in messages

    def test_wrong_gaps(self):
        pr = ev.check_test_labels(self.lab.iloc[:1], self.splits)
        self.assertIn("1 missing", pr[0])
        extra = pd.concat([self.lab, self.lab.head(1).assign(gap_id="zz")], ignore_index=True)
        self.assertIn("1 extra", ev.check_test_labels(extra, self.splits)[0])

    def test_nan_nonpositive_duplicate_and_vessel_mismatch(self):
        self.assertTrue(ev.check_test_labels(self.lab.assign(on_lat=[np.nan, 10.0]), self.splits))
        self.assertTrue(ev.check_test_labels(self.lab.assign(duration_h=[0.0, 5.0]), self.splits))
        self.assertTrue(ev.check_test_labels(pd.concat([self.lab, self.lab.head(1)]), self.splits))
        self.assertTrue(ev.check_test_labels(self.lab.assign(ssvid=["v9", "OTHER"]), self.splits))


# ---- a bigger made-up world for the whole pipeline ----------------------------------------------
def world(n_test=30, n_cv=0, seed=7):
    """n_test test gaps (one vessel each) with made-up labels, and splits that contain them."""
    rng = np.random.default_rng(seed)
    ids = [f"t{i}" for i in range(n_test)]
    ves = [f"V{i // 2}" for i in range(n_test)]                       # two gaps per vessel
    splits = pd.concat([make_splits().query("not is_temporal_test"),
                        pd.DataFrame({"gap_id": ids, "ssvid": ves, "seed": -1, "cv_fold": -1,
                                      "is_temporal_test": True, "test_vessel_seen": False})], ignore_index=True)
    labels = pd.DataFrame({"gap_id": ids, "ssvid": ves, "on_lat": 10 + rng.normal(0, .3, n_test),
                           "on_lon": 40 + rng.normal(0, .3, n_test), "duration_h": rng.lognormal(3.3, 1.0, n_test)})
    feats = labels[["gap_id"]].assign(off_lat=labels["on_lat"] + rng.normal(0, .5, n_test),
                                      off_lon=labels["on_lon"] + rng.normal(0, .5, n_test))
    return ids, splits, labels, feats


def model_files(ids, labels, noise, rng, model):
    """A fake model: truth plus noise (bigger noise = worse model), in every file type."""
    p = ev._test_blank(ids, SEEDS, model)
    lab = labels.set_index("gap_id").loc[p["gap_id"]]
    n = len(p)
    p["where_lat"] = lab["on_lat"].to_numpy() + rng.normal(0, noise * .1, n)
    p["where_lon"] = lab["on_lon"].to_numpy() + rng.normal(0, noise * .1, n)
    p["when_h"] = np.maximum(lab["duration_h"].to_numpy() * np.exp(rng.normal(0, noise * .3, n)), 0.5)
    p["where_r80_km"], p["where_r90_km"] = 20.0 * noise, 30.0 * noise
    p["when_lo80"], p["when_hi80"] = p["when_h"] * .5, p["when_h"] * 1.5
    p["when_lo90"], p["when_hi90"] = p["when_h"] * .4, p["when_h"] * 1.7
    return p


class TestFinalEval(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        rng = np.random.default_rng(1)
        cls.ids, cls.splits, cls.labels, cls.feats = world()
        mk = lambda name, noise: model_files(cls.ids, cls.labels, noise, rng, name)
        pt = lambda x: x[["gap_id", "model", "fold", "seed", "when_h"]]
        train = np.exp(rng.normal(3.3, 1.0, 200))
        cls.preds = {
            "where": {"xgb-displacement": mk("xgb-displacement", 1.0), "xgb-absolute": mk("xgb-absolute", 2.0),
                      "xgb": mk("xgb", 1.0), "rf": mk("rf", 1.5), "knn": mk("knn", 3.0),
                      "naive": ev.naive_where_predictions_test(cls.feats)},
            "when": {"xgb": mk("xgb", 1.0), "global_median": ev.global_median_when_predictions_test(train, cls.ids),
                     "group_median": mk("group_median", 2.0), "knn": mk("knn", 2.5), "rf": mk("rf", 1.5)},
            "uq": {"adaptive_cqr": mk("adaptive_cqr", 1.0), "constant_uncond": mk("constant_uncond", 2.0)},
            "quantile": {"xgb": qm.global_quantile_predictions_test(train, cls.ids, model="xgb"),
                         "baseline": qm.global_quantile_predictions_test(train, cls.ids)},
        }
        b = bucket_pred(gaps=cls.ids)
        cls.preds["bucket"] = {"xgb": b}
        cls.payload, cls.per_gap = fe.score_all(cls.preds, cls.splits, cls.labels, "test", B=200)

    def test_ten_comparisons_with_holm(self):
        comps = [c for c in self.payload["comparisons"] if c["family"] == "prereg"]
        self.assertEqual(len(comps), 10)
        self.assertEqual(self.payload["holm_family_size"], 10)
        self.assertEqual(self.payload["comparisons_not_run"], [])
        self.assertTrue(all(c["p_holm"] is not None for c in comps))
        # Holm adjusted p can never be smaller than the raw bootstrap p
        self.assertTrue(all(c["p_holm"] >= c["p_boot"] - 1e-12 for c in comps))

    def test_uq_9_and_10_use_mean_with_secondary_median_rows(self):
        rows = self.payload["comparisons"]
        prim = [r for r in rows if r["family"] == "prereg" and ("area" in r["comparison"] or "width" in r["comparison"])]
        sec = [r for r in rows if "(median, secondary)" in r["comparison"]]
        self.assertEqual(len(prim), 2)
        self.assertEqual(len(sec), 2)
        self.assertTrue(all(r["metric"].startswith("mean ") for r in prim))
        self.assertTrue(all(r["metric"].startswith("median ") and r["family"] == "exploratory" for r in sec))
        self.assertTrue(all("success" not in r for r in sec))                     # no success flag on secondary rows
        self.assertTrue(all("median_paired_diff" in r for r in prim))
        self.assertTrue(all(r["p_holm"] is None for r in sec))                    # exploratory: no Holm value

    def test_better_model_wins_in_the_made_up_world(self):
        c = {x["comparison"]: x for x in self.payload["comparisons"]}
        self.assertLess(c["WHERE xgb vs knn"]["diff"], 0)                              # xgb has less noise than knn
        self.assertLess(c["WHEN xgb vs knn"]["diff"], 0)

    def test_payload_is_safe_and_json(self):
        self.assertEqual(fe.release_problems(self.payload), [])
        json.dumps(self.payload)                                                      # must not raise (no numpy types, no NaN)
        self.assertNotIn("per_gap", json.dumps(self.payload))

    def test_per_gap_stays_outside_the_payload(self):
        self.assertIn("where:xgb", self.per_gap)
        self.assertEqual(len(self.per_gap["where:xgb"]), 30)

    def test_all_sections_present(self):
        for k in ("where", "when", "bucket", "quantile", "uq", "comparisons"):
            self.assertIn(k, self.payload)
        self.assertIn("disk area", self.payload["uq_area_used_for_comparison"])

    def test_missing_model_is_reported_not_dropped(self):
        pr = {k: dict(v) for k, v in self.preds.items()}
        del pr["where"]["knn"]
        payload, _ = fe.score_all(pr, self.splits, self.labels, "test", B=100)
        self.assertEqual(payload["holm_family_size"], 9)
        self.assertEqual(payload["comparisons_not_run"], ["WHERE xgb vs knn"])

    def test_broken_file_stops_everything(self):
        pr = {k: dict(v) for k, v in self.preds.items()}
        pr["when"]["rf"] = pr["when"]["rf"].iloc[:-3]
        with self.assertRaises(ev.ValidationError) as cm:
            fe.score_all(pr, self.splits, self.labels, "test", B=100)
        self.assertIn("when:rf", str(cm.exception))

    def test_subset_scoring(self):
        ids = set(self.ids[:10])
        payload, pg = fe.score_all(self.preds, self.splits, self.labels, "test", B=100, ids=ids)
        self.assertEqual(payload["where"]["xgb"]["n_gaps"], 10)

    def test_sea_area_column_is_used_when_present(self):
        pr = {k: dict(v) for k, v in self.preds.items()}
        for m in ("adaptive_cqr", "constant_uncond"):
            pr["uq"][m] = pr["uq"][m].assign(area_sea_90=500.0)
        payload, _ = fe.score_all(pr, self.splits, self.labels, "test", B=100)
        self.assertIn("sea-only", payload["uq_area_used_for_comparison"])
        row = [c for c in payload["comparisons"] if "area" in c["comparison"]][0]
        self.assertEqual(row["metric"], "mean area_sea_90")

    def test_seed_average_before_scoring(self):
        # a file where seed 0/1/2 predictions differ: per-gap error must be the mean over the 3 seeds
        p = self.preds["where"]["xgb"]
        per_row = ev.where_errors(p, self.labels)
        manual = per_row.groupby("gap_id")["err_km"].mean()
        got = self.per_gap["where:xgb"].set_index("gap_id")["err_km"]
        self.assertTrue(np.allclose(manual.loc[got.index].to_numpy(), got.to_numpy()))


class TestPrereg(unittest.TestCase):
    def test_family_is_ten_and_matches_spec(self):
        f = fe.prereg_family()
        self.assertEqual(len(f), 10)
        self.assertEqual([x[0] for x in f].count("where"), 4)
        self.assertEqual([x[0] for x in f].count("when"), 4)
        self.assertEqual([x[0] for x in f].count("uq"), 2)
        self.assertIn(("where", "xgb", "naive", "err_km", "median", "WHERE xgb vs naive"), f)


def run_all():
    suite = unittest.TestLoader().loadTestsFromModule(__import__(__name__))
    return unittest.TextTestRunner(verbosity=1).run(suite)


if __name__ == "__main__":
    unittest.main()


class TestPackaging(unittest.TestCase):
    def setUp(self):
        self.splits = make_splits()

    def test_package_fills_model_and_fold(self):
        raw = make_test_pred()[["gap_id", "seed", "where_lat", "where_lon"]]
        p = fe.package_predictions(raw, "m2-xgb")
        self.assertTrue((p["model"] == "m2-xgb").all() and (p["fold"] == -1).all())
        self.assertEqual(ev.check_predictions(p, self.splits, "where", "test"), [])

    def test_package_refuses_to_guess_ids_or_seeds(self):
        raw = make_test_pred()
        with self.assertRaises(ev.ValidationError):
            fe.package_predictions(raw.drop(columns=["seed"]), "m")
        with self.assertRaises(ev.ValidationError):
            fe.package_predictions(raw.drop(columns=["gap_id"]), "m")

    def test_split_m3_output(self):
        m3 = make_test_pred()[["gap_id", "seed", "when_h"]].copy()
        for c, v in zip(["q05_h", "q10_h", "q50_h", "q90_h", "q95_h"], [5, 8, 30, 50, 70]):
            m3[c] = float(v)
        m3["p_b1"], m3["p_b2"], m3["p_b3"] = 0.2, 0.5, 0.3
        parts = fe.split_m3_output(m3, "xgb")
        self.assertEqual(set(parts), {"when", "quantile", "bucket"})
        self.assertEqual(ev.check_predictions(parts["when"], self.splits, "when", "test"), [])
        self.assertEqual(qm.check_quantile_predictions(parts["quantile"], self.splits, "test"), [])
        self.assertEqual(bm.check_bucket_predictions(parts["bucket"], self.splits, "test"), [])
        self.assertTrue((parts["bucket"]["pred_bucket"] == 2).all())          # most probable bucket, 1-based

    def test_run_providers_end_to_end(self):
        ids, splits, labels, feats = world(10)
        calls = []

        def where_fn(train, features):
            calls.append(set(features.columns))
            return ev.naive_where_predictions_test(features)

        def when_full(train, features):
            return ev.global_median_when_predictions_test([10, 20, 30], features["gap_id"]).assign(
                q05_h=1.0, q10_h=2.0, q50_h=20.0, q90_h=50.0, q95_h=80.0, p_b1=.3, p_b2=.5, p_b3=.2)

        preds = fe.run_providers(None, feats, {"where": {"naive": where_fn}, "when_full": {"xgb": when_full}})
        self.assertEqual(fe.check_all(preds, splits, "test"), {})
        self.assertEqual(set(preds["quantile"]), {"xgb"})
        self.assertFalse({"on_lat", "duration_h"} & calls[0])                   # the model function saw no labels


class TestRegistryMetrics(unittest.TestCase):
    def test_flatten(self):
        ids, splits, labels, feats = world(12)
        import standins as si2
        from test_standins import dev_world, splits_for
        train, test = dev_world(60, 20, seed=2)
        preds = si2.standin_predictions(train, test[si2.FEATURE_COLS])
        payload, _ = fe.score_all(preds, splits_for(test), test[["gap_id", "ssvid", "on_lat", "on_lon", "duration_h"]],
                                  "test", B=100)
        rm = fe.registry_metrics(payload)
        self.assertIn("where:naive", rm)
        self.assertIn("uq:adaptive_cqr", rm)
        self.assertIn("quantile:xgb", rm)
        self.assertIn("bucket:xgb", rm)
        self.assertIn("where_median_km", rm["where:naive"])
        self.assertAlmostEqual(rm["where:naive"]["where_primary"], payload["where"]["naive"]["primary"])
        self.assertTrue(all(isinstance(v, float) and v == v for d in rm.values() for v in d.values()))
        self.assertIn("uq_where_90_coverage", rm["uq:adaptive_cqr"])


class TestM4Output(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ids, cls.splits, cls.labels, cls.feats = world(20)
        rng = np.random.default_rng(4)
        cls.both = pd.concat([model_files(cls.ids, cls.labels, 2.0, rng, "m2|m3|constant+uncond"),
                              model_files(cls.ids, cls.labels, 1.0, rng, "m2|m3|adaptive+cqr")], ignore_index=True)

    def test_split_gives_the_two_methods(self):
        parts = fe.split_uq_output(self.both)
        self.assertEqual(set(parts), {"constant_uncond", "adaptive_cqr"})
        self.assertTrue((parts["adaptive_cqr"]["model"] == "adaptive_cqr").all())
        self.assertEqual(len(parts["adaptive_cqr"]), 20 * 3)
        for p in parts.values():
            self.assertEqual(uq.check_uq_predictions(p, self.splits, "test"), [])

    def test_unknown_or_missing_model_stops(self):
        with self.assertRaises(ev.ValidationError):
            fe.split_uq_output(self.both.assign(model="other"))
        with self.assertRaises(ev.ValidationError):
            fe.split_uq_output(self.both[self.both["model"].str.contains("constant")])
        with self.assertRaises(ev.ValidationError):
            fe.split_uq_output(self.both.drop(columns=["model"]))

    def test_sea_area_attached_and_used(self):
        class FakeCalc:                                   # half of every disk is land
            def disk_and_sea_area(self, la, lo, r):
                d = math.pi * r * r
                return d, 0.5 * d
        parts = {k: fe.attach_sea_area(v, FakeCalc()) for k, v in fe.split_uq_output(self.both).items()}
        a = parts["adaptive_cqr"]
        self.assertTrue(np.allclose(a["area_sea_90"], 0.5 * math.pi * a["where_r90_km"] ** 2))
        pr = {"where": {}, "when": {}, "uq": parts}
        payload, _ = fe.score_all(pr, self.splits, self.labels, "test", B=100)
        self.assertIn("sea-only", payload["uq_area_used_for_comparison"])

    def test_sea_area_larger_than_disk_is_refused(self):
        class BadCalc:
            def disk_and_sea_area(self, la, lo, r):
                return 1.0, 2.0
        with self.assertRaises(ev.ValidationError):
            fe.attach_sea_area(fe.split_uq_output(self.both)["adaptive_cqr"], BadCalc())

    def test_run_providers_with_uq_multi(self):
        preds = fe.run_providers(None, self.feats, {"uq_multi": {"m4": lambda tr, ft: self.both}})
        self.assertEqual(set(preds["uq"]), {"constant_uncond", "adaptive_cqr"})
        self.assertEqual(fe.check_all(preds, self.splits, "test"), {})


class TestM3Output(unittest.TestCase):
    """M3 returns, per model: gap_id, when_h, q05_h..q95_h (xgb only, NaN otherwise), p_b1..p_b3 (all models); no seed/model/fold."""
    def raw(self, ids, with_q):
        d = pd.DataFrame({"gap_id": ids, "when_h": 30.0})
        for c, v in zip(["q05_h", "q10_h", "q50_h", "q90_h", "q95_h"], [5, 8, 30, 50, 70]):
            d[c] = float(v) if with_q else np.nan
        d["p_b1"], d["p_b2"], d["p_b3"] = 0.3, 0.5, 0.2
        return pd.concat([d.assign(seed=s) for s in SEEDS], ignore_index=True)

    def test_xgb_gets_all_three_files_baseline_gets_two(self):
        ids, splits, labels, feats = world(10)
        x = fe.split_m3_output(self.raw(ids, True), "xgb")
        self.assertEqual(set(x), {"when", "quantile", "bucket"})
        g = fe.split_m3_output(self.raw(ids, False), "global_median")
        self.assertEqual(set(g), {"when", "bucket"})                          # no quantile file for NaN quantiles
        preds = {"when": {"xgb": x["when"], "global_median": g["when"]}, "bucket": {"xgb": x["bucket"], "global_median": g["bucket"]},
                 "quantile": {"xgb": x["quantile"]}}
        self.assertEqual(fe.check_all(preds, splits, "test"), {})

    def test_run_providers_with_m3_style_functions(self):
        ids, splits, labels, feats = world(10)
        prov = {"when_full": {m: (lambda tr, ft, m=m: self.raw(list(ft["gap_id"]), m == "xgb"))
                              for m in ("xgb", "rf", "knn", "global_median", "group_median")}}
        preds = fe.run_providers(None, feats, prov)
        self.assertEqual(set(preds["when"]), {"xgb", "rf", "knn", "global_median", "group_median"})
        self.assertEqual(set(preds["quantile"]), {"xgb"})
        self.assertEqual(set(preds["bucket"]), set(preds["when"]))
        self.assertEqual(fe.check_all(preds, splits, "test"), {})


class TestLabelsWithoutSsvid(unittest.TestCase):
    """The real sealed label file has no ssvid column: the vessel id must come from splits.csv."""
    def test_load_without_ssvid(self):
        ids, splits, labels, feats = world(10)
        lab = labels.drop(columns=["ssvid"])
        self.assertEqual(ev.check_test_label_columns(lab.columns), [])
        lab["gap_id"] = lab["gap_id"].astype(str)
        got = ev.fill_test_ssvid(lab, splits)
        self.assertEqual(ev.check_test_labels(got, splits), [])
        self.assertIn("ssvid", got.columns)
        self.assertEqual(sorted(got["gap_id"]), sorted(labels["gap_id"].astype(str)))
        m = got.merge(labels.assign(gap_id=labels["gap_id"].astype(str)), on="gap_id", suffixes=("", "_t"))
        self.assertTrue((m["ssvid"].astype(str) == m["ssvid_t"].astype(str)).all())

    def test_missing_other_column_still_refused(self):
        self.assertTrue(ev.check_test_label_columns(["gap_id", "on_lat", "on_lon"]))


class TestCalibrationAndWinRule(unittest.TestCase):
    def test_labels(self):
        f = fe.calibration_label
        self.assertEqual(f(0.90, 0.85, 0.95, 0.9), "calibrated")
        self.assertEqual(f(0.97, 0.95, 0.99, 0.9), "conservative")            # over-coverage, CI entirely above
        self.assertEqual(f(0.80, 0.75, 0.85, 0.9), "under-covering")
        self.assertEqual(f(0.80, 0.60, 0.95, 0.9), "unresolved")              # wide CI contains nominal but estimate 10 points off

    def make(self, cov_a, cov_b, p_holm=0.01, diff=-5.0, task="WHERE"):
        def row(cov, lo, hi):
            return {"task": task, "nominal": 0.9, "coverage": cov, "cov_ci_lo": lo, "cov_ci_hi": hi,
                    "within_5pts": abs(cov - 0.9) <= 0.05}
        label = "WHERE adaptive vs constant: area 90%" if task == "WHERE" else "WHEN CQR vs uncond: width 90%"
        return {"uq": {"adaptive_cqr": [row(*cov_a)], "constant_uncond": [row(*cov_b)]},
                "comparisons": [{"comparison": label, "family": "prereg", "p_holm": p_holm, "ci_lo": diff - 1, "ci_hi": diff + 1 if diff < -1 else -0.1,
                                 "diff": diff}]}

    def test_win_when_smaller_and_coverage_ok(self):
        p = self.make((0.90, 0.85, 0.95), (0.94, 0.92, 0.96))               # baseline over-covers by 4 points: still a legitimate win
        fe.add_calibration_and_success(p)
        self.assertTrue(p["comparisons"][0]["success"])
        self.assertEqual(p["uq"]["constant_uncond"][0]["calibration"], "conservative")

    def test_no_win_if_proposed_under_covers_or_baseline_far_off(self):
        p = self.make((0.80, 0.75, 0.85), (0.90, 0.85, 0.95)); fe.add_calibration_and_success(p)
        self.assertFalse(p["comparisons"][0]["success"])                    # proposed under-covering
        p = self.make((0.90, 0.85, 0.95), (0.99, 0.97, 1.0)); fe.add_calibration_and_success(p)
        self.assertFalse(p["comparisons"][0]["success"])                    # baseline 9 points above nominal: not within 5

    def test_no_win_if_not_significant_or_not_smaller(self):
        p = self.make((0.90, 0.85, 0.95), (0.90, 0.85, 0.95), p_holm=0.2); fe.add_calibration_and_success(p)
        self.assertFalse(p["comparisons"][0]["success"])
        p = self.make((0.90, 0.85, 0.95), (0.90, 0.85, 0.95), diff=5.0); fe.add_calibration_and_success(p)
        self.assertFalse(p["comparisons"][0]["success"])                    # proposed is LARGER

    def test_width_comparison_uses_when_rows(self):
        p = self.make((0.90, 0.85, 0.95), (0.90, 0.85, 0.95), task="WHEN"); fe.add_calibration_and_success(p)
        self.assertTrue(p["comparisons"][0]["success"])


class TestMeanPrimaryForUq(unittest.TestCase):
    def test_family_uses_mean_for_9_and_10_and_median_for_where(self):
        fam = fe.prereg_family("area_sea_90")
        uq = [f for f in fam if f[0] == "uq"]
        self.assertEqual([f[4] for f in uq], ["mean", "mean"])
        self.assertTrue(all(f[4] == "median" for f in fam if f[0] == "where"))
        self.assertEqual(len(fam), 10)
