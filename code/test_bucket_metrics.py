"""Unit tests for bucket_metrics.py. Expected values are worked out BY HAND or checked against scikit-learn."""
import math
import unittest

import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score, f1_score, log_loss

import bucket_metrics as bm
import evaluate as ev

def frame_from(y, yhat, P, vessels=None, seed=0):
    """Build the per-gap table that prepare() would give, from arrays (for tests)."""
    y, yhat, P = np.asarray(y), np.asarray(yhat), np.asarray(P, float)
    n = len(y)
    ll = -np.log(P[np.arange(n), y])
    br = ((P - np.eye(3)[y]) ** 2).sum(axis=1)
    return pd.DataFrame({"gap_id": [f"g{i:03d}" for i in range(n)],
                         "ssvid": list(range(n)) if vessels is None else list(vessels),
                         "seed": seed, "y": y, "yhat": yhat, "ll": ll, "br": br})


def one(frame):
    """The four metrics on the original data (weights = 1)."""
    ones = np.ones((1, len(frame)), dtype=np.int64)
    r = bm._metrics_from_weights(frame["y"].values, frame["yhat"].values, frame["ll"].values, frame["br"].values, ones)
    return {k: float(v[0]) for k, v in r.items()}


class TestBuckets(unittest.TestCase):
    def test_edges_include_lower_bound(self):
        # 12.1 and 23.99 -> b1 (0) ; 24 and 71.99 -> b2 (1) ; 72 and 500 -> b3 (2)
        got = bm.true_buckets([12.1, 23.99, 24.0, 71.99, 72.0, 500.0])
        self.assertEqual(list(got), [0, 0, 1, 1, 2, 2])


class TestMetricsByHand(unittest.TestCase):
    def setUp(self):
        # 4 gaps: true buckets 0,0,1,2 ; predicted 0,1,1,2
        self.y, self.yhat = [0, 0, 1, 2], [0, 1, 1, 2]
        self.P = [[0.5, 0.3, 0.2], [0.5, 0.3, 0.2], [0.1, 0.8, 0.1], [0.2, 0.3, 0.5]]
        self.r = one(frame_from(self.y, self.yhat, self.P))

    def test_balanced_accuracy(self):
        # recall: bucket0 = 1 of 2 = 0.5 ; bucket1 = 1 of 1 ; bucket2 = 1 of 1 -> (0.5 + 1 + 1) / 3
        self.assertAlmostEqual(self.r["balanced_accuracy"], 2.5 / 3, places=9)

    def test_macro_f1(self):
        # F1 = 2TP / (true count + predicted count): bucket0 = 2/(2+1) ; bucket1 = 2/(1+2) ; bucket2 = 2/(1+1) = 1
        self.assertAlmostEqual(self.r["macro_f1"], (2 / 3 + 2 / 3 + 1) / 3, places=9)

    def test_log_loss(self):
        # probability of the true bucket: 0.5, 0.5, 0.8, 0.5 -> (3 * ln2 + (-ln 0.8)) / 4
        self.assertAlmostEqual(self.r["log_loss"], (3 * math.log(2) - math.log(0.8)) / 4, places=9)

    def test_brier(self):
        # row1: 0.25+0.09+0.04 = 0.38 ; row2 same ; row3: 0.01+0.04+0.01 = 0.06 ; row4: 0.04+0.09+0.25 = 0.38 -> 1.20 / 4
        self.assertAlmostEqual(self.r["brier"], 0.30, places=9)

    def test_class_priors_closed_forms(self):
        # 10 gaps, true shares 60/20/20 %. Predicting those shares for every gap and always naming bucket 0:
        # Brier = 1 - sum(p^2) = 1 - (0.36 + 0.04 + 0.04) = 0.56 ; balanced accuracy = exactly 1/3
        y = [0] * 6 + [1] * 2 + [2] * 2
        r = one(frame_from(y, [0] * 10, [[0.6, 0.2, 0.2]] * 10))
        self.assertAlmostEqual(r["brier"], 0.56, places=9)
        self.assertAlmostEqual(r["balanced_accuracy"], 1 / 3, places=9)

class TestAgainstSklearn(unittest.TestCase):
    def _random(self, n, seed):
        rng = np.random.default_rng(seed)
        P = rng.dirichlet([1, 1, 1], size=n)
        y = rng.integers(0, 3, size=n)
        yhat = np.where(rng.random(n) < 0.5, P.argmax(axis=1), rng.integers(0, 3, size=n))
        return y, yhat, P

    def test_original_data_matches_sklearn(self):
        y, yhat, P = self._random(200, 0)
        r = one(frame_from(y, yhat, P))
        self.assertAlmostEqual(r["balanced_accuracy"], balanced_accuracy_score(y, yhat), places=9)
        self.assertAlmostEqual(r["macro_f1"], f1_score(y, yhat, average="macro"), places=9)
        self.assertAlmostEqual(r["log_loss"], log_loss(y, P, labels=[0, 1, 2]), places=9)

    def test_weights_equal_repeating_rows(self):
        # a weight of w must behave exactly like repeating that gap w times (this is what the bootstrap does)
        y, yhat, P = self._random(40, 1)
        fr = frame_from(y, yhat, P)
        rng = np.random.default_rng(2)
        W = rng.integers(0, 4, size=(25, 40)); W[:, 0] += 1
        fast = bm._metrics_from_weights(fr["y"].values, fr["yhat"].values, fr["ll"].values, fr["br"].values, W)
        for b in range(25):
            idx = np.repeat(np.arange(40), W[b])
            self.assertAlmostEqual(fast["balanced_accuracy"][b], balanced_accuracy_score(y[idx], yhat[idx]), places=9)
            self.assertAlmostEqual(fast["macro_f1"][b], f1_score(y[idx], yhat[idx], average="macro"), places=9)
            self.assertAlmostEqual(fast["log_loss"][b], log_loss(y[idx], P[idx], labels=[0, 1, 2]), places=9)


class TestFileChecks(unittest.TestCase):
    def setUp(self):
        from test_evaluate import make_splits
        self.splits = make_splits()
        cv = ev.cv_splits(self.splits)
        n = len(cv)
        self.good = pd.DataFrame({"gap_id": cv["gap_id"].values, "model": "m", "fold": cv["cv_fold"].values,
                                  "seed": cv["seed"].values, "p_b1": 0.6, "p_b2": 0.175, "p_b3": 0.225,
                                  "pred_bucket": 1})

    def _p(self, df):
        return " | ".join(bm.check_bucket_predictions(df, self.splits))

    def test_good_file_passes(self):
        self.assertEqual(bm.check_bucket_predictions(self.good, self.splits), [])

    def test_zero_based_pred_bucket_rejected(self):
        p = self.good.copy(); p["pred_bucket"] = 0
        self.assertIn("1, 2 or 3", self._p(p))

    def test_pred_bucket_must_match_argmax(self):
        p = self.good.copy(); p.loc[0, "pred_bucket"] = 3
        self.assertIn("differs from the most probable", self._p(p))

    def test_probabilities_must_sum_to_one(self):
        p = self.good.copy(); p.loc[0, "p_b1"] = 0.2
        self.assertIn("add up to 1", self._p(p))

    def test_tiny_rounding_is_accepted(self):
        p = self.good.copy(); p["p_b3"] = 0.2249999    # sums to 0.9999999
        self.assertEqual(bm.check_bucket_predictions(p, self.splits), [])

    def test_missing_row_rejected(self):
        self.assertIn("missing", self._p(self.good.iloc[1:]))

class TestBootstrapAndPrepare(unittest.TestCase):
    def test_prepare_renormalises_and_uses_one_based_file(self):
        pred = pd.DataFrame({"gap_id": ["a", "b"], "model": "m", "fold": 0, "seed": 0,
                             "p_b1": [0.5, 0.1], "p_b2": [0.3, 0.8], "p_b3": [0.1999999, 0.1], "pred_bucket": [1, 2]})
        lab = pd.DataFrame({"gap_id": ["a", "b"], "ssvid": ["x", "y"], "duration_h": [10.0, 30.0]})   # buckets 0 and 1
        f = bm.prepare(pred, lab)
        self.assertEqual(list(f["y"]), [0, 1])
        self.assertEqual(list(f["yhat"]), [0, 1])                       # 1-based file converted to 0-based
        self.assertAlmostEqual(f["ll"][0], -math.log(0.5 / 0.9999999), places=9)   # row renormalised first
        self.assertAlmostEqual(f["br"][1], 0.01 + 0.04 + 0.01, places=9)

    def _two_models(self):
        rng = np.random.default_rng(4)
        n = 60
        y = rng.integers(0, 3, size=n)
        vessels = [i // 2 for i in range(n)]
        pb = np.full((n, 3), 0.1); pb[np.arange(n), y] = 0.8            # B: 0.8 on the true bucket
        pa = np.full((n, 3), 0.05); pa[np.arange(n), y] = 0.9           # A: 0.9 on the true bucket (always better)
        return (frame_from(y, y, pa, vessels), frame_from(y, y, pb, vessels))

    def test_constant_improvement_has_zero_width_interval(self):
        a, b = self._two_models()
        t = bm.bucket_compare({"A": a, "B": b}, "A", "B", B=500)
        ll = t[t.metric == "log_loss"].iloc[0]
        self.assertAlmostEqual(ll["diff"], -math.log(0.9) + math.log(0.8), places=9)
        self.assertAlmostEqual(ll["ci_lo"], ll["ci_hi"], places=9)
        self.assertAlmostEqual(ll["p_boot"], 1 / 500)

    def test_identical_models_no_difference(self):
        a, _ = self._two_models()
        t = bm.bucket_compare({"A": a, "B": a.copy()}, "A", "B", B=300)
        self.assertTrue((t["diff"].abs() < 1e-12).all() and (t["p_boot"] == 1.0).all())

    def test_seeds_are_averaged(self):
        a, _ = self._two_models()
        a2 = a.copy(); a2["seed"] = 1; a2["ll"] = a2["ll"] + 1.0        # seed 1 is worse by exactly 1.0 in log-loss
        res = bm.bucket_boot(pd.concat([a, a2], ignore_index=True), B=200)
        self.assertAlmostEqual(res["log_loss"]["point"], a["ll"].mean() + 0.5, places=9)
        self.assertEqual(len(res["log_loss"]["per_seed"]), 2)


def run_all():
    """Run every test above and print a clear verdict."""
    suite = unittest.defaultTestLoader.loadTestsFromModule(__import__(__name__, fromlist=["x"]))
    result = unittest.TextTestRunner(verbosity=1).run(suite)
    print("ALL TESTS PASSED" if result.wasSuccessful() else "SOME TESTS FAILED")
    return result.wasSuccessful()
