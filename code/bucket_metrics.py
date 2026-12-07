"""bucket_metrics.py -- M5: scoring of M3's duration-bucket probability files.

Owner: M5. Nobody else edits this file. NOT yet reviewed by the team.
Buckets (confirmed by M3): b1 < 24 h, b2 = 24 h up to (not incl.) 72 h, b3 >= 72 h.
Metrics: balanced accuracy, macro-F1, multi-class log-loss, multi-class Brier score.
Seeds: every metric is computed for each seed separately, then averaged over the 3 seeds
(the same way M3 reports them). Confidence intervals resample whole VESSELS.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

import stats as st
from evaluate import ValidationError, check_keys

BUCKET_EDGES_H = (24.0, 72.0)           # lower bound is included: 24 h -> b2, 72 h -> b3
P_COLS = ["p_b1", "p_b2", "p_b3"]
BUCKET_COLS = ["gap_id", "model", "fold", "seed"] + P_COLS + ["pred_bucket"]
K = 3                                    # number of buckets
METRICS = ["balanced_accuracy", "macro_f1", "log_loss", "brier"]
HIGHER_IS_BETTER = {"balanced_accuracy": True, "macro_f1": True, "log_loss": False, "brier": False}

def true_buckets(duration_h):
    """True bucket of each gap as 0, 1, 2 (= b1, b2, b3). Same as np.digitize(duration_h, [24, 72])."""
    return np.digitize(np.asarray(duration_h, dtype=float), BUCKET_EDGES_H)


def check_bucket_predictions(pred, splits, split="cv"):
    """Check an M3 bucket file. split: 'cv' (development) or 'test' (2025). Returns a list of problems."""
    miss = [c for c in BUCKET_COLS if c not in pred.columns]
    if miss:
        return [f"missing columns: {miss}"]
    problems = []
    if pred["model"].nunique(dropna=False) != 1:
        problems.append("file must hold exactly one model")
    if pred.duplicated(["gap_id", "seed"]).any():
        problems.append("duplicate (gap_id, seed)")
    problems += check_keys(pred, splits, split)       # same row checks as for every other file
    P = pred[P_COLS].to_numpy(dtype=float)
    if np.isnan(P).any():
        problems.append("NaN in probabilities")
        return problems
    if ((P < 0) | (P > 1)).any():
        problems.append("probability outside [0, 1]")
    if (np.abs(P.sum(axis=1) - 1.0) > 1e-3).any():    # tiny rounding (0.9999999) is fine; we renormalise
        problems.append("some probability rows do not add up to 1 (tolerance 0.001)")
    pb = pred["pred_bucket"]
    if not set(pb.unique()) <= {1, 2, 3}:
        problems.append(f"pred_bucket must be 1, 2 or 3 (the files are 1-based), found {sorted(pb.unique())[:5]}")
    elif (pb.to_numpy() != P.argmax(axis=1) + 1).any():
        problems.append(f"pred_bucket differs from the most probable bucket in {int((pb.to_numpy() != P.argmax(axis=1) + 1).sum())} rows")
    return problems


def prepare(pred, labels):
    """One row per (gap, seed) with: true bucket y, predicted bucket yhat (both 0..2),
    log-loss and Brier score of that single prediction."""
    m = pred.merge(labels[["gap_id", "ssvid", "duration_h"]], on="gap_id", how="left", validate="many_to_one")
    if m["duration_h"].isna().any():
        raise ValidationError("some predicted gaps have no label")
    P = m[P_COLS].to_numpy(dtype=float)
    P = P / P.sum(axis=1, keepdims=True)                      # renormalise rows (M3: XGBoost sums to 0.9999999)
    y = true_buckets(m["duration_h"])
    yhat = m["pred_bucket"].to_numpy(dtype=int) - 1           # files are 1-based, we use 0-based
    p_true = P[np.arange(len(m)), y]
    ll = -np.log(np.clip(p_true, 1e-15, 1.0))                 # log-loss of this gap
    br = ((P - np.eye(K)[y]) ** 2).sum(axis=1)                # multi-class Brier: summed over the 3 buckets
    return pd.DataFrame({"gap_id": m["gap_id"].values, "ssvid": m["ssvid"].values, "seed": m["seed"].values,
                         "y": y, "yhat": yhat, "ll": ll, "br": br})

def _metrics_from_weights(y, yhat, ll, br, W):
    """All four metrics for EVERY row of the weight matrix W at once (W row = one bootstrap resample;
    a row of ones = the original data). Matches scikit-learn on the original data."""
    n = len(y)
    Y, Yh = np.eye(K)[y], np.eye(K)[yhat]
    M = (Y[:, :, None] * Yh[:, None, :]).reshape(n, K * K)    # one-hot (true, predicted) pair for each gap
    C = (W @ M).reshape(-1, K, K)                             # weighted confusion matrix: C[b, true, predicted]
    tp = np.einsum("bii->bi", C)                              # correct predictions per bucket
    support = C.sum(axis=2)                                   # how many gaps truly in each bucket
    npred = C.sum(axis=1)                                     # how many gaps predicted in each bucket
    with np.errstate(divide="ignore", invalid="ignore"):
        recall = np.where(support > 0, tp / support, np.nan)
        f1 = np.where(support + npred > 0, 2 * tp / (support + npred), 0.0)   # 2TP / (2TP + FP + FN)
    present = (support > 0) | (npred > 0)                     # buckets that occur at all (scikit-learn's rule)
    total = W.sum(axis=1)
    return {
        "balanced_accuracy": np.nanmean(recall, axis=1),      # mean recall over buckets that really occur
        "macro_f1": (f1 * present).sum(axis=1) / present.sum(axis=1),
        "log_loss": (W @ ll) / total,
        "brier": (W @ br) / total,
    }


def bucket_boot(frame, B=st.BOOT_B, seed=st.BOOT_SEED):
    """Metrics per seed, their mean over seeds, and a vessel-bootstrap distribution of that mean."""
    seeds = sorted(frame["seed"].unique())
    first = frame[frame["seed"] == seeds[0]].sort_values("gap_id")
    gap_ids = first["gap_id"].values
    W = st._boot_weights(first["ssvid"].values, B, seed)      # same resamples for every model -> paired comparisons
    ones = np.ones((1, len(gap_ids)), dtype=np.int64)
    per_seed = {k: [] for k in METRICS}
    boots = {k: [] for k in METRICS}
    for s in seeds:
        f = frame[frame["seed"] == s].sort_values("gap_id")
        if not np.array_equal(f["gap_id"].values, gap_ids):
            raise ValueError("seeds do not cover the same gaps")
        args = (f["y"].values, f["yhat"].values, f["ll"].values, f["br"].values)
        point, boot = _metrics_from_weights(*args, ones), _metrics_from_weights(*args, W)
        for k in METRICS:
            per_seed[k].append(float(point[k][0]))
            boots[k].append(boot[k])
    return {k: {"per_seed": per_seed[k], "point": float(np.mean(per_seed[k])),
                "boot": np.mean(boots[k], axis=0)} for k in METRICS}

def _p_two_sided(boot, B):
    """Same rule as stats.py: 2 x smaller tail share, floored at 1/B, capped at 1."""
    return float(min(1.0, max(2 * min(np.mean(boot <= 0), np.mean(boot >= 0)), 1.0 / B)))


def bucket_table(frames_by_model, B=st.BOOT_B, seed=st.BOOT_SEED, alpha=0.05):
    """One row per model and metric: value (mean over seeds), per-seed values, 95% vessel-cluster CI."""
    rows = []
    for name, fr in frames_by_model.items():
        res = bucket_boot(fr, B, seed)
        for k in METRICS:
            lo, hi = np.percentile(res[k]["boot"], [100 * alpha / 2, 100 * (1 - alpha / 2)])
            rows.append({"model": name, "metric": k, "value": res[k]["point"],
                         "ci_lo": float(lo), "ci_hi": float(hi),
                         "per_seed": [round(v, 4) for v in res[k]["per_seed"]]})
    return pd.DataFrame(rows)


def bucket_compare(frames_by_model, a, b, B=st.BOOT_B, seed=st.BOOT_SEED, alpha=0.05, family="exploratory"):
    """Paired comparison of model a vs model b on all four metrics (diff = a - b).
    For accuracy and F1 a POSITIVE diff is better for a; for log-loss and Brier a NEGATIVE diff is better."""
    ra, rb = bucket_boot(frames_by_model[a], B, seed), bucket_boot(frames_by_model[b], B, seed)
    rows = []
    for k in METRICS:
        bd = ra[k]["boot"] - rb[k]["boot"]
        lo, hi = np.percentile(bd, [100 * alpha / 2, 100 * (1 - alpha / 2)])
        rows.append({"comparison": f"{a} vs {b}", "metric": k, "family": family,
                     "a_value": ra[k]["point"], "b_value": rb[k]["point"], "diff": ra[k]["point"] - rb[k]["point"],
                     "ci_lo": float(lo), "ci_hi": float(hi), "p_boot": _p_two_sided(bd, B),
                     "better_if": "higher" if HIGHER_IS_BETTER[k] else "lower"})
    return pd.DataFrame(rows)
