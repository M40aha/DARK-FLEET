"""quantile_metrics.py -- M5: scoring of WHEN quantile files (when_quantiles_*.csv) with pinball loss.

Owner: M5. Nobody else edits this file. NOT yet reviewed by the team.
Pinball loss for quantile level tau, truth y, prediction q:
    max(tau * (y - q), (tau - 1) * (y - q))      (hours; lower is better)
Everything is averaged over the 3 seeds per gap first, and confidence intervals resample whole VESSELS.
"""
from __future__ import annotations

import re

import numpy as np
import pandas as pd

import evaluate as ev
import stats as st
from evaluate import ValidationError

__version__ = "0.1.2"


def quantile_columns(pred):
    """Find the columns named like q05_h, q50_h ... Returns {column: tau}, sorted by tau."""
    found = {}
    for c in pred.columns:
        m = re.fullmatch(r"q(\d{2})_h", str(c))
        if m:
            found[c] = int(m.group(1)) / 100.0
    return dict(sorted(found.items(), key=lambda kv: kv[1]))


def check_quantile_predictions(pred, splits, split="cv"):
    """Check a quantile file. split: 'cv' (development) or 'test' (2025). Returns a list of problems."""
    qc = quantile_columns(pred)
    if len(qc) < 2:
        return [f"need at least 2 quantile columns named like q05_h, found {list(qc)}"]
    # the normal file checks (right gaps, seeds, folds, no 2025 rows, no NaN, ...), using q50 as the point forecast
    tmp = pred.copy()
    if "when_h" not in tmp.columns:
        mid = min(qc, key=lambda c: abs(qc[c] - 0.5))
        tmp["when_h"] = tmp[mid]
    # ev.check_predictions wants the full standard column set. Fill the ones this file does not have with
    # harmless placeholders (they are never scored here; only the gap/seed/fold checks matter).
    for c in ("where_lat", "where_lon"):
        if c not in tmp.columns:
            tmp[c] = 0.0
    for c in ("where_r80_km", "where_r90_km"):
        if c not in tmp.columns:
            tmp[c] = 1.0
    for c in ("when_lo80", "when_hi80", "when_lo90", "when_hi90"):
        if c not in tmp.columns:
            tmp[c] = tmp["when_h"]
    problems = list(ev.check_predictions(tmp, splits, "when", split))
    if any("missing columns" in p for p in problems):
        return problems
    q = pred[list(qc)].to_numpy(dtype=float)
    if np.isnan(q).any():
        problems.append("NaN in the quantile columns")
    if np.isinf(q).any():
        problems.append("infinite value in the quantile columns")
    if (q < 0).any():
        problems.append("negative quantile (durations cannot be negative)")
    crossed = (np.diff(q, axis=1) < 0).any(axis=1)          # quantiles must not go down as tau goes up
    if crossed.any():
        problems.append(f"quantiles cross (a higher level is below a lower one) in {int(crossed.sum())} rows")
    return problems

def quantile_per_gap_seed(pred, labels):
    """One row per (gap, seed): pinball loss at each level, 1/0 'truth is at or below the quantile', and
    'pin_mean' = plain average of the pinball losses over all levels in the file."""
    qc = quantile_columns(pred)
    m = pred.merge(labels[["gap_id", "ssvid", "duration_h"]], on="gap_id", how="left", validate="many_to_one")
    if m["duration_h"].isna().any():
        raise ValidationError("some predicted gaps have no label")
    y = m["duration_h"].to_numpy(dtype=float)
    out = pd.DataFrame({"gap_id": m["gap_id"].values, "ssvid": m["ssvid"].values, "seed": m["seed"].values})
    for c, tau in qc.items():
        lvl = c[1:3]
        q = m[c].to_numpy(dtype=float)
        out[f"pin_{lvl}"] = np.maximum(tau * (y - q), (tau - 1) * (y - q))
        out[f"below_{lvl}"] = (y <= q).astype(float)
    out["pin_mean"] = out[[f"pin_{c[1:3]}" for c in qc]].mean(axis=1)
    return out


def quantile_cols(pred):
    """Names of the per-gap columns produced above (pinball ones, then below ones, then the mean)."""
    lv = [c[1:3] for c in quantile_columns(pred)]
    return [f"pin_{l}" for l in lv] + [f"below_{l}" for l in lv] + ["pin_mean"]

def quantile_summary(pred, labels, B=st.BOOT_B, seed=st.BOOT_SEED):
    """One row per quantile level plus a final 'mean' row. Pinball (lower = better) with a vessel-cluster 95% CI.
    'share_below' = share of gaps where the truth is at or below the quantile; it should be close to tau."""
    qc = quantile_columns(pred)
    rows_df = quantile_per_gap_seed(pred, labels)
    pg = ev.seed_average(rows_df, quantile_cols(pred))
    out = []
    for c, tau in qc.items():
        lvl = c[1:3]
        a = st.vessel_bootstrap_ci(pg, f"pin_{lvl}", "mean", B, seed)
        b = st.vessel_bootstrap_ci(pg, f"below_{lvl}", "mean", B, seed)
        out.append({"level": tau, "pinball_h": a["value"], "pin_ci_lo": a["ci_lo"], "pin_ci_hi": a["ci_hi"],
                    "share_below": b["value"], "below_ci_lo": b["ci_lo"], "below_ci_hi": b["ci_hi"],
                    "n_gaps": a["n_gaps"], "n_vessels": a["n_vessels"]})
    a = st.vessel_bootstrap_ci(pg, "pin_mean", "mean", B, seed)
    out.append({"level": "mean", "pinball_h": a["value"], "pin_ci_lo": a["ci_lo"], "pin_ci_hi": a["ci_hi"],
                "share_below": np.nan, "below_ci_lo": np.nan, "below_ci_hi": np.nan,
                "n_gaps": a["n_gaps"], "n_vessels": a["n_vessels"]})
    return pd.DataFrame(out)


DEFAULT_LEVELS = (0.05, 0.10, 0.50, 0.90, 0.95)


def global_quantile_predictions(labels, splits, levels=DEFAULT_LEVELS):
    """Our OWN naive WHEN quantile baseline: for each (seed, fold), predict the empirical quantiles of the
    gap lengths (hours) of the OTHER folds of the same seed (= the training data). Same idea as
    ev.global_median_when_predictions, but for every level. Output has the same format as M3's quantile file."""
    cv = ev.cv_splits(splits).merge(labels[["gap_id", "duration_h"]], on="gap_id", how="left")
    if cv["duration_h"].isna().any():
        raise ValidationError("some CV gaps have no duration_h in labels")
    out = pd.DataFrame({"gap_id": cv["gap_id"].values, "model": "global_quantiles_m5",
                        "fold": cv["cv_fold"].values, "seed": cv["seed"].values})
    cols = {tau: f"q{int(round(tau * 100)):02d}_h" for tau in levels}
    vals = {tau: np.empty(len(cv)) for tau in levels}
    for (seed, fold), idx in cv.groupby(["seed", "cv_fold"]).groups.items():
        train = cv[(cv["seed"] == seed) & (cv["cv_fold"] != fold)]["duration_h"].to_numpy(dtype=float)
        pos = cv.index.get_indexer(idx)
        for tau in levels:
            vals[tau][pos] = np.quantile(train, tau)        # numpy default = linear interpolation
    for tau in levels:
        out[cols[tau]] = vals[tau]
    return out


def global_quantile_predictions_test(train_duration_h, test_gap_ids, seeds=(0, 1, 2), levels=DEFAULT_LEVELS,
                                     model="global_quantiles_m5"):
    """Our own naive WHEN quantile baseline for the 2025 gaps: empirical quantiles of ALL training gaps (<= 2024)."""
    d = np.asarray(train_duration_h, dtype=float)
    if len(d) == 0 or np.isnan(d).any():
        raise ValidationError("train durations are empty or contain NaN")
    out = ev._test_blank(test_gap_ids, seeds, model)[["gap_id", "model", "fold", "seed"]]
    for tau in levels:
        out[f"q{int(round(tau * 100)):02d}_h"] = float(np.quantile(d, tau))
    return out
