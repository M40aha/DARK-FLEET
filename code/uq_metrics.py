"""uq_metrics.py -- M5: scoring of M4's uncertainty files (regions for WHERE, intervals for WHEN).

Owner: M5. Nobody else edits this file. NOT yet reviewed by the team.
For every (gap, seed) row it computes whether the truth is inside the region/interval,
how big the region/interval is, and the interval score. Everything is then averaged over
the 3 seeds per gap, and confidence intervals resample whole VESSELS (see stats.py).
Area here = DISK area (pi * radius^2). Sea-only area needs M1's geometry code and is NOT done here.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

import evaluate as ev
import stats as st
from evaluate import ValidationError

LEVELS = {80: 0.20, 90: 0.10}            # nominal coverage in % -> alpha
UQ_COLS = ([f"cov_where_{l}" for l in LEVELS] + [f"area_disk_{l}" for l in LEVELS]
           + [f"cov_when_{l}" for l in LEVELS] + [f"width_{l}" for l in LEVELS]
           + [f"iscore_{l}" for l in LEVELS])

def check_uq_predictions(pred, splits, split="cv"):
    """Check an M4 file. split: 'cv' (development) or 'test' (2025). Returns a list of problems."""
    # the normal file checks (right gaps, seeds, folds, no 2025 rows, no NaN, ...), for both tasks
    problems = ev.check_predictions(pred, splits, "where", split)
    problems += [p for p in ev.check_predictions(pred, splits, "when", split) if p not in problems]
    if any("missing columns" in p for p in problems):
        return problems
    for lvl in LEVELS:
        r, lo, hi = pred[f"where_r{lvl}_km"], pred[f"when_lo{lvl}"], pred[f"when_hi{lvl}"]
        if r.isna().any() or lo.isna().any() or hi.isna().any():
            problems.append(f"NaN in the {lvl}% radius or interval columns")
        if np.isinf(r).any():
            problems.append(f"infinite {lvl}% radius in {int(np.isinf(r).sum())} rows")
        if (r < 0).any():
            problems.append(f"negative {lvl}% radius")
        if (lo > hi).any():
            problems.append(f"{lvl}% interval with lower bound above upper bound")
    # the 90% region/interval must contain the 80% one
    if (pred["where_r90_km"] < pred["where_r80_km"]).any():
        problems.append("90% radius smaller than 80% radius")
    if ((pred["when_lo90"] > pred["when_lo80"]) | (pred["when_hi90"] < pred["when_hi80"])).any():
        problems.append("90% interval does not contain the 80% interval")
    return problems

def uq_per_gap_seed(pred, labels):
    """One row per (gap, seed): inside-or-not (1/0), size, and interval score, at 80% and 90%."""
    m = pred.merge(labels[["gap_id", "ssvid", "on_lat", "on_lon", "duration_h"]],
                   on="gap_id", how="left", validate="many_to_one")
    if m["on_lat"].isna().any():
        raise ValidationError("some predicted gaps have no label")
    err = ev.haversine_km(m["where_lat"], m["where_lon"], m["on_lat"], m["on_lon"])   # km from prediction to truth
    y = m["duration_h"].to_numpy(dtype=float)
    out = pd.DataFrame({"gap_id": m["gap_id"].values, "ssvid": m["ssvid"].values, "seed": m["seed"].values})
    for lvl, alpha in LEVELS.items():
        r = m[f"where_r{lvl}_km"].to_numpy(dtype=float)
        lo, hi = m[f"when_lo{lvl}"].to_numpy(dtype=float), m[f"when_hi{lvl}"].to_numpy(dtype=float)
        out[f"cov_where_{lvl}"] = (err <= r).astype(float)          # truth inside the circle (on the edge counts)
        out[f"area_disk_{lvl}"] = np.pi * r ** 2                    # circle area in km^2
        out[f"cov_when_{lvl}"] = ((y >= lo) & (y <= hi)).astype(float)
        out[f"width_{lvl}"] = hi - lo
        # interval score: width + (2/alpha) x how far the truth is outside the interval (0 if inside)
        out[f"iscore_{lvl}"] = (hi - lo) + (2 / alpha) * np.maximum(lo - y, 0) + (2 / alpha) * np.maximum(y - hi, 0)
    return out


def uq_summary(pred, labels, B=st.BOOT_B, seed=st.BOOT_SEED):
    """One row per task and nominal level: coverage with a vessel-cluster 95% CI, calibration flags,
    and the size/score numbers. 'median_..._rows' = median over all gap-seed rows (M4's style);
    'median_...' = median over seed-averaged gaps (the spec's style)."""
    rows_df = uq_per_gap_seed(pred, labels)
    pg = ev.seed_average(rows_df, UQ_COLS)                 # one row per gap (averaged over seeds)
    seed_means = rows_df.groupby("seed")[UQ_COLS].mean()   # coverage of each seed on its own
    out = []
    for lvl in LEVELS:
        nominal = lvl / 100
        for task, cov_col, extras in (
                ("WHERE", f"cov_where_{lvl}", [("disk_area_km2", f"area_disk_{lvl}")]),
                ("WHEN", f"cov_when_{lvl}", [("width_h", f"width_{lvl}"), ("interval_score", f"iscore_{lvl}")])):
            ci = st.vessel_bootstrap_ci(pg, cov_col, "mean", B, seed)
            row = {"task": task, "nominal": nominal, "coverage": ci["value"],
                   "cov_ci_lo": ci["ci_lo"], "cov_ci_hi": ci["ci_hi"],
                   "within_5pts": bool(abs(ci["value"] - nominal) <= 0.05),
                   "ci_contains_nominal": bool(ci["ci_lo"] <= nominal <= ci["ci_hi"]),
                   "cov_seed_min": float(seed_means[cov_col].min()), "cov_seed_max": float(seed_means[cov_col].max()),
                   "n_gaps": ci["n_gaps"], "n_vessels": ci["n_vessels"]}
            for name, col in extras:
                row[f"median_{name}"] = float(np.median(pg[col]))
                row[f"mean_{name}"] = float(pg[col].mean())
                row[f"median_{name}_rows"] = float(np.median(rows_df[col]))
            out.append(row)
    return pd.DataFrame(out)
