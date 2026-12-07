"""standins.py -- M5: SIMPLE STAND-IN models for rehearsing the sealed-test pipeline on development data.

Owner: M5. NOT the team's models. They exist only so that the whole chain
(fit on train -> predict features -> check files -> score -> comparisons -> release check)
can be rehearsed before the sealed run. Their numbers mean nothing scientifically.
They never see labels of the prediction set: `features` has only gap_id, ssvid, off_lat, off_lon.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

import evaluate as ev

__version__ = "0.1.0"
K_NEIGHBOURS = 20
TRAIN_COLS = ["gap_id", "ssvid", "off_lat", "off_lon", "on_lat", "on_lon", "duration_h"]
FEATURE_COLS = ["gap_id", "ssvid", "off_lat", "off_lon"]


def _nearest(train_xy, test_xy, k):
    """Indices (n_test x k) of the k nearest training gaps by plain lat/lon distance (stand-in only)."""
    d = ((test_xy[:, None, :] - train_xy[None, :, :]) ** 2).sum(axis=2)
    return np.argsort(d, axis=1, kind="stable")[:, :k]


def standin_predictions(train, features, seeds=(0, 1, 2)):
    """Returns {'where': {name: df}, 'when': {...}, 'bucket': {...}, 'quantile': {...}, 'uq': {...}}
    in the team format with fold = -1, using the SAME model names as the pre-registered family."""
    miss = [c for c in TRAIN_COLS if c not in train.columns]
    if miss:
        raise ev.ValidationError(f"train is missing columns: {miss}")
    miss = [c for c in FEATURE_COLS if c not in features.columns]
    if miss:
        raise ev.ValidationError(f"features are missing columns: {miss}")
    tr = train.reset_index(drop=True)
    ft = features.assign(gap_id=features["gap_id"].astype(str)).drop_duplicates("gap_id").reset_index(drop=True)
    ids = ft["gap_id"].tolist()
    n = len(ft)
    off = ft[["off_lat", "off_lon"]].to_numpy(float)
    toff = tr[["off_lat", "off_lon"]].to_numpy(float)
    ton = tr[["on_lat", "on_lon"]].to_numpy(float)
    dur = tr["duration_h"].to_numpy(float)
    disp = ton - toff
    nn1 = _nearest(toff, off, 1)[:, 0]
    nnk = _nearest(toff, off, min(K_NEIGHBOURS, len(tr)))
    naive_dist = np.asarray(ev.haversine_km(tr["off_lat"], tr["off_lon"], tr["on_lat"], tr["on_lon"]), dtype=float)

    def blank(model):
        return ev._test_blank(ids, seeds, model)

    def rep(a):                                   # one value per gap -> one per (gap, seed) row, same order as blank()
        a = np.asarray(a, dtype=float)
        return np.repeat(a, len(seeds), axis=0)

    out = {"where": {}, "when": {}, "bucket": {}, "quantile": {}, "uq": {}}

    # ---- WHERE ------------------------------------------------------------------------------
    pos = {"naive": off,
           "xgb-displacement": off + np.median(disp, axis=0),
           "xgb-absolute": np.tile(np.median(ton, axis=0), (n, 1)),
           "xgb": off + disp.mean(axis=0),
           "rf": off + 0.5 * np.median(disp, axis=0),
           "knn": ton[nn1]}
    for name, p in pos.items():
        df = blank(name)
        df["where_lat"], df["where_lon"] = rep(p[:, 0]), rep(p[:, 1])
        out["where"][name] = df

    # ---- WHEN -------------------------------------------------------------------------------
    by_vessel = tr.groupby("ssvid")["duration_h"].median()
    gm = float(np.median(dur))
    when = {"global_median": np.full(n, gm),
            "group_median": ft["ssvid"].map(by_vessel).fillna(gm).to_numpy(float),
            "xgb": np.full(n, float(np.exp(np.log(dur).mean()))),
            "knn": dur[nn1],
            "rf": np.full(n, float(dur.mean()))}
    for name, w in when.items():
        df = blank(name)
        df["when_h"] = rep(w)
        out["when"][name] = df

    # ---- buckets and quantiles (global, no features) ----------------------------------------
    cls = np.digitize(dur, [24.0, 72.0])
    freq = np.bincount(cls, minlength=3) / len(cls)
    freq = np.clip(freq, 0.01, None)
    freq = freq / freq.sum()
    b = blank("xgb")[["gap_id", "model", "fold", "seed"]]
    for j, c in enumerate(["p_b1", "p_b2", "p_b3"]):
        b[c] = freq[j]
    b["pred_bucket"] = int(freq.argmax()) + 1
    out["bucket"]["xgb"] = b
    levels = (0.05, 0.10, 0.50, 0.90, 0.95)
    for name in ("xgb", "baseline"):
        q = blank(name)[["gap_id", "model", "fold", "seed"]]
        for tau in levels:
            q[f"q{int(round(tau * 100)):02d}_h"] = float(np.quantile(dur, tau))
        out["quantile"][name] = q

    # ---- UQ: constant (same for every gap) vs adaptive (from the 20 nearest training gaps) --------
    def uq_file(name, r80, r90, lo80, hi80, lo90, hi90):
        df = blank(name)
        base = pos["xgb"]
        df["where_lat"], df["where_lon"] = rep(base[:, 0]), rep(base[:, 1])
        df["where_r80_km"], df["where_r90_km"] = rep(r80), rep(r90)
        df["when_h"] = rep(np.full(n, gm))
        df["when_lo80"], df["when_hi80"], df["when_lo90"], df["when_hi90"] = rep(lo80), rep(hi80), rep(lo90), rep(hi90)
        return df

    full = lambda v: np.full(n, float(v))
    out["uq"]["constant_uncond"] = uq_file(
        "constant_uncond", full(np.quantile(naive_dist, .8)), full(np.quantile(naive_dist, .9)),
        full(np.quantile(dur, .10)), full(np.quantile(dur, .90)), full(np.quantile(dur, .05)), full(np.quantile(dur, .95)))
    q = lambda a, t: np.quantile(a[nnk], t, axis=1)
    out["uq"]["adaptive_cqr"] = uq_file(
        "adaptive_cqr", q(naive_dist, .8), q(naive_dist, .9), q(dur, .10), q(dur, .90), q(dur, .05), q(dur, .95))
    return out
