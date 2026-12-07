"""DarkFleet M3 — WHEN models (gap duration).

Public API (contract §4.4):
    fit_predict_when(train_df, predict_df, config, seed) -> DataFrame
        columns: gap_id, when_h, q05_h, q10_h, q50_h, q90_h, q95_h, p_b1, p_b2, p_b3
    default_config(schema, model, ...) -> dict

config keys
    model                 "xgb" | "rf" | "knn" | "global_median" | "group_median"
    features              list of input columns (checked against FORBIDDEN rules)
    categorical_features  subset of features treated as categorical
    hparams               fixed hyper-parameters -> no inner tuning
                          (xgb: grid params; rf: grid params; knn: {"k": int})
    point_candidate       xgb only, with hparams: "sqerr" | "abserr" | "q50"
    group_col             group_median only
    bucket_thresholds_h   (t1, t2) approved thresholds, or None -> p_b* = NaN

Targets: models are fitted on log(duration_h); predictions are back-transformed
with exp, so the point prediction estimates the conditional MEDIAN (matches MAE).
The fitted choice is returned in result.attrs["fit_info"].

predict_df never needs label columns. Only train_df needs duration_h and ssvid.
"""

from itertools import product

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.model_selection import GroupKFold
from sklearn.neighbors import NearestNeighbors
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

QUANTILES = (0.05, 0.10, 0.50, 0.90, 0.95)
Q_COLS = ["q05_h", "q10_h", "q50_h", "q90_h", "q95_h"]
B_COLS = ["p_b1", "p_b2", "p_b3"]
OUT_COLS = ["gap_id", "when_h"] + Q_COLS + B_COLS

MODELS = ("xgb", "rf", "knn", "global_median", "group_median")
INNER_FOLDS = 3          # PENDING team approval
MIN_FREQUENCY = 10       # one-hot: rarer categories -> one "infrequent" column (PENDING approval)
MIN_GROUP_N = 10         # group median: smaller groups fall back to global median (PENDING approval)
N_JOBS = 2               # fixed for reproducibility
KNN_K_GRID = (5, 10, 20)

XGB_GRID = [
    dict(max_depth=d, n_estimators=n, learning_rate=lr, min_child_weight=c, subsample=0.8)
    for d, n, lr, c in product((3, 4, 6), (200, 500), (0.03, 0.1), (1, 5))
]
RF_GRID = [
    dict(n_estimators=n, max_depth=d, min_samples_leaf=l, max_features=f)
    for n, d, l, f in product((200, 500), (3, 6, None), (1, 5), (0.33, 1.0))
]
POINT_CANDIDATES = {
    "sqerr": "reg:squarederror",
    "abserr": "reg:absoluteerror",
    "q50": "reg:quantileerror",
}

FORBIDDEN_PREFIXES = ("on_", "post_", "grp_")
FORBIDDEN_COLUMNS = {"end", "duration_h", "log_duration_h", "gap_id", "ssvid", "vessel_id"}


# ----------------------------------------------------------------------------
# configuration helpers
# ----------------------------------------------------------------------------

def select_features(schema, allow_grp=()):
    """Allowed features from M1's schema minus every forbidden column.

    allow_grp: grp_* columns explicitly approved by the team lead as inputs
    (empty by default: the M3 spec says grp_* are never features).
    Returns (features, categorical, dropped).
    """
    allow_grp = set(allow_grp)
    allowed = list(schema["allowed_features"])
    forbidden = set(schema.get("forbidden", []))
    features, dropped = [], []
    for col in allowed:
        bad = (
            col in forbidden
            or col in FORBIDDEN_COLUMNS
            or (col.startswith(FORBIDDEN_PREFIXES) and col not in allow_grp)
        )
        (dropped if bad else features).append(col)
    categorical = [c for c in features if c in set(schema.get("categorical_features", []))]
    return features, categorical, dropped


def default_config(schema, model="xgb", allow_grp=(), bucket_thresholds_h=None,
                   hparams=None, point_candidate=None, group_col=None):
    features, categorical, _ = select_features(schema, allow_grp)
    cfg = {
        "model": model,
        "features": features,
        "categorical_features": categorical,
        "bucket_thresholds_h": None if bucket_thresholds_h is None else list(bucket_thresholds_h),
    }
    if hparams is not None:
        cfg["hparams"] = dict(hparams)
    if point_candidate is not None:
        cfg["point_candidate"] = point_candidate
    if group_col is not None:
        cfg["group_col"] = group_col
    return cfg


def check_features(features, categorical):
    bad = [c for c in features
           if c in FORBIDDEN_COLUMNS or (c.startswith(("on_", "post_")))]
    if bad:
        raise ValueError(f"Forbidden columns used as features: {bad}")
    missing = set(categorical) - set(features)
    if missing:
        raise ValueError(f"categorical_features not in features: {sorted(missing)}")


# ----------------------------------------------------------------------------
# preprocessing (fitted inside each training set only)
# ----------------------------------------------------------------------------

def _normalize_category(value):
    if isinstance(value, (list, tuple, np.ndarray)):
        return "|".join(sorted(map(str, value))) if len(value) else "MISSING"
    if value is None:
        return "MISSING"
    try:
        if bool(pd.isna(value)):
            return "MISSING"
    except (TypeError, ValueError):
        pass
    return str(value)


def _prepare(frame, features, categorical):
    X = frame[features].copy()
    for c in features:
        if c in categorical:
            X[c] = X[c].map(_normalize_category)
        else:
            X[c] = pd.to_numeric(X[c], errors="coerce").astype(float)
    return X


def _preprocessor(features, categorical, impute):
    numeric = [c for c in features if c not in categorical]
    if impute:   # RF: training-fold median + missing indicator
        num = SimpleImputer(strategy="median", add_indicator=True, keep_empty_features=True)
    else:        # XGBoost: NaN handled natively
        num = "passthrough"
    cat = OneHotEncoder(handle_unknown="ignore", min_frequency=MIN_FREQUENCY,
                        sparse_output=False)
    # sparse_threshold=0: dense output, so numeric zeros are never treated as missing by XGBoost
    return ColumnTransformer([("num", num, numeric), ("cat", cat, categorical)],
                             sparse_threshold=0.0)


def _xgb_regressor(objective, params, seed):
    model = xgb.XGBRegressor(objective=objective, tree_method="hist", device="cpu",
                             random_state=int(seed), n_jobs=N_JOBS, **params)
    if objective == "reg:quantileerror":
        model.set_params(quantile_alpha=list(QUANTILES))
    return model


def _xgb_pipeline(candidate, params, seed, features, categorical):
    return Pipeline([("pre", _preprocessor(features, categorical, impute=False)),
                     ("model", _xgb_regressor(POINT_CANDIDATES[candidate], params, seed))])


def _rf_pipeline(params, seed, features, categorical):
    return Pipeline([("pre", _preprocessor(features, categorical, impute=True)),
                     ("model", RandomForestRegressor(random_state=int(seed), n_jobs=N_JOBS,
                                                     **params))])


def _xgb_point_hours(pipe, X, candidate):
    raw = np.asarray(pipe.predict(X))
    if candidate == "q50":
        return np.exp(np.sort(raw, axis=1)[:, QUANTILES.index(0.5)])
    return np.exp(raw.reshape(-1))


def _inner_splits(train_df):
    groups = train_df["ssvid"].astype(str).to_numpy()
    if len(np.unique(groups)) < INNER_FOLDS:
        raise ValueError("Not enough vessels for inner GroupKFold.")
    return list(GroupKFold(n_splits=INNER_FOLDS).split(train_df, groups=groups))


# ----------------------------------------------------------------------------
# individual models
# ----------------------------------------------------------------------------

def _knn_predict(train_df, predict_df, k):
    xy = np.radians(train_df[["off_lat", "off_lon"]].to_numpy(float))
    q = np.radians(predict_df[["off_lat", "off_lon"]].to_numpy(float))
    if not (np.isfinite(xy).all() and np.isfinite(q).all()):
        raise ValueError("kNN needs finite off_lat/off_lon.")
    nn = NearestNeighbors(n_neighbors=min(int(k), len(train_df)),
                          algorithm="ball_tree", metric="haversine").fit(xy)
    idx = nn.kneighbors(q, return_distance=False)
    return np.median(train_df["duration_h"].to_numpy(float)[idx], axis=1)


def _fit_knn(train_df, predict_df, hp):
    if hp is not None:
        k, scores = int(hp["k"]), None
    else:
        splits = _inner_splits(train_df)
        y = train_df["duration_h"].to_numpy(float)
        scores = {}
        for cand in KNN_K_GRID:
            err = []
            for tr, va in splits:
                p = _knn_predict(train_df.iloc[tr], train_df.iloc[va], cand)
                err.extend(np.abs(y[va] - p))
            scores[cand] = float(np.mean(err))
        k = min(KNN_K_GRID, key=lambda c: (scores[c], c))
    info = {"hparams": {"k": k},
            "inner_mae_h": None if scores is None else scores[k]}
    return _knn_predict(train_df, predict_df, k), info


def _fit_rf(train_df, predict_df, hp, seed, features, categorical):
    X = _prepare(train_df, features, categorical)
    y = train_df["duration_h"].to_numpy(float)
    best = None
    if hp is None:
        splits = _inner_splits(train_df)
        for i, params in enumerate(RF_GRID):
            err = []
            for tr, va in splits:
                pipe = _rf_pipeline(params, seed, features, categorical)
                pipe.fit(X.iloc[tr], np.log(y[tr]))
                err.extend(np.abs(y[va] - np.exp(pipe.predict(X.iloc[va]))))
            score = float(np.mean(err))
            if best is None or score < best[0]:
                best = (score, i)
        hp = RF_GRID[best[1]]
    pipe = _rf_pipeline(hp, seed, features, categorical)
    pipe.fit(X, np.log(y))
    pred = np.exp(pipe.predict(_prepare(predict_df, features, categorical)))
    info = {"hparams": dict(hp), "inner_mae_h": None if best is None else best[0]}
    return pred, info


def _fit_xgb(train_df, predict_df, hp, candidate, seed, features, categorical):
    X = _prepare(train_df, features, categorical)
    Xp = _prepare(predict_df, features, categorical)
    y = train_df["duration_h"].to_numpy(float)
    ylog = np.log(y)
    best = None
    if hp is None:
        splits = _inner_splits(train_df)
        # Order is fixed: ties keep the first candidate/config.
        for cand in POINT_CANDIDATES:
            for i, params in enumerate(XGB_GRID):
                err = []
                for tr, va in splits:
                    pipe = _xgb_pipeline(cand, params, seed, features, categorical)
                    pipe.fit(X.iloc[tr], ylog[tr])
                    err.extend(np.abs(y[va] - _xgb_point_hours(pipe, X.iloc[va], cand)))
                score = float(np.mean(err))
                if best is None or score < best[0]:
                    best = (score, cand, i)
        candidate, hp = best[1], XGB_GRID[best[2]]
    if candidate not in POINT_CANDIDATES:
        raise ValueError(f"Unknown point_candidate {candidate!r}")

    point = _xgb_pipeline(candidate, hp, seed, features, categorical).fit(X, ylog)
    when_h = _xgb_point_hours(point, Xp, candidate)

    # Five quantiles: reuse the q50 model, or fit a quantile model with the same params.
    qpipe = point if candidate == "q50" else \
        _xgb_pipeline("q50", hp, seed, features, categorical).fit(X, ylog)
    raw_log_q = np.asarray(qpipe.predict(Xp))
    if raw_log_q.shape != (len(predict_df), len(QUANTILES)):
        raise ValueError("Unexpected quantile output shape.")
    crossed = (np.diff(raw_log_q, axis=1) < 0).any(axis=1)
    q_h = np.exp(np.sort(raw_log_q, axis=1))          # fix crossings by sorting per row

    info = {"hparams": dict(hp), "point_candidate": candidate,
            "inner_mae_h": None if best is None else best[0],
            "raw_crossing_rate": float(crossed.mean()),
            "n_crossed": int(crossed.sum())}
    return when_h, q_h, info, (X, Xp, hp)


def _bucket_labels(y_h, thresholds):
    t1, t2 = map(float, thresholds)
    if not (0 < t1 < t2):
        raise ValueError("bucket_thresholds_h must satisfy 0 < t1 < t2.")
    return np.digitize(y_h, [t1, t2])        # 0: y<t1, 1: t1<=y<t2, 2: y>=t2


def _bucket_priors(y_h, n, thresholds):
    counts = np.bincount(_bucket_labels(y_h, thresholds), minlength=3)
    return np.tile(counts / counts.sum(), (n, 1))


# ----------------------------------------------------------------------------
# public function
# ----------------------------------------------------------------------------

def fit_predict_when(train_df, predict_df, config: dict, seed: int) -> pd.DataFrame:
    """Fit on train_df only (including inner-CV tuning); predict predict_df.

    Returns [gap_id, when_h, q05_h, q10_h, q50_h, q90_h, q95_h, p_b1, p_b2, p_b3].
    Quantiles are filled for model="xgb" only (NaN otherwise).
    Bucket probabilities are NaN unless config["bucket_thresholds_h"] is given;
    for baselines they are the training-fold class priors.
    Must not read any other data. predict_df may contain no label columns.
    """
    config = dict(config or {})
    model = config.get("model", "xgb")
    if model not in MODELS:
        raise ValueError(f"Unknown model {model!r}; choose from {MODELS}")
    features = list(config.get("features") or [])
    categorical = list(config.get("categorical_features") or [])
    if model in ("xgb", "rf"):
        if not features:
            raise ValueError("config['features'] is required for xgb/rf (see default_config).")
        check_features(features, categorical)
    hp = config.get("hparams")
    thresholds = config.get("bucket_thresholds_h")

    # ---- input checks (predict_df needs NO labels) ----
    if len(train_df) == 0 or len(predict_df) == 0:
        raise ValueError("train_df and predict_df must be non-empty.")
    y = pd.to_numeric(train_df["duration_h"], errors="coerce").to_numpy(float)
    if not np.isfinite(y).all() or (y <= 0).any():
        raise ValueError("Training durations must be positive and finite.")
    if train_df["ssvid"].isna().any():
        raise ValueError("Training ssvid has missing values.")
    gap_ids = predict_df["gap_id"].astype(str)
    if gap_ids.isna().any() or gap_ids.duplicated().any():
        raise ValueError("predict_df gap_id must be present and unique.")
    needed = {"xgb": features, "rf": features, "knn": ["off_lat", "off_lon"],
              "global_median": [], "group_median": [config.get("group_col", "")]}[model]
    missing = [c for c in needed if c not in predict_df.columns]
    if missing:
        raise ValueError(f"predict_df missing columns: {missing}")

    out = pd.DataFrame({"gap_id": gap_ids.to_numpy()})
    for c in Q_COLS + B_COLS:
        out[c] = np.nan
    info = {"model": model}

    if model == "global_median":
        when_h = np.full(len(predict_df), float(np.median(y)))
        info["hparams"] = {}
    elif model == "group_median":
        col = config.get("group_col")
        if not col:
            raise ValueError("group_median needs config['group_col'].")
        min_n = int(config.get("min_group_n", MIN_GROUP_N))
        stats = train_df.groupby(train_df[col].map(_normalize_category))["duration_h"] \
                        .agg(["median", "count"])
        keep = stats.loc[stats["count"] >= min_n, "median"].to_dict()
        when_h = predict_df[col].map(_normalize_category).map(keep) \
                                .fillna(float(np.median(y))).to_numpy(float)
        info["hparams"] = {"group_col": col, "min_group_n": min_n}
    elif model == "knn":
        when_h, extra = _fit_knn(train_df, predict_df, hp)
        info.update(extra)
    elif model == "rf":
        when_h, extra = _fit_rf(train_df, predict_df, hp, seed, features, categorical)
        info.update(extra)
    else:  # xgb
        when_h, q_h, extra, (X, Xp, used_hp) = _fit_xgb(
            train_df, predict_df, hp, config.get("point_candidate", "q50"),
            seed, features, categorical)
        info.update(extra)
        out[Q_COLS] = q_h

    out.insert(1, "when_h", np.asarray(when_h, float))

    # ---- three time buckets ----
    if thresholds is not None:
        labels = _bucket_labels(y, thresholds)
        counts = np.bincount(labels, minlength=3)
        if model != "xgb" or (counts == 0).any():
            probs = _bucket_priors(y, len(predict_df), thresholds)
            info["bucket_model"] = "train_priors"
        else:
            clf = Pipeline([
                ("pre", _preprocessor(features, categorical, impute=False)),
                ("model", xgb.XGBClassifier(objective="multi:softprob", tree_method="hist",
                                            device="cpu", random_state=int(seed),
                                            n_jobs=N_JOBS, **used_hp)),
            ]).fit(X, labels)
            probs = clf.predict_proba(Xp)
            info["bucket_model"] = "xgb_softprob(point hparams)"
        out[B_COLS] = probs
        info["bucket_thresholds_h"] = [float(t) for t in thresholds]

    # ---- integrity ----
    out = out[OUT_COLS]
    if not (np.isfinite(out["when_h"]).all() and (out["when_h"] > 0).all()):
        raise ValueError("Non-finite or non-positive point prediction.")
    if model == "xgb":
        q = out[Q_COLS].to_numpy(float)
        if not (np.diff(q, axis=1) >= -1e-9).all():
            raise ValueError("Quantiles are not monotone after sorting.")
    if thresholds is not None:
        if not np.allclose(out[B_COLS].sum(axis=1), 1.0, atol=1e-6):
            raise ValueError("Bucket probabilities do not sum to 1.")
    out.attrs["fit_info"] = info
    return out
