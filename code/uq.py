"""
DarkFleet — M4: Uncertainty Quantification  (shared module: DarkFleet/code/uq.py)
================================================================================

Turns M2's WHERE point predictions into calibrated *reappearance regions* (geodesic
disks) and M3's WHEN predictions into calibrated *time intervals*, using split
conformal prediction with vessel-grouped calibration splits. Scope: Red Sea coast of
the Saudi EEZ only (team decision, 23 Nov 2026).

Methods
-------
WHERE  constant  : score s = haversine(pred, true) [km];      radius r = Q
       adaptive  : score s = haversine(pred, true) / sigma(x); radius r(x) = Q * sigma(x)
                   sigma(x) = auxiliary model of the expected error size, trained ONLY on
                   out-of-fold residuals inside proper-train (never calibration/validation).
WHEN   uncond    : CQR score on *constant* quantiles of proper-train log-durations
       cqr       : CQR (Romano, Patterson & Candes 2019) on M3's raw quantiles (log scale)
                   base pair q10/q90 for alpha > 0.10, q05/q95 for alpha <= 0.10.
Finite-sample conformal quantile: Q = k-th smallest score, k = ceil((n+1)(1-alpha)).
If k > n the region/interval is infinite (reported, never silently clipped).

Pre-registered design (change only with a logged deviation)
-----------------------------------------------------------
* STRICT protocol: M2/M3 models are re-tuned on proper-train in every refit (no fixed
  hparams), so calibration rows never influence model selection.
* Calibration split: GroupShuffleSplit by `ssvid`, calibration fraction 0.25, seed = CV seed.
* Levels 80% and 90% (alpha 0.20, 0.10); reliability curves at 50..95%.
* sigma: XGBoost, FIXED conservative hyper-parameters, on log1p(error_km), trained on inner
  vessel-grouped OOF residuals within proper-train; floor 1 km; rare categories (< 10, same as
  M3's MIN_FREQUENCY) -> OTHER. Any positive sigma keeps the guarantee; it only affects size.
* WHEN lower bound floored at the minimum duration observed in *proper-train* of that refit
  (left truncation; no validation label is used). Gaps below the floor are counted, not hidden.
* Coverage is evaluated on the outer validation fold only.
* Nested levels (v1.1.1): the 90% region/interval always contains the 80% one (running outer bound over
  increasing levels; only widens, so coverage cannot drop). Number of rows adjusted is logged.
* Test time (run by M5 once, after G3): same procedure on all <= 2024 data; seeds 0, 1, 2.
  Optional pre-registered variant "recent": calibrate on the most recent development year only
  (run only if that set has >= 40 gaps; otherwise reported as not run).

Guarantee & assumptions (state these in the report)
---------------------------------------------------
Split conformal gives MARGINAL coverage >= 1 - alpha if calibration and test points are
exchangeable. Violations here: (a) several gaps per vessel (mitigated by vessel-grouped splits),
(b) temporal drift for the 2025 test (coverage there is measured, not guaranteed).
Conditional (per-subgroup) coverage is NOT guaranteed and must be reported.

Interfaces used (from teammates)
--------------------------------
M1  code/load.py : load_dataset(), get_fold(df, splits_df, seed, fold), feature_columns(schema)
M1  code/geo.py  : haversine_km(lat1, lon1, lat2, lon2)              [land polygon: data/land.gpkg]
M2  code/where_model.py : fit_predict_where(train_df, predict_df, config, seed)
        -> [gap_id, where_lat, where_lon, where_lat_raw, where_lon_raw];  default_config(schema, "xgb", allow_grp=())
M3  code/when_model.py  : fit_predict_when(train_df, predict_df, config, seed)
        -> [gap_id, when_h, q05_h, q10_h, q50_h, q90_h, q95_h, p_b1, p_b2, p_b3];  default_config(schema, "xgb", allow_grp=())
Until M2/M3 deliver, the baseline functions below (same signatures) are used.
predict_df passed to M2/M3 never contains label or post-gap columns (blind_frame()).
"""

from __future__ import annotations

import hashlib
import inspect
import json
import math
import os
import time
import warnings
from dataclasses import dataclass, field, asdict
from typing import Callable, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold, GroupShuffleSplit

__version__ = "1.1.2"

# --------------------------------------------------------------------------------------
# Constants
# --------------------------------------------------------------------------------------
EARTH_RADIUS_KM = 6371.0088
ALPHAS: Tuple[float, ...] = (0.20, 0.10)                                      # 80% and 90%
RELIABILITY_ALPHAS: Tuple[float, ...] = tuple(np.round(np.arange(0.05, 0.55, 0.05), 2))  # 95%..50%
LABEL_COLS = ("on_lat", "on_lon", "duration_h", "log_duration_h", "end")
LABEL_PREFIXES = ("on_", "post_")
ID_COLS = ("gap_id", "ssvid", "vessel_id")
WHERE_OUT = ["gap_id", "where_lat", "where_lon", "where_lat_raw", "where_lon_raw"]
WHEN_OUT = ["gap_id", "when_h", "q05_h", "q10_h", "q50_h", "q90_h", "q95_h", "p_b1", "p_b2", "p_b3"]
Q_COLS = ["q05_h", "q10_h", "q50_h", "q90_h", "q95_h"]
TEAM_COLS = ["gap_id", "model", "fold", "seed", "where_lat", "where_lon", "where_r80_km",
             "where_r90_km", "when_h", "when_lo80", "when_hi80", "when_lo90", "when_hi90"]
DIAG_CONTRACT_COLS = ["gap_id", "fold", "seed", "sigma_hat_km", "where_err_km",
                      "region_sea_area_km2_80", "region_sea_area_km2_90",
                      "covered_where_80", "covered_where_90", "covered_when_80", "covered_when_90"]
PAIRINGS = (("constant", "uncond"), ("adaptive", "cqr"))   # baseline UQ, proposed UQ
SIGMA_FLOOR_KM = 1.0
SIGMA_XGB_PARAMS = dict(n_estimators=200, max_depth=2, learning_rate=0.05, min_child_weight=5,
                        subsample=0.8, colsample_bytree=0.8, reg_lambda=1.0,
                        tree_method="hist", device="cpu", n_jobs=2)
MIN_RECENT_CALIB = 40


def cqr_pair(alpha: float) -> Tuple[str, str]:
    """M3 quantile pair used as the CQR base interval for level 1 - alpha."""
    return ("q05_h", "q95_h") if alpha <= 0.10 + 1e-9 else ("q10_h", "q90_h")


def level_tag(alpha: float) -> str:
    return f"{int(round((1 - alpha) * 100))}"


# --------------------------------------------------------------------------------------
# Configuration
# --------------------------------------------------------------------------------------
@dataclass
class UQConfig:
    """All knobs of the UQ pipeline. Saved with every run; its hash is part of each checkpoint key."""
    where_model: str = "baseline"          # "baseline" or "m2"
    when_model: str = "baseline"           # "baseline" or "m3"
    where_config: dict = field(default_factory=dict)   # passed to fit_predict_where (NO 'hparams' if strict)
    when_config: dict = field(default_factory=dict)    # passed to fit_predict_when  (NO 'hparams' if strict)
    alphas: Tuple[float, ...] = ALPHAS
    calib_frac: float = 0.25
    calib_mode: str = "random"             # "random" (primary) | "recent" (pre-registered test variant)
    recent_year: Optional[int] = None      # for calib_mode="recent": calibration = gaps of this start year
    sigma_inner_folds: int = 5
    sigma_floor_km: float = SIGMA_FLOOR_KM
    min_duration_h: Optional[float] = None  # None -> proper-train minimum of each refit (pre-registered)
    strict: bool = True                     # refuse fixed hparams
    feature_cols: Optional[List[str]] = None  # allowed features (schema); required for adaptive sigma
    categorical_cols: Optional[List[str]] = None
    min_category_count: int = 10            # same as M3's MIN_FREQUENCY (team decision 24 Nov)
    land_path: Optional[str] = None         # data/land.gpkg; None -> sea area not computed
    compute_area: bool = True
    group_col: str = "ssvid"

    def to_dict(self) -> dict:
        d = asdict(self)
        d["alphas"] = list(self.alphas)
        return d

    def hash(self) -> str:
        """Config identity. The land polygon enters via its CONTENT hash (code_fingerprint), not its path."""
        d = self.to_dict(); d.pop("land_path", None); d["has_land"] = bool(self.land_path)
        return hashlib.sha256(json.dumps(d, sort_keys=True, default=str).encode()).hexdigest()[:12]

    def validate(self) -> None:
        if not 0.05 <= self.calib_frac <= 0.5:
            raise ValueError("calib_frac should be in [0.05, 0.5]")
        if any(not 0 < a < 1 for a in self.alphas):
            raise ValueError("alphas must be in (0, 1)")
        if self.calib_mode not in ("random", "recent"):
            raise ValueError("calib_mode must be 'random' or 'recent'")
        if self.calib_mode == "recent" and self.recent_year is None:
            raise ValueError("calib_mode='recent' needs recent_year")
        if self.strict:
            for name, c in (("where_config", self.where_config), ("when_config", self.when_config)):
                if "hparams" in c:
                    raise ValueError(f"Strict protocol: {name} must not contain fixed 'hparams' "
                                     "(models are re-tuned on proper-train in every refit).")
        if self.feature_cols:
            bad = [c for c in self.feature_cols if not is_allowed_feature(c)]
            if bad:
                raise ValueError(f"feature_cols contains analysis-only/label/ID columns {bad}. "
                                 "grp_*, post_*, on_* are never features — filter with uq.clean_feature_list().")
        if self.where_model not in ("baseline", "m2"):
            raise ValueError("where_model must be 'baseline' or 'm2'")
        if self.when_model not in ("baseline", "m3"):
            raise ValueError("when_model must be 'baseline' or 'm3'")


def is_allowed_feature(c: str) -> bool:
    return not (c.startswith(("grp_",) + LABEL_PREFIXES) or c in LABEL_COLS or c in ID_COLS)


def clean_feature_list(features: Sequence[str]) -> List[str]:
    """Drop columns that must never be model inputs (grp_*, post_*, on_*, labels, IDs)."""
    return [c for c in features if is_allowed_feature(c)]


def blind_frame(df: pd.DataFrame, extra_labels: Sequence[str] = ()) -> pd.DataFrame:
    """Feature-only copy: drops labels, on_*/post_* columns and any extra label names (schema)."""
    drop = [c for c in df.columns
            if c in LABEL_COLS or c.startswith(LABEL_PREFIXES) or c in set(extra_labels)]
    return df.drop(columns=drop)


# --------------------------------------------------------------------------------------
# Geometry (M1's geo.haversine_km is the source of truth; local fallback only if absent)
# --------------------------------------------------------------------------------------
try:
    from geo import haversine_km as _geo_haversine_km  # type: ignore
    _HAVE_GEO = True
except Exception:  # pragma: no cover
    _HAVE_GEO = False
_GEO_IS_VECTORIZED: Optional[bool] = None


def _haversine_local(lat1, lon1, lat2, lon2) -> np.ndarray:
    lat1, lon1, lat2, lon2 = (np.radians(np.asarray(v, dtype=float)) for v in (lat1, lon1, lat2, lon2))
    a = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    return 2 * EARTH_RADIUS_KM * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))


def haversine_km(lat1, lon1, lat2, lon2) -> np.ndarray:
    """Great-circle distance in km (vectorized); uses M1's geo.haversine_km when importable."""
    global _GEO_IS_VECTORIZED
    if not _HAVE_GEO:
        return _haversine_local(lat1, lon1, lat2, lon2)
    args = [np.asarray(v, dtype=float) for v in (lat1, lon1, lat2, lon2)]
    if args[0].ndim == 0:
        return np.asarray(_geo_haversine_km(*[float(a) for a in args]), dtype=float)
    if _GEO_IS_VECTORIZED is not False:
        try:
            out = np.asarray(_geo_haversine_km(*args), dtype=float)
            if out.shape == np.broadcast(*args).shape:
                _GEO_IS_VECTORIZED = True
                return out
        except (TypeError, ValueError):
            pass
        _GEO_IS_VECTORIZED = False
        warnings.warn("M1's geo.haversine_km is scalar-only; applied element-wise (correct, slower).")
    return np.vectorize(lambda a, b, c, d: float(_geo_haversine_km(a, b, c, d)), otypes=[float])(*args)


def using_m1_geo() -> bool:
    return _HAVE_GEO


# --------------------------------------------------------------------------------------
# Core conformal machinery
# --------------------------------------------------------------------------------------
def conformal_quantile(scores: Sequence[float], alpha: float) -> float:
    """k-th smallest score, k = ceil((n+1)(1-alpha)); +inf if k > n. NaN scores are refused."""
    s = np.asarray(scores, dtype=float)
    if s.ndim != 1 or s.size == 0:
        raise ValueError("scores must be a non-empty 1-D array")
    if np.isnan(s).any():
        raise ValueError("NaN in conformity scores — fix upstream predictions")
    n = s.size
    k = int(math.ceil((n + 1) * (1.0 - alpha) - 1e-12))
    if k > n:
        return float("inf")
    return float(np.sort(s)[k - 1])


def interval_score(y, lo, hi, alpha: float) -> np.ndarray:
    """Interval score (Gneiting & Raftery 2007, JASA). Lower is better."""
    y, lo, hi = (np.asarray(v, dtype=float) for v in (y, lo, hi))
    return (hi - lo) + (2.0 / alpha) * (lo - y) * (y < lo) + (2.0 / alpha) * (y - hi) * (y > hi)


def cqr_scores(log_y, log_qlo, log_qhi) -> np.ndarray:
    """CQR score E = max(q_lo - y, y - q_hi) on the log-duration scale."""
    return np.maximum(np.asarray(log_qlo) - np.asarray(log_y), np.asarray(log_y) - np.asarray(log_qhi))


# --------------------------------------------------------------------------------------
# Splits & leakage guards
# --------------------------------------------------------------------------------------
def assert_vessel_disjoint(group_col: str = "ssvid", **parts: pd.DataFrame) -> None:
    names = list(parts)
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            overlap = set(parts[names[i]][group_col]) & set(parts[names[j]][group_col])
            if overlap:
                raise AssertionError(f"Vessel leakage: {len(overlap)} vessel(s) in both "
                                     f"'{names[i]}' and '{names[j]}', e.g. {sorted(map(str, overlap))[:3]}")


def assert_no_labels(df: pd.DataFrame, name: str = "predict_df") -> None:
    present = [c for c in df.columns if c in LABEL_COLS or c.startswith(LABEL_PREFIXES)]
    if present:
        raise AssertionError(f"{name} must not contain label/post-gap columns, found: {present}")


def split_proper_calib(train_df: pd.DataFrame, seed: int, calib_frac: float = 0.25,
                       group_col: str = "ssvid", mode: str = "random",
                       recent_year: Optional[int] = None) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Vessel-grouped split of an outer training set into proper-train and calibration.

    random : GroupShuffleSplit (calib_frac of vessels, random_state=seed)  [primary]
    recent : calibration = all gaps starting in `recent_year`; every vessel in it is removed
             from proper-train (vessel-disjoint)                            [test-time variant]
    """
    if mode == "random":
        gss = GroupShuffleSplit(n_splits=1, test_size=calib_frac, random_state=seed)
        idx_p, idx_c = next(gss.split(train_df, groups=train_df[group_col]))
        proper, calib = train_df.iloc[idx_p].copy(), train_df.iloc[idx_c].copy()
    elif mode == "recent":
        if "year" not in train_df.columns:
            raise ValueError("calib_mode='recent' needs a 'year' column (gap start year)")
        calib = train_df[train_df["year"] == recent_year].copy()
        proper = train_df[~train_df[group_col].isin(set(calib[group_col]))].copy()
        if len(calib) < MIN_RECENT_CALIB:
            raise ValueError(f"recent calibration set has {len(calib)} gaps < {MIN_RECENT_CALIB} "
                             "(pre-registered minimum) — variant not run")
    else:
        raise ValueError(mode)
    assert_vessel_disjoint(group_col, proper=proper, calib=calib)
    return proper, calib


# --------------------------------------------------------------------------------------
# Baseline models (same signatures as M2/M3)
# --------------------------------------------------------------------------------------
def baseline_fit_predict_where(train_df, predict_df, config=None, seed=0) -> pd.DataFrame:
    """Naive WHERE baseline: reappears where it vanished (off position)."""
    out = pd.DataFrame({"gap_id": predict_df["gap_id"].values,
                        "where_lat": predict_df["off_lat"].values.astype(float),
                        "where_lon": predict_df["off_lon"].values.astype(float)})
    out["where_lat_raw"], out["where_lon_raw"] = out["where_lat"], out["where_lon"]
    return out[WHERE_OUT]


def baseline_fit_predict_when(train_df, predict_df, config=None, seed=0) -> pd.DataFrame:
    """Unconditional WHEN baseline: training-fold median and empirical quantiles of duration."""
    d = train_df["duration_h"].astype(float).values
    q = {name: float(np.quantile(d, p)) for name, p in
         (("q05_h", .05), ("q10_h", .10), ("q50_h", .50), ("q90_h", .90), ("q95_h", .95))}
    out = pd.DataFrame({"gap_id": predict_df["gap_id"].values, "when_h": np.full(len(predict_df), q["q50_h"])})
    for k, v in q.items():
        out[k] = v
    for k in ("p_b1", "p_b2", "p_b3"):
        out[k] = np.nan
    return out[WHEN_OUT]


def resolve_where_fn(name: str) -> Callable:
    if name == "baseline":
        return baseline_fit_predict_where
    from where_model import fit_predict_where  # M2
    return fit_predict_where


def resolve_when_fn(name: str) -> Callable:
    if name == "baseline":
        return baseline_fit_predict_when
    from when_model import fit_predict_when  # M3
    return fit_predict_when


def _align(out: pd.DataFrame, predict_df: pd.DataFrame, what: str) -> pd.DataFrame:
    ids = predict_df["gap_id"].astype(str).values
    o = out.copy()
    o["gap_id"] = o["gap_id"].astype(str)
    if o["gap_id"].duplicated().any():
        raise ValueError(f"{what} returned duplicate gap_ids")
    o = o.set_index("gap_id").reindex(ids)
    return o.reset_index().rename(columns={"index": "gap_id"})


def _check_where_output(out: pd.DataFrame, predict_df: pd.DataFrame) -> pd.DataFrame:
    missing = [c for c in ("gap_id", "where_lat", "where_lon") if c not in out.columns]
    if missing:
        raise ValueError(f"fit_predict_where output missing columns {missing}")
    o = _align(out, predict_df, "fit_predict_where")
    if o[["where_lat", "where_lon"]].isna().any().any() or not np.isfinite(o[["where_lat", "where_lon"]].values).all():
        raise ValueError("fit_predict_where returned NaN/inf or missing gap_ids")
    return o


def _check_when_output(out: pd.DataFrame, predict_df: pd.DataFrame) -> pd.DataFrame:
    missing = [c for c in ["gap_id", "when_h"] + Q_COLS if c not in out.columns]
    if missing:
        raise ValueError(f"fit_predict_when output missing columns {missing}")
    o = _align(out, predict_df, "fit_predict_when")
    if o[["when_h"] + Q_COLS].isna().any().any():
        raise ValueError("fit_predict_when returned NaN or missing gap_ids")
    if (o[Q_COLS] <= 0).any().any() or (o["when_h"] <= 0).any():
        raise ValueError("Durations/quantiles must be > 0 hours (log scale is used)")
    if (np.diff(o[Q_COLS].values, axis=1) < -1e-9).any():
        raise ValueError("Duration quantiles are not monotone — M3 must sort them per row")
    return o


# --------------------------------------------------------------------------------------
# Sigma model (expected WHERE error size), fit on proper-train only
# --------------------------------------------------------------------------------------
def _norm_cat(v) -> str:
    if isinstance(v, (list, tuple, np.ndarray)):
        return "|".join(sorted(map(str, v))) if len(v) else "MISSING"
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return "MISSING"
    return str(v)


class FoldEncoder:
    """Numeric passthrough (NaN kept for XGBoost) + one-hot categoricals; rare levels -> OTHER.
    Fitted on proper-train only; unseen levels map to OTHER."""

    def __init__(self, numeric_cols: List[str], categorical_cols: List[str], min_count: int = 10):
        self.numeric_cols, self.categorical_cols, self.min_count = list(numeric_cols), list(categorical_cols), min_count
        self.levels_: Dict[str, List[str]] = {}
        self.columns_: List[str] = []

    def _cat(self, df, c):
        return df[c].map(_norm_cat)

    def fit(self, df: pd.DataFrame) -> "FoldEncoder":
        for c in self.categorical_cols:
            vc = self._cat(df, c).value_counts()
            self.levels_[c] = sorted(vc[vc >= self.min_count].index.tolist())
        self.columns_ = list(self._transform(df).columns)
        return self

    def _transform(self, df: pd.DataFrame) -> pd.DataFrame:
        X = (df[self.numeric_cols].apply(pd.to_numeric, errors="coerce").astype(float).copy()
             if self.numeric_cols else pd.DataFrame(index=df.index))
        for c in self.categorical_cols:
            v = self._cat(df, c)
            v = v.where(v.isin(self.levels_[c]), "OTHER")
            for lvl in self.levels_[c] + ["OTHER"]:
                X[f"{c}__{lvl}"] = (v == lvl).astype(float)
        return X

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        return self._transform(df).reindex(columns=self.columns_, fill_value=0.0)


def _split_feature_types(df, feature_cols, categorical_cols):
    if categorical_cols is None:
        categorical_cols = [c for c in feature_cols if not pd.api.types.is_numeric_dtype(df[c])]
    return [c for c in feature_cols if c not in categorical_cols], [c for c in categorical_cols if c in feature_cols]


@dataclass
class SigmaModel:
    encoder: FoldEncoder
    model: object
    floor_km: float
    n_oof: int
    oof_median_err_km: float

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        pred = np.expm1(self.model.predict(self.encoder.transform(df).values))
        return np.maximum(pred, self.floor_km)


def oof_where_errors(proper, where_fn, where_config, seed, n_inner, group_col="ssvid",
                     extra_labels: Sequence[str] = ()) -> np.ndarray:
    """OOF WHERE errors (km) inside proper-train via inner vessel-grouped folds.
    Each inner fit calls the full where_fn (it tunes itself — strict protocol)."""
    k = min(n_inner, proper[group_col].nunique())
    if k < 2:
        raise ValueError("Too few vessels in proper-train for inner OOF residuals")
    rng = np.random.default_rng(seed)
    uniq = proper[group_col].unique()
    perm = dict(zip(uniq, rng.permutation(len(uniq))))
    groups = proper[group_col].map(perm).values
    errs = np.full(len(proper), np.nan)
    for tr_idx, va_idx in GroupKFold(n_splits=k).split(proper, groups=groups):
        tr, va = proper.iloc[tr_idx], proper.iloc[va_idx]
        va_feat = blind_frame(va, extra_labels)
        pred = _check_where_output(where_fn(tr, va_feat, dict(where_config), seed), va_feat)
        errs[va_idx] = haversine_km(pred["where_lat"].values, pred["where_lon"].values,
                                    va["on_lat"].values, va["on_lon"].values)
    if np.isnan(errs).any():
        raise RuntimeError("OOF errors incomplete")
    return errs


def fit_sigma_model(proper, where_fn, cfg: UQConfig, seed: int, extra_labels: Sequence[str] = ()) -> SigmaModel:
    if not cfg.feature_cols:
        raise ValueError("cfg.feature_cols is required for the adaptive method")
    from xgboost import XGBRegressor
    errs = oof_where_errors(proper, where_fn, cfg.where_config, seed, cfg.sigma_inner_folds, cfg.group_col,
                            extra_labels)
    num, cat = _split_feature_types(proper, cfg.feature_cols, cfg.categorical_cols)
    enc = FoldEncoder(num, cat, cfg.min_category_count).fit(proper)
    model = XGBRegressor(random_state=int(seed), **SIGMA_XGB_PARAMS)
    model.fit(enc.transform(proper).values, np.log1p(errs))
    return SigmaModel(enc, model, cfg.sigma_floor_km, len(errs), float(np.median(errs)))


# --------------------------------------------------------------------------------------
# Sea area of a geodesic disk (equal-area projection centered on the disk)
# --------------------------------------------------------------------------------------
class SeaAreaCalculator:
    """Area (km^2) of a geodesic disk and of its sea part (disk minus land, LAEA centered on the disk).
    Disk boundary = 180 geodesic points (pyproj.Geod.fwd). Cached on (lat, lon, radius) rounded."""

    def __init__(self, land_path: Optional[str], n_vertices: int = 180):
        import geopandas as gpd
        from pyproj import Geod
        from shapely.strtree import STRtree
        self.geod, self.n_vertices = Geod(ellps="WGS84"), n_vertices
        self._cache: Dict[Tuple[float, float, float], Tuple[float, float]] = {}
        self.land_geoms = []
        if land_path:
            land = gpd.read_file(land_path)
            land = land.set_crs(4326) if land.crs is None else land.to_crs(4326)
            self.land_geoms = [g for g in land.geometry.explode(index_parts=False) if g is not None and not g.is_empty]
        self.tree = STRtree(self.land_geoms) if self.land_geoms else None

    def disk_and_sea_area(self, lat: float, lon: float, radius_km: float) -> Tuple[float, float]:
        if not np.isfinite(radius_km):
            return float("inf"), float("inf")
        key = (round(float(lat), 4), round(float(lon), 4), round(float(radius_km), 1))
        if key in self._cache:
            return self._cache[key]
        from shapely.geometry import Polygon
        from shapely.ops import transform as shp_transform
        from pyproj import Transformer
        az = np.linspace(0, 360, self.n_vertices, endpoint=False)
        r_m = max(radius_km, 1e-3) * 1000.0
        lons, lats, _ = self.geod.fwd(np.full_like(az, lon), np.full_like(az, lat), az, np.full_like(az, r_m))
        disk_ll = Polygon(zip(lons, lats))
        if not disk_ll.is_valid:
            disk_ll = disk_ll.buffer(0)
        laea = Transformer.from_crs("EPSG:4326", f"+proj=laea +lat_0={lat} +lon_0={lon} +datum=WGS84 +units=m",
                                    always_xy=True).transform
        disk_area = shp_transform(laea, disk_ll).area / 1e6
        land_area = 0.0
        if self.tree is not None:
            for idx in self.tree.query(disk_ll):
                inter = self.land_geoms[int(idx)].intersection(disk_ll)
                if not inter.is_empty:
                    land_area += shp_transform(laea, inter).area / 1e6
        res = (disk_area, max(disk_area - land_area, 0.0))
        self._cache[key] = res
        return res


# --------------------------------------------------------------------------------------
# One refit: fit on proper-train, calibrate on calibration, predict (and score) predict_df
# --------------------------------------------------------------------------------------
def calibrate_and_predict(train_df: pd.DataFrame, predict_df: pd.DataFrame, cfg: UQConfig, seed: int,
                          area_calc: Optional[SeaAreaCalculator] = None,
                          labels_df: Optional[pd.DataFrame] = None,
                          require_disjoint_predict: bool = True,
                          extra_labels: Sequence[str] = ()) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict]:
    """Core of M4. Returns (predictions in team format, diagnostics, reliability, info).

    predict_df must be label-free. labels_df (gap_id, on_lat, on_lon, duration_h) -> diagnostics.
    require_disjoint_predict: True in CV; False for the temporal test (2025 vessels may appear
    in <= 2024 — M5 reports seen vs unseen); proper-train vs calibration is always disjoint.
    """
    cfg.validate()
    t0 = time.time()
    assert_no_labels(predict_df, "predict_df")
    where_fn, when_fn = resolve_where_fn(cfg.where_model), resolve_when_fn(cfg.when_model)

    proper, calib = split_proper_calib(train_df, seed, cfg.calib_frac, cfg.group_col, cfg.calib_mode, cfg.recent_year)
    if require_disjoint_predict:
        assert_vessel_disjoint(cfg.group_col, proper=proper, calib=calib, predict=predict_df)
    calib_feat = blind_frame(calib, extra_labels)

    # point / quantile models on proper-train ONLY (strict: they tune internally)
    both = pd.concat([calib_feat, predict_df], ignore_index=True)
    where_pred = _check_where_output(where_fn(proper, both, dict(cfg.where_config), seed), both)
    t_where = time.time() - t0
    when_pred = _check_when_output(when_fn(proper, both, dict(cfg.when_config), seed), both)
    t_when = time.time() - t0 - t_where
    nc = len(calib)
    wp_c, wp_p = where_pred.iloc[:nc].reset_index(drop=True), where_pred.iloc[nc:].reset_index(drop=True)
    wh_c, wh_p = when_pred.iloc[:nc].reset_index(drop=True), when_pred.iloc[nc:].reset_index(drop=True)

    adaptive = bool(cfg.feature_cols)
    sig_c = sig_p = None
    t1 = time.time()
    if adaptive:
        sigma = fit_sigma_model(proper, where_fn, cfg, seed, extra_labels)
        sig_c, sig_p = sigma.predict(calib), sigma.predict(predict_df)
    else:
        warnings.warn("cfg.feature_cols not set -> adaptive WHERE method skipped")
    t_sigma = time.time() - t1

    err_c = haversine_km(wp_c["where_lat"].values, wp_c["where_lon"].values, calib["on_lat"].values, calib["on_lon"].values)
    log_y_c = np.log(calib["duration_h"].astype(float).values)
    log_d_proper = np.log(proper["duration_h"].astype(float).values)
    floor = float(cfg.min_duration_h) if cfg.min_duration_h else float(proper["duration_h"].min())

    info = {"n_proper": len(proper), "n_calib": nc, "n_predict": len(predict_df),
            "n_vessels_proper": int(proper[cfg.group_col].nunique()),
            "n_vessels_calib": int(calib[cfg.group_col].nunique()),
            "seed": seed, "duration_floor_h": floor, "calib_mode": cfg.calib_mode,
            "t_where_s": round(t_where, 1), "t_when_s": round(t_when, 1), "t_sigma_s": round(t_sigma, 1)}
    if adaptive:
        info["sigma_oof_median_err_km"] = sigma.oof_median_err_km

    all_alphas = sorted(set(cfg.alphas) | set(RELIABILITY_ALPHAS), reverse=True)
    n = len(predict_df)
    radii, intervals, Q = {}, {}, {}
    for a in all_alphas:
        t = level_tag(a)
        Q[("where_const", a)] = conformal_quantile(err_c, a)
        radii[("constant", t)] = np.full(n, Q[("where_const", a)])
        if adaptive:
            Q[("where_adapt", a)] = conformal_quantile(err_c / sig_c, a)
            radii[("adaptive", t)] = Q[("where_adapt", a)] * sig_p
        u_lo, u_hi = np.quantile(log_d_proper, a / 2), np.quantile(log_d_proper, 1 - a / 2)
        Q[("when_uncond", a)] = qu = conformal_quantile(cqr_scores(log_y_c, np.full(nc, u_lo), np.full(nc, u_hi)), a)
        intervals[("uncond", t)] = (np.full(n, max(math.exp(u_lo - qu), floor)), np.full(n, math.exp(u_hi + qu)))
        lo_n, hi_n = cqr_pair(a)
        Q[("when_cqr", a)] = qc = conformal_quantile(
            cqr_scores(log_y_c, np.log(wh_c[lo_n].values), np.log(wh_c[hi_n].values)), a)
        intervals[("cqr", t)] = (np.maximum(np.exp(np.log(wh_p[lo_n].values) - qc), floor),
                                 np.exp(np.log(wh_p[hi_n].values) + qc))
    # Nesting across levels (v1.1.1): a higher-level region/interval must contain every lower-level one.
    # CQR calibrates each level separately (q10/q90 vs q05/q95), so per row the 90% bound can fall inside
    # the 80% bound. Taking the running outer bound over increasing nominal levels only WIDENS higher-level
    # sets, so marginal coverage cannot decrease (the conformal guarantee is preserved; slightly conservative).
    # count rows that are NOT nested before the fix, for the reported levels (what a reader would check)
    lv_rep = sorted(cfg.alphas, reverse=True)
    n_nest_fixed = 0
    for a1, a2 in zip(lv_rep, lv_rep[1:]):
        t1, t2 = level_tag(a1), level_tag(a2)
        bad = np.zeros(len(predict_df), bool)
        for w_m in ("constant", "adaptive"):
            if (w_m, t1) in radii:
                bad |= radii[(w_m, t2)] < radii[(w_m, t1)] - 1e-9
        for t_m in ("uncond", "cqr"):
            bad |= (intervals[(t_m, t2)][0] > intervals[(t_m, t1)][0] + 1e-9) | (intervals[(t_m, t2)][1] < intervals[(t_m, t1)][1] - 1e-9)
        n_nest_fixed += int(bad.sum())
    for w_m in ("constant", "adaptive"):
        prev = None
        for a in all_alphas:                                   # all_alphas: nominal ascending
            key = (w_m, level_tag(a))
            if key in radii:
                if prev is not None:
                    radii[key] = np.maximum(radii[key], prev)
                prev = radii[key]
    for t_m in ("uncond", "cqr"):
        p_lo = p_hi = None
        for a in all_alphas:
            key = (t_m, level_tag(a))
            lo, hi = intervals[key]
            if p_lo is not None:
                lo, hi = np.minimum(lo, p_lo), np.maximum(hi, p_hi)
                intervals[key] = (lo, hi)
            p_lo, p_hi = lo, hi
    info["n_nesting_fixed"] = n_nest_fixed      # rows (this refit) where the raw 90% set did not contain the 80% set
    for (name, a), q in Q.items():
        if a in cfg.alphas:
            info[f"Q_{name}_{level_tag(a)}"] = q
            if not np.isfinite(q):
                warnings.warn(f"Infinite conformal quantile for {name} at {1 - a:.0%} (n_calib={nc})")

    base = pd.DataFrame({"gap_id": predict_df["gap_id"].astype(str).values,
                         "where_lat": wp_p["where_lat"].values, "where_lon": wp_p["where_lon"].values,
                         "when_h": wh_p["when_h"].values})
    rows = []
    for w_m, t_m in PAIRINGS:
        if w_m == "adaptive" and not adaptive:
            continue
        d = base.copy()
        d["model"] = f"{cfg.where_model}|{cfg.when_model}|{w_m}+{t_m}"
        for a in cfg.alphas:
            t = level_tag(a)
            d[f"where_r{t}_km"] = radii[(w_m, t)]
            d[f"when_lo{t}"], d[f"when_hi{t}"] = intervals[(t_m, t)]
        rows.append(d)
    preds = pd.concat(rows, ignore_index=True)
    lv = sorted(cfg.alphas, reverse=True)                      # nominal ascending
    for a1, a2 in zip(lv, lv[1:]):
        t1, t2 = level_tag(a1), level_tag(a2)
        ok = ((preds[f"where_r{t2}_km"] >= preds[f"where_r{t1}_km"] - 1e-9) &
              (preds[f"when_lo{t2}"] <= preds[f"when_lo{t1}"] + 1e-9) & (preds[f"when_hi{t2}"] >= preds[f"when_hi{t1}"] - 1e-9))
        if not ok.all():
            raise AssertionError(f"{(~ok).sum()} rows: {t2}% set does not contain the {t1}% set")

    diag, rel = pd.DataFrame(), pd.DataFrame()
    if labels_df is not None:
        lab = labels_df.assign(gap_id=labels_df["gap_id"].astype(str)).set_index("gap_id").reindex(base["gap_id"].values)
        if lab[["on_lat", "on_lon", "duration_h"]].isna().any().any():
            raise ValueError("labels_df is missing labels for some predict rows")
        err_p = haversine_km(base["where_lat"].values, base["where_lon"].values, lab["on_lat"].values, lab["on_lon"].values)
        y_p = lab["duration_h"].astype(float).values
        diag = pd.DataFrame({"gap_id": base["gap_id"].values, "seed": seed, "where_err_km": err_p,
                             "when_true_h": y_p, "when_h": base["when_h"].values,
                             "below_floor": (y_p < floor).astype(int),
                             "sigma_hat_km": sig_p if adaptive else np.nan})
        for a in cfg.alphas:
            t = level_tag(a)
            for w_m in ("constant", "adaptive"):
                if (w_m, t) in radii:
                    diag[f"r{t}_{w_m}_km"] = radii[(w_m, t)]
                    diag[f"covered_where_{t}_{w_m}"] = (err_p <= radii[(w_m, t)]).astype(int)
            for t_m in ("uncond", "cqr"):
                lo, hi = intervals[(t_m, t)]
                diag[f"lo{t}_{t_m}"], diag[f"hi{t}_{t_m}"] = lo, hi
                diag[f"covered_when_{t}_{t_m}"] = ((y_p >= lo) & (y_p <= hi)).astype(int)
                diag[f"width{t}_{t_m}_h"] = hi - lo
                diag[f"iscore{t}_{t_m}"] = interval_score(y_p, lo, hi, a)
        if area_calc is not None and cfg.compute_area:
            for a in cfg.alphas:
                t = level_tag(a)
                for w_m in ("constant", "adaptive"):
                    if (w_m, t) not in radii:
                        continue
                    ar = [area_calc.disk_and_sea_area(la, lo, r) for la, lo, r in
                          zip(base["where_lat"].values, base["where_lon"].values, radii[(w_m, t)])]
                    diag[f"disk_area_km2_{t}_{w_m}"] = [x[0] for x in ar]
                    diag[f"sea_area_km2_{t}_{w_m}"] = [x[1] for x in ar]
        rel_rows = []
        for a in RELIABILITY_ALPHAS:
            t = level_tag(a)
            for w_m in ("constant", "adaptive"):
                if (w_m, t) in radii:
                    rel_rows.append({"seed": seed, "task": "WHERE", "method": w_m, "nominal": round(1 - a, 2),
                                     "coverage": float(np.mean(err_p <= radii[(w_m, t)]))})
            for t_m in ("uncond", "cqr"):
                lo, hi = intervals[(t_m, t)]
                rel_rows.append({"seed": seed, "task": "WHEN", "method": t_m, "nominal": round(1 - a, 2),
                                 "coverage": float(np.mean((y_p >= lo) & (y_p <= hi)))})
        rel = pd.DataFrame(rel_rows)
    info["t_total_s"] = round(time.time() - t0, 1)
    return preds, diag, rel, info


def fit_predict_uq(train_df: pd.DataFrame, predict_df: pd.DataFrame, config: dict, seed: int) -> pd.DataFrame:
    """Contract function for M5's sealed test run (§4.3).

    Splits train_df by vessel into proper-train/calibration, fits M2/M3 models (via their
    fit_predict_* functions) and sigma on proper-train, calibrates, and returns calibrated
    predictions for predict_df in the team format — one row per gap per UQ pairing
    ('model' = '<where>|<when>|constant+uncond' or '...|adaptive+cqr').
    predict_df may contain NO label columns; labels are never required. `config` = dict of
    UQConfig fields (results/uq_test_config.json written by the M4 notebook).
    """
    cfg = config if isinstance(config, UQConfig) else UQConfig(**{k: v for k, v in config.items()
                                                                     if k in UQConfig.__dataclass_fields__})
    preds, _, _, _ = calibrate_and_predict(train_df, blind_frame(predict_df), cfg, seed,
                                           area_calc=None, labels_df=None, require_disjoint_predict=False)
    preds["fold"], preds["seed"] = -1, seed
    return preds[TEAM_COLS]


# --------------------------------------------------------------------------------------
# Fingerprints & cross-validation runner with per-(seed, fold) checkpoints
# --------------------------------------------------------------------------------------
def data_fingerprint(df: pd.DataFrame, splits_df: pd.DataFrame) -> str:
    d = df.sort_values("gap_id").reset_index(drop=True)
    d = d[sorted(d.columns)].astype(str)
    s = splits_df.sort_values([c for c in ("seed", "gap_id") if c in splits_df.columns]).reset_index(drop=True)
    s = s[sorted(s.columns)].astype(str)
    h = hashlib.sha256()
    h.update(d.to_csv(index=False).encode())
    h.update(s.to_csv(index=False).encode())
    return h.hexdigest()[:12]


def _file_sha(path: Optional[str]) -> str:
    if not path or not os.path.exists(path):
        return "absent"
    with open(path, "rb") as fh:
        return hashlib.sha256(fh.read()).hexdigest()


def code_fingerprint(cfg: UQConfig) -> Dict[str, str]:
    """SHA-256 of every code file the run depends on + library versions. Part of the checkpoint key,
    so a changed when_model.py / where_model.py / geo.py / uq.py can never reuse old results."""
    import sklearn, xgboost
    files = {"uq.py": __file__}
    if cfg.where_model == "m2":
        files["where_model.py"] = inspect.getsourcefile(resolve_where_fn("m2"))
    if cfg.when_model == "m3":
        files["when_model.py"] = inspect.getsourcefile(resolve_when_fn("m3"))
    if _HAVE_GEO:
        files["geo.py"] = inspect.getsourcefile(_geo_haversine_km)
    if cfg.land_path and cfg.compute_area:
        files["land.gpkg"] = cfg.land_path
    fp = {k: _file_sha(v) for k, v in files.items()}
    fp.update({"numpy": np.__version__, "pandas": pd.__version__, "sklearn": sklearn.__version__,
               "xgboost": xgboost.__version__})
    return fp


def _ckpt(ckpt_dir, key, seed, fold, kind):
    return os.path.join(ckpt_dir, f"uq_{key}_s{seed}_f{fold}_{kind}.parquet")


def run_cv(df: pd.DataFrame, splits_df: pd.DataFrame, cfg: UQConfig, get_fold: Callable,
           seeds: Iterable[int] = (0, 1, 2), folds: Iterable[int] = (0, 1, 2, 3, 4),
           ckpt_dir: str = "checkpoints", resume: bool = True, verbose: bool = True,
           extra_labels: Sequence[str] = ()) -> Dict[str, object]:
    """Nested UQ over all outer (seed, fold) units. Each finished unit is saved immediately;
    with resume=True a unit is reused ONLY if config, data, code and library versions all match.
    The official result = one complete clean run (resume=False) on a fresh runtime."""
    cfg.validate()
    os.makedirs(ckpt_dir, exist_ok=True)   # M4's own checkpoint folder inside results/
    dkey = data_fingerprint(df, splits_df)
    cfp = code_fingerprint(cfg)
    ckey = hashlib.sha256(json.dumps(cfp, sort_keys=True).encode()).hexdigest()[:12]
    key = f"{cfg.hash()}_d{dkey}_c{ckey}"
    with open(os.path.join(ckpt_dir, f"uq_{key}_config.json"), "w") as fh:
        json.dump({"config": cfg.to_dict(), "data_fingerprint": dkey, "code": cfp, "uq_version": __version__},
                  fh, indent=2, default=str)
    area_calc = SeaAreaCalculator(cfg.land_path) if (cfg.compute_area and cfg.land_path) else None
    P, D, R, I = [], [], [], []
    n_cached = 0
    for seed in seeds:
        for fold in folds:
            paths = {k: _ckpt(ckpt_dir, key, seed, fold, k) for k in ("pred", "diag", "rel", "info")}
            if resume and all(os.path.exists(p) for p in paths.values()):
                p, d, r, i = (pd.read_parquet(paths[k]) for k in ("pred", "diag", "rel", "info"))
                n_cached += 1
                if verbose:
                    print(f"[cached] seed={seed} fold={fold}")
            else:
                t0 = time.time()
                train_df, valid_df = get_fold(df, splits_df, seed, fold)
                assert_vessel_disjoint(cfg.group_col, train=train_df, valid=valid_df)
                labels = valid_df[["gap_id", "on_lat", "on_lon", "duration_h"]]
                p, d, r, info = calibrate_and_predict(train_df, blind_frame(valid_df, extra_labels), cfg, seed,
                                                      area_calc, labels, extra_labels=extra_labels)
                p["fold"], p["seed"] = fold, seed
                d["fold"], r["fold"] = fold, fold
                info.update({"fold": fold, "config_hash": cfg.hash(), "data_fingerprint": dkey,
                             "code_fingerprint": ckey, "uq_version": __version__})
                i = pd.DataFrame([{k: (json.dumps(v) if isinstance(v, (tuple, list, dict)) else v)
                                   for k, v in info.items()}])
                for k, obj in (("pred", p), ("diag", d), ("rel", r), ("info", i)):
                    obj.to_parquet(paths[k], index=False)
                if verbose:
                    print(f"[done]   seed={seed} fold={fold}  n_calib={info['n_calib']}  {time.time() - t0:.0f}s "
                          f"(where {info['t_where_s']}s, when {info['t_when_s']}s, sigma {info['t_sigma_s']}s)", flush=True)
            P.append(p); D.append(d); R.append(r); I.append(i)
    out = {"predictions": pd.concat(P, ignore_index=True)[TEAM_COLS],
           "diagnostics": pd.concat(D, ignore_index=True),
           "reliability": pd.concat(R, ignore_index=True),
           "calib_info": pd.concat(I, ignore_index=True),
           "key": key, "code_fingerprint": cfp, "data_fingerprint": dkey, "n_cached": n_cached}
    _validate_cv_output(out["predictions"], splits_df, seeds)
    return out


def _validate_cv_output(preds: pd.DataFrame, splits_df: pd.DataFrame, seeds) -> None:
    test = splits_df["is_temporal_test"].astype(str).str.lower().isin(["true", "1"])
    cv_ids = set(splits_df.loc[~test, "gap_id"].astype(str))
    test_ids = set(splits_df.loc[test, "gap_id"].astype(str))
    for (seed, model), g in preds.groupby(["seed", "model"]):
        ids = g["gap_id"].astype(str)
        if ids.duplicated().any():
            raise AssertionError(f"Duplicate gap_ids for seed={seed} model={model}")
        if set(ids) != cv_ids:
            raise AssertionError(f"seed={seed} model={model}: predicted gaps != CV gaps ({len(set(ids) ^ cv_ids)} differ)")
        if set(ids) & test_ids:
            raise AssertionError("2025 test gaps found in CV predictions")


def contract_diag(diag: pd.DataFrame, w_m: str, t_m: str) -> pd.DataFrame:
    """Per-pairing diagnostics with exactly the §4.2 columns."""
    out = diag[["gap_id", "fold", "seed", "sigma_hat_km", "where_err_km"]].copy()
    if w_m == "constant":
        out["sigma_hat_km"] = np.nan
    for t in ("80", "90"):
        out[f"region_sea_area_km2_{t}"] = diag.get(f"sea_area_km2_{t}_{w_m}", np.nan)
        out[f"covered_where_{t}"] = diag[f"covered_where_{t}_{w_m}"]
        out[f"covered_when_{t}"] = diag[f"covered_when_{t}_{t_m}"]
    return out[DIAG_CONTRACT_COLS]


def save_outputs(out: Dict[str, object], cfg: UQConfig, predictions_dir: str, results_dir: str,
                 suffix: str = "") -> List[str]:
    """Team-format predictions (one file per UQ pairing, §4.1), contract diagnostics (§4.2), full diagnostics,
    reliability and calibration info. Folders must already exist (created by the lead)."""
    for d in (predictions_dir, results_dir):
        if not os.path.isdir(d):
            raise FileNotFoundError(f"Team folder missing: {d} — ask the lead (do not create it)")
    tag = f"{cfg.where_model}__{cfg.when_model}"
    written = []
    preds, diag = out["predictions"], out["diagnostics"]
    for w_m, t_m in PAIRINGS:
        model = f"{cfg.where_model}|{cfg.when_model}|{w_m}+{t_m}"
        g = preds[preds["model"] == model]
        if g.empty:
            continue
        p = os.path.join(predictions_dir, f"uq_{tag}__{w_m}_{t_m}{suffix}.csv")
        g.sort_values(["seed", "fold", "gap_id"]).to_csv(p, index=False); written.append(p)
        p = os.path.join(predictions_dir, f"uq_diag_{tag}__{w_m}_{t_m}{suffix}.csv")
        contract_diag(diag, w_m, t_m).sort_values(["seed", "fold", "gap_id"]).to_csv(p, index=False); written.append(p)
    for name, obj in (("uq_diag_full", diag), ("uq_reliability", out["reliability"]), ("uq_calib_info", out["calib_info"])):
        folder = predictions_dir if name == "uq_diag_full" else results_dir
        p = os.path.join(folder, f"{name}_{tag}{suffix}.csv")
        obj.to_csv(p, index=False); written.append(p)
    return written


# --------------------------------------------------------------------------------------
# Development summaries (official tables & tests: M5's evaluate.py / statistics)
# --------------------------------------------------------------------------------------
def _boot_index(groups: np.ndarray):
    uniq, inv = np.unique(np.asarray(groups).astype(str), return_inverse=True)
    return [np.where(inv == g)[0] for g in range(len(uniq))]


def cluster_bootstrap_ci(values, groups, stat: Callable = np.mean, B: int = 2000, seed: int = 0,
                         level: float = 0.95) -> Tuple[float, float, float]:
    """Point estimate and percentile CI, resampling VESSELS with replacement."""
    values = np.asarray(values, dtype=float)
    idx = _boot_index(groups)
    rng = np.random.default_rng(seed)
    boots = np.array([stat(values[np.concatenate([idx[i] for i in rng.integers(0, len(idx), len(idx))])])
                      for _ in range(B)])
    lo, hi = np.nanquantile(boots, [(1 - level) / 2, 1 - (1 - level) / 2])
    return float(stat(values)), float(lo), float(hi)


def gap_level_table(diag: pd.DataFrame, df: pd.DataFrame, group_cols: Sequence[str] = ()) -> pd.DataFrame:
    """Average diagnostics over seeds per gap (seeds are repeated splits, not extra data)."""
    num = diag.drop(columns=["fold", "seed"], errors="ignore").groupby("gap_id").mean(numeric_only=True)
    keep = ["gap_id", "ssvid"] + [c for c in group_cols if c in df.columns and c not in ("gap_id", "ssvid")]
    meta = df[keep].assign(gap_id=df["gap_id"].astype(str))
    return num.reset_index().merge(meta, on="gap_id", how="left")


def summarize_uq(diag: pd.DataFrame, df: pd.DataFrame, alphas: Sequence[float] = ALPHAS, B: int = 2000) -> pd.DataFrame:
    """Marginal coverage with vessel-cluster bootstrap CI, efficiency, per method and level.
    Per-seed coverage is also reported (spread across seeds = calibration-split variability)."""
    g = gap_level_table(diag, df)
    rows = []
    for a in alphas:
        t = level_tag(a)
        for task, methods in (("WHERE", ("constant", "adaptive")), ("WHEN", ("uncond", "cqr"))):
            for m in methods:
                ccol = f"covered_{task.lower()}_{t}_{m}"
                if ccol not in g:
                    continue
                cov, lo, hi = cluster_bootstrap_ci(g[ccol].values, g["ssvid"].values, B=B)
                per_seed = diag.groupby("seed")[ccol].mean()
                row = {"task": task, "method": m, "nominal": round(1 - a, 2), "coverage": cov, "cov_ci_lo": lo,
                       "cov_ci_hi": hi, "cov_seed_min": per_seed.min(), "cov_seed_max": per_seed.max(),
                       "n_gaps": len(g), "n_vessels": g["ssvid"].nunique()}
                if task == "WHERE":
                    r = g[f"r{t}_{m}_km"]
                    row.update(median_radius_km=r.median(), mean_radius_km=r.mean(),
                               n_infinite=int(np.isinf(r).sum()))
                    if f"sea_area_km2_{t}_{m}" in g:
                        row.update(median_sea_area_km2=g[f"sea_area_km2_{t}_{m}"].median(),
                                   mean_sea_area_km2=g[f"sea_area_km2_{t}_{m}"].mean(),
                                   median_disk_area_km2=g[f"disk_area_km2_{t}_{m}"].median())
                else:
                    w = g[f"width{t}_{m}_h"]
                    row.update(median_width_h=w.median(), mean_width_h=w.mean(),
                               mean_interval_score=g[f"iscore{t}_{m}"].mean(), n_infinite=int(np.isinf(w).sum()))
                row["within_5pts"] = bool(abs(cov - (1 - a)) <= 0.05)
                rows.append(row)
    return pd.DataFrame(rows)


def paired_difference(diag: pd.DataFrame, df: pd.DataFrame, col_proposed: str, col_baseline: str,
                      B: int = 2000, seed: int = 0) -> dict:
    """Development estimate of the pre-registered efficiency comparison: mean per-gap difference
    (proposed - baseline) and relative change, with a paired vessel-cluster bootstrap CI.
    Negative = proposed is smaller. Official test (Holm across comparisons) is M5's."""
    g = gap_level_table(diag, df)
    if col_proposed not in g or col_baseline not in g:
        return {"available": False}
    a, b = g[col_proposed].values, g[col_baseline].values
    if not (np.isfinite(a).all() and np.isfinite(b).all()):
        return {"available": False, "reason": "infinite regions/intervals present"}
    diff = a - b
    est, lo, hi = cluster_bootstrap_ci(diff, g["ssvid"].values, B=B, seed=seed)
    return {"available": True, "comparison": f"{col_proposed} - {col_baseline}", "mean_diff": est,
            "ci_lo": lo, "ci_hi": hi, "relative_change": est / np.mean(b) if np.mean(b) else np.nan,
            "ci_excludes_0": bool(hi < 0 or lo > 0), "n_gaps": len(g)}


def conditional_coverage(diag: pd.DataFrame, df: pd.DataFrame, group_col: str, alphas: Sequence[float] = ALPHAS,
                         min_n: int = 20, B: int = 1000) -> pd.DataFrame:
    """Coverage per subgroup (post-hoc). Groups with n < min_n flagged unreliable. Buckets built from
    TRUE labels are allowed here (analysis), never as inputs to region size."""
    g = gap_level_table(diag, df, [group_col])
    rows = []
    for lvl, sub in g.groupby(g[group_col].astype(str), observed=True):
        for a in alphas:
            t = level_tag(a)
            for task, methods in (("WHERE", ("constant", "adaptive")), ("WHEN", ("uncond", "cqr"))):
                for m in methods:
                    ccol = f"covered_{task.lower()}_{t}_{m}"
                    if ccol not in sub:
                        continue
                    cov, lo, hi = cluster_bootstrap_ci(sub[ccol].values, sub["ssvid"].values, B=B)
                    rows.append({"group_col": group_col, "group": lvl, "task": task, "method": m,
                                 "nominal": round(1 - a, 2), "coverage": cov, "ci_lo": lo, "ci_hi": hi,
                                 "n_gaps": len(sub), "reliable": len(sub) >= min_n})
    return pd.DataFrame(rows)


def sigma_diagnostic(diag: pd.DataFrame, df: pd.DataFrame, B: int = 2000, seed: int = 0) -> dict:
    """Spearman(sigma_hat, actual validation error) per gap with a vessel-cluster bootstrap CI.
    rho ~ 0 => sigma is uninformative and adaptive regions cannot beat constant ones."""
    from scipy.stats import spearmanr
    g = gap_level_table(diag, df)
    if "sigma_hat_km" not in g or g["sigma_hat_km"].isna().all():
        return {"rho": np.nan}
    x, y = g["sigma_hat_km"].values, g["where_err_km"].values
    idx = _boot_index(g["ssvid"].values)
    rng = np.random.default_rng(seed)
    boots = []
    for _ in range(B):
        pick = np.concatenate([idx[i] for i in rng.integers(0, len(idx), len(idx))])
        boots.append(spearmanr(x[pick], y[pick]).statistic)
    lo, hi = np.nanquantile(boots, [0.025, 0.975])
    return {"rho": float(spearmanr(x, y).statistic), "ci_lo": float(lo), "ci_hi": float(hi), "n_gaps": len(g)}


def add_analysis_groups(df: pd.DataFrame, diag: pd.DataFrame, duration_thresholds_h: Tuple[float, float] = (24, 72)
                        ) -> pd.DataFrame:
    """Post-hoc analysis groups from TRUE labels / sigma (never model inputs):
    duration bucket (team thresholds 24/72 h), displacement tercile, sigma quintile, period."""
    out = df.copy()
    out["gap_id"] = out["gap_id"].astype(str)
    t1, t2 = duration_thresholds_h
    out["duration_bucket"] = pd.cut(out["duration_h"], [0, t1, t2, np.inf], right=False,
                                    labels=[f"<{t1}h", f"{t1}-{t2}h", f">={t2}h"]).astype(str)
    disp = haversine_km(out["off_lat"].values, out["off_lon"].values, out["on_lat"].values, out["on_lon"].values)
    out["displacement_tercile"] = pd.qcut(disp, 3, labels=["near", "mid", "far"]).astype(str)
    if "year" in out:
        out["period"] = np.where(out["year"] <= 2020, "2017-2020", "2021-2024")
    g = gap_level_table(diag, df)
    if "sigma_hat_km" in g and g["sigma_hat_km"].notna().all():
        q = pd.qcut(g["sigma_hat_km"], 5, labels=[f"Q{i}" for i in range(1, 6)], duplicates="drop").astype(str)
        out = out.merge(pd.DataFrame({"gap_id": g["gap_id"], "sigma_quintile": q}), on="gap_id", how="left")
    return out


def registry_rows(out: Dict[str, object], cfg: UQConfig, person: str, status: str, data_sha256: str,
                  run_tag: str) -> pd.DataFrame:
    """One row per (pairing, seed, fold) with hashes, calibration size and development metrics."""
    diag, info = out["diagnostics"], out["calib_info"].set_index(["seed", "fold"])
    rows = []
    for (seed, fold), d in diag.groupby(["seed", "fold"]):
        inf = info.loc[(seed, fold)]
        for w_m, t_m in PAIRINGS:
            if f"covered_where_90_{w_m}" not in d:
                continue
            row = {"timestamp_utc": pd.Timestamp.now(tz="UTC").isoformat(timespec="seconds"), "person": person,
                   "status": status, "run_tag": run_tag, "model": f"{cfg.where_model}|{cfg.when_model}|{w_m}+{t_m}",
                   "seed": int(seed), "fold": int(fold), "run_ok": True, "config_hash": cfg.hash(),
                   "code_fingerprint": out["key"].split("_c")[-1], "data_fingerprint": out["data_fingerprint"],
                   "data_sha256": data_sha256, "uq_version": __version__, "n_calib": int(inf["n_calib"]),
                   "t_total_s": float(inf["t_total_s"])}
            for t in ("80", "90"):
                row[f"cov_where_{t}"] = d[f"covered_where_{t}_{w_m}"].mean()
                row[f"cov_when_{t}"] = d[f"covered_when_{t}_{t_m}"].mean()
                row[f"median_r{t}_km"] = d[f"r{t}_{w_m}_km"].median()
                row[f"median_width{t}_h"] = d[f"width{t}_{t_m}_h"].median()
                if f"sea_area_km2_{t}_{w_m}" in d:
                    row[f"median_sea_area{t}_km2"] = d[f"sea_area_km2_{t}_{w_m}"].median()
            rows.append(row)
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------------------
# Synthetic sanity tests (must pass before ANY real coverage number is reported)
# --------------------------------------------------------------------------------------
def _expected_coverage(n: int, alpha: float) -> float:
    k = math.ceil((n + 1) * (1 - alpha) - 1e-12)
    return k / (n + 1) if k <= n else 1.0


def synthetic_sanity_tests(n_cal: int = 50, n_test: int = 200, reps: int = 2000, seed: int = 0,
                           tol: float = 0.02, verbose: bool = True) -> pd.DataFrame:
    """Test 1 (theory): exchangeable heteroscedastic data. Constant, normalized (imperfect sigma) and
    CQR (deliberately mis-calibrated quantiles) must reach E[coverage] = ceil((n+1)(1-a))/(n+1)
    within `tol`. Raises AssertionError on failure."""
    rng = np.random.default_rng(seed)
    rows = []
    for alpha in ALPHAS:
        cov = {"constant": [], "normalized": [], "cqr": []}
        for _ in range(reps):
            xc, xt = rng.uniform(0, 1, n_cal), rng.uniform(0, 1, n_test)
            yc, yt = 2 * xc + rng.normal(0, 0.3 + xc), 2 * xt + rng.normal(0, 0.3 + xt)
            mu = lambda x: 2 * x
            sig = lambda x: 0.5 + 0.5 * x
            q = conformal_quantile(np.abs(yc - mu(xc)), alpha)
            cov["constant"].append(np.mean(np.abs(yt - mu(xt)) <= q))
            qn = conformal_quantile(np.abs(yc - mu(xc)) / sig(xc), alpha)
            cov["normalized"].append(np.mean(np.abs(yt - mu(xt)) <= qn * sig(xt)))
            lo = lambda x: mu(x) - 0.5 * (0.3 + x); hi = lambda x: mu(x) + 0.5 * (0.3 + x)
            qc = conformal_quantile(cqr_scores(yc, lo(xc), hi(xc)), alpha)
            cov["cqr"].append(np.mean((yt >= lo(xt) - qc) & (yt <= hi(xt) + qc)))
        exp = _expected_coverage(n_cal, alpha)
        for m, v in cov.items():
            mean = float(np.mean(v))
            rows.append({"test": "theory", "alpha": alpha, "method": m, "mean_coverage": mean, "expected": exp,
                         "passed": abs(mean - exp) <= tol and mean >= 1 - alpha - tol})
    res = pd.DataFrame(rows)
    if verbose:
        print(res.to_string(index=False))
    if not res["passed"].all():
        raise AssertionError("Synthetic sanity test FAILED — do not report any real coverage numbers")
    return res


def make_synthetic_gaps(n_vessels: int = 400, seed: int = 0) -> pd.DataFrame:
    """Exchangeable synthetic gap table with the real column layout (several gaps per vessel,
    heteroscedastic displacement, log-normal durations left-truncated at 12 h)."""
    rng = np.random.default_rng(seed)
    rows, gid = [], 0
    for v in range(n_vessels):
        vt = rng.choice(["cargo", "tanker", "other"], p=[.5, .3, .2])
        for _ in range(int(rng.choice([1, 1, 2, 3]))):
            lat, lon = rng.uniform(17, 26), rng.uniform(37, 40)
            f1, f2 = rng.normal(), rng.uniform()
            scale = 0.3 + 1.2 * f2 + (0.6 if vt == "cargo" else 0.0)
            dur = 12.0 + np.exp(2.5 + 0.6 * f1 + rng.normal(0, 0.9))
            rows.append(dict(gap_id=f"s{gid}", ssvid=f"v{v}", off_lat=lat, off_lon=lon,
                             on_lat=lat + rng.normal(0, scale), on_lon=lon + rng.normal(0, scale),
                             duration_h=dur, f1=f1, f2=f2, vessel_type=vt, year=int(rng.integers(2017, 2025))))
            gid += 1
    return pd.DataFrame(rows)


def synthetic_pipeline_test(n_vessels: int = 400, seeds: Sequence[int] = (0, 1, 2), tol: float = 0.05,
                            verbose: bool = True) -> pd.DataFrame:
    """Test 2 (end-to-end): runs the REAL pipeline (split, models, sigma OOF, calibration, alignment of
    predictions to gap_ids, coverage bookkeeping) on exchangeable synthetic gaps with vessel-grouped
    outer folds. Every method must reach nominal coverage within `tol` (pooled over seeds and folds).
    Catches silent plumbing bugs (row misalignment, leakage, wrong quantile pair)."""
    df = make_synthetic_gaps(n_vessels, seed=123)
    cfg = UQConfig(feature_cols=["f1", "f2", "vessel_type"], categorical_cols=["vessel_type"],
                   compute_area=False, sigma_inner_folds=3)
    diags = []
    for s in seeds:
        uniq = df["ssvid"].unique()
        perm = dict(zip(uniq, np.random.default_rng(s).permutation(len(uniq))))
        for f, (tr, va) in enumerate(GroupKFold(5).split(df, groups=df["ssvid"].map(perm))):
            train, valid = df.iloc[tr], df.iloc[va]
            # shuffle predict rows: alignment must be by gap_id, not by position
            valid = valid.sample(frac=1.0, random_state=s * 10 + f)
            _, d, _, _ = calibrate_and_predict(train, blind_frame(valid), cfg, s, None,
                                               valid[["gap_id", "on_lat", "on_lon", "duration_h"]])
            d["fold"] = f
            diags.append(d)
    diag = pd.concat(diags, ignore_index=True)
    # Deterministic plumbing check: with the naive WHERE baseline, each gap's error must equal ITS OWN
    # off->on displacement. Any row misalignment between predictions, labels and gap_ids breaks this.
    truth = df.set_index("gap_id").loc[diag["gap_id"]]
    disp = haversine_km(truth["off_lat"].values, truth["off_lon"].values, truth["on_lat"].values, truth["on_lon"].values)
    if not np.allclose(diag["where_err_km"].values, disp, rtol=0, atol=1e-6):
        raise AssertionError("Row misalignment: WHERE errors do not match each gap's own displacement")
    rows = []
    for a in ALPHAS:
        t = level_tag(a)
        for col in [c for c in diag.columns if c.startswith(f"covered_") and c.split("_")[2] == t]:
            cov = float(diag[col].mean())
            rows.append({"test": "pipeline", "alpha": a, "method": col, "mean_coverage": cov, "expected": 1 - a,
                         "passed": abs(cov - (1 - a)) <= tol})
    res = pd.DataFrame(rows)
    if verbose:
        print(res.to_string(index=False))
    if not res["passed"].all():
        raise AssertionError("End-to-end synthetic pipeline test FAILED — do not report real coverage numbers")
    return res


def code_sha256(path: Optional[str] = None) -> str:
    return _file_sha(path or __file__)
