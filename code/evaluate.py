"""evaluate.py -- M5 evaluation harness, v1 (WHERE + WHEN point metrics + file checks).

Owner: M5. Nobody else edits this file.
NOT yet reviewed by the team; nothing here counts as an official result until
M6's requirements.txt environment is active and gate G1 has passed.
"""
from __future__ import annotations

import hashlib

import numpy as np
import pandas as pd

__version__ = "0.1.3"

# Mean Earth radius in km. ASK M1 which value geo.py uses (see compare_with_geo below).
EARTH_RADIUS_KM = 6371.0088

# The exact columns every prediction file must have (the team format).
PRED_COLS = [
    "gap_id", "model", "fold", "seed",
    "where_lat", "where_lon", "where_r80_km", "where_r90_km",
    "when_h", "when_lo80", "when_hi80", "when_lo90", "when_hi90",
]
_FLOAT_COLS = PRED_COLS[4:]  # everything after the first four columns is a decimal number

# Which columns must be filled in (no NaN) for each kind of score.
_NEEDED = {"where": ["where_lat", "where_lon"], "when": ["when_h"]}

SPLIT_COLS = ["gap_id", "ssvid", "seed", "cv_fold", "is_temporal_test"]
LABEL_COLS = ["gap_id", "ssvid", "off_lat", "off_lon", "on_lat", "on_lon", "duration_h"]


class ValidationError(Exception):
    """Raised when an input file breaks the rules. The message lists every problem found."""

def sha256_file(path, chunk=1 << 20) -> str:
    """Fingerprint of a file. Used later to prove which exact file produced a result."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def haversine_km(lat1, lon1, lat2, lon2, radius=EARTH_RADIUS_KM):
    """Distance in km between two points on the globe (great-circle).
    This is our own independent copy, so M5 does not just trust M1's geo.py."""
    # convert degrees to radians
    lat1, lon1, lat2, lon2 = (np.radians(np.asarray(v, dtype=float)) for v in (lat1, lon1, lat2, lon2))
    # standard haversine formula
    a = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    return 2 * radius * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))


def compare_with_geo(n=2000, seed=0):
    """Compare our haversine with M1's geo.haversine_km on random points near the Red Sea.
    Returns the biggest difference in km. (Assumes geo.haversine_km(lat1, lon1, lat2, lon2).)"""
    import geo  # M1's module; the code/ folder must be on sys.path
    rng = np.random.default_rng(seed)
    la1, la2 = rng.uniform(12, 30, n), rng.uniform(12, 30, n)
    lo1, lo2 = rng.uniform(32, 45, n), rng.uniform(32, 45, n)
    mine = haversine_km(la1, lo1, la2, lo2)
    theirs = np.asarray(geo.haversine_km(la1, lo1, la2, lo2))
    return float(np.max(np.abs(mine - theirs)))

def load_splits(path) -> pd.DataFrame:
    """Read splits.csv: it says which gaps are CV gaps, which fold, and which are the 2025 test."""
    s = pd.read_csv(path)
    miss = [c for c in SPLIT_COLS if c not in s.columns]
    if miss:
        raise ValidationError(f"splits.csv missing columns: {miss}")
    s["gap_id"] = s["gap_id"].astype(str)
    # make sure the True/False column is really True/False
    s["is_temporal_test"] = s["is_temporal_test"].astype(str).str.lower().isin(["true", "1"])
    return s


def cv_splits(splits: pd.DataFrame) -> pd.DataFrame:
    """Only the cross-validation rows (one row per gap and seed). The 2025 test rows are left out."""
    return splits[~splits["is_temporal_test"]].copy()


def load_labels(path) -> pd.DataFrame:
    """Read the true answers (where the ship reappeared, how long it was dark) from data_v1.parquet."""
    lab = pd.read_parquet(path, columns=LABEL_COLS)
    lab["gap_id"] = lab["gap_id"].astype(str)
    problems = []
    if lab["gap_id"].duplicated().any():
        problems.append("duplicate gap_id in labels")
    if lab[["on_lat", "on_lon", "duration_h"]].isna().any().any():
        problems.append("NaN in on_lat/on_lon/duration_h")
    if (lab["duration_h"] <= 0).any():
        problems.append("duration_h <= 0 present")
    if problems:
        raise ValidationError("; ".join(problems))
    return lab

def validate_splits(splits: pd.DataFrame) -> dict:
    """Check splits.csv itself for mistakes. Raises an error if broken, otherwise returns
    basic facts (counts) that we will need for the report."""
    cv = cv_splits(splits)
    test = splits[splits["is_temporal_test"]]
    problems = []
    if cv.duplicated(["gap_id", "seed"]).any():
        problems.append("duplicate (gap_id, seed) in CV rows")
    # every seed should contain the same number of gaps
    per_seed = cv.groupby("seed")["gap_id"].nunique()
    if per_seed.nunique() != 1:
        problems.append(f"seeds cover different numbers of gaps: {per_seed.to_dict()}")
    # a vessel must never be split over two folds (that would leak information)
    spread = cv.groupby(["seed", "ssvid"])["cv_fold"].nunique()
    if (spread > 1).any():
        problems.append(f"{int((spread > 1).sum())} (seed, vessel) pairs span more than one fold -> grouping broken")
    # a gap cannot be both CV and test
    if set(cv["gap_id"]) & set(test["gap_id"]):
        problems.append("a gap_id is both CV and temporal-test")
    if problems:
        raise ValidationError("\n".join(problems))

    facts = {
        "n_cv_gaps": int(cv["gap_id"].nunique()),
        "n_cv_vessels": int(cv["ssvid"].nunique()),
        "seeds": sorted(cv["seed"].unique().tolist()),
        "folds": sorted(cv["cv_fold"].unique().tolist()),
        "n_test_gaps": int(test["gap_id"].nunique()),
        "n_test_vessels": int(test["ssvid"].nunique()),
    }
    if "test_vessel_seen" in test.columns:
        facts["test_vessel_seen_counts"] = test["test_vessel_seen"].value_counts(dropna=False).to_dict()
    return facts

def _check_format(pred):
    """Step A of file checking: right columns and right data types? Returns a list of problems."""
    miss = [c for c in PRED_COLS if c not in pred.columns]
    if miss:
        return [f"missing columns: {miss}"]
    problems = []
    for c in ("fold", "seed"):
        if not pd.api.types.is_integer_dtype(pred[c]):
            problems.append(f"column '{c}' must be integer, got {pred[c].dtype}")
    for c in _FLOAT_COLS:
        # whole numbers (int) are fine too; only text or True/False columns are rejected
        if not pd.api.types.is_numeric_dtype(pred[c]) or pd.api.types.is_bool_dtype(pred[c]):
            problems.append(f"column '{c}' must be numeric, got {pred[c].dtype}")
    for c in ("gap_id", "model"):
        if not (pred[c].dtype == object or pd.api.types.is_string_dtype(pred[c])):
            problems.append(f"column '{c}' must be text, got {pred[c].dtype}")
    return problems


def _check_values(pred, metric):
    """Step C of file checking: are the numbers themselves sensible (no NaN, no impossible values)?"""
    problems = []
    for c in _NEEDED[metric]:
        n_nan = int(pred[c].isna().sum())
        if n_nan:
            problems.append(f"NaN in '{c}': {n_nan} rows")
        if np.isinf(pred[c]).any():
            problems.append(f"inf in '{c}'")
    if metric == "where":
        if ((pred["where_lat"] < -90) | (pred["where_lat"] > 90)).any():
            problems.append("where_lat out of range [-90, 90]")
        if ((pred["where_lon"] < -180) | (pred["where_lon"] > 180)).any():
            problems.append("where_lon out of range [-180, 180]")
    else:
        if (pred["when_h"] <= 0).any():
            problems.append("when_h must be > 0")
    return problems
# ---- part 6 ----
def _check_keys_cv(pred, splits):
    """Step B for CV files: exactly the right (gap, seed) rows, right folds, and no 2025 rows."""
    problems = []
    test_ids = set(splits.loc[splits["is_temporal_test"], "gap_id"])
    known = set(splits["gap_id"])
    exp = cv_splits(splits)[["gap_id", "seed", "cv_fold"]]  # what the file SHOULD contain

    in_test = pred["gap_id"].isin(test_ids)
    if in_test.any():
        problems.append(f"{int(in_test.sum())} rows are temporal-test (2025) gaps -- not allowed in CV files")
    unknown = ~pred["gap_id"].isin(known)
    if unknown.any():
        problems.append(f"{int(unknown.sum())} rows have a gap_id that is not in splits.csv")
    if (pred["seed"] < 0).any():
        problems.append("rows with seed < 0 (test-style rows) present")

    pk = set(zip(pred["gap_id"], pred["seed"]))   # what the file HAS
    ek = set(zip(exp["gap_id"], exp["seed"]))
    missing = ek - pk
    if missing:
        problems.append(f"{len(missing)} expected (gap_id, seed) pairs are missing, e.g. {sorted(missing)[:3]}")
    other = [k for k in pk - ek if k[0] in known and k[0] not in test_ids]
    if other:
        problems.append(f"{len(other)} unexpected (gap_id, seed) pairs, e.g. {sorted(other)[:3]}")

    # the fold written in the file must equal the fold in splits.csv
    m = pred.merge(exp, on=["gap_id", "seed"], how="inner")
    bad = m["fold"] != m["cv_fold"]
    if bad.any():
        problems.append(f"fold mismatch with splits.csv in {int(bad.sum())} rows")
    return problems


def _check_keys_test(pred, splits):
    """Step B for test files (2025): exactly the test gaps and no CV gaps, and every test gap has the SAME
    set of seeds (otherwise the seed average would mix different numbers of runs)."""
    problems = []
    test_ids = set(splits.loc[splits["is_temporal_test"], "gap_id"])
    cv_ids = set(cv_splits(splits)["gap_id"])
    if pred["gap_id"].isin(cv_ids).any():
        problems.append("CV gaps present in a test file")
    got = set(pred["gap_id"])
    if test_ids - got:
        problems.append(f"{len(test_ids - got)} test gaps missing")
    if got - test_ids:
        problems.append(f"{len(got - test_ids)} gap_ids are not test gaps")
    seed_sets = pred.groupby("gap_id")["seed"].apply(lambda s: tuple(sorted(set(s))))
    if seed_sets.nunique() > 1:
        problems.append(f"test gaps do not all have the same seeds: {sorted(set(seed_sets))[:3]}")
    return problems

def check_predictions(pred: pd.DataFrame, splits: pd.DataFrame, metric: str, split: str = "cv") -> list:
    """Check a prediction file. Returns a list of problems (empty list = file is OK).
    metric: 'where' or 'when'.   split: 'cv' (development) or 'test' (2025)."""
    if metric not in _NEEDED:
        raise ValueError("metric must be 'where' or 'when'")
    if split not in ("cv", "test"):
        raise ValueError("split must be 'cv' or 'test'")

    # Step A: columns and types. If these are wrong we stop (later checks would crash).
    problems = _check_format(pred)
    if problems:
        return problems

    # the file must hold one model only
    if pred["model"].nunique(dropna=False) != 1:
        problems.append(f"file must hold exactly one model, found {pred['model'].unique()[:5].tolist()}")

    # no (gap, seed) may appear twice
    dup = pred.duplicated(["gap_id", "seed"], keep=False)
    if dup.any():
        ex = pred.loc[dup, ["gap_id", "seed"]].drop_duplicates().head(3).values.tolist()
        problems.append(f"duplicate (gap_id, seed): {int(dup.sum())} rows involved, e.g. {ex}")

    # Step B: the right rows
    problems += _check_keys_cv(pred, splits) if split == "cv" else _check_keys_test(pred, splits)
    # Step C: the right numbers
    problems += _check_values(pred, metric)
    return problems


def validate_predictions(pred, splits, metric, split="cv") -> None:
    """Same checks, but stops the program with an error if anything is wrong."""
    problems = check_predictions(pred, splits, metric, split)
    if problems:
        raise ValidationError("\n".join(problems))

def where_errors(pred: pd.DataFrame, labels: pd.DataFrame) -> pd.DataFrame:
    """WHERE error per row = km between predicted position and true reappearance position."""
    m = pred[["gap_id", "seed", "fold", "where_lat", "where_lon"]].merge(
        labels[["gap_id", "ssvid", "on_lat", "on_lon"]], on="gap_id", how="left", validate="many_to_one")
    if m["on_lat"].isna().any():
        raise ValidationError("some predicted gaps have no label in data_v1.parquet")
    m["err_km"] = haversine_km(m["where_lat"], m["where_lon"], m["on_lat"], m["on_lon"])
    return m[["gap_id", "ssvid", "seed", "fold", "err_km"]]


def when_errors(pred: pd.DataFrame, labels: pd.DataFrame) -> pd.DataFrame:
    """WHEN error per row: absolute error in hours, and absolute error on the log scale."""
    m = pred[["gap_id", "seed", "fold", "when_h"]].merge(
        labels[["gap_id", "ssvid", "duration_h"]], on="gap_id", how="left", validate="many_to_one")
    if m["duration_h"].isna().any():
        raise ValidationError("some predicted gaps have no label in data_v1.parquet")
    m["abs_err_h"] = (m["when_h"] - m["duration_h"]).abs()
    # ASSUMPTION: "log scale" = natural log of hours (confirm with M1/M3)
    m["abs_log_err"] = (np.log(m["when_h"]) - np.log(m["duration_h"])).abs()
    return m[["gap_id", "ssvid", "seed", "fold", "abs_err_h", "abs_log_err"]]


def seed_average(errs: pd.DataFrame, cols) -> pd.DataFrame:
    """Each gap was predicted once per seed. Average those errors so every gap counts ONCE.
    (The seeds show model instability; they are not extra data.)"""
    return errs.groupby(["gap_id", "ssvid"], as_index=False)[list(cols)].mean()

def summarize_where(err_km) -> dict:
    """Summary numbers for WHERE. 'median_km' is the main (primary) number."""
    x = np.asarray(err_km, dtype=float)
    return {
        "median_km": float(np.median(x)),
        "mean_km": float(x.mean()),
        "pct_le_50km": float(100 * np.mean(x <= 50)),    # % of gaps predicted within 50 km
        "pct_le_100km": float(100 * np.mean(x <= 100)),  # % within 100 km
    }


def summarize_when(abs_err_h, abs_log_err) -> dict:
    """Summary numbers for WHEN. 'mae_h' (mean absolute error in hours) is the main number."""
    a = np.asarray(abs_err_h, dtype=float)
    return {
        "mae_h": float(a.mean()),
        "mae_log": float(np.mean(np.asarray(abs_log_err, dtype=float))),
        "medae_h": float(np.median(a)),
    }


def _per_seed_table(errs, cols, summarizer):
    """Summary numbers computed separately for each seed (to measure seed-to-seed variation)."""
    rows = []
    for seed, g in errs.groupby("seed"):
        d = summarizer(*[g[c] for c in cols])
        d["seed"] = seed
        rows.append(d)
    return pd.DataFrame(rows).set_index("seed")

def evaluate_where(pred, splits, labels, split="cv", validate=True) -> dict:
    """Full WHERE evaluation of one prediction file. Checks the file first, then scores it."""
    if validate:
        validate_predictions(pred, splits, "where", split)
    errs = where_errors(pred, labels)
    per_gap = seed_average(errs, ["err_km"])
    per_seed = _per_seed_table(errs, ["err_km"], summarize_where)
    return {
        "summary": summarize_where(per_gap["err_km"]),
        "per_seed": per_seed,
        "seed_sd": per_seed.std(ddof=1).to_dict(),  # variation across seeds (NaN if only one seed)
        "per_gap": per_gap,                         # later used for confidence intervals
        "n_gaps": int(len(per_gap)),
        "n_vessels": int(per_gap["ssvid"].nunique()),
    }


def evaluate_when(pred, splits, labels, split="cv", validate=True) -> dict:
    """Full WHEN evaluation of one prediction file. Same idea as evaluate_where."""
    if validate:
        validate_predictions(pred, splits, "when", split)
    errs = when_errors(pred, labels)
    cols = ["abs_err_h", "abs_log_err"]
    per_gap = seed_average(errs, cols)
    per_seed = _per_seed_table(errs, cols, summarize_when)
    return {
        "summary": summarize_when(per_gap["abs_err_h"], per_gap["abs_log_err"]),
        "per_seed": per_seed,
        "seed_sd": per_seed.std(ddof=1).to_dict(),
        "per_gap": per_gap,
        "n_gaps": int(len(per_gap)),
        "n_vessels": int(per_gap["ssvid"].nunique()),
    }

def _blank_pred(df: pd.DataFrame, model: str) -> pd.DataFrame:
    """An empty prediction table in the team format (all numbers NaN) for the CV gaps in df."""
    out = pd.DataFrame({"gap_id": df["gap_id"].values, "model": model,
                        "fold": df["cv_fold"].astype(int).values, "seed": df["seed"].astype(int).values})
    for c in _FLOAT_COLS:
        out[c] = np.nan
    return out[PRED_COLS]


def naive_where_predictions(labels: pd.DataFrame, splits: pd.DataFrame) -> pd.DataFrame:
    """Our OWN naive WHERE baseline: guess that the ship reappears where it disappeared."""
    cv = cv_splits(splits).merge(labels[["gap_id", "off_lat", "off_lon"]], on="gap_id", how="left")
    if cv["off_lat"].isna().any():
        raise ValidationError("some CV gaps have no off_lat/off_lon in labels")
    out = _blank_pred(cv, "naive_m5")
    out["where_lat"] = cv["off_lat"].values
    out["where_lon"] = cv["off_lon"].values
    return out


def global_median_when_predictions(labels: pd.DataFrame, splits: pd.DataFrame) -> pd.DataFrame:
    """Our OWN naive WHEN baseline: for each (seed, fold), predict the median gap length (hours)
    of the OTHER folds of the same seed (= the training data)."""
    cv = cv_splits(splits).merge(labels[["gap_id", "duration_h"]], on="gap_id", how="left")
    if cv["duration_h"].isna().any():
        raise ValidationError("some CV gaps have no duration_h in labels")
    out = _blank_pred(cv, "global_median_m5")
    med = np.empty(len(cv))
    for (seed, fold), idx in cv.groupby(["seed", "cv_fold"]).groups.items():
        train = cv[(cv["seed"] == seed) & (cv["cv_fold"] != fold)]
        med[cv.index.get_indexer(idx)] = train["duration_h"].median()
    out["when_h"] = med
    return out

def compare_predictions(mine: pd.DataFrame, theirs: pd.DataFrame, cols, atol: float = 1e-9) -> dict:
    """Gate G1 helper: do two prediction files give the same numbers for the same (gap, seed)?"""
    km = set(zip(mine["gap_id"], mine["seed"]))
    kt = set(zip(theirs["gap_id"], theirs["seed"]))
    m = mine.merge(theirs, on=["gap_id", "seed"], suffixes=("_mine", "_theirs"))
    res = {"n_mine": len(mine), "n_theirs": len(theirs), "n_joined": len(m),
           "only_in_mine": len(km - kt), "only_in_theirs": len(kt - km),
           "max_abs_diff": {}, "n_mismatch": {}}
    for c in cols:
        d = (m[f"{c}_mine"] - m[f"{c}_theirs"]).abs()
        res["max_abs_diff"][c] = float(d.max()) if len(d) else float("nan")
        res["n_mismatch"][c] = int((d > atol).sum())
    res["match"] = (res["only_in_mine"] == 0 and res["only_in_theirs"] == 0
                    and all(v == 0 for v in res["n_mismatch"].values()))
    return res

# ---------------------------------------------------------------------------------------------
# split='test' support (added in v0.1.2). Only load_test_labels reads the sealed labels; M5 calls it
# inside the sealed notebook, after the predictions exist.
# ---------------------------------------------------------------------------------------------
TEST_LABEL_REQUIRED = ["gap_id", "on_lat", "on_lon", "duration_h"]      # ssvid is optional: if absent it comes from splits.csv
TEST_FOLD = -1                                   # fold value written in test prediction files


def check_keys(pred, splits, split="cv"):
    """Step B for any file type: the right (gap, seed) rows for split 'cv' (development) or 'test' (2025)."""
    if split not in ("cv", "test"):
        raise ValueError("split must be 'cv' or 'test'")
    return _check_keys_cv(pred, splits) if split == "cv" else _check_keys_test(pred, splits)


def check_test_label_columns(names):
    """Problems with the COLUMN NAMES of the sealed label file (never its values). Empty list = OK."""
    names = [str(n) for n in names]
    miss = [c for c in TEST_LABEL_REQUIRED if c not in names]
    return [f"sealed label file is missing columns: {miss}; it has: {sorted(names)}"] if miss else []


def check_test_labels(labels, splits):
    """Checks on the label TABLE (only counts are reported, nothing per gap). Returns a list of problems."""
    problems = check_test_label_columns(labels.columns)
    if problems:
        return problems
    test = splits[splits["is_temporal_test"]].drop_duplicates("gap_id")
    ids = set(labels["gap_id"].astype(str))
    want = set(test["gap_id"].astype(str))
    if labels["gap_id"].duplicated().any():
        problems.append("duplicate gap_id in the sealed labels")
    if ids != want:
        problems.append(f"label gaps differ from the test gaps in splits.csv "
                        f"({len(ids - want)} extra, {len(want - ids)} missing)")
    if labels[["on_lat", "on_lon", "duration_h"]].isna().any().any():
        problems.append("NaN in on_lat/on_lon/duration_h of the sealed labels")
    if (labels["duration_h"] <= 0).any():
        problems.append("duration_h <= 0 in the sealed labels")
    if "ssvid" in labels.columns:
        m = labels.assign(gap_id=labels["gap_id"].astype(str)).merge(
            test.assign(gap_id=test["gap_id"].astype(str))[["gap_id", "ssvid"]], on="gap_id", suffixes=("", "_splits"))
        if (m["ssvid"].astype(str) != m["ssvid_splits"].astype(str)).any():
            problems.append("ssvid in the sealed labels differs from splits.csv")
    return problems


def fill_test_ssvid(lab, splits):
    """The sealed label file has no ssvid column: take the vessel of the same gap from splits.csv (no-op if present)."""
    if "ssvid" in lab.columns:
        return lab
    sv = splits[splits["is_temporal_test"]].drop_duplicates("gap_id")[["gap_id", "ssvid"]]
    return lab.merge(sv.assign(gap_id=sv["gap_id"].astype(str)), on="gap_id", how="left")


def fill_test_ssvid(lab, splits):
    """The sealed label file has no ssvid column: take the vessel of the same gap from splits.csv (no-op if present)."""
    if "ssvid" in lab.columns:
        return lab
    sv = splits[splits["is_temporal_test"]].drop_duplicates("gap_id")[["gap_id", "ssvid"]]
    return lab.merge(sv.assign(gap_id=sv["gap_id"].astype(str)), on="gap_id", how="left")


def fill_test_ssvid(lab, splits):
    """The sealed label file has no ssvid column: take the vessel of the same gap from splits.csv (no-op if present)."""
    if "ssvid" in lab.columns:
        return lab
    sv = splits[splits["is_temporal_test"]].drop_duplicates("gap_id")[["gap_id", "ssvid"]]
    return lab.merge(sv.assign(gap_id=sv["gap_id"].astype(str)), on="gap_id", how="left")


def load_test_labels(path, splits):
    """Read the sealed 2025 labels. Prints nothing. Raises ValidationError (counts and column NAMES only)."""
    import pyarrow.parquet as pq
    problems = check_test_label_columns(pq.read_schema(path).names)
    if problems:
        raise ValidationError("; ".join(problems))
    lab = pd.read_parquet(path)
    lab["gap_id"] = lab["gap_id"].astype(str)
    lab = fill_test_ssvid(lab, splits)
    problems = check_test_labels(lab, splits)
    if problems:
        raise ValidationError("; ".join(problems))
    return lab


def _test_blank(gap_ids, seeds, model):
    """An empty test prediction table (all numbers NaN): every gap once per seed, fold = -1."""
    gap_ids = [str(g) for g in gap_ids]
    seeds = [int(s) for s in seeds]
    out = pd.DataFrame({"gap_id": [g for g in gap_ids for _ in seeds], "model": model, "fold": TEST_FOLD,
                        "seed": seeds * len(gap_ids)})
    for c in _FLOAT_COLS:
        out[c] = np.nan
    return out[PRED_COLS]


def naive_where_predictions_test(test_features, seeds=(0, 1, 2), model="naive_m5"):
    """Our own naive WHERE baseline for the 2025 gaps: predict the position where the ship disappeared.
    test_features needs gap_id, off_lat, off_lon (known when the gap starts, so these are not labels)."""
    miss = [c for c in ("gap_id", "off_lat", "off_lon") if c not in test_features.columns]
    if miss:
        raise ValidationError(f"test features missing columns: {miss}")
    tf = test_features.assign(gap_id=test_features["gap_id"].astype(str)).drop_duplicates("gap_id")
    out = _test_blank(tf["gap_id"].tolist(), seeds, model)
    pos = tf.set_index("gap_id")
    out["where_lat"] = pos.loc[out["gap_id"], "off_lat"].to_numpy(dtype=float)
    out["where_lon"] = pos.loc[out["gap_id"], "off_lon"].to_numpy(dtype=float)
    return out


def global_median_when_predictions_test(train_duration_h, test_gap_ids, seeds=(0, 1, 2), model="global_median_m5"):
    """Our own naive WHEN baseline for the 2025 gaps: the median gap length (hours) of ALL training gaps (<= 2024)."""
    d = np.asarray(train_duration_h, dtype=float)
    if len(d) == 0 or np.isnan(d).any():
        raise ValidationError("train durations are empty or contain NaN")
    out = _test_blank(test_gap_ids, seeds, model)
    out["when_h"] = float(np.median(d))
    return out
