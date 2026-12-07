"""final_eval.py -- M5: score ONE set of prediction files for one split ('cv' rehearsal or the sealed 'test').

Owner: M5. Nobody else edits this file. NOT yet reviewed by the team.
This module never reads files and never reads the sealed labels by itself: the caller passes the label table.
Because it contains no sealed content it can live in code/ and be rehearsed on development data.

What it does
  1. checks every prediction file with the right checker (evaluate / bucket / uq / quantile), for the given split;
  2. scores everything the same way as the development results (seed average first, vessel-cluster bootstrap);
  3. runs the pre-registered family of 10 comparisons through stats.compare_table (Holm across those 10 only);
  4. returns (payload, per_gap): `payload` holds aggregate numbers only (safe to release after
     check_release_payload); `per_gap` holds the per-gap tables and must stay in memory.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

import bucket_metrics as bm
import evaluate as ev
import quantile_metrics as qm
import stats as st
import uq_metrics as uq
from evaluate import ValidationError

__version__ = "0.2.3"

# Pre-registered family (spec 4.3): 4 WHERE + 4 WHEN + 2 UQ = 10 tests. Model names are the keys of `preds`.
# Coverage vs nominal is a confidence-interval check (nominal +- 5 points), not a test, so it is not in the family.
WHERE_COL, WHEN_COL, UQ_LEVEL = "err_km", "abs_err_h", 90


def prereg_family(area_col=f"area_disk_{UQ_LEVEL}"):
    f = [("where", a, b, WHERE_COL, "median", f"WHERE {a} vs {b}") for a, b in
         [("xgb-displacement", "xgb-absolute"), ("xgb", "rf"), ("xgb", "knn"), ("xgb", "naive")]]
    f += [("when", "xgb", b, WHEN_COL, "mean", f"WHEN xgb vs {b}") for b in
          ["global_median", "group_median", "knn", "rf"]]
    f += [("uq", "adaptive_cqr", "constant_uncond", area_col, "mean", f"WHERE adaptive vs constant: area {UQ_LEVEL}%"),
          ("uq", "adaptive_cqr", "constant_uncond", f"width_{UQ_LEVEL}", "mean", f"WHEN CQR vs uncond: width {UQ_LEVEL}%")]
    return f


TASK_COLS = {"where": ["where_lat", "where_lon"], "when": ["when_h"]}


def _clean(x):
    """Make a value JSON-safe: numpy -> python, NaN -> None."""
    if isinstance(x, dict):
        return {str(k): _clean(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_clean(v) for v in x]
    if isinstance(x, (np.bool_, bool)):
        return bool(x)
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, (np.floating, float)):
        return None if np.isnan(x) else float(x)
    return x


def records(df):
    """DataFrame -> list of plain dicts (JSON-safe)."""
    return _clean(df.to_dict("records"))


def check_all(preds, splits, split):
    """Run every file checker. Returns {name: [problems]} for files with problems (empty dict = all fine)."""
    bad = {}
    for task in ("where", "when"):
        for m, p in preds.get(task, {}).items():
            pr = ev.check_predictions(p, splits, task, split)
            if pr:
                bad[f"{task}:{m}"] = pr
    for m, p in preds.get("bucket", {}).items():
        pr = bm.check_bucket_predictions(p, splits, split)
        if pr:
            bad[f"bucket:{m}"] = pr
    for m, p in preds.get("quantile", {}).items():
        pr = qm.check_quantile_predictions(p, splits, split)
        if pr:
            bad[f"quantile:{m}"] = pr
    for m, p in preds.get("uq", {}).items():
        pr = uq.check_uq_predictions(p, splits, split)
        if pr:
            bad[f"uq:{m}"] = pr
    return bad


def _subset(df, ids):
    return df[df["gap_id"].isin(ids)].copy()


def score_all(preds, splits, labels, split, B=st.BOOT_B, seed=st.BOOT_SEED, family=None, ids=None):
    """Score every file in `preds` = {'where': {model: df}, 'when': {...}, 'bucket': {...}, 'quantile': {...},
    'uq': {...}} (any task may be missing). `ids` (optional set of gap_ids) restricts scoring to a subgroup
    (e.g. seen / unseen vessels); the files are always checked in full first.
    Returns (payload, per_gap)."""
    bad = check_all(preds, splits, split)
    if bad:
        raise ValidationError("prediction files failed the checks:\n" +
                              "\n".join(f"  {k}: {v}" for k, v in bad.items()))
    sel = (lambda d: d) if ids is None else (lambda d: _subset(d, ids))
    payload = {"split": split, "bootstrap": {"B": int(B), "seed": int(seed), "ci": "95% percentile, vessel-cluster"}}
    per_gap, flat = {}, {}

    # ---- point metrics ------------------------------------------------------------------------
    for task, col, stat in (("where", WHERE_COL, "median"), ("when", WHEN_COL, "mean")):
        files = preds.get(task, {})
        if not files:
            continue
        rows = {}
        for m, p in files.items():
            res = (ev.evaluate_where if task == "where" else ev.evaluate_when)(sel(p), splits, labels, split, validate=False)
            per_gap[f"{task}:{m}"] = res["per_gap"]
            flat[f"{task}:{m}"] = res["per_gap"]
            ci = st.vessel_bootstrap_ci(res["per_gap"], col, stat, B, seed)
            rows[m] = {"summary": res["summary"], "seed_sd": res["seed_sd"], "primary_metric": f"{stat} {col}",
                       "primary": ci["value"], "ci_lo": ci["ci_lo"], "ci_hi": ci["ci_hi"],
                       "n_gaps": res["n_gaps"], "n_vessels": res["n_vessels"]}
        payload[task] = rows

    # ---- buckets and quantiles ----------------------------------------------------------------
    if preds.get("bucket"):
        frames = {m: bm.prepare(sel(p), labels) for m, p in preds["bucket"].items()}
        payload["bucket"] = records(bm.bucket_table(frames, B, seed))
    if preds.get("quantile"):
        payload["quantile"] = {m: records(qm.quantile_summary(sel(p), labels, B, seed))
                               for m, p in preds["quantile"].items()}

    # ---- uncertainty ----------------------------------------------------------------------------
    area_col = f"area_disk_{UQ_LEVEL}"
    if preds.get("uq"):
        payload["uq"] = {}
        for m, p in preds["uq"].items():
            ps = sel(p)
            rows_df = uq.uq_per_gap_seed(ps, labels)
            cols = list(uq.UQ_COLS)
            if f"area_sea_{UQ_LEVEL}" in ps.columns:           # optional: M4's sea-only area, if the file carries it
                rows_df = rows_df.merge(ps[["gap_id", "seed", f"area_sea_{UQ_LEVEL}"]], on=["gap_id", "seed"], how="left")
                cols.append(f"area_sea_{UQ_LEVEL}")
            pg = ev.seed_average(rows_df, cols)
            per_gap[f"uq:{m}"] = pg
            flat[f"uq:{m}"] = pg
            payload["uq"][m] = records(uq.uq_summary(ps, labels, B, seed))
        if all(f"area_sea_{UQ_LEVEL}" in p.columns for p in preds["uq"].values()):
            area_col = f"area_sea_{UQ_LEVEL}"
        payload["uq_area_used_for_comparison"] = "sea-only area (from the file)" if area_col.startswith("area_sea") \
            else "disk area pi*r^2 (sea-only area NOT available in these files)"

    # ---- pre-registered comparisons (Holm across the family only) ----------------------------
    fam = family if family is not None else prereg_family(area_col)
    comps, skipped = [], []
    for task, a, b, col, stat, label in fam:
        ka, kb = f"{task}:{a}", f"{task}:{b}"
        if ka in flat and kb in flat:
            comps.append({"a": ka, "b": kb, "col": col, "stat": stat, "family": "prereg", "label": label})
        else:
            skipped.append(label)
    if comps:
        # secondary (descriptive, outside Holm): the median versions of the two UQ comparisons (leader's decision, 1 Dec 2026:
        # mean is primary for comparisons 9 and 10, median secondary)
        extra = [dict(c, stat="median", family="exploratory", label=c["label"] + " (median, secondary)")
                 for c in comps if c["a"].startswith("uq:")]
        ct = st.compare_table(flat, comps + extra, B, seed)
        payload["comparisons"] = records(ct)
        for c in comps:                       # median of the paired per-gap differences (point value, no CI)
            if c["a"].startswith("uq:"):
                m = flat[c["a"]][["gap_id", c["col"]]].merge(flat[c["b"]][["gap_id", c["col"]]], on="gap_id", suffixes=("_a", "_b"))
                med = float(np.median(m[c["col"] + "_a"] - m[c["col"] + "_b"]))
                for row in payload["comparisons"]:
                    if row.get("comparison") == c["label"]:
                        row["median_paired_diff"] = med
    payload["comparisons_not_run"] = skipped          # a missing model is reported, never silently dropped
    payload["holm_family_size"] = len(comps)           # the Holm family only (secondary rows are exploratory)
    add_calibration_and_success(payload)
    return _clean(payload), per_gap


# ---- leader's decisions of 30 Nov 2026 (pre-registration): calibration label and one-sided UQ win rule -------------
COVERAGE_TOL = 0.05


def calibration_label(coverage, ci_lo, ci_hi, nominal, tol=COVERAGE_TOL):
    """Descriptive label: calibrated (within tol of nominal and the CI contains nominal), conservative (CI entirely
    above nominal), under-covering (CI entirely below nominal). The remaining case (CI contains nominal but the point
    estimate is more than tol away: a very wide interval) is called 'unresolved'."""
    if ci_hi < nominal:
        return "under-covering"
    if ci_lo > nominal:
        return "conservative"
    return "calibrated" if abs(coverage - nominal) <= tol else "unresolved"


def add_calibration_and_success(payload, level=UQ_LEVEL / 100, proposed="adaptive_cqr", baseline="constant_uncond"):
    """Adds `calibration` to every UQ coverage row, and `success` to every pre-registered comparison.
    success = Holm-adjusted p <= 0.05 AND 95% CI of the difference excludes 0 AND the difference is favourable (A - B < 0 for errors,
    sizes and widths). For the two UQ comparisons the leader's UQ win rule also applies at the primary level: both methods within 5 points of
    nominal, and the proposed method not under-covering (its coverage CI upper bound >= nominal)."""
    for rows in (payload.get("uq") or {}).values():
        for r in rows:
            if r.get("coverage") is not None and r.get("cov_ci_lo") is not None:
                r["calibration"] = calibration_label(r["coverage"], r["cov_ci_lo"], r["cov_ci_hi"], r["nominal"])

    def cov_row(model, task):
        for r in (payload.get("uq") or {}).get(model, []):
            if r.get("task") == task and abs(r.get("nominal", -1) - level) < 1e-9:
                return r
        return None

    for c in payload.get("comparisons", []):
        if c.get("family") != "prereg":                  # secondary rows get no success flag
            continue
        holm = c.get("p_holm")
        size_ok = bool(holm is not None and not (isinstance(holm, float) and np.isnan(holm)) and holm <= 0.05
                       and c["ci_lo"] is not None and c["ci_hi"] is not None
                       and (c["ci_hi"] < 0 or c["ci_lo"] > 0) and c["diff"] < 0)
        c["success"] = size_ok
        label = str(c.get("comparison", ""))
        task = "WHERE" if label.startswith("WHERE adaptive vs constant") else "WHEN" if label.startswith("WHEN CQR vs uncond") else None
        if task:
            a, b = cov_row(proposed, task), cov_row(baseline, task)
            if a is None or b is None:
                c["success"], c["uq_win_note"] = False, "coverage rows missing"
                continue
            both_close = bool(a["within_5pts"] and b["within_5pts"])
            not_under = bool(a["cov_ci_hi"] >= level)
            c["uq_coverage_condition"] = {"both_within_5pts": both_close, "proposed_not_under_covering": not_under}
            c["success"] = bool(size_ok and both_close and not_under)


# M4's single call returns BOTH uncertainty methods in one table, told apart by the `model` column.
UQ_MODEL_NAMES = {"m2|m3|constant+uncond": "constant_uncond", "m2|m3|adaptive+cqr": "adaptive_cqr"}


def split_uq_output(df, names=None):
    """M4's table (both methods, 2 rows per gap per seed) -> {'constant_uncond': df, 'adaptive_cqr': df}.
    Unknown or missing model names stop the run: we never guess which rows belong to which method."""
    names = names or UQ_MODEL_NAMES
    if "model" not in df.columns:
        raise ValidationError("M4 output has no 'model' column")
    found = set(df["model"].astype(str).unique())
    if found - set(names):
        raise ValidationError(f"unknown model names in M4 output: {sorted(found - set(names))}")
    if set(names) - found:
        raise ValidationError(f"M4 output lacks the models: {sorted(set(names) - found)}")
    return {name: package_predictions(df[df["model"].astype(str) == key].assign(model=name), name)
            for key, name in names.items()}


def attach_sea_area(df, calc, levels=(80, 90)):
    """Add area_sea_<level> (km2) to a UQ file using M4's SeaAreaCalculator (`calc.disk_and_sea_area(lat, lon, r)`
    returns (disk, sea)). Sanity check: the sea-only area can never be larger than the disk."""
    out = df.copy()
    for t in levels:
        res = [calc.disk_and_sea_area(la, lo, r)
               for la, lo, r in zip(out["where_lat"], out["where_lon"], out[f"where_r{t}_km"])]
        disk = np.array([r[0] for r in res], dtype=float)
        sea = np.array([r[1] for r in res], dtype=float)
        if (sea > disk * (1 + 1e-6) + 1e-6).any():
            raise ValidationError(f"sea-only area larger than the disk at level {t}: the area calculator is not trustworthy")
        out[f"area_sea_{t}"] = sea
    return out


def package_predictions(df, model, fold=ev.TEST_FOLD):
    """Put one model's raw output into the team format. Fills `model` and `fold` if missing; `gap_id` and `seed`
    must be there (we never guess which row belongs to which gap or seed). Missing number columns become NaN."""
    miss = [c for c in ("gap_id", "seed") if c not in df.columns]
    if miss:
        raise ValidationError(f"model output for '{model}' lacks {miss}")
    out = df.copy()
    out["gap_id"] = out["gap_id"].astype(str)
    out["seed"] = out["seed"].astype(int)
    if "model" not in out.columns:
        out["model"] = model
    if "fold" not in out.columns:
        out["fold"] = int(fold)
    out["fold"] = out["fold"].astype(int)
    for c in ev._FLOAT_COLS:
        if c not in out.columns:
            out[c] = np.nan
    return out[ev.PRED_COLS + [c for c in out.columns if c not in ev.PRED_COLS]]


def split_m3_output(df, model, fold=ev.TEST_FOLD):
    """M3's single output (when_h, q05..q95, p_b1..p_b3 per gap and seed) -> three team files:
    {'when': ..., 'quantile': ..., 'bucket': ...}. pred_bucket (1-based) is the most probable bucket if absent."""
    base = package_predictions(df, model, fold)
    qcols = list(qm.quantile_columns(base))
    out = {"when": base[ev.PRED_COLS].copy()}
    if qcols and not base[qcols].isna().all().all():          # baselines have all-NaN quantiles: no quantile file for them
        out["quantile"] = base[["gap_id", "model", "fold", "seed"] + qcols].copy()
    if all(c in base.columns for c in bm.P_COLS) and not base[bm.P_COLS].isna().all().all():
        b = base[["gap_id", "model", "fold", "seed"] + bm.P_COLS].copy()
        b["pred_bucket"] = base["pred_bucket"] if "pred_bucket" in base.columns \
            else b[bm.P_COLS].to_numpy(float).argmax(axis=1) + 1
        out["bucket"] = b
    return out


def run_providers(train, features, providers):
    """Call every model function and collect the files. providers = {'where': {name: fn}, 'when': {name: fn},
    'when_full': {name: fn}, 'uq': {name: fn}, 'uq_multi': {name: fn}}; each fn(train, features) returns a DataFrame with gap_id and seed.
    'when_full' functions also produce the quantile and bucket files (M3); 'uq_multi' functions return both UQ methods in one table (M4). No label is ever passed in."""
    preds = {"where": {}, "when": {}, "bucket": {}, "quantile": {}, "uq": {}}
    for task in ("where", "when", "uq"):
        for name, fn in providers.get(task, {}).items():
            preds[task][name] = package_predictions(fn(train, features), name)
    for name, fn in providers.get("uq_multi", {}).items():
        preds["uq"].update(split_uq_output(fn(train, features)))
    for name, fn in providers.get("when_full", {}).items():
        parts = split_m3_output(fn(train, features), name)
        for kind, d in parts.items():
            preds[kind][name] = d
    return preds


def registry_metrics(payload):
    """Flatten a payload into {'task:model': {metric_name: number}} for the registry (one run per model).
    Only plain numbers are kept; NaN/None are dropped."""
    def keep(d, prefix):
        return {f"{prefix}{k}": float(v) for k, v in d.items()
                if isinstance(v, (int, float)) and not isinstance(v, bool) and v == v}
    out = {}
    for task in ("where", "when"):
        for m, r in payload.get(task, {}).items():
            d = keep(r["summary"], f"{task}_")
            d.update(keep({"primary": r["primary"], "ci_lo": r["ci_lo"], "ci_hi": r["ci_hi"]}, f"{task}_"))
            out[f"{task}:{m}"] = d
    for row in payload.get("bucket", []):
        out.setdefault(f"bucket:{row['model']}", {})[f"bucket_{row['metric']}"] = float(row["value"])
    for m, rows in payload.get("quantile", {}).items():
        d = {}
        for r in rows:
            d.update(keep({"pinball_h": r["pinball_h"], "share_below": r["share_below"]}, f"quantile_{r['level']}_"))
        out[f"quantile:{m}"] = d
    for m, rows in payload.get("uq", {}).items():
        d = {}
        for r in rows:
            d.update(keep({k: v for k, v in r.items() if k not in ("task", "nominal")},
                          f"uq_{r['task'].lower()}_{int(round(r['nominal'] * 100))}_"))
        out[f"uq:{m}"] = d
    return out


def release_problems(obj, max_list=20, path="root"):
    """Same rule as the sealed notebook's check_release_payload: forbidden keys or long lists could leak per-gap data."""
    forbidden = {"gap_id", "ssvid", "on_lat", "on_lon", "off_lat", "off_lon", "duration_h", "per_gap"}
    out = []
    if isinstance(obj, dict):
        for k, v in obj.items():
            if str(k) in forbidden:
                out.append(f"{path}.{k}: forbidden key")
            out += release_problems(v, max_list, f"{path}.{k}")
    elif isinstance(obj, (list, tuple)):
        if len(obj) > max_list:
            out.append(f"{path}: list of {len(obj)} items")
        for i, v in enumerate(obj[:max_list]):
            out += release_problems(v, max_list, f"{path}[{i}]")
    return out
