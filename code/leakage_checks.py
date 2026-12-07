"""Leakage audit checks (gate G2). Owner: M6. Read-only: nothing here trains models or writes data."""
import glob
import inspect
import json
import os
import re
import sys

import numpy as np
import pandas as pd

FORBIDDEN_PAT = re.compile(r"^(post_|on_|grp_)|^(end|duration_h|gap_id|ssvid)$")
LABEL_PAT = re.compile(r"^(post_|on_)|^(end|duration_h)$|reappear", re.I)
TEST_PAT = re.compile(r"test_features_2025|sealed|red_sea_2025|get_temporal_test|allow_test", re.I)
NEVER_TOUCH_TEST = ("where_model.py", "when_model.py")
TEST_NOTEBOOKS_OK = ("M5_temporal_test", "M1_data", "M1_G0_Verification", "M6_audit")
ALLOWED_ID_FILES = ("splits.csv", "test_features_2025.parquet")


def _res(check, status, detail=""):
    return {"check": check, "status": status, "detail": detail}


def _names(x):
    if x is None:
        return set()
    if isinstance(x, dict):
        return set(x.keys())
    try:
        return {str(i) for i in x}
    except TypeError:
        return set()


def _frame(x, base):
    return x if isinstance(x, pd.DataFrame) else base.iloc[np.asarray(x)]


# ---- Check 1: feature lists -------------------------------------------------
def _features_from_config(cfg):
    if isinstance(cfg, dict):
        for k in ("features", "feature_cols", "feature_columns", "model_features"):
            if cfg.get(k):
                return list(cfg[k])
    return None


def check_feature_lists(schema, configs):
    allowed, out = _names(schema["allowed_features"]), []
    for name, cfg in configs.items():
        feats = _features_from_config(cfg)
        if feats is None:
            keys = list(cfg)[:12] if isinstance(cfg, dict) else str(cfg)[:80]
            out.append(_res(f"features: {name}", "NEEDS INPUT", f"no feature list found; config keys: {keys}"))
            continue
        extra = sorted(set(feats) - allowed)
        banned = sorted(f for f in feats if FORBIDDEN_PAT.search(f))
        ok = not extra and not banned
        out.append(_res(f"features: {name}", "PASS" if ok else "FAIL",
                        f"{len(feats)} features; outside schema: {extra}; forbidden: {banned}"))
    return out


def check_uq_feature_filter(uq_mod, schema):
    allowed = _names(schema["allowed_features"])
    rejected = sorted(f for f in allowed if not uq_mod.is_allowed_feature(f))
    let_through = [c for c in ("post_lat", "on_lat", "end", "duration_h", "gap_id", "ssvid", "grp_coast")
                   if uq_mod.is_allowed_feature(c)]
    ok = not rejected and not let_through
    return _res("features: uq.is_allowed_feature", "PASS" if ok else "FAIL",
                f"allowed features rejected: {rejected}; forbidden names let through: {let_through}")


# ---- Check 2: group separation ---------------------------------------------
def check_group_separation_splits(splits):
    cv = splits[~splits["is_temporal_test"]]
    test = splits[splits["is_temporal_test"]]
    bad = []
    for seed, g in cv.groupby("seed"):
        n = g.groupby("ssvid")["cv_fold"].nunique()
        bad += [(int(seed), str(v)) for v in n[n > 1].index]
    dup = int((cv.groupby(["seed", "gap_id"]).size() > 1).sum())
    shared = len(set(cv["ssvid"]) & set(test["ssvid"]))
    ok = not bad and dup == 0 and shared == 0
    return _res("group separation (splits.csv)", "PASS" if ok else "FAIL",
                f"vessels in more than one fold: {len(bad)}; gaps repeated within a seed: {dup}; "
                f"vessels in both CV and test: {shared}; seeds {sorted(cv['seed'].unique().tolist())}; "
                f"folds {sorted(cv['cv_fold'].unique().tolist())}")


def check_group_separation_uq(load_mod, uq_mod, df, splits, seeds=(0, 1, 2), folds=range(5)):
    problems, checked = [], 0
    for seed in seeds:
        for fold in folds:
            train, valid = load_mod.get_fold(df, splits, seed, fold)[:2]
            sp = uq_mod.split_proper_calib(train, seed)
            proper, calib = _frame(sp[0], train), _frame(sp[1], train)
            sets = {"proper": set(proper["ssvid"]), "calib": set(calib["ssvid"]), "valid": set(valid["ssvid"])}
            for a, b in (("proper", "calib"), ("proper", "valid"), ("calib", "valid")):
                shared = sets[a] & sets[b]
                if shared:
                    problems.append((seed, fold, a, b, len(shared)))
            checked += 1
    return _res("group separation (proper-train / calibration / validation)",
                "PASS" if not problems else "FAIL",
                f"{checked} (seed, fold) pairs checked; overlaps: {problems[:5]}")


# ---- Check 3: blind test access ---------------------------------------------
def check_temporal_test_refusal(load_mod):
    name = "load.get_temporal_test refuses without allow_test=True"
    default = inspect.signature(load_mod.get_temporal_test).parameters["allow_test"].default
    try:
        load_mod.get_temporal_test()
    except Exception as e:
        return _res(name, "PASS" if default is False else "FAIL",
                    f"default allow_test={default}; raised {type(e).__name__}")
    return _res(name, "FAIL", "returned data without allow_test=True")


def scan_test_access(root):
    out, other = [], {}
    for p in sorted(glob.glob(os.path.join(root, "code", "*.py"))):
        name = os.path.basename(p)
        lines = [(i, l.strip()) for i, l in enumerate(open(p, encoding="utf-8", errors="ignore"), 1)
                 if TEST_PAT.search(l) or ("2025" in l and name in NEVER_TOUCH_TEST)]
        if name in NEVER_TOUCH_TEST:
            out.append(_res(f"no test access in code/{name}", "PASS" if not lines else "FAIL",
                            "; ".join(f"{i}: {l[:70]}" for i, l in lines[:5])))
        elif lines and not name.startswith("test_"):
            other[name] = len(lines)
    bad_nb, review_nb = [], []
    for p in sorted(glob.glob(os.path.join(root, "notebooks", "*.ipynb"))):
        name = os.path.splitext(os.path.basename(p))[0]
        try:
            nb = json.load(open(p, encoding="utf-8"))
            src = "\n".join("".join(c.get("source", "")) for c in nb.get("cells", [])
                            if c.get("cell_type") == "code")
        except Exception as e:
            review_nb.append(f"{name}: unreadable ({type(e).__name__})")
            continue
        if name in TEST_NOTEBOOKS_OK:
            continue
        if re.search(r"allow_test\s*=\s*True", src):
            bad_nb.append(name)
        elif TEST_PAT.search(src):
            review_nb.append(name)
    out.append(_res("no allow_test=True in notebooks other than M5_temporal_test", "PASS" if not bad_nb else "FAIL", str(bad_nb)))
    out.append(_res("other mentions of test files (manual review)", "MANUAL", f"code files: {other}; notebooks: {review_nb}"))
    return out


def find_test_id_copies(root, test_ids, label_cols):
    ids = [str(i) for i in test_ids]
    text_ok = min(len(i) for i in ids) >= 8
    labels = set(label_cols)
    named, with_labels, ids_only, text_hits = [], [], [], []
    for dp, _, fn in os.walk(root):
        for f in fn:
            p = os.path.join(dp, f)
            rel = os.path.relpath(p, root)
            ext = os.path.splitext(f)[1].lower()
            if f in ALLOWED_ID_FILES:
                continue
            if "2025" in f:
                named.append(rel)
            try:
                if ext in (".parquet", ".csv"):
                    if ext == ".parquet":
                        g = pd.read_parquet(p, columns=["gap_id"])
                    else:
                        g = pd.read_csv(p, usecols=lambda c: c == "gap_id", dtype=str)
                    if "gap_id" in g.columns and g["gap_id"].astype(str).isin(ids).any():
                        if ext == ".parquet":
                            import pyarrow.parquet as pq
                            cols = pq.ParquetFile(p).schema.names
                        else:
                            cols = list(pd.read_csv(p, nrows=0).columns)
                        if labels & set(cols) or any(LABEL_PAT.search(c) for c in cols):
                            with_labels.append(rel)
                        else:
                            ids_only.append(rel)
                elif ext in (".jsonl", ".json", ".txt", ".md", ".ipynb", ".py") and text_ok \
                        and os.path.getsize(p) < 200_000_000:
                    text = open(p, encoding="utf-8", errors="ignore").read()
                    if any(i in text for i in ids):
                        text_hits.append(rel)
            except Exception:
                continue
    return [
        _res("no 2025 test ids together with label columns outside the sealed folder",
             "PASS" if not with_labels and not text_hits else "FAIL",
             f"files with ids and label columns: {with_labels}; text files containing test ids: {text_hits}; "
             f"files with ids only (informational): {ids_only}"),
        _res("no other files with 2025 in their name", "PASS" if not named else "FAIL", str(named)),
    ]


# ---- Check 4: history features ----------------------------------------------
def check_hist_features(dev, test):
    start = pd.to_datetime(dev["start"], utc=True).values
    end = pd.to_datetime(dev["end"], utc=True).values
    dur = dev["duration_h"].astype(float).values
    ssvid = dev["ssvid"].astype(str).values
    bad_n = bad_med = bad_flag = 0
    for i in range(len(dev)):
        m = (ssvid == ssvid[i]) & (end < start[i])
        n = int(m.sum())
        med = float(np.median(dur[m])) if n else np.nan
        gn = dev["hist_n_prev_gaps"].iloc[i]
        gm = dev["hist_median_prev_duration_h"].iloc[i]
        hm = dev["hist_missing"].iloc[i]
        bad_n += int(not ((n == 0 and (pd.isna(gn) or gn == 0)) or gn == n))
        bad_med += int(not ((np.isnan(med) and pd.isna(gm)) or
                            (not np.isnan(med) and not pd.isna(gm) and abs(gm - med) < 1e-6)))
        bad_flag += int(pd.isna(hm) or int(hm) != int(n == 0))
    test_hist = int((test["hist_n_prev_gaps"].fillna(0) > 0).sum())
    ok = bad_n == 0 and bad_med == 0 and test_hist == 0
    return _res("history features use only earlier gaps (end < start)", "PASS" if ok else "FAIL",
                f"{len(dev)} dev gaps recomputed; mismatches in count: {bad_n}, in median duration: {bad_med}; "
                f"hist_missing vs no-history disagreements (informational): {bad_flag}; "
                f"test gaps with any history: {test_hist} of {len(test)}; distance feature not recomputed")


# ---- Registry ---------------------------------------------------------------
def summarize_registry(root):
    files = sorted(glob.glob(os.path.join(root, "results", "registry_*.csv")))
    if not files:
        return [_res("registry: no sealed-test run before G3", "NEEDS INPUT", "no results/registry_*.csv found")]
    reg = pd.concat([pd.read_csv(f, dtype=str) for f in files], ignore_index=True)
    out = []
    if "split" in reg.columns:
        n_test = int((reg["split"].str.lower() == "test").sum())
        out.append(_res("registry: no split='test' rows before G3", "PASS" if n_test == 0 else "FAIL",
                        f"{len(reg)} rows in {len(files)} files; test rows: {n_test}"))
    else:
        out.append(_res("registry: no split='test' rows before G3", "NEEDS INPUT", f"columns: {list(reg.columns)}"))
    for c in ("data_sha256", "code_sha256"):
        if c in reg.columns:
            out.append(_res(f"registry: distinct {c} values (manual review)", "MANUAL",
                            str(reg[c].fillna("").str[:12].value_counts().to_dict())))
    return out


# ---- Runner -----------------------------------------------------------------
def _sha(path):
    import hashlib
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


PREPROC_PAT = re.compile(
    r"\.fit\(|fit_transform|Encoder|Scaler|Imputer|Normaliz|KNN|kneighbors|NearestNeighbors|"
    r"quantile\(|np\.percentile|threshold|\.transform\(|GroupKFold|get_fold|GridSearch|"
    r"RandomizedSearch|cross_val|early_stopping|eval_set", re.I)


def scan_preprocessing(root):
    """Check 6 (code reading): lists every line that fits/transforms/thresholds, for manual review.
    A scan cannot prove 'inside folds', so the status is NEEDS REVIEW, never PASS."""
    hits = {}
    for p in sorted(glob.glob(os.path.join(root, "code", "*.py"))):
        n = os.path.basename(p)
        if n.startswith("test_") or n == "leakage_checks.py":
            continue
        k = sum(1 for l in open(p, encoding="utf-8", errors="ignore")
                if PREPROC_PAT.search(l) and not l.lstrip().startswith("#"))
        if k:
            hits["code/" + n] = k
    for p in sorted(glob.glob(os.path.join(root, "notebooks", "M[234]_*.ipynb"))):
        nb = json.load(open(p, encoding="utf-8"))
        k = sum(1 for c in nb["cells"] if c["cell_type"] == "code"
                for l in "".join(c["source"]).splitlines()
                if PREPROC_PAT.search(l) and not l.lstrip().startswith("#"))
        if k:
            hits["notebooks/" + os.path.basename(p)] = k
    return _res("preprocessing fitted inside folds", "NEEDS REVIEW",
                f"{sum(hits.values())} candidate lines in {len(hits)} files (code reading, see leakage_audit.md): {hits}")


def check_frozen_data(root):
    """Spec 2.4: re-hash data/frozen_v1 against FREEZE_MANIFEST.json."""
    F = os.path.join(root, "data", "frozen_v1")
    files = json.load(open(os.path.join(F, "FREEZE_MANIFEST.json")))["files_sha256"]
    bad = [n for n, h in files.items()
           if not os.path.exists(os.path.join(F, n)) or _sha(os.path.join(F, n)) != h]
    return _res("frozen data matches FREEZE_MANIFEST", "PASS" if not bad else "FAIL",
                f"{len(files) - len(bad)}/{len(files)} files match" + (f"; mismatched: {bad}" if bad else ""))


def check_code_snapshot(root, snap_name="results-freeze_2026-12-01"):
    """Spec 2.4: code/ still equals the G3 snapshot. leakage_checks.py is excluded
    (audit tool, changed after G3; logged in notes/integration_decisions.md)."""
    snap = os.path.join(root, "archive", snap_name)
    skip = "leakage_checks.py"
    names = sorted(os.path.basename(p) for p in glob.glob(os.path.join(snap, "*.py")))
    bad = [n for n in names if n != skip and
           (not os.path.exists(os.path.join(root, "code", n)) or
            _sha(os.path.join(root, "code", n)) != _sha(os.path.join(snap, n)))]
    extra = sorted(os.path.basename(p) for p in glob.glob(os.path.join(root, "code", "*.py"))
                   if os.path.basename(p) not in names)
    ok = not bad and not extra
    return _res("code matches G3 snapshot", "PASS" if ok else "FAIL",
                f"{len(names) - (skip in names) - len(bad)}/{len(names) - (skip in names)} files match ({skip} excluded)"
                + (f"; changed: {bad}" if bad else "") + (f"; not in snapshot: {extra}" if extra else ""))



def run_all(root="/content/drive/MyDrive/DarkFleet"):
    code_dir = os.path.join(root, "code")
    F = os.path.join(root, "data", "frozen_v1")
    if code_dir not in sys.path:
        sys.path.insert(0, code_dir)
    schema = json.load(open(os.path.join(F, "schema.json")))
    dev = pd.read_parquet(os.path.join(F, "data_v1.parquet"))
    test = pd.read_parquet(os.path.join(F, "test_features_2025.parquet"))
    res = []

    def attempt(label, fn):
        try:
            r = fn()
            res.extend(r if isinstance(r, list) else [r])
        except Exception as e:
            res.append(_res(label, "NEEDS INPUT", f"{type(e).__name__}: {str(e)[:160]}"))

    import importlib
    mods = {}
    for name in ("evaluate", "load", "uq", "where_model", "when_model"):
        try:
            mods[name] = importlib.import_module(name)
        except Exception as e:
            res.append(_res(f"import {name}", "NEEDS INPUT", f"{type(e).__name__}: {str(e)[:160]}"))
    ev, load, uq = mods.get("evaluate"), mods.get("load"), mods.get("uq")
    splits = ev.load_splits(os.path.join(F, "splits.csv")) if ev else None

    def feature_configs():
        cfgs = {}
        for key, models in (("where_model", ("xgb", "rf")), ("when_model", ("xgb", "rf"))):
            if key not in mods:
                continue
            for m in models:
                try:
                    cfgs[f"{key} {m}"] = mods[key].default_config(schema, m)
                except Exception as e:
                    cfgs[f"{key} {m}"] = f"default_config failed: {type(e).__name__}: {str(e)[:60]}"
        return check_feature_lists(schema, cfgs)

    attempt("features", feature_configs)
    if uq:
        attempt("features: uq", lambda: check_uq_feature_filter(uq, schema))
    if splits is not None:
        attempt("group separation (splits)", lambda: check_group_separation_splits(splits))
        if load and uq:
            attempt("group separation (uq)", lambda: check_group_separation_uq(load, uq, dev, splits))
        test_ids = splits.loc[splits["is_temporal_test"], "gap_id"]
        label_cols = _names(schema.get("labels"))
        attempt("test id copies", lambda: find_test_id_copies(root, test_ids, label_cols))
    attempt("history features", lambda: check_hist_features(dev, test))
    if load:
        attempt("temporal test refusal", lambda: check_temporal_test_refusal(load))
    attempt("static scan", lambda: scan_test_access(root))
    attempt("registry", lambda: summarize_registry(root))
    res.append(_res("label-shuffle (M2, M3, M4 sigma-hat)", "NOT RUN", "after M2's RF-best is finished"))
    attempt("preprocessing scan", lambda: scan_preprocessing(root))
    attempt("frozen data", lambda: check_frozen_data(root))
    attempt("code snapshot", lambda: check_code_snapshot(root))
    res.append(_res("target-derived filters fixed before modeling", "NOT RUN", "needs the frozen pre-registration and registry timestamps"))
    res.append(_res("notebook hygiene (restart and run all)", "NOT RUN", "at G3"))

    report = pd.DataFrame(res)
    print(report.to_string(index=False, max_colwidth=110))
    print("\nCounts:", report["status"].value_counts().to_dict())
    print("G2 passes only if every check passes, or each failure is fixed and re-verified.")
    return report
