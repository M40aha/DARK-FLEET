"""registry.py -- results registry (spec section 3.4). Owner: M5. NOT yet reviewed by the team.

Every member logs to their OWN append-only file  results/registry_<Mx>.csv  with log_run(...).
M5 merges them into results/registry.csv with merge_registries(). Rows are never edited or deleted;
a correction is a NEW row whose `corrects` column holds the old run_id.
One row per (run_id, metric): a run that reports 6 numbers becomes 6 rows with the same run_id.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import re
import uuid
from datetime import datetime, timezone

import pandas as pd

__version__ = "0.1.0"

DEFAULT_DIR = "/content/drive/MyDrive/DarkFleet/results"
COLUMNS = ["run_id", "timestamp", "person", "notebook", "model", "config_hash", "code_sha256",
           "data_sha256", "seeds", "split", "metric", "value", "corrects"]   # "corrects" = the one addition to the spec


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def hash_files(paths):
    """Fingerprint for the files a run used.
    ONE file   -> its plain SHA-256 (so a data_v1.parquet entry can be compared directly with the freeze manifest).
    SEVERAL    -> one combined fingerprint: the SHA-256 of the sorted lines "file name:sha256",
                  independent of the order the files are listed in."""
    if not paths:
        return ""
    if len(paths) == 1:
        return sha256_file(paths[0])
    parts = sorted((os.path.basename(p), sha256_file(p)) for p in paths)
    return hashlib.sha256("\n".join(f"{n}:{h}" for n, h in parts).encode()).hexdigest()


def file_hashes(paths):
    """{file name: sha256} for a list of files. Put this into a run's `config` to record exactly which
    other inputs (predictions, splits) a run used; they are not part of data_sha256."""
    return {os.path.basename(p): sha256_file(p) for p in paths}


def config_hash(config):
    """Fingerprint of a settings dictionary (same settings -> same hash, key order does not matter)."""
    return hashlib.sha256(json.dumps(config, sort_keys=True, default=str).encode()).hexdigest()


def new_run_id(person, model, now=None):
    now = now or datetime.now(timezone.utc)
    slug = re.sub(r"[^A-Za-z0-9]+", "-", str(model)).strip("-")
    return f"{person}_{now.strftime('%Y%m%dT%H%M%SZ')}_{slug}_{uuid.uuid4().hex[:4]}"

def _file(person, registry_dir):
    return os.path.join(registry_dir, f"registry_{person}.csv")


def log_run(person, notebook, model, metrics, split, seeds, config=None, code_files=None, data_files=None,
            run_id=None, corrects="", registry_dir=DEFAULT_DIR, allow_test=False):
    """Append one run to results/registry_<person>.csv. `metrics` = {metric_name: number}.
    Returns the run_id. Refuses: bad person/split, test rows without allow_test=True, empty or
    non-finite metrics, and a run_id that already exists."""
    if not re.fullmatch(r"M[1-6]", str(person)):
        raise ValueError(f"person must be M1..M6, got {person!r}")
    if split not in ("cv", "test"):
        raise ValueError(f"split must be 'cv' or 'test', got {split!r}")
    if split == "test" and not allow_test:
        raise ValueError("split='test' is only for the one sealed 2025 run (allow_test=True, M5 only)")
    if not metrics:
        raise ValueError("no metrics to log")
    for k, v in metrics.items():
        if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v):
            raise ValueError(f"metric {k!r} must be a finite number, got {v!r}")
    run_id = run_id or new_run_id(person, model)
    path = _file(person, registry_dir)
    exists = os.path.exists(path) and os.path.getsize(path) > 0
    if exists and run_id in set(pd.read_csv(path, usecols=["run_id"])["run_id"]):
        raise ValueError(f"run_id {run_id!r} already exists; registry rows are never overwritten")
    if isinstance(seeds, (list, tuple, set)):
        seeds = ";".join(str(s) for s in sorted(seeds))
    stamp = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    rows = [{"run_id": run_id, "timestamp": stamp, "person": person, "notebook": notebook, "model": model,
             "config_hash": config_hash(config) if config is not None else "",
             "code_sha256": hash_files(code_files or []), "data_sha256": hash_files(data_files or []),
             "seeds": seeds, "split": split, "metric": m, "value": float(v), "corrects": corrects}
            for m, v in metrics.items()]
    os.makedirs(registry_dir, exist_ok=True)
    pd.DataFrame(rows, columns=COLUMNS).to_csv(path, mode="a", header=not exists, index=False)   # append only
    return run_id

__version__ = "0.1.1"   # merge_registries got the on_bad_layout option


def merge_registries(registry_dir=DEFAULT_DIR, out_name="registry.csv", on_bad_layout="error"):
    """M5 only. Read every registry_M*.csv, check them, and write the merged results/registry.csv
    (rebuilt from scratch each time; the member files are the source of truth). Returns the table.
    on_bad_layout="error": stop at the first file whose columns differ from the standard layout.
    on_bad_layout="skip" : merge only the standard files and LIST the others in table.attrs["skipped"]
                           (nothing is hidden, nothing in the skipped files is changed or converted)."""
    if on_bad_layout not in ("error", "skip"):
        raise ValueError("on_bad_layout must be 'error' or 'skip'")
    files = sorted(f for f in os.listdir(registry_dir) if re.fullmatch(r"registry_M[1-6]\.csv", f))
    skipped = []
    if on_bad_layout == "skip":     # registry files whose NAME does not follow registry_M<k>.csv are listed too
        skipped += [(f, "file name is not registry_M<k>.csv") for f in sorted(os.listdir(registry_dir))
                    if f.startswith("registry_") and f.endswith(".csv") and f not in files and f != out_name]
    if not files:
        raise ValueError("no registry_M*.csv files found")
    frames = []
    for f in files:
        d = pd.read_csv(os.path.join(registry_dir, f), dtype={"seeds": str})
        if list(d.columns) != COLUMNS:
            if on_bad_layout == "skip":
                skipped.append((f, f"columns differ from the standard layout ({len(d.columns)} columns, {len(d)} rows)"))
                continue
            raise ValueError(f"{f}: columns differ from the standard layout: {list(d.columns)}")
        who = f[len("registry_"):-len(".csv")]
        if (d["person"] != who).any():
            raise ValueError(f"{f}: contains rows written by someone else")
        frames.append(d)
    if not frames:
        raise ValueError("no registry file with the standard layout was found")
    m = pd.concat(frames, ignore_index=True)
    dup = m.duplicated(["run_id", "metric"], keep=False)
    if dup.any():
        raise ValueError(f"duplicate (run_id, metric) pairs: {m.loc[dup, ['run_id', 'metric']].drop_duplicates().values.tolist()[:5]}")
    bad = m["corrects"].fillna("")
    bad = bad[(bad != "") & ~bad.isin(set(m["run_id"]))]
    if len(bad):
        raise ValueError(f"'corrects' points to unknown run_id(s): {sorted(set(bad))[:5]}")
    m = m.sort_values(["timestamp", "run_id", "metric"]).reset_index(drop=True)
    tmp = os.path.join(registry_dir, out_name + ".tmp")
    m.to_csv(tmp, index=False)
    os.replace(tmp, os.path.join(registry_dir, out_name))
    m.attrs["skipped"] = skipped
    return m

__version__ = "0.1.2"   # single-file hash = plain SHA-256; log_official_run added


def log_official_run(person, notebook, model, metrics, split, seeds, config, code_files, data_file,
                     expected_data_sha256, **kw):
    """log_run with the audit rules for OFFICIAL runs (G2): code_sha256 must not be empty, and data_sha256 must be
    the plain SHA-256 of the data_v1.parquet file AND equal the value in the freeze manifest (expected_data_sha256).
    The config gets status='official'. Everything else (run_id, registry_dir, allow_test, ...) goes to log_run."""
    if not code_files:
        raise ValueError("official run: code_files is empty (code_sha256 would be empty)")
    actual = sha256_file(data_file)
    if actual != expected_data_sha256:
        raise ValueError(f"official run: data file hash {actual[:12]}... does not match the freeze manifest "
                         f"{str(expected_data_sha256)[:12]}...")
    cfg = dict(config or {})
    cfg["status"] = "official"
    return log_run(person=person, notebook=notebook, model=model, metrics=metrics, split=split, seeds=seeds,
                   config=cfg, code_files=code_files, data_files=[data_file], **kw)

__version__ = "0.1.2"   # single-file hash = plain SHA-256; log_official_run added


def log_official_run(person, notebook, model, metrics, split, seeds, config, code_files, data_file,
                     expected_data_sha256, **kw):
    """log_run with the audit rules for OFFICIAL runs (G2): code_sha256 must not be empty, and data_sha256 must be
    the plain SHA-256 of the data_v1.parquet file AND equal the value in the freeze manifest (expected_data_sha256).
    The config gets status='official'. Everything else (run_id, registry_dir, allow_test, ...) goes to log_run."""
    if not code_files:
        raise ValueError("official run: code_files is empty (code_sha256 would be empty)")
    actual = sha256_file(data_file)
    if actual != expected_data_sha256:
        raise ValueError(f"official run: data file hash {actual[:12]}... does not match the freeze manifest "
                         f"{str(expected_data_sha256)[:12]}...")
    cfg = dict(config or {})
    cfg["status"] = "official"
    return log_run(person=person, notebook=notebook, model=model, metrics=metrics, split=split, seeds=seeds,
                   config=cfg, code_files=code_files, data_files=[data_file], **kw)
