
"""DarkFleet M1 data-loading interface."""

from pathlib import Path
import json
import hashlib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"


def content_hash(frame):
    frame = frame.sort_values(
        "gap_id", kind="mergesort"
    ).reset_index(drop=True)

    def normalize(value):
        if isinstance(value, np.ndarray):
            return [normalize(v) for v in value.tolist()]

        if isinstance(value, (list, tuple)):
            return [normalize(v) for v in value]

        if isinstance(value, pd.Timestamp):
            return value.isoformat()

        if isinstance(value, (np.integer, int)):
            return int(value)

        if isinstance(value, (np.floating, float)):
            if pd.isna(value):
                return None
            return format(float(value), ".12g")

        if value is None:
            return None

        if isinstance(value, str):
            return value

        if pd.isna(value):
            return None

        return str(value)

    digest = hashlib.sha256()

    for _, row in frame.iterrows():
        values = [normalize(v) for v in row.tolist()]

        line = json.dumps(
            values,
            ensure_ascii=False,
            separators=(",", ":")
        )

        digest.update(
            (line + "\n").encode("utf-8")
        )

    return digest.hexdigest()


def load_dataset(
    path="data/data_v1.parquet",
    splits="data/splits.csv"
):
    data_path = ROOT / path
    split_path = ROOT / splits

    df = pd.read_parquet(data_path)

    splits_df = pd.read_csv(
        split_path,
        dtype={"gap_id": str, "ssvid": str}
    )

    schema = json.loads(
        (DATA / "schema.json").read_text(
            encoding="utf-8"
        )
    )

    checksum_lines = (
        DATA / "SHA256SUMS"
    ).read_text(encoding="utf-8").splitlines()

    hashes = {}

    for line in checksum_lines:
        parts = line.split()
        if len(parts) == 3:
            hashes[(parts[0], parts[1])] = parts[2]

    expected_file = hashes.get(
        ("file_sha256", data_path.name)
    )

    expected_content = hashes.get(
        ("content_sha256", data_path.name)
    )

    if not expected_file or not expected_content:
        raise ValueError("Missing dataset checksums")

    actual_file = hashlib.sha256(
        data_path.read_bytes()
    ).hexdigest()

    if actual_file != expected_file:
        raise ValueError("File checksum mismatch")

    if content_hash(df) != expected_content:
        raise ValueError("Content checksum mismatch")

    if not df["gap_id"].is_unique:
        raise ValueError("Duplicate gap IDs")

    if not df["year"].le(2024).all():
        raise ValueError("2025 found in development")

    return df, splits_df, schema


def get_fold(df, splits_df, seed: int, fold: int):
    if seed not in (0, 1, 2):
        raise ValueError("Invalid seed")

    if fold not in range(5):
        raise ValueError("Invalid fold")

    if not df["year"].le(2024).all():
        raise ValueError("2025 not permitted in CV")

    selected = splits_df[
        (splits_df["seed"] == seed)
        & (splits_df["is_temporal_test"] == False)
    ]

    valid_ids = set(
        selected.loc[
            selected["cv_fold"] == fold,
            "gap_id"
        ]
    )

    train_ids = set(
        selected.loc[
            selected["cv_fold"] != fold,
            "gap_id"
        ]
    )

    train = df[df["gap_id"].isin(train_ids)].copy()
    valid = df[df["gap_id"].isin(valid_ids)].copy()

    if not set(train["ssvid"]).isdisjoint(
        set(valid["ssvid"])
    ):
        raise ValueError("Vessel leakage")

    if train.empty or valid.empty:
        raise ValueError("Empty fold")

    return train, valid


def get_temporal_test(allow_test: bool = False):
    if not allow_test:
        raise PermissionError(
            "Temporal test is locked"
        )

    path = DATA / "test_features_2025.parquet"

    if not path.is_file():
        raise FileNotFoundError(
            "2025 features are not prepared yet"
        )

    train, _, schema = load_dataset()
    test = pd.read_parquet(path)

    forbidden = (
        set(schema["labels"])
        | set(schema["post_analysis_only"])
        | {"end"}
    )

    if forbidden.intersection(test.columns):
        raise ValueError(
            "Test features contain forbidden columns"
        )

    return train, test


def feature_columns(schema) -> list[str]:
    return list(schema["allowed_features"])
