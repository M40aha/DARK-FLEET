
"""Build DarkFleet development data from original GFW JSONL files.

Development period: 2017–2024.
2025 is excluded from loading and processing.
No existing training or frozen files are modified.
"""

from pathlib import Path
from collections import defaultdict

import json
import numpy as np
import pandas as pd
import geopandas as gpd

from shapely.geometry import Point
from shapely.ops import nearest_points
from pyproj import Geod


DEFAULT_SOURCE = Path("/content/drive/MyDrive/DarkFleet/data/raw")
GEOD = Geod(ellps="WGS84")


def build_development(source_dir=DEFAULT_SOURCE):
    source_dir = Path(source_dir)
    raw_dir = source_dir
    eez_path = source_dir / "saudi_eez.geojson"

    if not raw_dir.is_dir():
        raise FileNotFoundError(raw_dir)
    if not eez_path.is_file():
        raise FileNotFoundError(eez_path)

    eez_gdf = gpd.read_file(eez_path).to_crs("EPSG:4326")
    saudi_eez = eez_gdf.geometry.union_all()

    unique_v2 = {}
    id_to_files = defaultdict(set)

    # Load development years only. Never read 2025 files.
    source_files = sorted(raw_dir.glob("*.jsonl"))
    selected_files = []

    for path in source_files:
        parts = path.stem.rsplit("_", 1)

        if len(parts) != 2 or not parts[1].isdigit():
            raise ValueError(f"Unexpected filename: {path.name}")

        year = int(parts[1])

        if 2017 <= year <= 2024 and path.name.startswith("red_sea_"):
            selected_files.append(path)

    if not selected_files:
        raise ValueError("No development JSONL files found")

    for path in selected_files:
        with path.open("r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue

                record = json.loads(line)
                gap_id = str(record["id"])

                unique_v2.setdefault(gap_id, record)
                id_to_files[gap_id].add(path.name)

    # Development gaps beginning inside Saudi EEZ
    dev_records = []
    direct_rows = []

    for gap_id, record in unique_v2.items():
        start = pd.to_datetime(record["start"], utc=True)

        if not 2017 <= start.year <= 2024:
            continue

        gap = record["gap"]
        off = gap["offPosition"]

        point = Point(float(off["lon"]), float(off["lat"]))

        if not saudi_eez.covers(point):
            continue

        dev_records.append({
            "gap_id": gap_id,
            "ssvid": str(record["vessel"]["ssvid"]),
            "start": start,
            "end": pd.to_datetime(record["end"], utc=True),
        })

        direct_rows.append({
            "gap_id": gap_id,
            "off_lat": float(off["lat"]),
            "off_lon": float(off["lon"]),
            "pos_12h_before_sat": int(gap["positions12HoursBeforeSat"]),
            "pos_per_day_sat": gap["positionsPerDaySatReception"],
            "start_dist_shore_km": record["distances"]["startDistanceFromShoreKm"],
            "start_dist_port_km": record["distances"]["startDistanceFromPortKm"],
            "region_eez": record["regions"]["eez"],
            "region_fao": record["regions"]["fao"],
            "region_mpa": record["regions"]["mpa"],
            "vessel_type": record["vessel"]["type"],
            "vessel_flag": record["vessel"]["flag"],
        })

    dev_df = pd.DataFrame(dev_records)
    direct_df = pd.DataFrame(direct_rows)

    if dev_df.empty:
        raise ValueError("No Saudi development gaps found")

    # Calendar features
    calendar_rows = []

    for gap_id in direct_df["gap_id"]:
        start = pd.to_datetime(unique_v2[gap_id]["start"], utc=True)

        hour = start.hour
        dow = start.dayofweek
        month = start.month

        calendar_rows.append({
            "gap_id": gap_id,
            "hour_sin": np.sin(2 * np.pi * hour / 24),
            "hour_cos": np.cos(2 * np.pi * hour / 24),
            "dow_sin": np.sin(2 * np.pi * dow / 7),
            "dow_cos": np.cos(2 * np.pi * dow / 7),
            "month_sin": np.sin(2 * np.pi * (month - 1) / 12),
            "month_cos": np.cos(2 * np.pi * (month - 1) / 12),
        })

    calendar_df = pd.DataFrame(calendar_rows)

    # Distance to Saudi EEZ boundary
    boundary_rows = []

    for _, row in direct_df.iterrows():
        point = Point(float(row["off_lon"]), float(row["off_lat"]))
        nearest = nearest_points(point, saudi_eez.boundary)[1]

        _, _, distance_m = GEOD.inv(
            point.x, point.y, nearest.x, nearest.y
        )

        boundary_rows.append({
            "gap_id": row["gap_id"],
            "dist_eez_boundary_km": distance_m / 1000,
        })

    boundary_df = pd.DataFrame(boundary_rows)

    # History: only gaps completed before current start
    history_rows = []

    for _, current in dev_df.iterrows():
        previous = dev_df[
            (dev_df["ssvid"] == current["ssvid"]) &
            (dev_df["end"] < current["start"])
        ]

        previous_durations = []
        previous_distances = []

        for prev_id in previous["gap_id"]:
            prev_record = unique_v2[prev_id]
            previous_durations.append(
                float(prev_record["gap"]["durationHours"])
            )
            previous_distances.append(
                float(prev_record["gap"]["distanceKm"])
            )

        history_rows.append({
            "gap_id": current["gap_id"],
            "hist_n_prev_gaps": len(previous),
            "hist_median_prev_duration_h": (
                float(np.median(previous_durations))
                if previous_durations else np.nan
            ),
            "hist_median_prev_distance_km": (
                float(np.median(previous_distances))
                if previous_distances else np.nan
            ),
            "hist_missing": int(len(previous) == 0),
        })

    history_df = pd.DataFrame(history_rows)

    # Merge features
    feature_tables = [direct_df, calendar_df, boundary_df, history_df]

    for table in feature_tables:
        if not table["gap_id"].is_unique:
            raise ValueError("Duplicate gap IDs in feature table")

    features_df = direct_df.copy()

    for table in feature_tables[1:]:
        features_df = features_df.merge(
            table, on="gap_id", how="inner", validate="one_to_one"
        )

    # Labels
    label_rows = []

    for gap_id in features_df["gap_id"]:
        gap = unique_v2[gap_id]["gap"]
        duration_h = float(gap["durationHours"])

        label_rows.append({
            "gap_id": gap_id,
            "on_lat": float(gap["onPosition"]["lat"]),
            "on_lon": float(gap["onPosition"]["lon"]),
            "duration_h": duration_h,
            "log_duration_h": np.log(duration_h),
        })

    labels_df = pd.DataFrame(label_rows)

    development_df = features_df.merge(
        labels_df, on="gap_id", how="inner", validate="one_to_one"
    )

    # Metadata
    metadata_rows = []

    for gap_id in development_df["gap_id"]:
        record = unique_v2[gap_id]
        files = id_to_files[gap_id]

        if all(name.startswith("red_sea") for name in files):
            coast = "red_sea"
        elif all(name.startswith("arabian_gulf") for name in files):
            coast = "gulf"
        else:
            coast = "ambiguous"

        start = pd.to_datetime(record["start"], utc=True)
        end = pd.to_datetime(record["end"], utc=True)

        metadata_rows.append({
            "gap_id": gap_id,
            "ssvid": str(record["vessel"]["ssvid"]),
            "vessel_id": str(record["vessel"]["id"]),
            "year": start.year,
            "coast": coast,
            "start": start,
            "end": end,
        })

    metadata_df = pd.DataFrame(metadata_rows)

    development_df = development_df.merge(
        metadata_df, on="gap_id", how="inner", validate="one_to_one"
    )

    # Post-analysis columns: retained for QC, not model features
    post_rows = []

    for gap_id in development_df["gap_id"]:
        record = unique_v2[gap_id]

        post_rows.append({
            "gap_id": gap_id,
            "post_distance_km": float(record["gap"]["distanceKm"]),
            "post_implied_speed_kn": float(
                record["gap"]["impliedSpeedKnots"]
            ),
            "post_end_dist_shore_km": float(
                record["distances"]["endDistanceFromShoreKm"]
            ),
            "post_end_dist_port_km": float(
                record["distances"]["endDistanceFromPortKm"]
            ),
        })

    post_df = pd.DataFrame(post_rows)

    development_df = development_df.merge(
        post_df, on="gap_id", how="inner", validate="one_to_one"
    )

    # Vessel type grouping: same N=5 rule as original notebook
    type_counts = development_df["vessel_type"].value_counts()
    common_types = set(type_counts[type_counts >= 5].index)

    def group_vessel_type(value):
        if value in common_types and value != "other":
            return value
        return "other_or_rare"

    development_df["grp_vessel_type"] = (
        development_df["vessel_type"].apply(group_vessel_type)
    )

    if not development_df["coast"].isin(["red_sea", "gulf"]).all():
        raise ValueError("Unexpected coast classification")

    # Red Sea only: grp_coast removed

    result = development_df.sort_values(
        by="gap_id", kind="mergesort"
    ).reset_index(drop=True)

    if not result["gap_id"].is_unique:
        raise ValueError("Duplicate final gap IDs")

    if result["year"].gt(2024).any():
        raise ValueError("Temporal test records found in development data")

    return result


if __name__ == "__main__":
    df = build_development()
    print("Development rows:", len(df))
    print("Columns:", len(df.columns))
    print("Year range:", df["year"].min(), "to", df["year"].max())
    print("No dataset files written.")


def build_temporal_features(source_dir=DEFAULT_SOURCE,
                            development_df=None):
    """Build 2025 features only, using <=2024 vessel history.

    No 2025 labels, end timestamps, or post-gap outcomes
    are accessed. Nothing is written to disk.
    """
    source_dir = Path(source_dir)
    raw_dir = source_dir
    eez_path = source_dir / "saudi_eez.geojson"

    if development_df is None:
        development_df = build_development(source_dir)

    if not development_df["year"].le(2024).all():
        raise ValueError("Development history includes 2025")

    eez = (
        gpd.read_file(eez_path)
        .to_crs("EPSG:4326")
        .geometry.union_all()
    )

    # Skip the 2025 rebuild when sealed raw files are unavailable.
    # The notebook will verify frozen test features instead.
    if not list(raw_dir.glob("red_sea_2025.jsonl")):
        print("2025 raw file unavailable — rebuild skipped.")
        return None

    records = {}
    id_to_files = defaultdict(set)

    for path in sorted(raw_dir.glob("red_sea_2025.jsonl")):
        with path.open(encoding="utf-8") as file:
            for line in file:
                if not line.strip():
                    continue

                record = json.loads(line)
                start = pd.to_datetime(
                    record["start"], utc=True
                )

                if start.year != 2025:
                    continue

                gap_id = str(record["id"])
                records.setdefault(gap_id, record)
                id_to_files[gap_id].add(path.name)

    if not records:
        raise ValueError("No 2025 records found")

    type_counts = development_df[
        "vessel_type"
    ].value_counts()

    common_types = set(
        type_counts[type_counts >= 5].index
    )

    history = development_df[
        [
            "ssvid", "end",
            "duration_h", "post_distance_km"
        ]
    ].copy()

    history["ssvid"] = history["ssvid"].astype(str)
    history["end"] = pd.to_datetime(
        history["end"], utc=True
    )

    rows = []

    for gap_id in sorted(records):
        record = records[gap_id]
        gap = record["gap"]
        vessel = record["vessel"]

        start = pd.to_datetime(
            record["start"], utc=True
        )

        off = gap["offPosition"]
        lat = float(off["lat"])
        lon = float(off["lon"])
        point = Point(lon, lat)

        if not eez.covers(point):
            continue

        ssvid = str(vessel["ssvid"])
        files = id_to_files[gap_id]

        if all(f.startswith("red_sea") for f in files):
            coast = "red_sea"
        elif all(f.startswith("arabian_gulf") for f in files):
            coast = "gulf"
        else:
            raise ValueError(
                f"Ambiguous coast for {gap_id}"
            )

        nearest = nearest_points(
            point, eez.boundary
        )[1]

        _, _, distance_m = GEOD.inv(
            lon, lat, nearest.x, nearest.y
        )

        previous = history[
            (history["ssvid"] == ssvid)
            & (history["end"] < start)
        ]

        n_prev = len(previous)

        vessel_type = vessel["type"]

        grouped_type = (
            vessel_type
            if vessel_type in common_types
            and vessel_type != "other"
            else "other_or_rare"
        )

        rows.append({
            "gap_id": gap_id,
            "ssvid": ssvid,
            "off_lat": lat,
            "off_lon": lon,
            "pos_12h_before_sat": int(
                gap["positions12HoursBeforeSat"]
            ),
            "start_dist_shore_km": (
                record["distances"][
                    "startDistanceFromShoreKm"
                ]
            ),
            "start_dist_port_km": (
                record["distances"][
                    "startDistanceFromPortKm"
                ]
            ),
            "region_eez": record["regions"]["eez"],
            "region_fao": record["regions"]["fao"],
            "vessel_flag": vessel["flag"],
            "hour_sin": np.sin(
                2 * np.pi * start.hour / 24
            ),
            "hour_cos": np.cos(
                2 * np.pi * start.hour / 24
            ),
            "dow_sin": np.sin(
                2 * np.pi * start.dayofweek / 7
            ),
            "dow_cos": np.cos(
                2 * np.pi * start.dayofweek / 7
            ),
            "month_sin": np.sin(
                2 * np.pi * (start.month - 1) / 12
            ),
            "month_cos": np.cos(
                2 * np.pi * (start.month - 1) / 12
            ),
            "dist_eez_boundary_km": distance_m / 1000,
            "hist_n_prev_gaps": n_prev,
            "hist_median_prev_duration_h": (
                float(previous["duration_h"].median())
                if n_prev else np.nan
            ),
            "hist_median_prev_distance_km": (
                float(previous["post_distance_km"].median())
                if n_prev else np.nan
            ),
            "hist_missing": int(n_prev == 0),
            "vessel_type": vessel_type,
            "grp_vessel_type": grouped_type,
            "coast": coast,
        })

    result = pd.DataFrame(rows)

    if result.empty:
        raise ValueError("No Saudi 2025 test gaps")

    if not result["gap_id"].is_unique:
        raise ValueError("Duplicate test gap IDs")

    return result.sort_values(
        "gap_id", kind="mergesort"
    ).reset_index(drop=True)
