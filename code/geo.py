import numpy as np

from pyproj import Geod
from shapely.geometry import Point
from shapely.ops import nearest_points

_GEOD = Geod(ellps="WGS84")


def geodesic_distance_km(lat1, lon1, lat2, lon2):
    """Calculate WGS84 geodesic distance in kilometers."""
    _, _, distance_m = _GEOD.inv(
        float(lon1), float(lat1),
        float(lon2), float(lat2)
    )
    return float(distance_m / 1000)


def is_inside_saudi_eez(lat, lon, eez_geometry):
    """Check if a point is inside or on Saudi EEZ boundaries."""
    point = Point(float(lon), float(lat))
    return bool(eez_geometry.covers(point))


def distance_to_eez_boundary_km(lat, lon, eez_geometry):
    """Approximate distance to EEZ boundary in kilometers.

    Uses planar nearest-point selection followed by
    WGS84 geodesic distance.
    """
    point = Point(float(lon), float(lat))

    nearest_boundary = nearest_points(
        point, eez_geometry.boundary
    )[1]

    _, _, distance_m = _GEOD.inv(
        point.x, point.y,
        nearest_boundary.x, nearest_boundary.y
    )

    return float(distance_m / 1000)


def _nearest_sea_point_unchecked(lat, lon, land_geometry):
    """Find an approximate nearby sea point using the land mask.

    Returns (latitude, longitude).
    The result is not guaranteed to be the mathematically
    closest sea point. Use only within the land mask coverage.
    """
    point = Point(float(lon), float(lat))

    if not land_geometry.covers(point):
        return float(lat), float(lon)

    coast = nearest_points(
        point, land_geometry.boundary
    )[1]

    azimuth, _, _ = _GEOD.inv(
        point.x, point.y, coast.x, coast.y
    )

    angle_offsets = [
        0, -15, 15, -30, 30,
        -60, 60, -90, 90,
        -120, 120, 180
    ]

    distances_m = [
        10, 25, 50, 100, 250,
        500, 1000, 2000, 5000, 10000
    ]

    candidates = []

    for angle in angle_offsets:
        bearing = (azimuth + angle) % 360

        for distance_m in distances_m:
            new_lon, new_lat, _ = _GEOD.fwd(
                coast.x, coast.y, bearing, distance_m
            )

            candidate = Point(new_lon, new_lat)

            if not land_geometry.covers(candidate):
                moved_km = geodesic_distance_km(
                    lat, lon, new_lat, new_lon
                )

                candidates.append(
                    (moved_km, new_lat, new_lon)
                )

    if not candidates:
        raise ValueError(
            "No sea point found — manual review required"
        )

    _, sea_lat, sea_lon = min(candidates)

    return float(sea_lat), float(sea_lon)



def _nearest_sea_point_with_coverage(lat, lon, land_geometry, coverage):
    """Return an approximate sea point within map coverage.

    Parameters
    ----------
    lat, lon : float
        Input coordinates in EPSG:4326.
    land_geometry : shapely geometry
        Natural Earth land mask clipped to the study area.
    coverage : shapely geometry
        Polygon specifying the land mask's valid coverage.

    Returns
    -------
    tuple
        (latitude, longitude)

    Raises
    ------
    ValueError
        If input or result is outside coverage or still on land.

    Note
    ----
    This is an approximate correction, not an exact geodesic
    nearest-sea optimization.
    """
    point = Point(float(lon), float(lat))

    if not coverage.covers(point):
        raise ValueError("Location outside land mask coverage")

    sea_lat, sea_lon = _nearest_sea_point_unchecked(
        lat, lon, land_geometry
    )

    result = Point(sea_lon, sea_lat)

    if not coverage.covers(result):
        raise ValueError("Result outside land mask coverage")

    if land_geometry.covers(result):
        raise ValueError("Result is still on land")

    return float(sea_lat), float(sea_lon)


# M1 interface functions

from math import radians, sin, cos, asin, sqrt, atan2, degrees
from functools import lru_cache
from pathlib import Path
import geopandas as gpd
import json
from shapely.geometry import box

_DATA_ROOT = Path(__file__).resolve().parent.parent / "data"


@lru_cache(maxsize=1)
def _default_land():
    land_path = _DATA_ROOT / "land.gpkg"
    metadata_path = (
        _DATA_ROOT
        / "raw/natural_earth/land_build_metadata.json"
    )

    gdf = gpd.read_file(land_path).to_crs("EPSG:4326")
    metadata = json.loads(
        metadata_path.read_text(encoding="utf-8")
    )

    return (
        gdf.geometry.union_all(),
        box(*metadata["clip_bounds"])
    )


@lru_cache(maxsize=1)
def _default_eez():
    gdf = gpd.read_file(
        _DATA_ROOT / "saudi_eez.gpkg"
    ).to_crs("EPSG:4326")

    return gdf.geometry.union_all()


def haversine_km(lat1, lon1, lat2, lon2):
    """Great-circle distance in km; supports scalars and NumPy arrays."""
    lat1, lon1, lat2, lon2 = [
        np.radians(np.asarray(v, dtype=float))
        for v in (lat1, lon1, lat2, lon2)
    ]

    a = (
        np.sin((lat2 - lat1) / 2) ** 2
        + np.cos(lat1) * np.cos(lat2)
        * np.sin((lon2 - lon1) / 2) ** 2
    )

    a = np.clip(a, 0.0, 1.0)
    distance = 6371.0088 * 2 * np.arcsin(np.sqrt(a))

    return float(distance) if distance.ndim == 0 else distance


def geodesic_east_north_km(off, on):
    off_lat, off_lon = off
    on_lat, on_lon = on

    azimuth, _, distance_m = _GEOD.inv(
        float(off_lon), float(off_lat),
        float(on_lon), float(on_lat)
    )

    angle = radians(azimuth)

    return (
        float(distance_m / 1000 * sin(angle)),
        float(distance_m / 1000 * cos(angle))
    )


def east_north_to_lat_lon(off, east_km, north_km):
    off_lat, off_lon = off

    bearing = degrees(
        atan2(float(east_km), float(north_km))
    )

    distance_m = (
        sqrt(float(east_km)**2 + float(north_km)**2)
        * 1000
    )

    lon, lat, _ = _GEOD.fwd(
        float(off_lon),
        float(off_lat),
        bearing,
        distance_m
    )

    return float(lat), float(lon)


def is_on_land(lat, lon):
    land, coverage = _default_land()
    point = Point(float(lon), float(lat))

    if not coverage.covers(point):
        raise ValueError(
            "Location outside land mask coverage"
        )

    return bool(land.covers(point))


def nearest_sea_point(
    lat, lon, land_geometry=None, coverage=None
):
    if land_geometry is None or coverage is None:
        default_land, default_coverage = _default_land()

        if land_geometry is None:
            land_geometry = default_land

        if coverage is None:
            coverage = default_coverage

    return _nearest_sea_point_with_coverage(
        lat, lon, land_geometry, coverage
    )


def dist_to_eez_boundary_km(lat, lon):
    return distance_to_eez_boundary_km(
        lat, lon, _default_eez()
    )
