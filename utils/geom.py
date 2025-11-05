from __future__ import annotations

from pathlib import Path
from typing import Iterable

from .io import logger

try:
    import geopandas as gpd
except ImportError:  # pragma: no cover
    gpd = None
    logger.error("geopandas is required. Please install it in the conda environment.")

try:
    import pyproj  # noqa: F401
except ImportError:  # pragma: no cover
    logger.warning("pyproj not installed; CRS transformations will be unavailable.")

try:
    from shapely import wkt
    from shapely.geometry import LineString
except ImportError:  # pragma: no cover
    wkt = None
    LineString = None
    logger.error("shapely is required for geometry operations. Install shapely >=2.0.")


def ensure_crs(frame: "gpd.GeoDataFrame", target: int | str) -> "gpd.GeoDataFrame":
    """Ensure GeoDataFrame is in target CRS."""

    if frame.crs is None:
        raise ValueError("GeoDataFrame has no CRS; cannot reproject")

    if frame.crs.to_string() == str(target):
        return frame

    return frame.to_crs(target)


def read_gpkg(path: str | Path, layer: str | None = None) -> "gpd.GeoDataFrame":
    if gpd is None:
        raise ImportError("geopandas not available")
    path = Path(path)
    try:
        return gpd.read_file(path, layer=layer)
    except Exception as exc:
        logger.error(f"Failed to read {path} with geopandas: {exc}")
        raise


def wkt_to_geoseries(values: Iterable[str], target_crs: int | str) -> "gpd.GeoSeries":
    if wkt is None or gpd is None:
        raise ImportError("shapely/geopandas are required to parse WKT")
    geometries = [wkt.loads(v) if v else None for v in values]
    return gpd.GeoSeries(geometries, crs="EPSG:4326").to_crs(target_crs)


def make_linestring(start_geom, end_geom) -> LineString | None:
    if LineString is None:
        raise ImportError("shapely not installed")
    if start_geom is None or end_geom is None:
        return None
    return LineString([start_geom, end_geom])


def clip_to_boundary(frame: "gpd.GeoDataFrame", boundary: "gpd.GeoDataFrame") -> "gpd.GeoDataFrame":
    if gpd is None:
        raise ImportError("geopandas not available")
    if frame.empty:
        return frame
    if frame.crs != boundary.crs:
        boundary = boundary.to_crs(frame.crs)
    return frame.clip(boundary)
