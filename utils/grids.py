from __future__ import annotations

import math

from shapely.geometry import Polygon

from .geom import ensure_crs
from .io import logger

try:
    import geopandas as gpd
except ImportError:  # pragma: no cover
    gpd = None
    logger.error("geopandas is required for grid generation.")


def generate_hex_grid(boundary: "gpd.GeoDataFrame", edge_m: float, crs: int | str) -> "gpd.GeoDataFrame":
    """Generate a flat-top hexagon grid clipped to the boundary."""

    if gpd is None:
        raise ImportError("geopandas not available")
    if boundary.crs is None:
        raise ValueError("Boundary must have a CRS")

    boundary = ensure_crs(boundary, crs)
    bounds = boundary.total_bounds
    minx, miny, maxx, maxy = bounds

    side = edge_m / math.sqrt(3.0)
    horiz_spacing = math.sqrt(3.0) * side
    vert_spacing = 1.5 * side

    hexes = []
    geom_union = boundary.geometry.unary_union

    row = 0
    y = miny - 2 * side
    while y <= maxy + 2 * side:
        x_offset = (row % 2) * (horiz_spacing / 2.0)
        x = minx - 2 * side
        while x <= maxx + 2 * side:
            cx = x + side + x_offset
            cy = y + side
            poly = _hexagon(cx, cy, side)
            if geom_union.intersects(poly):
                clipped = poly.intersection(geom_union)
                if not clipped.is_empty:
                    hexes.append(clipped)
            x += horiz_spacing
        y += vert_spacing
        row += 1

    grid = gpd.GeoDataFrame(geometry=hexes, crs=boundary.crs)
    grid["hex_id"] = [f"hex_{i:05d}" for i in range(len(grid))]
    return grid


def _hexagon(cx: float, cy: float, side: float) -> Polygon:
    angles = [0, 60, 120, 180, 240, 300]
    points = [
        (
            cx + side * math.cos(math.radians(angle)),
            cy + side * math.sin(math.radians(angle)),
        )
        for angle in angles
    ]
    return Polygon(points)
