from __future__ import annotations

from typing import Iterable, List, Tuple

import numpy as np

from .io import logger

try:
    import geopandas as gpd
except ImportError:  # pragma: no cover
    gpd = None
    logger.error("geopandas required for graph construction")

try:
    from sklearn.neighbors import NearestNeighbors
except ImportError:  # pragma: no cover
    NearestNeighbors = None
    logger.warning("scikit-learn missing; kNN graph will be unavailable")


EdgeIndex = Tuple[np.ndarray, np.ndarray]


def build_queen_contiguity(grid: "gpd.GeoDataFrame") -> EdgeIndex:
    if gpd is None:
        raise ImportError("geopandas not available")
    if grid.empty:
        raise ValueError("Grid is empty")

    grid = grid.reset_index(drop=True)
    geoms = grid.geometry
    sindex = grid.sindex

    edges: List[Tuple[int, int]] = []
    for idx, geom in geoms.items():
        candidate_ids = list(sindex.query(geom, predicate="intersects"))
        for other_idx in candidate_ids:
            if idx >= other_idx:
                continue
            other_geom = geoms.iloc[other_idx]
            if not geom.disjoint(other_geom):
                edges.append((idx, other_idx))

    return edge_index_from_pairs(edges, directed=False)


def build_knn(grid: "gpd.GeoDataFrame", k: int = 6) -> EdgeIndex:
    if NearestNeighbors is None:
        raise ImportError("scikit-learn not installed")

    grid = grid.reset_index(drop=True)
    centroids = np.vstack([grid.geometry.centroid.x, grid.geometry.centroid.y]).T
    model = NearestNeighbors(n_neighbors=k + 1)
    model.fit(centroids)
    _, indices = model.kneighbors(centroids)

    edges: List[Tuple[int, int]] = []
    for i, neighbors in enumerate(indices):
        for neighbor in neighbors[1:]:
            edges.append((i, neighbor))
    return edge_index_from_pairs(edges, directed=False)


def edge_index_from_pairs(pairs: Iterable[Tuple[int, int]], directed: bool = False) -> EdgeIndex:
    edge_list: List[Tuple[int, int]] = []
    for i, j in pairs:
        edge_list.append((i, j))
        if not directed:
            edge_list.append((j, i))
    if not edge_list:
        return np.array([], dtype=int), np.array([], dtype=int)
    edges = np.array(edge_list, dtype=int).T
    return edges[0], edges[1]
