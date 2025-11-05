# Lewisham Dynamic Functional Area Analysis

End-to-end pipeline for generating a 500 m hexagonal grid over Lewisham, aggregating POI and vehicle trajectory data into hourly features, learning temporal-spatial embeddings with a Transformer + GCN, and deriving unsupervised functional clusters with visual diagnostics.

## Project Layout

```
project/
  README.md
  config/london_hex500.yaml
  config/poi_categories.yaml
  processing/
    00_make_grid.py
    01_poi_features.py
    02_traj_points.py
    03_hourly_aggregate.py
    04_build_graphs.py
  model/
    temporal_transformer.py
    graph_module.py
    losses.py
    train.py
  clustering/
    cluster.py
    smooth_change.py
  viz/
    plot_maps.py
    plot_profiles.py
  utils/
    io.py
    cli.py
    geom.py
    grids.py
    timebins.py
    graphs.py
    features.py
```

All paths are pre-configured for the existing workspace (see `config/london_hex500.yaml`). Outputs are written to `output1/` under the base directory.

## File Guide (what each file is for and why)

- `config/london_hex500.yaml`: Single source of truth for paths/CRS and pipeline knobs (trajectory columns, unit provider, dwell/alloc thresholds, outputs, runtime options). Needed so all scripts align on data locations and parameters.
- `config/poi_categories.yaml`: Mapping from detailed POI categories to broader groups for stable POI feature engineering (TF‑IDF → PCA). Kept separate so analysts can adjust semantics without code changes.

- `processing/00_make_grid.py`: Generates the default 500 m hex grid clipped to the borough boundary. Needed to define consistent spatial units used by feature aggregation, graphs, and modeling.
- `processing/01_poi_features.py`: Builds per‑unit POI vectors (counts/TF‑IDF → PCA) used as static context features for modeling and cluster interpretation.
- `processing/02_traj_points.py`: Dwell‑aware, unit‑agnostic per‑hour aggregation from SnappedPath/TimestampPath/SpeedPath. Outputs unit‑hour alloc fact table and metrics (veh_minutes, unique_trips). Provides robust traffic intensity insensitive to jitter/sampling.
- `processing/03_hourly_aggregate.py`: Assembles per‑unit per‑hour features from multiple sources (e.g., traffic metrics, POI context) into a modeling table.
- `processing/04_build_graphs.py`: Constructs spatial adjacency graphs (static/dynamic) over units for GNN components and smoothing.

- `utils/io.py`: Config loading (with ${} expansion), path resolution, output directory management, logging helpers. Needed by all scripts for consistent I/O.
- `utils/cli.py`: Base argparse with `--config` and helpers to parse the YAML config. Standardizes CLI across scripts.
- `utils/geom.py`: Geometry helpers (WKT parsing, CRS conversion, reading GPKG, clipping). Used wherever geometries are read or transformed.
- `utils/grids.py`: Hex grid generation utilities used by `00_make_grid.py`.
- `utils/timebins.py`: Timezone‑aware parsing and binning utilities for hourly slicing and time features.
- `utils/graphs.py`: Graph utilities for building/serializing adjacency structures.
- `utils/features.py`: Generic feature helpers (e.g., scaling/aggregation) used in processing.

- `model/temporal_transformer.py`: Temporal encoder for per‑unit hourly sequences.
- `model/graph_module.py`: GNN layers to inject spatial structure (e.g., GCN) into representations.
- `model/losses.py`: Loss functions for training objectives.
- `model/train.py`: Training loop tying together data loading, model, and optimization.

- `clustering/cluster.py`: Runs clustering over learned representations to derive functional areas.
- `clustering/smooth_change.py`: Temporal‑spatial smoothing and change metrics for stability analysis.

- `viz/plot_maps.py`: Map visualizations for grids, clusters, and features.
- `viz/plot_profiles.py`: Temporal profiles and category breakdowns for interpretation.

## Environment

- Python 3.13.2 (conda env provided by user)
- Core libraries: geopandas, pyogrio, pandas, numpy, pyarrow, shapely, pyproj, rtree, h3, scikit-learn, networkx, matplotlib, contextily, tqdm, pyyaml, loguru, torch, torch-geometric, pytorch-lightning.

Each script guards imports and prints helpful error messages if packages are missing.

## Pipeline

1. **Grid generation**
   ```bash
   python processing/00_make_grid.py --config config/london_hex500.yaml
   ```
2. **POI aggregation**
   ```bash
   python processing/01_poi_features.py --config config/london_hex500.yaml
   ```
3. **Trajectory preprocessing**
   ```bash
   python processing/02_traj_points.py --config config/london_hex500.yaml
   ```
4. **Hourly feature assembly**
   ```bash
   python processing/03_hourly_aggregate.py --config config/london_hex500.yaml --approx_lines true
   ```
5. **Graph construction**
   ```bash
   python processing/04_build_graphs.py --config config/london_hex500.yaml
   ```
6. **Model training**
   ```bash
   python model/train.py --config config/london_hex500.yaml --epochs 2 --subset_frac 0.2
   ```
7. **Clustering**
   ```bash
   python clustering/cluster.py --config config/london_hex500.yaml --auto_k true --max_k 8
   ```
8. **Temporal smoothing and change stats**
   ```bash
   python clustering/smooth_change.py --config config/london_hex500.yaml --method potts --strength 0.6
   ```
9. **Visualisations**
   ```bash
   python viz/plot_maps.py --config config/london_hex500.yaml
   python viz/plot_profiles.py --config config/london_hex500.yaml
   ```

## Key Outputs (in `output1/`)

- `grid_hex500.parquet`, `grid_hex500.geojson`
- `poi_features.parquet`
- `traj_processed.parquet`
- `hourly_features.parquet`
- `static_graph.npz`, `static_graph_edges.parquet`
- `Z.parquet` (temporal embeddings)
- `labels_hourly.parquet`, `labels_hourly_smoothed.parquet`
- `change_stats.parquet`
- `cluster_maps.png`, `cluster_profiles.png`, `cluster_poi_composition.png`

## Notes

- Timezone defaults to Europe/London and 24 hourly bins on `2023-10-18` (configurable).
- `config/poi_categories.yaml` maps raw POI categories to ~20 broader groups for TF-IDF + PCA static embeddings.
- `model/train.py` trains full-batch by default (ensures GCN sees the whole graph). Use `--subset_frac` for debug runs; edges are filtered accordingly.
- `clustering/smooth_change.py` applies a simple Potts-style temporal-spatial majority filter and reports early change metrics.
- Visual scripts automatically fall back to raw clusters if smoothed labels are unavailable.

