from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd

import os, sys
# Ensure project root is importable when running via file path
if __package__ in (None, ""):
    sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from utils.cli import base_parser, parse_config
from utils.io import ensure_output_dir, logger


def parse_args() -> argparse.Namespace:
    parser = base_parser("Temporal smoothing of cluster labels and change metrics")
    parser.add_argument("--method", choices=["potts"], default="potts", help="Smoothing method")
    parser.add_argument("--strength", type=float, default=0.6, help="Strength parameter controlling iterations")
    parser.add_argument("--iterations", type=int, default=None, help="Explicit number of smoothing iterations")
    return parser.parse_args()


def load_graph(out_dir: Path) -> Dict[str, List[str]]:
    graph_path = out_dir / "static_graph.npz"
    if not graph_path.exists():
        raise SystemExit("Static graph not found. Run processing/04_build_graphs.py")
    data = np.load(graph_path, allow_pickle=True)
    nodes = data["nodes"]
    edge_index = data["edge_index"].astype(int)
    adjacency: Dict[str, List[str]] = {node: [] for node in nodes}
    for src, dst in edge_index.T:
        src_node = nodes[src]
        dst_node = nodes[dst]
        adjacency[src_node].append(dst_node)
    return adjacency


def potts_smoothing(pivot: pd.DataFrame, adjacency: Dict[str, List[str]], iterations: int) -> pd.DataFrame:
    smoothed = pivot.copy()
    hours = list(pivot.columns)
    for _ in range(iterations):
        updated = smoothed.copy()
        for hex_id in smoothed.index:
            series = smoothed.loc[hex_id]
            for hour in hours:
                votes = [series[hour]]
                # Temporal neighbours
                hour_idx = hours.index(hour)
                if hour_idx > 0:
                    votes.append(series[hours[hour_idx - 1]])
                if hour_idx < len(hours) - 1:
                    votes.append(series[hours[hour_idx + 1]])
                # Spatial neighbours
                for neighbour in adjacency.get(hex_id, []):
                    if neighbour in smoothed.index:
                        votes.append(smoothed.loc[neighbour, hour])
                counts = Counter(votes)
                new_label, _ = counts.most_common(1)[0]
                updated.loc[hex_id, hour] = new_label
        smoothed = updated
    return smoothed


def compute_change_metrics(smoothed: pd.DataFrame) -> pd.DataFrame:
    records = []
    for hex_id, row in smoothed.iterrows():
        seq = row.to_numpy(dtype=int)
        changes = np.where(np.diff(seq) != 0)[0]
        first_switch = int(changes[0] + 1) if changes.size > 0 else None
        switches_count = int(changes.size)
        counts = np.bincount(seq)
        probs = counts / counts.sum()
        entropy = float(-(probs[probs > 0] * np.log(probs[probs > 0])).sum())
        records.append(
            {
                "hex_id": hex_id,
                "first_switch_hour_idx": first_switch,
                "switches_count": switches_count,
                "entropy": entropy,
            }
        )
    return pd.DataFrame(records)


def main() -> None:
    args = parse_args()
    cfg = parse_config(args.config)
    out_dir = ensure_output_dir(cfg)

    labels_path = out_dir / "labels_hourly.parquet"
    if not labels_path.exists():
        raise SystemExit("labels_hourly.parquet not found. Run clustering/cluster.py first.")

    labels = pd.read_parquet(labels_path)
    required_cols = {"hex_id", "hour_idx", "cluster"}
    if not required_cols.issubset(labels.columns):
        raise SystemExit("labels_hourly.parquet missing required columns hex_id/hour_idx/cluster")

    adjacency = load_graph(out_dir)
    pivot = labels.pivot(index="hex_id", columns="hour_idx", values="cluster").fillna(method="ffill", axis=1).fillna(method="bfill", axis=1)

    iterations = args.iterations if args.iterations is not None else max(1, int(args.strength * 5))
    logger.info(f"Running Potts-style smoothing for {iterations} iterations")
    smoothed = potts_smoothing(pivot, adjacency, iterations)

    smoothed_df = smoothed.stack().reset_index()
    smoothed_df.columns = ["hex_id", "hour_idx", "cluster_smoothed"]
    merged = labels.merge(smoothed_df, on=["hex_id", "hour_idx"], how="left")

    out_labels = out_dir / "labels_hourly_smoothed.parquet"
    logger.info(f"Writing smoothed labels to {out_labels}")
    merged.to_parquet(out_labels, index=False)

    metrics = compute_change_metrics(smoothed)
    metrics_path = out_dir / "change_stats.parquet"
    logger.info(f"Writing change statistics to {metrics_path}")
    metrics.to_parquet(metrics_path, index=False)


if __name__ == "__main__":
    main()

