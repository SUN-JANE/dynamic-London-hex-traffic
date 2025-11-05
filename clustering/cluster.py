from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

import os, sys
# Ensure project root is importable when running via file path
if __package__ in (None, ""):
    sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from utils.cli import base_parser, parse_config
from utils.io import ensure_output_dir, logger

from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

def parse_args() -> argparse.Namespace:
    parser = base_parser("Cluster temporal embeddings into functional area types")
    parser.add_argument("--auto_k", action="store_true", help="Search for optimal K using silhouette score")
    parser.add_argument("--max_k", type=int, default=None, help="Upper bound for auto-K search")
    return parser.parse_args()


def choose_k(features: np.ndarray, cfg: dict, auto_k: bool, max_k_cli: int | None) -> int:
    cluster_cfg = cfg.get("clustering", {})
    if not auto_k:
        k_manual = cluster_cfg.get("K")
        if k_manual is None:
            raise SystemExit("clustering.K is not set and auto_k was not requested")
        return int(k_manual)

    max_k = max_k_cli or cluster_cfg.get("max_k", 10)
    if max_k < 2:
        max_k = 2

    best_k = 2
    best_score = -1.0
    for k in range(2, max_k + 1):
        if k >= len(features):
            break
        model = KMeans(n_clusters=k, n_init="auto", random_state=42)
        labels = model.fit_predict(features)
        score = silhouette_score(features, labels)
        logger.info(f"Silhouette score for k={k}: {score:.3f}")
        if score > best_score:
            best_score = score
            best_k = k
    logger.info(f"Selected k={best_k} with silhouette score {best_score:.3f}")
    return best_k


def main() -> None:
    args = parse_args()
    cfg = parse_config(args.config)
    out_dir = ensure_output_dir(cfg)

    candidates = [
        ("Z.parquet", "z_"),
        ("Zsecond.parquet", "z_"),
        ("Z16dim.parquet", "Z16dim_"),
    ]
    df = None
    feature_cols: list[str] = []
    used_path: Path | None = None

    for filename, prefix in candidates:
        candidate_path = out_dir / filename
        if not candidate_path.exists():
            continue
        candidate_df = pd.read_parquet(candidate_path)
        cols = [c for c in candidate_df.columns if c.startswith(prefix)]
        if cols:
            df = candidate_df
            feature_cols = cols
            used_path = candidate_path
            logger.info(f"Using embeddings from {candidate_path} with prefix '{prefix}'")
            break

    if df is None or not feature_cols:
        raise SystemExit(
            "No suitable embedding file found. Run model/train.py or model/train16dim.py first."
        )

    features = df[feature_cols].to_numpy(dtype=np.float32)
    k = choose_k(features, cfg, args.auto_k, args.max_k)

    logger.info(f"Fitting k-means with k={k}")
    model = KMeans(n_clusters=k, n_init="auto", random_state=42)
    df["cluster"] = model.fit_predict(features)

    out_path = out_dir / "labels_hourly.parquet"
    logger.info(f"Writing cluster labels to {out_path}")
    df.to_parquet(out_path, index=False)

    centers_path = out_dir / "cluster_centers.npy"
    np.save(centers_path, model.cluster_centers_)
    logger.info(f"Cluster centers saved to {centers_path}")


if __name__ == "__main__":
    main()
