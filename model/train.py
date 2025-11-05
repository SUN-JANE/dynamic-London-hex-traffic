from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import List, Tuple

import numpy as np
import pandas as pd

import os, sys
# Ensure project root is importable when running via file path
if __package__ in (None, ""):
    sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from utils.cli import base_parser, parse_config
from utils.io import ensure_output_dir, logger

import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

import pytorch_lightning as pl


from model.graph_module import SpatialGraphModule
from model.losses import (
    masked_reconstruction_loss,
    modality_alignment_loss,
    spatial_contrastive_loss,
    temporal_contrastive_loss,
)
from model.temporal_transformer import TemporalTransformer


@dataclass
class PreparedData:
    dataset: "HexTemporalDataset"
    edge_index: torch.Tensor
    hex_ids: List[str]
    hours: List[pd.Timestamp]
    dynamic_cols: List[str]


class HexTemporalDataset(Dataset):
    def __init__(self, sequences: np.ndarray, poi: np.ndarray, hex_ids: List[str], hours: List[pd.Timestamp]) -> None:
        self._dynamic = sequences.astype(np.float32)
        self._poi = poi.astype(np.float32)
        self.hex_ids = hex_ids
        self.hours = hours
        print(f"Dataset initialized with {len(self.hex_ids)} hexes, {self.time_steps} time steps, feature dim {self.feature_dim}, POI dim {self.poi_dim}")
        print(f"Dynamic data shape: {self._dynamic.shape}, POI data shape: {self._poi.shape}")

    @property
    def feature_dim(self) -> int:
        return self._dynamic.shape[-1]

    @property
    def time_steps(self) -> int:
        return self._dynamic.shape[1]

    @property
    def poi_dim(self) -> int:
        return self._poi.shape[-1]

    def __len__(self) -> int:  # pragma: no cover - trivial
        return len(self.hex_ids)

    def __getitem__(self, idx: int):  # pragma: no cover - device conversion handled dynamically
        return {
            "dynamic": torch.from_numpy(self._dynamic[idx]),
            "poi": torch.from_numpy(self._poi[idx]),
            "hex_id": self.hex_ids[idx],
        }


class DynamicFunctionalModule(pl.LightningModule):
    def __init__(
        self,
        feature_dim: int,
        poi_dim: int,
        edge_index: torch.Tensor,
        cfg: dict,
    ) -> None:
        super().__init__()
        model_cfg = cfg.get("model", {})
        d_model = model_cfg.get("d_model", 2)
        n_heads = model_cfg.get("n_heads", 4)
        n_layers = model_cfg.get("n_layers", 2)
        dropout = model_cfg.get("dropout", 0.1)
        gnn_type = model_cfg.get("gnn_type", "GCNConv")
        use_poi_fusion = model_cfg.get("use_poi_fusion", True)

        self.encoder = TemporalTransformer(feature_dim, d_model, n_heads, n_layers, dropout)
        self.graph_module = SpatialGraphModule(d_model, hidden_dim=d_model, gnn_type=gnn_type, dropout=dropout)
        self.reconstruction_head = nn.Linear(d_model, feature_dim)
        self.poi_decoder = nn.Linear(d_model, poi_dim)
        self.use_poi_fusion = use_poi_fusion and poi_dim > 0
        if self.use_poi_fusion:
            self.poi_proj = nn.Linear(poi_dim, d_model)
        else:
            self.poi_proj = None

        self.register_buffer("edge_index", edge_index.long())
        train_cfg = cfg.get("train", {})
        self.lr = train_cfg.get("lr", 2e-4)
        self.mask_prob = train_cfg.get("mask_prob", 0.15)

    def forward(self, dynamic: torch.Tensor, poi: torch.Tensor) -> torch.Tensor:
        h = self.encoder(dynamic)
        smoothed = []
        for t in range(h.size(1)):
            h_t = self.graph_module(h[:, t, :], self.edge_index)
            smoothed.append(h_t.unsqueeze(1))
        smoothed_tensor = torch.cat(smoothed, dim=1) if smoothed else h
        h = h + smoothed_tensor
        if self.use_poi_fusion and self.poi_proj is not None:
            poi_embedding = self.poi_proj(poi).unsqueeze(1)
            h = h + poi_embedding
        return h

    def training_step(self, batch, batch_idx):  # pragma: no cover - torch specific
        dynamic = batch["dynamic"].float()
        poi = batch["poi"].float()
        h = self(dynamic, poi)

        mask = (torch.rand(dynamic.shape[0], dynamic.shape[1], device=dynamic.device) < self.mask_prob).float()
        recon = self.reconstruction_head(h)
        loss_mask = masked_reconstruction_loss(recon, dynamic, mask)
        loss_temporal = temporal_contrastive_loss(h)
        loss_spatial = spatial_contrastive_loss(h, self.edge_index)
        poi_pred = self.poi_decoder(h.mean(dim=1))
        loss_poi = modality_alignment_loss(poi_pred, poi)

        loss = loss_mask + loss_temporal + loss_spatial + loss_poi
        self.log_dict(
            {
                "loss": loss,
                "loss_mask": loss_mask,
                "loss_temporal": loss_temporal,
                "loss_spatial": loss_spatial,
                "loss_poi": loss_poi,
            },
            prog_bar=True,
            on_epoch=True,
            on_step=False,
        )
        return loss

    def configure_optimizers(self):  # pragma: no cover - simple optimiser setup
        return torch.optim.Adam(self.parameters(), lr=self.lr)

    def encode_embeddings(self, dynamic: torch.Tensor, poi: torch.Tensor) -> torch.Tensor:
        self.eval()
        with torch.no_grad():
            return self(dynamic, poi)


def parse_args() -> argparse.Namespace:
    parser = base_parser("Train temporal transformer + GCN for Lewisham functional areas")
    parser.add_argument("--epochs", type=int, default=None, help="Override epoch count")
    parser.add_argument("--subset_frac", type=float, default=None, help="Fraction of hexes to use for quick experiments")
    parser.add_argument("--batch_size", type=int, default=None, help="Optional batch size (defaults to full-batch)")
    return parser.parse_args()


def prepare_data(cfg: dict, subset_frac: float | None) -> PreparedData:
    out_dir = ensure_output_dir(cfg)
    hourly_path = out_dir / "hourly_features.parquet"
    poi_path = out_dir / "poi_features.parquet"
    graph_path = out_dir / "static_graph.npz"

    if not hourly_path.exists() or not poi_path.exists() or not graph_path.exists():
        raise SystemExit("Missing inputs. Run processing pipeline before training.")

    hourly = pd.read_parquet(hourly_path)
    poi_raw = pd.read_parquet(poi_path)
    if "hex_id" not in poi_raw.columns and "unit_id" in poi_raw.columns:
        poi_raw = poi_raw.rename(columns={"unit_id": "hex_id"})
    poi = poi_raw.set_index("hex_id")
    graph_data = np.load(graph_path, allow_pickle=True)
    nodes = list(graph_data["nodes"])
    edge_index = graph_data["edge_index"].astype(np.int64)

    dynamic_cols = [c for c in hourly.columns if c.endswith("_z")]
    if not dynamic_cols:
        raise SystemExit("No z-scored dynamic features found in hourly_features.parquet")

    sequences = []
    poi_vectors = []
    hex_ids = []
    valid_node_indices = []
    hours_reference: List[pd.Timestamp] | None = None

    poi_cols = [c for c in poi.columns if c.startswith("poi_pca_")]
    if not poi_cols:
        poi_cols = [c for c in poi.columns if c != "hex_id"]

    for node_idx, hex_id in enumerate(nodes):
        group = hourly[hourly["hex_id"] == hex_id].sort_values("hour_idx")
        if group.empty:
            continue
        seq = group[dynamic_cols].to_numpy(dtype=np.float32)
        if hours_reference is None:
            hours_reference = list(group["hour"])
        sequences.append(seq)
        poi_vec = poi.reindex([hex_id])[poi_cols].fillna(0).to_numpy(dtype=np.float32)[0]
        poi_vectors.append(poi_vec)
        hex_ids.append(hex_id)
        valid_node_indices.append(node_idx)

    if not sequences:
        raise SystemExit("No sequences constructed; ensure hourly features were generated")

    sequences_array = np.stack(sequences)
    poi_array = np.vstack(poi_vectors)

    # Remap edge index to the filtered set
    old_to_new = {old: new for new, old in enumerate(valid_node_indices)}
    mask = np.array([src in old_to_new and dst in old_to_new for src, dst in edge_index.T])
    filtered_edges = edge_index[:, mask]
    new_src = np.array([old_to_new[src] for src in filtered_edges[0]], dtype=np.int64)
    new_dst = np.array([old_to_new[dst] for dst in filtered_edges[1]], dtype=np.int64)
    remapped = np.vstack([new_src, new_dst])

    if subset_frac is not None and subset_frac < 1.0:
        total = len(hex_ids)
        keep = max(1, int(total * subset_frac))
        sequences_array = sequences_array[:keep]
        poi_array = poi_array[:keep]
        hex_ids = hex_ids[:keep]
        hours_reference = hours_reference or []
        valid_idx_set = set(range(keep))
        edge_mask = np.array([(src in valid_idx_set and dst in valid_idx_set) for src, dst in remapped.T])
        remapped = remapped[:, edge_mask]

    dataset = HexTemporalDataset(sequences_array, poi_array, hex_ids, hours_reference or [])
    edge_tensor = torch.from_numpy(remapped)

    return PreparedData(dataset=dataset, edge_index=edge_tensor, hex_ids=hex_ids, hours=hours_reference or [], dynamic_cols=dynamic_cols)


def save_embeddings(model: DynamicFunctionalModule, data: PreparedData, out_dir: Path) -> None:
    loader = DataLoader(data.dataset, batch_size=len(data.dataset), shuffle=False)
    batch = next(iter(loader))
    dynamic = batch["dynamic"].to(model.device).float()
    poi = batch["poi"].to(model.device).float()
    embeddings = model.encode_embeddings(dynamic, poi).cpu().numpy()

    cols = [f"z_{i:03d}" for i in range(embeddings.shape[-1])]
    records = []
    for hex_id, hex_embeddings in zip(data.hex_ids, embeddings):
        for hour_idx, vec in enumerate(hex_embeddings):
            record = {"hex_id": hex_id, "hour_idx": hour_idx}
            if data.hours:
                record["hour"] = data.hours[hour_idx]
            for col, value in zip(cols, vec):
                record[col] = float(value)
            records.append(record)

    df = pd.DataFrame.from_records(records)
    out_path = out_dir / "Zsecond.parquet"
    logger.info(f"Writing embeddings to {out_path}")
    df.to_parquet(out_path, index=False)


def main() -> None:
    args = parse_args()
    cfg = parse_config(args.config)
    out_dir = ensure_output_dir(cfg)

    subset_frac = args.subset_frac if args.subset_frac is not None else cfg.get("train", {}).get("subset_frac", 1.0)
    prepared = prepare_data(cfg, subset_frac)
    edge_index = prepared.edge_index
    model = DynamicFunctionalModule(
        feature_dim=prepared.dataset.feature_dim,
        poi_dim=prepared.dataset.poi_dim,
        edge_index=edge_index,
        cfg=cfg,
    )

    epochs = args.epochs if args.epochs is not None else cfg.get("train", {}).get("epochs", 10)
    batch_size = args.batch_size if args.batch_size else len(prepared.dataset)
    loader = DataLoader(prepared.dataset, batch_size=batch_size, shuffle=False)

    trainer = pl.Trainer(
        max_epochs=epochs,
        accelerator="auto",
        log_every_n_steps=1,
        enable_checkpointing=False,
        default_root_dir=str(out_dir),
    )
    trainer.fit(model, train_dataloaders=loader)

    save_embeddings(model, prepared, out_dir)


if __name__ == "__main__":
    main()
