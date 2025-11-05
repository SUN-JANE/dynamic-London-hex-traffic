from __future__ import annotations

import os
import sys

import pytorch_lightning as pl
import torch
from torch.utils.data import DataLoader

# Ensure project root is importable when running via file path
if __package__ in (None, ""):
    sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from utils.cli import parse_config
from utils.io import ensure_output_dir, logger

from model.train import (
    DynamicFunctionalModule,
    PreparedData,
    parse_args,
    prepare_data,
)


def save_embeddings_16dim(model: DynamicFunctionalModule, data: PreparedData, out_dir) -> None:
    loader = DataLoader(data.dataset, batch_size=len(data.dataset), shuffle=False)
    batch = next(iter(loader))
    dynamic = batch["dynamic"].to(model.device).float()
    poi = batch["poi"].to(model.device).float()
    embeddings = model.encode_embeddings(dynamic, poi).cpu().numpy()

    target_dim = 16
    emb_dim = embeddings.shape[-1]
    if emb_dim < target_dim:
        raise ValueError(
            f"Embedding dimension {emb_dim} is smaller than required {target_dim}. "
            "Adjust model.d_model in the config or verify training setup."
        )
    if emb_dim > target_dim:
        logger.warning(
            "Embedding dimension (%s) exceeds requested %s; truncating to first %s dimensions",
            emb_dim,
            target_dim,
            target_dim,
        )
        embeddings = embeddings[..., :target_dim]

    cols = [f"Z16dim_{i+1:02d}" for i in range(target_dim)]
    records = []
    for hex_id, hex_embeddings in zip(data.hex_ids, embeddings):
        for hour_idx, vec in enumerate(hex_embeddings):
            record = {"hex_id": hex_id, "hour_idx": hour_idx}
            if data.hours:
                record["hour"] = data.hours[hour_idx]
            for col, value in zip(cols, vec):
                record[col] = float(value)
            records.append(record)

    import pandas as pd

    df = pd.DataFrame.from_records(records)
    out_path = out_dir / "Z16dim.parquet"
    logger.info(f"Writing 16-dim embeddings to {out_path}")
    df.to_parquet(out_path, index=False)


def main() -> None:
    args = parse_args()
    cfg = parse_config(args.config)
    out_dir = ensure_output_dir(cfg)

    cfg.setdefault("model", {})
    cfg["model"]["d_model"] = 16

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

    save_embeddings_16dim(model, prepared, out_dir)


if __name__ == "__main__":
    main()
