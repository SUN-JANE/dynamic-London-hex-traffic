from __future__ import annotations

try:
    import torch
    import torch.nn.functional as F
except ImportError as exc:  # pragma: no cover
    raise SystemExit("PyTorch is required for loss computations") from exc


def temporal_contrastive_loss(z: torch.Tensor) -> torch.Tensor:
    """Penalise differences between successive hours for the same hex."""

    if z.size(1) < 2:
        return torch.tensor(0.0, device=z.device)
    diff = z[:, 1:, :] - z[:, :-1, :]
    return torch.mean(diff.pow(2))


def spatial_contrastive_loss(z: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
    """Penalise differences between neighbouring hexes at the same hour."""

    if edge_index.numel() == 0:
        return torch.tensor(0.0, device=z.device)
    src, dst = edge_index
    neighbour_diff = z[src] - z[dst]
    return torch.mean(neighbour_diff.pow(2))


def masked_reconstruction_loss(pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Reconstruct masked hours. Mask can be (B, T) or (B, T, 1)."""

    if mask.dim() == 2:
        mask = mask.unsqueeze(-1)
    masked_diff = (pred - target) * mask
    denom = mask.sum()
    if denom == 0:
        return torch.tensor(0.0, device=pred.device)
    return torch.sum(masked_diff.pow(2)) / denom


def modality_alignment_loss(temporal_embedding: torch.Tensor, poi_embedding: torch.Tensor) -> torch.Tensor:
    """Align temporal summary with static POI representation using Huber loss."""

    return F.smooth_l1_loss(temporal_embedding, poi_embedding)

