from __future__ import annotations


import torch
from torch import nn
from torch_geometric.nn import GATConv, GCNConv


class SpatialGraphModule(nn.Module):
    def __init__(
        self,
        input_dim: int,
        hidden_dim: int | None = None,
        gnn_type: str = "GCNConv",
        dropout: float = 0.1,
        layers: int = 1,
    ) -> None:
        super().__init__()
        hidden_dim = hidden_dim or input_dim
        layers = max(1, layers)

        conv_cls = self._resolve_conv(gnn_type)
        convs = []
        dims = [input_dim] + [hidden_dim] * layers
        for in_dim, out_dim in zip(dims[:-1], dims[1:]):
            convs.append(conv_cls(in_dim, out_dim))
        self.convs = nn.ModuleList(convs)
        self.activation = nn.ELU()
        self.dropout = nn.Dropout(dropout)

    @staticmethod
    def _resolve_conv(name: str):
        if name == "GCNConv":
            return GCNConv
        if name == "GATConv":
            return GATConv
        raise ValueError(f"Unsupported gnn_type: {name}")

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        h = x
        for conv in self.convs:
            h = conv(h, edge_index)
            h = self.activation(h)
            h = self.dropout(h)
        return h

