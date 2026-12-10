"""
Fusion gate and MLP.

Takes the three modality vectors (graph, attention, auxiliary) and
produces the pre-head ``hidden_size`` representation used by all task heads.
"""

from __future__ import annotations

import torch
import torch.nn as nn
from typing import Literal


def _norm_layer(norm_type: str, dim: int) -> nn.Module:
    if norm_type == "batch":
        return nn.BatchNorm1d(dim)
    return nn.LayerNorm(dim)


class FusionHead(nn.Module):
    """
    Gated multimodal fusion followed by a 3-layer MLP.

    Architecture::

        raw = cat([graph_part, attn_part, aux_part])   # [B, fusion_dim]
        gate = sigmoid(...)       # dense or scalar (see gate_type)
        fused = raw * gate  [+ raw if fusion_residual]
        hidden = MLP(fused)  →  [B, hidden_size]

    MLP intermediate dimensions scale with ``hidden_size``:
        fusion_dim → hidden_size*4 → hidden_size*2 → hidden_size

    Parameters
    ----------
    fusion_dim:
        ``graph_dim + embedding_dim + aux_feature_dim``
    hidden_size:
        Output dimensionality fed to the task head.
    dropout_1, dropout_2:
        Dropout rates applied after the first and second MLP layers.
    norm_type:
        ``"layer"`` (recommended) or ``"batch"`` (original cage.py style).
    fusion_residual:
        When ``True`` the raw pre-gate vector is added back after gating.
    gate_type:
        ``"dense"`` — full ``Linear(fusion_dim, fusion_dim)`` element-wise
        gate (~fusion_dim² params).  Suited for large datasets.
        ``"scalar"`` — one ``Linear(dim, 1)`` per modality (~fusion_dim
        params total).  Suited for small datasets (≤10k molecules).
    graph_dim, attn_dim, aux_dim:
        Per-modality input dimensions.  Required when ``gate_type="scalar"``.
    """

    def __init__(
        self,
        fusion_dim: int,
        hidden_size: int = 512,
        dropout_1: float = 0.3,
        dropout_2: float = 0.2,
        norm_type: Literal["layer", "batch"] = "layer",
        fusion_residual: bool = False,
        gate_type: str = "dense",
        graph_dim: int = 0,
        attn_dim: int = 0,
        aux_dim: int = 0,
    ):
        super().__init__()
        self.fusion_residual = fusion_residual
        self.gate_type = gate_type

        if gate_type == "scalar":
            self.gate_g = nn.Linear(graph_dim, 1)
            self.gate_a = nn.Linear(attn_dim,  1)
            self.gate_x = nn.Linear(aux_dim,   1)
        else:  # "dense"
            self.gate = nn.Linear(fusion_dim, fusion_dim)

        dim_1 = hidden_size * 4
        dim_2 = hidden_size * 2
        self.mlp = nn.Sequential(
            nn.Linear(fusion_dim, dim_1),
            _norm_layer(norm_type, dim_1),
            nn.ReLU(),
            nn.Dropout(dropout_1),
            nn.Linear(dim_1, dim_2),
            _norm_layer(norm_type, dim_2),
            nn.ReLU(),
            nn.Dropout(dropout_2),
            nn.Linear(dim_2, hidden_size),
            _norm_layer(norm_type, hidden_size),
            nn.ReLU(),
        )

    def forward(
        self,
        graph_part: torch.Tensor,   # [B, graph_dim]
        attn_part: torch.Tensor,    # [B, embedding_dim]
        aux_part: torch.Tensor,     # [B, aux_feature_dim]
    ) -> torch.Tensor:
        """Returns ``[B, hidden_size]``."""
        if self.gate_type == "scalar":
            gate_g = torch.sigmoid(self.gate_g(graph_part))  # [B, 1]
            gate_a = torch.sigmoid(self.gate_a(attn_part))   # [B, 1]
            gate_x = torch.sigmoid(self.gate_x(aux_part))    # [B, 1]
            fused = torch.cat(
                [graph_part * gate_g, attn_part * gate_a, aux_part * gate_x], dim=1
            )
        else:  # "dense"
            raw = torch.cat([graph_part, attn_part, aux_part], dim=1)
            gate = torch.sigmoid(self.gate(raw))
            fused = raw * gate
            if self.fusion_residual:
                fused = fused + raw

        fused = torch.nan_to_num(fused, nan=0.0, posinf=1e3, neginf=-1e3)
        return self.mlp(fused)
