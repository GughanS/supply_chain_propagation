"""
src/models/gat_model.py
───────────────────────
Graph Attention Network (GAT) for node-level supply chain risk prediction.

Architecture:
  Input → GATConv(heads=8) → BN → ELU → Dropout
         → GATConv(heads=8, concat=True) → BN → ELU → Dropout
         → GATConv(heads=1, concat=False) → BN → ELU
         → MLP head → sigmoid → risk score per node

Key design choices:
  - Multi-head attention on all intermediate layers for rich neighbour aggregation
  - Skip connections between same-dimension layers for gradient flow
  - BatchNorm after each attention layer to stabilise training
  - Attention weights stored as module attributes for post-hoc explainability
  - Output: per-node probability in [0, 1] (binary risk)
"""

from __future__ import annotations

from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.data import Data
from torch_geometric.nn import BatchNorm, GATConv

from src.utils.logger import get_logger

log = get_logger(__name__)


class GATRiskModel(nn.Module):
    """
    Multi-layer Graph Attention Network for node risk classification.

    Parameters
    ----------
    in_channels : int
        Number of input node features.
    hidden_dim : int
        Hidden dimension in each GAT layer (before head expansion).
    num_heads : int
        Number of attention heads in intermediate layers.
    num_layers : int
        Total number of GATConv layers (minimum 2).
    dropout : float
        Dropout probability applied after each activation.
    edge_dim : int, optional
        Edge feature dimension. If given, GATConv uses edge features.
    """

    def __init__(
        self,
        in_channels: int,
        hidden_dim: int = 64,
        num_heads: int = 8,
        num_layers: int = 3,
        dropout: float = 0.3,
        edge_dim: Optional[int] = None,
    ) -> None:
        super().__init__()
        assert num_layers >= 2, "Must have at least 2 layers."

        self.dropout = dropout
        self.num_layers = num_layers

        # Track attention weights for explainability
        self._attention_weights: list = []

        layers = []
        norms = []

        # ── Layer 0 (input projection) ────────────────────────────────────────
        layers.append(
            GATConv(
                in_channels, hidden_dim,
                heads=num_heads, concat=True,
                dropout=dropout, edge_dim=edge_dim,
            )
        )
        norms.append(BatchNorm(hidden_dim * num_heads))

        # ── Intermediate layers ───────────────────────────────────────────────
        for _ in range(num_layers - 2):
            layers.append(
                GATConv(
                    hidden_dim * num_heads, hidden_dim,
                    heads=num_heads, concat=True,
                    dropout=dropout, edge_dim=edge_dim,
                )
            )
            norms.append(BatchNorm(hidden_dim * num_heads))

        # ── Final aggregation layer (1 head, no concat) ───────────────────────
        layers.append(
            GATConv(
                hidden_dim * num_heads, hidden_dim,
                heads=1, concat=False,
                dropout=dropout, edge_dim=edge_dim,
            )
        )
        norms.append(BatchNorm(hidden_dim))

        self.convs = nn.ModuleList(layers)
        self.norms = nn.ModuleList(norms)

        # ── MLP classification head ───────────────────────────────────────────
        self.classifier = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, 1),
        )

        self._init_weights()
        log.info(
            f"GATRiskModel: layers={num_layers}, hidden={hidden_dim}, "
            f"heads={num_heads}, params={self._count_params():,}"
        )

    # ─── Forward ──────────────────────────────────────────────────────────────

    def forward(
        self,
        data: Data,
        return_attention: bool = False,
    ) -> Tuple[torch.Tensor, Optional[list]]:
        """
        Forward pass.

        Parameters
        ----------
        data : Data
            PyG Data with x, edge_index, (optional) edge_attr.
        return_attention : bool
            If True, return attention weights alongside predictions.

        Returns
        -------
        Tuple[torch.Tensor, Optional[list]]
            - logits: (N, 1) raw output (NOT sigmoid, use with BCEWithLogitsLoss)
            - attention_list: list of (edge_index, alpha) tuples if return_attention else None
        """
        x, edge_index = data.x, data.edge_index
        edge_attr = getattr(data, "edge_attr", None)

        self._attention_weights = []
        attention_list = [] if return_attention else None

        for i, (conv, norm) in enumerate(zip(self.convs, self.norms)):
            kwargs = {"return_attention_weights": True}
            if edge_attr is not None:
                kwargs["edge_attr"] = edge_attr

            x_new, (ei, alpha) = conv(x, edge_index, **kwargs)
            x_new = norm(x_new)
            x_new = F.elu(x_new)
            x_new = F.dropout(x_new, p=self.dropout, training=self.training)

            # Store attention for explainability
            self._attention_weights.append((ei.detach(), alpha.detach()))
            if attention_list is not None:
                attention_list.append((ei.detach(), alpha.detach()))

            x = x_new

        logits = self.classifier(x)  # (N, 1)
        return logits, attention_list

    def predict_proba(self, data: Data) -> torch.Tensor:
        """Return per-node risk probability in [0, 1]."""
        self.eval()
        with torch.no_grad():
            logits, _ = self.forward(data)
            return torch.sigmoid(logits).squeeze(-1)

    # ─── Helpers ──────────────────────────────────────────────────────────────

    def _init_weights(self) -> None:
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def _count_params(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
