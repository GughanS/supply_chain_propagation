"""
src/models/temporal_gnn.py
──────────────────────────
Temporal GNN: GRU over GAT embeddings for dynamic risk prediction.

Architecture (per timestep):
  1. GAT encoder extracts node embeddings from the graph at each snapshot
  2. A node-level GRU carries hidden state across T timesteps
  3. Final GRU hidden state → MLP head → per-node risk score

This approach handles time-evolving risk without requiring full
Temporal GNN frameworks (like TGN), making it practical and scalable.

Input shape: sequence of T PyG Data objects, each with x, edge_index
Output shape: (N, 1) risk logits at the final timestep
"""

from __future__ import annotations

from typing import List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.data import Data
from torch_geometric.nn import BatchNorm, GATConv

from src.utils.logger import get_logger

log = get_logger(__name__)


class TemporalGNNRiskModel(nn.Module):
    """
    Temporal GNN = per-step GAT encoder + node-level GRU decoder.

    Parameters
    ----------
    in_channels : int
        Node feature dimension at each timestep.
    gat_hidden_dim : int
        GAT output dimension (per head, concat if num_heads > 1).
    gru_hidden_dim : int
        GRU hidden state dimension.
    num_gat_heads : int
        Attention heads for GAT encoder.
    num_gat_layers : int
        Number of GAT layers per timestep.
    dropout : float
    edge_dim : int, optional
    """

    def __init__(
        self,
        in_channels: int,
        gat_hidden_dim: int = 64,
        gru_hidden_dim: int = 64,
        num_gat_heads: int = 4,
        num_gat_layers: int = 2,
        dropout: float = 0.3,
        edge_dim: Optional[int] = None,
    ) -> None:
        super().__init__()
        self.dropout = dropout
        self.gru_hidden_dim = gru_hidden_dim

        # ── GAT encoder (shared weights across all timesteps) ─────────────────
        gat_layers = []
        gat_norms = []

        gat_layers.append(
            GATConv(in_channels, gat_hidden_dim, heads=num_gat_heads,
                    concat=True, dropout=dropout, edge_dim=edge_dim)
        )
        gat_norms.append(BatchNorm(gat_hidden_dim * num_gat_heads))

        for _ in range(num_gat_layers - 2):
            gat_layers.append(
                GATConv(gat_hidden_dim * num_gat_heads, gat_hidden_dim,
                        heads=num_gat_heads, concat=True,
                        dropout=dropout, edge_dim=edge_dim)
            )
            gat_norms.append(BatchNorm(gat_hidden_dim * num_gat_heads))

        gat_layers.append(
            GATConv(gat_hidden_dim * num_gat_heads, gat_hidden_dim,
                    heads=1, concat=False, dropout=dropout, edge_dim=edge_dim)
        )
        gat_norms.append(BatchNorm(gat_hidden_dim))

        self.gat_convs = nn.ModuleList(gat_layers)
        self.gat_norms = nn.ModuleList(gat_norms)
        self.gat_out_dim = gat_hidden_dim

        # ── Node-level GRU (applied independently per node across time) ───────
        self.gru = nn.GRU(
            input_size=gat_hidden_dim,
            hidden_size=gru_hidden_dim,
            num_layers=1,
            batch_first=True,
        )

        # ── MLP risk head ─────────────────────────────────────────────────────
        self.classifier = nn.Sequential(
            nn.Linear(gru_hidden_dim, gru_hidden_dim // 2),
            nn.ELU(),
            nn.Dropout(dropout),
            nn.Linear(gru_hidden_dim // 2, 1),
        )

        self._init_weights()
        log.info(
            f"TemporalGNNRiskModel: "
            f"GAT_layers={num_gat_layers}, heads={num_gat_heads}, "
            f"GAT_out={gat_hidden_dim}, GRU_hidden={gru_hidden_dim}, "
            f"params={self._count_params():,}"
        )

    def _encode_snapshot(self, data: Data) -> torch.Tensor:
        """
        Run GAT encoder on a single timestep snapshot.

        Returns
        -------
        torch.Tensor
            Node embeddings of shape (N, gat_hidden_dim).
        """
        x = data.x
        edge_index = data.edge_index
        edge_attr = getattr(data, "edge_attr", None)

        for conv, norm in zip(self.gat_convs, self.gat_norms):
            kwargs = {}
            if edge_attr is not None:
                kwargs["edge_attr"] = edge_attr
            x = conv(x, edge_index, **kwargs)
            x = norm(x)
            x = F.elu(x)
            x = F.dropout(x, p=self.dropout, training=self.training)

        return x  # (N, gat_hidden_dim)

    def forward(
        self,
        sequence: List[Data],
    ) -> torch.Tensor:
        """
        Forward pass over a temporal sequence.

        Parameters
        ----------
        sequence : List[Data]
            T PyG Data objects (one per timestep).

        Returns
        -------
        torch.Tensor
            Shape (N, 1) — risk logits at the final timestep.
        """
        T = len(sequence)
        N = sequence[0].num_nodes

        # Encode each snapshot: collect node embeddings → (N, T, gat_hidden_dim)
        embeddings = []
        for snap in sequence:
            emb = self._encode_snapshot(snap)   # (N, D)
            embeddings.append(emb.unsqueeze(1)) # (N, 1, D)

        node_seq = torch.cat(embeddings, dim=1)  # (N, T, D)

        # GRU over time for each node independently
        # GRU expects (batch, seq_len, input_size) → batch=N
        gru_out, _ = self.gru(node_seq)         # (N, T, gru_hidden_dim)
        final_hidden = gru_out[:, -1, :]        # (N, gru_hidden_dim) - last timestep

        logits = self.classifier(final_hidden)   # (N, 1)
        return logits

    def predict_proba(self, sequence: List[Data]) -> torch.Tensor:
        """Return per-node risk probability in [0, 1] for a sequence."""
        self.eval()
        with torch.no_grad():
            logits = self.forward(sequence)
            return torch.sigmoid(logits).squeeze(-1)

    def _init_weights(self) -> None:
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.GRU):
                for name, param in m.named_parameters():
                    if "weight" in name:
                        nn.init.orthogonal_(param)
                    elif "bias" in name:
                        nn.init.zeros_(param)

    def _count_params(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
