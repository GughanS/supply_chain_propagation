"""
src/models/lstm_baseline.py
───────────────────────────
LSTM baseline model for temporal supply chain risk prediction.

Approach:
  - Treats each node as an independent time series (no graph structure)
  - Input: (N, T, F) — N nodes, T timesteps, F features per timestep
  - Output: (N, 1) — risk logit per node at the final timestep

This baseline measures how much graph structure contributes over
pure temporal sequence modelling.
"""

from __future__ import annotations

from typing import List

import numpy as np
import torch
import torch.nn as nn
from torch_geometric.data import Data

from src.utils.logger import get_logger

log = get_logger(__name__)


class LSTMRiskBaseline(nn.Module):
    """
    Bidirectional LSTM baseline for node-level risk prediction.

    Parameters
    ----------
    in_channels : int
        Node feature dimension at each timestep.
    hidden_dim : int
        LSTM hidden state dimension.
    num_layers : int
        Number of stacked LSTM layers.
    dropout : float
        Dropout between LSTM layers.
    """

    def __init__(
        self,
        in_channels: int,
        hidden_dim: int = 128,
        num_layers: int = 2,
        dropout: float = 0.3,
    ) -> None:
        super().__init__()
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers

        self.lstm = nn.LSTM(
            input_size=in_channels,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            dropout=dropout if num_layers > 1 else 0.0,
            batch_first=True,
            bidirectional=True,
        )

        # After bidirectional LSTM, output dim = hidden_dim * 2
        self.classifier = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.ELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
        )

        self._init_weights()
        log.info(
            f"LSTMRiskBaseline: hidden={hidden_dim}, layers={num_layers}, "
            f"bidirectional=True, params={self._count_params():,}"
        )

    def forward(self, x_seq: torch.Tensor) -> torch.Tensor:
        """
        Parameters
        ----------
        x_seq : torch.Tensor
            Shape (N, T, F) — node feature sequences.

        Returns
        -------
        torch.Tensor
            Shape (N, 1) — risk logits.
        """
        lstm_out, _ = self.lstm(x_seq)      # (N, T, hidden*2)
        final = lstm_out[:, -1, :]          # (N, hidden*2) - last step
        return self.classifier(final)       # (N, 1)

    def forward_from_sequence(self, sequence: List[Data]) -> torch.Tensor:
        """
        Convenience wrapper: build (N, T, F) tensor from a List[Data] sequence.

        Parameters
        ----------
        sequence : List[Data]
            T PyG Data objects (only .x used — no graph structure).

        Returns
        -------
        torch.Tensor
            Shape (N, 1) — risk logits.
        """
        # Stack features: each data.x has shape (N, F)
        x_list = [snap.x for snap in sequence]   # List of (N, F)
        x_seq = torch.stack(x_list, dim=1)        # (N, T, F)
        return self.forward(x_seq)

    def predict_proba(self, sequence: List[Data]) -> torch.Tensor:
        """Return probabilities in [0, 1]."""
        self.eval()
        with torch.no_grad():
            logits = self.forward_from_sequence(sequence)
            return torch.sigmoid(logits).squeeze(-1)

    def _init_weights(self) -> None:
        for name, param in self.lstm.named_parameters():
            if "weight_ih" in name:
                nn.init.xavier_uniform_(param)
            elif "weight_hh" in name:
                nn.init.orthogonal_(param)
            elif "bias" in name:
                nn.init.zeros_(param)
        for m in self.classifier.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def _count_params(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
