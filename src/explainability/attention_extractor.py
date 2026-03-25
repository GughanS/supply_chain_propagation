"""
src/explainability/attention_extractor.py
──────────────────────────────────────────
Extract and process attention weights from a trained GAT model.

The GATConv layer in PyTorch Geometric returns edge-level attention
coefficients (alpha) when ``return_attention_weights=True`` is passed.

This module:
  1. Runs a forward pass with attention capture enabled
  2. Aggregates multi-head attention into a single scalar per edge
  3. Returns structured AttentionOutput for downstream use (API, dashboard)
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
from torch_geometric.data import Data

from src.models.gat_model import GATRiskModel
from src.utils.logger import get_logger

log = get_logger(__name__)


@dataclass
class AttentionOutput:
    """
    Structured output of attention weight extraction.

    Attributes
    ----------
    node_ids : List
        Node identifiers (from data.node_ids if available).
    risk_scores : np.ndarray
        Per-node risk probability (N,).
    edge_src : np.ndarray
        Source node indices for each edge (E,).
    edge_dst : np.ndarray
        Destination node indices for each edge (E,).
    edge_attention : np.ndarray
        Aggregated attention weight per edge (E,), mean across heads and layers.
    per_layer_attention : List[np.ndarray]
        Raw per-layer attention, each shape (E_l, num_heads).
    """
    node_ids: List
    risk_scores: np.ndarray
    edge_src: np.ndarray
    edge_dst: np.ndarray
    edge_attention: np.ndarray
    per_layer_attention: List[np.ndarray] = field(default_factory=list)


class AttentionExtractor:
    """
    Extracts attention weights from a trained GATRiskModel.

    Parameters
    ----------
    model : GATRiskModel
        A trained GAT model.
    device : torch.device
    """

    def __init__(self, model: GATRiskModel, device: torch.device) -> None:
        self.model = model
        self.device = device
        self.model.eval()

    def extract(self, data: Data) -> AttentionOutput:
        """
        Run a forward pass and capture per-layer attention weights.

        Parameters
        ----------
        data : Data
            PyG graph data with x and edge_index.

        Returns
        -------
        AttentionOutput
            Structured attention and risk score data.
        """
        data = data.to(self.device)

        with torch.no_grad():
            logits, attention_list = self.model.forward(data, return_attention=True)
            risk_scores = torch.sigmoid(logits).squeeze(-1).cpu().numpy()

        # ── Aggregate attention weights ────────────────────────────────────────
        # Each entry in attention_list: (edge_index, alpha)
        # alpha shape: (E, num_heads)
        per_layer = []
        all_alphas = []

        # Use the last layer's edge_index as reference (most refined)
        ref_ei, ref_alpha = attention_list[-1]
        ref_src = ref_ei[0].cpu().numpy()
        ref_dst = ref_ei[1].cpu().numpy()

        for ei, alpha in attention_list:
            alpha_mean = alpha.cpu().numpy().mean(axis=-1)  # (E,) mean over heads
            per_layer.append(alpha.cpu().numpy())
            all_alphas.append(alpha_mean)

        # Final edge attention: mean across all layers
        # Layers may have different E (due to edge dropout in GATConv)
        # Use last layer as canonical
        edge_attention = all_alphas[-1]

        node_ids = getattr(data, "node_ids", list(range(data.num_nodes)))

        output = AttentionOutput(
            node_ids=node_ids,
            risk_scores=risk_scores,
            edge_src=ref_src,
            edge_dst=ref_dst,
            edge_attention=edge_attention,
            per_layer_attention=per_layer,
        )
        log.debug(
            f"AttentionExtractor: {data.num_nodes} nodes, "
            f"{len(ref_src)} edges, {len(attention_list)} layers"
        )
        return output
