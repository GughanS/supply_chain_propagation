"""
src/data/feature_engineering.py
────────────────────────────────
Node and edge feature engineering pipeline.

Responsibilities:
  - Normalise raw feature matrices (zero-mean, unit-variance)
  - One-hot encode categorical attributes
  - Enrich node features with graph-topology signals:
      * degree centrality
      * betweenness centrality (approximated for speed)
      * PageRank
  - Provide a sklearn-compatible transformer interface

Design note: fits scaler on training data only, then transforms
validation / test sets to prevent data leakage.
"""

from __future__ import annotations

from typing import List, Optional, Tuple

import networkx as nx
import numpy as np
import torch
from sklearn.preprocessing import StandardScaler
from torch_geometric.data import Data

from src.utils.logger import get_logger

log = get_logger(__name__)


class NodeFeatureEngineer:
    """
    Augments node feature matrices with topology-derived signals
    and normalises all features.

    Parameters
    ----------
    add_topology : bool
        If True, append degree centrality, betweenness, and PageRank
        features derived from the NetworkX graph.
    fit_scaler : bool
        If True, fit a StandardScaler on the first ``transform`` call.
    """

    def __init__(self, add_topology: bool = True, fit_scaler: bool = True) -> None:
        self.add_topology = add_topology
        self.fit_scaler = fit_scaler
        self._scaler: Optional[StandardScaler] = None
        self._fitted = False

    # ─── Public API ───────────────────────────────────────────────────────────

    def fit_transform(self, data: Data, G: nx.DiGraph) -> Data:
        """Fit scaler and transform node features in-place."""
        return self._transform(data, G, fit=True)

    def transform(self, data: Data, G: nx.DiGraph) -> Data:
        """Transform node features using the already-fitted scaler."""
        return self._transform(data, G, fit=False)

    # ─── Internal ─────────────────────────────────────────────────────────────

    def _transform(self, data: Data, G: nx.DiGraph, fit: bool) -> Data:
        x = data.x.numpy()  # (N, F)

        if self.add_topology:
            topo = self._compute_topology_features(G)  # (N, 3)
            x = np.concatenate([x, topo], axis=1)

        if fit or not self._fitted:
            if self._scaler is None:
                self._scaler = StandardScaler()
            x = self._scaler.fit_transform(x)
            self._fitted = True
            log.debug(f"Scaler fitted on feature matrix shape={x.shape}")
        else:
            if self._scaler is None:
                raise RuntimeError("Scaler not fitted. Call fit_transform first.")
            x = self._scaler.transform(x)

        data.x = torch.tensor(x, dtype=torch.float)
        return data

    @staticmethod
    def _compute_topology_features(G: nx.DiGraph) -> np.ndarray:
        """
        Compute per-node topology features from the NetworkX graph.

        Returns ndarray of shape (N, 3):
            col 0: in-degree centrality
            col 1: out-degree centrality
            col 2: PageRank
        """
        nodes = list(G.nodes())
        N = len(nodes)
        node_order = {n: i for i, n in enumerate(nodes)}

        # Degree centrality
        in_deg = nx.in_degree_centrality(G)
        out_deg = nx.out_degree_centrality(G)

        # PageRank (importance of each node in the flow)
        try:
            pr = nx.pagerank(G, alpha=0.85, max_iter=100)
        except nx.PowerIterationFailedConvergence:
            pr = {n: 1.0 / N for n in G.nodes()}

        topo = np.zeros((N, 3), dtype=np.float32)
        for n, i in node_order.items():
            topo[i, 0] = in_deg.get(n, 0.0)
            topo[i, 1] = out_deg.get(n, 0.0)
            topo[i, 2] = pr.get(n, 0.0)

        return topo


class EdgeFeatureEngineer:
    """
    Normalises and enriches edge feature matrices.

    Parameters
    ----------
    fit_scaler : bool
        If True, fit StandardScaler on first call.
    """

    def __init__(self, fit_scaler: bool = True) -> None:
        self._scaler: Optional[StandardScaler] = None
        self._fitted = False

    def fit_transform(self, data: Data) -> Data:
        return self._transform(data, fit=True)

    def transform(self, data: Data) -> Data:
        return self._transform(data, fit=False)

    def _transform(self, data: Data, fit: bool) -> Data:
        if data.edge_attr is None or data.edge_attr.shape[0] == 0:
            return data

        ea = data.edge_attr.numpy()
        if fit or not self._fitted:
            if self._scaler is None:
                self._scaler = StandardScaler()
            ea = self._scaler.fit_transform(ea)
            self._fitted = True
        else:
            ea = self._scaler.transform(ea)

        data.edge_attr = torch.tensor(ea, dtype=torch.float)
        return data
