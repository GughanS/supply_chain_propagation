"""
src/data/temporal_graph.py
──────────────────────────
Temporal supply chain graph: builds T graph snapshots from a simulation run.

Each snapshot is a PyG Data object whose node features include both
the current static attributes and the evolving temporal signals
(risk score propagated so far, delay accumulation, etc.).

The TemporalGraphBuilder receives a list of per-step risk score arrays
(one float per node, one array per timestep) from the propagation engine
and packages them into a proper sequence of Data objects.
"""

from __future__ import annotations

from typing import List, Optional

import torch
import numpy as np
from torch_geometric.data import Data

from src.utils.logger import get_logger

log = get_logger(__name__)


class TemporalGraphBuilder:
    """
    Wraps static PyG graph data + per-timestep risk arrays into a
    sequence of graph snapshots.

    Parameters
    ----------
    base_data : Data
        Static PyG graph (node features + edge_index + edge_attr).
    risk_snapshots : List[np.ndarray]
        List of length T, each shape (N,), representing per-node risk scores
        at each timestep produced by the propagation engine.
    binary_threshold : float
        Risk score cutoff for binary labels (y=1 if risk > threshold).
    """

    def __init__(
        self,
        base_data: Data,
        risk_snapshots: List[np.ndarray],
        binary_threshold: float = 0.5,
    ) -> None:
        self.base_data = base_data
        self.risk_snapshots = risk_snapshots
        self.binary_threshold = binary_threshold
        self.T = len(risk_snapshots)
        self.N = base_data.num_nodes

    def build_sequence(self) -> List[Data]:
        """
        Construct a list of T Data objects, one per timestep.

        Each Data object has:
          - ``x``          : (N, F+1) — base features + current risk appended
          - ``edge_index`` : same for all t
          - ``edge_attr``  : same for all t
          - ``y``          : (N,) binary labels at this timestep
          - ``risk_score`` : (N,) raw continuous risk at this timestep
          - ``t``          : int, timestep index
        """
        snapshots: List[Data] = []

        for t, risk_arr in enumerate(self.risk_snapshots):
            risk_tensor = torch.tensor(risk_arr, dtype=torch.float).unsqueeze(1)  # (N,1)

            # Append current risk as an additional node feature
            x_augmented = torch.cat([self.base_data.x, risk_tensor], dim=1)  # (N, F+1)

            y = (risk_tensor.squeeze(1) >= self.binary_threshold).float()  # (N,)

            snapshot = Data(
                x=x_augmented,
                edge_index=self.base_data.edge_index.clone(),
                edge_attr=self.base_data.edge_attr.clone() if self.base_data.edge_attr is not None else None,
                y=y,
                risk_score=risk_tensor.squeeze(1),
                t=t,
                num_nodes=self.N,
            )
            if hasattr(self.base_data, "node_ids"):
                snapshot.node_ids = self.base_data.node_ids
            if hasattr(self.base_data, "node_types"):
                snapshot.node_types = self.base_data.node_types

            snapshots.append(snapshot)

        log.debug(
            f"TemporalGraphBuilder: built {self.T} snapshots "
            f"| nodes={self.N} | x_dim={snapshots[0].x.shape[1]}"
        )
        return snapshots
