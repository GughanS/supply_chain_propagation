"""
src/simulation/propagation_engine.py
─────────────────────────────────────
Multi-step cascade risk propagation engine.

Algorithm
---------
1. Seed nodes from a DisruptionEvent receive initial risk = severity.
2. For each of T propagation steps:
   a. For every edge (u → v):
      new_risk[v] = max(new_risk[v], risk[u] * edge_weight * dampening^step)
   b. Clip all scores to [0, 1].
3. Collect per-step risk arrays → graph snapshots.

Output
------
- List[np.ndarray]  : T arrays of shape (N,) — per-node risk at each step
- List[Data]        : T PyG Data snapshots (built via TemporalGraphBuilder)
"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import networkx as nx
import numpy as np
from omegaconf import DictConfig
from torch_geometric.data import Data

from src.data.supply_chain_graph import SupplyChainGraphBuilder
from src.data.temporal_graph import TemporalGraphBuilder
from src.simulation.disruption_simulator import DisruptionEvent
from src.utils.logger import get_logger

log = get_logger(__name__)


class PropagationEngine:
    """
    Simulates cascading risk propagation through a supply chain graph.

    Parameters
    ----------
    cfg : DictConfig
        Full project config. Uses ``cfg.simulation`` block.
    """

    def __init__(self, cfg: DictConfig) -> None:
        self.cfg = cfg
        self.sim_cfg = cfg.simulation
        self.T: int = int(cfg.graph.temporal_steps)
        self.dampening: float = float(self.sim_cfg.dampening_factor)
        self.threshold: float = float(self.sim_cfg.risk_threshold)

    def run(
        self,
        G: nx.DiGraph,
        events: List[DisruptionEvent],
        base_pyg: Optional[Data] = None,
    ) -> Tuple[List[np.ndarray], List[Data]]:
        """
        Execute T-step cascade propagation for the given disruption events.

        Parameters
        ----------
        G : nx.DiGraph
            Supply chain graph.
        events : List[DisruptionEvent]
            Zero or more disruption events.
        base_pyg : Data, optional
            Pre-built PyG Data for the graph. If None, builds from G.

        Returns
        -------
        Tuple[List[np.ndarray], List[Data]]
            (risk_snapshots, pyg_snapshots)
            risk_snapshots[t] has shape (N,)
            pyg_snapshots[t] is a PyG Data with x, edge_index, y, risk_score
        """
        nodes = list(G.nodes())
        node_to_idx = {n: i for i, n in enumerate(nodes)}
        N = len(nodes)

        # ── Initial risk vector ───────────────────────────────────────────────
        risk = np.zeros(N, dtype=np.float32)
        for evt in events:
            for sn in evt.seed_nodes:
                idx = node_to_idx.get(sn)
                if idx is not None:
                    risk[idx] = max(risk[idx], evt.severity)

        # ── Build edge list with weights ──────────────────────────────────────
        edge_list: List[Tuple[int, int, float]] = []
        for u, v, attr in G.edges(data=True):
            iu, iv = node_to_idx.get(u), node_to_idx.get(v)
            if iu is not None and iv is not None:
                w = float(attr.get("weight", 0.5)) * float(attr.get("reliability", 0.8))
                edge_list.append((iu, iv, w))

        # ── T-step propagation ────────────────────────────────────────────────
        risk_snapshots: List[np.ndarray] = [risk.copy()]

        for step in range(1, self.T):
            new_risk = risk.copy()
            decay = self.dampening ** step

            for u_idx, v_idx, w in edge_list:
                propagated = risk[u_idx] * w * decay
                if propagated > new_risk[v_idx]:
                    new_risk[v_idx] = propagated

            # Add small Gaussian noise (models measurement uncertainty)
            noise = np.random.normal(0, 0.01, N)
            new_risk = np.clip(new_risk + noise, 0.0, 1.0)

            risk = new_risk
            risk_snapshots.append(risk.copy())

        log.info(
            f"Propagation complete: T={len(risk_snapshots)}, "
            f"N={N}, max_risk={max(r.max() for r in risk_snapshots):.4f}, "
            f"events={[e.event_type for e in events]}"
        )

        # ── Build PyG snapshots ───────────────────────────────────────────────
        if base_pyg is None:
            builder = SupplyChainGraphBuilder(self.cfg)
            base_pyg = builder.to_pyg(G)

        temporal_builder = TemporalGraphBuilder(
            base_data=base_pyg,
            risk_snapshots=risk_snapshots,
            binary_threshold=self.threshold,
        )
        pyg_snapshots = temporal_builder.build_sequence()

        return risk_snapshots, pyg_snapshots

    def generate_dataset(
        self,
        G: nx.DiGraph,
        base_pyg: Data,
        simulator,                # DisruptionSimulator instance
        num_scenarios: int,
    ) -> List[List[Data]]:
        """
        Generate a full temporal dataset by running many simulation scenarios.

        Parameters
        ----------
        G : nx.DiGraph
        base_pyg : Data
        simulator : DisruptionSimulator
        num_scenarios : int

        Returns
        -------
        List[List[Data]]
            Each inner list is a sequence of T PyG Data snapshots.
        """
        sequences: List[List[Data]] = []
        for i in range(num_scenarios):
            events = simulator.sample_events(G, num_events=1)
            _, pyg_snapshots = self.run(G, events, base_pyg=base_pyg)
            sequences.append(pyg_snapshots)
            if (i + 1) % 50 == 0:
                log.info(f"  Generated {i + 1}/{num_scenarios} scenarios...")

        log.info(f"Dataset generation complete: {len(sequences)} sequences.")
        return sequences
