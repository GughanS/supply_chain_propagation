"""
src/data/supply_chain_graph.py
──────────────────────────────
Synthetic supply chain graph builder.

Graph topology
--------------
Nodes are typed as one of:
  - supplier   : raw material / component providers (upstream)
  - warehouse  : intermediate storage / distribution hubs
  - customer   : end consumers / retail outlets (downstream)

Edges are directed (material flow direction) with attributes:
  - weight            : dependency strength (0–1)
  - transport_mode    : road / rail / sea / air
  - lead_time_days    : expected transit time
  - reliability       : historical on-time rate (0–1)

The builder also converts the NetworkX DiGraph into a
``torch_geometric.data.Data`` object ready for GNN training.
"""

from __future__ import annotations

import random
from typing import Dict, List, Optional, Tuple

import networkx as nx
import numpy as np
import torch
from omegaconf import DictConfig
from torch_geometric.data import Data
from torch_geometric.utils import from_networkx

from src.utils.logger import get_logger

log = get_logger(__name__)

# ─── Constants ────────────────────────────────────────────────────────────────
NODE_TYPES = ["supplier", "warehouse", "customer"]
TRANSPORT_MODES = ["road", "rail", "sea", "air"]
TRANSPORT_MODE_IDX = {m: i for i, m in enumerate(TRANSPORT_MODES)}


class SupplyChainGraphBuilder:
    """
    Builds a directed, weighted multi-tier supply chain graph.

    The graph is seeded for reproducibility and parameterised
    entirely through the OmegaConf config object.

    Parameters
    ----------
    cfg : DictConfig
        Full project config (uses ``cfg.graph`` and ``cfg.project.seed``).
    """

    def __init__(self, cfg: DictConfig) -> None:
        self.cfg = cfg
        self.g_cfg = cfg.graph
        self.seed = cfg.project.seed
        random.seed(self.seed)
        np.random.seed(self.seed)

    # ─── Public API ───────────────────────────────────────────────────────────

    def build(self) -> nx.DiGraph:
        """
        Construct the supply chain graph.

        Returns
        -------
        nx.DiGraph
            Annotated directed graph with node and edge attributes.
        """
        G = nx.DiGraph()
        node_map = self._add_nodes(G)
        self._add_edges(G, node_map)
        log.info(
            f"Supply chain graph built: "
            f"nodes={G.number_of_nodes()}  edges={G.number_of_edges()}"
        )
        return G

    def to_pyg(self, G: nx.DiGraph) -> Data:
        """
        Convert a NetworkX supply chain DiGraph to a PyG Data object.

        Node feature vector (dim=8):
            [0] capacity_norm
            [1] reliability
            [2] lead_time_norm
            [3] geo_risk
            [4] is_supplier
            [5] is_warehouse
            [6] is_customer
            [7] utilisation

        Edge feature vector (dim=4):
            [0] weight
            [1] transport_mode_onehot_sea  (simplification: sea=1, else=0)
            [2] lead_time_norm
            [3] reliability
        """
        nodes = list(G.nodes(data=True))
        edges = list(G.edges(data=True))

        node_id_to_idx = {nid: i for i, (nid, _) in enumerate(nodes)}

        x = torch.zeros((len(nodes), self.g_cfg.node_feature_dim), dtype=torch.float)
        for i, (nid, attr) in enumerate(nodes):
            x[i] = self._node_to_feature(attr)

        edge_index = torch.zeros((2, len(edges)), dtype=torch.long)
        edge_attr = torch.zeros((len(edges), self.g_cfg.edge_feature_dim), dtype=torch.float)
        for j, (src, dst, eattr) in enumerate(edges):
            edge_index[0, j] = node_id_to_idx[src]
            edge_index[1, j] = node_id_to_idx[dst]
            edge_attr[j] = self._edge_to_feature(eattr)

        data = Data(x=x, edge_index=edge_index, edge_attr=edge_attr)
        data.node_ids = [str(nid) for nid, _ in nodes]
        data.node_types = [attr.get("type", "unknown") for _, attr in nodes]
        log.debug(f"PyG Data: x={x.shape}, edge_index={edge_index.shape}, edge_attr={edge_attr.shape}")
        return data

    # ─── Internal helpers ─────────────────────────────────────────────────────

    def _add_nodes(self, G: nx.DiGraph) -> Dict[str, List[int]]:
        """Add typed nodes and return a mapping from type → list of node IDs."""
        counts = {
            "supplier": self.g_cfg.num_suppliers,
            "warehouse": self.g_cfg.num_warehouses,
            "customer": self.g_cfg.num_customers,
        }
        node_map: Dict[str, List[int]] = {t: [] for t in counts}
        node_id = 0
        for ntype, count in counts.items():
            for _ in range(count):
                attr = self._sample_node_attrs(ntype)
                G.add_node(node_id, **attr)
                node_map[ntype].append(node_id)
                node_id += 1
        return node_map

    @staticmethod
    def _sample_node_attrs(ntype: str) -> Dict:
        """Sample realistic node attributes based on node type."""
        base: Dict = {"type": ntype}
        if ntype == "supplier":
            base.update({
                "capacity": np.random.uniform(100, 1000),
                "reliability": np.random.beta(8, 2),      # mostly reliable
                "lead_time_days": np.random.randint(3, 21),
                "geo_risk": np.random.beta(2, 5),
                "utilisation": np.random.uniform(0.4, 0.95),
            })
        elif ntype == "warehouse":
            base.update({
                "capacity": np.random.uniform(500, 5000),
                "reliability": np.random.beta(9, 1),
                "lead_time_days": np.random.randint(1, 5),
                "geo_risk": np.random.beta(1, 8),
                "utilisation": np.random.uniform(0.3, 0.85),
            })
        else:  # customer
            base.update({
                "capacity": np.random.uniform(50, 500),
                "reliability": np.random.beta(7, 2),
                "lead_time_days": np.random.randint(1, 3),
                "geo_risk": np.random.beta(1, 5),
                "utilisation": np.random.uniform(0.2, 0.70),
            })
        return base

    def _add_edges(
        self,
        G: nx.DiGraph,
        node_map: Dict[str, List[int]],
    ) -> None:
        """
        Wire edges following supply chain flow:
          suppliers  → warehouses
          warehouses → customers
          warehouses → warehouses (hub-to-hub)
        """
        p = self.g_cfg.edge_density

        # Tier 1: supplier → warehouse
        for s in node_map["supplier"]:
            for w in node_map["warehouse"]:
                if random.random() < p:
                    G.add_edge(s, w, **self._sample_edge_attrs())

        # Tier 2: warehouse → customer
        for w in node_map["warehouse"]:
            for c in node_map["customer"]:
                if random.random() < p:
                    G.add_edge(w, c, **self._sample_edge_attrs())

        # Intra-tier: warehouse ↔ warehouse hub links (sparse)
        wh = node_map["warehouse"]
        for i, w1 in enumerate(wh):
            for w2 in wh[i + 1:]:
                if random.random() < p * 0.4:
                    G.add_edge(w1, w2, **self._sample_edge_attrs())

    @staticmethod
    def _sample_edge_attrs() -> Dict:
        """Sample realistic edge/route attributes."""
        mode = random.choice(TRANSPORT_MODES)
        return {
            "weight": np.random.uniform(0.1, 1.0),
            "transport_mode": mode,
            "transport_mode_idx": TRANSPORT_MODE_IDX[mode],
            "lead_time_days": np.random.randint(1, 15),
            "reliability": np.random.beta(7, 2),
        }

    @staticmethod
    def _node_to_feature(attr: Dict) -> torch.Tensor:
        """Convert node attribute dict to a normalised float feature vector."""
        ntype = attr.get("type", "supplier")
        feat = torch.tensor([
            attr.get("capacity", 500.0) / 5000.0,           # [0] capacity_norm
            attr.get("reliability", 0.8),                    # [1] reliability
            attr.get("lead_time_days", 5) / 21.0,            # [2] lead_time_norm
            attr.get("geo_risk", 0.1),                       # [3] geo_risk
            float(ntype == "supplier"),                      # [4] is_supplier
            float(ntype == "warehouse"),                     # [5] is_warehouse
            float(ntype == "customer"),                      # [6] is_customer
            attr.get("utilisation", 0.6),                    # [7] utilisation
        ], dtype=torch.float)
        return feat

    @staticmethod
    def _edge_to_feature(attr: Dict) -> torch.Tensor:
        """Convert edge attribute dict to a float feature vector."""
        feat = torch.tensor([
            attr.get("weight", 0.5),                         # [0] dependency weight
            float(attr.get("transport_mode", "road") == "sea"),  # [1] is_sea
            attr.get("lead_time_days", 5) / 15.0,            # [2] lead_time_norm
            attr.get("reliability", 0.8),                    # [3] route reliability
        ], dtype=torch.float)
        return feat
