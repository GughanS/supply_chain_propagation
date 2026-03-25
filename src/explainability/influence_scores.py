"""
src/explainability/influence_scores.py
───────────────────────────────────────
Compute per-node influence scores and identify top-k contributing neighbours.

Influence score of node u on node v:
  influence(u → v) = attention_weight(u, v) * risk_score(u)

For each target node v, rank its in-neighbours by influence score → shows
which upstream nodes are most responsible for v's predicted risk.

Output format (serialisable dict):
  {
    "node_0": {
      "risk_score": 0.83,
      "top_neighbors": [
        {"node_id": "node_3", "influence": 0.72, "attention": 0.18, "neighbor_risk": 0.91},
        ...
      ]
    },
    ...
  }
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

import numpy as np

from src.explainability.attention_extractor import AttentionOutput
from src.utils.logger import get_logger

log = get_logger(__name__)


class InfluenceScorer:
    """
    Computes node-level influence scores from extracted attention weights.

    Parameters
    ----------
    top_k : int
        Number of top neighbours to return per node.
    """

    def __init__(self, top_k: int = 5) -> None:
        self.top_k = top_k

    def compute(self, attn_output: AttentionOutput) -> Dict[str, Any]:
        """
        Compute influence scores for all nodes.

        Parameters
        ----------
        attn_output : AttentionOutput
            Output from AttentionExtractor.extract().

        Returns
        -------
        Dict[str, Any]
            Node-keyed dict with risk_score and top contributing neighbours.
        """
        N = len(attn_output.node_ids)
        risk_scores = attn_output.risk_scores             # (N,)
        edge_src = attn_output.edge_src                   # (E,)
        edge_dst = attn_output.edge_dst                   # (E,)
        edge_attn = attn_output.edge_attention             # (E,)
        node_ids = attn_output.node_ids

        # Compute per-edge influence: attention * source risk
        influence = edge_attn * risk_scores[edge_src]     # (E,)

        # Index edges by destination node
        dst_to_edges: Dict[int, List[int]] = {i: [] for i in range(N)}
        for e_idx, dst in enumerate(edge_dst):
            dst_to_edges[dst].append(e_idx)

        result: Dict[str, Any] = {}
        for node_idx in range(N):
            node_key = str(node_ids[node_idx])
            risk = float(risk_scores[node_idx])

            incoming_edges = dst_to_edges.get(node_idx, [])
            if not incoming_edges:
                top_neighbors = []
            else:
                # Rank by influence score (descending)
                edge_influenses = [(e, influence[e]) for e in incoming_edges]
                edge_influenses.sort(key=lambda x: x[1], reverse=True)
                top_k_edges = edge_influenses[: self.top_k]

                top_neighbors = [
                    {
                        "node_id": str(node_ids[edge_src[e]]),
                        "influence": round(float(influence[e]), 4),
                        "attention": round(float(edge_attn[e]), 4),
                        "neighbor_risk": round(float(risk_scores[edge_src[e]]), 4),
                    }
                    for e, _ in top_k_edges
                ]

            result[node_key] = {
                "risk_score": round(risk, 4),
                "node_index": node_idx,
                "top_neighbors": top_neighbors,
            }

        log.debug(
            f"InfluenceScorer: computed for {N} nodes, "
            f"top_k={self.top_k}"
        )
        return result

    def get_global_rankings(
        self,
        influence_map: Dict[str, Any],
        top_n: int = 10,
    ) -> List[Dict[str, Any]]:
        """
        Return the top-N most influential nodes globally (highest risk_score).

        Parameters
        ----------
        influence_map : Dict[str, Any]
            Output of compute().
        top_n : int
            Number of top nodes to return.

        Returns
        -------
        List[Dict[str, Any]]
            Sorted list of (node_id, risk_score, top_neighbors).
        """
        ranked = sorted(
            influence_map.items(),
            key=lambda kv: kv[1]["risk_score"],
            reverse=True,
        )
        return [
            {"node_id": k, **v}
            for k, v in ranked[:top_n]
        ]
