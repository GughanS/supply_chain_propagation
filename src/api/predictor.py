"""
src/api/predictor.py
────────────────────
Inference engine for the FastAPI backend.

Responsibilities:
  1. Reconstruct a PyG Data object from an API GraphInput request
  2. Load requested model from checkpoint
  3. Run forward pass + extract attention (for GAT)
  4. Compute business impact
  5. Return structured prediction results

The RiskPredictor is instantiated once at API startup (via lifespan)
and shared across all requests for efficiency.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import networkx as nx
import numpy as np
import torch
from omegaconf import DictConfig

from src.api.schemas import (
    BusinessImpactResult,
    EdgeInput,
    ExplainResponse,
    GraphInput,
    NeighborInfluence,
    NodeExplainResult,
    NodeInput,
    NodeRiskResult,
    PredictionResponse,
    PredictionSummary,
)
from src.business.business_impact import BusinessImpactCalculator
from src.data.supply_chain_graph import SupplyChainGraphBuilder, TRANSPORT_MODE_IDX
from src.explainability.attention_extractor import AttentionExtractor
from src.explainability.influence_scores import InfluenceScorer
from src.models.gat_model import GATRiskModel
from src.models.model_registry import get_device, get_model
from src.utils.io_utils import load_checkpoint
from src.utils.logger import get_logger

from torch_geometric.data import Data

log = get_logger(__name__)


class RiskPredictor:
    """
    Inference engine that manages model loading and prediction.

    Parameters
    ----------
    cfg : DictConfig
        Full project config.
    """

    def __init__(self, cfg: DictConfig) -> None:
        self.cfg = cfg
        self.device = get_device()
        self.ckpt_dir = Path(cfg.paths.checkpoints)
        self.impact_calc = BusinessImpactCalculator(cfg)
        self.influence_scorer = InfluenceScorer(top_k=cfg.api.top_k_neighbors)

        # Cache for loaded models
        self._model_cache: Dict[str, Any] = {}
        self._loaded = False

        # Determine feature dims (+ 1 for appended risk; matches training)
        self.node_feat_dim = cfg.graph.node_feature_dim + 1  # 8 + 1 = 9
        self.edge_feat_dim = cfg.graph.edge_feature_dim       # 4

    # ─── Public API ───────────────────────────────────────────────────────────

    def preload(self, model_name: str = "gat") -> None:
        """Pre-load a model at startup to avoid cold-start latency."""
        self._get_model(model_name)
        self._loaded = True
        log.info(f"RiskPredictor pre-loaded: {model_name}")

    @property
    def is_loaded(self) -> bool:
        return self._loaded

    def predict(self, graph_input: GraphInput) -> PredictionResponse:
        """
        Run risk prediction on a graph from an API request.

        Parameters
        ----------
        graph_input : GraphInput
            Validated API request containing nodes and edges.

        Returns
        -------
        PredictionResponse
        """
        model_name = graph_input.model_name
        data, node_ids, node_types = self._build_pyg(graph_input)
        data = data.to(self.device)

        model = self._get_model(model_name)
        model.eval()

        with torch.no_grad():
            if model_name == "gat":
                logits, _ = model.forward(data)
            else:
                # LSTM and TemporalGNN need sequences; use single snapshot
                logits, _ = model.forward(data)
            risk_scores = torch.sigmoid(logits).squeeze(-1).cpu().numpy()

        # Business impact
        impact_result = self.impact_calc.compute_portfolio_impact(node_ids, risk_scores)

        # Build node results
        node_results = []
        for i, (nid, ntype) in enumerate(zip(node_ids, node_types)):
            node_impact = impact_result["nodes"][i]
            node_results.append(
                NodeRiskResult(
                    node_id=nid,
                    node_type=ntype,
                    risk_score=round(float(risk_scores[i]), 4),
                    business_impact=BusinessImpactResult(
                        severity=node_impact["severity"],
                        estimated_delay_hours=node_impact["estimated_delay_hours"],
                        estimated_cost_usd=node_impact["estimated_cost_usd"],
                        sla_degradation_pct=node_impact["sla_degradation_pct"],
                    ),
                )
            )

        s = impact_result["summary"]
        return PredictionResponse(
            model_used=model_name,
            nodes=node_results,
            summary=PredictionSummary(
                total_nodes=len(node_ids),
                nodes_at_risk=s["total_nodes_at_risk"],
                critical_nodes=s["critical_nodes"],
                total_cost_usd=s["total_cost_usd"],
                max_delay_hours=s["max_delay_hours"],
                mean_sla_degradation_pct=s["mean_sla_degradation_pct"],
            ),
        )

    def explain(self, graph_input: GraphInput) -> ExplainResponse:
        """
        Extract attention weights and influence scores (GAT only).

        Returns
        -------
        ExplainResponse
        """
        data, node_ids, _ = self._build_pyg(graph_input)
        data = data.to(self.device)

        gat_model = self._get_model("gat")
        extractor = AttentionExtractor(gat_model, self.device)
        attn_output = extractor.extract(data)

        influence_map = self.influence_scorer.compute(attn_output)
        global_top = self.influence_scorer.get_global_rankings(influence_map, top_n=5)

        node_results = [
            NodeExplainResult(
                node_id=str(nid),
                risk_score=influence_map[str(nid)]["risk_score"],
                top_neighbors=[
                    NeighborInfluence(**nb)
                    for nb in influence_map[str(nid)]["top_neighbors"]
                ],
            )
            for nid in node_ids
        ]

        return ExplainResponse(
            model_used="gat",
            nodes=node_results,
            global_top_nodes=global_top,
        )

    # ─── Internal helpers ─────────────────────────────────────────────────────

    def _get_model(self, name: str) -> GATRiskModel:
        """Load and cache a model from checkpoint."""
        if name in self._model_cache:
            return self._model_cache[name]

        ckpt = self.ckpt_dir / f"{name}_best.pt"
        model = get_model(
            name, self.cfg,
            in_channels=self.node_feat_dim,
            edge_dim=self.edge_feat_dim,
        ).to(self.device)

        if ckpt.exists():
            load_checkpoint(model, ckpt, device=self.device)
            log.info(f"Model '{name}' loaded from {ckpt}")
        else:
            log.warning(
                f"Checkpoint not found for '{name}' at {ckpt}. "
                "Using random weights — train the model first."
            )

        model.eval()
        self._model_cache[name] = model
        return model

    def _build_pyg(
        self, graph_input: GraphInput
    ) -> Tuple[Data, List[str], List[str]]:
        """Convert API GraphInput into a PyG Data object."""
        nodes = graph_input.nodes
        edges = graph_input.edges

        node_id_to_idx = {n.node_id: i for i, n in enumerate(nodes)}
        node_ids = [n.node_id for n in nodes]
        node_types = [n.node_type for n in nodes]

        # Node features (same as SupplyChainGraphBuilder._node_to_feature)
        x_rows = []
        for n in nodes:
            feat = [
                n.capacity / 5000.0,
                n.reliability,
                n.lead_time_days / 21.0,
                n.geo_risk,
                float(n.node_type == "supplier"),
                float(n.node_type == "warehouse"),
                float(n.node_type == "customer"),
                n.utilisation,
                0.0,  # appended risk (unknown at inference → 0)
            ]
            x_rows.append(feat)
        x = torch.tensor(x_rows, dtype=torch.float)

        # Edge index and features
        src_list, dst_list, ea_list = [], [], []
        for e in edges:
            si = node_id_to_idx.get(e.src_id)
            di = node_id_to_idx.get(e.dst_id)
            if si is None or di is None:
                continue
            src_list.append(si)
            dst_list.append(di)
            ea_list.append([
                e.weight,
                float(e.transport_mode == "sea"),
                e.lead_time_days / 15.0,
                e.reliability,
            ])

        edge_index = torch.tensor([src_list, dst_list], dtype=torch.long)
        edge_attr = torch.tensor(ea_list, dtype=torch.float) if ea_list else None

        data = Data(x=x, edge_index=edge_index, edge_attr=edge_attr)
        data.node_ids = node_ids
        data.node_types = node_types
        return data, node_ids, node_types
