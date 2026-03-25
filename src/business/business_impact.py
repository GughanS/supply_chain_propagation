"""
src/business/business_impact.py
────────────────────────────────
Convert per-node risk scores into actionable business impact metrics.

Business Impact Model
─────────────────────
Given a node risk score r ∈ [0, 1]:

  estimated_delay_hours  = r × base_delay_hours
  estimated_cost_usd     = estimated_delay_hours × base_cost_per_hour
  sla_degradation_pct    = r × sla_degradation_rate × 100   (if r > sla_threshold)
  severity_label         = Critical / High / Medium / Low

All constants are configurable from config.yaml (business_impact block).

The model is intentionally simple and linear — in production, these
constants would be calibrated against historical cost-per-delay data.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional

import numpy as np
from omegaconf import DictConfig

from src.utils.logger import get_logger

log = get_logger(__name__)


# ─── Severity labels ──────────────────────────────────────────────────────────
def _severity_label(risk: float) -> str:
    if risk >= 0.75:
        return "Critical"
    elif risk >= 0.5:
        return "High"
    elif risk >= 0.25:
        return "Medium"
    else:
        return "Low"


@dataclass
class NodeImpact:
    """Business impact metrics for a single supply chain node."""
    node_id: str
    risk_score: float
    severity: str
    estimated_delay_hours: float
    estimated_cost_usd: float
    sla_degradation_pct: float

    def to_dict(self) -> Dict[str, Any]:
        return {
            "node_id": self.node_id,
            "risk_score": round(self.risk_score, 4),
            "severity": self.severity,
            "estimated_delay_hours": round(self.estimated_delay_hours, 1),
            "estimated_cost_usd": round(self.estimated_cost_usd, 2),
            "sla_degradation_pct": round(self.sla_degradation_pct, 2),
        }


class BusinessImpactCalculator:
    """
    Converts per-node risk predictions into business metrics.

    Parameters
    ----------
    cfg : DictConfig
        Full project config. Uses ``cfg.business_impact`` block.
    """

    def __init__(self, cfg: DictConfig) -> None:
        bi = cfg.business_impact
        self.base_delay_hours: float = float(bi.base_delay_hours)
        self.cost_per_hour: float = float(bi.base_cost_per_hour)
        self.sla_threshold: float = float(bi.sla_threshold)
        self.sla_deg_rate: float = float(bi.sla_degradation_rate)

    def compute_node_impact(
        self,
        node_id: str,
        risk_score: float,
    ) -> NodeImpact:
        """
        Compute business impact for a single node.

        Parameters
        ----------
        node_id : str
            Node identifier string.
        risk_score : float
            Predicted risk probability in [0, 1].

        Returns
        -------
        NodeImpact
        """
        delay = risk_score * self.base_delay_hours
        cost = delay * self.cost_per_hour
        sla_deg = (
            (risk_score / max(self.sla_threshold, 1e-9)) * self.sla_deg_rate * 100
            if risk_score > self.sla_threshold
            else 0.0
        )
        sla_deg = min(sla_deg, 100.0)

        return NodeImpact(
            node_id=node_id,
            risk_score=float(risk_score),
            severity=_severity_label(risk_score),
            estimated_delay_hours=float(delay),
            estimated_cost_usd=float(cost),
            sla_degradation_pct=float(sla_deg),
        )

    def compute_portfolio_impact(
        self,
        node_ids: List[str],
        risk_scores: np.ndarray,
    ) -> Dict[str, Any]:
        """
        Compute business impact for all nodes and aggregate portfolio metrics.

        Parameters
        ----------
        node_ids : List[str]
        risk_scores : np.ndarray
            Shape (N,)

        Returns
        -------
        Dict[str, Any]
            {
              "nodes": List[NodeImpact.to_dict()],
              "summary": {
                  "total_cost_usd": ...,
                  "max_delay_hours": ...,
                  "critical_nodes": int,
                  "mean_sla_degradation_pct": float,
              }
            }
        """
        node_impacts = [
            self.compute_node_impact(nid, float(r))
            for nid, r in zip(node_ids, risk_scores)
        ]

        total_cost = sum(ni.estimated_cost_usd for ni in node_impacts)
        max_delay = max(ni.estimated_delay_hours for ni in node_impacts)
        critical_count = sum(1 for ni in node_impacts if ni.severity == "Critical")
        mean_sla = float(np.mean([ni.sla_degradation_pct for ni in node_impacts]))

        result = {
            "nodes": [ni.to_dict() for ni in node_impacts],
            "summary": {
                "total_cost_usd": round(total_cost, 2),
                "max_delay_hours": round(max_delay, 1),
                "critical_nodes": critical_count,
                "mean_sla_degradation_pct": round(mean_sla, 2),
                "total_nodes_at_risk": int((risk_scores >= 0.5).sum()),
            },
        }

        log.info(
            f"Business impact: total_cost=${total_cost:,.0f}, "
            f"max_delay={max_delay:.1f}h, critical_nodes={critical_count}"
        )
        return result
