"""
src/api/schemas.py
──────────────────
Pydantic v2 request/response models for the FastAPI backend.

Models:
  - NodeFeatureInput      : per-node feature dict from API client
  - GraphInput            : full graph (nodes + edges) for prediction
  - NodeRiskResult        : per-node risk + business impact
  - PredictionResponse    : list of NodeRiskResult + summary
  - ExplainResponse       : attention weights + influence rankings
  - SimulateRequest       : disruption scenario configuration
  - SimulateResponse      : time-series risk snapshots
  - HealthResponse        : service liveness check
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field, model_validator


# ─── Graph Input ──────────────────────────────────────────────────────────────

class NodeInput(BaseModel):
    """Single node input with typed attributes."""
    node_id: str = Field(..., description="Unique node identifier")
    node_type: str = Field(
        ...,
        description="Node type: supplier | warehouse | customer",
        pattern="^(supplier|warehouse|customer)$",
    )
    capacity: float = Field(500.0, ge=0.0)
    reliability: float = Field(0.85, ge=0.0, le=1.0)
    lead_time_days: float = Field(5.0, ge=0.0)
    geo_risk: float = Field(0.1, ge=0.0, le=1.0)
    utilisation: float = Field(0.6, ge=0.0, le=1.0)


class EdgeInput(BaseModel):
    """Directed edge (route) in the supply chain graph."""
    src_id: str = Field(..., description="Source node ID")
    dst_id: str = Field(..., description="Destination node ID")
    weight: float = Field(0.5, ge=0.0, le=1.0)
    transport_mode: str = Field(
        "road",
        pattern="^(road|rail|sea|air)$",
    )
    lead_time_days: float = Field(5.0, ge=0.0)
    reliability: float = Field(0.8, ge=0.0, le=1.0)


class GraphInput(BaseModel):
    """Complete supply chain graph input for prediction."""
    nodes: List[NodeInput] = Field(..., min_length=2, description="Node list")
    edges: List[EdgeInput] = Field(..., min_length=1, description="Edge list")
    model_name: str = Field("gat", pattern="^(gat|temporal_gnn|lstm)$")

    @model_validator(mode="after")
    def validate_edges(self) -> "GraphInput":
        node_ids = {n.node_id for n in self.nodes}
        for e in self.edges:
            if e.src_id not in node_ids or e.dst_id not in node_ids:
                raise ValueError(
                    f"Edge ({e.src_id} → {e.dst_id}) references unknown node."
                )
        return self


# ─── Prediction Response ──────────────────────────────────────────────────────

class BusinessImpactResult(BaseModel):
    severity: str
    estimated_delay_hours: float
    estimated_cost_usd: float
    sla_degradation_pct: float


class NodeRiskResult(BaseModel):
    node_id: str
    node_type: str
    risk_score: float = Field(..., ge=0.0, le=1.0)
    business_impact: BusinessImpactResult


class PredictionSummary(BaseModel):
    total_nodes: int
    nodes_at_risk: int
    critical_nodes: int
    total_cost_usd: float
    max_delay_hours: float
    mean_sla_degradation_pct: float


class PredictionResponse(BaseModel):
    model_used: str
    nodes: List[NodeRiskResult]
    summary: PredictionSummary


# ─── Explainability Response ──────────────────────────────────────────────────

class NeighborInfluence(BaseModel):
    node_id: str
    influence: float
    attention: float
    neighbor_risk: float


class NodeExplainResult(BaseModel):
    node_id: str
    risk_score: float
    top_neighbors: List[NeighborInfluence]


class ExplainResponse(BaseModel):
    model_used: str = "gat"
    nodes: List[NodeExplainResult]
    global_top_nodes: List[Dict[str, Any]]


# ─── Simulation ───────────────────────────────────────────────────────────────

class SimulateRequest(BaseModel):
    scenario: str = Field(
        "port_disruption",
        pattern="^(port_disruption|supplier_cascade|demand_spike|weather_event)$",
    )
    num_steps: Optional[int] = Field(None, ge=1, le=20)


class TimestepSnapshot(BaseModel):
    t: int
    mean_risk: float
    max_risk: float
    nodes_at_risk: int
    risk_scores: List[float]


class SimulateResponse(BaseModel):
    scenario: str
    T: int
    snapshots: List[TimestepSnapshot]
    events: List[Dict[str, Any]]


# ─── Health ───────────────────────────────────────────────────────────────────

class HealthResponse(BaseModel):
    status: str = "ok"
    model_loaded: bool
    version: str


# ─── Metrics ──────────────────────────────────────────────────────────────────

class MetricsResponse(BaseModel):
    available_models: List[str]
    metrics: Dict[str, Any]
