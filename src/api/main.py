"""
src/api/main.py
───────────────
FastAPI application entry point for the Supply Chain Risk GNN system.

Endpoints:
  GET  /health         — Service liveness + model status
  POST /predict        — Node risk prediction + business impact
  POST /explain        — GAT attention weights + influence scores
  POST /simulate       — Run a named disruption scenario
  GET  /metrics        — Latest evaluation metrics from reports

The predictor is initialised once at startup via the lifespan context
manager, avoiding repeated checkpoint loading on each request.
"""

from __future__ import annotations

import json
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Dict, List

from fastapi import FastAPI, HTTPException, status
from fastapi.middleware.cors import CORSMiddleware

from src.api.predictor import RiskPredictor
from src.api.schemas import (
    ExplainResponse,
    GraphInput,
    HealthResponse,
    MetricsResponse,
    PredictionResponse,
    SimulateRequest,
    SimulateResponse,
    TimestepSnapshot,
)
from src.simulation.propagation_engine import PropagationEngine
from src.simulation.scenario_library import get_scenario
from src.data.supply_chain_graph import SupplyChainGraphBuilder
from src.utils.io_utils import load_config
from src.utils.logger import get_logger

log = get_logger(__name__)

# ─── Application state ────────────────────────────────────────────────────────
_predictor: RiskPredictor = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load model + config at startup, clean up on shutdown."""
    global _predictor
    log.info("API startup: loading config and model...")
    cfg = load_config("config/config.yaml")
    _predictor = RiskPredictor(cfg)
    _predictor.preload(model_name="gat")
    log.info("API startup complete.")
    yield
    log.info("API shutdown.")


# ─── FastAPI app ──────────────────────────────────────────────────────────────
app = FastAPI(
    title="Supply Chain Risk GNN API",
    description=(
        "Production API for Dynamic Supply Chain Risk Propagation "
        "using Graph Attention Networks."
    ),
    version="2.0.0",
    lifespan=lifespan,
    docs_url="/docs",
    redoc_url="/redoc",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ─── Endpoints ────────────────────────────────────────────────────────────────

@app.get("/health", response_model=HealthResponse, tags=["System"])
async def health() -> HealthResponse:
    """Service liveness check."""
    return HealthResponse(
        status="ok",
        model_loaded=_predictor is not None and _predictor.is_loaded,
        version="2.0.0",
    )


@app.post(
    "/predict",
    response_model=PredictionResponse,
    tags=["Prediction"],
    summary="Predict node-level risk scores + business impact",
)
async def predict(graph_input: GraphInput) -> PredictionResponse:
    """
    Accepts a supply chain graph (nodes + edges) and returns:
    - Per-node risk probability [0, 1]
    - Business impact (delay hours, cost, SLA degradation)
    - Portfolio summary
    """
    if _predictor is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Model not loaded. Server is starting up.",
        )
    try:
        return _predictor.predict(graph_input)
    except Exception as e:
        log.error(f"Prediction error: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=str(e),
        )


@app.post(
    "/explain",
    response_model=ExplainResponse,
    tags=["Explainability"],
    summary="Extract GAT attention weights and node influence scores",
)
async def explain(graph_input: GraphInput) -> ExplainResponse:
    """
    Runs the GAT model on the input graph and returns:
    - Per-node attention-based influence scores
    - Top-k contributing neighbours per node
    - Global top influential nodes
    """
    if _predictor is None:
        raise HTTPException(status_code=503, detail="Model not loaded.")
    try:
        # Force GAT for explainability
        graph_input.model_name = "gat"
        return _predictor.explain(graph_input)
    except Exception as e:
        log.error(f"Explain error: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.post(
    "/simulate",
    response_model=SimulateResponse,
    tags=["Simulation"],
    summary="Run a supply chain disruption scenario",
)
async def simulate(request: SimulateRequest) -> SimulateResponse:
    """
    Runs a named disruption scenario on the default supply chain graph.

    Returns:
    - T timestep snapshots with per-node risk scores
    - Event metadata (affected nodes, severity, delay)
    """
    if _predictor is None:
        raise HTTPException(status_code=503, detail="Model not loaded.")
    try:
        cfg = _predictor.cfg
        builder = SupplyChainGraphBuilder(cfg)
        G = builder.build()
        base_pyg = builder.to_pyg(G)

        scenario_fn = get_scenario(request.scenario, cfg)
        events = scenario_fn(G)

        engine = PropagationEngine(cfg)
        risk_snapshots, pyg_snaps = engine.run(G, events, base_pyg=base_pyg)

        snapshots = []
        for t, risk_arr in enumerate(risk_snapshots):
            risk_list = risk_arr.tolist()
            snapshots.append(
                TimestepSnapshot(
                    t=t,
                    mean_risk=round(float(risk_arr.mean()), 4),
                    max_risk=round(float(risk_arr.max()), 4),
                    nodes_at_risk=int((risk_arr >= 0.5).sum()),
                    risk_scores=risk_list,
                )
            )

        events_json: List[Dict] = []
        for evt in events:
            events_json.append({
                "event_type": evt.event_type,
                "seed_nodes": [str(n) for n in evt.seed_nodes],
                "severity": round(evt.severity, 4),
                "estimated_delay_hours": evt.estimated_delay_hours,
                **evt.metadata,
            })

        return SimulateResponse(
            scenario=request.scenario,
            T=len(snapshots),
            snapshots=snapshots,
            events=events_json,
        )
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        log.error(f"Simulation error: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.get(
    "/metrics",
    response_model=MetricsResponse,
    tags=["Evaluation"],
    summary="Retrieve the latest evaluation metrics",
)
async def get_metrics() -> MetricsResponse:
    """
    Returns the most recently saved evaluation metrics from
    data/reports/metrics.json (generated by the evaluator).
    """
    metrics_file = Path("data/reports/metrics.json")
    metrics: Dict[str, Any] = {}
    if metrics_file.exists():
        with open(metrics_file) as f:
            metrics = json.load(f)
    else:
        metrics = {"message": "No metrics available. Run evaluator first."}

    from src.models.model_registry import list_models
    return MetricsResponse(
        available_models=list_models(),
        metrics=metrics,
    )
