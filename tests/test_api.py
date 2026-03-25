"""
tests/test_api.py
──────────────────
Integration tests for the FastAPI backend endpoints.
Uses httpx AsyncClient for testing without a live server.
"""

import pytest
from fastapi.testclient import TestClient

# Import after setting up mock config
def get_test_client():
    from src.api.main import app
    return TestClient(app, raise_server_exceptions=False)


MINIMAL_GRAPH = {
    "nodes": [
        {"node_id": "S1", "node_type": "supplier", "capacity": 800.0,
         "reliability": 0.9, "lead_time_days": 7.0, "geo_risk": 0.1, "utilisation": 0.7},
        {"node_id": "W1", "node_type": "warehouse", "capacity": 2000.0,
         "reliability": 0.95, "lead_time_days": 2.0, "geo_risk": 0.05, "utilisation": 0.6},
        {"node_id": "C1", "node_type": "customer", "capacity": 200.0,
         "reliability": 0.85, "lead_time_days": 1.0, "geo_risk": 0.08, "utilisation": 0.5},
    ],
    "edges": [
        {"src_id": "S1", "dst_id": "W1", "weight": 0.8, "transport_mode": "road",
         "lead_time_days": 3.0, "reliability": 0.9},
        {"src_id": "W1", "dst_id": "C1", "weight": 0.7, "transport_mode": "road",
         "lead_time_days": 1.0, "reliability": 0.95},
    ],
    "model_name": "gat",
}


@pytest.fixture(scope="module")
def client():
    return get_test_client()


def test_health_endpoint(client):
    resp = client.get("/health")
    assert resp.status_code == 200
    data = resp.json()
    assert data["status"] == "ok"
    assert "model_loaded" in data


def test_predict_endpoint_returns_nodes(client):
    resp = client.post("/predict", json=MINIMAL_GRAPH)
    assert resp.status_code == 200
    data = resp.json()
    assert "nodes" in data
    assert len(data["nodes"]) == 3
    for node in data["nodes"]:
        assert 0.0 <= node["risk_score"] <= 1.0
        assert "business_impact" in node
        assert node["business_impact"]["severity"] in ("Low", "Medium", "High", "Critical")


def test_predict_summary_fields(client):
    resp = client.post("/predict", json=MINIMAL_GRAPH)
    assert resp.status_code == 200
    summary = resp.json()["summary"]
    assert "total_nodes" in summary
    assert "total_cost_usd" in summary
    assert "max_delay_hours" in summary


def test_explain_endpoint(client):
    resp = client.post("/explain", json=MINIMAL_GRAPH)
    # Either 200 (if model loaded) or 200 with untrained model
    assert resp.status_code == 200
    data = resp.json()
    assert "nodes" in data
    assert data["model_used"] == "gat"


def test_simulate_endpoint(client):
    resp = client.post("/simulate", json={"scenario": "port_disruption"})
    assert resp.status_code == 200
    data = resp.json()
    assert data["scenario"] == "port_disruption"
    assert len(data["snapshots"]) > 0


def test_simulate_invalid_scenario(client):
    resp = client.post("/simulate", json={"scenario": "invalid_xyz"})
    assert resp.status_code == 422  # Pydantic validation error


def test_predict_invalid_edge_reference(client):
    bad_graph = dict(MINIMAL_GRAPH)
    bad_graph = bad_graph.copy()
    bad_graph["edges"] = [
        {"src_id": "S_NONEXISTENT", "dst_id": "W1", "weight": 0.5,
         "transport_mode": "road", "lead_time_days": 3.0, "reliability": 0.9}
    ]
    resp = client.post("/predict", json=bad_graph)
    assert resp.status_code == 422  # validation rejects bad edge


def test_metrics_endpoint(client):
    resp = client.get("/metrics")
    assert resp.status_code == 200
    data = resp.json()
    assert "available_models" in data
    assert "metrics" in data
