"""
tests/test_simulation.py
─────────────────────────
Unit tests for the disruption simulator and propagation engine.
"""

import numpy as np
import pytest
from omegaconf import OmegaConf

from src.data.supply_chain_graph import SupplyChainGraphBuilder
from src.simulation.disruption_simulator import DisruptionSimulator
from src.simulation.propagation_engine import PropagationEngine
from src.simulation.scenario_library import get_scenario


@pytest.fixture
def cfg():
    return OmegaConf.load("config/config.yaml")


@pytest.fixture
def graph_and_pyg(cfg):
    builder = SupplyChainGraphBuilder(cfg)
    G = builder.build()
    base_pyg = builder.to_pyg(G)
    return G, base_pyg


def test_disruption_simulator_returns_list(cfg, graph_and_pyg):
    G, _ = graph_and_pyg
    sim = DisruptionSimulator(cfg)
    events = sim.sample_events(G, num_events=2)
    assert isinstance(events, list)


def test_forced_event_type(cfg, graph_and_pyg):
    G, _ = graph_and_pyg
    sim = DisruptionSimulator(cfg)
    events = sim.sample_events(G, num_events=3, force_type="supplier_failure")
    for e in events:
        assert e.event_type == "supplier_failure"


def test_severity_in_range(cfg, graph_and_pyg):
    G, _ = graph_and_pyg
    sim = DisruptionSimulator(cfg)
    for _ in range(5):
        events = sim.sample_events(G, num_events=2)
        for e in events:
            assert 0.0 <= e.severity <= 1.0


def test_propagation_engine_snapshot_count(cfg, graph_and_pyg):
    G, base_pyg = graph_and_pyg
    sim = DisruptionSimulator(cfg)
    events = sim.sample_events(G, num_events=1, force_type="port_strike")
    engine = PropagationEngine(cfg)
    risk_snaps, pyg_snaps = engine.run(G, events, base_pyg=base_pyg)
    assert len(risk_snaps) == cfg.graph.temporal_steps
    assert len(pyg_snaps) == cfg.graph.temporal_steps


def test_propagation_risk_shapes(cfg, graph_and_pyg):
    G, base_pyg = graph_and_pyg
    sim = DisruptionSimulator(cfg)
    events = sim.sample_events(G, force_type="supplier_failure")
    if not events:
        pytest.skip("No events sampled (probabilistic).")
    engine = PropagationEngine(cfg)
    risk_snaps, _ = engine.run(G, events, base_pyg=base_pyg)
    N = G.number_of_nodes()
    for rs in risk_snaps:
        assert rs.shape == (N,)
        assert np.all(rs >= 0.0) and np.all(rs <= 1.0)


def test_scenario_library_port_disruption(cfg, graph_and_pyg):
    G, _ = graph_and_pyg
    fn = get_scenario("port_disruption", cfg)
    events = fn(G)
    assert len(events) >= 1
    assert events[0].event_type == "port_strike"


def test_scenario_library_supplier_cascade(cfg, graph_and_pyg):
    G, _ = graph_and_pyg
    fn = get_scenario("supplier_cascade", cfg)
    events = fn(G)
    assert any(e.event_type == "supplier_failure" for e in events)


def test_invalid_scenario_raises(cfg):
    with pytest.raises(ValueError):
        get_scenario("nonexistent_scenario", cfg)
