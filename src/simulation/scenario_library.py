"""
src/simulation/scenario_library.py
────────────────────────────────────
Pre-defined disruption scenario configurations.

Each scenario is a function that returns a list of DisruptionEvent objects
ready to be passed to PropagationEngine.run().

Available scenarios:
  - port_disruption    : High-severity port strike affecting warehouses
  - supplier_cascade   : Multi-supplier failure with compounding severity
  - demand_spike       : Sudden demand surge at customer nodes
  - weather_event      : Moderate weather disruption across suppliers

Usage:
    from src.simulation.scenario_library import get_scenario
    events = get_scenario("port_disruption", cfg)(G)
"""

from __future__ import annotations

import random
from typing import Callable, List

import networkx as nx
import numpy as np
from omegaconf import DictConfig

from src.simulation.disruption_simulator import DisruptionEvent, DisruptionSimulator
from src.utils.logger import get_logger

log = get_logger(__name__)

# Type alias
ScenarioFn = Callable[[nx.DiGraph], List[DisruptionEvent]]


def get_scenario(name: str, cfg: DictConfig) -> ScenarioFn:
    """
    Retrieve a scenario factory by name.

    Parameters
    ----------
    name : str
        Scenario identifier.
    cfg : DictConfig
        Project config (passed to underlying simulator).

    Returns
    -------
    ScenarioFn
        Callable that takes G: nx.DiGraph and returns List[DisruptionEvent].

    Raises
    ------
    ValueError
        If the scenario name is not registered.
    """
    registry = {
        "port_disruption": port_disruption_scenario(cfg),
        "supplier_cascade": supplier_cascade_scenario(cfg),
        "demand_spike": demand_spike_scenario(cfg),
        "weather_event": weather_event_scenario(cfg),
    }
    if name not in registry:
        raise ValueError(
            f"Unknown scenario '{name}'. Available: {list(registry.keys())}"
        )
    log.info(f"Scenario loaded: '{name}'")
    return registry[name]


# ─── Scenario factories ───────────────────────────────────────────────────────

def port_disruption_scenario(cfg: DictConfig) -> ScenarioFn:
    """
    Port strike scenario: one or two major warehouses (port nodes) go down
    with high severity (~0.9), causing cascading delays through all downstream
    customers.

    Expected effect: all customers see risk > 0.7 within 3–4 steps.
    """
    def _generate(G: nx.DiGraph) -> List[DisruptionEvent]:
        warehouses = [n for n, d in G.nodes(data=True) if d.get("type") == "warehouse"]
        py_rng = random.Random(cfg.project.seed)
        seed_nodes = py_rng.sample(warehouses, min(2, len(warehouses)))

        event = DisruptionEvent(
            event_type="port_strike",
            seed_nodes=seed_nodes,
            severity=0.92,
            estimated_delay_hours=float(np.random.poisson(72)),
            metadata={"scenario": "port_disruption", "description": "Major port strike"},
        )
        log.info(f"[PortDisruption] Seed nodes: {seed_nodes}, severity=0.92")
        return [event]

    return _generate


def supplier_cascade_scenario(cfg: DictConfig) -> ScenarioFn:
    """
    Multi-supplier cascade: 3–4 key suppliers fail simultaneously.
    Severity compounds across tiers.

    Two events generated:
      1. High-severity primary supplier failure
      2. Secondary supplier failure (medium severity)
    """
    def _generate(G: nx.DiGraph) -> List[DisruptionEvent]:
        suppliers = [n for n, d in G.nodes(data=True) if d.get("type") == "supplier"]
        # Rank by out-degree (most connected = most critical)
        suppliers_sorted = sorted(suppliers, key=lambda n: G.out_degree(n), reverse=True)
        n_affected = min(4, len(suppliers_sorted))
        primary = suppliers_sorted[:2]
        secondary = suppliers_sorted[2:n_affected]

        events = [
            DisruptionEvent(
                event_type="supplier_failure",
                seed_nodes=primary,
                severity=0.88,
                estimated_delay_hours=float(np.random.poisson(48)),
                metadata={"scenario": "supplier_cascade", "tier": "primary"},
            ),
        ]
        if secondary:
            events.append(
                DisruptionEvent(
                    event_type="supplier_failure",
                    seed_nodes=secondary,
                    severity=0.55,
                    estimated_delay_hours=float(np.random.poisson(24)),
                    metadata={"scenario": "supplier_cascade", "tier": "secondary"},
                )
            )
        log.info(
            f"[SupplierCascade] Primary={primary}, Secondary={secondary}"
        )
        return events

    return _generate


def demand_spike_scenario(cfg: DictConfig) -> ScenarioFn:
    """
    Sudden demand spike at customer nodes: stress propagates upstream.
    Lower severity but broad impact.
    """
    def _generate(G: nx.DiGraph) -> List[DisruptionEvent]:
        customers = [n for n, d in G.nodes(data=True) if d.get("type") == "customer"]
        py_rng = random.Random(cfg.project.seed + 1)
        seed_nodes = py_rng.sample(customers, min(5, len(customers)))

        event = DisruptionEvent(
            event_type="demand_spike",
            seed_nodes=seed_nodes,
            severity=0.65,
            estimated_delay_hours=float(np.random.poisson(12)),
            metadata={"scenario": "demand_spike", "multiplier": "3x normal demand"},
        )
        log.info(f"[DemandSpike] Seed nodes: {seed_nodes}, severity=0.65")
        return [event]

    return _generate


def weather_event_scenario(cfg: DictConfig) -> ScenarioFn:
    """
    Regional weather disruption at supplier tier.
    Moderate severity, affects multiple suppliers.
    """
    def _generate(G: nx.DiGraph) -> List[DisruptionEvent]:
        # Prefer high geo-risk suppliers
        suppliers = [
            (n, G.nodes[n].get("geo_risk", 0.0))
            for n, d in G.nodes(data=True)
            if d.get("type") == "supplier"
        ]
        suppliers.sort(key=lambda x: x[1], reverse=True)
        seed_nodes = [n for n, _ in suppliers[:3]]
        severity = float(np.clip(
            np.random.normal(0.6, 0.1), 0.3, 0.85
        ))

        event = DisruptionEvent(
            event_type="weather_event",
            seed_nodes=seed_nodes,
            severity=severity,
            estimated_delay_hours=float(np.random.poisson(36)),
            metadata={"scenario": "weather_event", "region": "high_geo_risk"},
        )
        log.info(f"[WeatherEvent] Seed nodes: {seed_nodes}, severity={severity:.3f}")
        return [event]

    return _generate
