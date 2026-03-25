"""
src/simulation/disruption_simulator.py
───────────────────────────────────────
Stochastic supply chain disruption event generator.

Generates disruption events based on probability distributions:
  - Event occurrence : Bernoulli(p) per configured disruption type
  - Severity         : Normal(μ, σ) clipped to [0, 1]
  - Delay            : Poisson(λ) in hours

Each event targets a set of "seed" nodes in the supply chain graph.
The caller (PropagationEngine) handles downstream cascade propagation.

Design:
  - Fully seeded for reproducibility
  - Configurable via config.yaml (disruption_types block)
  - Returns a structured DisruptionEvent dataclass per invocation
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

import networkx as nx
import numpy as np
from omegaconf import DictConfig

from src.utils.logger import get_logger

log = get_logger(__name__)


# ─── Data structures ──────────────────────────────────────────────────────────

@dataclass
class DisruptionEvent:
    """Represents a single stochastic disruption event."""
    event_type: str                    # e.g. "supplier_failure"
    seed_nodes: List[int]              # initially affected node indices
    severity: float                    # 0.0 – 1.0
    estimated_delay_hours: float       # Poisson-sampled delay
    metadata: Dict[str, Any] = field(default_factory=dict)

    def __repr__(self) -> str:
        return (
            f"DisruptionEvent(type={self.event_type!r}, "
            f"nodes={self.seed_nodes}, severity={self.severity:.3f}, "
            f"delay={self.estimated_delay_hours:.1f}h)"
        )


# ─── Simulator ────────────────────────────────────────────────────────────────

class DisruptionSimulator:
    """
    Stochastic disruption event simulator for supply chain graphs.

    Parameters
    ----------
    cfg : DictConfig
        Full project config. Uses ``cfg.simulation.disruption_types``.
    seed : int
        Random seed for reproducibility. Overrides ``cfg.project.seed`` if given.
    """

    def __init__(self, cfg: DictConfig, seed: Optional[int] = None) -> None:
        self.cfg = cfg
        self.sim_cfg = cfg.simulation
        self.rng = np.random.default_rng(seed if seed is not None else cfg.project.seed)
        self.py_rng = random.Random(seed if seed is not None else cfg.project.seed)

    def sample_events(
        self,
        G: nx.DiGraph,
        num_events: int = 1,
        force_type: Optional[str] = None,
    ) -> List[DisruptionEvent]:
        """
        Sample disruption event(s) from the graph.

        Parameters
        ----------
        G : nx.DiGraph
            The supply chain graph.
        num_events : int
            Number of simultaneous events to attempt.
        force_type : str, optional
            If given, only sample this event type regardless of probability.

        Returns
        -------
        List[DisruptionEvent]
            Zero or more sampled disruption events.
        """
        nodes = list(G.nodes())
        node_types = {n: G.nodes[n].get("type", "supplier") for n in nodes}
        type_to_nodes = {}
        for n, t in node_types.items():
            type_to_nodes.setdefault(t, []).append(n)

        events = []
        disruption_cfg = self.sim_cfg.disruption_types

        candidate_types = [force_type] if force_type else list(disruption_cfg.keys())

        for _ in range(num_events):
            for etype in candidate_types:
                dcfg = disruption_cfg[etype]
                # Event occurrence: Bernoulli
                if self.rng.random() > dcfg.probability:
                    continue

                # Severity: Normal(μ, σ) clipped to [0, 1]
                severity = float(
                    np.clip(
                        self.rng.normal(dcfg.severity_mean, dcfg.severity_std),
                        0.0, 1.0,
                    )
                )

                # Delay: Poisson(λ)
                delay_hours = float(self.rng.poisson(dcfg.delay_lambda))

                # Seed nodes: pick 1-3 nodes of relevant type
                target_pool = self._get_target_pool(etype, type_to_nodes, nodes)
                n_seeds = min(
                    self.py_rng.randint(1, 3),
                    len(target_pool),
                )
                seed_nodes = self.py_rng.sample(target_pool, n_seeds)

                # Node-specific sensitivity scaling
                adjusted_severity = self._apply_sensitivity(G, seed_nodes, severity)

                evt = DisruptionEvent(
                    event_type=etype,
                    seed_nodes=seed_nodes,
                    severity=adjusted_severity,
                    estimated_delay_hours=delay_hours,
                    metadata={
                        "raw_severity": severity,
                        "target_pool_size": len(target_pool),
                    },
                )
                events.append(evt)
                log.debug(f"Event sampled: {evt}")

        if not events:
            log.debug("No disruption events occurred in this sample.")

        return events

    # ─── Internal helpers ─────────────────────────────────────────────────────

    @staticmethod
    def _get_target_pool(
        etype: str,
        type_to_nodes: Dict[str, List],
        all_nodes: List,
    ) -> List:
        """
        Map event type to the most plausible target node types.
        Falls back to all nodes if the mapping is empty.
        """
        mapping = {
            "supplier_failure": ["supplier"],
            "port_strike": ["warehouse"],
            "transport_delay": ["warehouse", "supplier"],
            "demand_spike": ["customer"],
            "weather_event": ["supplier", "warehouse"],
        }
        pool = []
        for ntype in mapping.get(etype, ["supplier"]):
            pool.extend(type_to_nodes.get(ntype, []))
        return pool if pool else all_nodes

    @staticmethod
    def _apply_sensitivity(
        G: nx.DiGraph,
        nodes: List,
        base_severity: float,
    ) -> float:
        """
        Scale severity by the mean geo_risk of the affected nodes.
        Nodes in high geo-risk regions amplify disruptions.
        """
        geo_risks = [G.nodes[n].get("geo_risk", 0.1) for n in nodes]
        mean_geo = float(np.mean(geo_risks))
        # Sensitivity factor: 1.0 + geo_risk (range 1.0 – 2.0)
        sensitivity = 1.0 + mean_geo
        adjusted = float(np.clip(base_severity * sensitivity, 0.0, 1.0))
        return adjusted
