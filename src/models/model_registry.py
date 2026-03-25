"""
src/models/model_registry.py
────────────────────────────
Factory registry for all model types in the supply chain GNN system.

Provides:
  - get_model()   : instantiate any model by name from config
  - list_models() : enumerate available models
  - ModelRegistry : class-based registry for dynamic registration

Design: factory pattern with config-driven hyperparameters.
All models are instantiated with consistent signatures using the central config.
"""

from __future__ import annotations

from typing import Any, Callable, Dict, Optional, Union

import torch
import torch.nn as nn
from omegaconf import DictConfig

from src.models.gat_model import GATRiskModel
from src.models.lstm_baseline import LSTMRiskBaseline
from src.models.rf_baseline import RandomForestRiskBaseline
from src.models.temporal_gnn import TemporalGNNRiskModel
from src.utils.logger import get_logger

log = get_logger(__name__)


# ─── Factory functions ────────────────────────────────────────────────────────

def _build_gat(cfg: DictConfig, in_channels: int, edge_dim: Optional[int]) -> GATRiskModel:
    mc = cfg.gat
    return GATRiskModel(
        in_channels=in_channels,
        hidden_dim=mc.hidden_dim,
        num_heads=mc.num_heads,
        num_layers=mc.num_layers,
        dropout=mc.dropout,
        edge_dim=edge_dim,
    )


def _build_temporal_gnn(cfg: DictConfig, in_channels: int, edge_dim: Optional[int]) -> TemporalGNNRiskModel:
    mc = cfg.temporal_gnn
    return TemporalGNNRiskModel(
        in_channels=in_channels,
        gat_hidden_dim=mc.gat_hidden_dim,
        gru_hidden_dim=mc.gru_hidden_dim,
        num_gat_heads=mc.num_gat_heads,
        num_gat_layers=mc.num_gat_layers,
        dropout=mc.dropout,
        edge_dim=edge_dim,
    )


def _build_lstm(cfg: DictConfig, in_channels: int, **_) -> LSTMRiskBaseline:
    mc = cfg.lstm
    return LSTMRiskBaseline(
        in_channels=in_channels,
        hidden_dim=mc.hidden_dim,
        num_layers=mc.num_layers,
        dropout=mc.dropout,
    )


def _build_rf(cfg: DictConfig, **_) -> RandomForestRiskBaseline:
    mc = cfg.random_forest
    return RandomForestRiskBaseline(
        n_estimators=mc.n_estimators,
        max_depth=mc.max_depth,
        min_samples_split=mc.min_samples_split,
        n_jobs=mc.n_jobs,
        seed=cfg.project.seed,
    )


# ─── Registry ─────────────────────────────────────────────────────────────────

_REGISTRY: Dict[str, Callable] = {
    "gat": _build_gat,
    "temporal_gnn": _build_temporal_gnn,
    "lstm": _build_lstm,
    "rf": _build_rf,
}


def get_model(
    name: str,
    cfg: DictConfig,
    in_channels: int = 11,       # base node features
    edge_dim: Optional[int] = 4, # edge feature dim (None to disable)
) -> Any:
    """
    Instantiate a model by name using config-driven hyperparameters.

    Parameters
    ----------
    name : str
        Model name. One of: 'gat', 'temporal_gnn', 'lstm', 'rf'.
    cfg : DictConfig
        Full project config.
    in_channels : int
        Node feature dimension (must match dataset).
    edge_dim : int, optional
        Edge feature dimension (None to ignore edge features).

    Returns
    -------
    nn.Module | RandomForestRiskBaseline
        Instantiated model.

    Raises
    ------
    ValueError
        If the model name is not registered.
    """
    if name not in _REGISTRY:
        raise ValueError(
            f"Unknown model '{name}'. Available: {list(_REGISTRY.keys())}"
        )
    builder = _REGISTRY[name]
    model = builder(cfg=cfg, in_channels=in_channels, edge_dim=edge_dim)
    log.info(f"Model instantiated: '{name}'")
    return model


def list_models() -> list:
    """Return a list of all registered model names."""
    return list(_REGISTRY.keys())


def get_device(cfg: Optional[DictConfig] = None) -> torch.device:
    """Return CUDA if available, otherwise CPU."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    log.info(f"Using device: {device}")
    return device
