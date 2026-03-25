"""
src/utils/io_utils.py
─────────────────────
File I/O utilities for the supply chain GNN system.

Covers:
  - YAML config loading (with OmegaConf)
  - NetworkX graph serialisation / deserialisation (GraphML + JSON)
  - PyTorch Geometric Data / DatasetList pickle helpers
  - Model checkpoint save / load
  - Pandas results persistence
"""

import pickle
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

import networkx as nx
import torch
import yaml
from omegaconf import DictConfig, OmegaConf
from torch_geometric.data import Data

from src.utils.logger import get_logger

log = get_logger(__name__)


# ─── Config ───────────────────────────────────────────────────────────────────

def load_config(path: Union[str, Path] = "config/config.yaml") -> DictConfig:
    """
    Load YAML configuration and return as an OmegaConf DictConfig.

    Parameters
    ----------
    path : str | Path
        Path to the YAML config file.

    Returns
    -------
    DictConfig
        Structured config object with dot-access support.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Config file not found: {path}")
    cfg = OmegaConf.load(path)
    log.info(f"Config loaded from {path}")
    return cfg


# ─── NetworkX Graph ───────────────────────────────────────────────────────────

def save_graph(graph: nx.DiGraph, path: Union[str, Path]) -> None:
    """Serialise a NetworkX graph to GraphML format."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    nx.write_graphml(graph, str(path))
    log.info(f"Graph saved → {path}  (nodes={graph.number_of_nodes()}, edges={graph.number_of_edges()})")


def load_graph(path: Union[str, Path]) -> nx.DiGraph:
    """Deserialise a NetworkX graph from GraphML format."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Graph file not found: {path}")
    g = nx.read_graphml(str(path))
    log.info(f"Graph loaded ← {path}  (nodes={g.number_of_nodes()}, edges={g.number_of_edges()})")
    return g


# ─── PyG Data ─────────────────────────────────────────────────────────────────

def save_pyg_data(data: Data, path: Union[str, Path]) -> None:
    """Pickle a single PyG Data object."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as f:
        pickle.dump(data, f, protocol=pickle.HIGHEST_PROTOCOL)
    log.debug(f"PyG Data saved → {path}")


def load_pyg_data(path: Union[str, Path]) -> Data:
    """Load a pickled PyG Data object."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"PyG data file not found: {path}")
    with open(path, "rb") as f:
        data = pickle.load(f)
    log.debug(f"PyG Data loaded ← {path}")
    return data


def save_pyg_dataset(dataset: List[Data], path: Union[str, Path]) -> None:
    """Pickle a list of PyG Data objects (a dataset)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as f:
        pickle.dump(dataset, f, protocol=pickle.HIGHEST_PROTOCOL)
    log.info(f"PyG Dataset ({len(dataset)} graphs) saved → {path}")


def load_pyg_dataset(path: Union[str, Path]) -> List[Data]:
    """Load a pickled list of PyG Data objects."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Dataset file not found: {path}")
    with open(path, "rb") as f:
        dataset = pickle.load(f)
    log.info(f"PyG Dataset ({len(dataset)} graphs) loaded ← {path}")
    return dataset


# ─── Model Checkpoints ────────────────────────────────────────────────────────

def save_checkpoint(
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    epoch: int,
    metrics: Dict[str, float],
    path: Union[str, Path],
) -> None:
    """
    Save a full training checkpoint.

    Checkpoint structure:
    {
        "epoch": int,
        "model_state_dict": ...,
        "optimizer_state_dict": ...,
        "metrics": { "auc": ..., "f1": ... }
    }
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    checkpoint = {
        "epoch": epoch,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "metrics": metrics,
    }
    torch.save(checkpoint, path)
    log.info(f"Checkpoint saved → {path}  (epoch={epoch}, metrics={metrics})")


def load_checkpoint(
    model: torch.nn.Module,
    path: Union[str, Path],
    optimizer: Optional[torch.optim.Optimizer] = None,
    device: torch.device = torch.device("cpu"),
) -> Dict[str, Any]:
    """
    Restore model (and optionally optimizer) state from a checkpoint.

    Returns
    -------
    dict
        The full checkpoint dict (epoch, metrics, etc.).
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {path}")

    checkpoint = torch.load(path, map_location=device)
    model.load_state_dict(checkpoint["model_state_dict"])
    if optimizer is not None:
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])

    log.info(
        f"Checkpoint loaded ← {path}  "
        f"(epoch={checkpoint['epoch']}, metrics={checkpoint.get('metrics', {})})"
    )
    return checkpoint


# ─── Generic Pickle ───────────────────────────────────────────────────────────

def save_object(obj: Any, path: Union[str, Path]) -> None:
    """Generic pickle serialiser (RF models, scalers, etc.)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as f:
        pickle.dump(obj, f, protocol=pickle.HIGHEST_PROTOCOL)
    log.debug(f"Object saved → {path}")


def load_object(path: Union[str, Path]) -> Any:
    """Generic pickle deserialiser."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Object file not found: {path}")
    with open(path, "rb") as f:
        obj = pickle.load(f)
    log.debug(f"Object loaded ← {path}")
    return obj


# ─── Ensure directory helpers ─────────────────────────────────────────────────

def ensure_dirs(*paths: Union[str, Path]) -> None:
    """Create directories (including parents) if they don't exist."""
    for p in paths:
        Path(p).mkdir(parents=True, exist_ok=True)
