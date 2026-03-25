"""
src/data/graph_dataset.py
─────────────────────────
PyTorch Geometric Dataset wrappers.

SupplyChainDataset
  - Wraps a list of PyG Data objects (one per simulation run)
  - Designed for static-graph node classification

TemporalSupplyChainDataset
  - Wraps a list of temporal sequences (List[List[Data]])
  - Each item is a list of T graph snapshots for a single run

Both datasets support split() into train/val/test subsets.
"""

from __future__ import annotations

import random
from typing import List, Optional, Tuple

import torch
from torch_geometric.data import Data, InMemoryDataset

from src.utils.logger import get_logger

log = get_logger(__name__)


class SupplyChainDataset(InMemoryDataset):
    """
    Static supply chain dataset: one ``Data`` object per simulation run.

    Parameters
    ----------
    data_list : List[Data]
        Pre-built list of PyG Data objects. Each must have ``.y`` labels.
    transform : callable, optional
        Optional transform applied on-the-fly.
    """

    def __init__(
        self,
        data_list: List[Data],
        transform=None,
    ) -> None:
        super().__init__(root=None, transform=transform)
        self.data, self.slices = self.collate(data_list)
        log.info(f"SupplyChainDataset: {len(data_list)} graphs loaded.")

    def _download(self): pass
    def _process(self): pass


class TemporalSupplyChainDataset:
    """
    Holds a list of temporal sequences.

    Each element is a ``List[Data]`` of length T (one graph per timestep).
    A label is the **final** snapshot's ``.y`` tensor.

    Parameters
    ----------
    sequences : List[List[Data]]
        Temporal graph sequences.
    """

    def __init__(self, sequences: List[List[Data]]) -> None:
        assert all(len(seq) > 0 for seq in sequences), "Empty sequences not allowed."
        self.sequences = sequences
        log.info(
            f"TemporalSupplyChainDataset: {len(sequences)} sequences, "
            f"T={len(sequences[0])} steps each."
        )

    def __len__(self) -> int:
        return len(self.sequences)

    def __getitem__(self, idx: int) -> List[Data]:
        return self.sequences[idx]

    @property
    def num_nodes(self) -> int:
        """Number of nodes per graph (constant across all snapshots)."""
        return self.sequences[0][0].num_nodes

    @property
    def node_feature_dim(self) -> int:
        return self.sequences[0][0].x.shape[1]

    def get_labels(self) -> torch.Tensor:
        """
        Return the final-step risk labels for all sequences.

        Shape: (N_sequences, num_nodes)
        """
        labels = []
        for seq in self.sequences:
            y = seq[-1].y  # (num_nodes, 1) or (num_nodes,)
            labels.append(y.squeeze(-1) if y.dim() > 1 else y)
        return torch.stack(labels, dim=0)


def split_dataset(
    data_list: List,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    seed: int = 42,
) -> Tuple[List, List, List]:
    """
    Randomly split a flat list into train / val / test subsets.

    Parameters
    ----------
    data_list : list
        Dataset items (Data objects or temporal sequences).
    val_ratio : float
        Fraction for validation.
    test_ratio : float
        Fraction for testing.
    seed : int
        Random seed for reproducibility.

    Returns
    -------
    Tuple[List, List, List]
        (train_list, val_list, test_list)
    """
    rng = random.Random(seed)
    indices = list(range(len(data_list)))
    rng.shuffle(indices)

    n = len(data_list)
    n_test = int(n * test_ratio)
    n_val = int(n * val_ratio)
    n_train = n - n_val - n_test

    train_idx = indices[:n_train]
    val_idx = indices[n_train: n_train + n_val]
    test_idx = indices[n_train + n_val:]

    train = [data_list[i] for i in train_idx]
    val = [data_list[i] for i in val_idx]
    test = [data_list[i] for i in test_idx]

    log.info(f"Dataset split — train={len(train)}, val={len(val)}, test={len(test)}")
    return train, val, test
