"""
src/models/rf_baseline.py
─────────────────────────
Random Forest baseline for supply chain risk prediction.

Approach:
  - Flattens temporal graph data into a 2D tabular feature matrix
  - Treats each node independently: feature vector = concatenation of
    node features across all T timesteps + graph topology features
  - Trains a sklearn RandomForestClassifier
  - Outputs calibrated probability estimates per node

This provides a strong non-parametric baseline to benchmark against GNNs.
It deliberately ignores the graph structure to highlight the value of
message-passing in the GAT models.
"""

from __future__ import annotations

from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np
import torch
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score
from torch_geometric.data import Data

from src.utils.logger import get_logger

log = get_logger(__name__)


class RandomForestRiskBaseline:
    """
    Random Forest baseline that ignores graph structure.

    Parameters
    ----------
    n_estimators : int
    max_depth : int
    min_samples_split : int
    n_jobs : int
    calibrate : bool
        If True, wrap RF in Platt scaling for better probability estimates.
    seed : int
    """

    def __init__(
        self,
        n_estimators: int = 200,
        max_depth: int = 12,
        min_samples_split: int = 5,
        n_jobs: int = -1,
        calibrate: bool = True,
        seed: int = 42,
    ) -> None:
        base_rf = RandomForestClassifier(
            n_estimators=n_estimators,
            max_depth=max_depth,
            min_samples_split=min_samples_split,
            n_jobs=n_jobs,
            random_state=seed,
            class_weight="balanced",
        )
        if calibrate:
            self.model = CalibratedClassifierCV(base_rf, method="sigmoid", cv=3)
        else:
            self.model = base_rf

        self._fitted = False
        log.info(
            f"RandomForestRiskBaseline: n_estimators={n_estimators}, "
            f"max_depth={max_depth}, calibrate={calibrate}"
        )

    # ─── Data preparation ─────────────────────────────────────────────────────

    @staticmethod
    def prepare_features(sequences: List[List[Data]]) -> Tuple[np.ndarray, np.ndarray]:
        """
        Flatten temporal sequence data into a 2D tabular matrix.

        Each row = one (simulation_run, node) pair.
        Features = [node features at t=0 || ... || node features at t=T-1].

        Parameters
        ----------
        sequences : List[List[Data]]
            List of simulation runs, each a list of T Data snapshots.

        Returns
        -------
        Tuple[np.ndarray, np.ndarray]
            X of shape (N_total, feature_dim), y of shape (N_total,)
        """
        X_list, y_list = [], []

        for seq in sequences:
            T = len(seq)
            N = seq[0].num_nodes
            # Concatenate features across time: (N, T*F)
            feat_rows = np.concatenate(
                [snap.x.numpy() for snap in seq], axis=1
            )  # (N, T*F)
            # Labels: use final snapshot
            labels = seq[-1].y.numpy()  # (N,)
            X_list.append(feat_rows)
            y_list.append(labels)

        X = np.vstack(X_list)     # (num_runs*N, T*F)
        y = np.concatenate(y_list)  # (num_runs*N,)
        log.debug(f"RF tabular features: X={X.shape}, y={y.shape}, pos_rate={y.mean():.3f}")
        return X, y

    # ─── Training ─────────────────────────────────────────────────────────────

    def fit(
        self,
        train_sequences: List[List[Data]],
    ) -> "RandomForestRiskBaseline":
        """Fit the RF model on training sequences."""
        X, y = self.prepare_features(train_sequences)
        log.info(f"Training RF on X={X.shape}, y={y.shape}")
        self.model.fit(X, y)
        self._fitted = True
        train_proba = self.model.predict_proba(X)[:, 1]
        train_auc = roc_auc_score(y, train_proba)
        log.info(f"RF training AUC: {train_auc:.4f}")
        return self

    # ─── Inference ────────────────────────────────────────────────────────────

    def predict_proba_from_sequences(
        self,
        sequences: List[List[Data]],
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Run inference on a list of sequences.

        Returns
        -------
        Tuple[np.ndarray, np.ndarray]
            y_prob shape (N_total,), y_true shape (N_total,)
        """
        if not self._fitted:
            raise RuntimeError("Model not fitted. Call fit() first.")
        X, y_true = self.prepare_features(sequences)
        y_prob = self.model.predict_proba(X)[:, 1]
        return y_prob, y_true

    def predict_proba_single(self, sequence: List[Data]) -> np.ndarray:
        """
        Predict risk probabilities for a single temporal sequence.

        Returns
        -------
        np.ndarray
            Shape (N,) — per-node risk in [0, 1].
        """
        if not self._fitted:
            raise RuntimeError("Model not fitted. Call fit() first.")
        feat_rows = np.concatenate(
            [snap.x.numpy() for snap in sequence], axis=1
        )
        return self.model.predict_proba(feat_rows)[:, 1]
