"""
src/data/temporal_features.py
──────────────────────────────
Temporal feature extraction for supply chain node sequences.

Given a history of per-node risk scores (shape: T x N), computes:
  - Lag features       : risk at t-1, t-2, t-3
  - Rolling averages   : mean over windows [3, 5]
  - EWM trend          : exponentially weighted mean (α = 2/(span+1))
  - Delta (velocity)   : first-order difference (risk[t] - risk[t-1])
  - Acceleration       : second-order difference

Output is a (T, N, num_features) tensor used as input to the temporal GNN.
"""

from __future__ import annotations

from typing import List

import numpy as np
import torch
from omegaconf import DictConfig

from src.utils.logger import get_logger

log = get_logger(__name__)


class TemporalFeatureExtractor:
    """
    Computes time-derived features from a risk score history matrix.

    Parameters
    ----------
    cfg : DictConfig
        Uses ``cfg.temporal`` for lag_steps, rolling_windows, ewm_span.
    """

    def __init__(self, cfg: DictConfig) -> None:
        self.lag_steps: List[int] = list(cfg.temporal.lag_steps)
        self.rolling_windows: List[int] = list(cfg.temporal.rolling_windows)
        self.ewm_span: int = int(cfg.temporal.ewm_span)

    @property
    def feature_dim(self) -> int:
        """Return the number of temporal features per node per timestep."""
        n_lag = len(self.lag_steps)
        n_roll = len(self.rolling_windows)
        n_ewm = 1
        n_delta = 1
        n_accel = 1
        return n_lag + n_roll + n_ewm + n_delta + n_accel

    def extract(self, risk_history: np.ndarray) -> torch.Tensor:
        """
        Extract temporal features from a risk score matrix.

        Parameters
        ----------
        risk_history : np.ndarray
            Shape (T, N) — risk score per node per timestep.

        Returns
        -------
        torch.Tensor
            Shape (T, N, feature_dim) — temporal feature tensor.
        """
        T, N = risk_history.shape
        features = np.zeros((T, N, self.feature_dim), dtype=np.float32)

        for t in range(T):
            col_idx = 0

            # ── Lag features ─────────────────────────────────────────────────
            for lag in self.lag_steps:
                if t - lag >= 0:
                    features[t, :, col_idx] = risk_history[t - lag, :]
                else:
                    features[t, :, col_idx] = 0.0
                col_idx += 1

            # ── Rolling averages ─────────────────────────────────────────────
            for w in self.rolling_windows:
                start = max(0, t - w + 1)
                window = risk_history[start: t + 1, :]   # (<=w, N)
                features[t, :, col_idx] = window.mean(axis=0)
                col_idx += 1

            # ── EWM ──────────────────────────────────────────────────────────
            alpha = 2.0 / (self.ewm_span + 1)
            ewm = np.zeros(N, dtype=np.float32)
            if t == 0:
                ewm = risk_history[0, :].copy()
            else:
                start = max(0, t - 10)
                for s in range(start, t + 1):
                    w_ = (1 - alpha) ** (t - s)
                    ewm += w_ * risk_history[s, :]
                total_w = sum((1 - alpha) ** k for k in range(t - start + 1))
                ewm /= (total_w + 1e-9)
            features[t, :, col_idx] = ewm
            col_idx += 1

            # ── Delta (1st order) ────────────────────────────────────────────
            if t > 0:
                features[t, :, col_idx] = risk_history[t, :] - risk_history[t - 1, :]
            col_idx += 1

            # ── Acceleration (2nd order) ─────────────────────────────────────
            if t > 1:
                delta_t = risk_history[t, :] - risk_history[t - 1, :]
                delta_tm1 = risk_history[t - 1, :] - risk_history[t - 2, :]
                features[t, :, col_idx] = delta_t - delta_tm1
            col_idx += 1

        log.debug(
            f"Temporal features extracted: T={T}, N={N}, "
            f"feat_dim={self.feature_dim}"
        )
        return torch.tensor(features, dtype=torch.float)
