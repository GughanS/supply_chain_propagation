"""
src/evaluation/metrics.py
─────────────────────────
Comprehensive evaluation metrics for supply chain risk prediction.

Standard metrics:
  - AUC-ROC
  - F1 (macro + binary)
  - Precision / Recall
  - Average Precision (AP)
  - Confusion matrix components

Temporal metrics:
  - Per-timestep AUC: AUC at each point in the propagation timeline
  - Early detection score: earliest timestep where TPR > 0.8

All functions accept numpy arrays and return plain dicts for easy serialisation.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import numpy as np
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from src.utils.logger import get_logger

log = get_logger(__name__)


def compute_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float = 0.5,
    prefix: str = "",
) -> Dict[str, float]:
    """
    Compute a complete set of binary classification metrics.

    Parameters
    ----------
    y_true : np.ndarray
        Ground-truth binary labels (0 or 1).
    y_prob : np.ndarray
        Predicted probabilities in [0, 1].
    threshold : float
        Decision threshold for converting probs → binary predictions.
    prefix : str
        Optional prefix for metric keys (e.g., 'val_', 'test_').

    Returns
    -------
    Dict[str, float]
        Metric name → value mapping.
    """
    y_pred = (y_prob >= threshold).astype(int)

    # Guard against degenerate labels
    if len(np.unique(y_true)) < 2:
        log.warning("Only one class present in y_true — AUC undefined.")
        auc = 0.5
        ap = float(np.mean(y_prob[y_true == 1])) if y_true.sum() > 0 else 0.5
    else:
        auc = float(roc_auc_score(y_true, y_prob))
        ap = float(average_precision_score(y_true, y_prob))

    f1_bin = float(f1_score(y_true, y_pred, zero_division=0))
    f1_mac = float(f1_score(y_true, y_pred, average="macro", zero_division=0))
    prec = float(precision_score(y_true, y_pred, zero_division=0))
    rec = float(recall_score(y_true, y_pred, zero_division=0))

    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()

    metrics = {
        f"{prefix}auc_roc": round(auc, 4),
        f"{prefix}average_precision": round(ap, 4),
        f"{prefix}f1": round(f1_bin, 4),
        f"{prefix}f1_macro": round(f1_mac, 4),
        f"{prefix}precision": round(prec, 4),
        f"{prefix}recall": round(rec, 4),
        f"{prefix}tp": int(tp),
        f"{prefix}fp": int(fp),
        f"{prefix}tn": int(tn),
        f"{prefix}fn": int(fn),
        f"{prefix}support": int(len(y_true)),
        f"{prefix}pos_rate": round(float(y_true.mean()), 4),
    }
    return metrics


def compute_temporal_metrics(
    y_true_per_t: List[np.ndarray],
    y_prob_per_t: List[np.ndarray],
    tpr_threshold: float = 0.8,
) -> Dict[str, object]:
    """
    Compute per-timestep metrics and early detection score.

    Parameters
    ----------
    y_true_per_t : List[np.ndarray]
        List of T ground-truth arrays, each shape (N_samples,).
    y_prob_per_t : List[np.ndarray]
        List of T probability arrays, each shape (N_samples,).
    tpr_threshold : float
        TPR (recall) threshold for early detection score.

    Returns
    -------
    Dict[str, object]
        {
          "per_step_auc": List[float],      # AUC at each timestep
          "per_step_f1": List[float],
          "per_step_recall": List[float],
          "early_detection_step": int | None,
          "mean_auc": float,
        }
    """
    T = len(y_true_per_t)
    per_step_auc = []
    per_step_f1 = []
    per_step_recall = []
    early_detection_step = None

    for t in range(T):
        yt = y_true_per_t[t]
        yp = y_prob_per_t[t]
        ypred = (yp >= 0.5).astype(int)

        if len(np.unique(yt)) < 2:
            auc_t = 0.5
        else:
            auc_t = float(roc_auc_score(yt, yp))

        rec_t = float(recall_score(yt, ypred, zero_division=0))
        f1_t = float(f1_score(yt, ypred, zero_division=0))

        per_step_auc.append(round(auc_t, 4))
        per_step_f1.append(round(f1_t, 4))
        per_step_recall.append(round(rec_t, 4))

        # Early detection: first t where recall >= threshold
        if early_detection_step is None and rec_t >= tpr_threshold:
            early_detection_step = t

    result = {
        "per_step_auc": per_step_auc,
        "per_step_f1": per_step_f1,
        "per_step_recall": per_step_recall,
        "early_detection_step": early_detection_step,
        "mean_auc": round(float(np.mean(per_step_auc)), 4),
        "T": T,
    }
    log.info(
        f"Temporal metrics: mean_auc={result['mean_auc']:.4f}, "
        f"early_detection_step={early_detection_step}"
    )
    return result
