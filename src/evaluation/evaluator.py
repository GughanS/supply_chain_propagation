"""
src/evaluation/evaluator.py
────────────────────────────
Multi-model evaluation runner.

Compares all models (GAT, TemporalGNN, LSTM, RF) on a shared test set
and outputs:
  - Per-model metrics table (AUC, F1, Precision, Recall, AP)
  - Per-timestep AUC plots (temporal evaluation)
  - Saved PNG plots to data/reports/
  - Console-printed comparison table (tabulate)
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from omegaconf import DictConfig
from tabulate import tabulate
from torch_geometric.data import Data

from src.data.supply_chain_graph import SupplyChainGraphBuilder
from src.evaluation.metrics import compute_metrics, compute_temporal_metrics
from src.models.model_registry import get_device, get_model
from src.models.rf_baseline import RandomForestRiskBaseline
from src.simulation.disruption_simulator import DisruptionSimulator
from src.simulation.propagation_engine import PropagationEngine
from src.data.graph_dataset import split_dataset
from src.utils.io_utils import load_checkpoint, load_object, load_config
from src.utils.logger import get_logger

import torch

log = get_logger(__name__)


class Evaluator:
    """
    Runs evaluation for all models on a freshly generated test set.

    Parameters
    ----------
    cfg : DictConfig
        Full project config.
    """

    def __init__(self, cfg: DictConfig) -> None:
        self.cfg = cfg
        self.device = get_device()
        self.report_dir = Path(cfg.paths.reports)
        self.report_dir.mkdir(parents=True, exist_ok=True)
        self.ckpt_dir = Path(cfg.paths.checkpoints)

    def run(self) -> Dict[str, Dict]:
        """
        Full evaluation pipeline:
          1. Generate shared test dataset
          2. Evaluate each model
          3. Print comparison table
          4. Save plots

        Returns
        -------
        Dict[str, Dict]
            model_name → metrics dict
        """
        log.info("=== Evaluator: generating test dataset ===")

        # Build graph + dataset
        builder = SupplyChainGraphBuilder(self.cfg)
        G = builder.build()
        base_pyg = builder.to_pyg(G)

        simulator = DisruptionSimulator(self.cfg)
        engine = PropagationEngine(self.cfg)
        sequences = engine.generate_dataset(
            G, base_pyg, simulator,
            num_scenarios=int(self.cfg.simulation.num_scenarios),
        )
        _, _, test_seqs = split_dataset(
            sequences,
            val_ratio=self.cfg.training.val_split,
            test_ratio=self.cfg.training.test_split,
            seed=self.cfg.project.seed,
        )

        snapshot_feat_dim = sequences[0][0].x.shape[1]
        edge_feat_dim = (
            sequences[0][0].edge_attr.shape[1]
            if sequences[0][0].edge_attr is not None else None
        )

        all_results: Dict[str, Dict] = {}
        temporal_results: Dict[str, Dict] = {}

        model_names = ["gat", "temporal_gnn", "lstm", "rf"]
        for name in model_names:
            log.info(f"--- Evaluating: {name} ---")
            try:
                res, temp_res = self._eval_model(
                    name, test_seqs, snapshot_feat_dim, edge_feat_dim
                )
                all_results[name] = res
                temporal_results[name] = temp_res
            except FileNotFoundError as e:
                log.warning(f"Checkpoint not found for {name}: {e}. Skipping.")

        self._print_table(all_results)
        self._plot_temporal_auc(temporal_results)
        self._plot_metric_bars(all_results)

        return all_results

    def _eval_model(
        self,
        name: str,
        test_seqs: List[List[Data]],
        feat_dim: int,
        edge_dim: Optional[int],
    ) -> Tuple[Dict, Dict]:
        """Evaluate a single model. Returns (metrics, temporal_metrics)."""
        all_probs, all_labels = [], []
        per_t_probs: List[List[np.ndarray]] = []
        per_t_labels: List[List[np.ndarray]] = []

        T = len(test_seqs[0])

        if name == "rf":
            ckpt = self.ckpt_dir / "rf_model.pkl"
            rf: RandomForestRiskBaseline = load_object(ckpt)
            for seq in test_seqs:
                probs = rf.predict_proba_single(seq)
                labels = seq[-1].y.numpy()
                all_probs.append(probs)
                all_labels.append(labels)
                # Temporal: use same final prob for all steps (RF is non-temporal)
                for t in range(T):
                    if len(per_t_probs) <= t:
                        per_t_probs.append([])
                        per_t_labels.append([])
                    per_t_probs[t].append(probs)
                    per_t_labels[t].append(seq[t].y.numpy())
        else:
            ckpt = self.ckpt_dir / f"{name}_best.pt"
            model = get_model(name, self.cfg, in_channels=feat_dim, edge_dim=edge_dim).to(self.device)
            load_checkpoint(model, ckpt, device=self.device)
            model.eval()

            for seq in test_seqs:
                seq_dev = [s.to(self.device) for s in seq]
                with torch.no_grad():
                    if name == "gat":
                        # Evaluate at each timestep
                        t_probs_seq = []
                        for t, snap in enumerate(seq_dev):
                            logits, _ = model.forward(snap)
                            probs_t = torch.sigmoid(logits).squeeze(-1).cpu().numpy()
                            t_probs_seq.append(probs_t)
                            if len(per_t_probs) <= t:
                                per_t_probs.append([])
                                per_t_labels.append([])
                            per_t_probs[t].append(probs_t)
                            per_t_labels[t].append(snap.y.cpu().numpy())
                        probs = t_probs_seq[-1]
                    elif name == "temporal_gnn":
                        logits = model.forward(seq_dev)
                        probs = torch.sigmoid(logits).squeeze(-1).cpu().numpy()
                        for t in range(T):
                            if len(per_t_probs) <= t:
                                per_t_probs.append([])
                                per_t_labels.append([])
                            per_t_probs[t].append(probs)
                            per_t_labels[t].append(seq[t].y.numpy())
                    elif name == "lstm":
                        logits = model.forward_from_sequence(seq_dev)
                        probs = torch.sigmoid(logits).squeeze(-1).cpu().numpy()
                        for t in range(T):
                            if len(per_t_probs) <= t:
                                per_t_probs.append([])
                                per_t_labels.append([])
                            per_t_probs[t].append(probs)
                            per_t_labels[t].append(seq[t].y.numpy())

                labels = seq[-1].y.numpy()
                all_probs.append(probs)
                all_labels.append(labels)

        y_prob = np.concatenate(all_probs)
        y_true = np.concatenate(all_labels)
        metrics = compute_metrics(y_true, y_prob)

        # Temporal
        y_true_per_t = [np.concatenate(per_t_labels[t]) for t in range(T)]
        y_prob_per_t = [np.concatenate(per_t_probs[t]) for t in range(T)]
        temp = compute_temporal_metrics(y_true_per_t, y_prob_per_t)

        return metrics, temp

    def _print_table(self, results: Dict[str, Dict]) -> None:
        """Print a comparison table to stdout."""
        rows = []
        keys = ["auc_roc", "f1", "precision", "recall", "average_precision"]
        for model, metrics in results.items():
            row = [model] + [metrics.get(k, "-") for k in keys]
            rows.append(row)
        headers = ["Model", "AUC-ROC", "F1", "Precision", "Recall", "AP"]
        table = tabulate(rows, headers=headers, tablefmt="github", floatfmt=".4f")
        print("\n" + table + "\n")
        log.info("Comparison table printed.")

    def _plot_temporal_auc(self, temporal_results: Dict[str, Dict]) -> None:
        """Plot per-timestep AUC for each model."""
        fig, ax = plt.subplots(figsize=(10, 5))
        for name, res in temporal_results.items():
            auc_curve = res.get("per_step_auc", [])
            if auc_curve:
                ax.plot(range(len(auc_curve)), auc_curve, marker="o", label=name)
        ax.axhline(y=0.5, color="gray", linestyle="--", label="Random")
        ax.set_xlabel("Timestep t")
        ax.set_ylabel("AUC-ROC")
        ax.set_title("Per-Timestep AUC (Temporal Evaluation)")
        ax.legend()
        ax.grid(True, alpha=0.3)
        out = self.report_dir / "temporal_auc.png"
        fig.savefig(out, dpi=150, bbox_inches="tight")
        plt.close(fig)
        log.info(f"Temporal AUC plot saved → {out}")

    def _plot_metric_bars(self, results: Dict[str, Dict]) -> None:
        """Bar chart comparison across models."""
        metrics_to_plot = ["auc_roc", "f1", "precision", "recall"]
        n_metrics = len(metrics_to_plot)
        models = list(results.keys())
        x = np.arange(len(models))
        width = 0.2

        fig, ax = plt.subplots(figsize=(12, 6))
        for i, metric in enumerate(metrics_to_plot):
            vals = [results[m].get(metric, 0.0) for m in models]
            ax.bar(x + i * width, vals, width, label=metric.upper().replace("_", "-"))

        ax.set_xticks(x + width * (n_metrics - 1) / 2)
        ax.set_xticklabels(models)
        ax.set_ylim(0, 1.05)
        ax.set_ylabel("Score")
        ax.set_title("Model Comparison: Supply Chain Risk Prediction")
        ax.legend()
        ax.grid(axis="y", alpha=0.3)
        out = self.report_dir / "model_comparison.png"
        fig.savefig(out, dpi=150, bbox_inches="tight")
        plt.close(fig)
        log.info(f"Model comparison plot saved → {out}")
