"""
src/training/trainer.py
───────────────────────
Unified training loop for all PyTorch-based models (GAT, TemporalGNN, LSTM).
Handles the RF baseline separately through its sklearn .fit() interface.

Features:
  - Configurable from config.yaml
  - Early stopping with patience
  - LR scheduler (StepLR)
  - Model checkpointing (best val AUC)
  - Class imbalance handling via pos_weight in BCEWithLogitsLoss
  - Supports both static (Data) and temporal (List[Data]) sequences
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import torch
import torch.nn as nn
from omegaconf import DictConfig
from sklearn.metrics import roc_auc_score
from torch_geometric.data import Data

from src.data.graph_dataset import split_dataset
from src.data.supply_chain_graph import SupplyChainGraphBuilder
from src.evaluation.metrics import compute_metrics
from src.models.model_registry import get_device, get_model
from src.models.rf_baseline import RandomForestRiskBaseline
from src.simulation.disruption_simulator import DisruptionSimulator
from src.simulation.propagation_engine import PropagationEngine
from src.utils.io_utils import load_config, save_checkpoint, save_object
from src.utils.logger import get_logger

log = get_logger(__name__)


class Trainer:
    """
    Unified trainer for GAT, TemporalGNN, LSTM (PyTorch) and RF (sklearn).

    Parameters
    ----------
    cfg : DictConfig
        Full project config.
    model_name : str
        One of 'gat', 'temporal_gnn', 'lstm', 'rf'.
    """

    def __init__(self, cfg: DictConfig, model_name: str = "gat") -> None:
        self.cfg = cfg
        self.model_name = model_name
        self.train_cfg = cfg.training
        self.device = get_device()

        # Paths
        self.ckpt_dir = Path(cfg.paths.checkpoints)
        self.ckpt_dir.mkdir(parents=True, exist_ok=True)
        self.ckpt_path = self.ckpt_dir / f"{model_name}_best.pt"

    def run(self) -> Dict[str, float]:
        """
        Full training pipeline:
          1. Build supply chain graph
          2. Simulate dataset
          3. Split train/val/test
          4. Train model
          5. Evaluate on test set

        Returns
        -------
        Dict[str, float]
            Test set metrics.
        """
        log.info(f"=== Training pipeline: model={self.model_name} ===")

        # ── 1. Build graph ─────────────────────────────────────────────────────
        builder = SupplyChainGraphBuilder(self.cfg)
        G = builder.build()
        base_pyg = builder.to_pyg(G)

        # Determine feature dim (node features may include temporal augmentation)
        node_feat_dim = base_pyg.x.shape[1]  # base: 8 features
        edge_feat_dim = base_pyg.edge_attr.shape[1] if base_pyg.edge_attr is not None else None

        # ── 2. Simulate dataset ────────────────────────────────────────────────
        simulator = DisruptionSimulator(self.cfg)
        engine = PropagationEngine(self.cfg)
        num_scenarios = int(self.cfg.simulation.num_scenarios)

        log.info(f"Generating {num_scenarios} simulation scenarios...")
        sequences = engine.generate_dataset(G, base_pyg, simulator, num_scenarios)

        # ── 3. Split ───────────────────────────────────────────────────────────
        train_seqs, val_seqs, test_seqs = split_dataset(
            sequences,
            val_ratio=self.train_cfg.val_split,
            test_ratio=self.train_cfg.test_split,
            seed=self.cfg.project.seed,
        )

        # ── 4. RF special path ─────────────────────────────────────────────────
        if self.model_name == "rf":
            return self._train_rf(train_seqs, val_seqs, test_seqs)

        # ── 5. PyTorch path ────────────────────────────────────────────────────
        # Adjust in_channels: temporal snapshots have x_dim = base_node_feat + 1 (risk appended)
        snapshot_feat_dim = sequences[0][0].x.shape[1]  # should be node_feat_dim + 1
        model = get_model(
            self.model_name, self.cfg,
            in_channels=snapshot_feat_dim,
            edge_dim=edge_feat_dim,
        ).to(self.device)

        # Compute pos_weight for class imbalance
        all_labels = torch.cat([seq[-1].y for seq in train_seqs])
        pos_rate = all_labels.float().mean().item()
        pos_weight = torch.tensor(
            [(1.0 - pos_rate) / (pos_rate + 1e-9)],
            device=self.device,
        )
        criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

        optimizer = torch.optim.Adam(
            model.parameters(),
            lr=self.train_cfg.learning_rate,
            weight_decay=self.train_cfg.weight_decay,
        )
        scheduler = torch.optim.lr_scheduler.StepLR(
            optimizer,
            step_size=self.train_cfg.lr_scheduler_step,
            gamma=self.train_cfg.lr_scheduler_gamma,
        )

        best_val_auc = 0.0
        patience_counter = 0

        for epoch in range(1, self.train_cfg.epochs + 1):
            train_loss = self._train_epoch(model, train_seqs, criterion, optimizer)
            val_auc = self._validate(model, val_seqs)
            scheduler.step()

            if epoch % 10 == 0 or epoch == 1:
                log.info(
                    f"Epoch {epoch:03d}/{self.train_cfg.epochs} | "
                    f"loss={train_loss:.4f} | val_auc={val_auc:.4f} | "
                    f"lr={scheduler.get_last_lr()[0]:.6f}"
                )

            if val_auc > best_val_auc:
                best_val_auc = val_auc
                patience_counter = 0
                save_checkpoint(
                    model, optimizer, epoch,
                    {"val_auc": val_auc},
                    self.ckpt_path,
                )
            else:
                patience_counter += 1
                if patience_counter >= self.train_cfg.patience:
                    log.info(f"Early stopping at epoch {epoch}")
                    break

        log.info(f"Best val AUC: {best_val_auc:.4f}")

        # ── 6. Test evaluation ─────────────────────────────────────────────────
        # Reload best checkpoint
        from src.utils.io_utils import load_checkpoint
        load_checkpoint(model, self.ckpt_path, device=self.device)

        test_metrics = self._evaluate(model, test_seqs)
        log.info(f"Test metrics: {test_metrics}")
        return test_metrics

    # ─── Training helpers ─────────────────────────────────────────────────────

    def _train_epoch(
        self,
        model: nn.Module,
        sequences: List[List[Data]],
        criterion: nn.Module,
        optimizer: torch.optim.Optimizer,
    ) -> float:
        """Run one epoch of training, returns mean loss."""
        model.train()
        total_loss = 0.0

        for seq in sequences:
            # Move sequence to device
            seq_dev = [self._to_device(s) for s in seq]

            optimizer.zero_grad()

            if self.model_name == "gat":
                # Static: use last snapshot only
                logits, _ = model.forward(seq_dev[-1])
            elif self.model_name == "temporal_gnn":
                logits = model.forward(seq_dev)
            elif self.model_name == "lstm":
                logits = model.forward_from_sequence(seq_dev)
            else:
                continue

            y = seq_dev[-1].y.float().unsqueeze(1)  # (N, 1)
            loss = criterion(logits, y)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            total_loss += loss.item()

        return total_loss / max(len(sequences), 1)

    def _validate(self, model: nn.Module, sequences: List[List[Data]]) -> float:
        """Compute validation AUC."""
        model.eval()
        all_probs, all_labels = [], []
        with torch.no_grad():
            for seq in sequences:
                seq_dev = [self._to_device(s) for s in seq]
                if self.model_name == "gat":
                    logits, _ = model.forward(seq_dev[-1])
                elif self.model_name == "temporal_gnn":
                    logits = model.forward(seq_dev)
                elif self.model_name == "lstm":
                    logits = model.forward_from_sequence(seq_dev)
                else:
                    continue
                probs = torch.sigmoid(logits).squeeze(-1).cpu().numpy()
                labels = seq_dev[-1].y.cpu().numpy()
                all_probs.append(probs)
                all_labels.append(labels)

        y_prob = np.concatenate(all_probs)
        y_true = np.concatenate(all_labels)
        if y_true.sum() == 0 or y_true.sum() == len(y_true):
            return 0.5  # degenerate case
        return float(roc_auc_score(y_true, y_prob))

    def _evaluate(self, model: nn.Module, sequences: List[List[Data]]) -> Dict[str, float]:
        """Compute full test metrics."""
        model.eval()
        all_probs, all_labels = [], []
        with torch.no_grad():
            for seq in sequences:
                seq_dev = [self._to_device(s) for s in seq]
                if self.model_name == "gat":
                    logits, _ = model.forward(seq_dev[-1])
                elif self.model_name == "temporal_gnn":
                    logits = model.forward(seq_dev)
                elif self.model_name == "lstm":
                    logits = model.forward_from_sequence(seq_dev)
                else:
                    continue
                probs = torch.sigmoid(logits).squeeze(-1).cpu().numpy()
                labels = seq_dev[-1].y.cpu().numpy()
                all_probs.append(probs)
                all_labels.append(labels)

        y_prob = np.concatenate(all_probs)
        y_true = np.concatenate(all_labels)
        return compute_metrics(y_true, y_prob)

    def _train_rf(
        self,
        train_seqs: List[List[Data]],
        val_seqs: List[List[Data]],
        test_seqs: List[List[Data]],
    ) -> Dict[str, float]:
        """Train Random Forest baseline."""
        rf = get_model("rf", self.cfg)
        rf.fit(train_seqs)
        save_object(rf, self.ckpt_dir / "rf_model.pkl")

        y_prob, y_true = rf.predict_proba_from_sequences(test_seqs)
        metrics = compute_metrics(y_true, y_prob)
        log.info(f"RF test metrics: {metrics}")
        return metrics

    def _to_device(self, data: Data) -> Data:
        """Move a PyG Data object to the target device."""
        return data.to(self.device)
