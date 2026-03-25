"""
src/case_studies/runner.py
──────────────────────────
Reproducible case study pipeline runner.

For a given scenario:
  1. Build the supply chain graph
  2. Run the named disruption scenario via PropagationEngine
  3. Optionally load a trained model and compare predicted vs simulated risk
  4. Generate a Markdown report with metrics and summary
  5. Save risk heatmap + timeline plots to data/reports/

Usage:
    python main.py case-study --name port_disruption
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from omegaconf import DictConfig

from src.data.supply_chain_graph import SupplyChainGraphBuilder
from src.evaluation.metrics import compute_metrics
from src.models.model_registry import get_device, get_model
from src.simulation.propagation_engine import PropagationEngine
from src.simulation.scenario_library import get_scenario
from src.utils.io_utils import load_checkpoint
from src.utils.logger import get_logger

import torch

log = get_logger(__name__)


class CaseStudyRunner:
    """
    Runs and reports a named case study scenario.

    Parameters
    ----------
    cfg : DictConfig
        Full project config.
    """

    def __init__(self, cfg: DictConfig) -> None:
        self.cfg = cfg
        self.report_dir = Path(cfg.paths.reports)
        self.report_dir.mkdir(parents=True, exist_ok=True)
        self.device = get_device()

    def run(self, scenario_name: str) -> Dict[str, Any]:
        """
        Execute the case study end-to-end.

        Parameters
        ----------
        scenario_name : str
            Registered scenario name.

        Returns
        -------
        Dict[str, Any]
            Summary report dict.
        """
        log.info(f"=== Case Study: {scenario_name} ===")

        # ── 1. Build graph ─────────────────────────────────────────────────────
        builder = SupplyChainGraphBuilder(self.cfg)
        G = builder.build()
        base_pyg = builder.to_pyg(G)

        # ── 2. Run scenario ────────────────────────────────────────────────────
        scenario_fn = get_scenario(scenario_name, self.cfg)
        events = scenario_fn(G)
        engine = PropagationEngine(self.cfg)
        risk_snapshots, pyg_snaps = engine.run(G, events, base_pyg=base_pyg)

        risk_matrix = np.stack(risk_snapshots, axis=0)  # (T, N)
        T, N = risk_matrix.shape
        final_risk = risk_matrix[-1]

        # ── 3. Model prediction comparison ────────────────────────────────────
        snap_feat_dim = pyg_snaps[0].x.shape[1]
        edge_feat_dim = (
            pyg_snaps[0].edge_attr.shape[1]
            if pyg_snaps[0].edge_attr is not None else None
        )
        y_true = (final_risk >= self.cfg.simulation.risk_threshold).astype(int)
        predictions: Dict[str, np.ndarray] = {}

        for model_name in ["gat", "temporal_gnn", "lstm"]:
            ckpt = Path(self.cfg.paths.checkpoints) / f"{model_name}_best.pt"
            if not ckpt.exists():
                log.warning(f"Checkpoint for '{model_name}' not found — skipping.")
                continue
            model = get_model(model_name, self.cfg,
                              in_channels=snap_feat_dim,
                              edge_dim=edge_feat_dim).to(self.device)
            load_checkpoint(model, ckpt, device=self.device)
            model.eval()
            with torch.no_grad():
                snaps_dev = [s.to(self.device) for s in pyg_snaps]
                if model_name == "gat":
                    logits, _ = model.forward(snaps_dev[-1])
                elif model_name == "temporal_gnn":
                    logits = model.forward(snaps_dev)
                elif model_name == "lstm":
                    logits = model.forward_from_sequence(snaps_dev)
            probs = torch.sigmoid(logits).squeeze(-1).cpu().numpy()
            predictions[model_name] = probs
            m = compute_metrics(y_true, probs)
            log.info(f"  {model_name}: AUC={m['auc_roc']:.3f}, F1={m['f1']:.3f}")

        # ── 4. Save plots ──────────────────────────────────────────────────────
        self._save_heatmap(risk_matrix, scenario_name)
        self._save_timeline(risk_matrix, scenario_name)

        # ── 5. Build report ────────────────────────────────────────────────────
        report = {
            "scenario": scenario_name,
            "T": T,
            "N": N,
            "events": [
                {
                    "type": e.event_type,
                    "nodes": [str(n) for n in e.seed_nodes],
                    "severity": round(e.severity, 4),
                    "delay_hours": e.estimated_delay_hours,
                }
                for e in events
            ],
            "final_risk_stats": {
                "mean": round(float(final_risk.mean()), 4),
                "max": round(float(final_risk.max()), 4),
                "nodes_at_risk": int((final_risk >= 0.5).sum()),
                "critical_nodes": int((final_risk >= 0.75).sum()),
            },
            "model_predictions": {
                m: {
                    "auc_roc": compute_metrics(y_true, p)["auc_roc"],
                    "f1": compute_metrics(y_true, p)["f1"],
                }
                for m, p in predictions.items()
            },
        }

        report_json = self.report_dir / f"case_study_{scenario_name}.json"
        with open(report_json, "w") as f:
            json.dump(report, f, indent=2)
        log.info(f"Case study report saved → {report_json}")

        self._generate_markdown(report, scenario_name)
        return report

    def _save_heatmap(self, risk_matrix: np.ndarray, name: str) -> None:
        T, N_full = risk_matrix.shape
        N = min(N_full, 40)
        fig, ax = plt.subplots(figsize=(14, 5))
        im = ax.imshow(risk_matrix[:, :N], aspect="auto", cmap="RdYlGn_r",
                       vmin=0, vmax=1, interpolation="nearest")
        ax.set_xlabel("Node Index")
        ax.set_ylabel("Timestep")
        ax.set_title(f"Risk Heatmap — {name}")
        plt.colorbar(im, ax=ax, label="Risk Score")
        path = self.report_dir / f"heatmap_{name}.png"
        fig.savefig(path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        log.info(f"Heatmap saved → {path}")

    def _save_timeline(self, risk_matrix: np.ndarray, name: str) -> None:
        T = risk_matrix.shape[0]
        t_axis = list(range(T))
        means = risk_matrix.mean(axis=1)
        maxs = risk_matrix.max(axis=1)

        fig, ax = plt.subplots(figsize=(10, 4))
        ax.plot(t_axis, means, label="Mean Risk", color="#e74c3c", linewidth=2, marker="o")
        ax.plot(t_axis, maxs, label="Max Risk", color="#8e44ad",
                linewidth=2, linestyle="--", marker="s")
        ax.axhline(y=0.5, color="gray", linestyle=":", label="Threshold")
        ax.fill_between(t_axis, means, alpha=0.15, color="#e74c3c")
        ax.set_xlabel("Timestep")
        ax.set_ylabel("Risk Score")
        ax.set_title(f"Risk Propagation Timeline — {name}")
        ax.legend()
        ax.grid(True, alpha=0.3)
        path = self.report_dir / f"timeline_{name}.png"
        fig.savefig(path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        log.info(f"Timeline saved → {path}")

    def _generate_markdown(self, report: Dict, name: str) -> None:
        md_lines = [
            f"# Case Study: {name.replace('_', ' ').title()}",
            "",
            f"**Timesteps:** {report['T']}  |  **Nodes:** {report['N']}",
            "",
            "## Disruption Events",
            "",
        ]
        for ev in report["events"]:
            md_lines.append(
                f"- **{ev['type']}** → Nodes {ev['nodes']}, "
                f"severity={ev['severity']}, delay={ev['delay_hours']:.0f}h"
            )
        md_lines += [
            "",
            "## Final Risk Statistics",
            "",
            f"| Metric | Value |",
            f"|---|---|",
            f"| Mean Risk | {report['final_risk_stats']['mean']:.4f} |",
            f"| Max Risk | {report['final_risk_stats']['max']:.4f} |",
            f"| Nodes at Risk (≥0.5) | {report['final_risk_stats']['nodes_at_risk']} |",
            f"| Critical Nodes (≥0.75) | {report['final_risk_stats']['critical_nodes']} |",
            "",
            "## Model Predictions vs Simulation",
            "",
            "| Model | AUC-ROC | F1 |",
            "|---|---|---|",
        ]
        for mname, m in report["model_predictions"].items():
            md_lines.append(f"| {mname} | {m['auc_roc']:.4f} | {m['f1']:.4f} |")
        md_lines += [
            "",
            "## Plots",
            "",
            f"![Risk Heatmap](heatmap_{name}.png)",
            f"![Risk Timeline](timeline_{name}.png)",
        ]
        path = self.report_dir / f"case_study_{name}.md"
        with open(path, "w") as f:
            f.write("\n".join(md_lines))
        log.info(f"Markdown report saved → {path}")
