"""
main.py
───────
Root CLI entry point for the Dynamic Supply Chain Risk Propagation system.

Subcommands:
  train       — Train a model (gat | temporal_gnn | lstm | rf)
  evaluate    — Run full evaluation on test set
  simulate    — Run a disruption simulation and save snapshots
  case-study  — Execute a named case study scenario
  serve       — Launch the FastAPI backend
  dashboard   — Launch the Streamlit dashboard

Usage examples:
  python main.py train --model gat
  python main.py train --model temporal_gnn
  python main.py evaluate --model gat
  python main.py simulate --scenario port_disruption
  python main.py case-study --name port_disruption
  python main.py serve
  python main.py dashboard
"""

import argparse
import subprocess
import sys

from src.utils.logger import get_logger
from src.utils.io_utils import load_config, ensure_dirs

log = get_logger(__name__)


# ─── Sub-command handlers ─────────────────────────────────────────────────────

def cmd_train(args: argparse.Namespace) -> None:
    """Train the specified model."""
    from src.training.trainer import Trainer
    cfg = load_config(args.config)
    trainer = Trainer(cfg, model_name=args.model)
    trainer.run()


def cmd_evaluate(args: argparse.Namespace) -> None:
    """Evaluate all models and print comparison table."""
    from src.evaluation.evaluator import Evaluator
    cfg = load_config(args.config)
    evaluator = Evaluator(cfg)
    evaluator.run()


def cmd_simulate(args: argparse.Namespace) -> None:
    """Run a standalone disruption simulation."""
    from src.simulation.scenario_library import get_scenario
    from src.simulation.propagation_engine import PropagationEngine
    from src.data.supply_chain_graph import SupplyChainGraphBuilder

    cfg = load_config(args.config)
    builder = SupplyChainGraphBuilder(cfg)
    G = builder.build()

    scenario_fn = get_scenario(args.scenario, cfg)
    events = scenario_fn(G)
    engine = PropagationEngine(cfg)
    risk_snapshots, pyg_snapshots = engine.run(G, events)

    log.info(
        f"Simulation '{args.scenario}' complete. "
        f"{len(pyg_snapshots)} snapshots generated."
    )
    for t, (risk_arr, snap) in enumerate(zip(risk_snapshots, pyg_snapshots)):
        mean_risk = float(risk_arr.mean())
        log.info(f"  t={t:02d} | mean_risk={mean_risk:.4f}")


def cmd_case_study(args: argparse.Namespace) -> None:
    """Execute a named case study."""
    from src.case_studies.runner import CaseStudyRunner
    cfg = load_config(args.config)
    runner = CaseStudyRunner(cfg)
    runner.run(args.name)


def cmd_serve(args: argparse.Namespace) -> None:
    """Launch the FastAPI backend via uvicorn."""
    cfg = load_config(args.config)
    host = cfg.api.host
    port = cfg.api.port
    log.info(f"Starting API server at http://{host}:{port}")
    subprocess.run(
        [
            sys.executable, "-m", "uvicorn",
            "src.api.main:app",
            "--host", host,
            "--port", str(port),
            "--reload",
        ],
        check=True,
    )


def cmd_dashboard(args: argparse.Namespace) -> None:
    """Launch the Streamlit dashboard."""
    log.info("Starting Streamlit dashboard...")
    subprocess.run(
        [sys.executable, "-m", "streamlit", "run", "src/dashboard/app.py"],
        check=True,
    )


# ─── Argument parser ──────────────────────────────────────────────────────────

def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="supply_chain_gnn",
        description="Dynamic Supply Chain Risk Propagation using GNNs",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--config",
        default="config/config.yaml",
        help="Path to YAML config file (default: config/config.yaml)",
    )

    subparsers = parser.add_subparsers(dest="command", required=True)

    # train
    p_train = subparsers.add_parser("train", help="Train a model")
    p_train.add_argument(
        "--model",
        choices=["gat", "temporal_gnn", "lstm", "rf"],
        default="gat",
        help="Model to train (default: gat)",
    )

    # evaluate
    subparsers.add_parser("evaluate", help="Evaluate all models")

    # simulate
    p_sim = subparsers.add_parser("simulate", help="Run a disruption simulation")
    p_sim.add_argument(
        "--scenario",
        choices=["port_disruption", "supplier_cascade", "demand_spike", "weather_event"],
        default="port_disruption",
        help="Disruption scenario name",
    )

    # case-study
    p_cs = subparsers.add_parser("case-study", help="Run a case study pipeline")
    p_cs.add_argument(
        "--name",
        choices=["port_disruption", "supplier_cascade"],
        default="port_disruption",
    )

    # serve
    subparsers.add_parser("serve", help="Launch FastAPI server")

    # dashboard
    subparsers.add_parser("dashboard", help="Launch Streamlit dashboard")

    return parser


# ─── Entry point ──────────────────────────────────────────────────────────────

def main() -> None:
    """Parse arguments and dispatch to the appropriate command handler."""
    # Ensure essential directories exist
    ensure_dirs("data/raw", "data/processed", "data/checkpoints", "data/reports", "logs")

    parser = build_parser()
    args = parser.parse_args()

    dispatch = {
        "train": cmd_train,
        "evaluate": cmd_evaluate,
        "simulate": cmd_simulate,
        "case-study": cmd_case_study,
        "serve": cmd_serve,
        "dashboard": cmd_dashboard,
    }

    handler = dispatch.get(args.command)
    if handler:
        handler(args)
    else:
        parser.print_help()
        sys.exit(1)


if __name__ == "__main__":
    main()
