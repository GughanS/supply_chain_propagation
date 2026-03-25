"""
src/dashboard/app.py
─────────────────────
Streamlit interactive dashboard for Dynamic Supply Chain Risk Propagation.

Features:
  - Sidebar: scenario selector, model selector, time slider
  - Tab 1 — Live Graph    : Plotly risk graph, animated step-by-step
  - Tab 2 — Risk Timeline : Line chart + heatmap of propagation
  - Tab 3 — Explainability: Top contributing nodes per target node
  - Tab 4 — Business Impact: Cost/delay breakdown per node
  - Tab 5 — Model Compare : AUC/F1/Precision comparison table + chart

Run:
    streamlit run src/dashboard/app.py
"""

from __future__ import annotations

import time
from typing import Any, Dict, List, Optional

import numpy as np
import requests
import streamlit as st

from src.dashboard.visualizations import (
    plot_business_impact,
    plot_model_comparison,
    plot_risk_heatmap,
    plot_risk_timeline,
    plot_supply_chain_graph,
)
from src.data.supply_chain_graph import SupplyChainGraphBuilder
from src.simulation.propagation_engine import PropagationEngine
from src.simulation.scenario_library import get_scenario
from src.utils.io_utils import load_config

# ─── Page config ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Supply Chain Risk GNN",
    page_icon="🏭",
    layout="wide",
    initial_sidebar_state="expanded",
)

_CUSTOM_CSS = """
<style>
  .stApp { background-color: #0f1117; color: #fafafa; }
  .metric-card {
    background: #1e2130; border-radius: 10px; padding: 12px;
    border-left: 4px solid #e74c3c;
  }
  .risk-critical { color: #8e44ad; font-weight: bold; }
  .risk-high     { color: #e74c3c; font-weight: bold; }
  .risk-medium   { color: #f39c12; }
  .risk-low      { color: #2ecc71; }
</style>
"""
st.markdown(_CUSTOM_CSS, unsafe_allow_html=True)


# ─── Config and state ─────────────────────────────────────────────────────────
@st.cache_resource
def _get_cfg():
    return load_config("config/config.yaml")


@st.cache_resource
def _get_graph(_cfg):
    builder = SupplyChainGraphBuilder(_cfg)
    G = builder.build()
    base_pyg = builder.to_pyg(G)
    return G, base_pyg


def _run_simulation(scenario_name: str, cfg) -> Dict:
    """Run disruption simulation locally (no API required)."""
    G, base_pyg = _get_graph(cfg)
    scenario_fn = get_scenario(scenario_name, cfg)
    events = scenario_fn(G)
    engine = PropagationEngine(cfg)
    risk_snapshots, pyg_snaps = engine.run(G, events, base_pyg=base_pyg)
    return {
        "G": G,
        "base_pyg": base_pyg,
        "risk_snapshots": risk_snapshots,
        "pyg_snaps": pyg_snaps,
        "events": events,
    }


# ─── Main UI ──────────────────────────────────────────────────────────────────
def main():
    cfg = _get_cfg()

    # ── Sidebar ────────────────────────────────────────────────────────────────
    with st.sidebar:
        st.image("https://img.icons8.com/fluency/96/000000/supply-chain.png", width=60)
        st.title("Supply Chain GNN")
        st.caption("Dynamic Risk Propagation")
        st.divider()

        scenario = st.selectbox(
            "🚨 Disruption Scenario",
            ["port_disruption", "supplier_cascade", "demand_spike", "weather_event"],
            index=0,
        )
        model_choice = st.selectbox(
            "🧠 Prediction Model",
            ["gat", "temporal_gnn", "lstm"],
            index=0,
        )

        run_btn = st.button("▶  Run Simulation", type="primary", use_container_width=True)
        animate_btn = st.button("🎬  Animate Propagation", use_container_width=True)
        st.divider()

        api_url = cfg.dashboard.api_url
        api_alive = False
        try:
            resp = requests.get(f"{api_url}/health", timeout=1.5)
            api_alive = resp.status_code == 200
        except Exception:
            pass

        if api_alive:
            st.success("🟢 API Online")
        else:
            st.warning("🟡 API Offline (using local mode)")

    # ── Session state ─────────────────────────────────────────────────────────
    if "sim_result" not in st.session_state:
        st.session_state.sim_result = None
    if "timestep" not in st.session_state:
        st.session_state.timestep = 0

    if run_btn:
        with st.spinner(f"Running '{scenario}' scenario..."):
            st.session_state.sim_result = _run_simulation(scenario, cfg)
            st.session_state.timestep = 0
        st.success("Simulation complete!")

    # ── Header metrics ─────────────────────────────────────────────────────────
    st.title("🏭 Supply Chain Risk Propagation Dashboard")

    sim = st.session_state.sim_result
    if sim:
        risk_snap = sim["risk_snapshots"]
        T = len(risk_snap)
        final_risk = risk_snap[-1]
        n_critical = int((final_risk >= 0.75).sum())
        n_at_risk = int((final_risk >= 0.5).sum())
        mean_risk = float(final_risk.mean())

        col1, col2, col3, col4 = st.columns(4)
        col1.metric("Scenario", scenario.replace("_", " ").title())
        col2.metric("Nodes at Risk", n_at_risk, delta=f"{n_at_risk}/{len(final_risk)}")
        col3.metric("Critical Nodes", n_critical, delta_color="inverse")
        col4.metric("Mean Final Risk", f"{mean_risk:.3f}")

    st.divider()

    # ── Tabs ───────────────────────────────────────────────────────────────────
    tabs = st.tabs(["📊 Live Graph", "📈 Risk Timeline", "🔍 Explainability",
                    "💰 Business Impact", "⚖️ Model Compare"])

    # ── Tab 1: Live Graph ─────────────────────────────────────────────────────
    with tabs[0]:
        if sim is None:
            st.info("Run a simulation to see the risk graph.")
        else:
            G = sim["G"]
            risk_snaps = sim["risk_snapshots"]
            T = len(risk_snaps)

            col_slider, col_info = st.columns([3, 1])
            with col_slider:
                t = st.slider(
                    "Timestep",
                    min_value=0, max_value=T - 1,
                    value=st.session_state.timestep,
                    key="ts_slider",
                )
                st.session_state.timestep = t

            with col_info:
                r = risk_snaps[t]
                st.metric("Mean Risk", f"{r.mean():.3f}")
                st.metric("Max Risk", f"{r.max():.3f}")

            node_ids = list(G.nodes())
            fig = plot_supply_chain_graph(
                G,
                risk_scores=risk_snaps[t],
                node_ids=[str(n) for n in node_ids],
                title=f"Risk Propagation — t={t}  ({scenario})",
            )
            st.plotly_chart(fig, use_container_width=True)

            # Animation
            if animate_btn:
                placeholder = st.empty()
                for ti in range(T):
                    with placeholder.container():
                        fig_a = plot_supply_chain_graph(
                            G,
                            risk_scores=risk_snaps[ti],
                            node_ids=[str(n) for n in node_ids],
                            title=f"Propagating... t={ti}/{T-1}",
                        )
                        st.plotly_chart(fig_a, use_container_width=True)
                    time.sleep(cfg.dashboard.animation_delay_ms / 1000)

    # ── Tab 2: Risk Timeline ──────────────────────────────────────────────────
    with tabs[1]:
        if sim is None:
            st.info("Run a simulation to see the risk timeline.")
        else:
            risk_snaps = sim["risk_snapshots"]
            T = len(risk_snaps)

            snapshots_json = [
                {
                    "t": t,
                    "mean_risk": float(risk_snaps[t].mean()),
                    "max_risk": float(risk_snaps[t].max()),
                    "nodes_at_risk": int((risk_snaps[t] >= 0.5).sum()),
                }
                for t in range(T)
            ]
            fig_line = plot_risk_timeline(snapshots_json)
            st.plotly_chart(fig_line, use_container_width=True)

            # Heatmap (sample up to 30 nodes for readability)
            risk_matrix = np.stack(risk_snaps, axis=0)  # (T, N)
            N = risk_matrix.shape[1]
            max_display = min(N, 30)
            fig_heat = plot_risk_heatmap(
                risk_matrix[:, :max_display],
                node_labels=[str(i) for i in range(max_display)],
            )
            st.plotly_chart(fig_heat, use_container_width=True)

    # ── Tab 3: Explainability ─────────────────────────────────────────────────
    with tabs[2]:
        st.subheader("GAT Attention-Based Node Influence")
        if sim is None:
            st.info("Run a simulation to enable explainability.")
        elif not api_alive:
            st.warning(
                "⚠️ Explainability requires the API to be running.\n\n"
                "Start it with:\n```\nuvicorn src.api.main:app --port 8000\n```"
            )
        else:
            snap = sim["pyg_snaps"][-1]
            nodes = sim["G"].nodes()
            node_ids = [str(n) for n in nodes]

            try:
                payload = {
                    "nodes": [
                        {
                            "node_id": str(n),
                            "node_type": sim["G"].nodes[n].get("type", "supplier"),
                            "capacity": float(sim["G"].nodes[n].get("capacity", 500)),
                            "reliability": float(sim["G"].nodes[n].get("reliability", 0.85)),
                            "lead_time_days": float(sim["G"].nodes[n].get("lead_time_days", 5)),
                            "geo_risk": float(sim["G"].nodes[n].get("geo_risk", 0.1)),
                            "utilisation": float(sim["G"].nodes[n].get("utilisation", 0.6)),
                        }
                        for n in sim["G"].nodes()
                    ],
                    "edges": [
                        {
                            "src_id": str(u),
                            "dst_id": str(v),
                            "weight": float(attr.get("weight", 0.5)),
                            "transport_mode": attr.get("transport_mode", "road"),
                            "lead_time_days": float(attr.get("lead_time_days", 5)),
                            "reliability": float(attr.get("reliability", 0.8)),
                        }
                        for u, v, attr in sim["G"].edges(data=True)
                    ],
                    "model_name": "gat",
                }
                with st.spinner("Fetching attention weights from API..."):
                    resp = requests.post(f"{api_url}/explain", json=payload, timeout=30)
                    data = resp.json()

                global_top = data.get("global_top_nodes", [])
                if global_top:
                    st.subheader("🔥 Top Globally Influential Nodes")
                    cols = st.columns(min(5, len(global_top)))
                    for i, node in enumerate(global_top[:5]):
                        with cols[i]:
                            st.metric(
                                label=node["node_id"],
                                value=f'{node["risk_score"]:.3f}',
                                help=f"Risk score",
                            )

                st.subheader("Per-Node Influence Breakdown")
                target_node = st.selectbox("Select node", [n["node_id"] for n in data["nodes"]])
                node_data = next(n for n in data["nodes"] if n["node_id"] == target_node)
                st.write(f"**Risk Score:** {node_data['risk_score']:.4f}")
                if node_data["top_neighbors"]:
                    st.write("**Top contributing neighbors:**")
                    st.dataframe(node_data["top_neighbors"], use_container_width=True)
                else:
                    st.info("No incoming edges for this node.")
            except Exception as e:
                st.error(f"API call failed: {e}")

    # ── Tab 4: Business Impact ────────────────────────────────────────────────
    with tabs[3]:
        st.subheader("💰 Business Impact Estimation")
        if sim is None:
            st.info("Run a simulation first.")
        else:
            from src.business.business_impact import BusinessImpactCalculator
            calc = BusinessImpactCalculator(cfg)
            final_risk = sim["risk_snapshots"][-1]
            node_ids_list = [str(n) for n in sim["G"].nodes()]
            portfolio = calc.compute_portfolio_impact(node_ids_list, final_risk)

            s = portfolio["summary"]
            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Total Cost", f"${s['total_cost_usd']:,.0f}")
            c2.metric("Max Delay", f"{s['max_delay_hours']:.0f} hrs")
            c3.metric("Critical Nodes", s["critical_nodes"])
            c4.metric("Mean SLA Degrad.", f"{s['mean_sla_degradation_pct']:.1f}%")

            fig_cost = plot_business_impact(portfolio["nodes"], top_n=20)
            st.plotly_chart(fig_cost, use_container_width=True)

            with st.expander("📋 Full Node Impact Table"):
                st.dataframe(portfolio["nodes"], use_container_width=True)

    # ── Tab 5: Model Compare ──────────────────────────────────────────────────
    with tabs[4]:
        st.subheader("⚖️ Model Performance Comparison")

        report_path = "data/reports/metrics.json"
        try:
            import json
            with open(report_path) as f:
                metrics_data = json.load(f)

            fig_compare = plot_model_comparison(metrics_data)
            st.plotly_chart(fig_compare, use_container_width=True)

            # Table
            import pandas as pd
            rows = []
            for model, m in metrics_data.items():
                rows.append({
                    "Model": model,
                    "AUC-ROC": m.get("auc_roc", "-"),
                    "F1": m.get("f1", "-"),
                    "Precision": m.get("precision", "-"),
                    "Recall": m.get("recall", "-"),
                    "Avg Precision": m.get("average_precision", "-"),
                })
            df = pd.DataFrame(rows)
            st.dataframe(df, use_container_width=True, hide_index=True)

            st.info(
                "**Why does GAT outperform baselines?**\n\n"
                "- **LSTM** ignores graph topology — it cannot propagate "
                "risk through network structure.\n"
                "- **Random Forest** uses tabular features only — no relational reasoning.\n"
                "- **GAT** uses multi-head attention to route information along "
                "supply chain edges, enabling it to detect cascade risk patterns "
                "that sequence or tabular models miss."
            )
        except FileNotFoundError:
            st.info("No metrics found. Run `python main.py evaluate` first.")
        except Exception as e:
            st.error(f"Error loading metrics: {e}")


if __name__ == "__main__":
    main()
