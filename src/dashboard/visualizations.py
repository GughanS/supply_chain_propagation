"""
src/dashboard/visualizations.py
────────────────────────────────
Plotly-based interactive visualization helpers for the Streamlit dashboard.

Functions:
  - plot_supply_chain_graph()  : Interactive Plotly network graph with risk coloring
  - plot_risk_timeline()       : Line chart of mean risk over T timesteps
  - plot_risk_heatmap()        : Heatmap of per-node risk across time
  - plot_business_impact()     : Bar chart of estimated costs per node
  - plot_model_comparison()    : Grouped bar chart comparing model metrics
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import networkx as nx
import numpy as np
import plotly.express as px
import plotly.graph_objects as go


# ─── Color scale ──────────────────────────────────────────────────────────────
_RISK_COLORSCALE = [
    [0.0, "#2ecc71"],   # green  (low risk)
    [0.3, "#f39c12"],   # amber  (medium)
    [0.6, "#e74c3c"],   # red    (high)
    [1.0, "#8e44ad"],   # purple (critical)
]

_NODE_TYPE_COLOR = {
    "supplier": "#3498db",
    "warehouse": "#e67e22",
    "customer": "#2ecc71",
}


def plot_supply_chain_graph(
    G: nx.DiGraph,
    risk_scores: Optional[np.ndarray] = None,
    node_ids: Optional[List[str]] = None,
    title: str = "Supply Chain Risk Graph",
    highlight_threshold: float = 0.5,
) -> go.Figure:
    """
    Plot an interactive supply chain graph with risk-colored nodes.

    Parameters
    ----------
    G : nx.DiGraph
        NetworkX supply chain graph.
    risk_scores : np.ndarray, optional
        Per-node risk [0, 1]. If None, colors by node type.
    node_ids : List[str], optional
        Node labels.
    title : str
    highlight_threshold : float
        Nodes above this risk are drawn larger.

    Returns
    -------
    go.Figure
    """
    pos = nx.spring_layout(G, seed=42, k=2.0)
    nodes = list(G.nodes())
    node_to_idx = {n: i for i, n in enumerate(nodes)}

    # ── Edges ─────────────────────────────────────────────────────────────────
    edge_traces = []
    for u, v, attr in G.edges(data=True):
        x0, y0 = pos[u]
        x1, y1 = pos[v]
        w = float(attr.get("weight", 0.5))
        edge_traces.append(
            go.Scatter(
                x=[x0, x1, None], y=[y0, y1, None],
                mode="lines",
                line=dict(width=max(0.5, w * 2.5), color="rgba(150,150,150,0.4)"),
                hoverinfo="none",
                showlegend=False,
            )
        )

    # ── Nodes ─────────────────────────────────────────────────────────────────
    node_x = [pos[n][0] for n in nodes]
    node_y = [pos[n][1] for n in nodes]
    labels = node_ids if node_ids else [str(n) for n in nodes]
    node_types = [G.nodes[n].get("type", "supplier") for n in nodes]

    if risk_scores is not None:
        colors = risk_scores.tolist()
        colorscale = _RISK_COLORSCALE
        cmin, cmax = 0.0, 1.0
        colorbar = dict(title="Risk Score", thickness=15, len=0.5)
        sizes = [
            20 + int(r * 30) if r >= highlight_threshold else 12
            for r in risk_scores
        ]
        hover_texts = [
            f"<b>{labels[i]}</b><br>"
            f"Type: {node_types[i]}<br>"
            f"Risk: {risk_scores[i]:.3f}<br>"
            f'{"⚠️ HIGH RISK" if risk_scores[i] >= highlight_threshold else ""}'
            for i in range(len(nodes))
        ]
    else:
        colors = [list(_NODE_TYPE_COLOR.values()).index(
            _NODE_TYPE_COLOR.get(nt, "#999999")
        ) for nt in node_types]
        colorscale = "Viridis"
        cmin, cmax = None, None
        colorbar = None
        sizes = [14] * len(nodes)
        hover_texts = [f"<b>{labels[i]}</b><br>Type: {node_types[i]}" for i in range(len(nodes))]

    marker_kwargs = dict(
        size=sizes,
        color=colors,
        colorscale=colorscale,
        showscale=risk_scores is not None,
        colorbar=colorbar,
        line=dict(width=1.5, color="white"),
    )
    if cmin is not None:
        marker_kwargs["cmin"] = cmin
        marker_kwargs["cmax"] = cmax

    node_trace = go.Scatter(
        x=node_x, y=node_y,
        mode="markers+text",
        marker=marker_kwargs,
        text=labels,
        textposition="top center",
        hovertext=hover_texts,
        hoverinfo="text",
        name="Nodes",
    )

    fig = go.Figure(data=edge_traces + [node_trace])
    fig.update_layout(
        title=dict(text=title, font=dict(size=16)),
        showlegend=False,
        xaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
        yaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
        margin=dict(l=20, r=20, t=50, b=20),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        height=500,
    )
    return fig


def plot_risk_timeline(
    snapshots: List[Dict[str, Any]],
    title: str = "Risk Propagation Over Time",
) -> go.Figure:
    """
    Line chart showing mean and max risk across T timesteps.

    Parameters
    ----------
    snapshots : List[Dict]
        Each dict has keys: t, mean_risk, max_risk.
    """
    ts = [s["t"] for s in snapshots]
    mean_risks = [s["mean_risk"] for s in snapshots]
    max_risks = [s["max_risk"] for s in snapshots]
    nodes_at_risk = [s["nodes_at_risk"] for s in snapshots]

    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=ts, y=mean_risks, name="Mean Risk",
        mode="lines+markers",
        line=dict(color="#e74c3c", width=2),
        marker=dict(size=8),
    ))
    fig.add_trace(go.Scatter(
        x=ts, y=max_risks, name="Max Risk",
        mode="lines+markers",
        line=dict(color="#8e44ad", width=2, dash="dot"),
        marker=dict(size=6),
    ))
    fig.add_trace(go.Bar(
        x=ts,
        y=[n / max(1, max(nodes_at_risk)) for n in nodes_at_risk],
        name="Nodes At Risk (normalised)",
        opacity=0.25,
        marker_color="#3498db",
        yaxis="y",
    ))
    fig.add_hline(y=0.5, line_dash="dash", line_color="gray",
                  annotation_text="Risk Threshold", annotation_position="top right")
    fig.update_layout(
        title=title,
        xaxis_title="Timestep",
        yaxis_title="Risk Score",
        yaxis=dict(range=[0, 1.05]),
        legend=dict(orientation="h", y=1.02, x=0),
        height=380,
        margin=dict(l=20, r=20, t=50, b=20),
    )
    return fig


def plot_risk_heatmap(
    risk_matrix: np.ndarray,
    node_labels: Optional[List[str]] = None,
    title: str = "Node Risk Heatmap (Time × Node)",
) -> go.Figure:
    """
    Heatmap of per-node risk across T timesteps.

    Parameters
    ----------
    risk_matrix : np.ndarray
        Shape (T, N) — risk score per node per timestep.
    node_labels : List[str], optional
    """
    T, N = risk_matrix.shape
    x_labels = node_labels if node_labels else [f"N{i}" for i in range(N)]
    y_labels = [f"t={t}" for t in range(T)]

    fig = go.Figure(go.Heatmap(
        z=risk_matrix,
        x=x_labels,
        y=y_labels,
        colorscale=_RISK_COLORSCALE,
        zmin=0, zmax=1,
        colorbar=dict(title="Risk"),
        hoverongaps=False,
    ))
    fig.update_layout(
        title=title,
        xaxis_title="Node",
        yaxis_title="Timestep",
        height=350,
        margin=dict(l=20, r=20, t=50, b=20),
    )
    return fig


def plot_business_impact(
    node_impacts: List[Dict[str, Any]],
    top_n: int = 15,
    title: str = "Estimated Cost Impact per Node",
) -> go.Figure:
    """
    Horizontal bar chart of estimated cost impact, sorted descending.
    """
    sorted_impacts = sorted(
        node_impacts, key=lambda x: x["estimated_cost_usd"], reverse=True
    )[:top_n]

    node_ids = [d["node_id"] for d in sorted_impacts]
    costs = [d["estimated_cost_usd"] for d in sorted_impacts]
    severities = [d["severity"] for d in sorted_impacts]

    severity_colors = {
        "Critical": "#8e44ad",
        "High": "#e74c3c",
        "Medium": "#f39c12",
        "Low": "#2ecc71",
    }
    bar_colors = [severity_colors.get(s, "#999") for s in severities]

    fig = go.Figure(go.Bar(
        x=costs,
        y=node_ids,
        orientation="h",
        marker_color=bar_colors,
        hovertemplate="<b>%{y}</b><br>Cost: $%{x:,.0f}<extra></extra>",
    ))
    fig.update_layout(
        title=title,
        xaxis_title="Estimated Cost (USD)",
        yaxis_title="Node ID",
        height=max(300, top_n * 28),
        margin=dict(l=20, r=20, t=50, b=20),
    )
    return fig


def plot_model_comparison(
    results: Dict[str, Dict[str, float]],
    title: str = "Model Performance Comparison",
) -> go.Figure:
    """
    Grouped bar chart comparing AUC, F1, Precision, Recall across models.
    """
    metrics = ["auc_roc", "f1", "precision", "recall"]
    model_names = list(results.keys())
    colors = ["#3498db", "#e74c3c", "#2ecc71", "#f39c12"]

    fig = go.Figure()
    for i, metric in enumerate(metrics):
        vals = [results[m].get(metric, 0.0) for m in model_names]
        fig.add_trace(go.Bar(
            name=metric.upper().replace("_", "-"),
            x=model_names,
            y=vals,
            marker_color=colors[i],
            text=[f"{v:.3f}" for v in vals],
            textposition="outside",
        ))

    fig.update_layout(
        title=title,
        barmode="group",
        yaxis=dict(range=[0, 1.1], title="Score"),
        xaxis_title="Model",
        legend=dict(orientation="h", y=1.02, x=0),
        height=420,
        margin=dict(l=20, r=20, t=60, b=20),
    )
    return fig
