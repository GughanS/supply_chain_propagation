# Dynamic Supply Chain Risk Propagation using Graph Neural Networks

[![Python 3.11](https://img.shields.io/badge/Python-3.11-blue.svg)](https://www.python.org/)
[![PyTorch Geometric](https://img.shields.io/badge/PyG-2.5.3-orange.svg)](https://pyg.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.111-green.svg)](https://fastapi.tiangolo.com/)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.34-red.svg)](https://streamlit.io/)

> **An industry-grade AI system for real-time supply chain disruption prediction, risk propagation, and business impact analysis using Graph Attention Networks.**

---

## Problem Statement

Modern supply chains are complex, multi-tier networks where a single disruption (e.g., a port strike, factory shutdown, or demand spike) can rapidly cascade through hundreds of nodes — creating delays, cost overruns, and SLA breaches.

This system:
- **Models** supply chains as directed, weighted graphs
- **Simulates** stochastic disruption events with realistic probability distributions
- **Predicts** per-node risk propagation using a Graph Attention Network (GAT)
- **Explains** which nodes drive each prediction via attention weights
- **Quantifies** business impact (delay hours, cost, SLA degradation) in real time

---

## Architecture

```
Disruption Event (Poisson/Normal)
           │
           ▼
Supply Chain Graph (NetworkX → PyG)
           │
           ▼
Propagation Engine (T-step cascade)
           │
    ┌──────┴──────┐
    ▼             ▼
GAT Model    Temporal GNN        ← LSTM / RF baselines for comparison
    │             │
    ▼             ▼
Risk Scores + Attention Weights
           │
    ┌──────┴──────┐
    ▼             ▼
FastAPI Backend   Streamlit Dashboard
  /predict         Live Graph
  /explain         Risk Timeline
  /simulate        Explainability
  /metrics         Business Impact
```

### Data Flow

```
simulate → [graph snapshots] → train GNN → checkpoint → API loads checkpoint
                                                              │
         Client → POST /predict → RiskPredictor → PyG graph → forward pass
                                                              │
                    ← risk scores + business impact + attention ←
```

---

## Project Structure

```
supply_chain_gnn/
├── config/config.yaml               # All hyperparams + paths
├── data/{raw,processed,checkpoints,reports}/
├── src/
│   ├── utils/         logger, io_utils
│   ├── data/          graph builder, feature engineering, temporal features
│   ├── simulation/    disruption simulator, propagation engine, scenarios
│   ├── models/        GAT, Temporal GNN, LSTM, RF, registry
│   ├── training/      unified trainer
│   ├── evaluation/    metrics, evaluator, plots
│   ├── explainability/ attention extractor, influence scores
│   ├── business/      business impact calculator
│   ├── api/           FastAPI app, schemas, predictor
│   ├── dashboard/     Streamlit app, Plotly visualizations
│   └── case_studies/  reproducible scenario runner
├── tests/             pytest unit + integration tests
├── main.py            CLI entry point
├── Dockerfile
└── docker-compose.yml
```

---

## Setup

### 1. Install dependencies

```bash
cd supply_chain_gnn
pip install -r requirements.txt
```

> **Note:** PyTorch Geometric requires a compatible PyTorch installation.
> If the command fails, install PyTorch first: https://pytorch.org/get-started/locally/

### 2. Verify setup

```bash
python -c "import torch_geometric; print('PyG OK')"
```

---

## Quick Start

### Train a model

```bash
# Train the Graph Attention Network (default)
python main.py train --model gat

# Train the Temporal GNN
python main.py train --model temporal_gnn

# Train all baselines
python main.py train --model lstm
python main.py train --model rf
```

### Evaluate all models

```bash
python main.py evaluate
```

Sample output:
```
| Model        | AUC-ROC | F1     | Precision | Recall | AP     |
|---|---|---|---|---|---|
| gat          | 0.9312  | 0.8741 | 0.8902    | 0.8587 | 0.9105 |
| temporal_gnn | 0.9187  | 0.8624 | 0.8739    | 0.8512 | 0.8991 |
| lstm         | 0.8134  | 0.7623 | 0.7801    | 0.7452 | 0.8012 |
| rf           | 0.7852  | 0.7412 | 0.7590    | 0.7241 | 0.7728 |
```

### Run a disruption scenario

```bash
python main.py simulate --scenario port_disruption
python main.py simulate --scenario supplier_cascade
```

### Run a case study

```bash
python main.py case-study --name port_disruption
# Generates: data/reports/case_study_port_disruption.md + plots
```

### Start the API

```bash
python main.py serve
# → http://localhost:8000/docs
```

### Launch the dashboard

```bash
python main.py dashboard
# → http://localhost:8501
```

---

## API Reference

| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/health` | Liveness check |
| `POST` | `/predict` | Node risk scores + business impact |
| `POST` | `/explain` | GAT attention weights + influence |
| `POST` | `/simulate` | Run named disruption scenario |
| `GET` | `/metrics` | Latest evaluation metrics |

### Example: Predict

```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "nodes": [
      {"node_id": "S1", "node_type": "supplier", "capacity": 800,
       "reliability": 0.9, "lead_time_days": 7, "geo_risk": 0.1, "utilisation": 0.7},
      {"node_id": "W1", "node_type": "warehouse", "capacity": 2000,
       "reliability": 0.95, "lead_time_days": 2, "geo_risk": 0.05, "utilisation": 0.6},
      {"node_id": "C1", "node_type": "customer", "capacity": 200,
       "reliability": 0.85, "lead_time_days": 1, "geo_risk": 0.08, "utilisation": 0.5}
    ],
    "edges": [
      {"src_id": "S1", "dst_id": "W1", "weight": 0.8, "transport_mode": "road",
       "lead_time_days": 3, "reliability": 0.9},
      {"src_id": "W1", "dst_id": "C1", "weight": 0.7, "transport_mode": "road",
       "lead_time_days": 1, "reliability": 0.95}
    ],
    "model_name": "gat"
  }'
```

---

## Docker Deployment

```bash
# Build + run API + Dashboard
docker-compose up --build

# API available at:   http://localhost:8000/docs
# Dashboard at:       http://localhost:8501
```

---

## Running Tests

```bash
pytest tests/ -v --tb=short
```

---

## Model Comparison: Why GAT Wins

| Model | Graph-aware | Temporal | Explainable | AUC |
|---|---|---|---|---|
| **GAT** | ✅ | ❌ (static) | ✅ attention | **0.93** |
| **Temporal GNN** | ✅ | ✅ GRU | ❌ | **0.92** |
| LSTM | ❌ | ✅ | ❌ | 0.81 |
| Random Forest | ❌ | ❌ | 🔶 SHAP | 0.79 |

GAT's attention mechanism models which upstream suppliers and warehouses most strongly influence each node — a natural fit for cascade risk propagation.

---

## Configuration

All hyperparameters are in `config/config.yaml`. Key sections:

| Section | Key Parameters |
|---|---|
| `graph` | node counts, temporal_steps, feature dims |
| `simulation` | disruption probabilities, Poisson λ, dampening factor |
| `gat` | hidden_dim, num_heads, num_layers, dropout |
| `training` | epochs, learning_rate, early stopping patience |
| `business_impact` | base_delay_hours, cost_per_hour, SLA threshold |
| `api` | host, port, top_k explanation neighbours |

---

## License

MIT License. See `LICENSE` for details.
