"""
tests/test_gat_model.py
────────────────────────
Unit tests for the GAT model and model registry.
"""

import pytest
import torch
from torch_geometric.data import Data
from omegaconf import OmegaConf

from src.models.gat_model import GATRiskModel
from src.models.temporal_gnn import TemporalGNNRiskModel
from src.models.lstm_baseline import LSTMRiskBaseline
from src.models.model_registry import get_model, list_models


@pytest.fixture
def cfg():
    return OmegaConf.load("config/config.yaml")


def _make_pyg(N: int = 10, F: int = 9, E: int = 20, edge_dim: int = 4) -> Data:
    x = torch.randn(N, F)
    edge_index = torch.randint(0, N, (2, E))
    edge_attr = torch.randn(E, edge_dim)
    y = torch.randint(0, 2, (N,)).float()
    return Data(x=x, edge_index=edge_index, edge_attr=edge_attr, y=y)


def _make_sequence(T: int = 5, N: int = 10, F: int = 9, E: int = 20):
    base = _make_pyg(N, F, E)
    seq = []
    for t in range(T):
        risk = torch.rand(N, 1)
        x_aug = torch.cat([base.x[:, :-1], risk], dim=1)  # keep it F-dim
        snap = Data(x=x_aug, edge_index=base.edge_index,
                    edge_attr=base.edge_attr, y=(risk.squeeze() > 0.5).float(), t=t)
        seq.append(snap)
    return seq


class TestGATModel:
    def test_output_shape(self, cfg):
        N, F = 15, 9
        model = GATRiskModel(in_channels=F, hidden_dim=32, num_heads=4, num_layers=2)
        data = _make_pyg(N, F)
        logits, _ = model(data)
        assert logits.shape == (N, 1)

    def test_attention_returned(self, cfg):
        N, F = 10, 9
        model = GATRiskModel(in_channels=F, hidden_dim=32, num_heads=4, num_layers=2)
        data = _make_pyg(N, F)
        logits, attn = model(data, return_attention=True)
        assert attn is not None
        assert len(attn) == 2  # num_layers

    def test_predict_proba_range(self, cfg):
        N, F = 10, 9
        model = GATRiskModel(in_channels=F, hidden_dim=32, num_heads=4, num_layers=2)
        data = _make_pyg(N, F)
        probs = model.predict_proba(data)
        assert probs.shape == (N,)
        assert (probs >= 0).all() and (probs <= 1).all()

    def test_loss_backward(self, cfg):
        N, F = 10, 9
        model = GATRiskModel(in_channels=F, hidden_dim=32, num_heads=4, num_layers=2)
        data = _make_pyg(N, F)
        logits, _ = model(data)
        criterion = torch.nn.BCEWithLogitsLoss()
        loss = criterion(logits.squeeze(), data.y)
        loss.backward()
        assert loss.item() > 0


class TestTemporalGNN:
    def test_output_shape(self):
        N, F, T = 10, 9, 5
        model = TemporalGNNRiskModel(in_channels=F, gat_hidden_dim=32, gru_hidden_dim=32, num_gat_heads=2, num_gat_layers=2)
        seq = _make_sequence(T, N, F)
        logits = model(seq)
        assert logits.shape == (N, 1)


class TestLSTMBaseline:
    def test_output_shape(self):
        N, F, T = 10, 9, 5
        model = LSTMRiskBaseline(in_channels=F, hidden_dim=32, num_layers=1)
        seq = _make_sequence(T, N, F)
        logits = model.forward_from_sequence(seq)
        assert logits.shape == (N, 1)


class TestModelRegistry:
    def test_list_models(self):
        models = list_models()
        assert "gat" in models
        assert "temporal_gnn" in models
        assert "lstm" in models
        assert "rf" in models

    def test_get_gat(self, cfg):
        model = get_model("gat", cfg, in_channels=9, edge_dim=4)
        assert isinstance(model, GATRiskModel)

    def test_invalid_model_raises(self, cfg):
        with pytest.raises(ValueError):
            get_model("nonexistent", cfg)
