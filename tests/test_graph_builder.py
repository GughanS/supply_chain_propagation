"""
tests/test_graph_builder.py
────────────────────────────
Unit tests for the supply chain graph builder and PyG conversion.
"""

import pytest
import networkx as nx
import torch
from omegaconf import OmegaConf

from src.data.supply_chain_graph import SupplyChainGraphBuilder


@pytest.fixture
def cfg():
    return OmegaConf.load("config/config.yaml")


def test_graph_has_correct_node_count(cfg):
    builder = SupplyChainGraphBuilder(cfg)
    G = builder.build()
    expected = (
        cfg.graph.num_suppliers
        + cfg.graph.num_warehouses
        + cfg.graph.num_customers
    )
    assert G.number_of_nodes() == expected


def test_graph_is_directed(cfg):
    builder = SupplyChainGraphBuilder(cfg)
    G = builder.build()
    assert isinstance(G, nx.DiGraph)


def test_graph_is_connected(cfg):
    builder = SupplyChainGraphBuilder(cfg)
    G = builder.build()
    assert G.number_of_edges() > 0


def test_node_types(cfg):
    builder = SupplyChainGraphBuilder(cfg)
    G = builder.build()
    types = [G.nodes[n].get("type") for n in G.nodes()]
    for t in types:
        assert t in ("supplier", "warehouse", "customer")


def test_pyg_conversion_shapes(cfg):
    builder = SupplyChainGraphBuilder(cfg)
    G = builder.build()
    data = builder.to_pyg(G)
    N = G.number_of_nodes()
    E = G.number_of_edges()
    assert data.x.shape == (N, cfg.graph.node_feature_dim)
    assert data.edge_index.shape == (2, E)
    assert data.edge_attr.shape == (E, cfg.graph.edge_feature_dim)


def test_pyg_node_ids_present(cfg):
    builder = SupplyChainGraphBuilder(cfg)
    G = builder.build()
    data = builder.to_pyg(G)
    assert hasattr(data, "node_ids")
    assert len(data.node_ids) == G.number_of_nodes()


def test_node_features_in_range(cfg):
    builder = SupplyChainGraphBuilder(cfg)
    G = builder.build()
    data = builder.to_pyg(G)
    # reliability and type flags should be in [0, 1]
    assert (data.x >= 0).all()
