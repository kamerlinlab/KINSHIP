"""Tests for graph metrics on InteractionNetwork."""

import math

import networkx as nx
import pytest

from kinship.contacts.detectors.base import Interaction
from kinship.core.endpoints import Endpoint
from kinship.contacts.interaction_types import InteractionType
from kinship.core.interaction_network import InteractionNetwork


def make_interaction(first_number, second_number, first_name="ALA", second_name="GLY"):
    return Interaction(
               Endpoint.from_residue(first_name, first_number, chain='A', part='sc'),
               Endpoint.from_residue(second_name, second_number, chain='A', part='sc'),
               InteractionType.HBOND,
           )


class GraphNetwork(InteractionNetwork):
    """Network fixture that can include an isolated graph node."""

    def __init__(self, graph):
        super().__init__(name="metrics")
        self.graph = graph

    def to_networkx(self):
        return self.graph.copy()


def test_get_cpl_for_connected_path():
    network = InteractionNetwork("path")
    network.add_interactions([
        make_interaction(1, 2),
        make_interaction(2, 3, first_name="GLY", second_name="ALA"),
    ])

    assert network.get_CPL() == pytest.approx(4 / 3)


def test_get_cpl_for_disconnected_graph_and_largest_component():
    graph = nx.Graph()
    graph.add_edges_from([
        ("ALA-1-A", "GLY-2-A"),
        ("GLY-2-A", "ALA-3-A"),
        ("ALA-4-A", "GLY-5-A"),
    ])
    network = GraphNetwork(graph)

    assert network.get_CPL() == pytest.approx((4 / 3 + 1) / 2)
    assert network.get_CPL(calculate_path="largest") == pytest.approx(4 / 3)


def test_get_cpl_excludes_isolated_nodes():
    graph = nx.Graph()
    graph.add_edge("ALA-1-A", "GLY-2-A")
    graph.add_node("ALA-3-A")
    network = GraphNetwork(graph)

    assert network.get_CPL() == pytest.approx(1 / 2)
    assert network.get_CPL(exclude_single_points=True) == pytest.approx(1.0)


def test_get_cpl_empty_graph_returns_zero():
    assert InteractionNetwork("empty").get_CPL() == 0.0


def test_get_shortest_path():
    network = InteractionNetwork("path")
    network.add_interactions([
        make_interaction(1, 2),
        make_interaction(2, 3, first_name="GLY", second_name="ALA"),
    ])

    assert network.get_shortest_path("ALA-1-A", "ALA-3-A") == [
        "ALA-1-A",
        "GLY-2-A",
        "ALA-3-A",
    ]


def test_get_shortest_path_requires_endpoints():
    with pytest.raises(ValueError, match="source and target"):
        InteractionNetwork("empty").get_shortest_path(source="ALA-1-A")


def test_get_clustering_coefficient_for_triangle():
    graph = nx.Graph()
    graph.add_edges_from([
        ("ALA-1-A", "GLY-2-A"),
        ("GLY-2-A", "ALA-3-A"),
        ("ALA-3-A", "ALA-1-A"),
    ])
    network = GraphNetwork(graph)

    assert network.get_clustering_coefficient() == {
        "ALA-1-A": 1.0,
        "GLY-2-A": 1.0,
        "ALA-3-A": 1.0,
    }


def test_get_entropy_for_path_degree_distribution():
    network = InteractionNetwork("path")
    network.add_interactions([
        make_interaction(1, 2),
        make_interaction(2, 3, first_name="GLY", second_name="ALA"),
    ])

    expected = -(2 / 3) * math.log2(2 / 3) - (1 / 3) * math.log2(1 / 3)
    assert network.get_entropy() == pytest.approx(expected)


def test_metric_argument_validation():
    network = InteractionNetwork("empty")

    with pytest.raises(ValueError, match="calculate_path"):
        network.get_CPL(calculate_path="invalid")
