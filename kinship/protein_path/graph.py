"""Assemble the undirected residue graph (contacts + covalent edges)."""

from __future__ import annotations

from typing import Any, Iterable, Mapping, Sequence, Tuple

import networkx as nx

from kinship.contacts.detectors.base import Interaction
from kinship.protein_path.contacts import endpoint_graph_id, is_protein_protein


def build_residue_graph(
    protein_nodes: Mapping[str, Mapping[str, Any]],
    covalent_edges: Sequence[Tuple[str, str, str]],
    interactions: Iterable[Interaction],
) -> nx.Graph:
    graph = nx.Graph()
    for node_id, attrs in protein_nodes.items():
        graph.add_node(node_id, **attrs)
    for left, right, covalent_type in covalent_edges:
        graph.add_edge(
            left,
            right,
            edge_kind={"covalent"},
            covalent_type=covalent_type,
            interaction_type=covalent_type,
            occupancy=1.0,
            weight=1.0,
        )
    for interaction in interactions:
        if not is_protein_protein(interaction):
            continue
        res1 = endpoint_graph_id(interaction.endpoint1, protein_nodes)
        res2 = endpoint_graph_id(interaction.endpoint2, protein_nodes)
        if res1 is None or res2 is None or res1 == res2:
            continue
        _ensure_endpoint_node(graph, res1, interaction.endpoint1)
        _ensure_endpoint_node(graph, res2, interaction.endpoint2)
        _add_contact(graph, res1, res2, interaction)
    return graph


def _ensure_endpoint_node(graph: nx.Graph, node_id: str, endpoint) -> None:
    if graph.has_node(node_id):
        return
    graph.add_node(
        node_id,
        name=endpoint.name,
        number=endpoint.number,
        chain=node_id.rsplit("-", 1)[-1],
        kind=endpoint.kind.value,
    )


def _add_contact(graph: nx.Graph, res1: str, res2: str, interaction: Interaction) -> None:
    contact_type = interaction.interaction_type.to_string()
    occupancy = float(interaction.occupancy)
    if not graph.has_edge(res1, res2):
        graph.add_edge(
            res1,
            res2,
            edge_kind={"contact"},
            interaction_type=contact_type,
            distance=interaction.distance,
            occupancy=occupancy,
            weight=occupancy,
        )
        return
    data = graph[res1][res2]
    kinds = set(data.get("edge_kind", set()))
    kinds.add("contact")
    data["edge_kind"] = kinds
    data["occupancy"] = max(float(data.get("occupancy", 0.0)), occupancy)
    data["weight"] = data["occupancy"]
    data["distance"] = interaction.distance
    existing = data.get("interaction_type")
    if existing and existing != contact_type and "contact" in kinds:
        types = data.setdefault("interaction_types", {existing, contact_type})
        if isinstance(types, set):
            types.add(contact_type)
    elif "covalent" in kinds:
        data["interaction_type"] = contact_type
        data["covalent_type"] = data.get("covalent_type", existing)
    else:
        data["interaction_type"] = contact_type
