"""Assemble the undirected residue graph (contacts + covalent edges)."""

from __future__ import annotations

import math
from typing import Any, Iterable, Mapping, Optional, Sequence, Tuple

import networkx as nx

from kinship.contacts.detectors.base import Interaction
from kinship.protein_path.contacts import endpoint_graph_id, is_path_contact

MIN_SCORE_FOR_LENGTH = 1e-6


def contact_length(score: float) -> float:
    """Path length of a contact edge: one hop plus ``-ln(score)``.

    A contact with score 1 costs the same as a covalent hop; weaker contacts
    cost more. The unit offset keeps every edge length positive.
    """
    clamped = min(max(float(score), MIN_SCORE_FOR_LENGTH), 1.0)
    return 1.0 - math.log(clamped)


def apply_motion_correlation(graph: nx.Graph, correlation) -> int:
    """Set edge lengths to ``1 - ln(occupancy * |C_ij|)``; return edges updated.

    ``correlation`` is a square DataFrame indexed by node id. Covalent edges
    use occupancy 1, so they are also penalized when the two residues do not
    move together. Edges whose residues are missing from the matrix keep their
    occupancy-only length.
    """
    known = set(correlation.index)
    updated = 0
    for left, right, data in graph.edges(data=True):
        if left not in known or right not in known:
            continue
        coupling = abs(float(correlation.at[left, right]))
        occupancy = 1.0 if "covalent" in data.get("edge_kind", set()) else data.get("occupancy", 1.0)
        data["correlation"] = coupling
        data["length"] = contact_length(float(occupancy) * coupling)
        updated += 1
    return updated


def build_residue_graph(
    protein_nodes: Mapping[str, Mapping[str, Any]],
    covalent_edges: Sequence[Tuple[str, str, str]],
    interactions: Iterable[Interaction],
    ligand_nodes: Optional[Mapping[str, Mapping[str, Any]]] = None,
) -> nx.Graph:
    """Residue graph; ``ligand_nodes`` (kind ``"ligand"``) join it through their contacts."""
    graph = nx.Graph()
    nodes = {**protein_nodes, **(ligand_nodes or {})}
    for node_id, attrs in nodes.items():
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
            length=1.0,
        )
    for interaction in interactions:
        if not is_path_contact(interaction, ligand_nodes):
            continue
        res1 = endpoint_graph_id(interaction.endpoint1, nodes)
        res2 = endpoint_graph_id(interaction.endpoint2, nodes)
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
            length=contact_length(occupancy),
        )
        return
    data = graph[res1][res2]
    kinds = set(data.get("edge_kind", set()))
    kinds.add("contact")
    data["edge_kind"] = kinds
    data["occupancy"] = max(float(data.get("occupancy", 0.0)), occupancy)
    data["weight"] = data["occupancy"]
    data["length"] = 1.0 if "covalent" in kinds else contact_length(data["occupancy"])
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
