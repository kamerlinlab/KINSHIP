"""Node classification and centrality on a residue path graph."""

from __future__ import annotations

from typing import Dict, Sequence

import networkx as nx
import pandas as pd


def is_ligand_node(graph: nx.Graph, node) -> bool:
    """True for a ligand node, which connects paths but is never ranked."""
    return graph.nodes[node].get("kind") == "ligand"


def classify_from_kinds(kinds: set[str]) -> str:
    has_contact = "contact" in kinds
    has_covalent = "covalent" in kinds
    if has_contact and has_covalent:
        return "both"
    if has_contact:
        return "contact_only"
    if has_covalent:
        return "covalent_only"
    return "isolated"


def classify_graph_nodes(graph: nx.Graph) -> Dict[str, str]:
    classes: Dict[str, str] = {}
    for node in graph.nodes:
        kinds: set[str] = set()
        for neighbor in graph.neighbors(node):
            kinds.update(graph[node][neighbor].get("edge_kind", set()))
        classes[node] = classify_from_kinds(kinds)
    return classes


def rank_graph_nodes(
    graph: nx.Graph,
    metrics: Sequence[str] = ("degree", "betweenness"),
) -> pd.DataFrame:
    """Rank residues by unweighted degree and/or betweenness centrality.

    Ligand nodes count as intermediates for betweenness but get no row.
    """
    requested = tuple(metrics)
    allowed = {"degree", "betweenness"}
    unknown = set(requested) - allowed
    if unknown:
        raise ValueError(f"Unknown metrics {sorted(unknown)}; valid metrics are {sorted(allowed)}")

    classes = classify_graph_nodes(graph)
    degree = dict(graph.degree())
    betweenness = (
        nx.betweenness_centrality(graph, weight=None) if graph.number_of_nodes() else {}
    )

    rows = [
        {
            "node_id": node,
            "class": classes.get(node, "isolated"),
            "degree": int(degree.get(node, 0)),
            "betweenness": float(betweenness.get(node, 0.0)),
        }
        for node in graph.nodes
        if not is_ligand_node(graph, node)
    ]
    frame = pd.DataFrame(rows)
    if frame.empty:
        return frame
    if "degree" in requested:
        frame["degree_rank"] = frame["degree"].rank(ascending=False, method="min").astype(int)
    if "betweenness" in requested:
        frame["betweenness_rank"] = frame["betweenness"].rank(ascending=False, method="min").astype(int)
    sort_cols = [col for col in ("betweenness", "degree") if col in requested]
    return frame.sort_values(sort_cols, ascending=False).reset_index(drop=True)
