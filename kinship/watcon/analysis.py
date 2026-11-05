"""Pure numerical analysis for water interaction networks."""

from __future__ import annotations

from collections import Counter, defaultdict
from typing import Iterable, Mapping, Optional, Sequence

import networkx as nx
import numpy as np
import pandas as pd

from kinship.contacts.constants import DEFAULT_WATER_NAMES
from kinship.contacts.detectors.base import Interaction
from kinship.core.endpoints import MoleculeKind
from kinship.watcon.models import WaterAnalysisSummary

WATER_CLUSTER_NAME = "WCL"
VALID_SELECTIONS = {"all", "active_region", "not_active_region"}


def is_water_name(residue_name: str) -> bool:
    """Return whether a residue name identifies water or a virtual water site."""
    normalized = residue_name.upper()
    return (
        normalized == WATER_CLUSTER_NAME
        or normalized in DEFAULT_WATER_NAMES
        or normalized.startswith("WATER")
    )


def classify_edge(interaction: Interaction) -> str:
    """Classify an interaction by the molecular kinds at its endpoints.

    A water bonded to a named ligand is ``water-ligand``; to protein or
    nucleic acid, ``water-macromolecule``.
    """
    first_water = interaction.endpoint1.is_water
    second_water = interaction.endpoint2.is_water
    if first_water and second_water:
        return "water-water"
    if first_water or second_water:
        partner = interaction.endpoint2 if first_water else interaction.endpoint1
        if partner.kind == MoleculeKind.LIGAND:
            return "water-ligand"
        return "water-macromolecule"
    return "non-water"


def interaction_counts(
    interactions: Iterable[Interaction],
    selection: str = "all",
) -> dict[str, int]:
    """Count water edge categories, optionally restricting the active region."""
    selected = filter_interactions(interactions, selection)
    counts = Counter(classify_edge(interaction) for interaction in selected)
    return {
        "water-water": counts["water-water"],
        "water-macromolecule": counts["water-macromolecule"],
        "water-ligand": counts["water-ligand"],
        "non-water": counts["non-water"],
    }


def _region_value(interaction: Interaction) -> str:
    value = interaction.metadata.get("active_region", interaction.metadata.get("region"))
    if value in (True, "active", "active_region"):
        return "active_region"
    return "not_active_region"


def filter_interactions(
    interactions: Iterable[Interaction],
    selection: str = "all",
) -> list[Interaction]:
    if selection not in VALID_SELECTIONS:
        raise ValueError(f"selection must be one of {sorted(VALID_SELECTIONS)}")
    values = list(interactions)
    if selection == "all":
        return values
    return [interaction for interaction in values if _region_value(interaction) == selection]


def _node(name: str, number: int, chain: str) -> str:
    return f"{name}-{number}-{chain}"


def build_water_graph(
    interactions: Iterable[Interaction],
    selection: str = "all",
) -> nx.Graph:
    """Build an undirected graph while preserving water-specific edge metadata."""
    graph = nx.Graph()
    for interaction in filter_interactions(interactions, selection):
        first = interaction.endpoint1.node_id()
        second = interaction.endpoint2.node_id()
        graph.add_node(first, is_water=interaction.endpoint1.is_water)
        graph.add_node(second, is_water=interaction.endpoint2.is_water)
        graph.add_edge(
            first,
            second,
            interaction_type=interaction.interaction_type.to_string(),
            category=classify_edge(interaction),
            occupancy=interaction.occupancy,
            weight=interaction.occupancy,
            active_region=_region_value(interaction),
            **{
                key: value
                for key, value in interaction.metadata.items()
                if key not in {"active_region", "region"}
            },
        )
    return graph


def select_subgraph(graph: nx.Graph, selection: str = "all") -> nx.Graph:
    """Select graph edges by active-region metadata."""
    if selection not in VALID_SELECTIONS:
        raise ValueError(f"selection must be one of {sorted(VALID_SELECTIONS)}")
    if selection == "all":
        return graph.copy()
    edges = [
        (first, second)
        for first, second, values in graph.edges(data=True)
        if values.get("active_region", "not_active_region") == selection
    ]
    return graph.edge_subgraph(edges).copy()


def connected_component_sizes(graph: nx.Graph) -> tuple[int, ...]:
    """Return component sizes from largest to smallest."""
    source = graph.to_undirected() if graph.is_directed() else graph
    return tuple(sorted((len(component) for component in nx.connected_components(source)), reverse=True))


def _cpl(graph: nx.Graph) -> float:
    if graph.number_of_nodes() == 0:
        return 0.0
    components = list(nx.connected_components(graph.to_undirected()))
    values = [
        nx.average_shortest_path_length(graph.subgraph(component))
        for component in components
    ]
    return float(np.mean(values)) if values else 0.0


def _entropy(graph: nx.Graph) -> float:
    degrees = list(dict(graph.degree()).values())
    if not degrees:
        return 0.0
    counts = np.bincount(degrees)
    probabilities = counts[counts > 0] / len(degrees)
    return float(-np.sum(probabilities * np.log2(probabilities)))


def _macro_residue(interaction: Interaction) -> Optional[str]:
    first_water = interaction.endpoint1.is_water
    second_water = interaction.endpoint2.is_water
    if first_water == second_water:
        return None
    if first_water:
        return interaction.endpoint2.node_id()
    return interaction.endpoint1.node_id()


def per_residue_hydration(
    interactions: Sequence[Interaction],
    scores: Optional[pd.DataFrame] = None,
    selection: str = "all",
) -> dict[str, dict[str, float]]:
    """Summarize hydration occupancy and simultaneous waters by residue."""
    selected_indices = [
        index
        for index, interaction in enumerate(interactions)
        if interaction in filter_interactions([interaction], selection)
        and _macro_residue(interaction) is not None
    ]
    grouped: dict[str, list[int]] = defaultdict(list)
    for index in selected_indices:
        grouped[_macro_residue(interactions[index])].append(index)

    result: dict[str, dict[str, float]] = {}
    for residue, indices in grouped.items():
        occupancies = [float(interactions[index].occupancy) for index in indices]
        if scores is not None and not scores.empty:
            valid = [index for index in indices if index < scores.shape[1]]
            presence = scores.iloc[:, valid].to_numpy() > 0 if valid else np.zeros((len(scores), 0))
            simultaneous = presence.sum(axis=1)
            frames_hydrated = float((simultaneous > 0).mean()) if len(simultaneous) else 0.0
            mean_simultaneous = float(simultaneous.mean()) if len(simultaneous) else 0.0
            max_simultaneous = int(simultaneous.max(initial=0))
        else:
            frames_hydrated = float(max(occupancies, default=0.0))
            mean_simultaneous = float(sum(occupancies))
            max_simultaneous = len(indices) if indices else 0
        result[residue] = {
            "total_contacts": len(indices),
            "mean_contact_occupancy": float(np.mean(occupancies)) if occupancies else 0.0,
            "frames_hydrated": frames_hydrated,
            "mean_simultaneous_waters": mean_simultaneous,
            "max_simultaneous_waters": max_simultaneous,
        }
    return result


def network_summary(
    interactions: Sequence[Interaction],
    scores: Optional[pd.DataFrame] = None,
    selection: str = "all",
) -> WaterAnalysisSummary:
    """Calculate the reusable numerical analyses from the original WatCon."""
    graph = build_water_graph(interactions, selection)
    return WaterAnalysisSummary(
        graph_density=float(nx.density(graph)) if graph.number_of_nodes() > 1 else 0.0,
        characteristic_path_length=_cpl(graph),
        entropy=_entropy(graph),
        interaction_counts=interaction_counts(interactions, selection),
        component_sizes=connected_component_sizes(graph),
        clustering_coefficients=nx.clustering(graph),
        per_residue_hydration=per_residue_hydration(interactions, scores, selection),
        selection=selection,
    )
