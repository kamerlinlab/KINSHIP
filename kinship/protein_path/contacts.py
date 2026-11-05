"""Contact filtering for path graphs.

Path graphs hold protein–protein contacts, plus contacts with named ligand
nodes when the network was built with ``ligands=``.
"""

from __future__ import annotations

from dataclasses import replace
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple, Union

from kinship.contacts.contact_result import ContactResult
from kinship.contacts.detectors.base import Interaction
from kinship.contacts.interaction_types import InteractionType
from kinship.core.endpoints import MoleculeKind
from kinship.protein_path.topology import endpoint_graph_id

__all__ = [
    "endpoint_graph_id",
    "filter_protein_contacts",
    "is_path_contact",
    "is_protein_protein",
    "score_contacts",
    "occupancies_for_result",
    "as_interactions",
]


def is_protein_protein(interaction: Interaction) -> bool:
    return (
        interaction.endpoint1.kind == MoleculeKind.PROTEIN
        and interaction.endpoint2.kind == MoleculeKind.PROTEIN
        and not interaction.endpoint1.is_water
        and not interaction.endpoint2.is_water
    )


def ligand_node_id(endpoint, ligand_nodes: Optional[Mapping[str, Mapping[str, Any]]]) -> Optional[str]:
    """Node id of a ligand endpoint that is one of ``ligand_nodes``, else None."""
    if endpoint.kind != MoleculeKind.LIGAND or not ligand_nodes:
        return None
    node_id = endpoint_graph_id(endpoint, ligand_nodes)
    return node_id if node_id in ligand_nodes else None


def is_path_contact(
    interaction: Interaction,
    ligand_nodes: Optional[Mapping[str, Mapping[str, Any]]] = None,
) -> bool:
    """Protein–protein, or between protein residues and ligand nodes (at least one ligand)."""
    if is_protein_protein(interaction):
        return True
    ends = (interaction.endpoint1, interaction.endpoint2)
    ligands = [ligand_node_id(endpoint, ligand_nodes) for endpoint in ends]
    if not any(ligands):
        return False
    return all(
        ligand is not None
        or (endpoint.kind == MoleculeKind.PROTEIN and not endpoint.is_water)
        for endpoint, ligand in zip(ends, ligands)
    )


def _occupancy_for(interaction: Interaction, occupancies: Optional[Mapping[str, float]]) -> float:
    if not occupancies:
        return float(interaction.occupancy)
    return float(
        occupancies.get(
            interaction.to_string(),
            occupancies.get(interaction.key.to_token(), interaction.occupancy),
        )
    )


def _excluded_type_names(exclude_types: Optional[Iterable[Any]]) -> set[str]:
    if not exclude_types:
        return set()
    names: set[str] = set()
    for item in exclude_types:
        if isinstance(item, InteractionType):
            parsed = item
        else:
            parsed = InteractionType.from_string(str(item))
        names.add(parsed.to_string().lower())
        if parsed is InteractionType.VDW:
            names.add("other")
    return names


def filter_protein_contacts(
    interactions: Iterable[Interaction],
    min_score: float = 0.0,
    occupancies: Optional[Mapping[str, float]] = None,
    exclude_types: Optional[Iterable[Any]] = None,
    ligand_nodes: Optional[Mapping[str, Mapping[str, Any]]] = None,
) -> List[Interaction]:
    """Keep path-graph contacts at or above ``min_score`` occupancy/conservation.

    These are protein–protein contacts, plus contacts with ``ligand_nodes``.
    """
    return [
        interaction
        for interaction in score_contacts(interactions, min_score, occupancies, exclude_types)
        if is_path_contact(interaction, ligand_nodes)
    ]


def score_contacts(
    interactions: Iterable[Interaction],
    min_score: float = 0.0,
    occupancies: Optional[Mapping[str, float]] = None,
    exclude_types: Optional[Iterable[Any]] = None,
) -> List[Interaction]:
    """Contacts of any kind at or above ``min_score``, with that score as occupancy."""
    skipped = _excluded_type_names(exclude_types)
    kept: List[Interaction] = []
    for interaction in interactions:
        type_name = interaction.interaction_type.to_string().lower()
        if type_name in skipped or (type_name == "other" and "vdw" in skipped):
            continue
        occupancy = _occupancy_for(interaction, occupancies)
        if occupancy >= min_score:
            kept.append(replace(interaction, occupancy=occupancy, metadata=dict(interaction.metadata)))
    return kept


def occupancies_for_result(result: ContactResult) -> Dict[str, float]:
    """Map each interaction label to occupancy, including positional score columns."""
    raw = result.get_occupancies()
    columns = list(result.scores.columns) if result.scores is not None else []
    mapped: Dict[str, float] = {}
    for index, interaction in enumerate(result.interactions):
        occupancy = raw.get(interaction.to_string())
        if occupancy is None:
            occupancy = raw.get(interaction.key.to_token())
        if occupancy is None:
            occupancy = raw.get(index)
        if occupancy is None and index < len(columns):
            occupancy = raw.get(columns[index])
        if occupancy is None:
            occupancy = interaction.occupancy
        mapped[interaction.to_string()] = float(occupancy)
    return mapped


def as_interactions(
    interactions: Union[ContactResult, Sequence[Interaction], None],
) -> Tuple[List[Interaction], Optional[Mapping[str, float]]]:
    if interactions is None:
        return [], None
    if isinstance(interactions, ContactResult):
        return list(interactions.interactions), occupancies_for_result(interactions)
    return list(interactions), None
