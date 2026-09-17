"""Protein–protein contact filtering for path graphs."""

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
    "is_protein_protein",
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
) -> List[Interaction]:
    """Keep protein–protein contacts at or above ``min_score`` occupancy/conservation."""
    skipped = _excluded_type_names(exclude_types)
    kept: List[Interaction] = []
    for interaction in interactions:
        if not is_protein_protein(interaction):
            continue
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
