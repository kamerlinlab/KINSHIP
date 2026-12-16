"""Positions of contact endpoints in an aligned KIN network.

Protein and nucleic-acid residues sit on an MSA column. A named ligand is not
in the alignment, so it is placed by its comparison label (``ligand_label``,
or its residue name): the same ligand matches across structures whatever its
residue number, and its number is never read as a protein residue. Waters
have no position.

Copies of one ligand in different chains of a structure are kept apart by
chain. A copy in the structure's main chain (the chain with the most
contacts), or the only chain that has the ligand, is ``("ligand", label)``,
so it matches across structures whose chain letters differ. Every other copy
is ``("ligand", label, chain)``. Copies in the same chain share a position.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from typing import Callable, Optional, Tuple, Union

from kinship.core.endpoints import MoleculeKind

Position = Union[int, Tuple[str, str], Tuple[str, str, str]]


def ligand_label(endpoint) -> str:
    return str(endpoint.attributes.get("ligand_label") or endpoint.name)


def main_chain(interactions) -> str:
    """Chain of the most non-water, non-ligand contact endpoints."""
    chains = Counter(
        endpoint.chain
        for interaction in interactions
        for endpoint in (interaction.endpoint1, interaction.endpoint2)
        if not endpoint.is_water and endpoint.kind != MoleculeKind.LIGAND
    )
    return chains.most_common(1)[0][0] if chains else ""


class StructurePositions:
    """Endpoint → position for the contacts of one structure."""

    def __init__(self, interactions, column_of: Callable[[int, str], Optional[int]]):
        """``column_of(number, chain)`` gives a residue's MSA column, or None."""
        interactions = list(interactions)
        self.column_of = column_of
        self.main_chain = main_chain(interactions)
        self._ligand_chains = defaultdict(set)
        for interaction in interactions:
            for endpoint in (interaction.endpoint1, interaction.endpoint2):
                if endpoint.kind == MoleculeKind.LIGAND:
                    self._ligand_chains[ligand_label(endpoint)].add(endpoint.chain)

    def ligand_position(self, endpoint) -> Tuple[str, ...]:
        label = ligand_label(endpoint)
        if len(self._ligand_chains[label]) <= 1 or endpoint.chain == self.main_chain:
            return ("ligand", label)
        return ("ligand", label, endpoint.chain)

    def __call__(self, endpoint) -> Optional[Position]:
        """MSA column, a ligand position, or None for a water or an unaligned residue."""
        if endpoint.is_water:
            return None
        if endpoint.kind == MoleculeKind.LIGAND:
            return self.ligand_position(endpoint)
        try:
            return self.column_of(int(endpoint.number), endpoint.chain)
        except (TypeError, ValueError):
            return None


def is_ligand_position(position) -> bool:
    return isinstance(position, tuple)


def position_order(position) -> tuple:
    """Sort key: MSA columns in order, then ligands by label and chain, then missing positions."""
    if position is None:
        return (2, 0, "", "")
    if is_ligand_position(position):
        return (1, 0, position[1], position[2] if len(position) > 2 else "")
    return (0, int(position), "", "")
