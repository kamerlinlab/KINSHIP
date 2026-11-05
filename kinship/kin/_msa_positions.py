"""Positions of contact endpoints in an aligned KIN network.

Protein and nucleic-acid residues sit on an MSA column. A named ligand is not
in the alignment, so it is placed by its comparison label (``ligand_label``,
or its residue name): the same ligand matches across structures whatever its
residue number, and its number is never read as a protein residue. Waters
have no position.
"""

from __future__ import annotations

from typing import Callable, Optional, Tuple, Union

from kinship.core.endpoints import MoleculeKind

Position = Union[int, Tuple[str, str]]


def ligand_label(endpoint) -> str:
    return str(endpoint.attributes.get("ligand_label") or endpoint.name)


def msa_position(endpoint, column_of: Callable[[int], Optional[int]]) -> Optional[Position]:
    """MSA column, ``("ligand", label)``, or None for a water or an unaligned residue."""
    if endpoint.is_water:
        return None
    if endpoint.kind == MoleculeKind.LIGAND:
        return ("ligand", ligand_label(endpoint))
    try:
        return column_of(int(endpoint.number))
    except (TypeError, ValueError):
        return None


def is_ligand_position(position) -> bool:
    return isinstance(position, tuple)


def position_order(position) -> tuple:
    """Sort key: MSA columns in order, then ligands by label, then missing positions."""
    if position is None:
        return (2, 0, "")
    if is_ligand_position(position):
        return (1, 0, position[1])
    return (0, int(position), "")
