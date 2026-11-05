"""Fast protein-contact classification kept separate from orchestration."""

from typing import Mapping, Optional, Set, Tuple

from kinship.chemistry.registry import (
    HYDROPHOBIC_RESIDUES,
    SALT_NEGATIVE_RESIDUES,
    SALT_POSITIVE_RESIDUES,
)
from kinship.contacts.interaction_types import InteractionType


def _roles(residue_id: int, name: str, ligand_chemistry: Mapping) -> Tuple[bool, bool, bool]:
    """(positive, negative, hydrophobic) for a protein residue name or a named ligand."""
    chemistry = ligand_chemistry.get(int(residue_id))
    if chemistry is not None:
        return (
            bool(chemistry.positive_atoms),
            bool(chemistry.negative_atoms),
            bool(chemistry.hydrophobic_atoms),
        )
    upper = name.upper()
    return (
        upper in SALT_POSITIVE_RESIDUES,
        upper in SALT_NEGATIVE_RESIDUES,
        upper in HYDROPHOBIC_RESIDUES,
    )


def classify_fast_pair(
    res1_id: int,
    res2_id: int,
    res1_name: str,
    res2_name: str,
    hbond_pairs: Set[Tuple[int, int]] | Mapping[Tuple[int, int], object],
    ligand_chemistry: Optional[Mapping] = None,
) -> InteractionType:
    """Type of a fast-path contact from residue roles and the H-bond index.

    Like the protein rule, a ligand pairs as a salt bridge when it carries a
    charge opposite to its partner, whichever atoms are in contact.
    """
    ligands = ligand_chemistry or {}
    positive1, negative1, hydrophobic1 = _roles(res1_id, res1_name, ligands)
    positive2, negative2, hydrophobic2 = _roles(res2_id, res2_name, ligands)
    if (positive1 and negative2) or (negative1 and positive2):
        return InteractionType.SALT_BRIDGE
    if tuple(sorted((res1_id, res2_id))) in hbond_pairs:
        return InteractionType.HBOND
    if hydrophobic1 and hydrophobic2:
        return InteractionType.HYDROPHOBIC
    return InteractionType.VDW
